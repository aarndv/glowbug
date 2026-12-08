"""Resident OpenCL simulation kernel used by the optional GPU evaluator."""

OPENCL_SIMULATION = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Implemented in OPENCL_GEOMETRY and concatenated with this source by the host.
double shape_clearance_gpu(double2 p, int o, __global const int *types,
                           __global const double *geom,
                           __global const int *vcounts,
                           __global const double2 *verts);
double ray_distance_gpu(double2 o, double2 d, int obs,
                        __global const int *types, __global const double *geom,
                        __global const int *vcounts,
                        __global const double2 *verts);
int segment_clear_gpu(double2 a, double2 b, double radius, double4 bounds,
                      int nobs, __global const int *types,
                      __global const double *geom,
                      __global const int *vcounts,
                      __global const double2 *verts);
double bounds_exit_gpu(double2 o, double2 d, double4 bounds);

inline double gb_goal_overlap(double2 pos, double2 goal) {
    double d = hypot(pos.x - goal.x, pos.y - goal.y);
    if (d >= 48.0) return 0.0;
    if (d <= 24.0) return 1.0;
    double a = acos(clamp((d * d + 144.0 - 1296.0) / (24.0 * d), -1.0, 1.0));
    double b = acos(clamp((d * d + 1296.0 - 144.0) / (72.0 * d), -1.0, 1.0));
    double lens = sqrt(fmax(0.0, (-d + 48.0) * (d - 24.0) * (d + 24.0) * (d + 48.0)));
    return clamp((144.0 * a + 1296.0 * b - 0.5 * lens) / (3.14159265358979323846 * 144.0), 0.0, 1.0);
}

inline double gb_point_clearance(double2 p, double4 bounds, int nobs,
                                 int recharge_at_walls,
                                 __global const int *types,
                                 __global const double *geom,
                                 __global const int *vcounts,
                                 __global const double2 *verts) {
    double nearest = INFINITY;
    for (int o = 0; o < nobs; ++o) {
        nearest = fmin(nearest, shape_clearance_gpu(p, o, types, geom, vcounts, verts) - 12.0);
    }
    if (recharge_at_walls) {
        double wx = fmin(p.x - bounds.x, bounds.z - p.x);
        double wy = fmin(p.y - bounds.y, bounds.w - p.y);
        nearest = fmin(nearest, fmin(wx, wy) - 12.0);
    }
    return nearest;
}

inline void gb_mark_cell(double2 p, double4 bounds, int grid_cols, int step,
                         ulong *visited, int *unique_cells, int *last_discovery) {
    int col = (int)floor((p.x - bounds.x) / 30.0);
    int row = (int)floor((p.y - bounds.y) / 30.0);
    if (col < 0 || row < 0 || col >= grid_cols) return;
    int bit_idx = row * grid_cols + col;
    if (bit_idx < 0 || bit_idx >= 1024) return;
    int word = bit_idx >> 6;
    ulong mask = ((ulong)1) << (bit_idx & 63);
    if ((visited[word] & mask) == 0) {
        visited[word] |= mask;
        ++(*unique_cells);
        if (*unique_cells > 1) {
            *last_discovery = step;
        }
    }
}

__kernel void simulate_chunk(
    __global double *state, __global int *istate,
    __global ulong *cov_bits, int grid_cols, int use_gpu_cov, int spawn_clear,
    __global const double *angles, __global const int *counts,
    __global const double *weights, __global const int *types,
    __global const double *geom, __global const int *vcounts,
    __global const double2 *verts, int nobs, double4 bounds,
    __global const double2 *waypoints, int nwaypoints, int step_limit, int goal_enabled,
    double capacity, double movement_cost, double recharge_multiplier,
    double charge_range, int recharge_at_walls, double sensing_cost,
    double ray_length, int chunk_steps,
    __global double *actions_out, __global double *paths_out,
    __global int *action_written, __global int *path_written)
{
    const int i = get_global_id(0);
    const int s = i * 11;
    const int q = i * 5;
    action_written[i] = 0;
    path_written[i] = 0;
    int outcome = istate[q + 2];
    if (outcome != 0) return;

    const int n = counts[i];
    const double2 goal = waypoints[nwaypoints - 1];
    const double inv_ray_length = 1.0 / ray_length;
    const double detector_cost = n * sensing_cost / 60.0;

    // Precompute cos/sin of relative ray angles once per candidate so the inner
    // ray loop uses 4 FP64 FMAs instead of transcendental cos/sin on every step.
    double r_cos[32];
    double r_sin[32];
    const double turn_bias = weights[i * 66];
    const double speed_bias = weights[i * 66 + 33];
    const __global double *w_turn = weights + i * 66 + 1;
    const __global double *w_speed = weights + i * 66 + 34;
    for (int r = 0; r < n; ++r) {
        double a = angles[i * 32 + r];
        r_cos[r] = cos(a);
        r_sin[r] = sin(a);
    }

    // Load episode state into registers once.
    double2 pos = (double2)(state[s], state[s + 1]);
    double heading = state[s + 2];
    double fuel = state[s + 3];
    double fuel_consumed = state[s + 4];
    double fuel_recharged = state[s + 5];
    double detector_fuel_consumed = state[s + 6];
    double2 last_rec = (double2)(state[s + 7], state[s + 8]);
    double peak_overlap = state[s + 9];
    double cached_clearance = state[s + 10];
    int steps = istate[q];
    int wp = istate[q + 1];
    int unique_cells = istate[q + 3];
    int last_discovery = istate[q + 4];

    ulong visited[16];
    if (use_gpu_cov) {
        const int cb = i * 16;
        for (int k = 0; k < 16; ++k) visited[k] = cov_bits[cb + k];
        if (steps == 0 && spawn_clear) {
            gb_mark_cell(pos, bounds, grid_cols, 0, visited, &unique_cells, &last_discovery);
        }
    }

    int a_rows = 0;
    int p_rows = 0;
    const int a_base = i * chunk_steps * 2;
    const int p_base = i * chunk_steps * 5;

    for (int slot = 0; slot < chunk_steps; ++slot) {
        if (steps >= step_limit) { outcome = 4; break; }
        if (fuel <= 0.0) { outcome = 3; break; }
        ++steps;
        if (wp >= nwaypoints) { outcome = 1; break; }

        double turn_signal = turn_bias;
        double speed_signal = speed_bias;
        double ch = cos(heading);
        double sh = sin(heading);
        for (int r = 0; r < n; ++r) {
            double ca = r_cos[r], sa = r_sin[r];
            double2 d = (double2)(ch * ca - sh * sa, sh * ca + ch * sa);
            double best = bounds_exit_gpu(pos, d, bounds);
            for (int o = 0; o < nobs; ++o) {
                double hit = ray_distance_gpu(pos, d, o, types, geom, vcounts, verts);
                best = fmin(best, hit);
            }
            int goal_seen = 0;
            if (goal_enabled) {
                double2 v = pos - goal;
                double dist = INFINITY;
                double vv = dot(v, v);
                if (vv <= 1296.0) dist = 0.0;
                else {
                    double b = 2.0 * dot(v, d), c = vv - 1296.0;
                    double disc = b * b - 4.0 * c;
                    if (disc >= 0.0) {
                        double root = sqrt(disc);
                        double r1 = (-b - root) * 0.5, r2 = (-b + root) * 0.5;
                        dist = r1 >= 0.0 ? r1 : (r2 >= 0.0 ? r2 : INFINITY);
                    }
                }
                if (dist < best && dist <= ray_length) { best = dist; goal_seen = 1; }
            }
            best = fmin(best, ray_length);
            double reading = clamp((ray_length - best) * inv_ray_length, 0.0, 1.0);
            if (goal_seen) reading = -reading;
            turn_signal += w_turn[r] * reading;
            speed_signal += w_speed[r] * reading;
        }
        double steering = tanh(turn_signal);
        speed_signal = clamp(speed_signal, -8.0, 8.0);
        double speed = 60.0 + 150.0 / (1.0 + exp(-speed_signal));
        double2 target = waypoints[wp];
        double2 delta = target - pos;
        double distance = hypot(delta.x, delta.y);
        int arriving = !goal_enabled && distance <= 18.0;
        double next_heading = arriving ? heading : heading + steering * 2.8 / 60.0;
        double2 dest;
        double travel;
        if (arriving) {
            dest = target;
            travel = distance;
        } else {
            travel = speed / 60.0;
            dest = pos + (double2)(cos(next_heading), sin(next_heading)) * travel;
        }

        if (!segment_clear_gpu(pos, dest, 12.0, bounds, nobs, types, geom, vcounts, verts)) {
            heading = next_heading;
            outcome = 2;
            __global double *a_dst = actions_out + a_base + a_rows * 2;
            a_dst[0] = steering; a_dst[1] = speed;
            ++a_rows;
            break;
        }

        double nearest_start = cached_clearance >= -1e100
            ? cached_clearance
            : gb_point_clearance(pos, bounds, nobs, recharge_at_walls, types, geom, vcounts, verts);
        double nearest_end = gb_point_clearance(dest, bounds, nobs, recharge_at_walls, types, geom, vcounts, verts);

        double rate0 = (nearest_start > 0.0 && nearest_start < charge_range)
            ? 30.0 * recharge_multiplier * (1.0 - nearest_start / charge_range) : 0.0;
        double rate1 = (nearest_end > 0.0 && nearest_end < charge_range)
            ? 30.0 * recharge_multiplier * (1.0 - nearest_end / charge_range) : 0.0;
        double requested = ((rate0 + rate1) * 0.5) / 60.0;
        double move_cost = travel * movement_cost;
        double total_cost = move_cost + detector_cost;
        double net = total_cost - requested;
        int path_record = 0;
        if (net >= fuel && net > 0.0) {
            double fraction = fmax(0.0, fuel / net);
            dest = pos + (dest - pos) * fraction;
            double consumed = total_cost * fraction;
            double recharge = requested * fraction;
            fuel_consumed += consumed;
            fuel_recharged += recharge;
            detector_fuel_consumed += detector_cost * fraction;
            fuel = fmax(0.0, fuel - consumed + recharge);
            heading = next_heading;
            outcome = 3;
            path_record = 1;
            cached_clearance = -2e100;
        } else {
            double accepted = fmin(requested, fmax(0.0, capacity - (fuel - total_cost)));
            fuel_consumed += total_cost;
            fuel_recharged += accepted;
            detector_fuel_consumed += detector_cost;
            fuel = fmin(capacity, fmax(0.0, fuel - total_cost + accepted));
            cached_clearance = nearest_end;
            if (arriving) {
                ++wp;
                path_record = (dest.x != last_rec.x || dest.y != last_rec.y);
                if (wp >= nwaypoints) outcome = 1;
            } else {
                heading = next_heading;
                if (hypot(dest.x - last_rec.x, dest.y - last_rec.y) >= 3.0)
                    path_record = 1;
            }
        }
        pos = dest;
        if (goal_enabled) {
            peak_overlap = fmax(peak_overlap, gb_goal_overlap(pos, goal));
            if (outcome == 0 && hypot(pos.x - goal.x, pos.y - goal.y) <= 24.0) outcome = 1;
        }
        __global double *a_dst = actions_out + a_base + a_rows * 2;
        a_dst[0] = steering; a_dst[1] = speed;
        ++a_rows;
        if (path_record) {
            last_rec = pos;
            __global double *p_dst = paths_out + p_base + p_rows * 5;
            p_dst[0] = pos.x; p_dst[1] = pos.y; p_dst[2] = heading; p_dst[3] = fuel; p_dst[4] = (double)steps;
            ++p_rows;
            if (use_gpu_cov) {
                gb_mark_cell(pos, bounds, grid_cols, steps, visited, &unique_cells, &last_discovery);
            }
        }
        if (outcome == 0 && steps >= step_limit) outcome = 4;
        if (outcome != 0) break;
    }

    if (use_gpu_cov) {
        // Match _path_points_with_steps: include terminal pos at episode end if not already last_rec.
        if (outcome != 0 && (pos.x != last_rec.x || pos.y != last_rec.y)) {
            gb_mark_cell(pos, bounds, grid_cols, steps, visited, &unique_cells, &last_discovery);
        }
        const int cb = i * 16;
        for (int k = 0; k < 16; ++k) cov_bits[cb + k] = visited[k];
    }

    // Write episode state back to global memory once per chunk.
    state[s] = pos.x; state[s + 1] = pos.y; state[s + 2] = heading; state[s + 3] = fuel;
    state[s + 4] = fuel_consumed; state[s + 5] = fuel_recharged; state[s + 6] = detector_fuel_consumed;
    state[s + 7] = last_rec.x; state[s + 8] = last_rec.y; state[s + 9] = peak_overlap;
    state[s + 10] = cached_clearance;
    istate[q] = steps; istate[q + 1] = wp; istate[q + 2] = outcome;
    istate[q + 3] = unique_cells; istate[q + 4] = last_discovery;
    action_written[i] = a_rows;
    path_written[i] = p_rows;
}
"""
