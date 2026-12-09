"""Resident OpenCL simulation kernel used by the optional GPU evaluator."""

OPENCL_SIMULATION = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline double gb_goal_overlap_dist(double d) {
    if (d >= 48.0) return 0.0;
    if (d <= 24.0) return 1.0;
    double d2 = d * d;
    double a = acos(clamp((d2 - 1152.0) / (24.0 * d), -1.0, 1.0));
    double b = acos(clamp((d2 + 1152.0) / (72.0 * d), -1.0, 1.0));
    double lens = sqrt(fmax(0.0, (-d + 48.0) * (d - 24.0) * (d + 24.0) * (d + 48.0)));
    return clamp((144.0 * a + 1296.0 * b - 0.5 * lens) / (3.14159265358979323846 * 144.0), 0.0, 1.0);
}

inline double gb_point_clearance(double2 p, double4 bounds, double charge_range,
                                 int nobs, int recharge_at_walls,
                                 __global const int *types,
                                 __global const double4 *geom_d,
                                 __global const double4 *aabb_d,
                                 __global const int *vcounts,
                                 __global const double2 *verts_d) {
    double nearest = INFINITY;
    double max_range = charge_range + 12.0;
    for (int o = 0; o < nobs; ++o) {
        double c = shape_clearance_gpu(p, max_range, o, types, geom_d, aabb_d, vcounts, verts_d) - 12.0;
        if (c < nearest) nearest = c;
    }
    if (recharge_at_walls) {
        double wx = fmin(p.x - bounds.x, bounds.z - p.x);
        double wy = fmin(p.y - bounds.y, bounds.w - p.y);
        double w = fmin(wx, wy) - 12.0;
        if (w < nearest) nearest = w;
    }
    return nearest;
}

inline void gb_mark_cell_global(double2 p, double4 bounds, int grid_cols, int step,
                                __global ulong *visited, int *unique_cells,
                                int *last_discovery) {
    int col = (int)floor((p.x - bounds.x) / 30.0);
    int row = (int)floor((p.y - bounds.y) / 30.0);
    if (col < 0 || row < 0 || col >= grid_cols) return;
    int bit_idx = row * grid_cols + col;
    if (bit_idx < 0 || bit_idx >= 1024) return;
    int word = bit_idx >> 6;
    ulong mask = ((ulong)1) << (bit_idx & 63);
    ulong cur = visited[word];
    if ((cur & mask) == 0) {
        visited[word] = cur | mask;
        ++(*unique_cells);
        if (*unique_cells > 1) {
            *last_discovery = step;
        }
    }
}

__kernel void simulate_chunk(
    __global const int *active_indices, int active_count, int n_stride,
    __global double *state, __global int *istate,
    __global ulong *cov_bits, int grid_cols, int use_gpu_cov, int spawn_clear,
    __global const float *ray_cos, __global const float *ray_sin,
    __global const int *counts,
    __global const float *turn_biases, __global const float *speed_biases,
    __global const float *w_turn, __global const float *w_speed,
    int brain_mode, __global const float *mlp_weights, __global float *hidden_state,
    __global const double *geo_dist, int geo_cols, int geo_rows, double geo_cell, double geo_start,
    __global const int *types,
    __global const float4 *geom_f, __global const float4 *aabb_f,
    __global const float2 *verts_f,
    __global const double4 *geom_d, __global const double4 *aabb_d,
    __global const int *vcounts, __global const double2 *verts_d,
    int nobs, double4 bounds, float4 bounds_f,
    __global const double2 *waypoints, int nwaypoints, int step_limit, int goal_enabled,
    double capacity, double movement_cost, double recharge_multiplier,
    double charge_range, int recharge_at_walls, double sensing_cost,
    double ray_length, int chunk_steps,
    __global float2 *actions_out, __global double4 *paths_out,
    __global int *path_steps_out,
    __global int *action_written, __global int *path_written)
{
    const int tid = get_global_id(0);
    if (tid >= active_count) return;
    const int i = active_indices[tid];
    const int s = i * 12;
    const int q = i * 5;
    action_written[tid] = 0;
    path_written[tid] = 0;
    int outcome = istate[q + 2];
    if (outcome != 0) return;

    const int n = counts[i];
    const double2 goal = waypoints[nwaypoints - 1];
    const float2 goal_f = (float2)((float)goal.x, (float)goal.y);
    const float ray_length_f = (float)ray_length;
    const float inv_ray_length_f = 1.0f / ray_length_f;
    const float inv_capacity_f = capacity > 0.0 ? (float)(1.0 / capacity) : 0.0f;
    const double detector_cost = n * sensing_cost / 60.0;
    const int can_recharge = recharge_multiplier > 0.0 && charge_range > 0.0;

    const float turn_bias = turn_biases[i];
    const float speed_bias = speed_biases[i];
    const __global float *mw = (brain_mode > 0) ? (mlp_weights + i * 300) : mlp_weights;
    float h_prev[6];
    if (brain_mode == 2) {
        const int hb = i * 6;
        for (int k = 0; k < 6; ++k) h_prev[k] = hidden_state[hb + k];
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
    double peak_geo = state[s + 11];
    int steps = istate[q];
    int wp = istate[q + 1];
    int unique_cells = istate[q + 3];
    int last_discovery = istate[q + 4];

    __global ulong *visited = cov_bits + i * 16;
    if (use_gpu_cov && steps == 0 && spawn_clear) {
        gb_mark_cell_global(pos, bounds, grid_cols, 0, visited, &unique_cells, &last_discovery);
    }

    int a_rows = 0;
    int p_rows = 0;

    for (int slot = 0; slot < chunk_steps; ++slot) {
        if (steps >= step_limit) { outcome = 4; break; }
        if (fuel <= 0.0) { outcome = 3; break; }
        ++steps;
        if (wp >= nwaypoints) { outcome = 1; break; }

        // FP32 sensor raycasting & reactive policy evaluation
        float turn_signal = turn_bias;
        float speed_signal = speed_bias;
        float h_acc[8];
        if (brain_mode == 1) {
            for (int k = 0; k < 8; ++k) h_acc[k] = mw[k];
        } else if (brain_mode == 2) {
            for (int k = 0; k < 6; ++k) h_acc[k] = mw[k];
        }
        float2 pos_f = (float2)((float)pos.x, (float)pos.y);
        float ch = cos((float)heading);
        float sh = sin((float)heading);
        int r_idx = i;
        for (int r = 0; r < n; ++r) {
            float ca = ray_cos[r_idx];
            float sa = ray_sin[r_idx];
            float2 d = (float2)(ch * ca - sh * sa, sh * ca + ch * sa);
            int parallel_x = fabs(d.x) < 1e-7f;
            int parallel_y = fabs(d.y) < 1e-7f;
            float2 inv_d = (float2)(parallel_x ? 0.0f : 1.0f / d.x,
                                    parallel_y ? 0.0f : 1.0f / d.y);
            float best = bounds_exit_f32(pos_f, d, bounds_f, ray_length_f);
            for (int o = 0; o < nobs; ++o) {
                best = ray_distance_f32(pos_f, d, inv_d, parallel_x, parallel_y,
                                        best, o, types, geom_f, aabb_f, vcounts, verts_f);
            }
            int goal_seen = 0;
            if (goal_enabled) {
                float2 v = pos_f - goal_f;
                float vv = dot(v, v);
                float dist = best;
                if (vv <= 1296.0f) {
                    dist = 0.0f;
                } else {
                    float b = dot(v, d);
                    if (b <= 0.0f) {
                        float disc = b * b - (vv - 1296.0f);
                        if (disc >= 0.0f) {
                            float t = -b - sqrt(disc);
                            if (t >= 0.0f && t < best) dist = t;
                        }
                    }
                }
                if (dist < best) {
                    best = dist;
                    goal_seen = 1;
                }
            }
            float reading = clamp((ray_length_f - best) * inv_ray_length_f, 0.0f, 1.0f);
            if (goal_seen) reading = -reading;
            if (brain_mode == 0) {
                turn_signal += w_turn[r_idx] * reading;
                speed_signal += w_speed[r_idx] * reading;
            } else if (brain_mode == 1) {
                const int base_w = 8 + r * 8;
                for (int k = 0; k < 8; ++k) h_acc[k] += mw[base_w + k] * reading;
            } else {
                const int base_w = 6 + r * 6;
                for (int k = 0; k < 6; ++k) h_acc[k] += mw[base_w + k] * reading;
            }
            r_idx += n_stride;
        }
        if (brain_mode == 1) {
            float fuel_frac = (float)fuel * inv_capacity_f;
            const int wf_off = 8 + n * 8;
            const int out_off = wf_off + 8;
            turn_signal = mw[out_off];
            speed_signal = mw[out_off + 9];
            for (int k = 0; k < 8; ++k) {
                float hv = tanh(h_acc[k] + mw[wf_off + k] * fuel_frac);
                turn_signal += mw[out_off + 1 + k] * hv;
                speed_signal += mw[out_off + 10 + k] * hv;
            }
        } else if (brain_mode == 2) {
            float fuel_frac = (float)fuel * inv_capacity_f;
            const int wf_off = 6 + n * 6;
            const int wrec_off = wf_off + 6;
            const int out_off = wrec_off + 36;
            turn_signal = mw[out_off];
            speed_signal = mw[out_off + 7];
            float h_new[6];
            for (int k = 0; k < 6; ++k) {
                float acc = h_acc[k] + mw[wf_off + k] * fuel_frac;
                const int row_off = wrec_off + k * 6;
                for (int j = 0; j < 6; ++j) acc += mw[row_off + j] * h_prev[j];
                h_new[k] = tanh(acc);
                turn_signal += mw[out_off + 1 + k] * h_new[k];
                speed_signal += mw[out_off + 8 + k] * h_new[k];
            }
            for (int k = 0; k < 6; ++k) h_prev[k] = h_new[k];
        }
        float steering_f = tanh(turn_signal);
        speed_signal = clamp(speed_signal, -8.0f, 8.0f);
        float speed_f = 60.0f + 150.0f / (1.0f + exp(-speed_signal));
        double steering = (double)steering_f;
        double speed = (double)speed_f;

        // FP64 physics step (matches CPU RecordedPolicy replay within <1e-11)
        int arriving = 0;
        double2 target = (double2)(0.0, 0.0);
        double distance = 0.0;
        if (!goal_enabled) {
            target = waypoints[wp];
            double2 delta = target - pos;
            distance = sqrt(dot(delta, delta));
            arriving = distance <= 18.0;
        }
        double next_heading = arriving ? heading : heading + steering * (2.8 / 60.0);
        double2 dest;
        double travel;
        if (arriving) {
            dest = target;
            travel = distance;
        } else {
            travel = speed / 60.0;
            dest = pos + (double2)(cos(next_heading), sin(next_heading)) * travel;
        }

        if (!segment_clear_gpu(pos, dest, 12.0, bounds, nobs, types, geom_d, aabb_d, vcounts, verts_d)) {
            heading = next_heading;
            outcome = 2;
            actions_out[a_rows * active_count + tid] = (float2)(steering_f, speed_f);
            ++a_rows;
            break;
        }

        double requested = 0.0;
        double nearest_end = -2e100;
        if (can_recharge) {
            double nearest_start = cached_clearance >= -1e100
                ? cached_clearance
                : gb_point_clearance(pos, bounds, charge_range, nobs, recharge_at_walls,
                                     types, geom_d, aabb_d, vcounts, verts_d);
            nearest_end = gb_point_clearance(dest, bounds, charge_range, nobs, recharge_at_walls,
                                             types, geom_d, aabb_d, vcounts, verts_d);
            double rate0 = (nearest_start > 0.0 && nearest_start < charge_range)
                ? 30.0 * recharge_multiplier * (1.0 - nearest_start / charge_range) : 0.0;
            double rate1 = (nearest_end > 0.0 && nearest_end < charge_range)
                ? 30.0 * recharge_multiplier * (1.0 - nearest_end / charge_range) : 0.0;
            requested = ((rate0 + rate1) * 0.5) / 60.0;
        }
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
                double2 lr = dest - last_rec;
                if (dot(lr, lr) >= 9.0)
                    path_record = 1;
            }
        }
        pos = dest;
        if (geo_start > 1e-6) {
            int gc = clamp((int)floor((pos.x - bounds.x) / geo_cell), 0, geo_cols - 1);
            int gr = clamp((int)floor((pos.y - bounds.y) / geo_cell), 0, geo_rows - 1);
            double gd_val = geo_dist[gr * geo_cols + gc];
            if (gd_val < 1e8) {
                double gp_val = clamp(1.0 - gd_val / geo_start, 0.0, 1.0);
                if (gp_val > peak_geo) peak_geo = gp_val;
            }
        }
        if (goal_enabled) {
            double2 gp = pos - goal;
            double gd = sqrt(dot(gp, gp));
            peak_overlap = fmax(peak_overlap, gb_goal_overlap_dist(gd));
            if (outcome == 0 && gd <= 24.0) { outcome = 1; peak_geo = 1.0; }
        }
        actions_out[a_rows * active_count + tid] = (float2)(steering_f, speed_f);
        ++a_rows;
        if (path_record) {
            last_rec = pos;
            paths_out[p_rows * active_count + tid] = (double4)(pos.x, pos.y, heading, fuel);
            path_steps_out[p_rows * active_count + tid] = steps;
            ++p_rows;
            if (use_gpu_cov) {
                gb_mark_cell_global(pos, bounds, grid_cols, steps, visited, &unique_cells, &last_discovery);
            }
        }
        if (outcome == 0 && steps >= step_limit) outcome = 4;
        if (outcome != 0) break;
    }

    if (use_gpu_cov) {
        if (outcome != 0 && (pos.x != last_rec.x || pos.y != last_rec.y)) {
            gb_mark_cell_global(pos, bounds, grid_cols, steps, visited, &unique_cells, &last_discovery);
        }
    }

    // Write episode state back to global memory once per chunk.
    if (brain_mode == 2) {
        const int hb = i * 6;
        for (int k = 0; k < 6; ++k) hidden_state[hb + k] = h_prev[k];
    }
    state[s] = pos.x; state[s + 1] = pos.y; state[s + 2] = heading; state[s + 3] = fuel;
    state[s + 4] = fuel_consumed; state[s + 5] = fuel_recharged; state[s + 6] = detector_fuel_consumed;
    state[s + 7] = last_rec.x; state[s + 8] = last_rec.y; state[s + 9] = peak_overlap;
    state[s + 10] = cached_clearance; state[s + 11] = peak_geo;
    istate[q] = steps; istate[q + 1] = wp; istate[q + 2] = outcome;
    istate[q + 3] = unique_cells; istate[q + 4] = last_discovery;
    action_written[tid] = a_rows;
    path_written[tid] = p_rows;
}
"""
