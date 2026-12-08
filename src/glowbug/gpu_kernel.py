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

double gb_goal_overlap(double2 pos, double2 goal) {
    double d = hypot(pos.x-goal.x, pos.y-goal.y);
    if (d >= 48.0) return 0.0;
    if (d <= 24.0) return 1.0;
    double a = acos(clamp((d*d+144.0-1296.0)/(24.0*d), -1.0, 1.0));
    double b = acos(clamp((d*d+1296.0-144.0)/(72.0*d), -1.0, 1.0));
    double lens = sqrt(fmax(0.0, (-d+48.0)*(d-24.0)*(d+24.0)*(d+48.0)));
    return clamp((144.0*a+1296.0*b-0.5*lens)/(3.14159265358979323846*144.0), 0.0, 1.0);
}

__kernel void simulate_chunk(
    __global double *state, __global int *istate,
    __global const double *angles, __global const int *counts,
    __global const double *weights, __global const int *types,
    __global const double *geom, __global const int *vcounts,
    __global const double2 *verts, int nobs, double4 bounds,
    __global const double2 *waypoints, int nwaypoints, int step_limit, int goal_enabled,
    double capacity, double movement_cost, double recharge_multiplier,
    double charge_range, int recharge_at_walls, double sensing_cost,
    double ray_length, int chunk_steps, __global double *trace,
    __global int *written)
{
    const int i = get_global_id(0);
    const int s = i * 10;
    const int q = i * 3;
    const int n = counts[i];
    double2 goal = waypoints[nwaypoints-1];
    int rows = 0;
    written[i] = 0;
    if (istate[q + 2] != 0) return;

    for (int slot = 0; slot < chunk_steps; ++slot) {
        double2 pos = (double2)(state[s], state[s + 1]);
        double heading = state[s + 2];
        double fuel = state[s + 3];
        int steps = istate[q];
        int wp = istate[q + 1];
        if (steps >= step_limit) { istate[q + 2] = 4; break; }
        if (fuel <= 0.0) { istate[q + 2] = 3; break; }
        ++steps;
        istate[q] = steps;
        if (wp >= nwaypoints) { istate[q + 2] = 1; break; }

        double turn_signal = weights[i * 66];
        double speed_signal = weights[i * 66 + 33];
        for (int r = 0; r < n; ++r) {
            double a = heading + angles[i * 32 + r];
            double2 d = (double2)(cos(a), sin(a));
            double best = bounds_exit_gpu(pos, d, bounds);
            for (int o = 0; o < nobs; ++o) {
                double hit = ray_distance_gpu(pos, d, o, types, geom, vcounts, verts);
                best = fmin(best, hit);
            }
            int goal_seen = 0;
            if (goal_enabled) {
                double2 v = pos-goal;
                double dist = INFINITY;
                if (dot(v,v) <= 1296.0) dist = 0.0;
                else {
                    double b = 2.0*dot(v,d), c = dot(v,v)-1296.0;
                    double disc = b*b-4.0*c;
                    if (disc >= 0.0) {
                        double root = sqrt(disc), a = (-b-root)/2.0, z = (-b+root)/2.0;
                        dist = a >= 0.0 ? a : z >= 0.0 ? z : INFINITY;
                    }
                }
                if (dist < best && dist <= ray_length) {best = dist; goal_seen = 1;}
            }
            best = fmin(best, ray_length);
            double reading = clamp((ray_length - best) / ray_length, 0.0, 1.0);
            if (goal_seen) reading = -reading;
            turn_signal += weights[i * 66 + 1 + r] * reading;
            speed_signal += weights[i * 66 + 34 + r] * reading;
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
            state[s + 2] = next_heading;
            istate[q + 2] = 2;
            __global double *t = trace + (i * chunk_steps + rows) * 8;
            t[0] = pos.x; t[1] = pos.y; t[2] = next_heading; t[3] = fuel;
            t[4] = steering; t[5] = speed; t[6] = 0.0; t[7] = 0.0;
            ++rows;
            break;
        }

        // CPU commits the action heading before applying fuel, even when fuel
        // runs out partway through the move.
        state[s + 2] = next_heading;

        double nearest_start = INFINITY, nearest_end = INFINITY;
        for (int o = 0; o < nobs; ++o) {
            nearest_start = fmin(nearest_start, shape_clearance_gpu(pos, o, types, geom, vcounts, verts) - 12.0);
            nearest_end = fmin(nearest_end, shape_clearance_gpu(dest, o, types, geom, vcounts, verts) - 12.0);
        }
        if (recharge_at_walls) {
            double4 wall = (double4)(pos.x - bounds.x, bounds.z - pos.x,
                                     pos.y - bounds.y, bounds.w - pos.y);
            double4 wall2 = (double4)(dest.x - bounds.x, bounds.z - dest.x,
                                      dest.y - bounds.y, bounds.w - dest.y);
            nearest_start = fmin(nearest_start, fmin(fmin(wall.x, wall.y), fmin(wall.z, wall.w)) - 12.0);
            nearest_end = fmin(nearest_end, fmin(fmin(wall2.x, wall2.y), fmin(wall2.z, wall2.w)) - 12.0);
        }
        double rate0 = (nearest_start > 0.0 && nearest_start < charge_range)
            ? 30.0 * recharge_multiplier * (1.0 - nearest_start / charge_range) : 0.0;
        double rate1 = (nearest_end > 0.0 && nearest_end < charge_range)
            ? 30.0 * recharge_multiplier * (1.0 - nearest_end / charge_range) : 0.0;
        double requested = ((rate0 + rate1) * 0.5) / 60.0;
        double move_cost = travel * movement_cost;
        double detector_cost = n * sensing_cost / 60.0;
        double total_cost = move_cost + detector_cost;
        double net = total_cost - requested;
        int path_record = 0;
        if (net >= fuel && net > 0.0) {
            double fraction = fmax(0.0, fuel / net);
            dest = pos + (dest - pos) * fraction;
            double consumed = total_cost * fraction;
            double recharge = requested * fraction;
            state[s + 4] += consumed;
            state[s + 5] += recharge;
            state[s + 6] += detector_cost * fraction;
            fuel = fmax(0.0, fuel - consumed + recharge);
            istate[q + 2] = 3;
            path_record = 1;
        } else {
            double accepted = fmin(requested, fmax(0.0, capacity - (fuel - total_cost)));
            state[s + 4] += total_cost;
            state[s + 5] += accepted;
            state[s + 6] += detector_cost;
            fuel = fmin(capacity, fmax(0.0, fuel - total_cost + accepted));
            if (arriving) {
                state[s + 2] = heading;
                ++wp;
                istate[q + 1] = wp;
                path_record = (dest.x != state[s + 7] || dest.y != state[s + 8]);
                if (wp >= nwaypoints) istate[q + 2] = 1;
            } else {
                state[s + 2] = next_heading;
                if (hypot(dest.x - state[s + 7], dest.y - state[s + 8]) >= 3.0)
                    path_record = 1;
            }
        }
        state[s] = dest.x; state[s + 1] = dest.y; state[s + 3] = fuel;
        if (goal_enabled) {
            state[s+9] = fmax(state[s+9], gb_goal_overlap(dest, goal));
            if (istate[q+2] == 0 && hypot(dest.x-goal.x, dest.y-goal.y) <= 24.0) istate[q+2] = 1;
        }
        if (path_record) { state[s + 7] = dest.x; state[s + 8] = dest.y; }
        __global double *t = trace + (i * chunk_steps + rows) * 8;
        t[0] = dest.x; t[1] = dest.y; t[2] = state[s + 2]; t[3] = fuel;
        t[4] = steering; t[5] = speed; t[6] = (double)path_record; t[7] = 0.0;
        ++rows;
        if (istate[q + 2] == 0 && steps >= step_limit) istate[q + 2] = 4;
        if (istate[q + 2] != 0) break;
    }
    written[i] = rows;
}
"""
