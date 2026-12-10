"""Resident OpenCL simulation kernel used by the optional GPU evaluator.

Implements full v8 parity with the CPU engine:
- Split 3-channel raycasting (obstacle, goal, active food) with obstacle-only occlusion
  and per-ray lengths
- Universal 3-input proprioception (fuel_frac, charge_rate_norm, speed_frac)
- Linear (6*n+8), MLP (24*n+50), and Recurrent (18*n+74) brains
- Speed-drag + basal + proportional ray-length detector fuel economy and trapezoidal proximity charging
- Per-agent collectible/respawning food node state (up to 64 nodes)
- Bilinearly interpolated geodesic progress tracking
- Batched multi-trial spawn-jitter evaluation in a single kernel dispatch
- Unified FP32 default (GB_USE_FP64=0) or optional FP64 (GB_USE_FP64=1) via `real` typedefs
"""

MAX_WEIGHTS = 832
STATE_STRIDE = 15
ISTATE_STRIDE = 7

OPENCL_SIMULATION = r"""
inline real gb_goal_overlap_dist(real d) {
    if (d >= (real)48.0) return (real)0.0;
    if (d <= (real)24.0) return (real)1.0;
    real d2 = d * d;
    real a = acos(gb_clamp((d2 - (real)1152.0) / ((real)24.0 * d), (real)-1.0, (real)1.0));
    real b = acos(gb_clamp((d2 + (real)1152.0) / ((real)72.0 * d), (real)-1.0, (real)1.0));
    real lens = sqrt(gb_max((real)0.0, (-d + (real)48.0) * (d - (real)24.0) * (d + (real)24.0) * (d + (real)48.0)));
    return gb_clamp(((real)144.0 * a + (real)1296.0 * b - (real)0.5 * lens) / ((real)3.14159265358979323846 * (real)144.0), (real)0.0, (real)1.0);
}

inline real gb_point_clearance(real2 p, real4 bounds, real charge_range,
                               int nobs, int recharge_at_walls,
                               __global const int *types,
                               __global const real4 *geom,
                               __global const real4 *aabb,
                               __global const int *vcounts,
                               __global const real2 *verts) {
    real nearest = INFINITY;
    real max_range = charge_range + (real)12.0;
    for (int o = 0; o < nobs; ++o) {
        real c = shape_clearance_gpu(p, max_range, o, types, geom, aabb, vcounts, verts) - (real)12.0;
        if (c < nearest) nearest = c;
    }
    if (recharge_at_walls) {
        real wx = gb_min(p.x - bounds.x, bounds.z - p.x);
        real wy = gb_min(p.y - bounds.y, bounds.w - p.y);
        real w = gb_min(wx, wy) - (real)12.0;
        if (w < nearest) nearest = w;
    }
    return nearest;
}

inline void gb_mark_cell_global(real2 p, real4 bounds, int grid_cols, int step,
                                __global ulong *visited, int *unique_cells,
                                int *last_discovery) {
    int col = (int)floor((p.x - bounds.x) / (real)30.0);
    int row = (int)floor((p.y - bounds.y) / (real)30.0);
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

inline real gb_geodesic_progress(real2 pos, real4 bounds,
                                 __global const real *geo_dist,
                                 int geo_cols, int geo_rows,
                                 real geo_cell, real geo_start) {
    if (geo_start <= (real)1e-6) return (real)0.0;
    real gx = (pos.x - bounds.x) / geo_cell - (real)0.5;
    real gy = (pos.y - bounds.y) / geo_cell - (real)0.5;
    int c0 = clamp((int)floor(gx), 0, geo_cols - 1);
    int r0 = clamp((int)floor(gy), 0, geo_rows - 1);
    int c1 = min(geo_cols - 1, c0 + 1);
    int r1 = min(geo_rows - 1, r0 + 1);
    real fx = gb_clamp(gx - (real)c0, (real)0.0, (real)1.0);
    real fy = gb_clamp(gy - (real)r0, (real)0.0, (real)1.0);
    real vals[4];
    vals[0] = geo_dist[r0 * geo_cols + c0];
    vals[1] = geo_dist[r0 * geo_cols + c1];
    vals[2] = geo_dist[r1 * geo_cols + c0];
    vals[3] = geo_dist[r1 * geo_cols + c1];
    real ws[4];
    ws[0] = ((real)1.0 - fx) * ((real)1.0 - fy);
    ws[1] = fx * ((real)1.0 - fy);
    ws[2] = ((real)1.0 - fx) * fy;
    ws[3] = fx * fy;
    real weighted = (real)0.0;
    real total_w = (real)0.0;
    for (int k = 0; k < 4; ++k) {
        if (vals[k] < (real)1e8 && ws[k] > (real)0.0) {
            weighted += vals[k] * ws[k];
            total_w += ws[k];
        }
    }
    real val;
    if (total_w > (real)1e-12) {
        val = weighted / total_w;
    } else {
        val = (real)1e9;
        for (int k = 0; k < 4; ++k) {
            if (vals[k] < (real)1e8 && vals[k] < val) val = vals[k];
        }
    }
    if (val >= (real)1e8) return (real)0.0;
    return gb_clamp((real)1.0 - val / geo_start, (real)0.0, (real)1.0);
}

__kernel void simulate_chunk(
    __global const int *active_indices, int active_count,
    int active_primary_count, int active_path_count, int primary_count,
    __global real *state, __global int *istate,
    __global ulong *cov_bits, int grid_cols, int use_gpu_cov, int spawn_clear,
    __global const real *ray_angles, __global const real *ray_lengths,
    __global const int *counts,
    __global const int *brain_modes, __global const real *weights,
    __global real *hidden_state,
    __global const real4 *food_geom, __global const int *food_respawn, int nfood,
    __global int *food_cooldowns, __global ulong *food_masks,
    __global const real *geo_dist, int geo_cols, int geo_rows, real geo_cell, real geo_start,
    __global const int *types,
    __global const real4 *geom, __global const real4 *aabb,
    __global const int *vcounts, __global const real2 *verts,
    int nobs, real4 bounds,
    __global const real2 *waypoints, int nwaypoints, int step_limit, int goal_enabled,
    real capacity, real movement_cost, real recharge_multiplier,
    real max_charge_per_second, real charge_range, int recharge_at_walls,
    real basal_cost_per_second, real speed_drag_exponent,
    real sensing_cost, real ray_length, int chunk_steps,
    __global real2 *actions_out, __global real4 *paths_out,
    __global int *path_steps_out,
    __global int *action_written, __global int *path_written)
{
    const int tid = get_global_id(0);
    if (tid >= active_count) return;
    const int i = active_indices[tid];
    const int record_actions = tid < active_primary_count;
    const int record_paths = tid < active_path_count;
    const int s = i * 15;
    const int q = i * 7;
    if (record_actions) action_written[tid] = 0;
    if (record_paths) path_written[tid] = 0;
    int outcome = istate[q + 2];
    if (outcome != 0) return;

    int g_idx = i;
    while (g_idx >= primary_count) g_idx -= primary_count;

    const int n = counts[g_idx];
    const int brain_mode = brain_modes[g_idx];
    const __global real *w = weights + g_idx * 832;
    const real2 goal = waypoints[nwaypoints - 1];
    const real inv_base_ray_length = (real)1.0 / ray_length;
    const real inv_capacity = capacity > (real)0.0 ? (real)1.0 / capacity : (real)0.0;
    real ray_cost_units = (real)0.0;
    {
        int rl_idx = g_idx;
        for (int r = 0; r < n; ++r) {
            ray_cost_units += ray_lengths[rl_idx] * inv_base_ray_length;
            rl_idx += primary_count;
        }
    }
    const real detector_cost = ray_cost_units * sensing_cost / (real)60.0;
    const real basal_cost = basal_cost_per_second / (real)60.0;
    const int can_recharge = recharge_multiplier > (real)0.0 && charge_range > (real)0.0;

    real h_prev[6];
    if (brain_mode == 2) {
        const int hb = i * 6;
        for (int k = 0; k < 6; ++k) h_prev[k] = hidden_state[hb + k];
    }

    int food_cd[64];
    const int fb = i * 64;
    ulong food_unique_mask = (ulong)0;
    if (nfood > 0) {
        for (int f = 0; f < nfood; ++f) {
            food_cd[f] = food_cooldowns[fb + f];
        }
        food_unique_mask = food_masks[i];
    }

    // Load episode state into registers once per chunk.
    real2 pos = (real2)(state[s], state[s + 1]);
    real heading = state[s + 2];
    real fuel = state[s + 3];
    real fuel_consumed = state[s + 4];
    real fuel_recharged = state[s + 5];
    real detector_fuel_consumed = state[s + 6];
    real2 last_rec = (real2)(state[s + 7], state[s + 8]);
    real peak_overlap = state[s + 9];
    real cached_clearance = state[s + 10];
    real peak_geo = state[s + 11];
    real charge_rate = state[s + 12];
    real current_speed = state[s + 13];
    real food_fuel_gained = state[s + 14];

    int steps = istate[q];
    int wp = istate[q + 1];
    int unique_cells = istate[q + 3];
    int last_discovery = istate[q + 4];
    int food_collected_count = istate[q + 5];
    int food_unique_count = istate[q + 6];

    __global ulong *visited = cov_bits + i * 16;
    if (use_gpu_cov && steps == 0 && spawn_clear) {
        gb_mark_cell_global(pos, bounds, grid_cols, 0, visited, &unique_cells, &last_discovery);
    }

    int a_rows = 0;
    int p_rows = 0;

    for (int slot = 0; slot < chunk_steps; ++slot) {
        if (steps >= step_limit) { outcome = 4; break; }
        if (fuel <= (real)0.0) { outcome = 3; break; }
        ++steps;

        // Tick respawning food cooldowns before sensing & movement.
        if (nfood > 0) {
            for (int f = 0; f < nfood; ++f) {
                if (food_cd[f] > 0) --food_cd[f];
            }
        }

        if (!goal_enabled && wp >= nwaypoints) { outcome = 1; break; }

        // Proprioception inputs matching simulation.py::_compute_action
        real fuel_frac = fuel * inv_capacity;
        real charge_norm = gb_clamp(charge_rate / (real)15.0, (real)0.0, (real)1.0);
        real speed_frac = gb_clamp((current_speed - (real)15.0) / (real)195.0, (real)0.0, (real)1.0);

        // Split 3-channel raycasting + brain inference
        real turn_signal = (real)0.0;
        real speed_signal = (real)0.0;
        real h_acc[8];
        const int lin_stride = 3 * n + 4;
        if (brain_mode == 0) {
            turn_signal = w[0];
            speed_signal = w[lin_stride];
        } else if (brain_mode == 1) {
            for (int k = 0; k < 8; ++k) h_acc[k] = w[k];
        } else {
            for (int k = 0; k < 6; ++k) h_acc[k] = w[k];
        }

        int r_idx = g_idx;
        for (int r = 0; r < n; ++r) {
            real wa = heading + ray_angles[r_idx];
            real rlen = ray_lengths[r_idx];
            real inv_rlen = (real)1.0 / rlen;
            real2 d = (real2)(cos(wa), sin(wa));
            int parallel_x = fabs(d.x) < REAL_EPS;
            int parallel_y = fabs(d.y) < REAL_EPS;
            real2 inv_d = (real2)(parallel_x ? (real)0.0 : (real)1.0 / d.x,
                                  parallel_y ? (real)0.0 : (real)1.0 / d.y);

            // Channel 1: Obstacle & wall proximity
            real obs_best = bounds_exit_r(pos, d, bounds, rlen);
            for (int o = 0; o < nobs; ++o) {
                obs_best = ray_distance_r(pos, d, inv_d, parallel_x, parallel_y,
                                          obs_best, o, types, geom, aabb, vcounts, verts);
            }
            real obs_prox = gb_clamp((rlen - obs_best) * inv_rlen, (real)0.0, (real)1.0);
            real limit = obs_best;

            // Channel 2: Goal platform proximity (occluded only by obstacles/walls)
            real goal_prox = (real)0.0;
            if (goal_enabled) {
                real gd = ray_circle_sensor_r(pos, d, goal, (real)1296.0, limit);
                if (gd <= limit) {
                    goal_prox = gb_clamp((rlen - gd) * inv_rlen, (real)0.0, (real)1.0);
                }
            }

            // Channel 3: Nearest active food node proximity (occluded only by obstacles/walls)
            real food_prox = (real)0.0;
            if (nfood > 0) {
                real food_best = REAL_HUGE;
                for (int f = 0; f < nfood; ++f) {
                    if (food_cd[f] != 0) continue;
                    real4 fg = food_geom[f];
                    real fd = ray_circle_sensor_r(pos, d, fg.xy, fg.z * fg.z, limit);
                    if (fd <= limit && fd < food_best) {
                        food_best = fd;
                    }
                }
                if (food_best <= limit) {
                    food_prox = gb_clamp((rlen - food_best) * inv_rlen, (real)0.0, (real)1.0);
                }
            }

            if (brain_mode == 0) {
                const int ti = 1 + r * 3;
                const int si = lin_stride + 1 + r * 3;
                turn_signal += w[ti] * obs_prox + w[ti + 1] * goal_prox + w[ti + 2] * food_prox;
                speed_signal += w[si] * obs_prox + w[si + 1] * goal_prox + w[si + 2] * food_prox;
            } else if (brain_mode == 1) {
                const int b0 = 8 + r * 24;
                const int b1 = b0 + 8;
                const int b2 = b1 + 8;
                for (int k = 0; k < 8; ++k) {
                    h_acc[k] += w[b0 + k] * obs_prox + w[b1 + k] * goal_prox + w[b2 + k] * food_prox;
                }
            } else {
                const int b0 = 6 + r * 18;
                const int b1 = b0 + 6;
                const int b2 = b1 + 6;
                for (int k = 0; k < 6; ++k) {
                    h_acc[k] += w[b0 + k] * obs_prox + w[b1 + k] * goal_prox + w[b2 + k] * food_prox;
                }
            }
            r_idx += primary_count;
        }

        if (brain_mode == 0) {
            const int tp = 1 + 3 * n;
            const int sp = lin_stride + 1 + 3 * n;
            turn_signal += w[tp] * fuel_frac + w[tp + 1] * charge_norm + w[tp + 2] * speed_frac;
            speed_signal += w[sp] * fuel_frac + w[sp + 1] * charge_norm + w[sp + 2] * speed_frac;
        } else if (brain_mode == 1) {
            const int wp_off = 8 + 24 * n;
            const int out_off = wp_off + 24;
            turn_signal = w[out_off];
            speed_signal = w[out_off + 9];
            for (int k = 0; k < 8; ++k) {
                real acc = h_acc[k] + w[wp_off + k] * fuel_frac
                         + w[wp_off + 8 + k] * charge_norm
                         + w[wp_off + 16 + k] * speed_frac;
                real hv = tanh(acc);
                turn_signal += w[out_off + 1 + k] * hv;
                speed_signal += w[out_off + 10 + k] * hv;
            }
        } else {
            const int wp_off = 6 + 18 * n;
            const int wrec_off = wp_off + 18;
            const int out_off = wrec_off + 36;
            turn_signal = w[out_off];
            speed_signal = w[out_off + 7];
            real h_new[6];
            for (int k = 0; k < 6; ++k) {
                real acc = h_acc[k] + w[wp_off + k] * fuel_frac
                         + w[wp_off + 6 + k] * charge_norm
                         + w[wp_off + 12 + k] * speed_frac;
                const int row_off = wrec_off + k * 6;
                for (int j = 0; j < 6; ++j) acc += w[row_off + j] * h_prev[j];
                h_new[k] = tanh(acc);
                turn_signal += w[out_off + 1 + k] * h_new[k];
                speed_signal += w[out_off + 8 + k] * h_new[k];
            }
            for (int k = 0; k < 6; ++k) h_prev[k] = h_new[k];
        }

        real steering = gb_clamp(tanh(turn_signal), (real)-1.0, (real)1.0);
        speed_signal = gb_clamp(speed_signal, (real)-8.0, (real)8.0);
        real speed = gb_clamp((real)15.0 + (real)195.0 / ((real)1.0 + exp(-speed_signal)), (real)0.0, (real)210.0);
        current_speed = speed;

        int arriving = 0;
        real2 target = (real2)((real)0.0, (real)0.0);
        real distance = (real)0.0;
        if (!goal_enabled) {
            target = waypoints[wp];
            real2 tdiff = target - pos;
            distance = sqrt(dot(tdiff, tdiff));
            arriving = distance <= (real)18.0;
        }
        real next_heading = arriving ? heading : heading + steering * ((real)2.8 / (real)60.0);
        real2 dest;
        real travel;
        if (arriving) {
            dest = target;
            travel = distance;
        } else {
            dest = pos + (real2)(cos(next_heading), sin(next_heading)) * (speed / (real)60.0);
            real2 ddiff = dest - pos;
            travel = sqrt(dot(ddiff, ddiff));
        }

        if (!segment_clear_gpu(pos, dest, (real)12.0, bounds, nobs, types, geom, aabb, vcounts, verts)) {
            heading = next_heading;
            outcome = 2;
            if (record_actions) {
                actions_out[a_rows * active_primary_count + tid] = (real2)(steering, speed);
                ++a_rows;
            }
            break;
        }

        // Coupled fuel economy: trapezoidal charging + speed-drag + basal + detector drain
        real cur_charge_rate = (real)0.0;
        real nearest_end = -REAL_HUGE;
        if (can_recharge) {
            real nearest_start = cached_clearance >= -REAL_HUGE * (real)0.5
                ? cached_clearance
                : gb_point_clearance(pos, bounds, charge_range, nobs, recharge_at_walls,
                                     types, geom, aabb, vcounts, verts);
            nearest_end = gb_point_clearance(dest, bounds, charge_range, nobs, recharge_at_walls,
                                             types, geom, aabb, vcounts, verts);
            real rate0 = (nearest_start > (real)0.0 && nearest_start < charge_range)
                ? max_charge_per_second * recharge_multiplier * ((real)1.0 - nearest_start / charge_range) : (real)0.0;
            real rate1 = (nearest_end > (real)0.0 && nearest_end < charge_range)
                ? max_charge_per_second * recharge_multiplier * ((real)1.0 - nearest_end / charge_range) : (real)0.0;
            cur_charge_rate = (rate0 + rate1) * (real)0.5;
        }
        charge_rate = cur_charge_rate;
        real requested = cur_charge_rate / (real)60.0;
        real speed_ratio = travel > (real)0.0
            ? gb_clamp((travel * (real)60.0) / (real)210.0, (real)0.0, (real)1.0)
            : (real)0.0;
        real drag_factor;
        if (speed_drag_exponent == (real)0.0) {
            drag_factor = (real)1.0;
        } else if (speed_drag_exponent == (real)2.0) {
            drag_factor = (real)0.55 + (real)0.85 * (speed_ratio * speed_ratio);
        } else if (speed_drag_exponent == (real)1.0) {
            drag_factor = (real)0.55 + (real)0.85 * speed_ratio;
        } else {
            drag_factor = (real)0.55 + (real)0.85 * (speed_ratio > (real)0.0 ? pow(speed_ratio, speed_drag_exponent) : (real)0.0);
        }
        real move_cost = travel * movement_cost * drag_factor;
        real total_cost = move_cost + detector_cost + basal_cost;
        real net = total_cost - requested;
        int path_record = 0;

        if (net >= fuel && net > (real)0.0) {
            real fraction = gb_max((real)0.0, fuel / net);
            dest = pos + (dest - pos) * fraction;
            real consumed = total_cost * fraction;
            real recharge = requested * fraction;
            fuel_consumed += consumed;
            fuel_recharged += recharge;
            detector_fuel_consumed += detector_cost * fraction;
            fuel = gb_max((real)0.0, fuel - consumed + recharge);
            heading = next_heading;
            outcome = 3;
            path_record = 1;
            cached_clearance = -REAL_HUGE;
            pos = dest;
        } else {
            real accepted = gb_min(requested, gb_max((real)0.0, capacity - (fuel - total_cost)));
            fuel_consumed += total_cost;
            fuel_recharged += accepted;
            detector_fuel_consumed += detector_cost;
            fuel = gb_min(capacity, gb_max((real)0.0, fuel - total_cost + accepted));
            cached_clearance = nearest_end;
            pos = dest;

            // Collect active food nodes overlapped by the agent body (before path recording).
            if (nfood > 0) {
                for (int f = 0; f < nfood; ++f) {
                    if (food_cd[f] != 0) continue;
                    real4 fg = food_geom[f];
                    real2 fdiff = pos - fg.xy;
                    real rsum = (real)12.0 + fg.z;
                    if (dot(fdiff, fdiff) <= rsum * rsum) {
                        real gained = gb_min(fg.w, gb_max((real)0.0, capacity - fuel));
                        fuel = gb_min(capacity, fuel + gained);
                        fuel_recharged += gained;
                        food_fuel_gained += gained;
                        ++food_collected_count;
                        ulong bit = ((ulong)1) << f;
                        if ((food_unique_mask & bit) == 0) {
                            food_unique_mask |= bit;
                            ++food_unique_count;
                        }
                        int rsteps = food_respawn[f];
                        food_cd[f] = rsteps > 0 ? rsteps : -1;
                    }
                }
            }

            if (arriving) {
                ++wp;
                path_record = (dest.x != last_rec.x || dest.y != last_rec.y);
                if (wp >= nwaypoints) outcome = 1;
            } else {
                heading = next_heading;
                real2 rdiff = dest - last_rec;
                if (dot(rdiff, rdiff) >= (real)9.0) {
                    path_record = 1;
                }
            }
        }

        if (geo_start > (real)1e-6) {
            real gp_val = gb_geodesic_progress(pos, bounds, geo_dist, geo_cols, geo_rows, geo_cell, geo_start);
            if (gp_val > peak_geo) peak_geo = gp_val;
        }
        if (goal_enabled) {
            real2 gdiff = pos - goal;
            real gd = sqrt(dot(gdiff, gdiff));
            peak_overlap = gb_max(peak_overlap, gb_goal_overlap_dist(gd));
            if (outcome == 0 && gd <= (real)24.0) {
                outcome = 1;
                peak_geo = (real)1.0;
            }
        }

        if (record_actions) {
            actions_out[a_rows * active_primary_count + tid] = (real2)(steering, speed);
            ++a_rows;
        }
        if (path_record) {
            last_rec = pos;
            if (record_paths) {
                paths_out[p_rows * active_path_count + tid] = (real4)(pos.x, pos.y, heading, fuel);
                path_steps_out[p_rows * active_path_count + tid] = steps;
                ++p_rows;
            }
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
    if (nfood > 0) {
        for (int f = 0; f < nfood; ++f) {
            food_cooldowns[fb + f] = food_cd[f];
        }
        food_masks[i] = food_unique_mask;
    }

    state[s] = pos.x;
    state[s + 1] = pos.y;
    state[s + 2] = heading;
    state[s + 3] = fuel;
    state[s + 4] = fuel_consumed;
    state[s + 5] = fuel_recharged;
    state[s + 6] = detector_fuel_consumed;
    state[s + 7] = last_rec.x;
    state[s + 8] = last_rec.y;
    state[s + 9] = peak_overlap;
    state[s + 10] = cached_clearance;
    state[s + 11] = peak_geo;
    state[s + 12] = charge_rate;
    state[s + 13] = current_speed;
    state[s + 14] = food_fuel_gained;

    istate[q] = steps;
    istate[q + 1] = wp;
    istate[q + 2] = outcome;
    istate[q + 3] = unique_cells;
    istate[q + 4] = last_discovery;
    istate[q + 5] = food_collected_count;
    istate[q + 6] = food_unique_count;

    if (record_actions) action_written[tid] = a_rows;
    if (record_paths) path_written[tid] = p_rows;
}
"""
