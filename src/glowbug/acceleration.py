"""Optional resident OpenCL evaluation with persistent, reusable GPU buffers."""
from __future__ import annotations

from math import ceil, hypot

_INSTALL = "Install GPU support with: .venv\\Scripts\\python -m pip install -e .[gpu]"
_STATE = None
_MAP_CACHE = {}
_TILE_CACHE = {}
_CHUNK_STEPS = 1024
_TILE_SIZE = 4096
_WORK_BUDGET = 512_000_000


def _step_work(config, genomes):
    """Bound dispatch work as custom maps and detector counts get larger."""
    from .geometry import Polygon
    edges = sum(len(shape.vertices) if isinstance(shape, Polygon) else 4
                for _, shape in config.map_definition.course.obstacles)
    rays = max((len(genome.ray_angles) for genome in genomes), default=1)
    return max(1, (rays + 8) * max(1, edges))


def _opencl():
    global _STATE
    if _STATE is not None:
        return _STATE, _STATE[5]
    try:
        import numpy as np
        import pyopencl as cl
        from .gpu_geometry import OPENCL_GEOMETRY
        from .gpu_kernel import OPENCL_SIMULATION
        devices = [d for p in cl.get_platforms() for d in p.get_devices()
                   if d.type & cl.device_type.GPU and "cl_khr_fp64" in d.extensions.split()]
        if not devices:
            return None, "No fp64-capable OpenCL GPU found. " + _INSTALL
        device = next((d for d in devices if "nvidia" in (d.vendor + d.name).lower()), devices[0])
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        source = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n" + OPENCL_GEOMETRY + OPENCL_SIMULATION
        program = cl.Program(ctx, source).build(options=["-cl-std=CL1.2"])
        kernel = cl.Kernel(program, "simulate_chunk")
        message = f"Resident OpenCL GPU simulation: {device.name} ({device.vendor})"
        _STATE = (np, cl, ctx, queue, device, message, program, kernel)
        return _STATE, message
    except Exception as error:
        return None, f"OpenCL GPU unavailable ({error}). {_INSTALL}"


def resolve_backend(requested):
    if requested not in ("cpu", "gpu"):
        raise ValueError("requested backend must be cpu or gpu")
    if requested == "cpu":
        return "cpu", "CPU evaluation requested"
    state, message = _opencl()
    return ("opencl", message) if state else ("cpu", message)


def _cached_map(runtime, map_definition):
    """Upload static course geometry and waypoints once per map definition."""
    key = id(map_definition)
    cached = _MAP_CACHE.get(key)
    if cached is not None and cached[0] == map_definition:
        return cached[1]
    np, cl, ctx, *_ = runtime
    from .fitness import GRID_SIZE
    from .geometry import Circle, Rect, shape_clearance
    from .simulation import AGENT_RADIUS
    course = map_definition.course
    obstacles = course.obstacles
    types = np.zeros(max(1, len(obstacles)), np.int32)
    geometry = np.zeros((max(1, len(obstacles)), 4), np.float64)
    counts_v = np.zeros(max(1, len(obstacles)), np.int32)
    vertices = np.zeros((max(1, len(obstacles)), 64, 2), np.float64)
    for index, (_, shape) in enumerate(obstacles):
        if isinstance(shape, Circle):
            types[index] = 2; geometry[index, :3] = shape.cx, shape.cy, shape.radius
        elif isinstance(shape, Rect):
            types[index] = 1; geometry[index] = shape.left, shape.top, shape.right, shape.bottom
        else:
            types[index] = 3; counts_v[index] = len(shape.vertices)
            vertices[index, :len(shape.vertices)] = shape.vertices
    waypoints = np.array(map_definition.waypoints, np.float64).reshape(-1, 2)
    if not len(waypoints):
        raise ValueError("GPU evaluation requires a validated map with a goal")
    mf = cl.mem_flags
    def upload(arr):
        return cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(arr))
    b_types = upload(types)
    b_geom = upload(geometry)
    b_vcounts = upload(counts_v)
    b_verts = upload(vertices)
    b_wps = upload(waypoints)
    bounds = cl.cltypes.make_double4(course.bounds.left, course.bounds.top, course.bounds.right, course.bounds.bottom)
    spawn_clear = not any(shape_clearance(map_definition.start, shape) < AGENT_RADIUS for _, shape in obstacles)
    grid_cols = max(1, int(ceil(course.bounds.width / GRID_SIZE)) + 1)
    grid_rows = max(1, int(ceil(course.bounds.height / GRID_SIZE)) + 1)
    use_gpu_cov = 1 if (grid_cols * grid_rows <= 1024) else 0
    pts = (map_definition.start, *map_definition.waypoints)
    seg_lengths = [hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    prefix_lengths = [0.0]
    for length in seg_lengths:
        prefix_lengths.append(prefix_lengths[-1] + length)
    payload = (b_types, b_geom, b_vcounts, b_verts, len(obstacles), bounds, b_wps, len(waypoints),
               spawn_clear, grid_cols, use_gpu_cov, pts, seg_lengths, prefix_lengths)
    if len(_MAP_CACHE) > 8:
        _MAP_CACHE.clear()
    _MAP_CACHE[key] = (map_definition, payload)
    return payload


def _tile_buffers(runtime, n, chunk_steps):
    """Reuse pre-allocated device and host staging buffers across generations."""
    np, cl, ctx, *_ = runtime
    key = (n, chunk_steps)
    cached = _TILE_CACHE.get(key)
    if cached is not None:
        return cached
    mf = cl.mem_flags
    ds = np.empty((n, 11), np.float64)
    ints = np.empty((n, 5), np.int32)
    cov_zeros = np.zeros((n, 16), np.uint64)
    angles = np.empty((n, 32), np.float64)
    counts = np.empty(n, np.int32)
    weights = np.empty((n, 66), np.float64)
    actions_out = np.empty((n, chunk_steps, 2), np.float64)
    paths_out = np.empty((n, chunk_steps, 5), np.float64)
    action_written = np.empty(n, np.int32)
    path_written = np.empty(n, np.int32)

    bds = cl.Buffer(ctx, mf.READ_WRITE, ds.nbytes)
    bis = cl.Buffer(ctx, mf.READ_WRITE, ints.nbytes)
    b_cov = cl.Buffer(ctx, mf.READ_WRITE, cov_zeros.nbytes)
    b_angles = cl.Buffer(ctx, mf.READ_ONLY, angles.nbytes)
    b_counts = cl.Buffer(ctx, mf.READ_ONLY, counts.nbytes)
    b_weights = cl.Buffer(ctx, mf.READ_ONLY, weights.nbytes)
    b_actions = cl.Buffer(ctx, mf.WRITE_ONLY, actions_out.nbytes)
    b_paths = cl.Buffer(ctx, mf.WRITE_ONLY, paths_out.nbytes)
    b_aw = cl.Buffer(ctx, mf.WRITE_ONLY, action_written.nbytes)
    b_pw = cl.Buffer(ctx, mf.WRITE_ONLY, path_written.nbytes)

    bundle = (ds, ints, cov_zeros, angles, counts, weights, actions_out, paths_out, action_written, path_written,
              bds, bis, b_cov, b_angles, b_counts, b_weights, b_actions, b_paths, b_aw, b_pw)
    if len(_TILE_CACHE) > 4:
        _TILE_CACHE.clear()
    _TILE_CACHE[key] = bundle
    return bundle


def evaluate_batch(config, genomes, generation, family_names, codenames, parent_codes,
                   stop_event, on_result):
    """Simulate independent candidates on the GPU and publish completed episodes."""
    state, message = _opencl()
    if state is None:
        raise RuntimeError(message)
    if config.step_limit > 2**31 - 1:
        raise ValueError("GPU step indexing supports up to 2,147,483,647 steps; using CPU for this run")
    device = state[4]
    chunk_hint = min(_CHUNK_STEPS, max(1, config.step_limit))
    tile_size = min(_TILE_SIZE, max(1, int(device.max_mem_alloc_size) // (chunk_hint * 7 * 8)),
                    max(1, _WORK_BUDGET // _step_work(config, genomes)))
    results = []
    for offset in range(0, len(genomes), tile_size):
        if stop_event is not None and stop_event.is_set():
            break
        end = offset + tile_size
        results.extend(_evaluate_tile(state, config, genomes[offset:end], generation,
                       family_names[offset:end], codenames[offset:end], parent_codes[offset:end],
                       offset, stop_event, on_result))
    return sorted(results, key=lambda r: r.candidate)


def _score_from_counts(outcome, steps, step_limit, pos, start, unique_cells, last_discovery_step,
                       bounds_width, bounds_height, goal_enabled, peak_overlap, version=None):
    """Score GPU counts with the current or v6 goal fitness formula."""
    from .fitness import (
        COLLISION_FACTOR, DISPLACEMENT_WEIGHT, EXPLORATION_WEIGHT,
        GRID_SIZE, MAX_COVERAGE_FRACTION, OUT_OF_FUEL_FACTOR,
        STAGNATION_MIN_FACTOR, SUCCESS_BASE, SUCCESS_SPEED_WEIGHT,
        LEGACY_SUCCESS_BASE, LEGACY_SUCCESS_SPEED_WEIGHT,
        GOAL_OVERLAP_FITNESS_VERSION, V7_OVERLAP_WEIGHT,
        V7_EXPLORATION_WEIGHT, FITNESS_VERSION,
        TIMEOUT_FACTOR,
    )
    from .simulation import Outcome
    version = FITNESS_VERSION if version is None else version
    if version not in (FITNESS_VERSION, GOAL_OVERLAP_FITNESS_VERSION):
        raise ValueError(f"Unsupported GPU fitness version: {version}")
    if outcome is Outcome.SUCCESS:
        base, speed = ((LEGACY_SUCCESS_BASE, LEGACY_SUCCESS_SPEED_WEIGHT)
                       if version == GOAL_OVERLAP_FITNESS_VERSION
                       else (SUCCESS_BASE, SUCCESS_SPEED_WEIGHT))
        return base + max(0.0, min(1.0, (step_limit - steps) / step_limit)) * speed

    arena_cells = max(1, int(bounds_width / GRID_SIZE) * int(bounds_height / GRID_SIZE))
    meaningful_cap = max(1, int(arena_cells * MAX_COVERAGE_FRACTION))
    coverage = min(1.0, max(0, unique_cells - 1) / meaningful_cap)
    arena_diagonal = hypot(bounds_width, bounds_height)
    displacement_fraction = min(1.0, hypot(pos[0] - start[0], pos[1] - start[1]) / (arena_diagonal * 0.35))
    raw = EXPLORATION_WEIGHT * coverage + DISPLACEMENT_WEIGHT * displacement_fraction
    factor = (
        COLLISION_FACTOR if outcome is Outcome.COLLISION
        else OUT_OF_FUEL_FACTOR if outcome is Outcome.OUT_OF_FUEL
        else TIMEOUT_FACTOR if outcome is Outcome.TIMEOUT
        else 1.0
    )
    stagnant_fraction = max(0.0, min(1.0, (steps - last_discovery_step) / steps)) if steps > 0 else 0.0
    stagnation_factor = 1.0 - (1.0 - STAGNATION_MIN_FACTOR) * stagnant_fraction
    combined_factor = factor * stagnation_factor
    total = max(0.0, min(999.0, raw - raw * (1.0 - combined_factor)))
    overlap = max(0.0, min(1.0, peak_overlap)) if goal_enabled else 0.0
    if version == GOAL_OVERLAP_FITNESS_VERSION:
        return total * 0.25 + 1500.0 * overlap
    return total * V7_EXPLORATION_WEIGHT + V7_OVERLAP_WEIGHT * overlap


def _evaluate_tile(runtime, config, genomes, generation, families, names, parents,
                   offset, stop_event, on_result):
    np, cl, ctx, queue, device, _, program, kernel = runtime
    from .fitness import FITNESS_VERSION, GRID_SIZE
    from .goal import body_overlap
    from .simulation import AGENT_RADIUS, Outcome
    from .training import EpisodeResult
    n = len(genomes)
    chunk_steps = min(_CHUNK_STEPS, max(1, config.step_limit), max(1, _WORK_BUDGET // (n * _step_work(config, genomes))))
    (b_types, b_geom, b_vcounts, b_verts, nobs, bounds, b_wps, nwaypoints,
     spawn_clear, grid_cols, use_gpu_cov, pts, seg_lengths, prefix_lengths) = _cached_map(runtime, config.map_definition)

    (ds, ints, cov_zeros, angles, counts, weights, actions_out, paths_out, action_written, path_written,
     bds, bis, b_cov, b_angles, b_counts, b_weights, b_actions, b_paths, b_aw, b_pw) = _tile_buffers(runtime, n, chunk_steps)

    start = config.map_definition.start
    goal_pos = config.map_definition.waypoints[-1]
    fuel, sensor = config.fuel_config, config.sensor_config

    angles.fill(0.0)
    weights.fill(0.0)
    for i, genome in enumerate(genomes):
        count = len(genome.ray_angles)
        counts[i] = count
        angles[i, :count] = genome.ray_angles
        weights[i, 0] = genome.weights[0]
        weights[i, 1:1 + count] = genome.weights[1:1 + count]
        weights[i, 33] = genome.weights[1 + count]
        weights[i, 34:34 + count] = genome.weights[2 + count:]

    ds.fill(0.0)
    ds[:, 0] = start[0]
    ds[:, 1] = start[1]
    ds[:, 3] = fuel.start_amount
    ds[:, 7] = start[0]
    ds[:, 8] = start[1]
    if config.goal_platform_enabled:
        ds[:, 9] = body_overlap(start, goal_pos, AGENT_RADIUS)
    ds[:, 10] = -2e100
    ints.fill(0)

    cl.enqueue_copy(queue, bds, ds, is_blocking=False)
    cl.enqueue_copy(queue, bis, ints, is_blocking=False)
    if use_gpu_cov:
        cl.enqueue_copy(queue, b_cov, cov_zeros, is_blocking=False)
    cl.enqueue_copy(queue, b_angles, angles, is_blocking=False)
    cl.enqueue_copy(queue, b_counts, counts, is_blocking=False)
    cl.enqueue_copy(queue, b_weights, weights, is_blocking=False)

    kernel.set_args(
        bds, bis, b_cov, np.int32(grid_cols), np.int32(use_gpu_cov), np.int32(1 if spawn_clear else 0),
        b_angles, b_counts, b_weights, b_types, b_geom, b_vcounts, b_verts,
        np.int32(nobs), bounds, b_wps, np.int32(nwaypoints),
        np.int32(config.step_limit), np.int32(config.goal_platform_enabled),
        np.float64(fuel.capacity), np.float64(fuel.movement_cost),
        np.float64(fuel.recharge_multiplier), np.float64(fuel.charge_range),
        np.int32(fuel.recharge_at_walls), np.float64(sensor.fuel_per_ray_second),
        np.float64(sensor.ray_length), np.int32(chunk_steps),
        b_actions, b_paths, b_aw, b_pw,
    )

    path_chunks = [[] for _ in range(n)]
    action_chunks = [[] for _ in range(n)]
    emitted = set()
    results = []
    outcomes = (Outcome.RUNNING, Outcome.SUCCESS, Outcome.COLLISION, Outcome.OUT_OF_FUEL, Outcome.TIMEOUT)
    c_bounds = config.map_definition.course.bounds
    b_left, b_top, b_width, b_height = c_bounds.left, c_bounds.top, c_bounds.width, c_bounds.height
    total_route = prefix_lengths[-1] if prefix_lengths else 0.0

    while len(emitted) < n:
        if stop_event is not None and stop_event.is_set():
            break
        cl.enqueue_nd_range_kernel(queue, kernel, (n,), None)
        cl.enqueue_copy(queue, action_written, b_aw, is_blocking=False)
        cl.enqueue_copy(queue, path_written, b_pw, is_blocking=False)
        cl.enqueue_copy(queue, actions_out, b_actions, is_blocking=False)
        cl.enqueue_copy(queue, paths_out, b_paths, is_blocking=False)
        cl.enqueue_copy(queue, ds, bds, is_blocking=False)
        cl.enqueue_copy(queue, ints, bis, is_blocking=True)

        for i in range(n):
            if i in emitted:
                continue
            acount = int(action_written[i])
            pcount = int(path_written[i])
            outcome_code = int(ints[i, 2])
            if outcome_code == 0:
                if acount:
                    action_chunks[i].append(actions_out[i, :acount].copy())
                if pcount:
                    path_chunks[i].append(paths_out[i, :pcount].copy())
                continue

            outcome = outcomes[outcome_code]
            steps = int(ints[i, 0])
            wp_index = int(ints[i, 1])
            pos = (float(ds[i, 0]), float(ds[i, 1]))
            fuel_rem = float(ds[i, 3])
            fuel_consumed = float(ds[i, 4])
            fuel_recharged = float(ds[i, 5])
            detector_fuel = float(ds[i, 6])
            peak_overlap = float(ds[i, 9]) if config.goal_platform_enabled else 0.0

            if path_chunks[i]:
                if pcount:
                    path_chunks[i].append(paths_out[i, :pcount])
                pmat = np.concatenate(path_chunks[i], axis=0)
            elif pcount:
                pmat = paths_out[i, :pcount]
            else:
                pmat = None

            if pmat is not None:
                px = pmat[:, 0]
                py = pmat[:, 1]
                ps = pmat[:, 4]
                path = (start, *zip(px.tolist(), py.tolist()))
                path_steps = (0, *ps.astype(np.int64).tolist())
                path_headings = (0.0, *pmat[:, 2].tolist())
                path_fuel = (fuel.start_amount, *pmat[:, 3].tolist())
            else:
                path = (start,)
                path_steps = (0,)
                path_headings = (0.0,)
                path_fuel = (fuel.start_amount,)

            if action_chunks[i]:
                if acount:
                    action_chunks[i].append(actions_out[i, :acount])
                amat = np.concatenate(action_chunks[i], axis=0)
            elif acount:
                amat = actions_out[i, :acount]
            else:
                amat = None
            actions = tuple(zip(amat[:, 0].tolist(), amat[:, 1].tolist())) if amat is not None else ()

            if use_gpu_cov:
                unique_cells = int(ints[i, 3])
                last_discovery_step = int(ints[i, 4])
            else:
                # Fallback for oversized custom maps (>1024 grid cells).
                parts_x, parts_y, parts_s = [], [], []
                if spawn_clear:
                    parts_x.append(np.array([start[0]], dtype=np.float64))
                    parts_y.append(np.array([start[1]], dtype=np.float64))
                    parts_s.append(np.array([0], dtype=np.int64))
                if pmat is not None:
                    parts_x.append(pmat[:, 0]); parts_y.append(pmat[:, 1]); parts_s.append(pmat[:, 4].astype(np.int64))
                if path[-1] != pos:
                    parts_x.append(np.array([pos[0]], dtype=np.float64))
                    parts_y.append(np.array([pos[1]], dtype=np.float64))
                    parts_s.append(np.array([steps], dtype=np.int64))
                if parts_x:
                    cx = parts_x[0] if len(parts_x) == 1 else np.concatenate(parts_x)
                    cy = parts_y[0] if len(parts_y) == 1 else np.concatenate(parts_y)
                    cs = parts_s[0] if len(parts_s) == 1 else np.concatenate(parts_s)
                    keys = np.floor((cx - b_left) / GRID_SIZE).astype(np.int64) * 100003 + np.floor((cy - b_top) / GRID_SIZE).astype(np.int64)
                    _, first_indices = np.unique(keys, return_index=True)
                    unique_cells = int(first_indices.size)
                    last_discovery_step = int(cs[int(first_indices.max())]) if unique_cells > 1 else 0
                else:
                    unique_cells = last_discovery_step = 0

            if config.goal_platform_enabled:
                progress = body_overlap(pos, goal_pos, AGENT_RADIUS)
            elif outcome is Outcome.SUCCESS:
                progress = 1.0
            elif total_route > 0.0 and wp_index < len(seg_lengths):
                seg_len = seg_lengths[wp_index]
                target = pts[wp_index + 1]
                remaining = hypot(target[0] - pos[0], target[1] - pos[1])
                travelled = max(0.0, min(seg_len, seg_len - remaining))
                progress = min(1.0, max(0.0, (prefix_lengths[wp_index] + travelled) / total_route))
            else:
                progress = 0.0
            progress_score = round(progress * 1000)

            fitness = _score_from_counts(
                outcome, steps, config.step_limit, pos, start, unique_cells, last_discovery_step,
                b_width, b_height, config.goal_platform_enabled, peak_overlap,
            )

            result = EpisodeResult(
                config.seed, generation, offset + i + 1, outcome, steps,
                progress_score, fitness, genomes[i], path, path_steps,
                path_headings, path_fuel, fuel_rem, fuel_consumed,
                fuel_recharged, fuel, config.map_definition, sensor,
                detector_fuel, families[i], names[i], parents[i],
                config.step_limit, None, FITNESS_VERSION, "opencl",
                actions, config.goal_platform_enabled, peak_overlap,
            )
            emitted.add(i)
            results.append(result)
            action_chunks[i].clear()
            path_chunks[i].clear()
            if on_result is not None:
                on_result(result)
    return results
