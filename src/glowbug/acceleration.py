"""Optional resident OpenCL evaluation with persistent, reusable GPU buffers."""
from __future__ import annotations

from collections.abc import Sequence
from math import ceil, hypot

_INSTALL = "Install GPU support with: .venv\\Scripts\\python -m pip install -e .[gpu]"
_STATE = None
_MAP_CACHE = {}
_TILE_CACHE = {}
_CHUNK_STEPS = 1024
_TILE_SIZE = 4096
_WORK_BUDGET = 4_000_000_000
_LOCAL_WORK_SIZE = 64


class _PackedActionTrace(Sequence):
    """Compact float32-backed (steering, speed) sequence avoiding boxed Python tuples."""
    __slots__ = ("_arr",)

    def __init__(self, arr):
        self._arr = arr

    def __len__(self) -> int:
        return int(self._arr.shape[0])

    def __bool__(self) -> bool:
        return bool(self._arr.shape[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _PackedActionTrace(self._arr[index])
        row = self._arr[index]
        return (float(row[0]), float(row[1]))

    def __iter__(self):
        arr = self._arr
        if not arr.shape[0]:
            return iter(())
        return zip(arr[:, 0].tolist(), arr[:, 1].tolist())

    def __eq__(self, other) -> bool:
        if isinstance(other, _PackedActionTrace):
            return self._arr.shape == other._arr.shape and bool((self._arr == other._arr).all())
        if isinstance(other, tuple):
            return len(self) == len(other) and tuple(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._arr.tobytes())


class _PackedPoints(Sequence):
    """Compact float64-backed (x, y) path sequence prepending the start point."""
    __slots__ = ("_start", "_xy")

    def __init__(self, start: tuple[float, float], xy):
        self._start = start
        self._xy = xy

    def __len__(self) -> int:
        return 1 + (int(self._xy.shape[0]) if self._xy is not None else 0)

    def __getitem__(self, index):
        n = len(self)
        if isinstance(index, slice):
            start_i, stop_i, step_i = index.indices(n)
            return tuple(self[i] for i in range(start_i, stop_i, step_i))
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(index)
        if index == 0:
            return self._start
        row = self._xy[index - 1]
        return (float(row[0]), float(row[1]))

    def __iter__(self):
        yield self._start
        if self._xy is not None and self._xy.shape[0]:
            yield from zip(self._xy[:, 0].tolist(), self._xy[:, 1].tolist())

    def __eq__(self, other) -> bool:
        if isinstance(other, _PackedPoints):
            if self._start != other._start or len(self) != len(other):
                return False
            if self._xy is None:
                return True
            return bool((self._xy == other._xy).all())
        if isinstance(other, tuple):
            return len(self) == len(other) and tuple(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._start, self._xy.tobytes() if self._xy is not None else b""))


class _PackedFloats(Sequence):
    """Compact float64-backed scalar sequence prepending an initial value."""
    __slots__ = ("_first", "_rest")

    def __init__(self, first: float, rest):
        self._first = first
        self._rest = rest

    def __len__(self) -> int:
        return 1 + (int(self._rest.shape[0]) if self._rest is not None else 0)

    def __getitem__(self, index):
        n = len(self)
        if isinstance(index, slice):
            start_i, stop_i, step_i = index.indices(n)
            return tuple(self[i] for i in range(start_i, stop_i, step_i))
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(index)
        if index == 0:
            return self._first
        return float(self._rest[index - 1])

    def __iter__(self):
        yield self._first
        if self._rest is not None and self._rest.shape[0]:
            yield from self._rest.tolist()

    def __eq__(self, other) -> bool:
        if isinstance(other, _PackedFloats):
            if self._first != other._first or len(self) != len(other):
                return False
            if self._rest is None:
                return True
            return bool((self._rest == other._rest).all())
        if isinstance(other, tuple):
            return len(self) == len(other) and tuple(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._first, self._rest.tobytes() if self._rest is not None else b""))


class _PackedInts(Sequence):
    """Compact int32-backed step sequence prepending step 0."""
    __slots__ = ("_first", "_rest")

    def __init__(self, first: int, rest):
        self._first = first
        self._rest = rest

    def __len__(self) -> int:
        return 1 + (int(self._rest.shape[0]) if self._rest is not None else 0)

    def __getitem__(self, index):
        n = len(self)
        if isinstance(index, slice):
            start_i, stop_i, step_i = index.indices(n)
            return tuple(self[i] for i in range(start_i, stop_i, step_i))
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(index)
        if index == 0:
            return self._first
        return int(self._rest[index - 1])

    def __iter__(self):
        yield self._first
        if self._rest is not None and self._rest.shape[0]:
            yield from self._rest.tolist()

    def __eq__(self, other) -> bool:
        if isinstance(other, _PackedInts):
            if self._first != other._first or len(self) != len(other):
                return False
            if self._rest is None:
                return True
            return bool((self._rest == other._rest).all())
        if isinstance(other, tuple):
            return len(self) == len(other) and tuple(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._first, self._rest.tobytes() if self._rest is not None else b""))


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
        source = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" + OPENCL_GEOMETRY + OPENCL_SIMULATION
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
    """Upload static course geometry (FP32 + FP64 + AABBs) and waypoints once per map."""
    key = id(map_definition)
    cached = _MAP_CACHE.get(key)
    if cached is not None and cached[0] == map_definition:
        return cached[1]
    np, cl, ctx, *_ = runtime
    from .fitness import GRID_SIZE
    from .geometry import Circle, Rect, shape_clearance
    from .maps import geodesic_field, geodesic_progress
    from .simulation import AGENT_RADIUS
    course = map_definition.course
    obstacles = course.obstacles
    nobs = len(obstacles)
    cap = max(1, nobs)
    types = np.zeros(cap, np.int32)
    geom_d = np.zeros((cap, 4), np.float64)
    aabb_d = np.zeros((cap, 4), np.float64)
    geom_f = np.zeros((cap, 4), np.float32)
    aabb_f = np.zeros((cap, 4), np.float32)
    counts_v = np.zeros(cap, np.int32)
    verts_d = np.zeros((cap, 64, 2), np.float64)
    verts_f = np.zeros((cap, 64, 2), np.float32)
    for index, (_, shape) in enumerate(obstacles):
        if isinstance(shape, Circle):
            types[index] = 2
            cx, cy, r = shape.cx, shape.cy, shape.radius
            geom_d[index] = (cx, cy, r, r * r)
            aabb_d[index] = (cx - r, cy - r, cx + r, cy + r)
            geom_f[index] = (cx, cy, r, r * r)
            aabb_f[index] = (cx - r, cy - r, cx + r, cy + r)
        elif isinstance(shape, Rect):
            types[index] = 1
            box = (shape.left, shape.top, shape.right, shape.bottom)
            geom_d[index] = box
            aabb_d[index] = box
            geom_f[index] = box
            aabb_f[index] = box
        else:
            types[index] = 3
            nv = len(shape.vertices)
            counts_v[index] = nv
            if nv:
                pts_arr = np.asarray(shape.vertices, dtype=np.float64)
                verts_d[index, :nv] = pts_arr
                verts_f[index, :nv] = pts_arr.astype(np.float32)
                box = (float(pts_arr[:, 0].min()), float(pts_arr[:, 1].min()),
                       float(pts_arr[:, 0].max()), float(pts_arr[:, 1].max()))
                aabb_d[index] = box
                aabb_f[index] = box
    waypoints = np.array(map_definition.waypoints, np.float64).reshape(-1, 2)
    if not len(waypoints):
        raise ValueError("GPU evaluation requires a validated map with a goal")
    mf = cl.mem_flags
    def upload(arr):
        return cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(arr))
    b_types = upload(types)
    b_geom_f = upload(geom_f)
    b_aabb_f = upload(aabb_f)
    b_verts_f = upload(verts_f)
    b_geom_d = upload(geom_d)
    b_aabb_d = upload(aabb_d)
    b_vcounts = upload(counts_v)
    b_verts_d = upload(verts_d)
    b_wps = upload(waypoints)
    geo_dist_list, geo_cols, geo_rows, geo_cell, geo_start = geodesic_field(map_definition)
    b_geo = upload(np.asarray(geo_dist_list, dtype=np.float64))
    start_geo_progress = geodesic_progress(map_definition, map_definition.start)
    bounds_d = cl.cltypes.make_double4(course.bounds.left, course.bounds.top, course.bounds.right, course.bounds.bottom)
    bounds_f = cl.cltypes.make_float4(course.bounds.left, course.bounds.top, course.bounds.right, course.bounds.bottom)
    spawn_clear = not any(shape_clearance(map_definition.start, shape) < AGENT_RADIUS for _, shape in obstacles)
    grid_cols = max(1, int(ceil(course.bounds.width / GRID_SIZE)) + 1)
    grid_rows = max(1, int(ceil(course.bounds.height / GRID_SIZE)) + 1)
    use_gpu_cov = 1 if (grid_cols * grid_rows <= 1024) else 0
    pts = (map_definition.start, *map_definition.waypoints)
    seg_lengths = [hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    prefix_lengths = [0.0]
    for length in seg_lengths:
        prefix_lengths.append(prefix_lengths[-1] + length)
    payload = (b_types, b_geom_f, b_aabb_f, b_verts_f, b_geom_d, b_aabb_d, b_vcounts, b_verts_d,
               nobs, bounds_d, bounds_f, b_wps, len(waypoints),
               b_geo, geo_cols, geo_rows, geo_cell, geo_start, start_geo_progress,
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
    active_buf_h = np.empty(n, np.int32)
    ds = np.empty((n, 12), np.float64)
    ints = np.empty((n, 5), np.int32)
    cov_zeros = np.zeros((n, 16), np.uint64)
    ray_cos = np.empty((32, n), np.float32)
    ray_sin = np.empty((32, n), np.float32)
    counts = np.empty(n, np.int32)
    turn_biases = np.empty(n, np.float32)
    speed_biases = np.empty(n, np.float32)
    w_turn = np.empty((32, n), np.float32)
    w_speed = np.empty((32, n), np.float32)
    mlp_weights = np.empty((n, 300), np.float32)
    hidden_zeros = np.zeros((n, 6), np.float32)
    actions_flat = np.empty(chunk_steps * n * 2, np.float32)
    paths_flat = np.empty(chunk_steps * n * 4, np.float64)
    psteps_flat = np.empty(chunk_steps * n, np.int32)
    action_written = np.empty(n, np.int32)
    path_written = np.empty(n, np.int32)

    b_active = cl.Buffer(ctx, mf.READ_ONLY, active_buf_h.nbytes)
    bds = cl.Buffer(ctx, mf.READ_WRITE, ds.nbytes)
    bis = cl.Buffer(ctx, mf.READ_WRITE, ints.nbytes)
    b_cov = cl.Buffer(ctx, mf.READ_WRITE, cov_zeros.nbytes)
    b_rcos = cl.Buffer(ctx, mf.READ_ONLY, ray_cos.nbytes)
    b_rsin = cl.Buffer(ctx, mf.READ_ONLY, ray_sin.nbytes)
    b_counts = cl.Buffer(ctx, mf.READ_ONLY, counts.nbytes)
    b_tb = cl.Buffer(ctx, mf.READ_ONLY, turn_biases.nbytes)
    b_sb = cl.Buffer(ctx, mf.READ_ONLY, speed_biases.nbytes)
    b_wt = cl.Buffer(ctx, mf.READ_ONLY, w_turn.nbytes)
    b_ws = cl.Buffer(ctx, mf.READ_ONLY, w_speed.nbytes)
    b_mlp = cl.Buffer(ctx, mf.READ_ONLY, mlp_weights.nbytes)
    b_hidden = cl.Buffer(ctx, mf.READ_WRITE, hidden_zeros.nbytes)
    b_actions = cl.Buffer(ctx, mf.WRITE_ONLY, actions_flat.nbytes)
    b_paths = cl.Buffer(ctx, mf.WRITE_ONLY, paths_flat.nbytes)
    b_psteps = cl.Buffer(ctx, mf.WRITE_ONLY, psteps_flat.nbytes)
    b_aw = cl.Buffer(ctx, mf.WRITE_ONLY, action_written.nbytes)
    b_pw = cl.Buffer(ctx, mf.WRITE_ONLY, path_written.nbytes)

    bundle = (
        active_buf_h, ds, ints, cov_zeros, ray_cos, ray_sin, counts,
        turn_biases, speed_biases, w_turn, w_speed, mlp_weights, hidden_zeros,
        actions_flat, paths_flat, psteps_flat, action_written, path_written,
        b_active, bds, bis, b_cov, b_rcos, b_rsin, b_counts,
        b_tb, b_sb, b_wt, b_ws, b_mlp, b_hidden, b_actions, b_paths, b_psteps, b_aw, b_pw,
    )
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
    # 44 bytes/step/agent worst case: 8 (float2 action) + 32 (double4 path) + 4 (int32 step)
    tile_size = min(_TILE_SIZE, max(1, int(device.max_mem_alloc_size) // (chunk_hint * 44)),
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
                       bounds_width, bounds_height, goal_enabled, peak_overlap, version=None,
                       geodesic_shaping=False, peak_goal_progress=0.0):
    """Score GPU counts with the current or v6 goal fitness formula."""
    from .fitness import (
        COLLISION_FACTOR, DISPLACEMENT_WEIGHT, EXPLORATION_WEIGHT,
        GEODESIC_PROGRESS_WEIGHT, GRID_SIZE, MAX_COVERAGE_FRACTION, OUT_OF_FUEL_FACTOR,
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
    geo_bonus = GEODESIC_PROGRESS_WEIGHT * max(0.0, min(1.0, peak_goal_progress)) if geodesic_shaping else 0.0
    return total * V7_EXPLORATION_WEIGHT + V7_OVERLAP_WEIGHT * overlap + geo_bonus


def _evaluate_tile(runtime, config, genomes, generation, families, names, parents,
                   offset, stop_event, on_result):
    np, cl, ctx, queue, device, _, program, kernel = runtime
    from .fitness import FITNESS_VERSION, GRID_SIZE
    from .goal import body_overlap
    from .simulation import AGENT_RADIUS, Outcome
    from .training import EpisodeResult
    n = len(genomes)
    chunk_steps = min(_CHUNK_STEPS, max(1, config.step_limit), max(1, _WORK_BUDGET // (n * _step_work(config, genomes))))
    (b_types, b_geom_f, b_aabb_f, b_verts_f, b_geom_d, b_aabb_d, b_vcounts, b_verts_d,
     nobs, bounds_d, bounds_f, b_wps, nwaypoints,
     b_geo, geo_cols, geo_rows, geo_cell, geo_start, start_geo_progress,
     spawn_clear, grid_cols, use_gpu_cov, pts, seg_lengths, prefix_lengths) = _cached_map(runtime, config.map_definition)

    (active_buf_h, ds, ints, cov_zeros, ray_cos, ray_sin, counts,
     turn_biases, speed_biases, w_turn, w_speed, mlp_weights, hidden_zeros,
     actions_flat, paths_flat, psteps_flat, action_written, path_written,
     b_active, bds, bis, b_cov, b_rcos, b_rsin, b_counts,
     b_tb, b_sb, b_wt, b_ws, b_mlp, b_hidden, b_actions, b_paths, b_psteps, b_aw, b_pw) = _tile_buffers(runtime, n, chunk_steps)

    # Sort candidates by ray count so warps have uniform loop trip counts.
    order = sorted(range(n), key=lambda k: len(genomes[k].ray_angles))

    start = config.map_definition.start
    goal_pos = config.map_definition.waypoints[-1]
    fuel, sensor = config.fuel_config, config.sensor_config
    brain_type = getattr(config, "brain_type", "linear")
    brain_mode = 1 if brain_type == "mlp" else (2 if brain_type == "recurrent" else 0)
    geodesic_shaping = bool(getattr(config, "geodesic_shaping", False))

    angles_tmp = np.zeros((32, n), np.float32)
    max_rays = 0
    if brain_mode == 0:
        w_turn.fill(0.0)
        w_speed.fill(0.0)
        for slot_i, orig_i in enumerate(order):
            genome = genomes[orig_i]
            count = len(genome.ray_angles)
            if count > max_rays:
                max_rays = count
            counts[slot_i] = count
            angles_tmp[:count, slot_i] = genome.ray_angles
            turn_biases[slot_i] = genome.weights[0]
            w_turn[:count, slot_i] = genome.weights[1:1 + count]
            speed_biases[slot_i] = genome.weights[1 + count]
            w_speed[:count, slot_i] = genome.weights[2 + count:]
    else:
        mlp_weights.fill(0.0)
        turn_biases.fill(0.0)
        speed_biases.fill(0.0)
        for slot_i, orig_i in enumerate(order):
            genome = genomes[orig_i]
            count = len(genome.ray_angles)
            if count > max_rays:
                max_rays = count
            counts[slot_i] = count
            angles_tmp[:count, slot_i] = genome.ray_angles
            wlen = len(genome.weights)
            mlp_weights[slot_i, :wlen] = genome.weights

    np.cos(angles_tmp[:max_rays], out=ray_cos[:max_rays])
    np.sin(angles_tmp[:max_rays], out=ray_sin[:max_rays])

    ds.fill(0.0)
    ds[:, 0] = start[0]
    ds[:, 1] = start[1]
    ds[:, 3] = fuel.start_amount
    ds[:, 7] = start[0]
    ds[:, 8] = start[1]
    if config.goal_platform_enabled:
        ds[:, 9] = body_overlap(start, goal_pos, AGENT_RADIUS)
    ds[:, 10] = -2e100
    ds[:, 11] = start_geo_progress
    ints.fill(0)

    cl.enqueue_copy(queue, bds, ds, is_blocking=False)
    cl.enqueue_copy(queue, bis, ints, is_blocking=False)
    if use_gpu_cov:
        cl.enqueue_copy(queue, b_cov, cov_zeros, is_blocking=False)
    if max_rays > 0:
        cl.enqueue_copy(queue, b_rcos, np.ascontiguousarray(ray_cos[:max_rays]), is_blocking=False)
        cl.enqueue_copy(queue, b_rsin, np.ascontiguousarray(ray_sin[:max_rays]), is_blocking=False)
        if brain_mode == 0:
            cl.enqueue_copy(queue, b_wt, np.ascontiguousarray(w_turn[:max_rays]), is_blocking=False)
            cl.enqueue_copy(queue, b_ws, np.ascontiguousarray(w_speed[:max_rays]), is_blocking=False)
    if brain_mode > 0:
        cl.enqueue_copy(queue, b_mlp, mlp_weights, is_blocking=False)
        if brain_mode == 2:
            cl.enqueue_copy(queue, b_hidden, hidden_zeros, is_blocking=False)
    cl.enqueue_copy(queue, b_counts, counts, is_blocking=False)
    cl.enqueue_copy(queue, b_tb, turn_biases, is_blocking=False)
    cl.enqueue_copy(queue, b_sb, speed_biases, is_blocking=False)

    active_list = list(range(n))
    path_chunks = [[] for _ in range(n)]
    pstep_chunks = [[] for _ in range(n)]
    action_chunks = [[] for _ in range(n)]
    results = []
    outcomes = (Outcome.RUNNING, Outcome.SUCCESS, Outcome.COLLISION, Outcome.OUT_OF_FUEL, Outcome.TIMEOUT)
    c_bounds = config.map_definition.course.bounds
    b_left, b_top, b_width, b_height = c_bounds.left, c_bounds.top, c_bounds.width, c_bounds.height
    total_route = prefix_lengths[-1] if prefix_lengths else 0.0
    local_size = min(_LOCAL_WORK_SIZE, int(device.max_work_group_size))

    while active_list:
        if stop_event is not None and stop_event.is_set():
            break
        active_count = len(active_list)
        active_slice = active_buf_h[:active_count]
        active_slice[:] = active_list
        cl.enqueue_copy(queue, b_active, active_slice, is_blocking=False)

        kernel.set_args(
            b_active, np.int32(active_count), np.int32(n),
            bds, bis, b_cov, np.int32(grid_cols), np.int32(use_gpu_cov), np.int32(1 if spawn_clear else 0),
            b_rcos, b_rsin, b_counts, b_tb, b_sb, b_wt, b_ws,
            np.int32(brain_mode), b_mlp, b_hidden,
            b_geo, np.int32(geo_cols), np.int32(geo_rows), np.float64(geo_cell), np.float64(geo_start),
            b_types, b_geom_f, b_aabb_f, b_verts_f, b_geom_d, b_aabb_d, b_vcounts, b_verts_d,
            np.int32(nobs), bounds_d, bounds_f, b_wps, np.int32(nwaypoints),
            np.int32(config.step_limit), np.int32(config.goal_platform_enabled),
            np.float64(fuel.capacity), np.float64(fuel.movement_cost),
            np.float64(fuel.recharge_multiplier), np.float64(fuel.charge_range),
            np.int32(fuel.recharge_at_walls), np.float64(sensor.fuel_per_ray_second),
            np.float64(sensor.ray_length), np.int32(chunk_steps),
            b_actions, b_paths, b_psteps, b_aw, b_pw,
        )

        global_size = ((active_count + local_size - 1) // local_size) * local_size
        cl.enqueue_nd_range_kernel(queue, kernel, (global_size,), (local_size,))

        aw_view = action_written[:active_count]
        pw_view = path_written[:active_count]
        cl.enqueue_copy(queue, aw_view, b_aw, is_blocking=False)
        cl.enqueue_copy(queue, pw_view, b_pw, is_blocking=False)
        cl.enqueue_copy(queue, ds, bds, is_blocking=False)
        cl.enqueue_copy(queue, ints, bis, is_blocking=True)

        max_a = int(aw_view.max()) if active_count else 0
        max_p = int(pw_view.max()) if active_count else 0

        a_grid = None
        if max_a > 0:
            a_host = actions_flat[:max_a * active_count * 2]
            cl.enqueue_copy(queue, a_host, b_actions, is_blocking=(max_p == 0))
            a_grid = a_host.reshape(max_a, active_count, 2)
        p_grid = None
        ps_grid = None
        if max_p > 0:
            p_host = paths_flat[:max_p * active_count * 4]
            ps_host = psteps_flat[:max_p * active_count]
            cl.enqueue_copy(queue, p_host, b_paths, is_blocking=False)
            cl.enqueue_copy(queue, ps_host, b_psteps, is_blocking=True)
            p_grid = p_host.reshape(max_p, active_count, 4)
            ps_grid = ps_host.reshape(max_p, active_count)

        next_active = []
        for tid, i in enumerate(active_list):
            acount = int(aw_view[tid])
            pcount = int(pw_view[tid])
            outcome_code = int(ints[i, 2])
            if outcome_code == 0:
                if acount:
                    action_chunks[i].append(a_grid[:acount, tid].copy())
                if pcount:
                    path_chunks[i].append(p_grid[:pcount, tid].copy())
                    pstep_chunks[i].append(ps_grid[:pcount, tid].copy())
                next_active.append(i)
                continue

            orig_i = order[i]
            outcome = outcomes[outcome_code]
            steps = int(ints[i, 0])
            wp_index = int(ints[i, 1])
            pos = (float(ds[i, 0]), float(ds[i, 1]))
            fuel_rem = float(ds[i, 3])
            fuel_consumed = float(ds[i, 4])
            fuel_recharged = float(ds[i, 5])
            detector_fuel = float(ds[i, 6])
            peak_overlap = float(ds[i, 9]) if config.goal_platform_enabled else 0.0
            peak_goal_progress = 1.0 if outcome is Outcome.SUCCESS else float(ds[i, 11])

            if path_chunks[i]:
                if pcount:
                    path_chunks[i].append(p_grid[:pcount, tid])
                    pstep_chunks[i].append(ps_grid[:pcount, tid])
                pmat = np.concatenate(path_chunks[i], axis=0)
                psarr = np.concatenate(pstep_chunks[i], axis=0)
            elif pcount:
                pmat = p_grid[:pcount, tid].copy()
                psarr = ps_grid[:pcount, tid].copy()
            else:
                pmat = None
                psarr = None

            if pmat is not None:
                path = _PackedPoints(start, pmat[:, :2])
                path_steps = _PackedInts(0, psarr)
                path_headings = _PackedFloats(0.0, pmat[:, 2])
                path_fuel = _PackedFloats(fuel.start_amount, pmat[:, 3])
            else:
                path = (start,)
                path_steps = (0,)
                path_headings = (0.0,)
                path_fuel = (fuel.start_amount,)

            if action_chunks[i]:
                if acount:
                    action_chunks[i].append(a_grid[:acount, tid])
                amat = np.concatenate(action_chunks[i], axis=0)
            elif acount:
                amat = a_grid[:acount, tid].copy()
            else:
                amat = None
            actions = _PackedActionTrace(amat) if amat is not None else ()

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
                    parts_x.append(pmat[:, 0]); parts_y.append(pmat[:, 1]); parts_s.append(psarr.astype(np.int64))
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
                geodesic_shaping=geodesic_shaping, peak_goal_progress=peak_goal_progress,
            )

            result = EpisodeResult(
                config.seed, generation, offset + orig_i + 1, outcome, steps,
                progress_score, fitness, genomes[orig_i], path, path_steps,
                path_headings, path_fuel, fuel_rem, fuel_consumed,
                fuel_recharged, fuel, config.map_definition, sensor,
                detector_fuel, families[orig_i], names[orig_i], parents[orig_i],
                config.step_limit, None, FITNESS_VERSION, "opencl",
                actions, config.goal_platform_enabled, peak_overlap,
                peak_goal_progress, geodesic_shaping,
            )
            results.append(result)
            action_chunks[i].clear()
            path_chunks[i].clear()
            pstep_chunks[i].clear()
            if on_result is not None:
                on_result(result)
        active_list = next_active
    return results
