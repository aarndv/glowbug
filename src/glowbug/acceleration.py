"""Optional resident OpenCL evaluation with persistent, reusable GPU buffers."""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import replace
from math import ceil, hypot, radians

_INSTALL = "Install GPU support with: .venv\\Scripts\\python -m pip install -e .[gpu]"
_STATES = {}
_MAP_CACHE = {}
_TILE_CACHE = {}
_CHUNK_STEPS = 1024
_TILE_SIZE = 4096
_WORK_BUDGET = 4_000_000_000
_LOCAL_WORK_SIZE = 64


class _PackedActionTrace(Sequence):
    """Compact float-backed (steering, speed) sequence avoiding boxed Python tuples."""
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
    """Compact float-backed (x, y) path sequence prepending the start point."""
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
    """Compact float-backed scalar sequence prepending an initial value."""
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
    food_n = len(getattr(config.map_definition, "food_nodes", ()))
    rays = max((len(genome.ray_angles) for genome in genomes), default=1)
    return max(1, (rays + 8) * max(1, edges + food_n))


def _opencl(use_fp64: bool = False):
    key = bool(use_fp64)
    cached = _STATES.get(key)
    if cached is not None:
        return cached, cached[5]
    try:
        import numpy as np
        import pyopencl as cl
        from .gpu_geometry import OPENCL_GEOMETRY
        from .gpu_kernel import OPENCL_SIMULATION
        gpu_devices = [d for p in cl.get_platforms() for d in p.get_devices()
                       if d.type & cl.device_type.GPU]
        if not gpu_devices:
            return None, "No OpenCL GPU found. " + _INSTALL
        if key:
            fp64_devices = [d for d in gpu_devices if "cl_khr_fp64" in d.extensions.split()]
            if fp64_devices:
                device = next((d for d in fp64_devices if "nvidia" in (d.vendor + d.name).lower()), fp64_devices[0])
                has_fp64 = True
            else:
                device = next((d for d in gpu_devices if "nvidia" in (d.vendor + d.name).lower()), gpu_devices[0])
                has_fp64 = False
        else:
            device = next((d for d in gpu_devices if "nvidia" in (d.vendor + d.name).lower()), gpu_devices[0])
            has_fp64 = False
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        preamble = (
            "#define GB_USE_FP64 1\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
            if has_fp64 else
            "#define GB_USE_FP64 0\n"
        )
        source = preamble + OPENCL_GEOMETRY + OPENCL_SIMULATION
        program = cl.Program(ctx, source).build(options=["-cl-std=CL1.2"])
        kernel = cl.Kernel(program, "simulate_chunk")
        prec = "FP64" if has_fp64 else "FP32"
        message = f"Resident OpenCL GPU simulation ({prec}): {device.name} ({device.vendor})"
        state = (np, cl, ctx, queue, device, message, program, kernel, has_fp64)
        _STATES[key] = state
        return state, message
    except Exception as error:
        return None, f"OpenCL GPU unavailable ({error}). {_INSTALL}"


def resolve_backend(requested, use_fp64: bool = False):
    if requested not in ("cpu", "gpu"):
        raise ValueError("requested backend must be cpu or gpu")
    if requested == "cpu":
        return "cpu", "CPU evaluation requested"
    state, message = _opencl(use_fp64=use_fp64)
    return ("opencl", message) if state else ("cpu", message)


def _cached_map(runtime, map_definition):
    """Upload static course geometry, food nodes, geodesic field, and waypoints once per map."""
    np, cl, ctx, *_rest, has_fp64 = runtime
    key = (id(map_definition), has_fp64)
    cached = _MAP_CACHE.get(key)
    if cached is not None and cached[0] == map_definition:
        return cached[1]
    from .fitness import GRID_SIZE
    from .geometry import Circle, Rect, shape_clearance
    from .gpu_geometry import pack_food_nodes
    from .maps import geodesic_field, geodesic_progress
    from .simulation import AGENT_RADIUS
    real_np = np.float64 if has_fp64 else np.float32
    make_real4 = cl.cltypes.make_double4 if has_fp64 else cl.cltypes.make_float4
    course = map_definition.course
    obstacles = course.obstacles
    nobs = len(obstacles)
    cap = max(1, nobs)
    types = np.zeros(cap, np.int32)
    geom = np.zeros((cap, 4), real_np)
    aabb = np.zeros((cap, 4), real_np)
    counts_v = np.zeros(cap, np.int32)
    verts = np.zeros((cap, 64, 2), real_np)
    for index, (_, shape) in enumerate(obstacles):
        if isinstance(shape, Circle):
            types[index] = 2
            cx, cy, r = shape.cx, shape.cy, shape.radius
            geom[index] = (cx, cy, r, r * r)
            aabb[index] = (cx - r, cy - r, cx + r, cy + r)
        elif isinstance(shape, Rect):
            types[index] = 1
            box = (shape.left, shape.top, shape.right, shape.bottom)
            geom[index] = box
            aabb[index] = box
        else:
            types[index] = 3
            nv = len(shape.vertices)
            counts_v[index] = nv
            if nv:
                pts_arr = np.asarray(shape.vertices, dtype=real_np)
                verts[index, :nv] = pts_arr
                box = (float(pts_arr[:, 0].min()), float(pts_arr[:, 1].min()),
                       float(pts_arr[:, 0].max()), float(pts_arr[:, 1].max()))
                aabb[index] = box
    waypoints = np.array(map_definition.waypoints, real_np).reshape(-1, 2)
    if not len(waypoints):
        raise ValueError("GPU evaluation requires a validated map with a goal")
    food_geom, food_respawn, nfood = pack_food_nodes(map_definition, np, real_np)
    mf = cl.mem_flags
    def upload(arr):
        return cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(arr))
    b_types = upload(types)
    b_geom = upload(geom)
    b_aabb = upload(aabb)
    b_vcounts = upload(counts_v)
    b_verts = upload(verts)
    b_wps = upload(waypoints)
    b_food_geom = upload(food_geom)
    b_food_respawn = upload(food_respawn)
    geo_dist_list, geo_cols, geo_rows, geo_cell, geo_start = geodesic_field(map_definition)
    b_geo = upload(np.asarray(geo_dist_list, dtype=real_np))
    start_geo_progress = geodesic_progress(map_definition, map_definition.start)
    bounds_r = make_real4(course.bounds.left, course.bounds.top, course.bounds.right, course.bounds.bottom)
    spawn_clear = not any(shape_clearance(map_definition.start, shape) < AGENT_RADIUS for _, shape in obstacles)
    grid_cols = max(1, int(ceil(course.bounds.width / GRID_SIZE)) + 1)
    grid_rows = max(1, int(ceil(course.bounds.height / GRID_SIZE)) + 1)
    use_gpu_cov = 1 if (grid_cols * grid_rows <= 1024) else 0
    pts = (map_definition.start, *map_definition.waypoints)
    seg_lengths = [hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    prefix_lengths = [0.0]
    for length in seg_lengths:
        prefix_lengths.append(prefix_lengths[-1] + length)
    payload = (
        b_types, b_geom, b_aabb, b_vcounts, b_verts,
        nobs, bounds_r, b_wps, len(waypoints),
        b_food_geom, b_food_respawn, nfood,
        b_geo, geo_cols, geo_rows, geo_cell, geo_start, start_geo_progress,
        spawn_clear, grid_cols, use_gpu_cov, pts, seg_lengths, prefix_lengths,
    )
    if len(_MAP_CACHE) > 8:
        _MAP_CACHE.clear()
    _MAP_CACHE[key] = (map_definition, payload)
    return payload


def _tile_buffers(runtime, batch_count, primary_count, chunk_steps, use_gpu_cov):
    """Reuse pre-allocated device and host staging buffers across generations."""
    np, cl, ctx, *_rest, has_fp64 = runtime
    from .gpu_kernel import ISTATE_STRIDE, MAX_WEIGHTS, STATE_STRIDE
    from .maps import MAX_FOOD_NODES
    path_cap = primary_count if use_gpu_cov else batch_count
    key = (batch_count, primary_count, chunk_steps, path_cap, has_fp64)
    cached = _TILE_CACHE.get(key)
    if cached is not None:
        return cached
    real_np = np.float64 if has_fp64 else np.float32
    mf = cl.mem_flags
    active_buf_h = np.empty(batch_count, np.int32)
    ds = np.empty((batch_count, STATE_STRIDE), real_np)
    ints = np.empty((batch_count, ISTATE_STRIDE), np.int32)
    cov_zeros = np.zeros((batch_count, 16), np.uint64)
    ray_angles = np.empty((32, primary_count), real_np)
    ray_lengths = np.empty((32, primary_count), real_np)
    counts = np.empty(primary_count, np.int32)
    brain_modes = np.empty(primary_count, np.int32)
    weights = np.empty((primary_count, MAX_WEIGHTS), real_np)
    hidden_zeros = np.zeros((batch_count, 6), real_np)
    food_cd_zeros = np.zeros((batch_count, MAX_FOOD_NODES), np.int32)
    food_mask_zeros = np.zeros(batch_count, np.uint64)
    actions_flat = np.empty(chunk_steps * primary_count * 2, real_np)
    paths_flat = np.empty(chunk_steps * path_cap * 4, real_np)
    psteps_flat = np.empty(chunk_steps * path_cap, np.int32)
    action_written = np.empty(primary_count, np.int32)
    path_written = np.empty(path_cap, np.int32)

    b_active = cl.Buffer(ctx, mf.READ_ONLY, active_buf_h.nbytes)
    bds = cl.Buffer(ctx, mf.READ_WRITE, ds.nbytes)
    bis = cl.Buffer(ctx, mf.READ_WRITE, ints.nbytes)
    b_cov = cl.Buffer(ctx, mf.READ_WRITE, cov_zeros.nbytes)
    b_rangles = cl.Buffer(ctx, mf.READ_ONLY, ray_angles.nbytes)
    b_rlengths = cl.Buffer(ctx, mf.READ_ONLY, ray_lengths.nbytes)
    b_counts = cl.Buffer(ctx, mf.READ_ONLY, counts.nbytes)
    b_bmodes = cl.Buffer(ctx, mf.READ_ONLY, brain_modes.nbytes)
    b_weights = cl.Buffer(ctx, mf.READ_ONLY, weights.nbytes)
    b_hidden = cl.Buffer(ctx, mf.READ_WRITE, hidden_zeros.nbytes)
    b_food_cd = cl.Buffer(ctx, mf.READ_WRITE, food_cd_zeros.nbytes)
    b_food_mask = cl.Buffer(ctx, mf.READ_WRITE, food_mask_zeros.nbytes)
    b_actions = cl.Buffer(ctx, mf.WRITE_ONLY, actions_flat.nbytes)
    b_paths = cl.Buffer(ctx, mf.WRITE_ONLY, paths_flat.nbytes)
    b_psteps = cl.Buffer(ctx, mf.WRITE_ONLY, psteps_flat.nbytes)
    b_aw = cl.Buffer(ctx, mf.WRITE_ONLY, action_written.nbytes)
    b_pw = cl.Buffer(ctx, mf.WRITE_ONLY, path_written.nbytes)

    bundle = (
        active_buf_h, ds, ints, cov_zeros, ray_angles, ray_lengths, counts,
        brain_modes, weights, hidden_zeros, food_cd_zeros, food_mask_zeros,
        actions_flat, paths_flat, psteps_flat, action_written, path_written,
        b_active, bds, bis, b_cov, b_rangles, b_rlengths, b_counts,
        b_bmodes, b_weights, b_hidden, b_food_cd, b_food_mask,
        b_actions, b_paths, b_psteps, b_aw, b_pw,
    )
    if len(_TILE_CACHE) > 4:
        _TILE_CACHE.clear()
    _TILE_CACHE[key] = bundle
    return bundle


def _needs_cpu_fallback(config, genomes) -> bool:
    """Return True if any genome uses legacy v7 weights or a non-v8 fitness version."""
    from .fitness import FITNESS_VERSION
    from .training import brain_weight_count
    if getattr(config, "fitness_version", FITNESS_VERSION) != FITNESS_VERSION:
        return True
    for genome in genomes:
        if len(genome.weights) != brain_weight_count(len(genome.ray_angles), genome.brain_type):
            return True
    return False


def _evaluate_cpu_fallback(config, genomes, generation, family_names, codenames, parent_codes,
                           stop_event, on_result):
    """Evaluate legacy genomes or unsupported configs cleanly on CPU."""
    from .training import ReactivePolicy, evaluate_policy
    results = []
    for idx, genome in enumerate(genomes):
        if stop_event is not None and stop_event.is_set():
            break
        policy = ReactivePolicy(genome, config.sensor_config)
        result = evaluate_policy(
            config, policy, genome, generation, idx + 1,
            family_names[idx], codenames[idx], parent_codes[idx],
            stop_event=stop_event,
        )
        if result is None:
            break
        results.append(result)
        if on_result is not None:
            on_result(result)
    return sorted(results, key=lambda r: r.candidate)


def evaluate_batch(config, genomes, generation, family_names, codenames, parent_codes,
                   stop_event, on_result, use_fp64: bool = False):
    """Simulate independent candidates on the GPU and publish completed episodes."""
    if _needs_cpu_fallback(config, genomes):
        return _evaluate_cpu_fallback(
            config, genomes, generation, family_names, codenames, parent_codes,
            stop_event, on_result,
        )
    state, message = _opencl(use_fp64=use_fp64)
    if state is None:
        raise RuntimeError(message)
    if config.step_limit > 2**31 - 1:
        raise ValueError("GPU step indexing supports up to 2,147,483,647 steps; using CPU for this run")
    device = state[4]
    has_fp64 = state[8]
    jitter_deg = float(getattr(config, "spawn_jitter_deg", 0.0))
    jitter_rad = radians(jitter_deg) if jitter_deg > 0.0 else 0.0
    trial_count = 3 if jitter_deg > 0.0 else 1
    chunk_hint = min(_CHUNK_STEPS, max(1, config.step_limit))
    # Worst-case bytes/step/primary-agent: real2 action + real4 path + int32 step (52B FP64, 28B FP32)
    bytes_per_step = 52 if has_fp64 else 28
    tile_size = min(
        max(1, _TILE_SIZE // trial_count),
        max(1, int(device.max_mem_alloc_size) // (chunk_hint * bytes_per_step)),
        max(1, _WORK_BUDGET // (trial_count * _step_work(config, genomes))),
    )
    results = []
    for offset in range(0, len(genomes), tile_size):
        if stop_event is not None and stop_event.is_set():
            break
        end = offset + tile_size
        g_slice = genomes[offset:end]
        f_slice = family_names[offset:end]
        c_slice = codenames[offset:end]
        p_slice = parent_codes[offset:end]
        results.extend(_evaluate_tile(
            state, config, g_slice, generation, f_slice, c_slice, p_slice,
            offset, stop_event, on_result, jitter_rad=jitter_rad,
        ))
    return sorted(results, key=lambda r: r.candidate)


def _score_from_counts(outcome, steps, step_limit, pos, start, unique_cells, last_discovery_step,
                       bounds_width, bounds_height, goal_enabled, peak_overlap, version=None,
                       geodesic_shaping=False, peak_goal_progress=0.0,
                       fuel_remaining=0.0, fuel_capacity=100.0,
                       food_unique_count=0, total_food=0):
    """Score GPU counts with the v8 smooth survival-aware (or legacy v6/v7) fitness formula."""
    from .fitness import (
        COLLISION_FACTOR, DISPLACEMENT_WEIGHT, EXPLORATION_WEIGHT,
        FITNESS_VERSION, GEODESIC_PROGRESS_WEIGHT, GOAL_OVERLAP_FITNESS_VERSION,
        GOAL_PRIORITY_FITNESS_VERSION, GRID_SIZE, LEGACY_SUCCESS_BASE,
        LEGACY_SUCCESS_SPEED_WEIGHT, MAX_COVERAGE_FRACTION, OUT_OF_FUEL_FACTOR,
        STAGNATION_MIN_FACTOR, SUCCESS_BASE, SUCCESS_FOOD_WEIGHT,
        SUCCESS_FUEL_WEIGHT, SUCCESS_SPEED_WEIGHT, TIMEOUT_FACTOR,
        V7_EXPLORATION_WEIGHT, V7_OVERLAP_WEIGHT, V7_SUCCESS_BASE,
        V7_SUCCESS_SPEED_WEIGHT, V8_COLLISION_FACTOR, V8_EXPLORATION_WEIGHT,
        V8_FOOD_WEIGHT, V8_GEODESIC_WEIGHT, V8_OUT_OF_FUEL_FACTOR,
        V8_OVERLAP_WEIGHT, V8_TIMEOUT_FACTOR,
    )
    from .simulation import Outcome
    version = FITNESS_VERSION if version is None else version
    if version not in (FITNESS_VERSION, GOAL_PRIORITY_FITNESS_VERSION, GOAL_OVERLAP_FITNESS_VERSION):
        raise ValueError(f"Unsupported GPU fitness version: {version}")

    arena_cells = max(1, int(bounds_width / GRID_SIZE) * int(bounds_height / GRID_SIZE))
    meaningful_cap = max(1, int(arena_cells * MAX_COVERAGE_FRACTION))
    coverage = min(1.0, max(0, unique_cells - 1) / meaningful_cap)

    if version == FITNESS_VERSION:
        food_frac = min(1.0, food_unique_count / total_food) if total_food > 0 else 0.0
        if outcome is Outcome.SUCCESS:
            speed_frac = max(0.0, min(1.0, (step_limit - steps) / step_limit)) if step_limit > 0 else 0.0
            fuel_frac = max(0.0, min(1.0, fuel_remaining / fuel_capacity)) if fuel_capacity > 0 else 0.0
            return (
                SUCCESS_BASE
                + SUCCESS_SPEED_WEIGHT * speed_frac
                + SUCCESS_FUEL_WEIGHT * fuel_frac
                + SUCCESS_FOOD_WEIGHT * food_frac
            )
        geo_progress = max(0.0, min(1.0, peak_goal_progress))
        overlap = max(0.0, min(1.0, peak_overlap)) if goal_enabled else 0.0
        geodesic_bonus = V8_GEODESIC_WEIGHT * geo_progress if geodesic_shaping else 0.0
        goal_overlap_bonus = V8_OVERLAP_WEIGHT * overlap
        exploration_bonus = V8_EXPLORATION_WEIGHT * coverage
        food_bonus = V8_FOOD_WEIGHT * food_frac
        raw = geodesic_bonus + goal_overlap_bonus + exploration_bonus + food_bonus
        outcome_factor = (
            V8_COLLISION_FACTOR if outcome is Outcome.COLLISION
            else V8_OUT_OF_FUEL_FACTOR if outcome is Outcome.OUT_OF_FUEL
            else V8_TIMEOUT_FACTOR if outcome is Outcome.TIMEOUT
            else 1.0
        )
        stagnant_fraction = max(0.0, min(1.0, (steps - last_discovery_step) / steps)) if steps > 0 else 0.0
        stagnation_factor = 1.0 - (1.0 - STAGNATION_MIN_FACTOR) * stagnant_fraction
        return max(0.0, raw * outcome_factor * stagnation_factor)

    if outcome is Outcome.SUCCESS:
        base, speed = ((LEGACY_SUCCESS_BASE, LEGACY_SUCCESS_SPEED_WEIGHT)
                       if version == GOAL_OVERLAP_FITNESS_VERSION
                       else (V7_SUCCESS_BASE, V7_SUCCESS_SPEED_WEIGHT))
        return base + max(0.0, min(1.0, (step_limit - steps) / step_limit)) * speed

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
                   offset, stop_event, on_result, jitter_rad: float = 0.0):
    np, cl, ctx, queue, device, _, program, kernel, has_fp64 = runtime
    from .fitness import FITNESS_VERSION, GRID_SIZE
    from .goal import body_overlap
    from .simulation import AGENT_RADIUS, MAX_CHARGE_PER_SECOND, Outcome
    from .training import EpisodeResult
    real_scalar = np.float64 if has_fp64 else np.float32
    real_huge = 1e100 if has_fp64 else 1e30

    primary_count = len(genomes)
    trial_count = 3 if jitter_rad > 0.0 else 1
    batch_count = primary_count * trial_count
    chunk_steps = min(
        _CHUNK_STEPS,
        max(1, config.step_limit),
        max(1, _WORK_BUDGET // (batch_count * _step_work(config, genomes))),
    )
    (
        b_types, b_geom, b_aabb, b_vcounts, b_verts,
        nobs, bounds_r, b_wps, nwaypoints,
        b_food_geom, b_food_respawn, nfood,
        b_geo, geo_cols, geo_rows, geo_cell, geo_start, start_geo_progress,
        spawn_clear, grid_cols, use_gpu_cov, pts, seg_lengths, prefix_lengths,
    ) = _cached_map(runtime, config.map_definition)

    (
        active_buf_h, ds, ints, cov_zeros, ray_angles, ray_lengths, counts,
        brain_modes, weights, hidden_zeros, food_cd_zeros, food_mask_zeros,
        actions_flat, paths_flat, psteps_flat, action_written, path_written,
        b_active, bds, bis, b_cov, b_rangles, b_rlengths, b_counts,
        b_bmodes, b_weights, b_hidden, b_food_cd, b_food_mask,
        b_actions, b_paths, b_psteps, b_aw, b_pw,
    ) = _tile_buffers(runtime, batch_count, primary_count, chunk_steps, use_gpu_cov)

    # Sort candidates by (brain_type, ray_count) so warps have uniform control flow & trip counts.
    order = sorted(range(primary_count), key=lambda k: (genomes[k].brain_type, len(genomes[k].ray_angles)))

    start = config.map_definition.start
    goal_pos = config.map_definition.waypoints[-1]
    fuel, sensor = config.fuel_config, config.sensor_config
    geodesic_shaping = bool(getattr(config, "geodesic_shaping", False))
    spawn_jitter_deg = float(getattr(config, "spawn_jitter_deg", 0.0))

    ray_angles.fill(0.0)
    ray_lengths.fill(sensor.ray_length)
    weights.fill(0.0)
    max_rays = 0
    has_recurrent = False
    for slot_i, orig_i in enumerate(order):
        genome = genomes[orig_i]
        count = len(genome.ray_angles)
        if count > max_rays:
            max_rays = count
        counts[slot_i] = count
        ray_angles[:count, slot_i] = genome.ray_angles
        ray_lengths[:count, slot_i] = genome.effective_ray_lengths(sensor.ray_length)
        bmode = 1 if genome.brain_type == "mlp" else (2 if genome.brain_type == "recurrent" else 0)
        brain_modes[slot_i] = bmode
        if bmode == 2:
            has_recurrent = True
        wlen = len(genome.weights)
        weights[slot_i, :wlen] = genome.weights

    ds.fill(0.0)
    ds[:, 0] = start[0]
    ds[:, 1] = start[1]
    if trial_count == 3:
        ds[0:primary_count, 2] = 0.0
        ds[primary_count:2 * primary_count, 2] = jitter_rad
        ds[2 * primary_count:3 * primary_count, 2] = -jitter_rad
    else:
        ds[:, 2] = 0.0
    ds[:, 3] = fuel.start_amount
    ds[:, 7] = start[0]
    ds[:, 8] = start[1]
    if config.goal_platform_enabled:
        ds[:, 9] = body_overlap(start, goal_pos, AGENT_RADIUS)
    ds[:, 10] = -2.0 * real_huge
    ds[:, 11] = start_geo_progress
    ints.fill(0)

    cl.enqueue_copy(queue, bds, ds, is_blocking=False)
    cl.enqueue_copy(queue, bis, ints, is_blocking=False)
    if use_gpu_cov:
        cl.enqueue_copy(queue, b_cov, cov_zeros, is_blocking=False)
    if max_rays > 0:
        cl.enqueue_copy(queue, b_rangles, np.ascontiguousarray(ray_angles[:max_rays]), is_blocking=False)
        cl.enqueue_copy(queue, b_rlengths, np.ascontiguousarray(ray_lengths[:max_rays]), is_blocking=False)
    cl.enqueue_copy(queue, b_counts, counts, is_blocking=False)
    cl.enqueue_copy(queue, b_bmodes, brain_modes, is_blocking=False)
    cl.enqueue_copy(queue, b_weights, weights, is_blocking=False)
    if has_recurrent:
        cl.enqueue_copy(queue, b_hidden, hidden_zeros, is_blocking=False)
    if nfood > 0:
        cl.enqueue_copy(queue, b_food_cd, food_cd_zeros, is_blocking=False)
        cl.enqueue_copy(queue, b_food_mask, food_mask_zeros, is_blocking=False)

    active_list = list(range(batch_count))
    path_cap = primary_count if use_gpu_cov else batch_count
    path_chunks = [[] for _ in range(path_cap)]
    pstep_chunks = [[] for _ in range(path_cap)]
    action_chunks = [[] for _ in range(primary_count)]
    primary_results = [None] * primary_count
    trial_fitness = [[0.0] * trial_count for _ in range(primary_count)]
    trial_done = [0] * primary_count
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
        active_primary_count = bisect_left(active_list, primary_count)
        active_path_count = active_primary_count if use_gpu_cov else active_count
        active_slice = active_buf_h[:active_count]
        active_slice[:] = active_list
        cl.enqueue_copy(queue, b_active, active_slice, is_blocking=False)

        kernel.set_args(
            b_active, np.int32(active_count),
            np.int32(active_primary_count), np.int32(active_path_count), np.int32(primary_count),
            bds, bis, b_cov, np.int32(grid_cols), np.int32(use_gpu_cov), np.int32(1 if spawn_clear else 0),
            b_rangles, b_rlengths, b_counts, b_bmodes, b_weights, b_hidden,
            b_food_geom, b_food_respawn, np.int32(nfood), b_food_cd, b_food_mask,
            b_geo, np.int32(geo_cols), np.int32(geo_rows), real_scalar(geo_cell), real_scalar(geo_start),
            b_types, b_geom, b_aabb, b_vcounts, b_verts,
            np.int32(nobs), bounds_r, b_wps, np.int32(nwaypoints),
            np.int32(config.step_limit), np.int32(config.goal_platform_enabled),
            real_scalar(fuel.capacity), real_scalar(fuel.movement_cost),
            real_scalar(fuel.recharge_multiplier), real_scalar(MAX_CHARGE_PER_SECOND),
            real_scalar(fuel.charge_range), np.int32(fuel.recharge_at_walls),
            real_scalar(fuel.basal_cost_per_second), real_scalar(fuel.speed_drag_exponent),
            real_scalar(sensor.fuel_per_ray_second), real_scalar(sensor.ray_length),
            np.int32(chunk_steps),
            b_actions, b_paths, b_psteps, b_aw, b_pw,
        )

        global_size = ((active_count + local_size - 1) // local_size) * local_size
        cl.enqueue_nd_range_kernel(queue, kernel, (global_size,), (local_size,))

        aw_view = action_written[:active_primary_count] if active_primary_count else None
        pw_view = path_written[:active_path_count] if active_path_count else None
        if active_primary_count:
            cl.enqueue_copy(queue, aw_view, b_aw, is_blocking=False)
        if active_path_count:
            cl.enqueue_copy(queue, pw_view, b_pw, is_blocking=False)
        cl.enqueue_copy(queue, ds, bds, is_blocking=False)
        cl.enqueue_copy(queue, ints, bis, is_blocking=True)

        max_a = int(aw_view.max()) if active_primary_count else 0
        max_p = int(pw_view.max()) if active_path_count else 0

        a_grid = None
        if max_a > 0:
            a_host = actions_flat[:max_a * active_primary_count * 2]
            cl.enqueue_copy(queue, a_host, b_actions, is_blocking=(max_p == 0))
            a_grid = a_host.reshape(max_a, active_primary_count, 2)
        p_grid = None
        ps_grid = None
        if max_p > 0:
            p_host = paths_flat[:max_p * active_path_count * 4]
            ps_host = psteps_flat[:max_p * active_path_count]
            cl.enqueue_copy(queue, p_host, b_paths, is_blocking=False)
            cl.enqueue_copy(queue, ps_host, b_psteps, is_blocking=True)
            p_grid = p_host.reshape(max_p, active_path_count, 4)
            ps_grid = ps_host.reshape(max_p, active_path_count)

        next_active = []
        for tid, i in enumerate(active_list):
            is_primary = i < primary_count
            has_path_buf = tid < active_path_count
            acount = int(aw_view[tid]) if is_primary else 0
            pcount = int(pw_view[tid]) if has_path_buf else 0
            outcome_code = int(ints[i, 2])
            if outcome_code == 0:
                if acount:
                    action_chunks[i].append(a_grid[:acount, tid].copy())
                if pcount:
                    path_chunks[i].append(p_grid[:pcount, tid].copy())
                    pstep_chunks[i].append(ps_grid[:pcount, tid].copy())
                next_active.append(i)
                continue

            slot_i = i if is_primary else (i % primary_count)
            trial_k = 0 if is_primary else (i // primary_count)
            outcome = outcomes[outcome_code]
            steps = int(ints[i, 0])
            pos = (float(ds[i, 0]), float(ds[i, 1]))
            fuel_rem = float(ds[i, 3])
            peak_overlap = float(ds[i, 9]) if config.goal_platform_enabled else 0.0
            peak_goal_progress = 1.0 if outcome is Outcome.SUCCESS else float(ds[i, 11])
            food_unique_count = int(ints[i, 6])

            pmat = None
            psarr = None
            if has_path_buf:
                if path_chunks[i]:
                    if pcount:
                        path_chunks[i].append(p_grid[:pcount, tid])
                        pstep_chunks[i].append(ps_grid[:pcount, tid])
                    pmat = np.concatenate(path_chunks[i], axis=0)
                    psarr = np.concatenate(pstep_chunks[i], axis=0)
                elif pcount:
                    pmat = p_grid[:pcount, tid].copy()
                    psarr = ps_grid[:pcount, tid].copy()
                path_chunks[i].clear()
                pstep_chunks[i].clear()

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
                last_pt = start
                if pmat is not None:
                    parts_x.append(pmat[:, 0].astype(np.float64))
                    parts_y.append(pmat[:, 1].astype(np.float64))
                    parts_s.append(psarr.astype(np.int64))
                    last_pt = (float(pmat[-1, 0]), float(pmat[-1, 1]))
                if last_pt != pos:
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

            fitness = _score_from_counts(
                outcome, steps, config.step_limit, pos, start, unique_cells, last_discovery_step,
                b_width, b_height, config.goal_platform_enabled, peak_overlap,
                geodesic_shaping=geodesic_shaping, peak_goal_progress=peak_goal_progress,
                fuel_remaining=fuel_rem, fuel_capacity=fuel.capacity,
                food_unique_count=food_unique_count, total_food=nfood,
            )
            trial_fitness[slot_i][trial_k] = fitness
            trial_done[slot_i] += 1

            if is_primary:
                orig_i = order[slot_i]
                wp_index = int(ints[i, 1])
                fuel_consumed = float(ds[i, 4])
                fuel_recharged = float(ds[i, 5])
                detector_fuel = float(ds[i, 6])
                food_fuel_gained = float(ds[i, 14])
                food_collected_count = int(ints[i, 5])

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
                action_chunks[i].clear()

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

                primary_results[slot_i] = EpisodeResult(
                    config.seed, generation, offset + orig_i + 1, outcome, steps,
                    progress_score, fitness, genomes[orig_i], path, path_steps,
                    path_headings, path_fuel, fuel_rem, fuel_consumed,
                    fuel_recharged, fuel, config.map_definition, sensor,
                    detector_fuel, families[orig_i], names[orig_i], parents[orig_i],
                    config.step_limit, None, FITNESS_VERSION, "opencl",
                    actions, config.goal_platform_enabled, peak_overlap,
                    peak_goal_progress, geodesic_shaping,
                    food_collected_count, food_unique_count, food_fuel_gained,
                    spawn_jitter_deg,
                )

            if trial_done[slot_i] == trial_count:
                res = primary_results[slot_i]
                if trial_count == 3:
                    f0, fp, fn = trial_fitness[slot_i]
                    combined = 0.7 * ((f0 + fp + fn) / 3.0) + 0.3 * min(f0, fp, fn)
                    res = replace(res, fitness=combined)
                results.append(res)
                if on_result is not None:
                    on_result(res)
        active_list = next_active
    return sorted(results, key=lambda r: r.candidate)
