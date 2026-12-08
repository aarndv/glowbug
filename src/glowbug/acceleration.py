"""Optional resident OpenCL evaluation with bounded, reusable trace buffers."""
from __future__ import annotations

_INSTALL = "Install GPU support with: .venv\\Scripts\\python -m pip install -e .[gpu]"
_STATE = None
_CHUNK_STEPS = 64
_TILE_SIZE = 4096
_WORK_BUDGET = 32_000_000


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
        queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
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


def evaluate_batch(config, genomes, generation, family_names, codenames, parent_codes,
                   stop_event, on_result):
    """Simulate independent candidates on the GPU and publish completed episodes.

    Map, genomes and state stay on the device. Only bounded trace chunks and
    terminal state return to the CPU; no CPU Episode.step calls are made.
    """
    state, message = _opencl()
    if state is None:
        raise RuntimeError(message)
    if config.step_limit > 2**31 - 1:
        raise ValueError("GPU step indexing supports up to 2,147,483,647 steps; using CPU for this run")
    device = state[4]
    tile_size = min(_TILE_SIZE, max(1, int(device.max_mem_alloc_size) // (_CHUNK_STEPS * 8 * 8)),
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


def _evaluate_tile(runtime, config, genomes, generation, families, names, parents,
                   offset, stop_event, on_result):
    np, cl, ctx, queue, device, _, program, kernel = runtime
    from .geometry import Circle, Rect
    from .simulation import Episode, Outcome, Scenario
    from .training import ReactivePolicy, result_from_episode
    n = len(genomes)
    chunk_steps = min(_CHUNK_STEPS, max(1, _WORK_BUDGET // (n * _step_work(config, genomes))))
    course = config.map_definition.course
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
    angles = np.zeros((n, 32), np.float64)
    weights = np.zeros((n, 66), np.float64)
    counts = np.array([len(g.ray_angles) for g in genomes], np.int32)
    for i, genome in enumerate(genomes):
        count = counts[i]
        angles[i, :count] = genome.ray_angles
        weights[i, 0] = genome.weights[0]
        weights[i, 1:1+count] = genome.weights[1:1+count]
        weights[i, 33] = genome.weights[1+count]
        weights[i, 34:34+count] = genome.weights[2+count:]
    ds = np.zeros((n, 10), np.float64)
    ds[:, :2] = config.map_definition.start
    ds[:, 3] = config.fuel_config.start_amount
    ds[:, 7:9] = config.map_definition.start
    from .goal import body_overlap
    if config.goal_platform_enabled:
        ds[:, 9] = body_overlap(config.map_definition.start, config.map_definition.waypoints[-1], 12.0)
    ints = np.zeros((n, 3), np.int32)
    waypoints = np.array(config.map_definition.waypoints, np.float64).reshape(-1, 2)
    if not len(waypoints):
        raise ValueError("GPU evaluation requires a validated map with a goal")
    mf = cl.mem_flags
    def upload(array, writable=False):
        flag = mf.READ_WRITE if writable else mf.READ_ONLY
        return cl.Buffer(ctx, flag | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(array))
    bds, bis = upload(ds, True), upload(ints, True)
    static = [upload(a) for a in (angles, counts, weights, types, geometry, counts_v, vertices)]
    bwps = upload(waypoints)
    trace = np.empty((n, chunk_steps, 8), np.float64)
    written = np.empty(n, np.int32)
    bt = cl.Buffer(ctx, mf.WRITE_ONLY, trace.nbytes)
    bn = cl.Buffer(ctx, mf.WRITE_ONLY, written.nbytes)
    bounds = cl.cltypes.make_double4(course.bounds.left, course.bounds.top, course.bounds.right, course.bounds.bottom)
    fuel, sensor = config.fuel_config, config.sensor_config
    kernel.set_args(bds, bis, *static, np.int32(len(obstacles)), bounds, bwps, np.int32(len(waypoints)),
                    np.int32(config.step_limit), np.int32(config.goal_platform_enabled), np.float64(fuel.capacity), np.float64(fuel.movement_cost),
                    np.float64(fuel.recharge_multiplier), np.float64(fuel.charge_range), np.int32(fuel.recharge_at_walls),
                    np.float64(sensor.fuel_per_ray_second), np.float64(sensor.ray_length), np.int32(chunk_steps), bt, bn)
    paths = [[config.map_definition.start] for _ in genomes]
    path_steps = [[0] for _ in genomes]
    headings = [[0.0] for _ in genomes]
    fuels = [[fuel.start_amount] for _ in genomes]
    action_chunks = [[] for _ in genomes]
    emitted = set()
    results = []
    outcomes = (Outcome.RUNNING, Outcome.SUCCESS, Outcome.COLLISION, Outcome.OUT_OF_FUEL, Outcome.TIMEOUT)
    while len(emitted) < n:
        if stop_event is not None and stop_event.is_set():
            break
        prior_steps = ints[:, 0].copy()
        cl.enqueue_nd_range_kernel(queue, kernel, (n,), None)
        cl.enqueue_copy(queue, trace, bt, is_blocking=False)
        cl.enqueue_copy(queue, written, bn, is_blocking=False)
        cl.enqueue_copy(queue, ds, bds, is_blocking=False)
        cl.enqueue_copy(queue, ints, bis, is_blocking=True)
        for i in range(n):
            count = int(written[i])
            if count:
                rows = trace[i, :count]
                action_chunks[i].append(rows[:, 4:6].copy())
                keep = np.flatnonzero(rows[:, 6])
                if len(keep):
                    paths[i].extend(map(tuple, rows[keep, :2].tolist()))
                    path_steps[i].extend((prior_steps[i] + keep + 1).tolist())
                    headings[i].extend(rows[keep, 2].tolist())
                    fuels[i].extend(rows[keep, 3].tolist())
            if int(ints[i, 2]) == 0 or i in emitted:
                continue
            ep = Episode(Scenario.SCRIPTED, policy=ReactivePolicy(genomes[i], sensor),
                         fuel_config=fuel, map_definition=config.map_definition,
                         sensor_config=sensor, step_limit=config.step_limit, goal_platform_enabled=config.goal_platform_enabled)
            ep.position = tuple(ds[i, :2]); ep.heading = float(ds[i, 2]); ep.fuel = float(ds[i, 3])
            ep.fuel_consumed = float(ds[i, 4]); ep.fuel_recharged = float(ds[i, 5])
            ep.detector_fuel_consumed = float(ds[i, 6])
            ep.peak_goal_overlap = float(ds[i, 9])
            ep.steps, ep.waypoint_index = map(int, ints[i, :2])
            ep.outcome = outcomes[int(ints[i, 2])]
            ep.path, ep.path_steps, ep.path_headings, ep.path_fuel = paths[i], path_steps[i], headings[i], fuels[i]
            actions = tuple(map(tuple, np.concatenate(action_chunks[i]).tolist())) if action_chunks[i] else ()
            result = result_from_episode(config, ep, genomes[i], generation, offset+i+1, families[i], names[i],
                                         parents[i], evaluation_backend="opencl", action_trace=actions)
            emitted.add(i); results.append(result)
            action_chunks[i].clear()
            if on_result is not None:
                on_result(result)
    return results
