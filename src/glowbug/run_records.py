"""Versioned persistence for completed or stopped training/comparison runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from .maps import map_from_dict, map_to_dict, validate_map
from .simulation import FuelConfig, Outcome, SensorConfig
from .training import ALGORITHM_VERSION, BRAIN_TYPES, EpisodeResult, PolicyGenome, TrainingConfig, is_valid_weight_count

SCHEMA_VERSION = 3
COURSE_VERSION = 1
CONFIG_VERSION = 3
LEGACY_ALGORITHM_VERSION = "glowbug-evolution-v1"
WEIGHTED_ALGORITHM_VERSION = "glowbug-evolution-weighted-purge-v2"
SUPPORTED_ALGORITHMS = (ALGORITHM_VERSION, WEIGHTED_ALGORITHM_VERSION, LEGACY_ALGORITHM_VERSION)
MAX_FILE_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class RunRecord:
    name: str
    kind: str
    config: TrainingConfig
    results: dict[str, tuple[EpisodeResult, ...]]
    status: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    algorithm_version: str = ALGORITHM_VERSION


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    return float(value)


def _integer(value: Any, where: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}")
    return value


def _settings(fuel, sensor):
    fuel_fields = set(FuelConfig.__dataclass_fields__)
    optional_fuel = {"recharge_at_walls", "basal_cost_per_second", "speed_drag_exponent"}
    if not isinstance(fuel, dict) or (fuel_fields - set(fuel)) - optional_fuel or set(fuel) - fuel_fields:
        raise ValueError("invalid fuel settings fields")
    sensor_fields = set(SensorConfig.__dataclass_fields__)
    optional_sensor = {"randomize_ray_lengths", "ray_length_jitter_pct"}
    if not isinstance(sensor, dict) or (sensor_fields - set(sensor)) - optional_sensor or set(sensor) - sensor_fields:
        raise ValueError("invalid detector settings fields")
    for key, value in fuel.items():
        if key != "recharge_at_walls":
            _finite(value, key)
    for key, value in sensor.items():
        if key in ("min_rays", "max_rays"):
            _integer(value, key, 1)
        elif key == "randomize_ray_lengths":
            if not isinstance(value, bool):
                raise ValueError("randomize_ray_lengths must be a boolean")
        else:
            _finite(value, key)
    return FuelConfig(**fuel), SensorConfig(**sensor)


def _config_dict(config: TrainingConfig) -> dict[str, Any]:
    return {
        "seed": config.seed, "population_size": config.population_size,
        "generation_limit": config.generation_limit, "step_limit": config.step_limit,
        "kill_percentage": config.kill_percentage, "mutation_percentage": config.mutation_percentage,
        "protect_top": getattr(config, "protect_top", 0),
        "evaluation_backend": getattr(config, "evaluation_backend", "cpu"),
        "goal_platform_enabled": config.goal_platform_enabled,
        "brain_type": getattr(config, "brain_type", "linear"),
        "geodesic_shaping": getattr(config, "geodesic_shaping", False),
        "adaptive_mutation": getattr(config, "adaptive_mutation", False),
        "spawn_jitter_deg": getattr(config, "spawn_jitter_deg", 0.0),
        "fuel_config": {k: getattr(config.fuel_config, k) for k in FuelConfig.__dataclass_fields__},
        "sensor_config": {k: getattr(config.sensor_config, k) for k in SensorConfig.__dataclass_fields__},
        "map_definition": map_to_dict(config.map_definition),
    }


def _config_from_dict(data: Any, config_version: int = CONFIG_VERSION) -> TrainingConfig:
    required = {"seed", "population_size", "generation_limit", "step_limit", "kill_percentage",
                "mutation_percentage", "evaluation_backend", "fuel_config", "sensor_config", "map_definition"}
    optional = {"brain_type", "geodesic_shaping", "adaptive_mutation", "spawn_jitter_deg"}
    if config_version >= 2:
        required.add("protect_top")
    if config_version >= 3:
        required.add("goal_platform_enabled")
    if not isinstance(data, dict) or not required <= set(data) or set(data) - required - optional:
        raise ValueError("invalid config fields")
    if not isinstance(data["fuel_config"], dict) or not isinstance(data["sensor_config"], dict):
        raise ValueError("config fuel and sensor settings must be objects")
    try:
        fuel, sensor = _settings(data["fuel_config"], data["sensor_config"])
        kwargs = dict(seed=_integer(data["seed"], "seed"),
                              population_size=_integer(data["population_size"], "population_size", 1),
                              generation_limit=_integer(data["generation_limit"], "generation_limit", 1),
                              step_limit=_integer(data["step_limit"], "step_limit", 1),
                              kill_percentage=_finite(data["kill_percentage"], "kill_percentage"),
                              mutation_percentage=_finite(data["mutation_percentage"], "mutation_percentage"),
                              fuel_config=fuel,
                              sensor_config=sensor,
                              map_definition=map_from_dict(data["map_definition"]))
        if "evaluation_backend" in TrainingConfig.__dataclass_fields__:
            kwargs["evaluation_backend"] = data["evaluation_backend"]
        if "protect_top" in TrainingConfig.__dataclass_fields__:
            kwargs["protect_top"] = _integer(data.get("protect_top", 0), "protect_top")
        kwargs["goal_platform_enabled"] = data.get("goal_platform_enabled", False)
        kwargs["brain_type"] = data.get("brain_type", "linear")
        kwargs["geodesic_shaping"] = data.get("geodesic_shaping", False)
        kwargs["adaptive_mutation"] = data.get("adaptive_mutation", False)
        kwargs["spawn_jitter_deg"] = _finite(data.get("spawn_jitter_deg", 0.0), "spawn_jitter_deg")
        return TrainingConfig(**kwargs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid training config: {exc}") from exc


def _result_dict(r: EpisodeResult) -> dict[str, Any]:
    genome_dict: dict[str, Any] = {
        "weights": list(r.genome.weights),
        "ray_angles": list(r.genome.ray_angles),
        "brain_type": r.genome.brain_type,
    }
    if r.genome.ray_lengths:
        genome_dict["ray_lengths"] = list(r.genome.ray_lengths)
    return {
        "seed": r.seed, "generation": r.generation, "candidate": r.candidate,
        "outcome": r.outcome.value, "steps": r.steps, "progress_score": r.progress_score,
        "fitness": r.fitness,
        "genome": genome_dict,
        "path": [list(p) for p in r.path], "path_steps": list(r.path_steps),
        "path_headings": list(r.path_headings), "path_fuel": list(r.path_fuel),
        "fuel_remaining": r.fuel_remaining, "fuel_consumed": r.fuel_consumed,
        "fuel_recharged": r.fuel_recharged,
        "fuel_config": {k: getattr(r.fuel_config, k) for k in FuelConfig.__dataclass_fields__},
        "map_definition": map_to_dict(r.map_definition),
        "sensor_config": {k: getattr(r.sensor_config, k) for k in SensorConfig.__dataclass_fields__},
        "detector_fuel_consumed": r.detector_fuel_consumed, "family_name": r.family_name,
        "codename": r.codename, "parent_codes": list(r.parent_codes),
        "step_limit": r.step_limit, "baseline_action_seed": r.baseline_action_seed,
        "fitness_version": getattr(r, "fitness_version", _fitness_version()),
        "evaluation_backend": getattr(r, "evaluation_backend", "cpu"),
        "action_trace": [list(a) for a in getattr(r, "action_trace", ())],
        "family_color": _family_color(r.family_name),
        "goal_platform_enabled": r.goal_platform_enabled,
        "peak_goal_overlap": r.peak_goal_overlap,
        "peak_goal_progress": getattr(r, "peak_goal_progress", 0.0),
        "geodesic_shaping": getattr(r, "geodesic_shaping", False),
        "food_collected_count": getattr(r, "food_collected_count", 0),
        "food_unique_count": getattr(r, "food_unique_count", 0),
        "food_fuel_gained": getattr(r, "food_fuel_gained", 0.0),
        "spawn_jitter_deg": getattr(r, "spawn_jitter_deg", 0.0),
    }


def _fitness_version() -> str:
    from .fitness import FITNESS_VERSION
    return FITNESS_VERSION


def _supported_fitness_versions():
    from .fitness import SUPPORTED_FITNESS_VERSIONS
    return SUPPORTED_FITNESS_VERSIONS


def _family_color(name: str):
    from .families import family_color
    return list(family_color(name))


def _result_from_dict(d: Any) -> EpisodeResult:
    fields = {"seed", "generation", "candidate", "outcome", "steps", "progress_score", "fitness", "genome",
              "path", "path_steps", "path_headings", "path_fuel", "fuel_remaining", "fuel_consumed",
              "fuel_recharged", "fuel_config", "map_definition", "sensor_config", "detector_fuel_consumed",
              "family_name", "codename", "parent_codes", "step_limit", "baseline_action_seed",
              "fitness_version", "evaluation_backend", "action_trace", "family_color"}
    optional_fields = {
        "goal_platform_enabled", "peak_goal_overlap", "peak_goal_progress", "geodesic_shaping",
        "food_collected_count", "food_unique_count", "food_fuel_gained", "spawn_jitter_deg",
    }
    if not isinstance(d, dict) or not fields <= set(d) or set(d) - fields - optional_fields:
        raise ValueError("invalid episode result fields")
    if d.get("fitness_version") in ("ray-goal-overlap-v6", "ray-goal-priority-v7", "ray-forage-survival-v8") and not {"goal_platform_enabled", "peak_goal_overlap"} <= set(d):
        raise ValueError("platform episodes require recorded platform settings and overlap")
    enabled = d.get("goal_platform_enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("goal_platform_enabled must be boolean")
    peak_overlap = _finite(d.get("peak_goal_overlap", 0.0), "peak_goal_overlap")
    if not 0 <= peak_overlap <= 1 or (not enabled and peak_overlap):
        raise ValueError("peak goal overlap must be a fraction for an enabled platform")
    for key in ("family_name", "codename", "evaluation_backend", "fitness_version"):
        if not isinstance(d[key], str) or not d[key]:
            raise ValueError(f"{key} must be a nonempty string")
    if d["evaluation_backend"] not in ("cpu", "opencl"):
        raise ValueError("evaluation_backend must be cpu or opencl")
    if d["fitness_version"] not in _supported_fitness_versions():
        raise ValueError("unsupported episode fitness version")
    try:
        outcome = Outcome(d["outcome"])
        if outcome is Outcome.RUNNING:
            raise ValueError("saved result cannot still be running")
        g = d["genome"]
        if not isinstance(g, dict) or not {"weights", "ray_angles"} <= set(g) or set(g) - {"weights", "ray_angles", "brain_type", "ray_lengths"}:
            raise ValueError("invalid genome")
        brain_type = g.get("brain_type", "linear")
        if brain_type not in BRAIN_TYPES:
            raise ValueError("unsupported genome brain_type")
        weights = tuple(_finite(v, "genome weight") for v in g["weights"])
        angles = tuple(_finite(v, "ray angle") for v in g["ray_angles"])
        if not 1 <= len(angles) <= 32 or not is_valid_weight_count(len(weights), len(angles), brain_type):
            raise ValueError("invalid genome dimensions")
        raw_lengths = g.get("ray_lengths", ())
        if not isinstance(raw_lengths, (list, tuple)):
            raise ValueError("invalid genome ray_lengths")
        ray_lengths = tuple(_finite(v, "ray length") for v in raw_lengths)
        if ray_lengths and (len(ray_lengths) != len(angles) or any(v <= 0.0 or v > 2000.0 for v in ray_lengths)):
            raise ValueError("invalid genome ray_lengths dimensions or bounds")
        path = tuple(tuple(_finite(v, "path coordinate") for v in p) for p in d["path"])
        if not path or any(len(p) != 2 or not (0 <= p[0] <= 900 and 0 <= p[1] <= 650) for p in path):
            raise ValueError("invalid path")
        ps = tuple(_integer(v, "path step") for v in d["path_steps"])
        ph = tuple(_finite(v, "path heading") for v in d["path_headings"])
        pf = tuple(_finite(v, "path fuel") for v in d["path_fuel"])
        if not (len(path) == len(ps) == len(ph) == len(pf)) or ps[0] != 0 or any(a > b for a, b in zip(ps, ps[1:])) or ps[-1] > _integer(d["steps"], "steps"):
            raise ValueError("path traces have inconsistent lengths or steps")
        fuel, sensor = _settings(d["fuel_config"], d["sensor_config"])
        map_def = map_from_dict(d["map_definition"])
        actions = tuple(tuple(_finite(v, "action") for v in a) for a in d["action_trace"])
        if any(len(a) != 2 or not (-1 <= a[0] <= 1 and 0 <= a[1] <= 210) for a in actions):
            raise ValueError("action trace values are out of bounds")
        steps = _integer(d["steps"], "steps", 0)
        if steps > _integer(d["step_limit"], "step_limit", 1):
            raise ValueError("episode steps exceed its limit")
        if _integer(d["progress_score"], "progress_score") > 1000:
            raise ValueError("progress score exceeds 1000")
        if actions and len(actions) != steps:
            raise ValueError("action trace length must equal episode steps")
        if d["evaluation_backend"] == "opencl" and steps and not actions:
            raise ValueError("OpenCL episodes require a complete action trace for replay")
        seed = d["baseline_action_seed"]
        if seed is not None:
            seed = _integer(seed, "baseline_action_seed")
        parents = d["parent_codes"]
        if not isinstance(parents, list) or any(not isinstance(p, str) for p in parents):
            raise ValueError("parent_codes must be strings")
        color = d["family_color"]
        if not isinstance(color, list) or len(color) != 3 or any(_integer(x, "family color", 0) > 255 for x in color):
            raise ValueError("invalid family color")
        if color != _family_color(d["family_name"]):
            raise ValueError("family color does not match family identity")
        fuel_values = (_finite(d["fuel_remaining"], "fuel_remaining"),
                       _finite(d["fuel_consumed"], "fuel_consumed"),
                       _finite(d["fuel_recharged"], "fuel_recharged"),
                       _finite(d["detector_fuel_consumed"], "detector_fuel_consumed"))
        if any(value < 0 for value in fuel_values) or fuel_values[0] > fuel.capacity:
            raise ValueError("episode fuel totals are outside configured bounds")
        if any(value < 0 or value > fuel.capacity for value in pf):
            raise ValueError("path fuel is outside configured bounds")
        if path[0] != map_def.start or not math.isclose(pf[0], fuel.start_amount, abs_tol=1e-8):
            raise ValueError("path does not start from the recorded configuration")
        if fuel_values[3] > fuel_values[1] + 1e-8 or not math.isclose(fuel.start_amount - fuel_values[1] + fuel_values[2], fuel_values[0], abs_tol=1e-7):
            raise ValueError("inconsistent fuel totals")
        kwargs = dict(
            seed=_integer(d["seed"], "seed"), generation=_integer(d["generation"], "generation", 1),
            candidate=_integer(d["candidate"], "candidate", 1), outcome=outcome, steps=steps,
            progress_score=_integer(d["progress_score"], "progress_score"), fitness=_finite(d["fitness"], "fitness"),
            genome=PolicyGenome(weights, angles, brain_type, ray_lengths), path=path, path_steps=ps, path_headings=ph, path_fuel=pf,
            fuel_remaining=fuel_values[0], fuel_consumed=fuel_values[1],
            fuel_recharged=fuel_values[2], fuel_config=fuel,
            map_definition=map_def, sensor_config=sensor,
            detector_fuel_consumed=fuel_values[3],
            family_name=d["family_name"], codename=d["codename"], parent_codes=tuple(parents), step_limit=_integer(d["step_limit"], "step_limit", 1),
            baseline_action_seed=seed, goal_platform_enabled=enabled, peak_goal_overlap=peak_overlap,
            peak_goal_progress=_finite(d.get("peak_goal_progress", 0.0), "peak_goal_progress"),
            geodesic_shaping=bool(d.get("geodesic_shaping", False)),
            food_collected_count=_integer(d.get("food_collected_count", 0), "food_collected_count"),
            food_unique_count=_integer(d.get("food_unique_count", 0), "food_unique_count"),
            food_fuel_gained=_finite(d.get("food_fuel_gained", 0.0), "food_fuel_gained"),
            spawn_jitter_deg=_finite(d.get("spawn_jitter_deg", 0.0), "spawn_jitter_deg"))
        result_fields = EpisodeResult.__dataclass_fields__
        if "fitness_version" in result_fields: kwargs["fitness_version"] = d["fitness_version"]
        if "evaluation_backend" in result_fields: kwargs["evaluation_backend"] = d["evaluation_backend"]
        if "action_trace" in result_fields: kwargs["action_trace"] = actions
        return EpisodeResult(**kwargs)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid episode result: {exc}") from exc


def _summary(results: tuple[EpisodeResult, ...]) -> dict[str, Any]:
    by_generation: dict[int, list[EpisodeResult]] = {}
    for r in results:
        by_generation.setdefault(r.generation, []).append(r)
    return {str(g): {"count": len(rs), "best_fitness": max(r.fitness for r in rs),
                     "mean_fitness": sum(r.fitness for r in rs) / len(rs),
                     "outcomes": {o.value: sum(r.outcome is o for r in rs) for o in Outcome if o is not Outcome.RUNNING}}
            for g, rs in sorted(by_generation.items())}


def _validated(record: RunRecord) -> RunRecord:
    if not isinstance(record, RunRecord): raise ValueError("record must be a RunRecord")
    if not isinstance(record.name, str) or not record.name.strip() or len(record.name) > 120: raise ValueError("invalid run name")
    if record.kind not in ("training", "comparison"): raise ValueError("kind must be training or comparison")
    if record.status not in ("completed", "stopped", "error"): raise ValueError("invalid run status")
    if not isinstance(record.config, TrainingConfig): raise ValueError("config must be TrainingConfig")
    if record.algorithm_version == LEGACY_ALGORITHM_VERSION and record.config.protect_top:
        raise ValueError("legacy evolution records cannot claim protected contenders")
    if record.algorithm_version != ALGORITHM_VERSION and record.config.goal_platform_enabled:
        raise ValueError("legacy evolution records cannot claim the new goal platform")
    if not isinstance(record.results, Mapping) or set(record.results) != {"evolved", "random"}:
        raise ValueError("result groups do not match run kind")
    if record.kind == "training" and record.results["random"]:
        raise ValueError("training records must have an empty random group")
    if getattr(record.config, "evaluation_backend", "cpu") not in ("cpu", "gpu"):
        raise ValueError("unsupported evaluation backend")
    if not isinstance(record.created_at, str): raise ValueError("created_at must be a string")
    if record.algorithm_version not in SUPPORTED_ALGORITHMS: raise ValueError("unsupported algorithm version")
    try: datetime.fromisoformat(record.created_at.replace("Z", "+00:00"))
    except ValueError as exc: raise ValueError("created_at must be an ISO timestamp") from exc
    for group, values in record.results.items():
        seen = set()
        for result in values:
            if not isinstance(result, EpisodeResult): raise ValueError("results must contain EpisodeResult values")
            _result_from_dict(_result_dict(result))
            if result.seed != record.config.seed: raise ValueError("result config does not match run config")
            # Training can change courses between generations; each result owns
            # its validated map so historical replay stays faithful.
            if record.kind == "comparison" and result.map_definition != record.config.map_definition:
                raise ValueError("result config does not match run config")
            if result.fuel_config != record.config.fuel_config or result.sensor_config != record.config.sensor_config or result.step_limit != record.config.step_limit:
                raise ValueError("result settings do not match run config")
            if result.goal_platform_enabled != record.config.goal_platform_enabled:
                raise ValueError("result platform settings do not match run config")
            if result.generation > record.config.generation_limit or result.candidate > record.config.population_size:
                raise ValueError("result identity exceeds run budget")
            if (group == "random") != (result.baseline_action_seed is not None):
                raise ValueError("episode policy does not match its result group")
            key = (result.generation, result.candidate)
            if key in seen: raise ValueError(f"duplicate candidate id in {group}")
            seen.add(key)
        if record.status == "completed" and (group == "evolved" or record.kind == "comparison") and len(seen) != record.config.population_size * record.config.generation_limit:
            raise ValueError("completed run does not contain its full episode budget")
    versions = {result.fitness_version for values in record.results.values() for result in values}
    if len(versions) > 1:
        raise ValueError("a run record cannot mix fitness versions")
    return record


def make_record(name: str, kind: str, config: TrainingConfig, results: Mapping[str, Any], status: str = "completed") -> RunRecord:
    if not isinstance(name, str): raise ValueError("run name must be a string")
    if not isinstance(results, Mapping): raise ValueError("results must be grouped in a mapping")
    if not set(results) <= {"evolved", "random"} or "evolved" not in results:
        raise ValueError("invalid result groups")
    groups = {"evolved": tuple(results.get("evolved", ())), "random": tuple(results.get("random", ()))}
    return _validated(RunRecord(name.strip(), kind, config, groups, status))


def record_to_dict(record: RunRecord) -> dict[str, Any]:
    record = _validated(record)
    groups = {name: [_result_dict(r) for r in values] for name, values in record.results.items()}
    versions = {result.fitness_version for values in record.results.values() for result in values}
    record_fitness_version = next(iter(versions), _fitness_version())
    return {"schema_version": SCHEMA_VERSION, "course_version": COURSE_VERSION,
            "config_version": CONFIG_VERSION, "algorithm_version": record.algorithm_version,
            "fitness_version": record_fitness_version, "name": record.name, "kind": record.kind,
            "status": record.status, "created_at": record.created_at,
            "config": _config_dict(record.config), "results": groups,
            "summaries": {key: _record_summaries(record, key, values) for key, values in record.results.items()},
            "batch_summaries": {key: _batch_summary(values) for key, values in record.results.items()}}


def _batch_summary(results: tuple[EpisodeResult, ...]) -> dict[str, Any]:
    from .training import summarize_results
    summary = summarize_results(results)
    return {key: getattr(summary, key) for key in summary.__dataclass_fields__}


def _record_summaries(record, group, results):
    summaries = _summary(results)
    if group != "evolved" or record.algorithm_version not in (ALGORITHM_VERSION, WEIGHTED_ALGORITHM_VERSION):
        return summaries
    # The independent purge stream and complete preceding generations make the
    # original selection reproducible without evaluating any policy again.
    import random
    from .training import _purge_seed, select_survivors
    rng = random.Random(_purge_seed(record.config.seed))
    expected_generation = 1
    for generation in sorted({result.generation for result in results}):
        values = sorted((r for r in results if r.generation == generation), key=lambda r: r.candidate)
        summary = summaries[str(generation)]
        if generation != expected_generation or len(values) != record.config.population_size:
            summary["selection_status"] = "pending" if len(values) < record.config.population_size else "unknown"
            continue
        survivors = select_survivors(values, record.config.kill_percentage, record.config.protect_top, rng)
        protected = sorted(values, key=lambda r: (-r.fitness, r.candidate))[:record.config.protect_top]
        summary.update(selection_status="complete", survivor_candidates=list(survivors),
                       protected_candidates=[r.candidate for r in protected],
                       evicted_candidates=[r.candidate for r in values if r.candidate not in survivors])
        expected_generation += 1
    return summaries


def record_from_dict(data: Any) -> RunRecord:
    fields = {"schema_version", "course_version", "config_version", "algorithm_version", "fitness_version",
              "name", "kind", "status", "created_at", "config", "results", "summaries", "batch_summaries"}
    if not isinstance(data, dict) or set(data) != fields: raise ValueError("invalid run record fields")
    schema = _integer(data["schema_version"], "schema_version")
    course = _integer(data["course_version"], "course_version")
    config_version = _integer(data["config_version"], "config_version")
    algorithm = data["algorithm_version"]
    supported = ((schema, config_version) == (SCHEMA_VERSION, CONFIG_VERSION) and algorithm in SUPPORTED_ALGORITHMS
                 or (schema, config_version) == (2, 2) and algorithm in (WEIGHTED_ALGORITHM_VERSION, LEGACY_ALGORITHM_VERSION)
                 or (schema, config_version, algorithm) == (1, 1, LEGACY_ALGORITHM_VERSION))
    if course != COURSE_VERSION or not supported:
        raise ValueError("unsupported run record, course, config, algorithm, or fitness version")
    if data["fitness_version"] not in _supported_fitness_versions():
        raise ValueError("unsupported run record fitness version")
    if not isinstance(data["results"], dict): raise ValueError("results must be an object")
    groups = {name: tuple(_result_from_dict(r) for r in values) for name, values in data["results"].items() if isinstance(values, list)}
    if len(groups) != len(data["results"]): raise ValueError("result groups must be arrays")
    record = _validated(RunRecord(data["name"], data["kind"], _config_from_dict(data["config"], config_version), groups, data["status"], data["created_at"], algorithm))
    versions = {result.fitness_version for values in groups.values() for result in values}
    if versions and versions != {data["fitness_version"]}:
        raise ValueError("record and episode fitness versions do not match")
    if data["summaries"] != {key: _record_summaries(record, key, values) for key, values in groups.items()}:
        raise ValueError("stored summaries do not match episode results")
    if data["batch_summaries"] != {key: _batch_summary(values) for key, values in groups.items()}:
        raise ValueError("stored batch summaries do not match episode results")
    return record


def save_run_record(record: RunRecord, path: str | Path) -> None:
    payload = json.dumps(record_to_dict(record), indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("run record exceeds maximum file size; existing file was not changed")
    dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True); temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as f:
            temporary = f.name; f.write(payload); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, dest)
    finally:
        if temporary and os.path.exists(temporary): os.unlink(temporary)


def load_run_record(path: str | Path) -> RunRecord:
    source = Path(path)
    if source.stat().st_size > MAX_FILE_BYTES: raise ValueError("run record exceeds maximum file size")
    with source.open(encoding="utf-8") as f:
        data = json.load(f, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid number {value}")))
    return record_from_dict(data)


def _replay(result: EpisodeResult):
    from .simulation import Episode, Scenario
    from .training import policy_for_result
    policy = policy_for_result(result)
    ep = Episode(Scenario.SCRIPTED, policy=policy, fuel_config=result.fuel_config,
                 map_definition=result.map_definition, sensor_config=result.sensor_config,
                 step_limit=result.step_limit)
    # A corrupted short record must not trigger its potentially huge configured
    # budget. One extra attempt also handles zero-step fuel-depletion episodes.
    for _ in range(result.steps + 1):
        if ep.terminal:
            break
        ep.step()
    return ep


def verify_episode(result: EpisodeResult) -> None:
    if not isinstance(result, EpisodeResult): raise ValueError("result must be EpisodeResult")
    ep = _replay(result)
    from .fitness import score_episode
    geodesic_shaping = getattr(result, "geodesic_shaping", False)
    jitter_deg = float(getattr(result, "spawn_jitter_deg", 0.0))
    if jitter_deg > 0.0 and not result.action_trace:
        from .simulation import Episode, Scenario
        from .training import policy_for_result
        jitter_rad = math.radians(jitter_deg)
        f0 = score_episode(ep, version=result.fitness_version, geodesic_shaping=geodesic_shaping)
        scores = [f0]
        for h_off in (jitter_rad, -jitter_rad):
            pol = policy_for_result(result)
            trial = Episode(Scenario.SCRIPTED, policy=pol, fuel_config=result.fuel_config,
                            map_definition=result.map_definition, sensor_config=result.sensor_config,
                            step_limit=result.step_limit, heading_offset=h_off)
            for _ in range(result.step_limit + 1):
                if trial.terminal:
                    break
                trial.step()
            scores.append(score_episode(trial, version=result.fitness_version, geodesic_shaping=geodesic_shaping))
        expected_fitness = 0.7 * (sum(scores) / 3.0) + 0.3 * min(scores)
    else:
        expected_fitness = score_episode(ep, version=result.fitness_version, geodesic_shaping=geodesic_shaping)
    if ep.outcome is not result.outcome or ep.steps != result.steps or ep.score != result.progress_score or not math.isclose(expected_fitness, result.fitness, abs_tol=1e-8):
        raise ValueError("episode replay does not match saved outcome, steps, score, or fitness")
    if not math.isclose(ep.peak_goal_overlap, result.peak_goal_overlap, abs_tol=1e-7):
        raise ValueError("episode replay does not match saved platform overlap")
    path_tolerance = 1e-7 if result.evaluation_backend == "opencl" else 0.0
    same_path = len(ep.path) == len(result.path) and all(
        len(actual) == len(saved) and all(math.isclose(a, b, abs_tol=path_tolerance) for a, b in zip(actual, saved))
        for actual, saved in zip(ep.path, result.path)
    )
    same_headings = len(ep.path_headings) == len(result.path_headings) and all(
        math.isclose(a, b, abs_tol=path_tolerance) for a, b in zip(ep.path_headings, result.path_headings)
    )
    same_path_fuel = len(ep.path_fuel) == len(result.path_fuel) and all(
        math.isclose(a, b, abs_tol=path_tolerance) for a, b in zip(ep.path_fuel, result.path_fuel)
    )
    if not same_path or tuple(ep.path_steps) != result.path_steps or not same_headings or not same_path_fuel:
        raise ValueError("episode replay does not match the saved trajectory or fuel trace")
    if not all(math.isclose(actual, saved, abs_tol=path_tolerance or 1e-8) for actual, saved in (
        (ep.fuel, result.fuel_remaining), (ep.fuel_consumed, result.fuel_consumed),
        (ep.fuel_recharged, result.fuel_recharged), (ep.detector_fuel_consumed, result.detector_fuel_consumed))):
        raise ValueError("episode replay does not match saved fuel totals")


def replay_episode(result: EpisodeResult):
    verify_episode(result)
    return _replay(result)
