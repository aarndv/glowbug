"""Persistent named run settings."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .seeds import default_seed_path
from .simulation import FuelConfig, SensorConfig
from .training import DEFAULT_MUTATION_PERCENTAGE, TrainingConfig


@dataclass(frozen=True)
class RunPreset:
    name: str
    population_size: int
    generation_limit: int
    step_limit: int
    kill_percentage: float
    fuel_config: FuelConfig
    sensor_config: SensorConfig
    seed_mode: str = "random"
    seed: int = 0
    mutation_percentage: float = DEFAULT_MUTATION_PERCENTAGE
    evaluation_backend: str = "cpu"
    protect_top: int = 0
    saved_at: str = ""
    brain_type: str = "linear"
    geodesic_shaping: bool = False
    adaptive_mutation: bool = False


def default_preset_path() -> Path:
    """Return the per-user location used for saved run presets."""
    return default_seed_path().parent / "run-presets.json"


def builtin_presets() -> tuple[RunPreset, ...]:
    """Curated ready-to-run built-in presets for common training workflows."""
    return (
        RunPreset(
            name="Quick Explore",
            population_size=200, generation_limit=40, step_limit=900,
            kill_percentage=90.0, protect_top=4, mutation_percentage=20.0,
            fuel_config=FuelConfig(), sensor_config=SensorConfig(),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
        ),
        RunPreset(
            name="Maze Solver (MLP)",
            population_size=500, generation_limit=120, step_limit=1800,
            kill_percentage=92.0, protect_top=8, mutation_percentage=22.0,
            fuel_config=FuelConfig(), sensor_config=SensorConfig(ray_length=180.0, min_rays=6, max_rays=20),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
        ),
        RunPreset(
            name="Deep Memory (Recurrent)",
            population_size=400, generation_limit=100, step_limit=2000,
            kill_percentage=90.0, protect_top=6, mutation_percentage=25.0,
            fuel_config=FuelConfig(), sensor_config=SensorConfig(ray_length=175.0, min_rays=6, max_rays=18),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="recurrent", geodesic_shaping=True, adaptive_mutation=True,
        ),
        RunPreset(
            name="Mega Swarm (GPU)",
            population_size=2000, generation_limit=60, step_limit=1500,
            kill_percentage=95.0, protect_top=15, mutation_percentage=20.0,
            fuel_config=FuelConfig(), sensor_config=SensorConfig(),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
        ),
        RunPreset(
            name="Fuel Survival",
            population_size=350, generation_limit=80, step_limit=2200,
            kill_percentage=90.0, protect_top=5, mutation_percentage=20.0,
            fuel_config=FuelConfig(start_amount=65.0, capacity=100.0, movement_cost=0.045, recharge_multiplier=1.4, charge_range=95.0),
            sensor_config=SensorConfig(ray_length=165.0, min_rays=4, max_rays=16, fuel_per_ray_second=0.02),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
        ),
        RunPreset(
            name="Classic Linear",
            population_size=250, generation_limit=80, step_limit=900,
            kill_percentage=95.0, protect_top=2, mutation_percentage=20.0,
            fuel_config=FuelConfig(), sensor_config=SensorConfig(),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="linear", geodesic_shaping=False, adaptive_mutation=False,
        ),
    )


_TOP_FIELDS = {"version", "presets"}
_PRESET_FIELDS = {
    "name", "population_size", "generation_limit", "step_limit", "kill_percentage", "mutation_percentage",
    "fuel_config", "sensor_config", "seed_mode", "seed", "evaluation_backend", "protect_top", "saved_at",
    "brain_type", "geodesic_shaping", "adaptive_mutation",
}


def _valid_preset(preset: RunPreset) -> RunPreset:
    if not isinstance(preset, RunPreset):
        raise ValueError("preset must be a RunPreset")
    if not isinstance(preset.name, str) or not preset.name.strip():
        raise ValueError("preset name must not be empty")
    if "\r" in preset.name or "\n" in preset.name:
        raise ValueError("preset name must fit on one line")
    if preset.seed_mode not in ("random", "manual", "saved"):
        raise ValueError("seed_mode must be 'random', 'manual', or 'saved'")
    if isinstance(preset.seed, bool) or not isinstance(preset.seed, int) or preset.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(preset.fuel_config, FuelConfig):
        raise ValueError("fuel_config must be a FuelConfig")
    if not isinstance(preset.sensor_config, SensorConfig):
        raise ValueError("sensor_config must be a SensorConfig")
    if not isinstance(preset.saved_at, str):
        raise ValueError("saved_at must be a string")
    if "\r" in preset.saved_at or "\n" in preset.saved_at:
        raise ValueError("saved_at must fit on one line")
    try:
        TrainingConfig(
            seed=preset.seed,
            population_size=preset.population_size,
            generation_limit=preset.generation_limit,
            step_limit=preset.step_limit,
            kill_percentage=preset.kill_percentage,
            fuel_config=preset.fuel_config,
            sensor_config=preset.sensor_config,
            mutation_percentage=preset.mutation_percentage,
            evaluation_backend=preset.evaluation_backend,
            protect_top=preset.protect_top,
            brain_type=preset.brain_type,
            geodesic_shaping=preset.geodesic_shaping,
            adaptive_mutation=preset.adaptive_mutation,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid run settings: {exc}") from exc
    return RunPreset(
        name=preset.name.strip(), population_size=preset.population_size,
        generation_limit=preset.generation_limit, step_limit=preset.step_limit,
        kill_percentage=preset.kill_percentage, fuel_config=preset.fuel_config,
        sensor_config=preset.sensor_config, mutation_percentage=preset.mutation_percentage,
        seed_mode=preset.seed_mode, seed=preset.seed,
        evaluation_backend=preset.evaluation_backend,
        protect_top=preset.protect_top,
        saved_at=preset.saved_at.strip(),
        brain_type=preset.brain_type,
        geodesic_shaping=preset.geodesic_shaping,
        adaptive_mutation=preset.adaptive_mutation,
    )


def _from_record(record: Any, index: int) -> RunPreset:
    label = f"preset {index}"
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be an object")
    missing = (_PRESET_FIELDS - {"mutation_percentage", "evaluation_backend", "protect_top", "saved_at", "brain_type", "geodesic_shaping", "adaptive_mutation"}) - record.keys()
    extra = record.keys() - _PRESET_FIELDS
    if missing or extra:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(sorted(missing)))
        if extra:
            details.append("unknown fields: " + ", ".join(sorted(extra)))
        raise ValueError(f"{label} has " + "; ".join(details))
    for key in ("fuel_config", "sensor_config"):
        if not isinstance(record[key], dict):
            raise ValueError(f"{label} {key} must be an object")
    fuel_fields = set(FuelConfig.__dataclass_fields__)
    sensor_fields = set(SensorConfig.__dataclass_fields__)
    for key, expected in (("fuel_config", fuel_fields), ("sensor_config", sensor_fields)):
        fields = record[key]
        optional_inner = {"recharge_at_walls"} if key == "fuel_config" else set()
        missing_inner, extra_inner = (expected - fields.keys()) - optional_inner, fields.keys() - expected
        if missing_inner or extra_inner:
            details = []
            if missing_inner:
                details.append("missing fields: " + ", ".join(sorted(missing_inner)))
            if extra_inner:
                details.append("unknown fields: " + ", ".join(sorted(extra_inner)))
            raise ValueError(f"{label} {key} has " + "; ".join(details))
    try:
        preset = RunPreset(
            name=record["name"], population_size=record["population_size"],
            generation_limit=record["generation_limit"], step_limit=record["step_limit"],
            kill_percentage=record["kill_percentage"],
            fuel_config=FuelConfig(**record["fuel_config"]),
            sensor_config=SensorConfig(**record["sensor_config"]),
            mutation_percentage=record.get("mutation_percentage", 0.0),
            evaluation_backend=record.get("evaluation_backend", "cpu"),
            seed_mode=record["seed_mode"], seed=record["seed"],
            protect_top=record.get("protect_top", 0),
            saved_at=record.get("saved_at", ""),
            brain_type=record.get("brain_type", "linear"),
            geodesic_shaping=record.get("geodesic_shaping", False),
            adaptive_mutation=record.get("adaptive_mutation", False),
        )
        return _valid_preset(preset)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} is invalid: {exc}") from exc


def load_presets(path: str | Path | None = None) -> list[RunPreset]:
    source = Path(path) if path is not None else default_preset_path()
    if not source.exists():
        return []
    try:
        with source.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read run presets from {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Run preset file must contain a JSON object")
    missing, extra = _TOP_FIELDS - data.keys(), data.keys() - _TOP_FIELDS
    if missing or extra:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(sorted(missing)))
        if extra:
            details.append("unknown fields: " + ", ".join(sorted(extra)))
        raise ValueError("Run preset file has " + "; ".join(details))
    if isinstance(data["version"], bool) or not isinstance(data["version"], int) or data["version"] != 1:
        raise ValueError(f"Unsupported run preset file version: {data['version']!r}")
    if not isinstance(data["presets"], list):
        raise ValueError("Run preset file 'presets' must be an array")
    return [_from_record(record, index) for index, record in enumerate(data["presets"], 1)]


def save_preset(preset: RunPreset, path: str | Path | None = None) -> RunPreset:
    saved = _valid_preset(preset)
    if not saved.saved_at:
        saved = replace(saved, saved_at=date.today().isoformat())
    destination = Path(path) if path is not None else default_preset_path()
    entries = load_presets(destination)
    folded = saved.name.casefold()
    entries = [entry for entry in entries if entry.name.casefold() != folded]
    entries.append(saved)
    data = {
        "version": 1,
        "presets": [
            {
                "name": entry.name,
                "saved_at": entry.saved_at,
                "population_size": entry.population_size,
                "generation_limit": entry.generation_limit,
                "step_limit": entry.step_limit,
                "kill_percentage": entry.kill_percentage,
                "protect_top": entry.protect_top,
                "mutation_percentage": entry.mutation_percentage,
                "evaluation_backend": entry.evaluation_backend,
                "brain_type": entry.brain_type,
                "geodesic_shaping": entry.geodesic_shaping,
                "adaptive_mutation": entry.adaptive_mutation,
                "fuel_config": asdict(entry.fuel_config),
                "sensor_config": asdict(entry.sensor_config),
                "seed_mode": entry.seed_mode,
                "seed": entry.seed,
            }
            for entry in entries
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=destination.parent, delete=False) as stream:
            temporary = stream.name
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return saved
