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
    protect_top: int = 4
    saved_at: str = ""
    brain_type: str = "mlp"
    geodesic_shaping: bool = True
    adaptive_mutation: bool = True
    description: str = ""
    spawn_jitter_deg: float = 0.0


def default_preset_path() -> Path:
    """Return the per-user location used for saved run presets."""
    return default_seed_path().parent / "run-presets.json"


def builtin_presets() -> tuple[RunPreset, ...]:
    """Curated ready-to-run built-in presets tuned to Glowbug's simulation physics."""
    return (
        # 1. Balanced GPU default: 512 agents (~77 survivors at 85% kill, 8 protected
        # elites) with 2048 steps (~34 s @ 60 Hz) and v8 coupled fuel/food sensors.
        RunPreset(
            name="Universal (GPU)",
            population_size=512, generation_limit=100, step_limit=2048,
            kill_percentage=85.0, protect_top=8, mutation_percentage=12.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=175.0, min_rays=6, max_rays=18, fuel_per_ray_second=0.35),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="All-map GPU default: balanced MLP, v8 survival fitness, and coupled energy.",
        ),
        # 2. Rapid prototyping: half population and 1024-step horizon with 14%
        # mutation for fast signal on new maps.
        RunPreset(
            name="Quick Iteration",
            population_size=256, generation_limit=40, step_limit=1024,
            kill_percentage=82.0, protect_top=4, mutation_percentage=14.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=160.0, min_rays=4, max_rays=16, fuel_per_ray_second=0.35),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Fast GPU smoke test for rapid map prototyping and quick behavior checks.",
        ),
        # 3. Coupled Foraging & Energy: tighter battery than default with food pickups and
        # reduced interior-only charging rewards slowing down to graze and routing via orbs.
        RunPreset(
            name="Foraging & Energy",
            population_size=256, generation_limit=80, step_limit=1800,
            kill_percentage=82.0, protect_top=6, mutation_percentage=12.0,
            fuel_config=FuelConfig(
                start_amount=50.0, capacity=100.0, movement_cost=0.068,
                recharge_multiplier=0.50, charge_range=48.0, recharge_at_walls=False,
                basal_cost_per_second=0.95, speed_drag_exponent=2.0,
            ),
            sensor_config=SensorConfig(ray_length=175.0, min_rays=4, max_rays=16, fuel_per_ray_second=0.45),
            evaluation_backend="cpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Coupled energy economy: scarce battery rewards food foraging and speed control.",
        ),
        # 4. Robust Generalization: ±30° multi-trial spawn jitter forces genuine
        # reactive sensor-driven navigation instead of open-loop trajectory memorization.
        RunPreset(
            name="Spawn Jitter (±30°)",
            population_size=128, generation_limit=60, step_limit=1500,
            kill_percentage=80.0, protect_top=6, mutation_percentage=12.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=175.0, min_rays=6, max_rays=16, fuel_per_ray_second=0.35),
            evaluation_backend="cpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            spawn_jitter_deg=30.0,
            description="3-trial heading jitter (0°, ±30°) forces reactive sensor use over memorization.",
        ),
        # 5. High-tortuosity mazes: recurrent state tracks recent turns across a 2560-step
        # (~42.7 s) horizon; 12% mutation stabilizes recurrent weight updates.
        RunPreset(
            name="Labyrinth Memory",
            population_size=512, generation_limit=140, step_limit=2560,
            kill_percentage=85.0, protect_top=8, mutation_percentage=12.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=185.0, min_rays=6, max_rays=18, fuel_per_ray_second=0.30),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="recurrent", geodesic_shaping=True, adaptive_mutation=True,
            description="Recurrent memory brain for switchbacks, spirals, and high-tortuosity mazes.",
        ),
        # 6. Tight obstacle fields: dense 12-24 short (145 px) rays with halved ray fuel
        # cost (0.18/s) and fine 11% mutation + 10 elites to preserve clean threading.
        RunPreset(
            name="Corridor Precision",
            population_size=512, generation_limit=120, step_limit=1536,
            kill_percentage=90.0, protect_top=10, mutation_percentage=11.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=145.0, min_rays=12, max_rays=24, fuel_per_ray_second=0.18),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="High-density short rays and fine mutation for tight obstacle-field courses.",
        ),
        # 7. Broad parallel search: 2048 GPU agents with 94% kill (~123 survivors, 16
        # elites) to sample deceptive local optima in parallel.
        RunPreset(
            name="Mega Swarm (GPU)",
            population_size=2048, generation_limit=75, step_limit=2048,
            kill_percentage=94.0, protect_top=16, mutation_percentage=16.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=175.0, min_rays=6, max_rays=18, fuel_per_ray_second=0.35),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Large 2048-agent GPU swarm for broad search on deceptive or difficult maps.",
        ),
        # 8. Long convergence: 768 agents x 250 gens with 92% kill (~61 survivors, 12
        # elites) and low 12% mutation for late-stage trajectory polishing.
        RunPreset(
            name="Deep Marathon",
            population_size=768, generation_limit=250, step_limit=2048,
            kill_percentage=92.0, protect_top=12, mutation_percentage=12.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=180.0, min_rays=6, max_rays=20, fuel_per_ray_second=0.30),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="250-generation convergence run with strong elitism and low-noise polishing.",
        ),
        # 9. Energy-constrained routing: tighter than default (42 start / 80 cap, 0.075/px,
        # 1.0/s basal) with 0.65x interior-only charging within 45 px of obstacles.
        RunPreset(
            name="Fuel Scarcity",
            population_size=512, generation_limit=120, step_limit=2560,
            kill_percentage=90.0, protect_top=8, mutation_percentage=15.0,
            fuel_config=FuelConfig(
                start_amount=42.0, capacity=80.0, movement_cost=0.075,
                recharge_multiplier=0.65, charge_range=45.0, recharge_at_walls=False,
                basal_cost_per_second=1.0, speed_drag_exponent=2.0,
            ),
            sensor_config=SensorConfig(ray_length=165.0, min_rays=4, max_rays=16, fuel_per_ray_second=0.40),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Scarce fuel with interior-only charging forces obstacle-hugging energy paths.",
        ),
        # 10. Fixed-tank efficiency: recharge disabled (0.0x), full 100-fuel tank at 0.050/px
        # rewards direct, cruise-speed shortest paths without recharging.
        RunPreset(
            name="Single-Tank Sprint",
            population_size=512, generation_limit=100, step_limit=2048,
            kill_percentage=90.0, protect_top=8, mutation_percentage=15.0,
            fuel_config=FuelConfig(
                start_amount=100.0, capacity=100.0, movement_cost=0.050,
                recharge_multiplier=0.0, charge_range=65.0, recharge_at_walls=False,
                basal_cost_per_second=0.65, speed_drag_exponent=2.0,
            ),
            sensor_config=SensorConfig(ray_length=180.0, min_rays=4, max_rays=14, fuel_per_ray_second=0.25),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Zero recharging: fixed tank rewards direct, high-efficiency shortest paths.",
        ),
        # 11. Sensor parsimony: heavy 0.85/ray/s drain (~13.6 fuel/s at 16 rays vs ~1.7/s at
        # 2 rays) creates strong selection pressure for lean 2-6 detector morphologies.
        RunPreset(
            name="Minimalist Sensors",
            population_size=512, generation_limit=120, step_limit=2048,
            kill_percentage=90.0, protect_top=8, mutation_percentage=16.0,
            fuel_config=FuelConfig(
                start_amount=70.0, capacity=100.0, movement_cost=0.045,
                recharge_multiplier=0.70, charge_range=55.0, recharge_at_walls=False,
                basal_cost_per_second=0.60, speed_drag_exponent=2.0,
            ),
            sensor_config=SensorConfig(ray_length=180.0, min_rays=2, max_rays=16, fuel_per_ray_second=0.85),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="High per-ray fuel drain evolves lean 2-6 detector arrays instead of dense fans.",
        ),
        # 12. Time-attack optimization: 95% kill (~26 survivors, 6 elites), tight 1024-step
        # clock (~17 s), extra starting tank for sprinting, and 200 px lookahead.
        RunPreset(
            name="Speedrunner",
            population_size=512, generation_limit=100, step_limit=1024,
            kill_percentage=95.0, protect_top=6, mutation_percentage=13.0,
            fuel_config=FuelConfig(start_amount=80.0),
            sensor_config=SensorConfig(ray_length=200.0, min_rays=6, max_rays=16, fuel_per_ray_second=0.25),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="High purge pressure, long lookahead, and tight clock to minimize finish time.",
        ),
        # 13. Pure exploration without geodesic hints: doubled 1024 population, 88% kill
        # (~123 survivors), and 17% mutation to discover goals through raw coverage.
        RunPreset(
            name="Unguided Discovery",
            population_size=1024, generation_limit=120, step_limit=2048,
            kill_percentage=88.0, protect_top=10, mutation_percentage=17.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=180.0, min_rays=4, max_rays=18, fuel_per_ray_second=0.30),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=False, adaptive_mutation=True,
            description="No geodesic shaping: larger population discovers goals via pure ray coverage.",
        ),
        # 14. Lineage diversity: gentle 75% kill (~128 survivors, 4 elites), 18% mutation,
        # and wide 2-24 ray bounds let multiple morphological niches coexist.
        RunPreset(
            name="Speciation Lab",
            population_size=512, generation_limit=120, step_limit=2048,
            kill_percentage=75.0, protect_top=4, mutation_percentage=18.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=170.0, min_rays=2, max_rays=24, fuel_per_ray_second=0.30),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Low purge rate and wide 2-24 ray range keep diverse lineages coexisting.",
        ),
        # 15. Control baseline: direct linear reflex policy with geodesic shaping and
        # adaptive mutation disabled for clean A/B comparisons.
        RunPreset(
            name="Classic Linear",
            population_size=256, generation_limit=80, step_limit=1024,
            kill_percentage=92.0, protect_top=3, mutation_percentage=20.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=155.0, min_rays=4, max_rays=16, fuel_per_ray_second=0.35),
            evaluation_backend="gpu", saved_at="Built-in",
            brain_type="linear", geodesic_shaping=False, adaptive_mutation=False,
            description="Baseline linear reflex brain without shaping or adaptive mutation for A/B.",
        ),
        # 16. CPU fallback: 64 agents with 85% kill (~10 survivors, 2 elites) keeps CPU
        # generations responsive without collapsing genetic diversity.
        RunPreset(
            name="CPU Lightweight",
            population_size=64, generation_limit=50, step_limit=1200,
            kill_percentage=85.0, protect_top=2, mutation_percentage=16.0,
            fuel_config=FuelConfig(),
            sensor_config=SensorConfig(ray_length=165.0, min_rays=4, max_rays=14, fuel_per_ray_second=0.35),
            evaluation_backend="cpu", saved_at="Built-in",
            brain_type="mlp", geodesic_shaping=True, adaptive_mutation=True,
            description="Lightweight CPU run with a healthy survivor pool for machines without GPU.",
        ),
    )


_TOP_FIELDS = {"version", "presets"}
_PRESET_FIELDS = {
    "name", "population_size", "generation_limit", "step_limit", "kill_percentage", "mutation_percentage",
    "fuel_config", "sensor_config", "seed_mode", "seed", "evaluation_backend", "protect_top", "saved_at",
    "brain_type", "geodesic_shaping", "adaptive_mutation", "description", "spawn_jitter_deg",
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
    if not isinstance(preset.description, str):
        raise ValueError("description must be a string")
    if "\r" in preset.description or "\n" in preset.description:
        raise ValueError("description must fit on one line")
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
            spawn_jitter_deg=preset.spawn_jitter_deg,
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
        description=preset.description.strip(),
        spawn_jitter_deg=float(preset.spawn_jitter_deg),
    )


def _from_record(record: Any, index: int) -> RunPreset:
    label = f"preset {index}"
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be an object")
    missing = (_PRESET_FIELDS - {"mutation_percentage", "evaluation_backend", "protect_top", "saved_at", "brain_type", "geodesic_shaping", "adaptive_mutation", "description", "spawn_jitter_deg"}) - record.keys()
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
        optional_inner = (
            {"recharge_at_walls", "basal_cost_per_second", "speed_drag_exponent"}
            if key == "fuel_config"
            else {"randomize_ray_lengths", "ray_length_jitter_pct"}
        )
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
            mutation_percentage=record.get("mutation_percentage", DEFAULT_MUTATION_PERCENTAGE),
            evaluation_backend=record.get("evaluation_backend", "cpu"),
            seed_mode=record["seed_mode"], seed=record["seed"],
            protect_top=record.get("protect_top", 0),
            saved_at=record.get("saved_at", ""),
            brain_type=record.get("brain_type", "linear"),
            geodesic_shaping=record.get("geodesic_shaping", False),
            adaptive_mutation=record.get("adaptive_mutation", False),
            description=record.get("description", ""),
            spawn_jitter_deg=record.get("spawn_jitter_deg", 0.0),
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
                "spawn_jitter_deg": entry.spawn_jitter_deg,
                "fuel_config": asdict(entry.fuel_config),
                "sensor_config": asdict(entry.sensor_config),
                "seed_mode": entry.seed_mode,
                "seed": entry.seed,
                "description": entry.description,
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
