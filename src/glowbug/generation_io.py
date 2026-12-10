"""Portable, validated JSON interchange for active generations and specimens.

The files contain plain versioned JSON only; loading never executes serialized code.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .run_records import _config_dict, _config_from_dict
from .training import BRAIN_TYPES, EpisodeResult, PolicyGenome, TrainingConfig, TrainingRun, is_valid_weight_count

SCHEMA_VERSION = 1
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_POPULATION = 100_000
MAX_ID_TEXT = 160


@dataclass(frozen=True)
class GenerationSpecimen:
    candidate: int
    genome: PolicyGenome
    family_name: str
    codename: str
    parent_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationSnapshot:
    config: TrainingConfig
    generation: int
    specimens: tuple[GenerationSpecimen, ...]


@dataclass(frozen=True)
class Specimen:
    genome: PolicyGenome
    family_name: str
    codename: str
    parent_codes: tuple[str, ...] = ()


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_ID_TEXT:
        raise ValueError(f"{label} must contain 1 to {MAX_ID_TEXT} characters")
    return value


def _genome(genome: Any, config: TrainingConfig) -> PolicyGenome:
    if not isinstance(genome, PolicyGenome):
        raise ValueError("genome must be a PolicyGenome")
    if genome.brain_type not in BRAIN_TYPES:
        raise ValueError(f"unsupported brain_type: {genome.brain_type}")
    n = len(genome.ray_angles)
    if not config.sensor_config.min_rays <= n <= config.sensor_config.max_rays or not is_valid_weight_count(len(genome.weights), n, genome.brain_type):
        raise ValueError("genome ray and weight counts do not match detector settings")
    values = (*genome.weights, *genome.ray_angles)
    try:
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
            raise ValueError("genome values must be finite numbers")
    except OverflowError as exc:
        raise ValueError("genome values are outside supported bounds") from exc
    if any(abs(x) > 1_000_000 for x in genome.weights) or any(not 0 <= x < 2*math.pi for x in genome.ray_angles):
        raise ValueError("genome values are outside supported bounds")
    if genome.ray_lengths:
        if len(genome.ray_lengths) != n:
            raise ValueError("genome ray_lengths count must match ray_angles")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0.0 or x > 2000.0 for x in genome.ray_lengths):
            raise ValueError("genome ray_lengths values are outside supported bounds")
    return genome


def _validate_specimen(specimen: Any, config: TrainingConfig, candidate: int | None = None) -> GenerationSpecimen:
    if isinstance(specimen, Specimen):
        specimen = GenerationSpecimen(candidate or 1, specimen.genome, specimen.family_name, specimen.codename, specimen.parent_codes)
    if not isinstance(specimen, GenerationSpecimen):
        raise ValueError("specimens must be GenerationSpecimen values")
    candidate = _positive_int(specimen.candidate, "candidate")
    family = _name(specimen.family_name, "family name")
    codename = _name(specimen.codename, "codename")
    parents = specimen.parent_codes
    if not isinstance(parents, tuple) or len(parents) > 16:
        raise ValueError("parent_codes must be a tuple of at most 16 names")
    parents = tuple(_name(p, "parent code") for p in parents)
    return GenerationSpecimen(candidate, _genome(specimen.genome, config), family, codename, parents)


def validate_generation(snapshot: GenerationSnapshot) -> GenerationSnapshot:
    if not isinstance(snapshot, GenerationSnapshot) or not isinstance(snapshot.config, TrainingConfig):
        raise ValueError("generation must contain a TrainingConfig")
    if isinstance(snapshot.generation, bool) or not isinstance(snapshot.generation, int) or not 1 <= snapshot.generation <= snapshot.config.generation_limit:
        raise ValueError("generation is outside the configured training limit")
    specimens = tuple(_validate_specimen(s, snapshot.config) for s in snapshot.specimens)
    if len(specimens) != snapshot.config.population_size or len(specimens) > MAX_POPULATION:
        raise ValueError("generation must contain exactly one genome per configured candidate")
    if tuple(s.candidate for s in specimens) != tuple(range(1, len(specimens)+1)):
        raise ValueError("candidate IDs must be ordered, unique, and contiguous")
    if len({s.codename for s in specimens}) != len(specimens):
        raise ValueError("candidate codenames must be unique within a generation")
    return GenerationSnapshot(snapshot.config, snapshot.generation, specimens)


def _genome_dict(genome: PolicyGenome) -> dict[str, Any]:
    data: dict[str, Any] = {
        "weights": list(genome.weights),
        "ray_angles": list(genome.ray_angles),
        "brain_type": genome.brain_type,
    }
    if genome.ray_lengths:
        data["ray_lengths"] = list(genome.ray_lengths)
    return data


def _specimen_dict(s: GenerationSpecimen) -> dict[str, Any]:
    return {"candidate": s.candidate, "genome": _genome_dict(s.genome),
            "family_name": s.family_name, "codename": s.codename, "parent_codes": list(s.parent_codes)}


def _specimen_from_dict(data: Any, config: TrainingConfig) -> GenerationSpecimen:
    fields = {"candidate", "genome", "family_name", "codename", "parent_codes"}
    if not isinstance(data, dict) or set(data) != fields:
        raise ValueError("invalid specimen fields")
    raw = data["genome"]
    if (not isinstance(raw, dict) or not {"weights", "ray_angles"} <= set(raw)
            or set(raw) - {"weights", "ray_angles", "brain_type", "ray_lengths"}
            or not isinstance(raw["weights"], list) or not isinstance(raw["ray_angles"], list)):
        raise ValueError("invalid genome fields")
    raw_lengths = raw.get("ray_lengths", [])
    if not isinstance(raw_lengths, list):
        raise ValueError("invalid genome ray_lengths")
    if not isinstance(data["parent_codes"], list):
        raise ValueError("parent_codes must be an array")
    brain_type = raw.get("brain_type", "linear")
    genome = PolicyGenome(tuple(raw["weights"]), tuple(raw["ray_angles"]), brain_type, tuple(raw_lengths))
    return _validate_specimen(GenerationSpecimen(data["candidate"], genome, data["family_name"], data["codename"], tuple(data["parent_codes"])), config)


def generation_to_dict(snapshot: GenerationSnapshot) -> dict[str, Any]:
    snapshot = validate_generation(snapshot)
    config = _config_dict(snapshot.config)
    return {"format": "glowbug-generation", "schema_version": SCHEMA_VERSION,
            "config": config, "generation": snapshot.generation,
            "specimens": [_specimen_dict(s) for s in snapshot.specimens]}


def generation_from_dict(data: Any) -> GenerationSnapshot:
    fields = {"format", "schema_version", "config", "generation", "specimens"}
    if (not isinstance(data, dict) or set(data) != fields or data["format"] != "glowbug-generation"
            or type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION):
        raise ValueError("unsupported or malformed generation file")
    config = _config_from_dict(data["config"])
    if not isinstance(data["specimens"], list) or len(data["specimens"]) > MAX_POPULATION:
        raise ValueError("specimens must be a bounded array")
    return validate_generation(GenerationSnapshot(config, data["generation"], tuple(_specimen_from_dict(s, config) for s in data["specimens"])))


def specimen_to_dict(specimen: Specimen) -> dict[str, Any]:
    # Use valid default detector bounds independent of a particular run.
    from .simulation import SensorConfig
    config = TrainingConfig(0, 1, 1, sensor_config=SensorConfig(min_rays=1, max_rays=32))
    checked = _validate_specimen(specimen, config)
    return {"format": "glowbug-specimen", "schema_version": SCHEMA_VERSION,
            "specimen": {"genome": _genome_dict(checked.genome),
                         "family_name": checked.family_name, "codename": checked.codename,
                         "parent_codes": list(checked.parent_codes)}}


def specimen_from_dict(data: Any) -> Specimen:
    if (not isinstance(data, dict) or set(data) != {"format", "schema_version", "specimen"}
            or data["format"] != "glowbug-specimen" or type(data["schema_version"]) is not int
            or data["schema_version"] != SCHEMA_VERSION):
        raise ValueError("unsupported or malformed specimen file")
    raw = data["specimen"]
    if not isinstance(raw, dict) or set(raw) != {"genome", "family_name", "codename", "parent_codes"}:
        raise ValueError("invalid specimen fields")
    s = dict(raw, candidate=1)
    from .simulation import SensorConfig
    config = TrainingConfig(0, 1, 1, sensor_config=SensorConfig(min_rays=1, max_rays=32))
    checked = _specimen_from_dict(s, config)
    return Specimen(checked.genome, checked.family_name, checked.codename, checked.parent_codes)


def _save(data: dict[str, Any], path: str | Path) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("interchange file exceeds 16 MB")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as stream:
            temp = stream.name
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, dest)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def _load(path: str | Path) -> Any:
    source = Path(path)
    if source.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("interchange file exceeds 16 MB")
    with source.open(encoding="utf-8") as stream:
        try:
            return json.load(stream, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"invalid number {x}")))
        except RecursionError as exc:
            raise ValueError("interchange file is nested too deeply") from exc


def save_generation(snapshot: GenerationSnapshot, path: str | Path) -> None:
    _save(generation_to_dict(snapshot), path)


def load_generation(path: str | Path) -> GenerationSnapshot:
    return generation_from_dict(_load(path))


def save_specimen(specimen: Specimen, path: str | Path) -> None:
    _save(specimen_to_dict(specimen), path)


def load_specimen(path: str | Path) -> Specimen:
    return specimen_from_dict(_load(path))


def replace_specimen(snapshot: GenerationSnapshot, candidate: int, specimen: Specimen) -> GenerationSnapshot:
    """Replace a slot's genome and lineage identity with an imported specimen."""
    snapshot = validate_generation(snapshot)
    if isinstance(candidate, bool) or not isinstance(candidate, int) or not 1 <= candidate <= len(snapshot.specimens):
        raise ValueError("candidate is outside the generation")
    incoming = _validate_specimen(specimen, snapshot.config, candidate)
    if any(s.candidate != candidate and s.codename == incoming.codename for s in snapshot.specimens):
        # Cloning a saved member into another slot must not create ambiguous
        # lineage links. Give the copy its new slot name and retain its source.
        from .families import specimen_name
        parents = (incoming.codename,)
        codename = specimen_name(incoming.family_name, snapshot.generation, candidate, parents)
        used = {s.codename for s in snapshot.specimens if s.candidate != candidate}
        while codename in used:
            codename += " copy"
        incoming = replace(incoming, codename=codename, parent_codes=parents)
    updated = list(snapshot.specimens)
    updated[candidate-1] = incoming
    return validate_generation(GenerationSnapshot(snapshot.config, snapshot.generation, tuple(updated)))


def specimen_from_result(result: EpisodeResult) -> Specimen:
    """Make a portable specimen from an evaluated candidate result."""
    if not isinstance(result, EpisodeResult):
        raise ValueError("result must be an EpisodeResult")
    return Specimen(result.genome, result.family_name, result.codename, result.parent_codes)


def replace_current_specimen(run: TrainingRun, candidate: int, specimen: Specimen) -> None:
    """Replace the current editable population slot through TrainingRun's hook."""
    if not isinstance(run, TrainingRun) or not getattr(run, "can_edit_current_generation", False):
        raise ValueError("the current generation is not editable")
    generation, specimens = run.current_population_snapshot()
    snapshot = validate_generation(GenerationSnapshot(run.config, generation, tuple(specimens)))
    if isinstance(candidate, bool) or not isinstance(candidate, int) or not 1 <= candidate <= len(snapshot.specimens):
        raise ValueError("candidate is outside the generation")
    imported = replace_specimen(snapshot, candidate, specimen).specimens[candidate - 1]
    replace = getattr(run, "replace_current_specimen", None)
    if replace is None:
        raise RuntimeError("TrainingRun does not expose replace_current_specimen")
    replace(candidate, imported)


def generation_from_run(run: TrainingRun) -> GenerationSnapshot:
    """Read the stable population snapshot exposed by TrainingRun."""
    if not isinstance(run, TrainingRun):
        raise ValueError("run must be a TrainingRun")
    getter = getattr(run, "current_population_snapshot", None)
    if getter is None:
        raise RuntimeError("TrainingRun does not expose a current population snapshot")
    generation, specimens = getter()
    return validate_generation(GenerationSnapshot(run.config, generation, tuple(specimens)))


def apply_generation(run: TrainingRun, snapshot: GenerationSnapshot) -> TrainingRun:
    """Install imported genomes into an idle TrainingRun using its import hook."""
    snapshot = validate_generation(snapshot)
    if not isinstance(run, TrainingRun) or run.running:
        raise ValueError("an idle TrainingRun is required")
    installer = getattr(run, "install_generation", None)
    if installer is None:
        raise RuntimeError("TrainingRun does not expose an install_generation hook")
    run.config = snapshot.config
    installer(snapshot.generation, snapshot.specimens)
    return run


def create_training_run(snapshot: GenerationSnapshot) -> TrainingRun:
    snapshot = validate_generation(snapshot)
    run = TrainingRun(snapshot.config)
    return apply_generation(run, snapshot)
