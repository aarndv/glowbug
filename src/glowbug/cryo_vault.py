"""Persistent Cryo Vault and Hall of Fame for Glowbug specimens and families.

Allows cryofreezing individual specimens or named groups/families from any run,
importing/exporting portable `.glowcryo.json` and `.glowspec.json` files,
computing Hall of Fame records, and staging thawed specimens as the starting
lineup of future unrelated training runs or Gauntlet tournaments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Sequence
import uuid

from .generation_io import (
    MAX_FILE_BYTES,
    Specimen,
    _genome_dict,
    load_specimen,
    save_specimen,
    specimen_from_result,
)
from .seeds import default_seed_path
from .simulation import SensorConfig
from .training import BRAIN_TYPES, EpisodeResult, PolicyGenome, is_valid_weight_count

CRYO_SCHEMA_VERSION = 1
CRYO_VAULT_FORMAT = "glowbug-cryo-vault"
CRYO_PACK_FORMAT = "glowbug-cryo-pack"
MAX_CRYO_ENTRIES = 2000


def default_cryo_vault_path() -> Path:
    return default_seed_path().parent / "cryo-vault.json"


@dataclass(frozen=True)
class CryoSpecimen:
    cryo_id: str
    specimen: Specimen
    label: str
    frozen_at: str
    source_map: str
    source_generation: int
    fitness: float
    outcome: str
    steps: int
    ray_count: int
    brain_type: str
    tags: tuple[str, ...] = ()
    trophies: tuple[str, ...] = ()
    group_name: str = ""
    gauntlet_wins: int = 0
    gauntlet_runs: int = 0

    @property
    def family_name(self) -> str:
        return self.specimen.family_name

    @property
    def codename(self) -> str:
        return self.specimen.codename

    @property
    def genome(self) -> PolicyGenome:
        return self.specimen.genome


@dataclass(frozen=True)
class HallOfFameSummary:
    total_frozen: int
    total_finishers: int
    peak_fitness: CryoSpecimen | None
    fastest_finisher: CryoSpecimen | None
    minimalist_finisher: CryoSpecimen | None
    gauntlet_champion: CryoSpecimen | None
    per_map_best: tuple[tuple[str, CryoSpecimen], ...]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_str(value: Any, default: str = "", max_len: int = 160) -> str:
    if not isinstance(value, str):
        return default
    cleaned = value.strip()
    return cleaned[:max_len] if cleaned else default


def _clean_tags(values: Iterable[Any]) -> tuple[str, ...]:
    seen: list[str] = []
    for item in values:
        text = _clean_str(item, "", 48)
        if text and text not in seen:
            seen.append(text)
        if len(seen) >= 16:
            break
    return tuple(seen)


def _validate_genome(genome: PolicyGenome) -> PolicyGenome:
    if genome.brain_type not in BRAIN_TYPES:
        raise ValueError(f"unsupported brain_type: {genome.brain_type}")
    n = len(genome.ray_angles)
    bounds = SensorConfig(min_rays=1, max_rays=32)
    if not bounds.min_rays <= n <= bounds.max_rays:
        raise ValueError("genome ray count must be between 1 and 32")
    if not is_valid_weight_count(len(genome.weights), n, genome.brain_type):
        raise ValueError("genome weights do not match ray count and brain_type")
    if any(not math.isfinite(x) or abs(x) > 1_000_000 for x in genome.weights):
        raise ValueError("genome weights contain invalid values")
    if any(not math.isfinite(x) or not 0.0 <= x < 2.0 * math.pi for x in genome.ray_angles):
        raise ValueError("genome ray_angles contain invalid values")
    if genome.ray_lengths:
        if len(genome.ray_lengths) != n:
            raise ValueError("genome ray_lengths count must match ray_angles")
        if any(not math.isfinite(x) or x <= 0.0 or x > 2000.0 for x in genome.ray_lengths):
            raise ValueError("genome ray_lengths contain invalid values")
    return genome


def cryo_entry_to_dict(entry: CryoSpecimen) -> dict[str, Any]:
    return {
        "cryo_id": entry.cryo_id,
        "specimen": {
            "genome": _genome_dict(entry.specimen.genome),
            "family_name": entry.specimen.family_name,
            "codename": entry.specimen.codename,
            "parent_codes": list(entry.specimen.parent_codes),
        },
        "label": entry.label,
        "frozen_at": entry.frozen_at,
        "source_map": entry.source_map,
        "source_generation": int(entry.source_generation),
        "fitness": float(entry.fitness),
        "outcome": entry.outcome,
        "steps": int(entry.steps),
        "ray_count": int(entry.ray_count),
        "brain_type": entry.brain_type,
        "tags": list(entry.tags),
        "trophies": list(entry.trophies),
        "group_name": entry.group_name,
        "gauntlet_wins": int(entry.gauntlet_wins),
        "gauntlet_runs": int(entry.gauntlet_runs),
    }


def cryo_entry_from_dict(data: Any) -> CryoSpecimen:
    if not isinstance(data, dict):
        raise ValueError("cryo entry must be a JSON object")
    raw_spec = data.get("specimen")
    if not isinstance(raw_spec, dict):
        raise ValueError("cryo entry missing specimen")
    raw_genome = raw_spec.get("genome")
    if not isinstance(raw_genome, dict):
        raise ValueError("cryo entry missing genome")
    weights = raw_genome.get("weights")
    ray_angles = raw_genome.get("ray_angles")
    ray_lengths = raw_genome.get("ray_lengths", [])
    brain_type = str(raw_genome.get("brain_type", "linear"))
    if not isinstance(weights, list) or not isinstance(ray_angles, list) or not isinstance(ray_lengths, list):
        raise ValueError("invalid genome arrays in cryo entry")
    genome = _validate_genome(
        PolicyGenome(
            tuple(float(x) for x in weights),
            tuple(float(x) for x in ray_angles),
            brain_type,
            tuple(float(x) for x in ray_lengths),
        )
    )
    family_name = _clean_str(raw_spec.get("family_name"), "Thawed Founder", 160)
    codename = _clean_str(raw_spec.get("codename"), f"{family_name} G01-01", 160)
    raw_parents = raw_spec.get("parent_codes", [])
    parents = tuple(_clean_str(p, "", 160) for p in raw_parents if _clean_str(p, "", 160))[:16] if isinstance(raw_parents, list) else ()
    specimen = Specimen(genome=genome, family_name=family_name, codename=codename, parent_codes=parents)

    cryo_id = _clean_str(data.get("cryo_id"), uuid.uuid4().hex[:10], 40)
    label = _clean_str(data.get("label"), codename, 160)
    frozen_at = _clean_str(data.get("frozen_at"), _utc_now_iso(), 40)
    source_map = _clean_str(data.get("source_map"), "Unknown Map", 120)
    source_generation = max(1, int(data.get("source_generation", 1)))
    fitness = float(data.get("fitness", 0.0))
    if not math.isfinite(fitness):
        fitness = 0.0
    outcome = _clean_str(data.get("outcome"), "unknown", 40)
    steps = max(0, int(data.get("steps", 0)))
    ray_count = len(genome.ray_angles)
    tags = _clean_tags(data.get("tags", ())) if isinstance(data.get("tags", ()), list) else ()
    trophies = _clean_tags(data.get("trophies", ())) if isinstance(data.get("trophies", ()), list) else ()
    group_name = _clean_str(data.get("group_name"), "", 80)
    gauntlet_wins = max(0, int(data.get("gauntlet_wins", 0)))
    gauntlet_runs = max(0, int(data.get("gauntlet_runs", 0)))
    return CryoSpecimen(
        cryo_id=cryo_id,
        specimen=specimen,
        label=label,
        frozen_at=frozen_at,
        source_map=source_map,
        source_generation=source_generation,
        fitness=fitness,
        outcome=outcome,
        steps=steps,
        ray_count=ray_count,
        brain_type=genome.brain_type,
        tags=tags,
        trophies=trophies,
        group_name=group_name,
        gauntlet_wins=gauntlet_wins,
        gauntlet_runs=gauntlet_runs,
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".cryo-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_json_file(path: Path) -> Any:
    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Cryo file exceeds maximum supported size")

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"invalid numeric token: {token}")

    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)


def _is_goal_outcome(outcome: str) -> bool:
    return outcome in ("goal", "goal reached")


def compute_hall_of_fame(entries: Sequence[CryoSpecimen]) -> HallOfFameSummary:
    if not entries:
        return HallOfFameSummary(0, 0, None, None, None, None, ())
    finishers = [e for e in entries if _is_goal_outcome(e.outcome)]
    peak_fitness = max(entries, key=lambda e: (e.fitness, -e.steps))
    fastest_finisher = min(finishers, key=lambda e: (e.steps, -e.fitness)) if finishers else None
    minimalist_finisher = min(finishers, key=lambda e: (e.ray_count, e.steps, -e.fitness)) if finishers else None
    gauntlet_eligible = [e for e in entries if e.gauntlet_wins > 0]
    gauntlet_champion = (
        max(gauntlet_eligible, key=lambda e: (e.gauntlet_wins, e.gauntlet_wins / max(1, e.gauntlet_runs), e.fitness))
        if gauntlet_eligible
        else None
    )
    by_map: dict[str, CryoSpecimen] = {}
    for e in entries:
        cur = by_map.get(e.source_map)
        if cur is None:
            by_map[e.source_map] = e
        else:
            # Prefer goal finishers, then higher fitness, then fewer steps
            e_key = (1 if _is_goal_outcome(e.outcome) else 0, e.fitness, -e.steps)
            c_key = (1 if _is_goal_outcome(cur.outcome) else 0, cur.fitness, -cur.steps)
            if e_key > c_key:
                by_map[e.source_map] = e
    per_map_best = tuple(sorted(by_map.items(), key=lambda item: item[0].lower()))
    return HallOfFameSummary(
        total_frozen=len(entries),
        total_finishers=len(finishers),
        peak_fitness=peak_fitness,
        fastest_finisher=fastest_finisher,
        minimalist_finisher=minimalist_finisher,
        gauntlet_champion=gauntlet_champion,
        per_map_best=per_map_best,
    )


class CryoVault:
    """In-memory index + atomic JSON store for cryofrozen specimens."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_cryo_vault_path()
        self._entries: list[CryoSpecimen] = []
        self.load()

    @property
    def entries(self) -> tuple[CryoSpecimen, ...]:
        return tuple(self._entries)

    def load(self) -> None:
        if not self.path.exists():
            self._entries = []
            return
        try:
            data = _read_json_file(self.path)
            if not isinstance(data, dict) or data.get("format") != CRYO_VAULT_FORMAT:
                self._entries = []
                return
            raw_entries = data.get("entries", [])
            if not isinstance(raw_entries, list):
                self._entries = []
                return
            loaded: list[CryoSpecimen] = []
            seen_ids: set[str] = set()
            for raw in raw_entries[:MAX_CRYO_ENTRIES]:
                try:
                    entry = cryo_entry_from_dict(raw)
                except ValueError:
                    continue
                if entry.cryo_id in seen_ids:
                    entry = replace(entry, cryo_id=uuid.uuid4().hex[:10])
                seen_ids.add(entry.cryo_id)
                loaded.append(entry)
            self._entries = loaded
        except (OSError, ValueError):
            self._entries = []

    def save(self) -> None:
        payload = {
            "format": CRYO_VAULT_FORMAT,
            "schema_version": CRYO_SCHEMA_VERSION,
            "entries": [cryo_entry_to_dict(e) for e in self._entries],
        }
        _atomic_write_json(self.path, payload)

    def get(self, cryo_id: str) -> CryoSpecimen | None:
        for entry in self._entries:
            if entry.cryo_id == cryo_id:
                return entry
        return None

    def groups(self) -> tuple[str, ...]:
        names = sorted({e.group_name for e in self._entries if e.group_name}, key=str.lower)
        return tuple(names)

    def entries_in_group(self, group_name: str) -> tuple[CryoSpecimen, ...]:
        return tuple(e for e in self._entries if e.group_name == group_name)

    def hall_of_fame(self) -> HallOfFameSummary:
        return compute_hall_of_fame(self._entries)

    def _next_id(self) -> str:
        existing = {e.cryo_id for e in self._entries}
        while True:
            cid = uuid.uuid4().hex[:10]
            if cid not in existing:
                return cid

    def freeze_specimen(
        self,
        specimen: Specimen,
        *,
        label: str = "",
        source_map: str = "Unknown Map",
        source_generation: int = 1,
        fitness: float = 0.0,
        outcome: str = "unknown",
        steps: int = 0,
        tags: Iterable[str] = (),
        trophies: Iterable[str] = (),
        group_name: str = "",
    ) -> CryoSpecimen:
        _validate_genome(specimen.genome)
        auto_trophies = list(_clean_tags(trophies))
        if _is_goal_outcome(outcome) and "Finisher" not in auto_trophies:
            auto_trophies.append("Finisher")
        entry = CryoSpecimen(
            cryo_id=self._next_id(),
            specimen=specimen,
            label=_clean_str(label, specimen.codename, 160),
            frozen_at=_utc_now_iso(),
            source_map=_clean_str(source_map, "Unknown Map", 120),
            source_generation=max(1, int(source_generation)),
            fitness=float(fitness) if math.isfinite(fitness) else 0.0,
            outcome=_clean_str(outcome, "unknown", 40),
            steps=max(0, int(steps)),
            ray_count=len(specimen.genome.ray_angles),
            brain_type=specimen.genome.brain_type,
            tags=_clean_tags(tags),
            trophies=tuple(auto_trophies),
            group_name=_clean_str(group_name, "", 80),
        )
        self._entries.insert(0, entry)
        if len(self._entries) > MAX_CRYO_ENTRIES:
            self._entries = self._entries[:MAX_CRYO_ENTRIES]
        self.save()
        return entry

    def freeze_result(
        self,
        result: EpisodeResult,
        *,
        label: str = "",
        tags: Iterable[str] = (),
        trophies: Iterable[str] = (),
        group_name: str = "",
    ) -> CryoSpecimen:
        specimen = specimen_from_result(result)
        return self.freeze_specimen(
            specimen,
            label=label or result.codename,
            source_map=result.map_definition.name,
            source_generation=result.generation,
            fitness=result.fitness,
            outcome=result.outcome.value,
            steps=result.steps,
            tags=tags,
            trophies=trophies,
            group_name=group_name,
        )

    def freeze_group(
        self,
        results: Sequence[EpisodeResult],
        group_name: str,
        *,
        tags: Iterable[str] = (),
        max_members: int = 16,
    ) -> tuple[CryoSpecimen, ...]:
        clean_group = _clean_str(group_name, "Cryo Squad", 80)
        # Deduplicate by codename and sort by fitness descending
        ordered = sorted(results, key=lambda r: (1 if _is_goal_outcome(r.outcome.value) else 0, r.fitness), reverse=True)
        seen_codes: set[str] = set()
        created: list[CryoSpecimen] = []
        base_tags = _clean_tags((*tags, "squad"))
        for result in ordered:
            if result.codename in seen_codes:
                continue
            seen_codes.add(result.codename)
            specimen = specimen_from_result(result)
            _validate_genome(specimen.genome)
            trophies = ("Finisher",) if _is_goal_outcome(result.outcome.value) else ()
            entry = CryoSpecimen(
                cryo_id=self._next_id(),
                specimen=specimen,
                label=result.codename,
                frozen_at=_utc_now_iso(),
                source_map=result.map_definition.name,
                source_generation=max(1, int(result.generation)),
                fitness=float(result.fitness) if math.isfinite(result.fitness) else 0.0,
                outcome=result.outcome.value,
                steps=max(0, int(result.steps)),
                ray_count=len(specimen.genome.ray_angles),
                brain_type=specimen.genome.brain_type,
                tags=base_tags,
                trophies=trophies,
                group_name=clean_group,
            )
            self._entries.insert(0, entry)
            created.append(entry)
            if len(created) >= max_members:
                break
        if len(self._entries) > MAX_CRYO_ENTRIES:
            self._entries = self._entries[:MAX_CRYO_ENTRIES]
        if created:
            self.save()
        return tuple(created)

    def remove(self, cryo_ids: Iterable[str]) -> int:
        targets = set(cryo_ids)
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.cryo_id not in targets]
        removed = before - len(self._entries)
        if removed:
            self.save()
        return removed

    def rename(self, cryo_id: str, new_label: str) -> CryoSpecimen | None:
        clean = _clean_str(new_label, "", 160)
        if not clean:
            return None
        for i, entry in enumerate(self._entries):
            if entry.cryo_id == cryo_id:
                updated = replace(entry, label=clean)
                self._entries[i] = updated
                self.save()
                return updated
        return None

    def set_group(self, cryo_ids: Iterable[str], group_name: str) -> int:
        targets = set(cryo_ids)
        clean_group = _clean_str(group_name, "", 80)
        changed = 0
        for i, entry in enumerate(self._entries):
            if entry.cryo_id in targets:
                self._entries[i] = replace(entry, group_name=clean_group)
                changed += 1
        if changed:
            self.save()
        return changed

    def record_gauntlet_outcome(self, participant_ids: Iterable[str], winner_id: str | None) -> None:
        targets = set(participant_ids)
        changed = False
        for i, entry in enumerate(self._entries):
            if entry.cryo_id in targets:
                won = 1 if entry.cryo_id == winner_id else 0
                trophies = entry.trophies
                if won and "Gauntlet Victor" not in trophies:
                    trophies = (*trophies, "Gauntlet Victor")
                self._entries[i] = replace(
                    entry,
                    gauntlet_runs=entry.gauntlet_runs + 1,
                    gauntlet_wins=entry.gauntlet_wins + won,
                    trophies=trophies,
                )
                changed = True
        if changed:
            self.save()

    def export_pack(self, cryo_ids: Sequence[str], path: str | Path) -> int:
        selected = [e for e in self._entries if e.cryo_id in set(cryo_ids)]
        if not selected:
            raise ValueError("No cryofrozen specimens selected to export")
        dest = Path(path)
        if len(selected) == 1 and dest.name.lower().endswith(".glowspec.json"):
            save_specimen(selected[0].specimen, dest)
            return 1
        payload = {
            "format": CRYO_PACK_FORMAT,
            "schema_version": CRYO_SCHEMA_VERSION,
            "exported_at": _utc_now_iso(),
            "entries": [cryo_entry_to_dict(e) for e in selected],
        }
        _atomic_write_json(dest, payload)
        return len(selected)

    def import_file(self, path: str | Path, *, group_name: str = "") -> tuple[CryoSpecimen, ...]:
        src = Path(path)
        data = _read_json_file(src)
        if not isinstance(data, dict):
            raise ValueError("Cryo file must be a JSON object")
        fmt = data.get("format")
        if fmt == "glowbug-specimen":
            spec = load_specimen(src)
            entry = self.freeze_specimen(
                spec,
                label=spec.codename,
                source_map=src.stem,
                tags=("imported",),
                group_name=group_name,
            )
            return (entry,)
        if fmt in (CRYO_PACK_FORMAT, CRYO_VAULT_FORMAT):
            raw_entries = data.get("entries")
            if not isinstance(raw_entries, list) or not raw_entries:
                raise ValueError("Cryo pack contains no specimens")
            imported: list[CryoSpecimen] = []
            for raw in raw_entries[:MAX_CRYO_ENTRIES]:
                parsed = cryo_entry_from_dict(raw)
                parsed = replace(
                    parsed,
                    cryo_id=self._next_id(),
                    group_name=_clean_str(group_name, parsed.group_name, 80),
                    tags=_clean_tags((*parsed.tags, "imported")),
                )
                self._entries.insert(0, parsed)
                imported.append(parsed)
            if len(self._entries) > MAX_CRYO_ENTRIES:
                self._entries = self._entries[:MAX_CRYO_ENTRIES]
            self.save()
            return tuple(imported)
        raise ValueError("Unsupported file format (expected .glowcryo.json or .glowspec.json)")
