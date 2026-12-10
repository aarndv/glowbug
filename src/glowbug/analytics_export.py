"""On-demand lineage analytics and CSV/JSON export utilities for Glowbug.

All computations run strictly on demand (when opening analytics views or
clicking Export) and never execute inside the CPU or GPU training loops.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from .seeds import default_seed_path
from .training import EpisodeResult, GenerationSummary, TrainingConfig


def default_export_dir() -> Path:
    export_dir = default_seed_path().parent / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir


@dataclass(frozen=True)
class FamilyAnalyticsRow:
    family_name: str
    parent_family: str
    first_generation: int
    last_generation: int
    extant: bool
    member_count: int
    wins: int
    best_fitness: float
    mean_rays: float
    best_codename: str


@dataclass(frozen=True)
class LineageAnalytics:
    total_families: int
    founder_families: int
    diverged_branches: int
    extant_families: int
    extinct_families: int
    dominant_by_wins: FamilyAnalyticsRow | None
    dominant_by_size: FamilyAnalyticsRow | None
    latest_shannon_entropy: float
    entropy_by_generation: tuple[tuple[int, float], ...]
    rows: tuple[FamilyAnalyticsRow, ...]


def shannon_entropy(counts: Sequence[int]) -> float:
    total = sum(c for c in counts if c > 0)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def compute_lineage_analytics(
    population_results: Mapping[int, Sequence[EpisodeResult]],
    summaries: Sequence[GenerationSummary] = (),
) -> LineageAnalytics:
    if not population_results:
        return LineageAnalytics(0, 0, 0, 0, 0, None, None, 0.0, (), ())

    generations = sorted(population_results)
    latest_gen = generations[-1]
    latest_families = {r.family_name for r in population_results.get(latest_gen, ())}

    # Map codename -> family_name to reconstruct parent_family links
    code_to_family: dict[str, str] = {}
    for gen in generations:
        for res in population_results[gen]:
            code_to_family[res.codename] = res.family_name

    agg: dict[str, dict[str, Any]] = {}
    entropy_series: list[tuple[int, float]] = []

    for gen in generations:
        gen_results = population_results[gen]
        gen_counts: dict[str, int] = {}
        for res in gen_results:
            fname = res.family_name
            gen_counts[fname] = gen_counts.get(fname, 0) + 1
            entry = agg.get(fname)
            if entry is None:
                parent_fam = ""
                if res.parent_codes:
                    pf = code_to_family.get(res.parent_codes[0], "")
                    if pf and pf != fname:
                        parent_fam = pf
                if not parent_fam and " / " in fname:
                    parent_fam = fname.rsplit(" / ", 1)[0]
                entry = {
                    "family_name": fname,
                    "parent_family": parent_fam,
                    "first_gen": gen,
                    "last_gen": gen,
                    "members": 0,
                    "wins": 0,
                    "best_fitness": -1e18,
                    "best_codename": res.codename,
                    "ray_sum": 0,
                }
                agg[fname] = entry
            entry["last_gen"] = max(entry["last_gen"], gen)
            entry["members"] += 1
            if res.outcome.value in ("goal", "goal reached"):
                entry["wins"] += 1
            if res.fitness > entry["best_fitness"]:
                entry["best_fitness"] = float(res.fitness)
                entry["best_codename"] = res.codename
            entry["ray_sum"] += len(res.genome.ray_angles)
        entropy_series.append((gen, shannon_entropy(list(gen_counts.values()))))

    rows = tuple(
        sorted(
            (
                FamilyAnalyticsRow(
                    family_name=e["family_name"],
                    parent_family=e["parent_family"],
                    first_generation=e["first_gen"],
                    last_generation=e["last_gen"],
                    extant=e["family_name"] in latest_families,
                    member_count=e["members"],
                    wins=e["wins"],
                    best_fitness=e["best_fitness"] if e["best_fitness"] > -1e17 else 0.0,
                    mean_rays=e["ray_sum"] / max(1, e["members"]),
                    best_codename=e["best_codename"],
                )
                for e in agg.values()
            ),
            key=lambda r: (r.wins, r.best_fitness, r.member_count),
            reverse=True,
        )
    )
    founders = sum(1 for r in rows if not r.parent_family)
    branches = len(rows) - founders
    extant = sum(1 for r in rows if r.extant)
    extinct = len(rows) - extant
    dom_wins = max(rows, key=lambda r: (r.wins, r.best_fitness)) if rows and any(r.wins > 0 for r in rows) else None
    dom_size = max(rows, key=lambda r: (r.member_count, r.best_fitness)) if rows else None
    latest_ent = entropy_series[-1][1] if entropy_series else 0.0
    return LineageAnalytics(
        total_families=len(rows),
        founder_families=founders,
        diverged_branches=branches,
        extant_families=extant,
        extinct_families=extinct,
        dominant_by_wins=dom_wins,
        dominant_by_size=dom_size,
        latest_shannon_entropy=latest_ent,
        entropy_by_generation=tuple(entropy_series),
        rows=rows,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".export-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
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


def export_run_metrics_csv(
    path: str | Path,
    summaries: Sequence[GenerationSummary],
    population_results: Mapping[int, Sequence[EpisodeResult]] | None = None,
) -> Path:
    dest = Path(path)
    entropy_map: dict[int, float] = {}
    if population_results:
        analytics = compute_lineage_analytics(population_results, summaries)
        entropy_map = dict(analytics.entropy_by_generation)

    headers = [
        "generation",
        "best_fitness",
        "median_fitness",
        "success_count",
        "success_rate_pct",
        "collision_count",
        "out_of_fuel_count",
        "timeout_count",
        "best_goal_progress_pct",
        "median_goal_progress_pct",
        "mean_ray_count",
        "active_families",
        "family_shannon_entropy",
        "mean_fuel_consumed",
        "mean_fuel_recharged",
        "mean_fuel_remaining",
        "mean_detector_fuel_consumed",
        "mean_food_collected",
        "mean_food_fuel_gained",
        "effective_mutation_pct",
        "stagnant_generations",
        "generation_seconds",
        "best_codename",
        "best_family",
    ]
    from io import StringIO

    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for s in summaries:
        pop = max(1, s.success_count + s.collision_count + s.out_of_fuel_count + s.timeout_count)
        writer.writerow(
            [
                s.generation,
                f"{s.best_fitness:.4f}",
                f"{s.median_fitness:.4f}",
                s.success_count,
                f"{100.0 * s.success_count / pop:.2f}",
                s.collision_count,
                s.out_of_fuel_count,
                s.timeout_count,
                f"{s.best_goal_progress * 100.0:.2f}",
                f"{s.median_goal_progress * 100.0:.2f}",
                f"{s.mean_ray_count:.3f}",
                s.active_families,
                f"{entropy_map.get(s.generation, 0.0):.4f}",
                f"{s.mean_fuel_consumed:.3f}",
                f"{s.mean_fuel_recharged:.3f}",
                f"{s.mean_fuel_remaining:.3f}",
                f"{s.mean_detector_fuel_consumed:.3f}",
                f"{s.mean_food_collected:.3f}",
                f"{s.mean_food_fuel_gained:.3f}",
                f"{s.effective_mutation:.2f}",
                s.stagnant_generations,
                f"{s.generation_seconds:.4f}",
                s.best_episode.codename,
                s.best_episode.family_name,
            ]
        )
    _atomic_write_text(dest, buf.getvalue())
    return dest


def export_run_analytics_json(
    path: str | Path,
    config: TrainingConfig | None,
    summaries: Sequence[GenerationSummary],
    population_results: Mapping[int, Sequence[EpisodeResult]] | None = None,
    *,
    trigger_reason: str = "",
) -> Path:
    dest = Path(path)
    lineage = compute_lineage_analytics(population_results or {}, summaries)
    entropy_map = dict(lineage.entropy_by_generation)
    payload: dict[str, Any] = {
        "format": "glowbug-analytics",
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trigger_reason": trigger_reason,
        "config": (
            {
                "seed": config.seed,
                "map_name": config.map_definition.name,
                "population_size": config.population_size,
                "generation_limit": config.generation_limit,
                "brain_type": config.brain_type,
                "evaluation_backend": config.evaluation_backend,
                "kill_percentage": config.kill_percentage,
                "mutation_percentage": config.mutation_percentage,
                "protect_top": config.protect_top,
            }
            if config is not None
            else None
        ),
        "lineage_summary": {
            "total_families": lineage.total_families,
            "founder_families": lineage.founder_families,
            "diverged_branches": lineage.diverged_branches,
            "extant_families": lineage.extant_families,
            "extinct_families": lineage.extinct_families,
            "latest_shannon_entropy": round(lineage.latest_shannon_entropy, 4),
            "dominant_by_wins": lineage.dominant_by_wins.family_name if lineage.dominant_by_wins else None,
            "dominant_by_size": lineage.dominant_by_size.family_name if lineage.dominant_by_size else None,
        },
        "generations": [
            {
                "generation": s.generation,
                "best_fitness": round(s.best_fitness, 4),
                "median_fitness": round(s.median_fitness, 4),
                "success_count": s.success_count,
                "collision_count": s.collision_count,
                "out_of_fuel_count": s.out_of_fuel_count,
                "timeout_count": s.timeout_count,
                "best_goal_progress": round(s.best_goal_progress, 4),
                "median_goal_progress": round(s.median_goal_progress, 4),
                "mean_ray_count": round(s.mean_ray_count, 3),
                "active_families": s.active_families,
                "family_shannon_entropy": round(entropy_map.get(s.generation, 0.0), 4),
                "mean_fuel_consumed": round(s.mean_fuel_consumed, 3),
                "mean_fuel_recharged": round(s.mean_fuel_recharged, 3),
                "mean_fuel_remaining": round(s.mean_fuel_remaining, 3),
                "mean_food_collected": round(s.mean_food_collected, 3),
                "effective_mutation": round(s.effective_mutation, 2),
                "stagnant_generations": s.stagnant_generations,
                "generation_seconds": round(s.generation_seconds, 4),
                "best_codename": s.best_episode.codename,
                "best_family": s.best_episode.family_name,
            }
            for s in summaries
        ],
        "families": [
            {
                "family_name": r.family_name,
                "parent_family": r.parent_family,
                "first_generation": r.first_generation,
                "last_generation": r.last_generation,
                "extant": r.extant,
                "member_count": r.member_count,
                "wins": r.wins,
                "best_fitness": round(r.best_fitness, 4),
                "mean_rays": round(r.mean_rays, 3),
                "best_codename": r.best_codename,
            }
            for r in lineage.rows
        ],
    }
    _atomic_write_text(dest, json.dumps(payload, indent=2, allow_nan=False))
    return dest


def export_lineage_csv(
    path: str | Path,
    population_results: Mapping[int, Sequence[EpisodeResult]],
    summaries: Sequence[GenerationSummary] = (),
) -> Path:
    dest = Path(path)
    lineage = compute_lineage_analytics(population_results, summaries)
    from io import StringIO

    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "family_name",
            "parent_family",
            "first_generation",
            "last_generation",
            "extant",
            "member_count",
            "wins",
            "best_fitness",
            "mean_rays",
            "best_codename",
        ]
    )
    for r in lineage.rows:
        writer.writerow(
            [
                r.family_name,
                r.parent_family,
                r.first_generation,
                r.last_generation,
                "yes" if r.extant else "no",
                r.member_count,
                r.wins,
                f"{r.best_fitness:.4f}",
                f"{r.mean_rays:.3f}",
                r.best_codename,
            ]
        )
    _atomic_write_text(dest, buf.getvalue())
    return dest


def timestamped_export_path(prefix: str, ext: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix).strip("_") or "glowbug"
    return default_export_dir() / f"{safe_prefix}-{stamp}.{ext.lstrip('.')}"
