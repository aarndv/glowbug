"""Cryo Gauntlet: single-map and teleporting multi-map tournament engine.

Pits chosen cryofrozen specimens against other chosen specimens and/or random
challengers across a chosen/random map or a multi-map series where reaching the
goal teleports each specimen to the next map, producing full per-stage and
overall post-run analytics.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Callable, Sequence

from .analytics_export import _atomic_write_text
from .cryo_vault import CryoSpecimen
from .families import family_color, founder_family, specimen_name
from .generation_io import Specimen
from .maps import MapDefinition, builtin_maps
from .simulation import EPISODE_LIMIT, FuelConfig, Outcome, SensorConfig
from .training import EpisodeResult, ReactivePolicy, TrainingConfig, TrainingRun, evaluate_policy

TELEPORT_FLASH_TICKS = 22


@dataclass(frozen=True)
class GauntletContender:
    contender_id: str
    label: str
    specimen: Specimen
    origin: str  # "cryo" | "random"
    cryo_id: str | None
    family_name: str
    color: tuple[int, int, int]


@dataclass(frozen=True)
class StageAttempt:
    stage_index: int
    map_name: str
    start_tick: int
    end_tick: int
    result: EpisodeResult
    teleported: bool


@dataclass(frozen=True)
class ContenderRun:
    contender: GauntletContender
    stages: tuple[StageAttempt, ...]
    stages_cleared: int
    completed_all: bool
    total_steps: int
    total_fitness: float
    mean_fuel_remaining: float
    final_outcome: str  # "cleared_all" | "collision" | "out_of_fuel" | "timeout"
    eliminated_stage: int | None


@dataclass(frozen=True)
class GauntletConfig:
    maps: tuple[MapDefinition, ...]
    step_limit: int = EPISODE_LIMIT
    fuel_config: FuelConfig = FuelConfig()
    sensor_config: SensorConfig = SensorConfig()
    seed: int = 1337
    random_challengers: int = 0
    random_brain_type: str = "mlp"


@dataclass(frozen=True)
class ContenderTickState:
    stage_index: int
    local_step: int
    position: tuple[float, float]
    heading: float
    fuel: float
    trail: tuple[tuple[float, float], ...]
    status: str  # "racing" | "teleport_out" | "teleport_in" | "finished" | "eliminated"
    teleport_alpha: float  # 0..1 visual intensity for warp ring
    stages_cleared: int


@dataclass(frozen=True)
class GauntletResult:
    config: GauntletConfig
    contender_runs: tuple[ContenderRun, ...]
    max_global_tick: int
    elapsed_seconds: float

    @property
    def winner(self) -> ContenderRun | None:
        return self.contender_runs[0] if self.contender_runs else None

    def stage_state_at_tick(self, run: ContenderRun, tick: int) -> ContenderTickState | None:
        if not run.stages:
            return None
        for idx, attempt in enumerate(run.stages):
            if tick <= attempt.end_tick or idx == len(run.stages) - 1:
                local_step = max(0, min(attempt.result.steps, tick - attempt.start_tick))
                path = attempt.result.path
                headings = attempt.result.path_headings
                fuels = attempt.result.path_fuel
                path_steps = attempt.result.path_steps
                # Find nearest path sample for local_step
                sample_idx = _path_sample_index(path_steps, local_step, len(path))
                pos = path[sample_idx] if path else attempt.result.map_definition.start
                heading = headings[sample_idx] if sample_idx < len(headings) else 0.0
                fuel = fuels[sample_idx] if sample_idx < len(fuels) else attempt.result.fuel_remaining
                trail = tuple(path[: sample_idx + 1]) if path else ()

                stages_cleared = idx + (1 if (tick >= attempt.end_tick and attempt.result.outcome is Outcome.SUCCESS) else 0)
                teleport_alpha = 0.0
                if tick < attempt.start_tick + TELEPORT_FLASH_TICKS and idx > 0:
                    status = "teleport_in"
                    teleport_alpha = max(0.0, 1.0 - (tick - attempt.start_tick) / TELEPORT_FLASH_TICKS)
                elif tick >= attempt.end_tick:
                    if attempt.teleported and tick <= attempt.end_tick + TELEPORT_FLASH_TICKS:
                        status = "teleport_out"
                        teleport_alpha = max(0.0, 1.0 - (tick - attempt.end_tick) / TELEPORT_FLASH_TICKS)
                    elif attempt.result.outcome is Outcome.SUCCESS and run.completed_all:
                        status = "finished"
                    else:
                        status = "eliminated"
                else:
                    status = "racing"
                return ContenderTickState(
                    stage_index=attempt.stage_index,
                    local_step=local_step,
                    position=(float(pos[0]), float(pos[1])),
                    heading=float(heading),
                    fuel=float(fuel),
                    trail=trail,
                    status=status,
                    teleport_alpha=teleport_alpha,
                    stages_cleared=stages_cleared,
                )
        return None

    def warp_out_events_on_stage(self, stage_index: int, tick: int) -> list[tuple[ContenderRun, tuple[float, float], float]]:
        """Return (run, goal_pos, alpha) for contenders that just teleported out of stage_index."""
        events: list[tuple[ContenderRun, tuple[float, float], float]] = []
        for run in self.contender_runs:
            if stage_index < len(run.stages):
                attempt = run.stages[stage_index]
                if attempt.teleported and attempt.end_tick <= tick <= attempt.end_tick + TELEPORT_FLASH_TICKS:
                    alpha = max(0.0, 1.0 - (tick - attempt.end_tick) / TELEPORT_FLASH_TICKS)
                    pos = (
                        attempt.result.path[-1]
                        if attempt.result.path
                        else (attempt.result.map_definition.waypoints[-1] if attempt.result.map_definition.waypoints else attempt.result.map_definition.start)
                    )
                    events.append((run, (float(pos[0]), float(pos[1])), alpha))
        return events

    def leader_stage_at_tick(self, tick: int) -> int:
        best_stage = 0
        best_score = (-1, -1)
        for run in self.contender_runs:
            st = self.stage_state_at_tick(run, tick)
            if st is None:
                continue
            active_bonus = 1 if st.status in ("racing", "teleport_in", "finished") else 0
            score = (st.stage_index, active_bonus)
            if score > best_score:
                best_score = score
                best_stage = st.stage_index
        return best_stage


def _path_sample_index(path_steps: Sequence[int], local_step: int, path_len: int) -> int:
    if path_len <= 1:
        return 0
    if not path_steps or len(path_steps) != path_len:
        return min(path_len - 1, max(0, local_step))
    # Binary search in non-decreasing path_steps
    lo, hi = 0, path_len - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if path_steps[mid] <= local_step:
            lo = mid
        else:
            hi = mid - 1
    return lo


def pick_random_maps(
    count: int,
    seed: int,
    *,
    extra_maps: Sequence[MapDefinition] = (),
) -> tuple[MapDefinition, ...]:
    pool: list[MapDefinition] = list(builtin_maps())
    known_names = {m.name for m in pool}
    for m in extra_maps:
        if m.name not in known_names:
            pool.append(m)
            known_names.add(m.name)
    rng = random.Random(seed)
    n = max(1, min(len(pool), int(count)))
    return tuple(rng.sample(pool, k=n))


def _rank_key(run: ContenderRun) -> tuple[int, int, float, float]:
    # Higher is better: completed_all, stages_cleared, (-total_steps if cleared else 0), total_fitness
    speed_score = -float(run.total_steps) if run.completed_all else 0.0
    return (1 if run.completed_all else 0, run.stages_cleared, speed_score, run.total_fitness)


def run_gauntlet(
    cryo_entries: Sequence[CryoSpecimen],
    config: GauntletConfig,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> GauntletResult:
    if not config.maps:
        raise ValueError("Gauntlet requires at least one map")
    t0 = perf_counter()
    rng = random.Random(config.seed)
    name_rng = random.Random(config.seed ^ 0x5EEDC0DE)

    contenders: list[GauntletContender] = []
    used_families: set[str] = set()
    for idx, entry in enumerate(cryo_entries, 1):
        used_families.add(entry.family_name)
        contenders.append(
            GauntletContender(
                contender_id=f"cryo-{idx}-{entry.cryo_id}",
                label=entry.label,
                specimen=entry.specimen,
                origin="cryo",
                cryo_id=entry.cryo_id,
                family_name=entry.family_name,
                color=family_color(entry.family_name),
            )
        )

    for r_idx in range(1, max(0, int(config.random_challengers)) + 1):
        genome = TrainingRun._new_genome(rng, config.sensor_config, config.random_brain_type)
        fam = founder_family(r_idx, name_rng, used=used_families)
        used_families.add(fam)
        code = specimen_name(fam, 1, r_idx, ())
        spec = Specimen(genome=genome, family_name=fam, codename=code, parent_codes=())
        contenders.append(
            GauntletContender(
                contender_id=f"rand-{r_idx}",
                label=f"{fam} (Random)",
                specimen=spec,
                origin="random",
                cryo_id=None,
                family_name=fam,
                color=family_color(fam),
            )
        )

    if not contenders:
        raise ValueError("Add at least one cryofrozen specimen or random challenger")

    total_eval_steps = len(contenders) * len(config.maps)
    done_evals = 0
    runs: list[ContenderRun] = []
    max_global_tick = 1

    for c_idx, contender in enumerate(contenders, 1):
        attempts: list[StageAttempt] = []
        global_tick = 0
        stages_cleared = 0
        total_fitness = 0.0
        fuel_rem_sum = 0.0
        final_outcome = "cleared_all"
        eliminated_stage: int | None = None

        for stage_idx, map_def in enumerate(config.maps):
            stage_cfg = TrainingConfig(
                seed=config.seed + stage_idx * 97,
                population_size=1,
                generation_limit=1,
                fuel_config=config.fuel_config,
                map_definition=map_def,
                sensor_config=config.sensor_config,
                step_limit=config.step_limit,
                brain_type=contender.specimen.genome.brain_type,
                evaluation_backend="cpu",
            )
            policy = ReactivePolicy(contender.specimen.genome, config.sensor_config)
            result = evaluate_policy(
                stage_cfg,
                policy,
                contender.specimen.genome,
                stage_idx + 1,
                c_idx,
                contender.family_name,
                contender.specimen.codename,
                contender.specimen.parent_codes,
            )
            assert result is not None
            end_tick = global_tick + result.steps
            max_global_tick = max(max_global_tick, end_tick)
            succeeded = result.outcome is Outcome.SUCCESS
            has_next = stage_idx + 1 < len(config.maps)
            teleported = succeeded and has_next
            attempts.append(
                StageAttempt(
                    stage_index=stage_idx,
                    map_name=map_def.name,
                    start_tick=global_tick,
                    end_tick=end_tick,
                    result=result,
                    teleported=teleported,
                )
            )
            total_fitness += float(result.fitness)
            fuel_rem_sum += float(result.fuel_remaining)
            done_evals += 1
            if on_progress is not None:
                on_progress(done_evals, total_eval_steps)

            if succeeded:
                stages_cleared += 1
                global_tick = end_tick + 1
            else:
                final_outcome = result.outcome.value
                eliminated_stage = stage_idx
                # Skip remaining stages for this contender
                done_evals += len(config.maps) - 1 - stage_idx
                if on_progress is not None:
                    on_progress(done_evals, total_eval_steps)
                break

        total_steps = sum(a.result.steps for a in attempts)
        runs.append(
            ContenderRun(
                contender=contender,
                stages=tuple(attempts),
                stages_cleared=stages_cleared,
                completed_all=(stages_cleared == len(config.maps)),
                total_steps=total_steps,
                total_fitness=total_fitness,
                mean_fuel_remaining=fuel_rem_sum / max(1, len(attempts)),
                final_outcome=final_outcome,
                eliminated_stage=eliminated_stage,
            )
        )

    runs.sort(key=_rank_key, reverse=True)
    return GauntletResult(
        config=config,
        contender_runs=tuple(runs),
        max_global_tick=max_global_tick,
        elapsed_seconds=max(1e-6, perf_counter() - t0),
    )


def export_gauntlet_csv(path: str | Path, result: GauntletResult) -> Path:
    dest = Path(path)
    buf = StringIO()
    writer = csv.writer(buf)
    map_headers = [f"stage_{i+1}_{m.name}" for i, m in enumerate(result.config.maps)]
    writer.writerow(
        [
            "rank",
            "label",
            "family_name",
            "origin",
            "brain_type",
            "rays",
            "stages_cleared",
            "total_stages",
            "completed_all",
            "total_steps",
            "total_time_s",
            "total_fitness",
            "mean_fuel_remaining",
            "final_outcome",
            *map_headers,
        ]
    )
    total_stages = len(result.config.maps)
    for rank, run in enumerate(result.contender_runs, 1):
        per_stage: list[str] = []
        for idx in range(total_stages):
            if idx < len(run.stages):
                st = run.stages[idx]
                per_stage.append(f"{st.result.outcome.value}:{st.result.steps}t:{st.result.fitness:.1f}")
            else:
                per_stage.append("-")
        writer.writerow(
            [
                rank,
                run.contender.label,
                run.contender.family_name,
                run.contender.origin,
                run.contender.specimen.genome.brain_type,
                len(run.contender.specimen.genome.ray_angles),
                run.stages_cleared,
                total_stages,
                "yes" if run.completed_all else "no",
                run.total_steps,
                f"{run.total_steps / 60.0:.2f}",
                f"{run.total_fitness:.2f}",
                f"{run.mean_fuel_remaining:.2f}",
                run.final_outcome,
                *per_stage,
            ]
        )
    _atomic_write_text(dest, buf.getvalue())
    return dest


def export_gauntlet_json(path: str | Path, result: GauntletResult) -> Path:
    dest = Path(path)
    payload: dict[str, Any] = {
        "format": "glowbug-gauntlet-report",
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": result.config.seed,
        "maps": [m.name for m in result.config.maps],
        "elapsed_seconds": round(result.elapsed_seconds, 4),
        "rankings": [
            {
                "rank": rank,
                "label": run.contender.label,
                "family_name": run.contender.family_name,
                "codename": run.contender.specimen.codename,
                "origin": run.contender.origin,
                "cryo_id": run.contender.cryo_id,
                "brain_type": run.contender.specimen.genome.brain_type,
                "ray_count": len(run.contender.specimen.genome.ray_angles),
                "stages_cleared": run.stages_cleared,
                "completed_all": run.completed_all,
                "total_steps": run.total_steps,
                "total_time_s": round(run.total_steps / 60.0, 3),
                "total_fitness": round(run.total_fitness, 3),
                "mean_fuel_remaining": round(run.mean_fuel_remaining, 3),
                "final_outcome": run.final_outcome,
                "stages": [
                    {
                        "stage_index": a.stage_index,
                        "map_name": a.map_name,
                        "outcome": a.result.outcome.value,
                        "steps": a.result.steps,
                        "fitness": round(float(a.result.fitness), 3),
                        "fuel_remaining": round(float(a.result.fuel_remaining), 3),
                        "teleported": a.teleported,
                    }
                    for a in run.stages
                ],
            }
            for rank, run in enumerate(result.contender_runs, 1)
        ],
    }
    _atomic_write_text(dest, json.dumps(payload, indent=2, allow_nan=False))
    return dest
