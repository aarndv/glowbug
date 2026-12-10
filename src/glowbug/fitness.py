"""Versioned fitness functions for policy evolution."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING

from .geometry import shape_clearance
from .simulation import AGENT_RADIUS, Outcome

if TYPE_CHECKING:
    from .simulation import Episode

FITNESS_VERSION = "ray-forage-survival-v8"
GOAL_PRIORITY_FITNESS_VERSION = "ray-goal-priority-v7"
GOAL_OVERLAP_FITNESS_VERSION = "ray-goal-overlap-v6"
EXPLORATION_FITNESS_VERSION = "ray-only-exploration-v5"
LEGACY_FITNESS_VERSION = "ray-only-route-progress-v4"
SUPPORTED_FITNESS_VERSIONS = (
    FITNESS_VERSION,
    GOAL_PRIORITY_FITNESS_VERSION,
    GOAL_OVERLAP_FITNESS_VERSION,
    EXPLORATION_FITNESS_VERSION,
    LEGACY_FITNESS_VERSION,
)

GRID_SIZE = 30.0
MAX_COVERAGE_FRACTION = 0.12
EXPLORATION_WEIGHT = 800.0
DISPLACEMENT_WEIGHT = 100.0
COLLISION_FACTOR = 0.85
OUT_OF_FUEL_FACTOR = 0.90
TIMEOUT_FACTOR = 0.92
STAGNATION_MIN_FACTOR = 0.88
LEGACY_SUCCESS_BASE = 2000.0
LEGACY_SUCCESS_SPEED_WEIGHT = 1000.0
V7_SUCCESS_BASE = 5000.0
V7_SUCCESS_SPEED_WEIGHT = 2000.0
V6_SUCCESS_BASE = LEGACY_SUCCESS_BASE
V6_SUCCESS_SPEED_WEIGHT = LEGACY_SUCCESS_SPEED_WEIGHT
V7_OVERLAP_WEIGHT = 500.0
V7_EXPLORATION_WEIGHT = 0.1
GEODESIC_PROGRESS_WEIGHT = 400.0

# v8 smooth survival-aware fitness constants
SUCCESS_BASE = 1500.0
SUCCESS_SPEED_WEIGHT = 500.0
SUCCESS_FUEL_WEIGHT = 250.0
SUCCESS_FOOD_WEIGHT = 100.0
V8_GEODESIC_WEIGHT = 450.0
V8_OVERLAP_WEIGHT = 350.0
V8_EXPLORATION_WEIGHT = 120.0
V8_FOOD_WEIGHT = 80.0
V8_COLLISION_FACTOR = 0.62
V8_OUT_OF_FUEL_FACTOR = 0.74
V8_TIMEOUT_FACTOR = 1.0


@dataclass(frozen=True)
class FitnessBreakdown:
    total: float
    unique_cells: int
    coverage: float
    exploration: float
    displacement: float
    useful_movement: float
    survival: float
    failure_penalty: float
    success_bonus: float
    goal_overlap: float = 0.0
    goal_reward: float = 0.0
    geodesic_bonus: float = 0.0
    goal_overlap_bonus: float = 0.0
    exploration_bonus: float = 0.0
    food_bonus: float = 0.0
    survival_multiplier: float = 1.0
    speed_bonus: float = 0.0
    fuel_bonus: float = 0.0


def _path_points_with_steps(episode: Episode) -> tuple[tuple[tuple[float, float], int], ...]:
    steps_seq = getattr(episode, "path_steps", None)
    if steps_seq and len(steps_seq) == len(episode.path):
        items = list(zip(episode.path, steps_seq))
    else:
        items = [(point, idx) for idx, point in enumerate(episode.path)]
    if not items or items[-1][0] != episode.position:
        items.append((episode.position, episode.steps))
    return tuple(items)


def _coverage(episode: Episode) -> tuple[int, float, int]:
    bounds = episode.course.bounds
    cells: set[tuple[int, int]] = set()
    last_discovery_step = 0
    for point, step in _path_points_with_steps(episode):
        if any(shape_clearance(point, obstacle) < AGENT_RADIUS for _, obstacle in episode.course.obstacles):
            continue
        col = int((point[0] - bounds.left) // GRID_SIZE)
        row = int((point[1] - bounds.top) // GRID_SIZE)
        cell = (col, row)
        if cell not in cells:
            cells.add(cell)
            if len(cells) > 1:
                last_discovery_step = int(step)
    arena_cells = max(1, int(bounds.width / GRID_SIZE) * int(bounds.height / GRID_SIZE))
    meaningful_cap = max(1, int(arena_cells * MAX_COVERAGE_FRACTION))
    # Occupying the spawn cell alone is not exploration.
    return len(cells), min(1.0, max(0, len(cells) - 1) / meaningful_cap), last_discovery_step


def _v4(episode: Episode) -> float:
    if episode.outcome is Outcome.SUCCESS:
        return LEGACY_SUCCESS_BASE + (episode.step_limit - episode.steps) / episode.step_limit * LEGACY_SUCCESS_SPEED_WEIGHT
    penalty = 100.0 if episode.outcome is Outcome.COLLISION else 150.0 if episode.outcome is Outcome.OUT_OF_FUEL else 0.0
    return max(0.0, episode.progress * 1000.0 - penalty)


def fitness_breakdown(episode: Episode, version: str = FITNESS_VERSION, *, geodesic_shaping: bool = False) -> FitnessBreakdown:
    if version not in SUPPORTED_FITNESS_VERSIONS:
        raise ValueError(f"Unsupported fitness version: {version}")
    if version == LEGACY_FITNESS_VERSION:
        total = _v4(episode)
        return FitnessBreakdown(total, 0, 0.0, total, 0.0, 0.0, 0.0, 0.0, total if episode.outcome is Outcome.SUCCESS else 0.0)

    unique_cells, coverage, last_discovery_step = _coverage(episode)
    arena_diagonal = hypot(episode.course.bounds.width, episode.course.bounds.height)
    displacement_fraction = min(1.0, hypot(episode.position[0] - episode.path[0][0], episode.position[1] - episode.path[0][1]) / (arena_diagonal * 0.35))
    useful_movement = max(coverage, displacement_fraction)

    if version == FITNESS_VERSION:
        total_food = len(getattr(episode.map_definition, "food_nodes", ()))
        unique_food = int(getattr(episode, "food_unique_count", 0))
        food_frac = min(1.0, unique_food / total_food) if total_food > 0 else 0.0
        if episode.outcome is Outcome.SUCCESS:
            speed_frac = max(0.0, min(1.0, (episode.step_limit - episode.steps) / episode.step_limit)) if episode.step_limit > 0 else 0.0
            fuel_cap = episode.fuel_config.capacity
            fuel_frac = max(0.0, min(1.0, episode.fuel / fuel_cap)) if fuel_cap > 0 else 0.0
            base = SUCCESS_BASE
            speed_bonus = SUCCESS_SPEED_WEIGHT * speed_frac
            fuel_bonus = SUCCESS_FUEL_WEIGHT * fuel_frac
            food_bonus = SUCCESS_FOOD_WEIGHT * food_frac
            total = base + speed_bonus + fuel_bonus + food_bonus
            return FitnessBreakdown(
                total=total,
                unique_cells=unique_cells,
                coverage=coverage,
                exploration=0.0,
                displacement=0.0,
                useful_movement=useful_movement,
                survival=1.0,
                failure_penalty=0.0,
                success_bonus=base,
                goal_overlap=getattr(episode, "peak_goal_overlap", 1.0),
                goal_reward=0.0,
                geodesic_bonus=0.0,
                goal_overlap_bonus=0.0,
                exploration_bonus=0.0,
                food_bonus=food_bonus,
                survival_multiplier=1.0,
                speed_bonus=speed_bonus,
                fuel_bonus=fuel_bonus,
            )

        geo_progress = max(0.0, min(1.0, getattr(episode, "peak_goal_progress", 0.0)))
        overlap = max(0.0, min(1.0, getattr(episode, "peak_goal_overlap", 0.0)))
        geodesic_bonus = V8_GEODESIC_WEIGHT * geo_progress if geodesic_shaping else 0.0
        goal_overlap_bonus = V8_OVERLAP_WEIGHT * overlap
        exploration_bonus = V8_EXPLORATION_WEIGHT * coverage
        food_bonus = V8_FOOD_WEIGHT * food_frac
        raw = geodesic_bonus + goal_overlap_bonus + exploration_bonus + food_bonus
        outcome_factor = (
            V8_COLLISION_FACTOR if episode.outcome is Outcome.COLLISION
            else V8_OUT_OF_FUEL_FACTOR if episode.outcome is Outcome.OUT_OF_FUEL
            else V8_TIMEOUT_FACTOR if episode.outcome is Outcome.TIMEOUT
            else 1.0
        )
        stagnant_fraction = max(0.0, min(1.0, (episode.steps - last_discovery_step) / episode.steps)) if episode.steps > 0 else 0.0
        stagnation_factor = 1.0 - (1.0 - STAGNATION_MIN_FACTOR) * stagnant_fraction
        survival_multiplier = outcome_factor * stagnation_factor
        total = max(0.0, raw * survival_multiplier)
        penalty = raw - total
        return FitnessBreakdown(
            total=total,
            unique_cells=unique_cells,
            coverage=coverage,
            exploration=exploration_bonus,
            displacement=0.0,
            useful_movement=useful_movement,
            survival=survival_multiplier,
            failure_penalty=penalty,
            success_bonus=0.0,
            goal_overlap=overlap,
            goal_reward=geodesic_bonus + goal_overlap_bonus,
            geodesic_bonus=geodesic_bonus,
            goal_overlap_bonus=goal_overlap_bonus,
            exploration_bonus=exploration_bonus,
            food_bonus=food_bonus,
            survival_multiplier=survival_multiplier,
            speed_bonus=0.0,
            fuel_bonus=0.0,
        )

    if episode.outcome is Outcome.SUCCESS:
        success_base = V7_SUCCESS_BASE if version == GOAL_PRIORITY_FITNESS_VERSION else LEGACY_SUCCESS_BASE
        success_speed_weight = V7_SUCCESS_SPEED_WEIGHT if version == GOAL_PRIORITY_FITNESS_VERSION else LEGACY_SUCCESS_SPEED_WEIGHT
        speed_bonus = max(0.0, min(1.0, (episode.step_limit - episode.steps) / episode.step_limit)) * success_speed_weight
        success_bonus = success_base + speed_bonus
        return FitnessBreakdown(success_bonus, unique_cells, coverage, 0.0, 0.0, useful_movement, 0.0, 0.0, success_bonus,
                                getattr(episode, "peak_goal_overlap", 0.0) if version in (GOAL_PRIORITY_FITNESS_VERSION, GOAL_OVERLAP_FITNESS_VERSION) else 0.0,
                                speed_bonus=speed_bonus)

    exploration = EXPLORATION_WEIGHT * coverage
    displacement = DISPLACEMENT_WEIGHT * displacement_fraction
    # Time alive, unused fuel and repeated charging are not rewards. Survival
    # helps only by letting an agent discover additional space. Multiplicative
    # failure costs and a mild tail-stagnation discount gently discourage
    # endless safe looping without constraining exploration paths.
    raw = exploration + displacement
    factor = (
        COLLISION_FACTOR if episode.outcome is Outcome.COLLISION
        else OUT_OF_FUEL_FACTOR if episode.outcome is Outcome.OUT_OF_FUEL
        else TIMEOUT_FACTOR if episode.outcome is Outcome.TIMEOUT
        else 1.0
    )
    stagnant_fraction = max(0.0, min(1.0, (episode.steps - last_discovery_step) / episode.steps)) if episode.steps > 0 else 0.0
    stagnation_factor = 1.0 - (1.0 - STAGNATION_MIN_FACTOR) * stagnant_fraction
    combined_factor = factor * stagnation_factor
    penalty = raw * (1.0 - combined_factor)
    total = max(0.0, min(999.0, raw - penalty))
    if version == GOAL_OVERLAP_FITNESS_VERSION:
        overlap = max(0.0, min(1.0, getattr(episode, "peak_goal_overlap", 0.0)))
        reward = 1500.0 * overlap
        return FitnessBreakdown(total * 0.25 + reward, unique_cells, coverage, exploration * 0.25,
                                displacement * 0.25, useful_movement, 0.0, penalty * 0.25, 0.0, overlap, reward,
                                goal_overlap_bonus=reward, exploration_bonus=exploration * 0.25, survival_multiplier=combined_factor)
    if version == GOAL_PRIORITY_FITNESS_VERSION:
        overlap = max(0.0, min(1.0, getattr(episode, "peak_goal_overlap", 0.0)))
        reward = V7_OVERLAP_WEIGHT * overlap
        geo_bonus = GEODESIC_PROGRESS_WEIGHT * max(0.0, min(1.0, getattr(episode, "peak_goal_progress", 0.0))) if geodesic_shaping else 0.0
        return FitnessBreakdown(total * V7_EXPLORATION_WEIGHT + reward + geo_bonus, unique_cells, coverage,
                                exploration * V7_EXPLORATION_WEIGHT,
                                displacement * V7_EXPLORATION_WEIGHT, useful_movement, 0.0,
                                penalty * V7_EXPLORATION_WEIGHT, 0.0, overlap, reward + geo_bonus,
                                geodesic_bonus=geo_bonus, goal_overlap_bonus=reward,
                                exploration_bonus=exploration * V7_EXPLORATION_WEIGHT, survival_multiplier=combined_factor)
    return FitnessBreakdown(total, unique_cells, coverage, exploration, displacement, useful_movement, 0.0, penalty, 0.0,
                            exploration_bonus=exploration, survival_multiplier=combined_factor)


def score_episode(episode: Episode, version: str = FITNESS_VERSION, *, geodesic_shaping: bool = False) -> float:
    return fitness_breakdown(episode, version, geodesic_shaping=geodesic_shaping).total


evaluate_fitness = score_episode
