"""Versioned fitness functions for policy evolution."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING

from .geometry import shape_clearance
from .simulation import AGENT_RADIUS, Outcome

if TYPE_CHECKING:
    from .simulation import Episode

FITNESS_VERSION = "ray-goal-overlap-v6"
EXPLORATION_FITNESS_VERSION = "ray-only-exploration-v5"
LEGACY_FITNESS_VERSION = "ray-only-route-progress-v4"
SUPPORTED_FITNESS_VERSIONS = (FITNESS_VERSION, EXPLORATION_FITNESS_VERSION, LEGACY_FITNESS_VERSION)

GRID_SIZE = 30.0
MAX_COVERAGE_FRACTION = 0.12
EXPLORATION_WEIGHT = 800.0
DISPLACEMENT_WEIGHT = 100.0
COLLISION_FACTOR = 0.85
OUT_OF_FUEL_FACTOR = 0.90
SUCCESS_BASE = 2000.0
SUCCESS_SPEED_WEIGHT = 1000.0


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


def _path_points(episode: Episode) -> tuple[tuple[float, float], ...]:
    points = list(episode.path)
    if not points or points[-1] != episode.position:
        points.append(episode.position)
    return tuple(points)


def _coverage(episode: Episode) -> tuple[int, float]:
    bounds = episode.course.bounds
    cells: set[tuple[int, int]] = set()
    for point in _path_points(episode):
        if any(shape_clearance(point, obstacle) < AGENT_RADIUS for _, obstacle in episode.course.obstacles):
            continue
        col = int((point[0] - bounds.left) // GRID_SIZE)
        row = int((point[1] - bounds.top) // GRID_SIZE)
        cells.add((col, row))
    arena_cells = max(1, int(bounds.width / GRID_SIZE) * int(bounds.height / GRID_SIZE))
    meaningful_cap = max(1, int(arena_cells * MAX_COVERAGE_FRACTION))
    # Occupying the spawn cell alone is not exploration.
    return len(cells), min(1.0, max(0, len(cells) - 1) / meaningful_cap)


def _v4(episode: Episode) -> float:
    if episode.outcome is Outcome.SUCCESS:
        return SUCCESS_BASE + (episode.step_limit - episode.steps) / episode.step_limit * SUCCESS_SPEED_WEIGHT
    penalty = 100.0 if episode.outcome is Outcome.COLLISION else 150.0 if episode.outcome is Outcome.OUT_OF_FUEL else 0.0
    return max(0.0, episode.progress * 1000.0 - penalty)


def fitness_breakdown(episode: Episode, version: str = FITNESS_VERSION) -> FitnessBreakdown:
    if version not in SUPPORTED_FITNESS_VERSIONS:
        raise ValueError(f"Unsupported fitness version: {version}")
    if version == LEGACY_FITNESS_VERSION:
        total = _v4(episode)
        return FitnessBreakdown(total, 0, 0.0, total, 0.0, 0.0, 0.0, 0.0, total if episode.outcome is Outcome.SUCCESS else 0.0)

    unique_cells, coverage = _coverage(episode)
    arena_diagonal = hypot(episode.course.bounds.width, episode.course.bounds.height)
    displacement_fraction = min(1.0, hypot(episode.position[0] - episode.path[0][0], episode.position[1] - episode.path[0][1]) / (arena_diagonal * 0.35))
    useful_movement = max(coverage, displacement_fraction)
    if episode.outcome is Outcome.SUCCESS:
        success_bonus = SUCCESS_BASE + max(0.0, min(1.0, (episode.step_limit - episode.steps) / episode.step_limit)) * SUCCESS_SPEED_WEIGHT
        return FitnessBreakdown(success_bonus, unique_cells, coverage, 0.0, 0.0, useful_movement, 0.0, 0.0, success_bonus,
                                getattr(episode, "peak_goal_overlap", 0.0) if version == FITNESS_VERSION else 0.0)

    exploration = EXPLORATION_WEIGHT * coverage
    displacement = DISPLACEMENT_WEIGHT * displacement_fraction
    # Time alive, unused fuel and repeated charging are not rewards. Survival
    # helps only by letting an agent discover additional space. Multiplicative
    # failure costs preserve distinctions between early unsuccessful attempts.
    raw = exploration + displacement
    factor = COLLISION_FACTOR if episode.outcome is Outcome.COLLISION else OUT_OF_FUEL_FACTOR if episode.outcome is Outcome.OUT_OF_FUEL else 1.0
    penalty = raw * (1.0 - factor)
    total = max(0.0, min(999.0, raw - penalty))
    if version == FITNESS_VERSION:
        overlap = max(0.0, min(1.0, getattr(episode, "peak_goal_overlap", 0.0)))
        reward = 1500.0 * overlap
        return FitnessBreakdown(total * 0.25 + reward, unique_cells, coverage, exploration * 0.25,
                                displacement * 0.25, useful_movement, 0.0, penalty * 0.25, 0.0, overlap, reward)
    return FitnessBreakdown(total, unique_cells, coverage, exploration, displacement, useful_movement, 0.0, penalty, 0.0)


def score_episode(episode: Episode, version: str = FITNESS_VERSION) -> float:
    return fitness_breakdown(episode, version).total
