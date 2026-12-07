"""Small, renderer-independent geometry helpers used by the simulation."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin
from typing import TypeAlias

Vec2: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def expanded(self, amount: float) -> Rect:
        return Rect(
            self.x - amount,
            self.y - amount,
            self.width + amount * 2,
            self.height + amount * 2,
        )


@dataclass(frozen=True)
class RayResult:
    end: Vec2
    distance: float | None
    hit_label: str | None

    @property
    def hit(self) -> bool:
        return self.distance is not None


@dataclass(frozen=True)
class Course:
    width: int
    height: int
    bounds: Rect
    obstacles: tuple[tuple[str, Rect], ...]

    def raycast(self, origin: Vec2, angle: float, max_distance: float) -> RayResult:
        direction = (cos(angle), sin(angle))
        hit_distance = _distance_to_bounds_exit(origin, direction, self.bounds)
        hit_label: str | None = "course boundary"

        for label, obstacle in self.obstacles:
            distance = _ray_rect_distance(origin, direction, obstacle)
            if distance is not None and distance < hit_distance:
                hit_distance = distance
                hit_label = label

        if hit_distance <= max_distance:
            end = (
                origin[0] + direction[0] * hit_distance,
                origin[1] + direction[1] * hit_distance,
            )
            return RayResult(end=end, distance=hit_distance, hit_label=hit_label)

        end = (
            origin[0] + direction[0] * max_distance,
            origin[1] + direction[1] * max_distance,
        )
        return RayResult(end=end, distance=None, hit_label=None)

    def segment_is_clear(self, start: Vec2, end: Vec2, radius: float) -> bool:
        if not _inside_bounds_with_radius(end, radius, self.bounds):
            return False

        for _, obstacle in self.obstacles:
            if _segment_intersects_rect(start, end, obstacle.expanded(radius)):
                return False
        return True


def _inside_bounds_with_radius(point: Vec2, radius: float, bounds: Rect) -> bool:
    return (
        bounds.left + radius <= point[0] <= bounds.right - radius
        and bounds.top + radius <= point[1] <= bounds.bottom - radius
    )


def _distance_to_bounds_exit(origin: Vec2, direction: Vec2, bounds: Rect) -> float:
    candidates: list[float] = []
    dx, dy = direction

    if dx > 1e-9:
        candidates.append((bounds.right - origin[0]) / dx)
    elif dx < -1e-9:
        candidates.append((bounds.left - origin[0]) / dx)

    if dy > 1e-9:
        candidates.append((bounds.bottom - origin[1]) / dy)
    elif dy < -1e-9:
        candidates.append((bounds.top - origin[1]) / dy)

    positive = [distance for distance in candidates if distance >= 0]
    return min(positive) if positive else float("inf")


def _ray_rect_distance(origin: Vec2, direction: Vec2, rect: Rect) -> float | None:
    near = float("-inf")
    far = float("inf")

    for coordinate, delta, low, high in (
        (origin[0], direction[0], rect.left, rect.right),
        (origin[1], direction[1], rect.top, rect.bottom),
    ):
        if abs(delta) < 1e-9:
            if coordinate < low or coordinate > high:
                return None
            continue

        first = (low - coordinate) / delta
        second = (high - coordinate) / delta
        near = max(near, min(first, second))
        far = min(far, max(first, second))
        if near > far:
            return None

    if far < 0:
        return None
    return near if near >= 0 else far


def _segment_intersects_rect(start: Vec2, end: Vec2, rect: Rect) -> bool:
    """Return whether a segment intersects an axis-aligned rectangle."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    entry = 0.0
    exit = 1.0

    for origin, delta, low, high in (
        (start[0], dx, rect.left, rect.right),
        (start[1], dy, rect.top, rect.bottom),
    ):
        if abs(delta) < 1e-9:
            if origin < low or origin > high:
                return False
            continue

        first = (low - origin) / delta
        second = (high - origin) / delta
        entry = max(entry, min(first, second))
        exit = min(exit, max(first, second))
        if entry > exit:
            return False

    return exit >= 0.0 and entry <= 1.0


def distance_between(a: Vec2, b: Vec2) -> float:
    return hypot(b[0] - a[0], b[1] - a[1])
