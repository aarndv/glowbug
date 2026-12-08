"""A passable goal platform, sensed by local rays and scored by body area."""
from __future__ import annotations

from math import acos, cos, hypot, pi, sin, sqrt

from .geometry import Circle, RayResult, _ray_shape_distance

PLATFORM_RADIUS = 36.0
GOAL_LABEL = "goal platform"


def body_overlap(position, center, body_radius):
    """Exact fraction of a circular specimen's area inside the circular pad."""
    distance = hypot(position[0] - center[0], position[1] - center[1])
    small, large = body_radius, PLATFORM_RADIUS
    if distance >= small + large:
        return 0.0
    if distance <= large - small:
        return 1.0
    a = acos(max(-1.0, min(1.0, (distance * distance + small * small - large * large) / (2 * distance * small))))
    b = acos(max(-1.0, min(1.0, (distance * distance + large * large - small * small) / (2 * distance * large))))
    lens = sqrt(max(0.0, (-distance + small + large) * (distance + small - large) * (distance - small + large) * (distance + small + large)))
    return max(0.0, min(1.0, (small * small * a + large * large * b - 0.5 * lens) / (pi * small * small)))


def sensed_ray(course, origin, angle, ray_length, goal_center=None):
    """Return the nearest visible surface; obstacles can occlude the goal pad."""
    hit = course.raycast(origin, angle, ray_length)
    if goal_center is None:
        return hit
    direction = cos(angle), sin(angle)
    if hypot(origin[0] - goal_center[0], origin[1] - goal_center[1]) <= PLATFORM_RADIUS:
        distance = 0.0
    else:
        distance = _ray_shape_distance(origin, direction, Circle(*goal_center, PLATFORM_RADIUS))
    if distance is not None and distance <= ray_length and (hit.distance is None or distance < hit.distance):
        return RayResult((origin[0] + direction[0] * distance, origin[1] + direction[1] * distance), distance, GOAL_LABEL)
    return hit
