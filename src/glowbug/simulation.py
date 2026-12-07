"""Fixed-step episode simulation for the first Glowbug slice."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import atan2, cos, hypot, pi, sin

from .geometry import Course, RayResult, Rect, Vec2

ARENA_WIDTH = 900
ARENA_HEIGHT = 650
AGENT_RADIUS = 12.0
SENSOR_RANGE = 155.0
SENSOR_COUNT = 12
FIXED_STEP = 1.0 / 60.0
AGENT_SPEED = 210.0
EPISODE_LIMIT = 900
TIMEOUT_DEMO_LIMIT = 180


class Scenario(str, Enum):
    SCRIPTED = "scripted"
    COLLISION = "collision"
    TIMEOUT = "timeout"


class Outcome(str, Enum):
    RUNNING = "running"
    SUCCESS = "goal reached"
    COLLISION = "collision"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class SensorReading:
    angle: float
    result: RayResult


def make_course() -> Course:
    return Course(
        width=ARENA_WIDTH,
        height=ARENA_HEIGHT,
        bounds=Rect(30, 30, 840, 590),
        obstacles=(
            ("Barrier 1", Rect(200, 70, 60, 430)),
            ("Barrier 2", Rect(430, 130, 60, 490)),
            ("Barrier 3", Rect(650, 70, 60, 430)),
        ),
    )


class Episode:
    """One deterministic scripted episode with ray observations."""

    route: tuple[Vec2, ...] = (
        (300.0, 550.0),
        (300.0, 70.0),
        (520.0, 70.0),
        (520.0, 550.0),
        (760.0, 550.0),
        (820.0, 550.0),
    )

    def __init__(self, scenario: Scenario = Scenario.SCRIPTED) -> None:
        self.course = make_course()
        self.scenario = scenario
        self.outcome = Outcome.RUNNING
        self.steps = 0
        self.position: Vec2 = (80.0, 550.0)
        self.heading = 0.0
        self.path: list[Vec2] = [self.position]
        self.waypoints: tuple[Vec2, ...]
        self.waypoint_index = 0
        self.step_limit = EPISODE_LIMIT

        if scenario is Scenario.SCRIPTED:
            self.waypoints = self.route
        elif scenario is Scenario.COLLISION:
            self.position = (90.0, 300.0)
            self.path = [self.position]
            self.waypoints = ((400.0, 300.0),)
        else:
            self.waypoints = ()
            self.step_limit = TIMEOUT_DEMO_LIMIT

    @property
    def terminal(self) -> bool:
        return self.outcome is not Outcome.RUNNING

    def step(self) -> None:
        if self.terminal:
            return

        self.steps += 1

        if self.scenario is Scenario.TIMEOUT:
            if self.steps >= self.step_limit:
                self.outcome = Outcome.TIMEOUT
            return

        if self.waypoint_index >= len(self.waypoints):
            self.outcome = Outcome.SUCCESS
            return

        target = self.waypoints[self.waypoint_index]
        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        distance = hypot(dx, dy)

        if distance <= 2.0:
            self.position = target
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.waypoints):
                self.outcome = Outcome.SUCCESS
            return

        self.heading = atan2(dy, dx)
        travel = min(AGENT_SPEED * FIXED_STEP, distance)
        end = (
            self.position[0] + cos(self.heading) * travel,
            self.position[1] + sin(self.heading) * travel,
        )

        if not self.course.segment_is_clear(self.position, end, AGENT_RADIUS):
            self.outcome = Outcome.COLLISION
            return

        self.position = end
        if not self.path or hypot(end[0] - self.path[-1][0], end[1] - self.path[-1][1]) >= 3.0:
            self.path.append(end)

    def sensors(self) -> tuple[SensorReading, ...]:
        origin = self.position
        base = self.heading
        return tuple(
            SensorReading(
                angle=base + index * (2.0 * pi / SENSOR_COUNT),
                result=self.course.raycast(origin, base + index * (2.0 * pi / SENSOR_COUNT), SENSOR_RANGE),
            )
            for index in range(SENSOR_COUNT)
        )

    def restart(self) -> None:
        self.__init__(self.scenario)
