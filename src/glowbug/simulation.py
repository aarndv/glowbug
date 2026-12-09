"""Fixed-step episode simulation for the first Glowbug slice."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import atan2, cos, hypot, isfinite, pi, sin
from typing import Protocol

from .geometry import Course, RayResult, Rect, Vec2, shape_clearance
from .maps import MapDefinition, default_map, geodesic_progress
from .goal import PLATFORM_RADIUS, body_overlap, sensed_ray

ARENA_WIDTH = 900
ARENA_HEIGHT = 650
AGENT_RADIUS = 12.0
SENSOR_RANGE = 155.0
SENSOR_COUNT = 12
MAX_FUEL = 100.0
FUEL_PER_PIXEL = 0.025
CHARGE_RANGE = 90.0
MAX_CHARGE_PER_SECOND = 30.0
FIXED_STEP = 1.0 / 60.0
AGENT_SPEED = 210.0
MAX_TURN_RATE = 2.8
EPISODE_LIMIT = 900
TIMEOUT_DEMO_LIMIT = 180


@dataclass(frozen=True)
class FuelConfig:
    start_amount: float = MAX_FUEL
    capacity: float = MAX_FUEL
    movement_cost: float = FUEL_PER_PIXEL
    recharge_multiplier: float = 1.0
    charge_range: float = CHARGE_RANGE
    recharge_at_walls: bool = True

    def __post_init__(self) -> None:
        values = (self.start_amount, self.capacity, self.movement_cost, self.recharge_multiplier, self.charge_range)
        if not all(isfinite(value) for value in values):
            raise ValueError("Fuel configuration values must be finite")
        if self.start_amount < 0 or self.capacity <= 0 or self.movement_cost < 0 or self.recharge_multiplier < 0:
            raise ValueError("Fuel amounts, movement cost, and recharge multiplier must be nonnegative; capacity must be positive")
        if self.start_amount > self.capacity:
            raise ValueError("Starting fuel cannot exceed capacity")
        if self.charge_range <= 0:
            raise ValueError("Charge range must be positive")
        if not isinstance(self.recharge_at_walls, bool):
            raise ValueError("recharge_at_walls must be a boolean")


@dataclass(frozen=True)
class SensorConfig:
    ray_length: float = SENSOR_RANGE
    min_rays: int = 4
    max_rays: int = 16
    fuel_per_ray_second: float = 0.01

    def __post_init__(self) -> None:
        if not isfinite(self.ray_length) or not 0 < self.ray_length <= 1000:
            raise ValueError("Ray length must be greater than 0 and at most 1000 pixels")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (self.min_rays, self.max_rays)):
            raise ValueError("Detector counts must be whole numbers")
        if not 1 <= self.min_rays <= self.max_rays <= 32:
            raise ValueError("Detector counts must satisfy 1 <= minimum <= maximum <= 32")
        if not isfinite(self.fuel_per_ray_second) or self.fuel_per_ray_second < 0:
            raise ValueError("Detector fuel cost must be finite and nonnegative")


class Scenario(str, Enum):
    SCRIPTED = "scripted"
    COLLISION = "collision"
    TIMEOUT = "timeout"


class Outcome(str, Enum):
    RUNNING = "running"
    SUCCESS = "goal reached"
    COLLISION = "collision"
    OUT_OF_FUEL = "out of fuel"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class SensorReading:
    angle: float
    result: RayResult


class AgentPolicy(Protocol):
    def act(self, readings: tuple[SensorReading, ...]) -> tuple[float, float]: ...


@dataclass(frozen=True)
class ActionSnapshot:
    label: str
    target: Vec2 | None
    heading: float
    speed: float
    steering: float = 0.0


def make_course() -> Course:
    return default_map().course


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

    def __init__(
        self,
        scenario: Scenario = Scenario.SCRIPTED,
        policy: AgentPolicy | None = None,
        policy_generation: int | None = None,
        policy_seed: int | None = None,
        fuel_config: FuelConfig | None = None,
        map_definition: MapDefinition | None = None,
        sensor_config: SensorConfig | None = None,
        sensor_angles: tuple[float, ...] | None = None,
        step_limit: int | None = None,
        goal_platform_enabled: bool | None = None,
    ) -> None:
        if step_limit is not None and (isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1):
            raise ValueError("step_limit must be a positive whole number")
        self.sensor_config = sensor_config if sensor_config is not None else getattr(policy, "sensor_config", SensorConfig())
        default_angles = tuple(index * 2 * pi / SENSOR_COUNT for index in range(SENSOR_COUNT))
        self.sensor_angles = tuple(sensor_angles if sensor_angles is not None else getattr(policy, "ray_angles", default_angles))
        if not self.sensor_angles or len(self.sensor_angles) > 32 or not all(isfinite(angle) for angle in self.sensor_angles):
            raise ValueError("A specimen must have between 1 and 32 finite detector angles")
        self.fuel_config = fuel_config if fuel_config is not None else FuelConfig()
        self.map_definition = map_definition if map_definition is not None else default_map()
        self.course = self.map_definition.course
        self.scenario = scenario
        self.policy = policy
        self.goal_platform_enabled = (getattr(policy, "goal_platform_enabled", True) if goal_platform_enabled is None else goal_platform_enabled) and scenario is Scenario.SCRIPTED
        self.policy_generation = policy_generation
        self.policy_seed = policy_seed
        self.outcome = Outcome.RUNNING
        self.steps = 0
        self.position: Vec2 = self.map_definition.start
        self.peak_goal_overlap = self.goal_overlap if self.goal_platform_enabled else 0.0
        self.peak_goal_progress = geodesic_progress(self.map_definition, self.position) if self.map_definition.waypoints else 0.0
        self.heading = 0.0
        self.path: list[Vec2] = [self.position]
        self.path_steps: list[int] = [0]
        self.path_headings: list[float] = [self.heading]
        self.fuel = self.fuel_config.start_amount
        self.fuel_consumed = 0.0
        self.detector_fuel_consumed = 0.0
        self.fuel_recharged = 0.0
        self.charge_rate = 0.0
        self.path_fuel: list[float] = [self.fuel]
        self.waypoints: tuple[Vec2, ...]
        self.waypoint_index = 0
        self.step_limit = step_limit if step_limit is not None else EPISODE_LIMIT

        if scenario is Scenario.SCRIPTED:
            self.waypoints = self.map_definition.waypoints
        elif scenario is Scenario.COLLISION:
            self.position = (90.0, 300.0)
            self.path = [self.position]
            self.path_steps = [0]
            self.path_headings = [self.heading]
            self.path_fuel = [self.fuel]
            self.waypoints = ((400.0, 300.0),)
        else:
            self.waypoints = ()
            if step_limit is None:
                self.step_limit = TIMEOUT_DEMO_LIMIT

    @property
    def terminal(self) -> bool:
        return self.outcome is not Outcome.RUNNING

    @property
    def action(self) -> ActionSnapshot:
        if self.terminal:
            return ActionSnapshot("Episode ended", None, self.heading, 0.0)
        if self.scenario is Scenario.TIMEOUT or self.waypoint_index >= len(self.waypoints):
            return ActionSnapshot("Wait", None, self.heading, 0.0)

        target = self.waypoints[self.waypoint_index]
        target_heading = atan2(target[1] - self.position[1], target[0] - self.position[0])
        if self.policy is not None:
            # The route defines success and fitness, but policy movement is driven only by eyesight.
            set_step = getattr(self.policy, "set_step", None)
            if set_step is not None:
                set_step(self.steps + 1)
            set_fuel = getattr(self.policy, "set_fuel", None)
            if set_fuel is not None:
                set_fuel(self.fuel / self.fuel_config.capacity if self.fuel_config.capacity > 0 else 0.0)
            steering, speed = self.policy.act(self.sensors())
            steering = max(-1.0, min(1.0, steering))
            heading = self.heading + steering * MAX_TURN_RATE * FIXED_STEP
            speed = max(0.0, min(AGENT_SPEED, speed))
            return ActionSnapshot(
                label=f"Steer {steering:+.2f}",
                target=None if self.goal_platform_enabled else target,
                heading=heading,
                speed=speed,
                steering=steering,
            )

        return ActionSnapshot(
            label=f"Move to waypoint {self.waypoint_index + 1}",
            target=target,
            heading=target_heading,
            speed=AGENT_SPEED,
        )

    @property
    def goal_overlap(self) -> float:
        return body_overlap(self.position, self.map_definition.waypoints[-1], AGENT_RADIUS)

    @property
    def progress(self) -> float:
        """Course-aware progress through this episode's fixed waypoint path."""
        if self.goal_platform_enabled and self.policy is not None:
            return self.goal_overlap
        if self.outcome is Outcome.SUCCESS:
            return 1.0
        if not self.waypoints:
            return 0.0

        start = self.path[0]
        points = (start, *self.waypoints)
        total = sum(
            hypot(points[index + 1][0] - points[index][0], points[index + 1][1] - points[index][1])
            for index in range(len(points) - 1)
        )
        completed = sum(
            hypot(points[index + 1][0] - points[index][0], points[index + 1][1] - points[index][1])
            for index in range(self.waypoint_index)
        )
        segment_start = points[self.waypoint_index]
        target = points[self.waypoint_index + 1]
        segment_length = hypot(target[0] - segment_start[0], target[1] - segment_start[1])
        remaining = hypot(target[0] - self.position[0], target[1] - self.position[1])
        travelled = max(0.0, min(segment_length, segment_length - remaining))
        return min(1.0, max(0.0, (completed + travelled) / total)) if total else 0.0

    @property
    def score(self) -> int:
        """A deterministic 0–1000 course-progress score, not training fitness."""
        return round(self.progress * 1000)

    def step(self) -> None:
        if self.terminal:
            return

        if self.steps >= self.step_limit:
            self.outcome = Outcome.TIMEOUT
            return

        self._step_once()
        if not self.terminal and self.steps >= self.step_limit:
            self.outcome = Outcome.TIMEOUT

    def _step_once(self) -> None:

        if self.fuel <= 0.0:
            self.outcome = Outcome.OUT_OF_FUEL
            return

        self.steps += 1

        if self.goal_platform_enabled and self.policy is not None:
            # The pad is an objective, never a waypoint steering/snap target.
            action = self.action
            self.heading = action.heading
            end = (self.position[0] + cos(self.heading) * action.speed * FIXED_STEP,
                   self.position[1] + sin(self.heading) * action.speed * FIXED_STEP)
            if not self.course.segment_is_clear(self.position, end, AGENT_RADIUS):
                self.outcome = Outcome.COLLISION
                return
            moved = self._move_with_fuel(end, hypot(end[0] - self.position[0], end[1] - self.position[1]))
            if moved:
                self.position = end
                if hypot(end[0] - self.path[-1][0], end[1] - self.path[-1][1]) >= 3.0:
                    self.path.append(end)
                    self._record_path_state()
            self.peak_goal_overlap = max(self.peak_goal_overlap, self.goal_overlap)
            self.peak_goal_progress = max(self.peak_goal_progress, geodesic_progress(self.map_definition, self.position))
            if moved and hypot(self.position[0] - self.map_definition.waypoints[-1][0], self.position[1] - self.map_definition.waypoints[-1][1]) <= PLATFORM_RADIUS - AGENT_RADIUS:
                self.peak_goal_progress = 1.0
                self.outcome = Outcome.SUCCESS
            return

        if self.scenario is Scenario.TIMEOUT:
            if not self._move_with_fuel(self.position, 0.0):
                return
            if self.steps >= self.step_limit:
                self.outcome = Outcome.TIMEOUT
            return

        if self.waypoint_index >= len(self.waypoints):
            self.outcome = Outcome.SUCCESS
            return

        action = self.action
        target = action.target
        if target is None:
            return
        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        distance = hypot(dx, dy)

        arrival_radius = max(2.0, AGENT_RADIUS * 1.5) if self.policy is not None else 2.0
        if distance <= arrival_radius:
            if not self.course.segment_is_clear(self.position, target, AGENT_RADIUS):
                self.outcome = Outcome.COLLISION
                return
            if not self._move_with_fuel(target, distance):
                return
            self.position = target
            if not self.path or self.path[-1] != target:
                self.path.append(target)
                self._record_path_state()
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.waypoints):
                self.outcome = Outcome.SUCCESS
            return

        self.heading = action.heading
        travel = min(action.speed * FIXED_STEP, distance) if self.policy is None else action.speed * FIXED_STEP
        end = (
            self.position[0] + cos(self.heading) * travel,
            self.position[1] + sin(self.heading) * travel,
        )

        if not self.course.segment_is_clear(self.position, end, AGENT_RADIUS):
            self.outcome = Outcome.COLLISION
            return

        if not self._move_with_fuel(end, hypot(end[0] - self.position[0], end[1] - self.position[1])):
            return
        self.position = end
        if not self.path or hypot(end[0] - self.path[-1][0], end[1] - self.path[-1][1]) >= 3.0:
            self.path.append(end)
            self._record_path_state()

    def _move_with_fuel(self, destination: Vec2, distance: float) -> bool:
        """Apply movement cost and distance-based charging; return whether movement finished."""
        def rate_at(position: Vec2) -> float:
            nearest_gap = min((shape_clearance(position, obstacle) - AGENT_RADIUS for _, obstacle in self.course.obstacles), default=float("inf"))
            if self.fuel_config.recharge_at_walls:
                bounds = self.course.bounds
                wall_gap = min(
                    position[0] - bounds.left,
                    bounds.right - position[0],
                    position[1] - bounds.top,
                    bounds.bottom - position[1],
                ) - AGENT_RADIUS
                nearest_gap = min(nearest_gap, wall_gap)
            if 0.0 < nearest_gap < self.fuel_config.charge_range:
                return MAX_CHARGE_PER_SECOND * self.fuel_config.recharge_multiplier * (1.0 - nearest_gap / self.fuel_config.charge_range)
            return 0.0

        # Average both segment ends so crossing the charging boundary accounts
        # for only the portion of this fixed step spent in range.
        charge_rate = (rate_at(self.position) + rate_at(destination)) / 2.0
        self.charge_rate = charge_rate
        requested_recharge = charge_rate * FIXED_STEP
        movement_cost = distance * self.fuel_config.movement_cost
        detector_cost = len(self.sensor_angles) * self.sensor_config.fuel_per_ray_second * FIXED_STEP
        total_cost = movement_cost + detector_cost
        net_cost = total_cost - requested_recharge
        if net_cost >= self.fuel and net_cost > 0:
            fraction = max(0.0, self.fuel / net_cost)
            consumed = total_cost * fraction
            self.detector_fuel_consumed += detector_cost * fraction
            recharged = requested_recharge * fraction
            self.position = (
                self.position[0] + (destination[0] - self.position[0]) * fraction,
                self.position[1] + (destination[1] - self.position[1]) * fraction,
            )
            self.fuel_consumed += consumed
            self.fuel_recharged += recharged
            self.fuel = max(0.0, self.fuel - consumed + recharged)
            self.outcome = Outcome.OUT_OF_FUEL
            self.path.append(self.position)
            self._record_path_state()
            return False
        self.fuel_consumed += total_cost
        self.detector_fuel_consumed += detector_cost
        accepted_recharge = min(requested_recharge, max(0.0, self.fuel_config.capacity - (self.fuel - total_cost)))
        self.fuel_recharged += accepted_recharge
        self.fuel = min(self.fuel_config.capacity, max(0.0, self.fuel - total_cost + accepted_recharge))
        return True

    def _record_path_state(self) -> None:
        self.path_steps.append(self.steps)
        self.path_headings.append(self.heading)
        self.path_fuel.append(self.fuel)

    def sensors(self) -> tuple[SensorReading, ...]:
        origin = self.position
        base = self.heading
        return tuple(
            SensorReading(
                angle=base + angle,
                result=sensed_ray(self.course, origin, base + angle, self.sensor_config.ray_length,
                                  self.map_definition.waypoints[-1] if self.goal_platform_enabled else None),
            )
            for angle in self.sensor_angles
        )

    def restart(self) -> None:
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()
        self.__init__(
            self.scenario,
            policy=self.policy,
            policy_generation=self.policy_generation,
            policy_seed=self.policy_seed,
            fuel_config=self.fuel_config,
            map_definition=self.map_definition,
            sensor_config=self.sensor_config,
            sensor_angles=self.sensor_angles,
            step_limit=self.step_limit,
            goal_platform_enabled=self.goal_platform_enabled,
        )
