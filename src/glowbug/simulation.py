"""Fixed-step episode simulation for the first Glowbug slice."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import atan2, cos, hypot, isfinite, pi, sin
from typing import Protocol

from .geometry import Circle, Course, RayResult, Rect, Vec2, _ray_shape_distance, shape_clearance
from .maps import MapDefinition, default_map, geodesic_progress
from .goal import GOAL_LABEL, PLATFORM_RADIUS, body_overlap, sensed_ray

ARENA_WIDTH = 900
ARENA_HEIGHT = 650
AGENT_RADIUS = 12.0
SENSOR_RANGE = 155.0
SENSOR_COUNT = 12
MAX_FUEL = 100.0
DEFAULT_START_FUEL = 65.0
FUEL_PER_PIXEL = 0.055
CHARGE_RANGE = 65.0
MAX_CHARGE_PER_SECOND = 9.0
DEFAULT_BASAL_COST_PER_SECOND = 0.8
DEFAULT_SPEED_DRAG_EXPONENT = 2.0
FIXED_STEP = 1.0 / 60.0
MIN_AGENT_SPEED = 15.0
AGENT_SPEED = 210.0
MAX_TURN_RATE = 2.8
EPISODE_LIMIT = 900
TIMEOUT_DEMO_LIMIT = 180
FOOD_LABEL = "food node"


@dataclass(frozen=True)
class FuelConfig:
    start_amount: float = DEFAULT_START_FUEL
    capacity: float = MAX_FUEL
    movement_cost: float = FUEL_PER_PIXEL
    recharge_multiplier: float = 1.0
    charge_range: float = CHARGE_RANGE
    recharge_at_walls: bool = True
    basal_cost_per_second: float = DEFAULT_BASAL_COST_PER_SECOND
    speed_drag_exponent: float = DEFAULT_SPEED_DRAG_EXPONENT

    def __post_init__(self) -> None:
        values = (
            self.start_amount, self.capacity, self.movement_cost,
            self.recharge_multiplier, self.charge_range,
            self.basal_cost_per_second, self.speed_drag_exponent,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Fuel configuration values must be finite")
        if (self.start_amount < 0 or self.capacity <= 0 or self.movement_cost < 0
                or self.recharge_multiplier < 0 or self.basal_cost_per_second < 0
                or self.speed_drag_exponent < 0):
            raise ValueError("Fuel amounts, costs, drag exponent, and recharge multiplier must be nonnegative; capacity must be positive")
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
    fuel_per_ray_second: float = 0.35
    randomize_ray_lengths: bool = False
    ray_length_jitter_pct: float = 25.0

    def __post_init__(self) -> None:
        if not isfinite(self.ray_length) or not 0 < self.ray_length <= 1000:
            raise ValueError("Ray length must be greater than 0 and at most 1000 pixels")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (self.min_rays, self.max_rays)):
            raise ValueError("Detector counts must be whole numbers")
        if not 1 <= self.min_rays <= self.max_rays <= 32:
            raise ValueError("Detector counts must satisfy 1 <= minimum <= maximum <= 32")
        if not isfinite(self.fuel_per_ray_second) or self.fuel_per_ray_second < 0:
            raise ValueError("Detector fuel cost must be finite and nonnegative")
        if not isinstance(self.randomize_ray_lengths, bool):
            raise ValueError("randomize_ray_lengths must be a boolean")
        if isinstance(self.ray_length_jitter_pct, bool) or not isfinite(self.ray_length_jitter_pct) or not 0.0 <= self.ray_length_jitter_pct <= 80.0:
            raise ValueError("ray_length_jitter_pct must be finite and between 0 and 80")

    def ray_length_bounds(self) -> tuple[float, float]:
        """Return (min_len, max_len) in pixels for randomized per-ray lengths."""
        if not self.randomize_ray_lengths or self.ray_length_jitter_pct <= 0.0:
            return (self.ray_length, self.ray_length)
        frac = self.ray_length_jitter_pct / 100.0
        lo = max(12.0, self.ray_length * (1.0 - frac))
        hi = max(lo, self.ray_length * (1.0 + frac))
        return (lo, hi)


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
    obstacle_proximity: float = 0.0
    goal_proximity: float = 0.0
    food_proximity: float = 0.0
    hit_kind: str = "none"


RayReading = SensorReading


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
        start_offset: Vec2 = (0.0, 0.0),
        heading_offset: float = 0.0,
        ray_lengths: tuple[float, ...] | None = None,
    ) -> None:
        if step_limit is not None and (isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1):
            raise ValueError("step_limit must be a positive whole number")
        self.sensor_config = sensor_config if sensor_config is not None else getattr(policy, "sensor_config", SensorConfig())
        default_angles = tuple(index * 2 * pi / SENSOR_COUNT for index in range(SENSOR_COUNT))
        self.sensor_angles = tuple(sensor_angles if sensor_angles is not None else getattr(policy, "ray_angles", default_angles))
        if not self.sensor_angles or len(self.sensor_angles) > 32 or not all(isfinite(angle) for angle in self.sensor_angles):
            raise ValueError("A specimen must have between 1 and 32 finite detector angles")
        raw_lengths = tuple(ray_lengths) if ray_lengths is not None else tuple(getattr(policy, "ray_lengths", ()))
        if raw_lengths:
            if len(raw_lengths) != len(self.sensor_angles) or not all(isfinite(v) and 0.0 < v <= 2000.0 for v in raw_lengths):
                raise ValueError("Per-ray lengths must match detector angle count and be finite positive numbers")
            self.ray_lengths: tuple[float, ...] = tuple(float(v) for v in raw_lengths)
        else:
            self.ray_lengths = ()
        self.fuel_config = fuel_config if fuel_config is not None else FuelConfig()
        self.map_definition = map_definition if map_definition is not None else default_map()
        self.course = self.map_definition.course
        self.scenario = scenario
        self.policy = policy
        self.goal_platform_enabled = (getattr(policy, "goal_platform_enabled", True) if goal_platform_enabled is None else goal_platform_enabled) and scenario is Scenario.SCRIPTED
        self.policy_generation = policy_generation
        self.policy_seed = policy_seed
        self.start_offset: Vec2 = (float(start_offset[0]), float(start_offset[1]))
        self.heading_offset: float = float(heading_offset)
        self.outcome = Outcome.RUNNING
        self.steps = 0
        start_pos = self.map_definition.start
        if scenario is Scenario.SCRIPTED and (self.start_offset[0] != 0.0 or self.start_offset[1] != 0.0):
            cand = (start_pos[0] + self.start_offset[0], start_pos[1] + self.start_offset[1])
            b = self.course.bounds
            if (b.left + AGENT_RADIUS <= cand[0] <= b.right - AGENT_RADIUS
                    and b.top + AGENT_RADIUS <= cand[1] <= b.bottom - AGENT_RADIUS
                    and all(shape_clearance(cand, obs) >= AGENT_RADIUS for _, obs in self.course.obstacles)):
                start_pos = cand
        self.position: Vec2 = start_pos
        self.peak_goal_overlap = self.goal_overlap if self.goal_platform_enabled else 0.0
        self.peak_goal_progress = geodesic_progress(self.map_definition, self.position) if self.map_definition.waypoints else 0.0
        self.heading = self.heading_offset if scenario is Scenario.SCRIPTED else 0.0
        self.current_speed = 0.0
        self.path: list[Vec2] = [self.position]
        self.path_steps: list[int] = [0]
        self.path_headings: list[float] = [self.heading]
        self.fuel = self.fuel_config.start_amount
        self.fuel_consumed = 0.0
        self.detector_fuel_consumed = 0.0
        self.fuel_recharged = 0.0
        self.charge_rate = 0.0
        self.path_fuel: list[float] = [self.fuel]
        self._food_cooldowns: list[int] = [0] * len(self.map_definition.food_nodes)
        self._food_unique_collected: set[int] = set()
        self.food_collected_count = 0
        self.food_unique_count = 0
        self.food_fuel_gained = 0.0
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

        self._last_action = ActionSnapshot("Ready", None, self.heading, 0.0, 0.0)

    @property
    def terminal(self) -> bool:
        return self.outcome is not Outcome.RUNNING

    @property
    def food_active_mask(self) -> tuple[bool, ...]:
        return tuple(cd == 0 for cd in self._food_cooldowns)

    @property
    def food_collected_mask(self) -> tuple[bool, ...]:
        return tuple(cd != 0 for cd in self._food_cooldowns)

    @property
    def action(self) -> ActionSnapshot:
        """Return the cached last action without invoking policy.act() or mutating RNN state."""
        if self.terminal:
            return ActionSnapshot("Episode ended", None, self.heading, 0.0)
        if self.scenario is Scenario.TIMEOUT or self.waypoint_index >= len(self.waypoints):
            return ActionSnapshot("Wait", None, self.heading, 0.0)
        if self.policy is not None:
            return self._last_action
        target = self.waypoints[self.waypoint_index]
        target_heading = atan2(target[1] - self.position[1], target[0] - self.position[0])
        return ActionSnapshot(
            label=f"Move to waypoint {self.waypoint_index + 1}",
            target=target,
            heading=target_heading,
            speed=AGENT_SPEED,
        )

    def _compute_action(self) -> ActionSnapshot:
        """Compute and cache the next step's action (the only place policy.act is invoked)."""
        if self.terminal:
            snap = ActionSnapshot("Episode ended", None, self.heading, 0.0)
            self._last_action = snap
            return snap
        if self.scenario is Scenario.TIMEOUT or self.waypoint_index >= len(self.waypoints):
            snap = ActionSnapshot("Wait", None, self.heading, 0.0)
            self._last_action = snap
            return snap

        target = self.waypoints[self.waypoint_index]
        target_heading = atan2(target[1] - self.position[1], target[0] - self.position[0])
        if self.policy is not None:
            # The route defines success and fitness, but policy movement is driven only by eyesight.
            set_step = getattr(self.policy, "set_step", None)
            if set_step is not None:
                set_step(self.steps + 1)
            fuel_frac = self.fuel / self.fuel_config.capacity if self.fuel_config.capacity > 0 else 0.0
            set_fuel = getattr(self.policy, "set_fuel", None)
            if set_fuel is not None:
                set_fuel(fuel_frac)
            set_prop = getattr(self.policy, "set_proprioception", None)
            if set_prop is not None:
                charge_norm = max(0.0, min(1.0, self.charge_rate / 15.0))
                speed_frac = max(0.0, min(1.0, (self.current_speed - MIN_AGENT_SPEED) / (AGENT_SPEED - MIN_AGENT_SPEED)))
                set_prop(fuel_frac, charge_norm, speed_frac)
            steering, speed = self.policy.act(self.sensors())
            steering = max(-1.0, min(1.0, steering))
            heading = self.heading + steering * MAX_TURN_RATE * FIXED_STEP
            speed = max(0.0, min(AGENT_SPEED, speed))
            snap = ActionSnapshot(
                label=f"Steer {steering:+.2f}",
                target=None if self.goal_platform_enabled else target,
                heading=heading,
                speed=speed,
                steering=steering,
            )
            self._last_action = snap
            return snap

        snap = ActionSnapshot(
            label=f"Move to waypoint {self.waypoint_index + 1}",
            target=target,
            heading=target_heading,
            speed=AGENT_SPEED,
        )
        self._last_action = snap
        return snap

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
        # Tick any respawning food node cooldowns.
        for idx, cd in enumerate(self._food_cooldowns):
            if cd > 0:
                self._food_cooldowns[idx] = cd - 1

        if self.goal_platform_enabled and self.policy is not None:
            # The pad is an objective, never a waypoint steering/snap target.
            action = self._compute_action()
            self.heading = action.heading
            self.current_speed = action.speed
            end = (self.position[0] + cos(self.heading) * action.speed * FIXED_STEP,
                   self.position[1] + sin(self.heading) * action.speed * FIXED_STEP)
            if not self.course.segment_is_clear(self.position, end, AGENT_RADIUS):
                self.outcome = Outcome.COLLISION
                return
            moved = self._move_with_fuel(end, hypot(end[0] - self.position[0], end[1] - self.position[1]))
            if moved:
                self.position = end
                self._collect_food()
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
            self.current_speed = 0.0
            if not self._move_with_fuel(self.position, 0.0):
                return
            if self.steps >= self.step_limit:
                self.outcome = Outcome.TIMEOUT
            return

        if self.waypoint_index >= len(self.waypoints):
            self.outcome = Outcome.SUCCESS
            return

        action = self._compute_action()
        self.current_speed = action.speed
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
            self._collect_food()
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
        self._collect_food()
        if not self.path or hypot(end[0] - self.path[-1][0], end[1] - self.path[-1][1]) >= 3.0:
            self.path.append(end)
            self._record_path_state()

    def _collect_food(self) -> None:
        """Collect any active food/energy nodes overlapped by the agent body."""
        if not self.map_definition.food_nodes:
            return
        px, py = self.position
        for idx, node in enumerate(self.map_definition.food_nodes):
            if self._food_cooldowns[idx] != 0:
                continue
            if hypot(px - node.x, py - node.y) <= AGENT_RADIUS + node.radius:
                gained = min(node.energy, max(0.0, self.fuel_config.capacity - self.fuel))
                self.fuel = min(self.fuel_config.capacity, self.fuel + gained)
                self.fuel_recharged += gained
                self.food_fuel_gained += gained
                self.food_collected_count += 1
                self._food_unique_collected.add(idx)
                self.food_unique_count = len(self._food_unique_collected)
                self._food_cooldowns[idx] = node.respawn_steps if node.respawn_steps > 0 else -1

    def _move_with_fuel(self, destination: Vec2, distance: float) -> bool:
        """Apply speed-drag movement cost, basal/detector drain, and proximity charging."""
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
        speed_ratio = max(0.0, min(1.0, (distance / FIXED_STEP) / AGENT_SPEED)) if distance > 0.0 else 0.0
        if self.fuel_config.speed_drag_exponent == 0.0:
            drag_factor = 1.0
        else:
            drag_factor = 0.55 + 0.85 * (speed_ratio ** self.fuel_config.speed_drag_exponent)
        movement_cost = distance * self.fuel_config.movement_cost * drag_factor
        basal_cost = self.fuel_config.basal_cost_per_second * FIXED_STEP
        if self.ray_lengths:
            base_len = self.sensor_config.ray_length
            ray_cost_units = sum(length / base_len for length in self.ray_lengths)
        else:
            ray_cost_units = float(len(self.sensor_angles))
        detector_cost = ray_cost_units * self.sensor_config.fuel_per_ray_second * FIXED_STEP
        total_cost = movement_cost + detector_cost + basal_cost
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

    @property
    def effective_ray_lengths(self) -> tuple[float, ...]:
        if len(self.ray_lengths) == len(self.sensor_angles):
            return self.ray_lengths
        return (self.sensor_config.ray_length,) * len(self.sensor_angles)

    def sensors(self) -> tuple[SensorReading, ...]:
        origin = self.position
        base = self.heading
        effective_lengths = self.effective_ray_lengths
        goal_center = self.map_definition.waypoints[-1] if (self.goal_platform_enabled and self.map_definition.waypoints) else None
        goal_circle = Circle(*goal_center, PLATFORM_RADIUS) if goal_center is not None else None
        active_foods = tuple(
            Circle(node.x, node.y, node.radius)
            for idx, node in enumerate(self.map_definition.food_nodes)
            if self._food_cooldowns[idx] == 0
        )
        readings: list[SensorReading] = []
        for angle, ray_length in zip(self.sensor_angles, effective_lengths):
            world_angle = base + angle
            direction = (cos(world_angle), sin(world_angle))
            obs_hit = self.course.raycast(origin, world_angle, ray_length)
            obs_dist = obs_hit.distance
            obs_prox = max(0.0, min(1.0, (ray_length - obs_dist) / ray_length)) if obs_dist is not None else 0.0
            limit = obs_dist if obs_dist is not None else ray_length

            goal_dist: float | None = None
            goal_prox = 0.0
            if goal_circle is not None:
                if hypot(origin[0] - goal_circle.cx, origin[1] - goal_circle.cy) <= PLATFORM_RADIUS:
                    gd: float | None = 0.0
                else:
                    gd = _ray_shape_distance(origin, direction, goal_circle)
                if gd is not None and gd <= limit:
                    goal_dist = gd
                    goal_prox = max(0.0, min(1.0, (ray_length - gd) / ray_length))

            food_dist: float | None = None
            food_prox = 0.0
            if active_foods:
                for fc in active_foods:
                    if hypot(origin[0] - fc.cx, origin[1] - fc.cy) <= fc.radius:
                        fd: float | None = 0.0
                    else:
                        fd = _ray_shape_distance(origin, direction, fc)
                    if fd is not None and fd <= limit and (food_dist is None or fd < food_dist):
                        food_dist = fd
                if food_dist is not None:
                    food_prox = max(0.0, min(1.0, (ray_length - food_dist) / ray_length))

            # Nearest visible hit for rendering and backward-compatible RayResult access.
            best_result = obs_hit
            best_dist = obs_dist
            hit_kind = "none" if obs_dist is None else ("boundary" if obs_hit.hit_label == "boundary" else "obstacle")
            if goal_dist is not None and (best_dist is None or goal_dist < best_dist):
                best_dist = goal_dist
                best_result = RayResult(
                    (origin[0] + direction[0] * goal_dist, origin[1] + direction[1] * goal_dist),
                    goal_dist,
                    GOAL_LABEL,
                )
                hit_kind = "goal"
            if food_dist is not None and (best_dist is None or food_dist < best_dist):
                best_dist = food_dist
                best_result = RayResult(
                    (origin[0] + direction[0] * food_dist, origin[1] + direction[1] * food_dist),
                    food_dist,
                    FOOD_LABEL,
                )
                hit_kind = "food"

            readings.append(SensorReading(
                angle=world_angle,
                result=best_result,
                obstacle_proximity=obs_prox,
                goal_proximity=goal_prox,
                food_proximity=food_prox,
                hit_kind=hit_kind,
            ))
        return tuple(readings)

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
            start_offset=self.start_offset,
            heading_offset=self.heading_offset,
            ray_lengths=self.ray_lengths,
        )
