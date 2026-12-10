"""Seeded, bounded evolution and headless episode evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import exp, isfinite, log, pi, radians, sqrt, tanh
from queue import Empty, Queue
import random
from threading import Condition, Event, Thread
from time import perf_counter

from .simulation import (
    AGENT_SPEED, EPISODE_LIMIT, Episode, FuelConfig, MIN_AGENT_SPEED,
    Outcome, SENSOR_RANGE, Scenario, SensorConfig,
)
from .maps import MapDefinition, default_map, validate_map
from .fitness import FITNESS_VERSION, score_episode
from .families import branch_family, founder_family, similar_detectors, specimen_name
from .goal import GOAL_LABEL

ALGORITHM_VERSION = "glowbug-goal-morphology-v3"
DEFAULT_MUTATION_PERCENTAGE = 12.0

BRAIN_TYPES = ("linear", "mlp", "recurrent")
RAY_CHANNELS = 3        # obstacle_proximity, goal_proximity, food_proximity
PROPRIO_INPUTS = 3      # fuel_fraction, charge_rate_norm, speed_fraction


def brain_weight_count(n_rays: int, brain_type: str = "linear") -> int:
    """Return parameter count for v8 split-channel + universal-proprioception brains."""
    if brain_type == "linear":
        # 2 outputs * (1 bias + 3*n ray weights + 3 proprio weights)
        return 6 * n_rays + 8
    if brain_type == "mlp":
        # 8 h_bias + 8*(3*n) ray + 8*3 proprio + 2*(1 + 8) outputs
        return 24 * n_rays + 50
    if brain_type == "recurrent":
        # 6 h_bias + 6*(3*n) ray + 6*3 proprio + 36 recurrent + 2*(1 + 6) outputs
        return 18 * n_rays + 74
    raise ValueError(f"Unsupported brain_type: {brain_type}")


def legacy_brain_weight_count(n_rays: int, brain_type: str = "linear") -> int:
    """Return parameter count for legacy pre-v8 single-channel brains."""
    if brain_type == "linear":
        return 2 * n_rays + 2
    if brain_type == "mlp":
        return 8 * n_rays + 34
    if brain_type == "recurrent":
        return 6 * n_rays + 62
    raise ValueError(f"Unsupported brain_type: {brain_type}")


def is_valid_weight_count(weight_len: int, n_rays: int, brain_type: str = "linear") -> bool:
    return weight_len in (brain_weight_count(n_rays, brain_type), legacy_brain_weight_count(n_rays, brain_type))


@dataclass(frozen=True)
class PolicyGenome:
    weights: tuple[float, ...]
    ray_angles: tuple[float, ...]
    brain_type: str = "linear"
    ray_lengths: tuple[float, ...] = ()

    def __len__(self) -> int:
        return len(self.weights)

    def effective_ray_lengths(self, base_length: float) -> tuple[float, ...]:
        if len(self.ray_lengths) == len(self.ray_angles):
            return self.ray_lengths
        return (float(base_length),) * len(self.ray_angles)

    def ray_sensitivities(self) -> tuple[float, ...]:
        """Return normalized [0.0, 1.0] per-ray sensitivity from L2 norm of outgoing weights."""
        n = len(self.ray_angles)
        if n == 0:
            return ()
        w = self.weights
        is_legacy = len(w) == legacy_brain_weight_count(n, self.brain_type)
        is_v8 = len(w) == brain_weight_count(n, self.brain_type)
        if not is_legacy and not is_v8:
            return (0.0,) * n
        mags: list[float] = []
        if self.brain_type == "linear":
            if is_legacy:
                for r in range(n):
                    mags.append(sqrt(w[1 + r] ** 2 + w[2 + n + r] ** 2))
            else:
                stride = 3 * n + 4
                for r in range(n):
                    t0 = 1 + 3 * r
                    s0 = stride + 1 + 3 * r
                    sq = (
                        w[t0] ** 2 + w[t0 + 1] ** 2 + w[t0 + 2] ** 2
                        + w[s0] ** 2 + w[s0 + 1] ** 2 + w[s0 + 2] ** 2
                    )
                    mags.append(sqrt(sq))
        else:
            h = 8 if self.brain_type == "mlp" else 6
            block = h if is_legacy else (RAY_CHANNELS * h)
            for r in range(n):
                start = h + r * block
                mags.append(sqrt(sum(v * v for v in w[start:start + block])))
        peak = max(mags, default=0.0)
        if peak <= 1e-12:
            return (0.0,) * n
        return tuple(max(0.0, min(1.0, m / peak)) for m in mags)


@dataclass(frozen=True)
class AutoStopConfig:
    """Zero-overhead per-generation goal/stop trigger rules."""

    enabled: bool = False
    stop_on_first_success: bool = False
    target_success_rate: float | None = None
    target_best_fitness: float | None = None
    max_stagnant_generations: int | None = None
    auto_cryofreeze_champion: bool = False

    def active_rules_count(self) -> int:
        if not self.enabled:
            return 0
        count = 0
        if self.stop_on_first_success:
            count += 1
        if self.target_success_rate is not None:
            count += 1
        if self.target_best_fitness is not None:
            count += 1
        if self.max_stagnant_generations is not None:
            count += 1
        return count

    def check(self, summary: GenerationSummary, population_size: int) -> str | None:
        if not self.enabled:
            return None
        if self.stop_on_first_success and summary.success_count > 0:
            return f"First goal reached (Gen {summary.generation}, {summary.success_count} finisher{'s' if summary.success_count != 1 else ''})"
        if self.target_success_rate is not None:
            rate = 100.0 * summary.success_count / max(1, population_size)
            if rate >= self.target_success_rate:
                return f"Success rate {rate:.1f}% reached target {self.target_success_rate:.1f}%"
        if self.target_best_fitness is not None and summary.best_fitness >= self.target_best_fitness:
            return f"Best fitness {summary.best_fitness:.1f} reached target {self.target_best_fitness:.1f}"
        if self.max_stagnant_generations is not None and summary.stagnant_generations >= self.max_stagnant_generations:
            return f"Stagnant for {summary.stagnant_generations} generations (limit {self.max_stagnant_generations})"
        return None


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    population_size: int = 48
    generation_limit: int = 25
    fuel_config: FuelConfig = FuelConfig()
    map_definition: MapDefinition = field(default_factory=default_map)
    kill_percentage: float = 80.0
    sensor_config: SensorConfig = field(default_factory=SensorConfig)
    step_limit: int = EPISODE_LIMIT
    mutation_percentage: float = DEFAULT_MUTATION_PERCENTAGE
    evaluation_backend: str = "cpu"
    protect_top: int = 4
    goal_platform_enabled: bool = True
    brain_type: str = "mlp"
    geodesic_shaping: bool = True
    adaptive_mutation: bool = True
    spawn_jitter_deg: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.goal_platform_enabled, bool):
            raise ValueError("goal_platform_enabled must be boolean")
        if self.brain_type not in BRAIN_TYPES:
            raise ValueError("brain_type must be linear, mlp, or recurrent")
        if not isinstance(self.geodesic_shaping, bool):
            raise ValueError("geodesic_shaping must be boolean")
        if not isinstance(self.adaptive_mutation, bool):
            raise ValueError("adaptive_mutation must be boolean")
        if not isfinite(self.spawn_jitter_deg) or not 0.0 <= self.spawn_jitter_deg <= 180.0:
            raise ValueError("spawn_jitter_deg must be finite and between 0 and 180")
        if self.evaluation_backend not in ("cpu", "gpu"):
            raise ValueError("Evaluation backend must be cpu or gpu")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (self.population_size, self.generation_limit)):
            raise ValueError("Population and generation limit must be positive whole numbers")
        if isinstance(self.step_limit, bool) or not isinstance(self.step_limit, int) or self.step_limit < 1:
            raise ValueError("step_limit must be a positive whole number")
        if not isfinite(self.kill_percentage) or not 0.0 <= self.kill_percentage <= 100.0:
            raise ValueError("kill_percentage must be finite and between 0 and 100")
        if isinstance(self.protect_top, bool) or not isinstance(self.protect_top, int) or self.protect_top < 0:
            raise ValueError("protect_top must be a nonnegative whole number")
        if not isfinite(self.mutation_percentage) or not 0.0 <= self.mutation_percentage <= 100.0:
            raise ValueError("mutation_percentage must be finite and between 0 and 100")


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    generation: int
    candidate: int
    outcome: Outcome
    steps: int
    progress_score: int
    fitness: float
    genome: PolicyGenome
    path: tuple[tuple[float, float], ...]
    path_steps: tuple[int, ...]
    path_headings: tuple[float, ...]
    path_fuel: tuple[float, ...]
    fuel_remaining: float
    fuel_consumed: float
    fuel_recharged: float
    fuel_config: FuelConfig
    map_definition: MapDefinition
    sensor_config: SensorConfig
    detector_fuel_consumed: float
    family_name: str
    codename: str
    parent_codes: tuple[str, ...] = ()
    step_limit: int = EPISODE_LIMIT
    baseline_action_seed: int | None = None
    fitness_version: str = FITNESS_VERSION
    evaluation_backend: str = "cpu"
    action_trace: tuple[tuple[float, float], ...] = ()
    goal_platform_enabled: bool = True
    peak_goal_overlap: float = 0.0
    peak_goal_progress: float = 0.0
    geodesic_shaping: bool = False
    food_collected_count: int = 0
    food_unique_count: int = 0
    food_fuel_gained: float = 0.0
    spawn_jitter_deg: float = 0.0


@dataclass(frozen=True)
class ResultsSummary:
    completed: int
    success_count: int | None
    success_rate: float | None
    best_fitness: float | None
    median_fitness: float | None
    mean_steps_to_goal: float | None
    collision_count: int | None
    out_of_fuel_count: int | None
    timeout_count: int | None


def summarize_results(results) -> ResultsSummary:
    """Aggregate completed episodes; outcome metrics are None when empty."""
    values = tuple(results)
    if not values:
        return ResultsSummary(0, None, None, None, None, None, None, None, None)
    fitnesses = sorted(result.fitness for result in values)
    middle = len(fitnesses) // 2
    median = fitnesses[middle] if len(fitnesses) % 2 else (fitnesses[middle - 1] + fitnesses[middle]) / 2
    successes = sum(result.outcome is Outcome.SUCCESS for result in values)
    return ResultsSummary(
        len(values), successes, successes / len(values), fitnesses[-1], median,
        (sum(r.steps for r in values if r.outcome is Outcome.SUCCESS) / successes) if successes else None,
        sum(r.outcome is Outcome.COLLISION for r in values),
        sum(r.outcome is Outcome.OUT_OF_FUEL for r in values),
        sum(r.outcome is Outcome.TIMEOUT for r in values),
    )


class RandomMovementPolicy:
    """Uniform random steering and speed, replayable from an independent seed."""

    def __init__(
        self,
        seed: int,
        ray_angles: tuple[float, ...] | None = None,
        ray_lengths: tuple[float, ...] = (),
    ) -> None:
        self.seed = seed
        self.ray_angles = ray_angles if ray_angles is not None else tuple(index * 2 * pi / 12 for index in range(12))
        self.ray_lengths = tuple(ray_lengths)
        self._step = 0

    def set_step(self, step: int) -> None:
        self._step = step

    def act(self, readings) -> tuple[float, float]:
        rng = random.Random((self.seed + self._step) & ((1 << 64) - 1))
        return rng.uniform(-1.0, 1.0), rng.uniform(MIN_AGENT_SPEED, AGENT_SPEED)

    def reset(self) -> None:
        self._step = 0


def policy_for_result(result: EpisodeResult):
    """Create a policy reproducing the recorded episode, including random actions."""
    if result.action_trace:
        policy = RecordedPolicy(
            result.action_trace, result.genome.ray_angles, result.sensor_config, result.genome.ray_lengths
        )
    elif result.baseline_action_seed is not None:
        policy = RandomMovementPolicy(
            result.baseline_action_seed, result.genome.ray_angles, result.genome.ray_lengths
        )
    else:
        policy = ReactivePolicy(result.genome, result.sensor_config)
    policy.goal_platform_enabled = result.goal_platform_enabled
    return policy


class RecordedPolicy:
    """Replay evaluated GPU actions through the authoritative CPU dynamics."""

    def __init__(self, actions, ray_angles, sensor_config, ray_lengths: tuple[float, ...] = ()):
        self.actions = actions
        self.ray_angles = ray_angles
        self.ray_lengths = tuple(ray_lengths)
        self.sensor_config = sensor_config
        self._step = 0

    def set_step(self, step):
        self._step = step

    def act(self, readings):
        # Episode increments steps before requesting its action and passes steps+1.
        index = max(0, self._step - 2)
        if index >= len(self.actions):
            raise ValueError("Recorded action trace ended before the episode")
        return self.actions[index]

    def reset(self):
        self._step = 0


@dataclass(frozen=True)
class GenerationSummary:
    generation: int
    best_fitness: float
    median_fitness: float
    success_count: int
    collision_count: int
    out_of_fuel_count: int
    timeout_count: int
    mean_fuel_consumed: float
    mean_fuel_recharged: float
    mean_fuel_remaining: float
    best_episode: EpisodeResult
    survivor_candidates: tuple[int, ...] = ()
    kill_percentage: float = 95.0
    mean_ray_count: float = 0.0
    mean_detector_fuel_consumed: float = 0.0
    protected_candidates: tuple[int, ...] = ()
    protect_top: int = 0
    best_goal_progress: float = 0.0
    median_goal_progress: float = 0.0
    progress_buckets: tuple[int, int, int, int] = (0, 0, 0, 0)
    stagnant_generations: int = 0
    effective_mutation: float = 0.0
    active_families: int = 0
    generation_seconds: float = 0.0
    mean_food_collected: float = 0.0
    mean_food_fuel_gained: float = 0.0


class ReactivePolicy:
    """Steering/speed policy (linear, MLP, or recurrent) driven by split ray channels & proprioception."""

    def __init__(self, genome: PolicyGenome | tuple[float, ...], sensor_config: SensorConfig | None = None) -> None:
        # Accept a fixed 12-ray weight tuple for callers constructing policies directly.
        if not isinstance(genome, PolicyGenome):
            n = 12
            if not is_valid_weight_count(len(genome), n, "linear"):
                raise ValueError(f"Expected {brain_weight_count(n, 'linear')} or {legacy_brain_weight_count(n, 'linear')} policy values, got {len(genome)}")
            genome = PolicyGenome(tuple(genome), tuple(i * 2 * pi / n for i in range(n)))
        n = len(genome.ray_angles)
        expected = brain_weight_count(n, genome.brain_type)
        legacy_expected = legacy_brain_weight_count(n, genome.brain_type)
        if len(genome.weights) == expected:
            self._legacy = False
        elif len(genome.weights) == legacy_expected:
            self._legacy = True
        else:
            raise ValueError(f"Policy weights must contain {expected} (or legacy {legacy_expected}) values for {genome.brain_type} with {n} rays")
        self.genome = genome
        self.ray_angles = genome.ray_angles
        self.ray_lengths = genome.ray_lengths
        self.brain_type = genome.brain_type
        self.sensor_config = sensor_config if sensor_config is not None else SensorConfig()
        self._fuel_fraction = 1.0
        self._charge_rate_norm = 0.0
        self._speed_fraction = 0.5
        self._hidden = [0.0] * 6

    def reset(self) -> None:
        self._fuel_fraction = 1.0
        self._charge_rate_norm = 0.0
        self._speed_fraction = 0.5
        self._hidden = [0.0] * 6

    def set_fuel(self, fraction: float) -> None:
        self._fuel_fraction = float(fraction)

    def set_proprioception(self, fuel_frac: float, charge_rate_norm: float, speed_frac: float) -> None:
        self._fuel_fraction = float(fuel_frac)
        self._charge_rate_norm = float(charge_rate_norm)
        self._speed_fraction = float(speed_frac)

    def _extract_channels(self, readings) -> tuple[list[float], list[float], list[float]]:
        eff_lengths = self.genome.effective_ray_lengths(self.sensor_config.ray_length)
        obs_vals: list[float] = []
        goal_vals: list[float] = []
        food_vals: list[float] = []
        for idx, reading in enumerate(readings):
            ray_len = eff_lengths[idx] if idx < len(eff_lengths) else self.sensor_config.ray_length
            if hasattr(reading, "obstacle_proximity") and (
                reading.obstacle_proximity != 0.0 or reading.goal_proximity != 0.0
                or reading.food_proximity != 0.0 or getattr(reading, "hit_kind", "none") != "none"
            ):
                obs_vals.append(float(reading.obstacle_proximity))
                goal_vals.append(float(reading.goal_proximity))
                food_vals.append(float(reading.food_proximity))
            elif reading.result.distance is not None:
                prox = max(0.0, min(1.0, (ray_len - reading.result.distance) / ray_len))
                if reading.result.hit_label == GOAL_LABEL:
                    obs_vals.append(0.0)
                    goal_vals.append(prox)
                    food_vals.append(0.0)
                else:
                    obs_vals.append(prox)
                    goal_vals.append(0.0)
                    food_vals.append(0.0)
            else:
                obs_vals.append(0.0)
                goal_vals.append(0.0)
                food_vals.append(0.0)
        return obs_vals, goal_vals, food_vals

    def _forward(
        self, readings, fuel_frac: float, charge_rate_norm: float, speed_frac: float, *, commit_hidden: bool
    ) -> tuple[float, float, list[float], list[float], list[float], list[float]]:
        n = len(self.ray_angles)
        w = self.genome.weights
        obs_vals, goal_vals, food_vals = self._extract_channels(readings)

        if self._legacy:
            eff_lengths = self.genome.effective_ray_lengths(self.sensor_config.ray_length)
            proximity = [
                (-1.0 if reading.result.hit_label == GOAL_LABEL else 1.0) * max(0.0, min(1.0, (ray_len - reading.result.distance) / ray_len))
                if reading.result.distance is not None else 0.0
                for reading, ray_len in zip(readings, eff_lengths)
            ]
            hidden_out: list[float] = []
            if self.brain_type == "linear":
                turn_signal = w[0] + sum(weight * value for weight, value in zip(w[1:1 + n], proximity))
                speed_signal = w[1 + n] + sum(weight * value for weight, value in zip(w[2 + n:2 + 2 * n], proximity))
            elif self.brain_type == "mlp":
                h = list(w[:8])
                for r, val in enumerate(proximity):
                    base = 8 + r * 8
                    for k in range(8):
                        h[k] += w[base + k] * val
                wf = 8 + n * 8
                out = wf + 8
                turn_signal = w[out]
                speed_signal = w[out + 9]
                hidden_out = [0.0] * 8
                for k in range(8):
                    hv = tanh(h[k] + w[wf + k] * fuel_frac)
                    hidden_out[k] = hv
                    turn_signal += w[out + 1 + k] * hv
                    speed_signal += w[out + 10 + k] * hv
            else:
                h = list(w[:6])
                for r, val in enumerate(proximity):
                    base = 6 + r * 6
                    for k in range(6):
                        h[k] += w[base + k] * val
                wf = 6 + n * 6
                wrec = wf + 6
                out = wrec + 36
                prev = self._hidden
                h_new = [0.0] * 6
                turn_signal = w[out]
                speed_signal = w[out + 7]
                for k in range(6):
                    acc = h[k] + w[wf + k] * fuel_frac
                    row = wrec + k * 6
                    for j in range(6):
                        acc += w[row + j] * prev[j]
                    hv = tanh(acc)
                    h_new[k] = hv
                    turn_signal += w[out + 1 + k] * hv
                    speed_signal += w[out + 8 + k] * hv
                if commit_hidden:
                    self._hidden = h_new
                hidden_out = h_new
            steering = tanh(turn_signal)
            speed_signal = max(-8.0, min(8.0, speed_signal))
            speed = 60.0 + 150.0 / (1.0 + exp(-speed_signal))
            return steering, speed, hidden_out, obs_vals, goal_vals, food_vals

        # v8 split-channel (obs, goal, food per ray) + universal proprioception (fuel, charge_rate, speed)
        prop = (fuel_frac, charge_rate_norm, speed_frac)
        hidden_out = []
        if self.brain_type == "linear":
            stride = 3 * n + 4
            turn_signal = w[0]
            speed_signal = w[stride]
            for r in range(n):
                o, g, f = obs_vals[r], goal_vals[r], food_vals[r]
                ti = 1 + r * 3
                si = stride + 1 + r * 3
                turn_signal += w[ti] * o + w[ti + 1] * g + w[ti + 2] * f
                speed_signal += w[si] * o + w[si + 1] * g + w[si + 2] * f
            tp = 1 + 3 * n
            sp = stride + 1 + 3 * n
            turn_signal += w[tp] * prop[0] + w[tp + 1] * prop[1] + w[tp + 2] * prop[2]
            speed_signal += w[sp] * prop[0] + w[sp + 1] * prop[1] + w[sp + 2] * prop[2]
        elif self.brain_type == "mlp":
            h = list(w[:8])
            for r in range(n):
                o, g, f = obs_vals[r], goal_vals[r], food_vals[r]
                b0 = 8 + (r * 3) * 8
                b1 = b0 + 8
                b2 = b1 + 8
                for k in range(8):
                    h[k] += w[b0 + k] * o + w[b1 + k] * g + w[b2 + k] * f
            wp = 8 + 24 * n
            out = wp + 24
            turn_signal = w[out]
            speed_signal = w[out + 9]
            hidden_out = [0.0] * 8
            for k in range(8):
                acc = h[k] + w[wp + k] * prop[0] + w[wp + 8 + k] * prop[1] + w[wp + 16 + k] * prop[2]
                hv = tanh(acc)
                hidden_out[k] = hv
                turn_signal += w[out + 1 + k] * hv
                speed_signal += w[out + 10 + k] * hv
        else:
            h = list(w[:6])
            for r in range(n):
                o, g, f = obs_vals[r], goal_vals[r], food_vals[r]
                b0 = 6 + (r * 3) * 6
                b1 = b0 + 6
                b2 = b1 + 6
                for k in range(6):
                    h[k] += w[b0 + k] * o + w[b1 + k] * g + w[b2 + k] * f
            wp = 6 + 18 * n
            wrec = wp + 18
            out = wrec + 36
            prev = self._hidden
            h_new = [0.0] * 6
            turn_signal = w[out]
            speed_signal = w[out + 7]
            for k in range(6):
                acc = h[k] + w[wp + k] * prop[0] + w[wp + 6 + k] * prop[1] + w[wp + 12 + k] * prop[2]
                row = wrec + k * 6
                for j in range(6):
                    acc += w[row + j] * prev[j]
                hv = tanh(acc)
                h_new[k] = hv
                turn_signal += w[out + 1 + k] * hv
                speed_signal += w[out + 8 + k] * hv
            if commit_hidden:
                self._hidden = h_new
            hidden_out = h_new

        steering = tanh(turn_signal)
        speed_signal = max(-8.0, min(8.0, speed_signal))
        speed = MIN_AGENT_SPEED + (AGENT_SPEED - MIN_AGENT_SPEED) / (1.0 + exp(-speed_signal))
        return steering, speed, hidden_out, obs_vals, goal_vals, food_vals

    def inspect_activations(
        self,
        readings,
        fuel_frac: float | None = None,
        charge_rate_norm: float | None = None,
        speed_frac: float | None = None,
    ) -> dict[str, object]:
        """Read-only forward pass for SpecimenInspector; never mutates recurrent state."""
        ff = self._fuel_fraction if fuel_frac is None else float(fuel_frac)
        cf = self._charge_rate_norm if charge_rate_norm is None else float(charge_rate_norm)
        sf = self._speed_fraction if speed_frac is None else float(speed_frac)
        steering, speed, hidden, obs_vals, goal_vals, food_vals = self._forward(
            readings, ff, cf, sf, commit_hidden=False
        )
        return {
            "brain_type": self.brain_type,
            "legacy": self._legacy,
            "ray_obs": tuple(obs_vals),
            "ray_goal": tuple(goal_vals),
            "ray_food": tuple(food_vals),
            "proprioception": (ff, cf, sf),
            "hidden": tuple(hidden),
            "prev_hidden": tuple(self._hidden) if self.brain_type == "recurrent" else (),
            "steering": steering,
            "speed": speed,
        }

    def act(self, readings) -> tuple[float, float]:
        steering, speed, _, _, _, _ = self._forward(
            readings, self._fuel_fraction, self._charge_rate_norm, self._speed_fraction, commit_hidden=True
        )
        return steering, speed


def _run_episode(config: TrainingConfig, policy, stop_event: Event | None = None,
                 heading_offset: float = 0.0, start_offset: tuple[float, float] = (0.0, 0.0)) -> Episode | None:
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset()
    episode = Episode(
        Scenario.SCRIPTED, policy=policy, fuel_config=config.fuel_config,
        map_definition=config.map_definition, sensor_config=config.sensor_config,
        step_limit=config.step_limit, goal_platform_enabled=config.goal_platform_enabled,
        start_offset=start_offset, heading_offset=heading_offset,
    )
    while not episode.terminal and episode.steps < episode.step_limit:
        if stop_event is not None and stop_event.is_set():
            return None
        episode.step()
    if not episode.terminal:
        episode.outcome = Outcome.TIMEOUT
    return episode


def evaluate_policy(config: TrainingConfig, policy, genome: PolicyGenome, generation: int,
                    candidate: int, family_name: str, codename: str,
                    parent_codes: tuple[str, ...] = (), stop_event: Event | None = None,
                    baseline_action_seed: int | None = None) -> EpisodeResult | None:
    """Run one policy through the shared simulator and fitness path (with optional multi-trial jitter)."""
    jitter_deg = float(getattr(config, "spawn_jitter_deg", 0.0))
    central = _run_episode(config, policy, stop_event=stop_event, heading_offset=0.0)
    if central is None:
        return None
    if jitter_deg <= 0.0:
        return result_from_episode(config, central, genome, generation, candidate,
                                   family_name, codename, parent_codes, baseline_action_seed)
    geodesic_shaping = bool(getattr(config, "geodesic_shaping", False))
    jitter_rad = radians(jitter_deg)
    f0 = score_episode(central, version=FITNESS_VERSION, geodesic_shaping=geodesic_shaping)
    trial_pos = _run_episode(config, policy, stop_event=stop_event, heading_offset=jitter_rad)
    if trial_pos is None:
        return None
    trial_neg = _run_episode(config, policy, stop_event=stop_event, heading_offset=-jitter_rad)
    if trial_neg is None:
        return None
    f_pos = score_episode(trial_pos, version=FITNESS_VERSION, geodesic_shaping=geodesic_shaping)
    f_neg = score_episode(trial_neg, version=FITNESS_VERSION, geodesic_shaping=geodesic_shaping)
    mean_f = (f0 + f_pos + f_neg) / 3.0
    min_f = min(f0, f_pos, f_neg)
    combined_fitness = 0.7 * mean_f + 0.3 * min_f
    return result_from_episode(
        config, central, genome, generation, candidate,
        family_name, codename, parent_codes, baseline_action_seed,
        fitness_override=combined_fitness,
    )


def result_from_episode(config, episode, genome, generation, candidate, family_name,
                        codename, parent_codes=(), baseline_action_seed=None,
                        evaluation_backend="cpu", action_trace=(), fitness_version=FITNESS_VERSION,
                        fitness_override: float | None = None):
    """Freeze an evaluated episode using the same versioned scoring for every backend."""
    geodesic_shaping = bool(getattr(config, "geodesic_shaping", False))
    fitness = float(fitness_override) if fitness_override is not None else score_episode(
        episode, version=fitness_version, geodesic_shaping=geodesic_shaping
    )
    peak_progress = 1.0 if episode.outcome is Outcome.SUCCESS else float(getattr(episode, "peak_goal_progress", 0.0))
    return EpisodeResult(config.seed, generation, candidate, episode.outcome, episode.steps,
                         episode.score, fitness, genome, tuple(episode.path),
                         tuple(episode.path_steps), tuple(episode.path_headings),
                         tuple(episode.path_fuel), episode.fuel, episode.fuel_consumed,
                         episode.fuel_recharged, episode.fuel_config, episode.map_definition,
                         config.sensor_config, episode.detector_fuel_consumed, family_name,
                         codename, parent_codes, episode.step_limit, baseline_action_seed,
                         fitness_version, evaluation_backend, tuple(action_trace), episode.goal_platform_enabled,
                         episode.peak_goal_overlap if episode.goal_platform_enabled else 0.0,
                         peak_progress, geodesic_shaping,
                         int(getattr(episode, "food_collected_count", 0)),
                         int(getattr(episode, "food_unique_count", 0)),
                         float(getattr(episode, "food_fuel_gained", 0.0)),
                         float(getattr(config, "spawn_jitter_deg", 0.0)))


def baseline_seed(seed: int) -> int:
    """Return a deterministic seed in a stream independent from evolution."""
    return (seed ^ 0xB45311E) & ((1 << 64) - 1)


class TrainingRun:
    """Runs evaluations on a worker thread and publishes immutable progress events."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self._events: Queue[tuple[str, object]] = Queue()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._budget_condition = Condition()
        self.god_mode = False
        self._manual_steps = 0
        self._automatic = True
        self._purged: set[tuple[int, int]] = set()
        self._forced_parents: set[tuple[int, int]] = set()
        self._population_lock = self._budget_condition
        self._population_generation = 1
        self._population: list[PolicyGenome] = []
        self._families: list[str] = []
        self._parents: list[tuple[str, ...]] = []
        self._codenames: list[str] = []
        self._initial_generation: tuple[int, tuple[object, ...]] | None = None
        self._cryo_lineup: tuple[tuple[object, ...], str] | None = None
        self._auto_stop: AutoStopConfig = AutoStopConfig()
        self._goal_triggered_pause = False
        self._goal_trigger_armed = True
        self._at_selection_gate = False
        self._at_generation_gate = False
        self._budget_done = False
        self._generation_results = []
        self._default_survivors = ()
        self._dirty_candidates = set()

    @property
    def can_edit_current_generation(self) -> bool:
        return self.god_mode and self._paused_for_generation

    def current_population_snapshot(self):
        from .generation_io import GenerationSpecimen
        with self._population_lock:
            return self._population_generation, tuple(
                GenerationSpecimen(i, genome, self._families[i - 1], self._codenames[i - 1],
                                   self._parents[i - 1])
                for i, genome in enumerate(self._population, 1)
            )

    def install_generation(self, generation: int, specimens) -> None:
        if self.running:
            raise RuntimeError("Install a generation before starting its run")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("Generation must be a positive whole number")
        items = tuple(specimens)
        if len(items) != self.config.population_size or any(item.candidate != i for i, item in enumerate(items, 1)):
            raise ValueError("Installed generation must match the configured population slots")
        self._initial_generation = (generation, items)

    def install_cryo_lineup(self, specimens, fill_mode: str = "exact_plus_random") -> None:
        """Seed Generation 1 with cryofrozen specimens before starting a new run."""
        if self.running:
            raise RuntimeError("Stage a Cryo Lineup before starting the run")
        if fill_mode not in ("exact_plus_random", "clones_mutated"):
            raise ValueError("fill_mode must be 'exact_plus_random' or 'clones_mutated'")
        items = tuple(specimens)
        if not items:
            self._cryo_lineup = None
            return
        self._cryo_lineup = (items, fill_mode)

    @property
    def auto_stop(self) -> AutoStopConfig:
        return self._auto_stop

    def set_auto_stop(self, config: AutoStopConfig) -> None:
        with self._budget_condition:
            self._auto_stop = config
            if config.enabled:
                self._goal_trigger_armed = True

    def resume_from_goal_trigger(self) -> None:
        """Resume a run paused by an auto-stop goal trigger without adding budget."""
        with self._budget_condition:
            if not self._goal_triggered_pause or not self.running:
                return
            self._goal_triggered_pause = False
            self._goal_trigger_armed = False
            self._budget_condition.notify_all()

    def replace_current_specimen(self, candidate: int, specimen) -> None:
        with self._population_lock:
            if not self.can_edit_current_generation:
                raise RuntimeError("Pause God mode before evaluating this generation to replace specimens")
            if isinstance(candidate, bool) or not isinstance(candidate, int) or not 1 <= candidate <= len(self._population):
                raise ValueError("Candidate is outside the current population")
            self._population[candidate - 1] = specimen.genome
            self._families[candidate - 1] = specimen.family_name
            self._parents[candidate - 1] = tuple(specimen.parent_codes)
            self._codenames[candidate - 1] = specimen.codename
            self._events.put(("population_edited", self._population_generation))
            self._population_lock.notify_all()

    def can_edit_specimen(self, generation: int) -> bool:
        with self._budget_condition:
            return (self.god_mode and generation == self._population_generation
                    and (self._at_generation_gate or self._at_selection_gate))

    def edit_specimen(self, generation: int, candidate: int, genome: PolicyGenome) -> None:
        """Reevaluate an edited parent on the worker before it can breed."""
        from .generation_io import _genome
        with self._budget_condition:
            if not self.can_edit_specimen(generation):
                raise ValueError("Pause God mode at the current generation to edit its specimens")
            if isinstance(candidate, bool) or not isinstance(candidate, int) or not 1 <= candidate <= len(self._population):
                raise ValueError("Candidate is outside the current population")
            _genome(genome, self.config)
            self._population[candidate - 1] = genome
            if self._at_selection_gate:
                self._dirty_candidates.add(candidate)
            else:
                self._events.put(("population_edited", generation))
            self._budget_condition.notify_all()

    @property
    def _paused_for_generation(self):
        return getattr(self, "_at_generation_gate", False)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            raise RuntimeError("This training run is already active")
        self._thread = Thread(target=self._run, name="glowbug-training", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._budget_condition:
            self._budget_condition.notify_all()

    def extend_generation_budget(self, amount: int) -> int:
        """Add generations to the active run without restarting its random streams."""
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 1:
            raise ValueError("Generation extension must be a positive whole number")
        with self._budget_condition:
            if (not self._budget_done and not self._goal_triggered_pause) or not self.running:
                raise ValueError("Finish the current generation budget before extending it")
            if self._budget_done:
                self.config = replace(self.config, generation_limit=self.config.generation_limit + amount)
            self._goal_triggered_pause = False
            self._goal_trigger_armed = False
            self._budget_condition.notify_all()
            return self.config.generation_limit

    @property
    def can_change_map(self) -> bool:
        with self._budget_condition:
            return (self.running and not self._stop_event.is_set()
                    and not self._dirty_candidates
                    and (self._at_selection_gate or self._at_generation_gate)
                    and ((self._budget_done and self._population_generation >= self.config.generation_limit)
                         or (self.god_mode and not self._automatic and self._manual_steps <= 0)))

    def change_map(self, definition: MapDefinition) -> None:
        """Change the next evaluation's map while the worker is waiting."""
        validate_map(definition)
        with self._budget_condition:
            if not self.can_change_map:
                raise ValueError("Wait for the generation budget to finish or pause generations in God mode before applying a map")
            self.config = replace(self.config, map_definition=definition)

    def update_live_config(
        self,
        *,
        kill_percentage: float | None = None,
        protect_top: int | None = None,
        mutation_percentage: float | None = None,
        adaptive_mutation: bool | None = None,
    ) -> TrainingConfig:
        """Safely update next-generation selection/mutation settings while running."""
        changes: dict[str, object] = {}
        if kill_percentage is not None:
            changes["kill_percentage"] = float(kill_percentage)
        if protect_top is not None:
            changes["protect_top"] = int(protect_top)
        if mutation_percentage is not None:
            changes["mutation_percentage"] = float(mutation_percentage)
        if adaptive_mutation is not None:
            changes["adaptive_mutation"] = bool(adaptive_mutation)
        with self._budget_condition:
            if changes:
                self.config = replace(self.config, **changes)
            return self.config

    def set_god_mode(self, enabled: bool) -> None:
        with self._budget_condition:
            self.god_mode = bool(enabled)
            self._automatic = not self.god_mode
            self._manual_steps = 0
            if not self.god_mode:
                self._budget_condition.notify_all()

    def start_generations(self) -> None:
        """Resume automatic generation advance while god mode is enabled."""
        with self._budget_condition:
            self._automatic = True
            self._budget_condition.notify_all()

    def stop_generations(self) -> None:
        """Pause after the current generation finishes."""
        with self._budget_condition:
            self._automatic = False
            self._manual_steps = 0

    def step_generation(self) -> None:
        with self._budget_condition:
            self._automatic = False
            self._manual_steps = 1
            self._budget_condition.notify_all()

    def purge_specimen(self, generation: int, candidate: int) -> None:
        with self._budget_condition:
            self._check_override(generation, candidate)
            if len({c for g, c in self._purged if g == generation} | {candidate}) >= len(self._population):
                raise ValueError("Keep at least one specimen available as a parent")
            self._purged.add((int(generation), int(candidate)))
            self._forced_parents.discard((generation, candidate))
            self._publish_selection()

    def purge_family(self, generation: int, family_name: str) -> None:
        """Exclude every member of a family from this generation's parent pool."""
        generation = int(generation)
        family_name = str(family_name)
        with self._budget_condition:
            self._check_override(generation)
            candidates = {candidate for candidate, family in enumerate(self._families, 1) if family == family_name}
            if not candidates:
                raise ValueError("Family is absent from the current generation")
            if len(candidates | {c for g, c in self._purged if g == generation}) >= len(self._population):
                raise ValueError("Keep at least one other family available as a parent")
            self._purged.update((generation, candidate) for candidate in candidates)
            self._forced_parents.difference_update((generation, candidate) for candidate in candidates)
            self._publish_selection()

    def force_parent(self, generation: int, candidate: int) -> None:
        with self._budget_condition:
            self._check_override(generation, candidate)
            self._forced_parents.add((int(generation), int(candidate)))
            self._purged.discard((generation, candidate))
            self._publish_selection()

    def _check_override(self, generation, candidate=None):
        if not self.god_mode or generation != self._population_generation:
            raise ValueError("Enable God mode and choose a specimen in the current generation")
        if self._generation_results and not self._at_selection_gate:
            raise ValueError("Parent selection is being committed; wait for the next generation")
        if candidate is not None and (isinstance(candidate, bool) or not isinstance(candidate, int)
                                      or not 1 <= candidate <= len(self._population)):
            raise ValueError("Candidate is outside the current population")

    def _publish_selection(self):
        if self._generation_results:
            survivors = self._apply_manual_selection(self._generation_results, self._default_survivors, self._population_generation)
            summary = self._summarize(
                self._population_generation, self._generation_results, self.config.kill_percentage,
                self.config.protect_top, survivors)
            summary = replace(summary, protected_candidates=tuple(c for c in summary.protected_candidates if c in survivors))
            self._events.put(("generation_selection", summary))

    def drain_events(self) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        while True:
            try: events.append(self._events.get_nowait())
            except Empty: return events

    def _run(self) -> None:
        try: self._run_training()
        except Exception as error: self._events.put(("error", f"{type(error).__name__}: {error}"))

    def _run_training(self) -> None:
        population_rng = random.Random(self.config.seed)
        variation_rng = random.Random(self.config.seed + 1_592_645_503)
        purge_rng = random.Random(_purge_seed(self.config.seed))
        name_rng = random.Random(self.config.seed ^ 0x5EEDC0DE)
        if self._initial_generation is not None:
            generation, saved = self._initial_generation
            population = [item.genome for item in saved]
            family = [item.family_name for item in saved]
            parents = [tuple(item.parent_codes) for item in saved]
            codenames = [item.codename for item in saved]
            used_families: set[str] = set(family)
        elif self._cryo_lineup is not None:
            thawed_items, fill_mode = self._cryo_lineup
            pop_size = self.config.population_size
            selected = thawed_items[:pop_size]
            population = [item.genome for item in selected]
            family = [item.family_name for item in selected]
            parents = [tuple(item.parent_codes) for item in selected]
            used_families = set(family)
            generation = 1
            if fill_mode == "clones_mutated" and selected:
                mut_pct = max(8.0, self.config.mutation_percentage)
                idx = 0
                while len(population) < pop_size:
                    base = selected[idx % len(selected)]
                    idx += 1
                    child = _crossbreed(
                        base.genome,
                        base.genome,
                        variation_rng,
                        self.config.sensor_config,
                        mut_pct,
                        same_family=True,
                    )
                    population.append(child)
                    family.append(base.family_name)
                    parents.append((base.codename,))
            else:
                slot_idx = len(population) + 1
                while len(population) < pop_size:
                    population.append(self._new_genome(population_rng, self.config.sensor_config, self.config.brain_type))
                    fam = founder_family(slot_idx, name_rng, used=used_families)
                    used_families.add(fam)
                    family.append(fam)
                    parents.append(())
                    slot_idx += 1
            codenames = [specimen_name(family[i], generation, i + 1, parents[i]) for i in range(len(population))]
        else:
            population = [self._new_genome(population_rng, self.config.sensor_config, self.config.brain_type)
                          for _ in range(self.config.population_size)]
            used_families = set()
            family: list[str] = []
            for index in range(1, len(population) + 1):
                fam = founder_family(index, name_rng, used=used_families)
                used_families.add(fam)
                family.append(fam)
            parents = [() for _ in population]
            generation = 1
            codenames = [specimen_name(family[i], generation, i + 1, parents[i]) for i in range(len(population))]
        family_anchors = dict(zip(family, (genome.ray_angles for genome in population)))
        with self._population_lock:
            self._publish_population(generation, population, family, parents, codenames)
        episodes_completed = 0
        generations_completed = generation - 1
        best_ever_fitness = float("-inf")
        stagnant_generations = 0
        self._events.put(("started", self.config))
        self._configure_backend()
        first_generation = True
        evaluated_map = self.config.map_definition
        while not self._stop_event.is_set():
            gen_t0 = perf_counter()
            with self._budget_condition:
                while first_generation and self.god_mode and not self._automatic and self._manual_steps <= 0 and not self._stop_event.is_set():
                    self._at_generation_gate = True
                    self._events.put(("generation_ready", generation))
                    self._budget_condition.wait()
                self._at_generation_gate = False
                if self._manual_steps > 0:
                    self._manual_steps -= 1
                first_generation = False
                if self._stop_event.is_set():
                    break
                population = list(self._population)
                family = list(self._families)
                parents = list(self._parents)
                codenames = list(self._codenames)
            if self.config.map_definition != evaluated_map:
                evaluated_map = self.config.map_definition
                best_ever_fitness = float("-inf")
                stagnant_generations = 0
            def completed(result):
                nonlocal episodes_completed
                episodes_completed += 1
                self._events.put(("episode", (result, episodes_completed)))
            def completed_batch(batch):
                nonlocal episodes_completed
                if not batch:
                    return
                episodes_completed += len(batch)
                self._events.put(("episodes_batch", (batch, episodes_completed)))
            generation_results = self._evaluate_generation(
                population, generation, family, parents, completed, codenames, on_batch=completed_batch,
            )
            if len(generation_results) != self.config.population_size: break
            selection_state = purge_rng.getstate()
            survivors = select_survivors(generation_results, self.config.kill_percentage, self.config.protect_top, purge_rng)
            self._default_survivors = survivors
            self._generation_results = generation_results
            gen_best = max(r.fitness for r in generation_results)
            if gen_best > best_ever_fitness + 0.5:
                best_ever_fitness = gen_best
                stagnant_generations = 0
            else:
                stagnant_generations += 1
            success_rate = sum(r.outcome is Outcome.SUCCESS for r in generation_results) / len(generation_results)
            base_mut = self.config.mutation_percentage
            if self.config.adaptive_mutation:
                if success_rate >= 0.15:
                    effective_mutation = max(5.0, base_mut * 0.65)
                elif stagnant_generations >= 5:
                    effective_mutation = min(65.0, base_mut * (1.0 + 0.25 * (stagnant_generations - 4)))
                else:
                    effective_mutation = base_mut
            else:
                effective_mutation = base_mut
            gen_seconds = max(1e-6, perf_counter() - gen_t0)
            summary = self._summarize(
                generation, generation_results, self.config.kill_percentage,
                self.config.protect_top, survivors,
                stagnant_generations=stagnant_generations,
                effective_mutation=effective_mutation,
                generation_seconds=gen_seconds,
            )
            generations_completed += 1; self._events.put(("generation", summary))
            if self._goal_trigger_armed:
                trigger_reason = self._auto_stop.check(summary, len(generation_results))
                if trigger_reason:
                    self._goal_triggered_pause = True
                    self._goal_trigger_armed = False
                    self._events.put(
                        (
                            "goal_triggered",
                            {
                                "reason": trigger_reason,
                                "generation": generation,
                                "summary": summary,
                                "auto_cryofreeze": self._auto_stop.auto_cryofreeze_champion,
                            },
                        )
                    )
            if self.god_mode:
                self._publish_selection()
            # Keep the evaluated population stable until both the budget and
            # manual controls permit breeding. Edits are reevaluated here, so
            # replay, fitness and the inherited genome always describe one run.
            while not self._stop_event.is_set():
                with self._budget_condition:
                    self._at_selection_gate = True
                    self._budget_done = generation >= self.config.generation_limit
                    if self._dirty_candidates:
                        dirty = sorted(self._dirty_candidates)
                        self._dirty_candidates.clear()
                        self._at_selection_gate = False
                    else:
                        dirty = []
                        if (
                            not self._budget_done
                            and not self._goal_triggered_pause
                            and (not self.god_mode or self._automatic or self._manual_steps > 0)
                        ):
                            self._at_selection_gate = False
                            if self._manual_steps > 0:
                                self._manual_steps -= 1
                            break
                        if self._budget_done or self._goal_triggered_pause:
                            self._events.put(("budget_complete", (episodes_completed, generations_completed)))
                        else:
                            self._events.put(("generation_ready", generation))
                    if not dirty:
                        self._budget_condition.wait()
                        continue
                for candidate in dirty:
                    result = self._evaluate(self._population[candidate - 1], generation, candidate,
                                            self._families[candidate - 1], self._codenames[candidate - 1],
                                            self._parents[candidate - 1],
                                            config=replace(self.config, map_definition=generation_results[candidate - 1].map_definition))
                    if result is None:
                        break
                    generation_results[candidate - 1] = result
                    self._events.put(("episode_updated", result))
                self._generation_results = generation_results
                selection_rng = random.Random()
                selection_rng.setstate(selection_state)
                survivors = select_survivors(generation_results, self.config.kill_percentage,
                                             self.config.protect_top, selection_rng)
                self._default_survivors = survivors
                self._publish_selection()
            with self._budget_condition:
                self._at_selection_gate = False
                self._budget_done = False
                if self._stop_event.is_set():
                    break
                survivors = self._apply_manual_selection(generation_results, survivors, generation)
                if self.god_mode:
                    self._publish_selection()
                self._events.put(("budget_extended", self.config.generation_limit))
            immigrants = (min(max(1, len(generation_results) // 12), max(0, len(generation_results) - len(survivors)))
                          if (self.config.adaptive_mutation and stagnant_generations >= 5 and success_rate < 0.15) else 0)
            population, family, parents = self._breed_named(
                generation_results, variation_rng, name_rng, self.config.kill_percentage,
                self.config.sensor_config, generation + 1, effective_mutation,
                survivors, family_anchors, immigrants=immigrants, brain_type=self.config.brain_type,
                used_families=used_families,
            )
            generation += 1
            codenames = [specimen_name(family[i], generation, i + 1, parents[i]) for i in range(len(population))]
            with self._population_lock:
                self._publish_population(generation, population, family, parents, codenames)
                self._generation_results = []
        status = "stopped" if self._stop_event.is_set() else "completed"
        self._events.put(("finished", (status, episodes_completed, generations_completed)))

    def _apply_manual_selection(self, results, survivors, generation):
        if not self.god_mode:
            return survivors
        ids = {r.candidate for r in results}
        selected = (set(survivors) | {c for g, c in self._forced_parents if g == generation}) - {
            c for g, c in self._purged if g == generation
        }
        selected &= ids
        if not selected and results:
            eligible = [r for r in results if (generation, r.candidate) not in self._purged]
            selected.add(max(eligible or results, key=lambda r: (r.fitness, -r.candidate)).candidate)
        return tuple(sorted(selected))

    def _publish_population(self, generation, population, family, parents, codenames):
        self._population_generation = generation
        self._population = list(population)
        self._families = list(family)
        self._parents = list(parents)
        self._codenames = list(codenames)

    def _configure_backend(self):
        from .acceleration import resolve_backend
        self.actual_backend, message = resolve_backend(self.config.evaluation_backend)
        self._events.put(("backend", (self.config.evaluation_backend, self.actual_backend, message)))

    def _evaluate_generation(self, population, generation, families, parents, on_result, codenames=None, on_batch=None):
        names = list(codenames) if codenames is not None else [specimen_name(family, generation, candidate, parents[candidate-1])
                 for candidate, family in enumerate(families, 1)]
        results = []
        def completed(result):
            results.append(result)
            on_result(result)
        if getattr(self, "actual_backend", "cpu") == "opencl":
            from .acceleration import evaluate_batch
            try:
                batch_results = evaluate_batch(
                    self.config, population, generation, families, names, parents,
                    self._stop_event, None if on_batch is not None else completed,
                )
            except Exception as error:
                if results:
                    raise RuntimeError(f"GPU evaluation failed after completed episodes were retained: {error}") from error
                self.actual_backend = "cpu"
                self._events.put(("backend", (self.config.evaluation_backend, "cpu", f"GPU unavailable; using CPU: {error}")))
            else:
                if on_batch is not None:
                    on_batch(batch_results)
                    return batch_results
                return sorted(results, key=lambda result: result.candidate)
        for candidate, genome in enumerate(population, 1):
            if self._stop_event.is_set():
                break
            self._events.put(("candidate", (generation, candidate)))
            result = self._evaluate(genome, generation, candidate, families[candidate-1], names[candidate-1], parents[candidate-1])
            if result is None:
                break
            completed(result)
        return results

    @staticmethod
    def _new_genome(rng: random.Random, sensor_config: SensorConfig | None = None, brain_type: str = "linear") -> PolicyGenome:
        config = sensor_config if sensor_config is not None else SensorConfig()
        n = rng.randint(config.min_rays, config.max_rays)
        angles = tuple(sorted(rng.uniform(0.0, 2 * pi) for _ in range(n)))
        if config.randomize_ray_lengths and config.ray_length_jitter_pct > 0.0:
            lo, hi = config.ray_length_bounds()
            ray_lengths: tuple[float, ...] = tuple(rng.uniform(lo, hi) for _ in range(n))
        else:
            ray_lengths = ()
        if brain_type == "linear":
            # turn: bias + 3*n ray channels + 3 proprio; speed: bias + 3*n ray channels + 3 proprio
            weights = (
                rng.uniform(-0.25, 0.25),
                *(rng.uniform(-0.6, 0.6) for _ in range(3 * n)),
                *(rng.uniform(-0.35, 0.35) for _ in range(3)),
                rng.uniform(-0.3, 0.7),
                *(rng.uniform(-0.35, 0.35) for _ in range(3 * n)),
                *(rng.uniform(-0.35, 0.35) for _ in range(3)),
            )
            return PolicyGenome(tuple(weights), angles, "linear", ray_lengths)
        if brain_type == "mlp":
            # 8 h_bias + 8*3*n ray + 8*3 proprio + 1 turn_bias + 8 w_out_turn + 1 speed_bias + 8 w_out_speed
            weights = (
                *(rng.uniform(-0.3, 0.3) for _ in range(8)),
                *(rng.uniform(-0.55, 0.55) for _ in range(24 * n)),
                *(rng.uniform(-0.4, 0.4) for _ in range(24)),
                rng.uniform(-0.25, 0.25), *(rng.uniform(-0.55, 0.55) for _ in range(8)),
                rng.uniform(-0.2, 0.6), *(rng.uniform(-0.5, 0.5) for _ in range(8)),
            )
            return PolicyGenome(weights, angles, "mlp", ray_lengths)
        # recurrent: 6 h_bias + 6*3*n ray + 6*3 proprio + 36 w_rec + 1 turn_bias + 6 w_out_turn + 1 speed_bias + 6 w_out_speed
        weights = (
            *(rng.uniform(-0.3, 0.3) for _ in range(6)),
            *(rng.uniform(-0.55, 0.55) for _ in range(18 * n)),
            *(rng.uniform(-0.4, 0.4) for _ in range(18)),
            *(rng.uniform(-0.35, 0.35) for _ in range(36)),
            rng.uniform(-0.25, 0.25), *(rng.uniform(-0.55, 0.55) for _ in range(6)),
            rng.uniform(-0.2, 0.6), *(rng.uniform(-0.5, 0.5) for _ in range(6)),
        )
        return PolicyGenome(weights, angles, "recurrent", ray_lengths)

    def _evaluate(self, genome: PolicyGenome | tuple[float, ...], generation: int, candidate: int, family_name: str | None = None, codename: str | None = None, parent_codes: tuple[str, ...] = (), *, config: TrainingConfig | None = None) -> EpisodeResult | None:
        config = self.config if config is None else config
        if not isinstance(genome, PolicyGenome):
            genome = PolicyGenome(tuple(genome), tuple(i*2*pi/12 for i in range(12)))
        family_name = family_name or founder_family(candidate, random.Random(self.config.seed ^ candidate ^ 0x5EEDC0DE))
        codename = codename or specimen_name(family_name, generation, candidate, parent_codes)
        policy = ReactivePolicy(genome, config.sensor_config)
        return evaluate_policy(config, policy, genome, generation, candidate,
                               family_name, codename, parent_codes, self._stop_event)

    @staticmethod
    def _summarize(generation: int, results: list[EpisodeResult], kill_percentage: float = 95.0,
                   protect_top: int = 0, survivor_candidates: tuple[int, ...] | None = None,
                   *, stagnant_generations: int = 0, effective_mutation: float = 0.0,
                   generation_seconds: float = 0.0) -> GenerationSummary:
        ordered = sorted(results, key=lambda result: (-result.fitness, result.candidate))
        if survivor_candidates is None:
            survivor_candidates = select_survivors(results, kill_percentage, protect_top, random.Random(0))
        protected = tuple(r.candidate for r in ordered[:min(protect_top, len(ordered))])
        n = len(results)
        values = sorted(result.fitness for result in results); middle = n // 2
        median = values[middle] if n % 2 else (values[middle - 1] + values[middle]) / 2
        progs = sorted(1.0 if r.outcome is Outcome.SUCCESS else max(0.0, min(1.0, getattr(r, "peak_goal_progress", 0.0))) for r in results)
        best_prog = progs[-1] if progs else 0.0
        med_prog = progs[middle] if n % 2 else (progs[middle - 1] + progs[middle]) / 2
        b0 = b1 = b2 = b3 = 0
        for p in progs:
            if p >= 0.75:
                b3 += 1
            elif p >= 0.50:
                b2 += 1
            elif p >= 0.25:
                b1 += 1
            else:
                b0 += 1
        active_families = len({r.family_name for r in results})
        return GenerationSummary(
            generation, ordered[0].fitness, median,
            sum(r.outcome is Outcome.SUCCESS for r in results),
            sum(r.outcome is Outcome.COLLISION for r in results),
            sum(r.outcome is Outcome.OUT_OF_FUEL for r in results),
            sum(r.outcome is Outcome.TIMEOUT for r in results),
            sum(r.fuel_consumed for r in results) / n,
            sum(r.fuel_recharged for r in results) / n,
            sum(r.fuel_remaining for r in results) / n,
            ordered[0], survivor_candidates, kill_percentage,
            sum(len(r.genome.ray_angles) for r in results) / n,
            sum(r.detector_fuel_consumed for r in results) / n,
            protected, protect_top,
            best_prog, med_prog, (b0, b1, b2, b3),
            stagnant_generations, effective_mutation, active_families, generation_seconds,
            sum(getattr(r, "food_collected_count", 0) for r in results) / n,
            sum(getattr(r, "food_fuel_gained", 0.0) for r in results) / n,
        )

    @staticmethod
    def _breed(results: list[EpisodeResult], rng: random.Random, kill_percentage: float = 95.0, sensor_config: SensorConfig | None = None, mutation_percentage: float = 0.0, survivor_candidates: tuple[int, ...] | None = None) -> list[PolicyGenome]:
        config = sensor_config if sensor_config is not None else SensorConfig()
        return TrainingRun._breed_named(results, rng, random.Random(0), kill_percentage, config, results[0].generation + 1, mutation_percentage, survivor_candidates)[0]

    @staticmethod
    def _breed_named(results: list[EpisodeResult], rng: random.Random, name_rng: random.Random, kill_percentage: float, sensor_config: SensorConfig, next_generation: int, mutation_percentage: float = 0.0, survivor_candidates: tuple[int, ...] | None = None, family_anchors=None, *, immigrants: int = 0, brain_type: str = "linear", used_families: set[str] | None = None) -> tuple[list[PolicyGenome], list[str], list[tuple[str,...]]]:
        ranked = sorted(results, key=lambda r: (-r.fitness, r.candidate))
        if survivor_candidates is None:
            survivor_candidates = select_survivors(ranked, kill_percentage, 0, random.Random(0))
        survivor_ids = set(survivor_candidates)
        survivors = [r for r in ranked if r.candidate in survivor_ids]
        genomes = [r.genome for r in survivors]
        families = [r.family_name for r in survivors]
        parents: list[tuple[str,...]] = [(r.codename,) for r in survivors]
        family_pools: dict[str, list[EpisodeResult]] = {}
        for specimen in survivors:
            family_pools.setdefault(specimen.family_name, []).append(specimen)
        pools = list(family_pools.values())
        # Soft-scaled (sqrt) fitness weighting prevents a single lucky outlier from
        # monopolizing 95% of offspring while still strongly favoring fitter lineages.
        pool_weights = [sqrt(max(1.0, max(r.fitness for r in pool))) for pool in pools]
        anchors = family_anchors if family_anchors is not None else {}
        for specimen in results:
            anchors.setdefault(specimen.family_name, specimen.genome.ray_angles)
        used_names = used_families if used_families is not None else anchors
        if used_families is not None:
            for specimen in results:
                used_families.add(specimen.family_name)

        def pick_from(pool: list[EpisodeResult], exclude: EpisodeResult | None = None) -> EpisodeResult:
            candidates = [r for r in pool if r is not exclude] if (exclude is not None and len(pool) > 1) else pool
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) == 2:
                first, second = (candidates[0], candidates[1]) if candidates[0].fitness >= candidates[1].fitness else (candidates[1], candidates[0])
                return first if rng.random() < 0.75 else second
            pair = rng.sample(candidates, k=2)
            first, second = (pair[0], pair[1]) if pair[0].fitness >= pair[1].fitness else (pair[1], pair[0])
            return first if rng.random() < 0.85 else second

        def pick_pool() -> list[EpisodeResult]:
            return rng.choices(pools, weights=pool_weights, k=1)[0]

        target_breed = max(len(genomes), len(results) - max(0, immigrants))
        while len(genomes) < target_breed:
            pool_a = pick_pool()
            a = pick_from(pool_a)
            # Prefer intra-family breeding (75%) to preserve compatible ray layouts & hidden units,
            # while keeping 25% cross-family breeding for exploration.
            pool_b = pool_a if (len(pools) == 1 or rng.random() < 0.75) else pick_pool()
            b = pick_from(pool_b, exclude=a)
            if b.fitness > a.fitness:
                a, b = b, a
            same_family = a.family_name == b.family_name
            child = _crossbreed(a.genome, b.genome, rng, sensor_config, mutation_percentage, same_family=same_family)
            family = a.family_name
            if not similar_detectors(child.ray_angles, anchors[family]):
                family = branch_family(family, next_generation, len(genomes) + 1, name_rng=name_rng, used=used_names)
                anchors[family] = child.ray_angles
                if used_families is not None:
                    used_families.add(family)
            genomes.append(child); families.append(family)
            parents.append(tuple(dict.fromkeys((a.codename, b.codename))))
        while len(genomes) < len(results):
            fresh = TrainingRun._new_genome(rng, sensor_config, brain_type)
            fam = founder_family(next_generation * 1000 + len(genomes) + 1, name_rng, used=used_names)
            anchors[fam] = fresh.ray_angles
            if used_families is not None:
                used_families.add(fam)
            genomes.append(fresh); families.append(fam); parents.append(())
        if family_anchors is not None:
            active_families = set(families)
            for obsolete in [name for name in family_anchors if name not in active_families]:
                del family_anchors[obsolete]
        return genomes, families, parents


def _circular_angle_dist(a: float, b: float) -> float:
    d = abs(a - b) % (2.0 * pi)
    return min(d, 2.0 * pi - d)


def _align_rays(pa_rays: list[tuple], pb_rays: list[tuple], rng: random.Random) -> list[tuple[tuple, tuple | None]]:
    """Pair rays from parent A with nearest unmatched ray from parent B by circular angular distance."""
    remaining_b = list(range(len(pb_rays)))
    pairs: list[tuple[tuple, tuple | None]] = []
    for ray_a in pa_rays:
        if remaining_b:
            best_pos = min(range(len(remaining_b)), key=lambda idx: _circular_angle_dist(ray_a[0], pb_rays[remaining_b[idx]][0]))
            b_idx = remaining_b.pop(best_pos)
            pairs.append((ray_a, pb_rays[b_idx]))
        else:
            pairs.append((ray_a, None))
    for b_idx in remaining_b:
        pairs.append((pb_rays[b_idx], None))
    rng.shuffle(pairs)
    return pairs


def _mutate_weight(v: float, mutation_rate: float, sigma: float, rng: random.Random) -> float:
    if mutation_rate > 0.0 and rng.random() < mutation_rate:
        if rng.random() < 0.005:
            v = rng.gauss(0.0, 0.5)
        else:
            v = v + rng.gauss(0.0, sigma)
    return -4.0 if v < -4.0 else (4.0 if v > 4.0 else v)


def _mutate_ray_length(v: float, mutation_rate: float, sigma: float, lo: float, hi: float, rng: random.Random) -> float:
    if mutation_rate > 0.0 and rng.random() < mutation_rate:
        v = v + rng.gauss(0.0, sigma)
    return lo if v < lo else (hi if v > hi else v)


def _crossbreed_neural(
    a: PolicyGenome, b: PolicyGenome, rng: random.Random, config: SensorConfig,
    mutation_rate: float, *, same_family: bool = True,
) -> PolicyGenome:
    rand, gauss, uniform = rng.random, rng.gauss, rng.uniform
    two_pi = 2.0 * pi
    brain_type = a.brain_type
    h = 8 if brain_type == "mlp" else 6
    na, nb = len(a.ray_angles), len(b.ray_angles)
    # Per-ray weight block width (3*h for v8 split-channel, h for legacy)
    is_legacy = len(a.weights) == legacy_brain_weight_count(na, brain_type)
    ray_block = h if is_legacy else (RAY_CHANNELS * h)
    sigma = 0.22 / sqrt(max(1.0, len(a.weights) / 24.0))
    use_ray_lengths = config.randomize_ray_lengths and config.ray_length_jitter_pct > 0.0
    lo_len, hi_len = config.ray_length_bounds()
    len_sigma = max(2.0, (hi_len - lo_len) * 0.12)
    la = a.effective_ray_lengths(config.ray_length) if use_ray_lengths else ()
    lb = b.effective_ray_lengths(config.ray_length) if use_ray_lengths else ()

    # For cross-family matings (or mismatched legacy/new layouts), clone the fitter parent (a)
    # and apply smooth calibrated Gaussian perturbation to avoid competing-conventions scrambling.
    cross_topology = (not same_family) or (len(b.weights) != (legacy_brain_weight_count(nb, brain_type) if is_legacy else brain_weight_count(nb, brain_type)))
    if cross_topology:
        n = na
        if rand() < mutation_rate:
            n = max(config.min_rays, min(config.max_rays, n + rng.choice((-1, 1))))
        wa, aa = a.weights, a.ray_angles
        rays = [
            (aa[i], wa[h + i * ray_block:h + (i + 1) * ray_block], la[i] if use_ray_lengths else config.ray_length)
            for i in range(na)
        ]
        if len(rays) > n:
            rng.shuffle(rays)
            rays = rays[:n]
        mutated_rays = []
        for ang, rw, rl in rays:
            if rand() < mutation_rate:
                ang = (ang + gauss(0.0, 0.20)) % two_pi
            if use_ray_lengths:
                rl = _mutate_ray_length(rl, mutation_rate, len_sigma, lo_len, hi_len, rng)
            mutated_rays.append((ang, tuple(_mutate_weight(v, mutation_rate, sigma, rng) for v in rw), rl))
        while len(mutated_rays) < n:
            new_len = uniform(lo_len, hi_len) if use_ray_lengths else config.ray_length
            mutated_rays.append((uniform(0.0, two_pi), tuple(gauss(0.0, 0.05) for _ in range(ray_block)), new_len))
        mutated_rays.sort(key=lambda r: r[0])
        h_bias = [_mutate_weight(wa[k], mutation_rate, sigma, rng) for k in range(h)]
        tail = [_mutate_weight(v, mutation_rate, sigma, rng) for v in wa[h + na * ray_block:]]
        flat_in = [v for _, rw, _ in mutated_rays for v in rw]
        out_lengths = tuple(r[2] for r in mutated_rays) if use_ray_lengths else ()
        return PolicyGenome(tuple(h_bias + flat_in + tail), tuple(r[0] for r in mutated_rays), brain_type, out_lengths)

    n = max(config.min_rays, min(config.max_rays, round((na + nb) / 2)))
    if rand() < mutation_rate:
        n = max(config.min_rays, min(config.max_rays, n + rng.choice((-1, 1))))

    wa, wb = a.weights, b.weights
    aa, ab = a.ray_angles, b.ray_angles
    pa_rays = [
        (aa[i], wa[h + i * ray_block:h + (i + 1) * ray_block], la[i] if use_ray_lengths else config.ray_length)
        for i in range(na)
    ]
    pb_rays = pa_rays if a == b else [
        (ab[i], wb[h + i * ray_block:h + (i + 1) * ray_block], lb[i] if use_ray_lengths else config.ray_length)
        for i in range(nb)
    ]
    paired = _align_rays(pa_rays, pb_rays, rng)

    rays = []
    for ray_a, ray_b in paired[:n]:
        if ray_b is None:
            ang, rw, rl = ray_a
        else:
            ang = ray_a[0] if rand() < 0.5 else ray_b[0]
            rw = tuple(x if rand() < 0.5 else y for x, y in zip(ray_a[1], ray_b[1]))
            if use_ray_lengths:
                rl = 0.5 * (ray_a[2] + ray_b[2]) if rand() < 0.5 else (ray_a[2] if rand() < 0.5 else ray_b[2])
            else:
                rl = config.ray_length
        if rand() < mutation_rate:
            ang = (ang + gauss(0.0, 0.20)) % two_pi
        if use_ray_lengths:
            rl = _mutate_ray_length(rl, mutation_rate, len_sigma, lo_len, hi_len, rng)
        rays.append((ang, tuple(_mutate_weight(v, mutation_rate, sigma, rng) for v in rw), rl))
    while len(rays) < n:
        if mutation_rate == 0.0:
            picked = rng.choice(pa_rays + pb_rays)
            rl = max(lo_len, min(hi_len, picked[2])) if use_ray_lengths else config.ray_length
            rays.append((picked[0], picked[1], rl))
        else:
            new_len = uniform(lo_len, hi_len) if use_ray_lengths else config.ray_length
            rays.append((uniform(0.0, two_pi), tuple(gauss(0.0, 0.05) for _ in range(ray_block)), new_len))
    rays.sort(key=lambda r: r[0])

    h_bias = [_mutate_weight(wa[k] if rand() < 0.5 else wb[k], mutation_rate, sigma, rng) for k in range(h)]
    tail_a = wa[h + na * ray_block:]
    tail_b = wb[h + nb * ray_block:]
    tail = [_mutate_weight(x if rand() < 0.5 else y, mutation_rate, sigma, rng) for x, y in zip(tail_a, tail_b)]
    flat_in = [v for _, rw, _ in rays for v in rw]
    weights = tuple(h_bias + flat_in + tail)
    out_lengths = tuple(r[2] for r in rays) if use_ray_lengths else ()
    return PolicyGenome(weights, tuple(r[0] for r in rays), brain_type, out_lengths)


def _crossbreed(
    a: PolicyGenome, b: PolicyGenome, rng: random.Random, config: SensorConfig,
    mutation_percentage: float = 0.0, *, same_family: bool = True,
) -> PolicyGenome:
    if not isfinite(mutation_percentage) or not 0.0 <= mutation_percentage <= 100.0:
        raise ValueError("mutation_percentage must be finite and between 0 and 100")
    mutation_rate = mutation_percentage / 100.0
    if a.brain_type != "linear":
        return _crossbreed_neural(a, b, rng, config, mutation_rate, same_family=same_family)
    rand = rng.random
    gauss = rng.gauss
    uniform = rng.uniform
    two_pi = 2.0 * pi
    na, nb = len(a.ray_angles), len(b.ray_angles)
    is_legacy = len(a.weights) == legacy_brain_weight_count(na, "linear")
    sigma = 0.22 / sqrt(max(1.0, len(a.weights) / 24.0))
    use_ray_lengths = config.randomize_ray_lengths and config.ray_length_jitter_pct > 0.0
    lo_len, hi_len = config.ray_length_bounds()
    len_sigma = max(2.0, (hi_len - lo_len) * 0.12)
    la = a.effective_ray_lengths(config.ray_length) if use_ray_lengths else ()
    lb = b.effective_ray_lengths(config.ray_length) if use_ray_lengths else ()
    n = max(config.min_rays, min(config.max_rays, round((na + nb) / 2)))
    if rand() < mutation_rate:
        n = max(config.min_rays, min(config.max_rays, n + rng.choice((-1, 1))))

    wa, wb = a.weights, b.weights
    aa, ab = a.ray_angles, b.ray_angles
    if is_legacy:
        pa_rays = [(aa[i], (wa[1 + i],), (wa[2 + na + i],), la[i] if use_ray_lengths else config.ray_length) for i in range(na)]
        pb_rays = pa_rays if a == b else [(ab[i], (wb[1 + i],), (wb[2 + nb + i],), lb[i] if use_ray_lengths else config.ray_length) for i in range(nb)]
        pa_b0, pa_b1 = wa[0], wa[1 + na]
        pb_b0, pb_b1 = (pa_b0, pa_b1) if a == b else (wb[0], wb[1 + nb])
        pa_p0, pa_p1, pb_p0, pb_p1 = (), (), (), ()
        ch = 1
    else:
        stride_a = 3 * na + 4
        stride_b = 3 * nb + 4
        pa_rays = [
            (aa[i], wa[1 + 3 * i:4 + 3 * i], wa[stride_a + 1 + 3 * i:stride_a + 4 + 3 * i], la[i] if use_ray_lengths else config.ray_length)
            for i in range(na)
        ]
        pb_rays = pa_rays if a == b else [
            (ab[i], wb[1 + 3 * i:4 + 3 * i], wb[stride_b + 1 + 3 * i:stride_b + 4 + 3 * i], lb[i] if use_ray_lengths else config.ray_length)
            for i in range(nb)
        ]
        pa_b0, pa_b1 = wa[0], wa[stride_a]
        pb_b0, pb_b1 = (pa_b0, pa_b1) if a == b else (wb[0], wb[stride_b])
        pa_p0 = wa[1 + 3 * na:4 + 3 * na]
        pa_p1 = wa[stride_a + 1 + 3 * na:stride_a + 4 + 3 * na]
        pb_p0 = pa_p0 if a == b else wb[1 + 3 * nb:4 + 3 * nb]
        pb_p1 = pa_p1 if a == b else wb[stride_b + 1 + 3 * nb:stride_b + 4 + 3 * nb]
        ch = RAY_CHANNELS

    paired = _align_rays(pa_rays, pb_rays, rng)
    rays = []
    for ray_a, ray_b in paired[:n]:
        if ray_b is None:
            ang, tw, sw, rl = ray_a
        else:
            ang = ray_a[0] if rand() < 0.5 else ray_b[0]
            tw = tuple(x if rand() < 0.5 else y for x, y in zip(ray_a[1], ray_b[1]))
            sw = tuple(x if rand() < 0.5 else y for x, y in zip(ray_a[2], ray_b[2]))
            if use_ray_lengths:
                rl = 0.5 * (ray_a[3] + ray_b[3]) if rand() < 0.5 else (ray_a[3] if rand() < 0.5 else ray_b[3])
            else:
                rl = config.ray_length
        if rand() < mutation_rate:
            ang = (ang + gauss(0.0, 0.20)) % two_pi
        if use_ray_lengths:
            rl = _mutate_ray_length(rl, mutation_rate, len_sigma, lo_len, hi_len, rng)
        tw = tuple(_mutate_weight(v, mutation_rate, sigma, rng) for v in tw)
        sw = tuple(_mutate_weight(v, mutation_rate, sigma, rng) for v in sw)
        rays.append((ang, tw, sw, rl))
    while len(rays) < n:
        if mutation_rate == 0.0:
            picked = rng.choice(pa_rays + pb_rays)
            rl = max(lo_len, min(hi_len, picked[3])) if use_ray_lengths else config.ray_length
            rays.append((picked[0], picked[1], picked[2], rl))
        else:
            new_len = uniform(lo_len, hi_len) if use_ray_lengths else config.ray_length
            rays.append((
                uniform(0.0, two_pi),
                tuple(gauss(0.0, 0.05) for _ in range(ch)),
                tuple(gauss(0.0, 0.05) for _ in range(ch)),
                new_len,
            ))
    rays.sort(key=lambda ray: ray[0])
    b0 = _mutate_weight(pa_b0 if rand() < 0.5 else pb_b0, mutation_rate, sigma, rng)
    b1 = _mutate_weight(pa_b1 if rand() < 0.5 else pb_b1, mutation_rate, sigma, rng)
    turn_ray_flat = tuple(v for _, tw, _, _ in rays for v in tw)
    speed_ray_flat = tuple(v for _, _, sw, _ in rays for v in sw)
    if is_legacy:
        weights = (b0, *turn_ray_flat, b1, *speed_ray_flat)
    else:
        p0 = tuple(_mutate_weight(x if rand() < 0.5 else y, mutation_rate, sigma, rng) for x, y in zip(pa_p0, pb_p0))
        p1 = tuple(_mutate_weight(x if rand() < 0.5 else y, mutation_rate, sigma, rng) for x, y in zip(pa_p1, pb_p1))
        weights = (b0, *turn_ray_flat, *p0, b1, *speed_ray_flat, *p1)
    out_lengths = tuple(ray[3] for ray in rays) if use_ray_lengths else ()
    return PolicyGenome(weights, tuple(ray[0] for ray in rays), "linear", out_lengths)


def _purge_seed(seed: int) -> int:
    return (seed ^ 0xA7C31F29D5E604B1) & ((1 << 64) - 1)


def select_survivors(results, kill_percentage: float, protect_top: int = 0,
                     rng: random.Random | None = None) -> tuple[int, ...]:
    """Choose one generation's survivors via global elitism, family survival quotas, and rank-weighted purge."""
    values = tuple(results)
    n = len(values)
    if n < 1:
        raise ValueError("population must contain at least one result")
    if not isfinite(kill_percentage) or not 0.0 <= kill_percentage <= 100.0:
        raise ValueError("kill_percentage must be finite and between 0 and 100")
    if isinstance(protect_top, bool) or not isinstance(protect_top, int) or protect_top < 0:
        raise ValueError("protect_top must be a nonnegative whole number")
    ranked = sorted(values, key=lambda r: (-r.fitness, r.candidate))
    protected = {r.candidate for r in ranked[:min(protect_top, n)]}
    survivor_target = max(1, n - int(n * kill_percentage / 100))

    # True speciation / family survival quotas: reserve 1 slot for the top member of
    # each distinct family (up to 1/3 of survivor_target) to prevent premature lineage collapse.
    if len(protected) < survivor_target:
        seen_families: set[str] = {r.family_name for r in ranked if r.candidate in protected}
        distinct_families = {r.family_name for r in ranked}
        family_quota = min(len(distinct_families), max(1, survivor_target // 3))
        quota_added = 0
        for r in ranked:
            if len(protected) >= survivor_target or quota_added >= family_quota:
                break
            if r.family_name not in seen_families:
                protected.add(r.candidate)
                seen_families.add(r.family_name)
                quota_added += 1

    eligible = [r for r in values if r.candidate not in protected]
    purge_count = min(n - 1, len(eligible), max(0, n - max(survivor_target, len(protected))))
    if purge_count <= 0:
        return tuple(r.candidate for r in ranked)
    ascending = sorted(values, key=lambda r: (r.fitness, r.candidate))
    weights = {}
    i = 0
    while i < n:
        j = i + 1
        while j < n and ascending[j].fitness == ascending[i].fitness:
            j += 1
        # Worst-to-best rank weights N..1; ties receive the mean rank weight.
        weight = (n - i + n - (j - 1)) / 2
        for tied in ascending[i:j]:
            weights[tied.candidate] = weight
        i = j
    rng = rng or random.Random(0)
    race = sorted(eligible, key=lambda r: (-log(max(rng.random(), 1e-300)) / weights[r.candidate], r.candidate))
    evicted = {r.candidate for r in race[:purge_count]}
    return tuple(r.candidate for r in ranked if r.candidate not in evicted)
