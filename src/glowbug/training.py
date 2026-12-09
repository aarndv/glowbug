"""Seeded, bounded evolution and headless episode evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import exp, isfinite, log, pi, tanh
from queue import Empty, Queue
import random
from threading import Condition, Event, Thread

from .simulation import EPISODE_LIMIT, Episode, FuelConfig, Outcome, SENSOR_RANGE, Scenario, SensorConfig
from .maps import MapDefinition, default_map
from .fitness import FITNESS_VERSION, score_episode
from .families import branch_family, founder_family, similar_detectors, specimen_name
from .goal import GOAL_LABEL

ALGORITHM_VERSION = "glowbug-goal-morphology-v3"
DEFAULT_MUTATION_PERCENTAGE = 20.0



@dataclass(frozen=True)
class PolicyGenome:
    weights: tuple[float, ...]
    ray_angles: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.weights)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    population_size: int
    generation_limit: int
    fuel_config: FuelConfig = FuelConfig()
    map_definition: MapDefinition = field(default_factory=default_map)
    kill_percentage: float = 95.0
    sensor_config: SensorConfig = field(default_factory=SensorConfig)
    step_limit: int = EPISODE_LIMIT
    mutation_percentage: float = DEFAULT_MUTATION_PERCENTAGE
    evaluation_backend: str = "cpu"
    protect_top: int = 0
    goal_platform_enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.goal_platform_enabled, bool):
            raise ValueError("goal_platform_enabled must be boolean")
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

    def __init__(self, seed: int, ray_angles: tuple[float, ...] | None = None) -> None:
        self.seed = seed
        self.ray_angles = ray_angles if ray_angles is not None else tuple(index * 2 * pi / 12 for index in range(12))
        self._step = 0

    def set_step(self, step: int) -> None:
        self._step = step

    def act(self, readings) -> tuple[float, float]:
        rng = random.Random((self.seed + self._step) & ((1 << 64) - 1))
        return rng.uniform(-1.0, 1.0), rng.uniform(60.0, 210.0)

    def reset(self) -> None:
        self._step = 0


def policy_for_result(result: EpisodeResult):
    """Create a policy reproducing the recorded episode, including random actions."""
    if result.action_trace:
        policy = RecordedPolicy(result.action_trace, result.genome.ray_angles, result.sensor_config)
    elif result.baseline_action_seed is not None:
        policy = RandomMovementPolicy(result.baseline_action_seed, result.genome.ray_angles)
    else:
        policy = ReactivePolicy(result.genome, result.sensor_config)
    policy.goal_platform_enabled = result.goal_platform_enabled
    return policy


class RecordedPolicy:
    """Replay evaluated GPU actions through the authoritative CPU dynamics."""

    def __init__(self, actions, ray_angles, sensor_config):
        self.actions = actions
        self.ray_angles = ray_angles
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


class ReactivePolicy:
    """Linear steering/speed policy driven only by its evolved ray readings."""

    def __init__(self, genome: PolicyGenome | tuple[float, ...], sensor_config: SensorConfig | None = None) -> None:
        # Accept a fixed 12-ray weight tuple for callers constructing policies directly.
        if not isinstance(genome, PolicyGenome):
            n = 12
            if len(genome) != 2 * n + 2:
                raise ValueError(f"Expected {2*n+2} policy values, got {len(genome)}")
            genome = PolicyGenome(tuple(genome), tuple(i * 2 * pi / n for i in range(n)))
        n = len(genome.ray_angles)
        if len(genome.weights) != 2 * n + 2:
            raise ValueError("Policy weights must contain 2N+2 values for N ray angles")
        self.genome = genome
        self.ray_angles = genome.ray_angles
        self.sensor_config = sensor_config if sensor_config is not None else SensorConfig()

    def act(self, readings) -> tuple[float, float]:
        n = len(self.ray_angles)
        proximity = [
            (-1.0 if reading.result.hit_label == GOAL_LABEL else 1.0) * max(0.0, min(1.0, (self.sensor_config.ray_length - reading.result.distance) / self.sensor_config.ray_length))
            if reading.result.distance is not None else 0.0
            for reading in readings
        ]
        w = self.genome.weights
        turn_signal = w[0]
        turn_signal += sum(weight * value for weight, value in zip(w[1:1+n], proximity))
        steering = tanh(turn_signal)
        speed_signal = w[1+n] + sum(weight * value for weight, value in zip(w[2+n:2+2*n], proximity))
        speed_signal = max(-8.0, min(8.0, speed_signal))
        return steering, 60.0 + 150.0 / (1.0 + exp(-speed_signal))


def evaluate_policy(config: TrainingConfig, policy, genome: PolicyGenome, generation: int,
                    candidate: int, family_name: str, codename: str,
                    parent_codes: tuple[str, ...] = (), stop_event: Event | None = None,
                    baseline_action_seed: int | None = None) -> EpisodeResult | None:
    """Run one policy through the shared simulator and fitness path."""
    episode = Episode(Scenario.SCRIPTED, policy=policy, fuel_config=config.fuel_config,
                      map_definition=config.map_definition, sensor_config=config.sensor_config,
                      step_limit=config.step_limit, goal_platform_enabled=config.goal_platform_enabled)
    while not episode.terminal and episode.steps < episode.step_limit:
        if stop_event is not None and stop_event.is_set():
            return None
        episode.step()
    if not episode.terminal:
        episode.outcome = Outcome.TIMEOUT
    return result_from_episode(config, episode, genome, generation, candidate,
                               family_name, codename, parent_codes, baseline_action_seed)


def result_from_episode(config, episode, genome, generation, candidate, family_name,
                        codename, parent_codes=(), baseline_action_seed=None,
                        evaluation_backend="cpu", action_trace=(), fitness_version=FITNESS_VERSION):
    """Freeze an evaluated episode using the same versioned scoring for every backend."""
    fitness = score_episode(episode, version=fitness_version)
    return EpisodeResult(config.seed, generation, candidate, episode.outcome, episode.steps,
                         episode.score, fitness, genome, tuple(episode.path),
                         tuple(episode.path_steps), tuple(episode.path_headings),
                         tuple(episode.path_fuel), episode.fuel, episode.fuel_consumed,
                         episode.fuel_recharged, episode.fuel_config, episode.map_definition,
                         config.sensor_config, episode.detector_fuel_consumed, family_name,
                         codename, parent_codes, episode.step_limit, baseline_action_seed,
                         fitness_version, evaluation_backend, tuple(action_trace), episode.goal_platform_enabled,
                         episode.peak_goal_overlap if episode.goal_platform_enabled else 0.0)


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
            if not self._budget_done or not self.running:
                raise ValueError("Finish the current generation budget before extending it")
            self.config = replace(self.config, generation_limit=self.config.generation_limit + amount)
            self._budget_condition.notify_all()
            return self.config.generation_limit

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
        else:
            population = [self._new_genome(population_rng, self.config.sensor_config) for _ in range(self.config.population_size)]
            family = [founder_family(index, name_rng) for index in range(1, len(population) + 1)]
            parents = [() for _ in population]
            generation = 1
            codenames = [specimen_name(family[i], generation, i + 1, parents[i]) for i in range(len(population))]
        family_anchors = dict(zip(family, (genome.ray_angles for genome in population)))
        with self._population_lock:
            self._publish_population(generation, population, family, parents, codenames)
        episodes_completed = 0
        generations_completed = generation - 1
        self._events.put(("started", self.config))
        self._configure_backend()
        first_generation = True
        while not self._stop_event.is_set():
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
            def completed(result):
                nonlocal episodes_completed
                episodes_completed += 1
                self._events.put(("episode", (result, episodes_completed)))
            generation_results = self._evaluate_generation(population, generation, family, parents, completed, codenames)
            if len(generation_results) != self.config.population_size: break
            selection_state = purge_rng.getstate()
            survivors = select_survivors(generation_results, self.config.kill_percentage, self.config.protect_top, purge_rng)
            self._default_survivors = survivors
            self._generation_results = generation_results
            summary = self._summarize(generation, generation_results, self.config.kill_percentage,
                                      self.config.protect_top, survivors)
            generations_completed += 1; self._events.put(("generation", summary))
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
                        if not self._budget_done and (not self.god_mode or self._automatic or self._manual_steps > 0):
                            self._at_selection_gate = False
                            if self._manual_steps > 0:
                                self._manual_steps -= 1
                            break
                        if self._budget_done:
                            self._events.put(("budget_complete", (episodes_completed, generations_completed)))
                        else:
                            self._events.put(("generation_ready", generation))
                    if not dirty:
                        self._budget_condition.wait()
                        continue
                for candidate in dirty:
                    result = self._evaluate(self._population[candidate - 1], generation, candidate,
                                            self._families[candidate - 1], self._codenames[candidate - 1],
                                            self._parents[candidate - 1])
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
                self._publish_selection()
                self._events.put(("budget_extended", self.config.generation_limit))
            population, family, parents = self._breed_named(
                generation_results, variation_rng, name_rng, self.config.kill_percentage,
                self.config.sensor_config, generation + 1, self.config.mutation_percentage,
                survivors, family_anchors,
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

    def _evaluate_generation(self, population, generation, families, parents, on_result, codenames=None):
        names = list(codenames) if codenames is not None else [specimen_name(family, generation, candidate, parents[candidate-1])
                 for candidate, family in enumerate(families, 1)]
        results = []
        def completed(result):
            results.append(result)
            on_result(result)
        if getattr(self, "actual_backend", "cpu") == "opencl":
            from .acceleration import evaluate_batch
            try:
                evaluate_batch(self.config, population, generation, families, names, parents,
                               self._stop_event, completed)
            except Exception as error:
                if results:
                    raise RuntimeError(f"GPU evaluation failed after completed episodes were retained: {error}") from error
                self.actual_backend = "cpu"
                self._events.put(("backend", (self.config.evaluation_backend, "cpu", f"GPU unavailable; using CPU: {error}")))
            else:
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
    def _new_genome(rng: random.Random, sensor_config: SensorConfig | None = None) -> PolicyGenome:
        config = sensor_config if sensor_config is not None else SensorConfig()
        n = rng.randint(config.min_rays, config.max_rays)
        weights = (rng.uniform(-.25, .25), *(rng.uniform(-.8,.8) for _ in range(n)), rng.uniform(-.5,.8), *(rng.uniform(-.35,.35) for _ in range(n)))
        angles = tuple(sorted(rng.uniform(0.0, 2*pi) for _ in range(n)))
        return PolicyGenome(tuple(weights), angles)

    def _evaluate(self, genome: PolicyGenome | tuple[float, ...], generation: int, candidate: int, family_name: str | None = None, codename: str | None = None, parent_codes: tuple[str, ...] = ()) -> EpisodeResult | None:
        if not isinstance(genome, PolicyGenome):
            genome = PolicyGenome(tuple(genome), tuple(i*2*pi/12 for i in range(12)))
        family_name = family_name or founder_family(candidate, random.Random(self.config.seed ^ candidate ^ 0x5EEDC0DE))
        codename = codename or specimen_name(family_name, generation, candidate, parent_codes)
        policy = ReactivePolicy(genome, self.config.sensor_config)
        return evaluate_policy(self.config, policy, genome, generation, candidate,
                               family_name, codename, parent_codes, self._stop_event)

    @staticmethod
    def _summarize(generation: int, results: list[EpisodeResult], kill_percentage: float = 95.0,
                   protect_top: int = 0, survivor_candidates: tuple[int, ...] | None = None) -> GenerationSummary:
        ordered = sorted(results, key=lambda result: (-result.fitness, result.candidate))
        if survivor_candidates is None:
            survivor_candidates = select_survivors(results, kill_percentage, protect_top, random.Random(0))
        protected = tuple(r.candidate for r in ordered[:min(protect_top, len(ordered))])
        values = sorted(result.fitness for result in results); middle = len(values)//2
        median = values[middle] if len(values)%2 else (values[middle-1]+values[middle])/2
        return GenerationSummary(generation, ordered[0].fitness, median, sum(r.outcome is Outcome.SUCCESS for r in results), sum(r.outcome is Outcome.COLLISION for r in results), sum(r.outcome is Outcome.OUT_OF_FUEL for r in results), sum(r.outcome is Outcome.TIMEOUT for r in results), sum(r.fuel_consumed for r in results)/len(results), sum(r.fuel_recharged for r in results)/len(results), sum(r.fuel_remaining for r in results)/len(results), ordered[0], survivor_candidates, kill_percentage, sum(len(r.genome.ray_angles) for r in results)/len(results), sum(r.detector_fuel_consumed for r in results)/len(results), protected, protect_top)

    @staticmethod
    def _breed(results: list[EpisodeResult], rng: random.Random, kill_percentage: float = 95.0, sensor_config: SensorConfig | None = None, mutation_percentage: float = 0.0, survivor_candidates: tuple[int, ...] | None = None) -> list[PolicyGenome]:
        config = sensor_config if sensor_config is not None else SensorConfig()
        return TrainingRun._breed_named(results, rng, random.Random(0), kill_percentage, config, results[0].generation + 1, mutation_percentage, survivor_candidates)[0]

    @staticmethod
    def _breed_named(results: list[EpisodeResult], rng: random.Random, name_rng: random.Random, kill_percentage: float, sensor_config: SensorConfig, next_generation: int, mutation_percentage: float = 0.0, survivor_candidates: tuple[int, ...] | None = None, family_anchors=None) -> tuple[list[PolicyGenome], list[str], list[tuple[str,...]]]:
        ranked = sorted(results, key=lambda r:r.fitness, reverse=True)
        if survivor_candidates is None:
            survivor_candidates = select_survivors(ranked, kill_percentage, 0, random.Random(0))
        survivor_ids = set(survivor_candidates)
        survivors = [r for r in ranked if r.candidate in survivor_ids]
        genomes = [r.genome for r in survivors]
        families = [r.family_name for r in survivors]
        parents: list[tuple[str,...]] = [(r.codename,) for r in survivors]
        family_pools = {}
        for specimen in survivors:
            family_pools.setdefault(specimen.family_name, []).append(specimen)
        pools = list(family_pools.values())
        pool_weights = [max(1e-3, max(r.fitness for r in pool)) for pool in pools]
        anchors = family_anchors if family_anchors is not None else {}
        for specimen in results:
            anchors.setdefault(specimen.family_name, specimen.genome.ray_angles)
        def pick_from(pool):
            return max(rng.sample(pool, k=min(2, len(pool))), key=lambda r: r.fitness)
        def pick_pool():
            return rng.choices(pools, weights=pool_weights, k=1)[0]
        while len(genomes) < len(results):
            pool_a = pick_pool()
            a = pick_from(pool_a)
            # Prefer intra-family breeding (75%) to preserve compatible ray layouts,
            # while keeping 25% cross-family crossover for exploration.
            pool_b = pool_a if rng.random() < 0.75 else pick_pool()
            b = pick_from(pool_b)
            child = _crossbreed(a.genome, b.genome, rng, sensor_config, mutation_percentage)
            family = a.family_name
            if not similar_detectors(child.ray_angles, anchors[family]):
                family = branch_family(family, next_generation, len(genomes) + 1)
                anchors[family] = child.ray_angles
            genomes.append(child); families.append(family)
            parents.append(tuple(dict.fromkeys((a.codename, b.codename))))
        return genomes, families, parents


def _crossbreed(a: PolicyGenome, b: PolicyGenome, rng: random.Random, config: SensorConfig, mutation_percentage: float = 0.0) -> PolicyGenome:
    if not isfinite(mutation_percentage) or not 0.0 <= mutation_percentage <= 100.0:
        raise ValueError("mutation_percentage must be finite and between 0 and 100")
    mutation_rate = mutation_percentage / 100.0
    na, nb = len(a.ray_angles), len(b.ray_angles)
    n = max(config.min_rays, min(config.max_rays, round((na+nb)/2)))
    if rng.random() < mutation_rate:
        n = max(config.min_rays, min(config.max_rays, n + rng.choice((-1, 1))))
    # Keep each ray's angle and its steering/speed weights together through crossover.
    def parts(genome):
        count=len(genome.ray_angles); w=genome.weights
        rays=[(angle,w[1+i],w[2+count+i]) for i,angle in enumerate(genome.ray_angles)]
        return w[0], rays, w[1+count]
    pa,pb=parts(a),parts(b)
    def mix(x,y,lo=-4,hi=4,scale=.35):
        v = x if rng.random() < .5 else y
        if rng.random() < mutation_rate:
            v = rng.uniform(lo, hi) if rng.random() < .05 else v + rng.gauss(0, scale)
        return max(lo,min(hi,v))

    def mutate_angle(angle):
        return (angle + rng.gauss(0, .25)) % (2*pi) if rng.random() < mutation_rate else angle
    # Sampling a concatenated copy of identical layouts used to duplicate some
    # detectors and drop others even with mutation disabled. Recombine each
    # shared direction once; retain its policy weights as a matched trait.
    if a == b:
        available = list(pa[1])
    else:
        directions = {}
        for ray in pa[1] + pb[1]:
            if ray[0] not in directions or rng.random() < .5:
                directions[ray[0]] = ray
        available = list(directions.values())
    rays=[]
    while available and len(rays)<n:
        ray=available.pop(rng.randrange(len(available)))
        angle,turn_weight,speed_weight=ray
        rays.append((mutate_angle(angle), mix(turn_weight,turn_weight), mix(speed_weight,speed_weight)))
    while len(rays)<n:
        if mutation_rate == 0:
            rays.append(rng.choice(pa[1] + pb[1]))
        else:
            rays.append((rng.uniform(0,2*pi),rng.uniform(-.8,.8),rng.uniform(-.35,.35)))
    rays.sort(key=lambda ray: ray[0])
    weights=(mix(pa[0],pb[0]),*(ray[1] for ray in rays),mix(pa[2],pb[2]),*(ray[2] for ray in rays))
    return PolicyGenome(tuple(weights),tuple(ray[0] for ray in rays))


def _purge_seed(seed: int) -> int:
    return (seed ^ 0xA7C31F29D5E604B1) & ((1 << 64) - 1)


def select_survivors(results, kill_percentage: float, protect_top: int = 0,
                     rng: random.Random | None = None) -> tuple[int, ...]:
    """Choose one generation's survivors via fitness weighted purge sampling."""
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
    eligible = [r for r in values if r.candidate not in protected]
    purge_count = min(n - 1, len(eligible), int(n * kill_percentage / 100))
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
