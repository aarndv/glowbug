"""Equal-budget evolution versus random-movement batch comparisons."""

from __future__ import annotations

from queue import Empty, Queue
import random
from threading import Event, Thread

from .training import (
    EpisodeResult, RandomMovementPolicy,
    TrainingConfig, TrainingRun, baseline_seed, evaluate_policy, summarize_results,
    _purge_seed, select_survivors,
)

from .families import founder_family


class ComparisonRun:
    """Run matching evolved and random episodes on a worker thread.

    Events are ``('started', config)``, ``('episode', (group, result))``,
    optional ``('generation', GenerationSummary)``, ``('finished', status)``
    and ``('error', message)``. Group is ``'evolved'`` or ``'random'``.
    Both groups have population_size * generation_limit configured episodes.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self._events: Queue[tuple[str, object]] = Queue()
        self._stop_event = Event()
        self._thread: Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def episode_budget(self) -> int:
        return self.config.population_size * self.config.generation_limit

    @property
    def step_budget_per_group(self) -> int:
        return self.episode_budget * self.config.step_limit

    def start(self) -> None:
        if self.running:
            raise RuntimeError("This comparison run is already active")
        self._thread = Thread(target=self._run, name="glowbug-comparison", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def drain_events(self) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return events

    def _run(self) -> None:
        try:
            self._run_comparison()
        except Exception as error:
            self._events.put(("error", f"{type(error).__name__}: {error}"))

    def _run_comparison(self) -> None:
        config = self.config
        self._events.put(("started", config))
        population_rng = random.Random(config.seed)
        variation_rng = random.Random(config.seed + 1_592_645_503)
        purge_rng = random.Random(_purge_seed(config.seed))
        name_rng = random.Random(config.seed ^ 0x5EEDC0DE)
        action_rng = random.Random(baseline_seed(config.seed))
        population = [TrainingRun._new_genome(population_rng, config.sensor_config)
                      for _ in range(config.population_size)]
        families = [founder_family(index, name_rng) for index in range(1, config.population_size + 1)]
        family_anchors = dict(zip(families, (genome.ray_angles for genome in population)))
        parents: list[tuple[str, ...]] = [() for _ in population]
        evaluator = TrainingRun(config)
        evaluator._stop_event = self._stop_event
        evaluator._events = self._events
        evaluator._configure_backend()
        for generation in range(1, config.generation_limit + 1):
            action_seeds = [action_rng.getrandbits(64) for _ in population]
            def completed(evolved):
                self._events.put(("episode", ("evolved", evolved)))
                action_seed = action_seeds[evolved.candidate - 1]
                random_result = evaluate_policy(
                    config, RandomMovementPolicy(action_seed, evolved.genome.ray_angles), evolved.genome,
                    generation, evolved.candidate, "Random movement", f"Random G{generation:02d}-{evolved.candidate:02d}",
                    stop_event=self._stop_event, baseline_action_seed=action_seed,
                )
                if random_result is not None:
                    self._events.put(("episode", ("random", random_result)))
            generation_results = evaluator._evaluate_generation(population, generation, families, parents, completed)
            if len(generation_results) != config.population_size or self._stop_event.is_set():
                break
            survivors = select_survivors(generation_results, config.kill_percentage, config.protect_top, purge_rng)
            self._events.put(("generation", TrainingRun._summarize(
                generation, generation_results, config.kill_percentage, config.protect_top, survivors)))
            if generation < config.generation_limit:
                population, families, parents = TrainingRun._breed_named(
                    generation_results, variation_rng, name_rng, config.kill_percentage,
                    config.sensor_config, generation + 1, config.mutation_percentage,
                    survivors,
                    family_anchors,
                )
        self._events.put(("finished", "stopped" if self._stop_event.is_set() else "completed"))
