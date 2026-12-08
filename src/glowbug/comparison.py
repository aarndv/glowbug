"""Equal-budget evolution versus random-movement batch comparisons."""

from __future__ import annotations

from queue import Empty, Queue
import random
from threading import Event, Thread

from .training import (
    EpisodeResult, RandomMovementPolicy, ReactivePolicy,
    TrainingConfig, TrainingRun, baseline_seed, evaluate_policy, summarize_results,
)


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
        name_rng = random.Random(config.seed ^ 0x5EEDC0DE)
        action_rng = random.Random(baseline_seed(config.seed))
        population = [TrainingRun._new_genome(population_rng, config.sensor_config)
                      for _ in range(config.population_size)]
        families = [f"{name_rng.choice(('Copper Moth', 'Glass Mantis', 'Amber Wasp', 'Cobalt Beetle', 'Moss Cicada', 'Silver Firefly', 'Ochre Cricket', 'Indigo Lacewing'))}-{index:02d}"
                    for index in range(1, config.population_size + 1)]
        parents: list[tuple[str, ...]] = [() for _ in population]
        for generation in range(1, config.generation_limit + 1):
            generation_results: list[EpisodeResult] = []
            for candidate, genome in enumerate(population, start=1):
                if self._stop_event.is_set():
                    break
                family = families[candidate - 1]
                codename = f"{family} G{generation:02d}-{candidate:02d}"
                evolved = evaluate_policy(
                    config, ReactivePolicy(genome, config.sensor_config),
                    genome, generation, candidate, family, codename, parents[candidate - 1], self._stop_event,
                )
                if evolved is None:
                    break
                self._events.put(("episode", ("evolved", evolved)))
                generation_results.append(evolved)

                action_seed = action_rng.getrandbits(64)
                random_result = evaluate_policy(
                    config, RandomMovementPolicy(action_seed, genome.ray_angles), genome,
                    generation, candidate, "Random movement", f"Random G{generation:02d}-{candidate:02d}",
                    stop_event=self._stop_event, baseline_action_seed=action_seed,
                )
                if random_result is None:
                    break
                self._events.put(("episode", ("random", random_result)))

            if len(generation_results) != config.population_size or self._stop_event.is_set():
                break
            self._events.put(("generation", TrainingRun._summarize(generation, generation_results, config.kill_percentage)))
            if generation < config.generation_limit:
                population, families, parents = TrainingRun._breed_named(
                    generation_results, variation_rng, name_rng, config.kill_percentage,
                    config.sensor_config, generation + 1, config.mutation_percentage,
                )
        self._events.put(("finished", "stopped" if self._stop_event.is_set() else "completed"))
