"""Equal-budget evolution versus random-movement batch comparisons."""

from __future__ import annotations

from queue import Empty, Queue
import random
from threading import Event, Thread

from .simulation import Outcome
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
        population = [TrainingRun._new_genome(population_rng, config.sensor_config, config.brain_type)
                      for _ in range(config.population_size)]
        used_families: set[str] = set()
        families: list[str] = []
        for index in range(1, config.population_size + 1):
            fam = founder_family(index, name_rng, used=used_families)
            used_families.add(fam)
            families.append(fam)
        family_anchors = dict(zip(families, (genome.ray_angles for genome in population)))
        parents: list[tuple[str, ...]] = [() for _ in population]
        evaluator = TrainingRun(config)
        evaluator._stop_event = self._stop_event
        evaluator._events = self._events
        evaluator._configure_backend()
        best_ever_fitness = float("-inf")
        stagnant_generations = 0
        for generation in range(1, config.generation_limit + 1):
            action_seeds = [action_rng.getrandbits(64) for _ in population]
            def completed(evolved):
                self._events.put(("episode", ("evolved", evolved)))
                action_seed = action_seeds[evolved.candidate - 1]
                random_result = evaluate_policy(
                    config, RandomMovementPolicy(action_seed, evolved.genome.ray_angles, evolved.genome.ray_lengths), evolved.genome,
                    generation, evolved.candidate, "Random movement", f"Random G{generation:02d}-{evolved.candidate:02d}",
                    stop_event=self._stop_event, baseline_action_seed=action_seed,
                )
                if random_result is not None:
                    self._events.put(("episode", ("random", random_result)))
            generation_results = evaluator._evaluate_generation(population, generation, families, parents, completed)
            if len(generation_results) != config.population_size or self._stop_event.is_set():
                break
            survivors = select_survivors(generation_results, config.kill_percentage, config.protect_top, purge_rng)
            gen_best = max(r.fitness for r in generation_results)
            if gen_best > best_ever_fitness + 0.5:
                best_ever_fitness = gen_best
                stagnant_generations = 0
            else:
                stagnant_generations += 1
            success_rate = sum(r.outcome is Outcome.SUCCESS for r in generation_results) / len(generation_results)
            base_mut = config.mutation_percentage
            if config.adaptive_mutation:
                if success_rate >= 0.15:
                    effective_mutation = max(5.0, base_mut * 0.65)
                elif stagnant_generations >= 5:
                    effective_mutation = min(65.0, base_mut * (1.0 + 0.25 * (stagnant_generations - 4)))
                else:
                    effective_mutation = base_mut
            else:
                effective_mutation = base_mut
            self._events.put(("generation", TrainingRun._summarize(
                generation, generation_results, config.kill_percentage, config.protect_top, survivors,
                stagnant_generations=stagnant_generations, effective_mutation=effective_mutation)))
            if generation < config.generation_limit:
                immigrants = (min(max(1, len(generation_results) // 12), max(0, len(generation_results) - len(survivors)))
                              if (config.adaptive_mutation and stagnant_generations >= 5 and success_rate < 0.15) else 0)
                population, families, parents = TrainingRun._breed_named(
                    generation_results, variation_rng, name_rng, config.kill_percentage,
                    config.sensor_config, generation + 1, effective_mutation,
                    survivors,
                    family_anchors,
                    immigrants=immigrants,
                    brain_type=config.brain_type,
                )
        self._events.put(("finished", "stopped" if self._stop_event.is_set() else "completed"))
