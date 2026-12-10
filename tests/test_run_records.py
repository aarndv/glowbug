import json
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

from glowbug.run_records import (
    load_run_record, make_record, record_to_dict, save_run_record, verify_episode,
)
from glowbug.training import EpisodeResult, PolicyGenome, TrainingConfig, evaluate_policy
from glowbug.training import ReactivePolicy
from glowbug.geometry import Course, Rect
from glowbug.maps import MapDefinition
from glowbug.simulation import Outcome
from glowbug.generation_io import (
    GenerationSnapshot, GenerationSpecimen, Specimen, load_generation,
    load_specimen, replace_specimen, save_generation, save_specimen,
)


class RunRecordTests(unittest.TestCase):
    def test_roundtrip_replay_and_reject_tampering_without_rewrite(self):
        gen_config = TrainingConfig(seed=19, population_size=1, generation_limit=4, step_limit=80)
        genome = PolicyGenome((0.125,) * 26, tuple(i * 6.283185307179586 / 12 for i in range(12)))
        snapshot = GenerationSnapshot(gen_config, 3, (GenerationSpecimen(1, genome, "River", "R-03", ("R-02",)),))
        specimen = Specimen(genome, "River", "R-03", ("R-02",))
        with tempfile.TemporaryDirectory() as tmp:
            generation_path = Path(tmp) / "active.glowgen.json"
            specimen_path = Path(tmp) / "one.glowspec.json"
            save_generation(snapshot, generation_path)
            save_specimen(specimen, specimen_path)
            loaded_generation = load_generation(generation_path)
            self.assertEqual(loaded_generation, snapshot)
            self.assertEqual(load_specimen(specimen_path), specimen)
            self.assertEqual(replace_specimen(loaded_generation, 1, specimen), snapshot)

        config = TrainingConfig(seed=7, population_size=1, generation_limit=1, step_limit=80, protect_top=1)
        genome = PolicyGenome((0.0,) * 26, tuple(i * 6.283185307179586 / 12 for i in range(12)))
        result = evaluate_policy(config, ReactivePolicy(genome, config.sensor_config), genome,
                                 1, 1, "Test family", "Test candidate")
        self.assertIsInstance(result, EpisodeResult)
        record = make_record("Persistence check", "training", config, {"evolved": (result,)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            save_run_record(record, path)
            loaded = load_run_record(path)
            self.assertEqual(loaded.config.protect_top, 1)
            self.assertEqual(record_to_dict(loaded)["fitness_version"], "ray-forage-survival-v8")
            self.assertEqual(record_to_dict(loaded), record_to_dict(record))
            verify_episode(loaded.results["evolved"][0])

            # A continued run keeps each generation's original course.
            continued_config = replace(config, generation_limit=2, map_definition=replace(config.map_definition, name="Changed course"))
            continued = evaluate_policy(continued_config, ReactivePolicy(genome, config.sensor_config), genome,
                                        2, 1, "Test family", "Continued candidate")
            continued_path = Path(tmp) / "continued.json"
            save_run_record(make_record("Changed map", "training", continued_config,
                                        {"evolved": (result, continued)}), continued_path)
            restored_results = load_run_record(continued_path).results["evolved"]
            self.assertEqual(tuple(r.map_definition for r in restored_results),
                             (config.map_definition, continued_config.map_definition))
            for restored_result in restored_results:
                verify_episode(restored_result)

            # A scoring rebalance must not change successful saved runs' scores.
            legacy_map = MapDefinition("Replay compatibility", Course(900, 650, Rect(30, 30, 840, 590), ()),
                                       (80., 550.), ((150., 550.),))
            legacy_config = replace(config, map_definition=legacy_map, goal_platform_enabled=False)
            winner = evaluate_policy(legacy_config, ReactivePolicy(genome, legacy_config.sensor_config), genome,
                                     1, 1, "Test family", "Legacy winner")
            self.assertIs(winner.outcome, Outcome.SUCCESS)
            speed_frac = (legacy_config.step_limit - winner.steps) / legacy_config.step_limit
            legacy_scores = (
                ("ray-only-route-progress-v4", 2000.0 + speed_frac * 1000.0),
                ("ray-only-exploration-v5", 2000.0 + speed_frac * 1000.0),
                ("ray-goal-overlap-v6", 2000.0 + speed_frac * 1000.0),
                ("ray-goal-priority-v7", 5000.0 + speed_frac * 2000.0),
            )
            for version, expected_score in legacy_scores:
                old = replace(winner, fitness_version=version, fitness=expected_score)
                legacy_path = Path(tmp) / "legacy.json"
                save_run_record(make_record("Legacy scoring", "training", legacy_config, {"evolved": (old,)}), legacy_path)
                restored = load_run_record(legacy_path).results["evolved"][0]
                self.assertEqual(restored.fitness, expected_score)
                verify_episode(restored)

            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["fitness_version"] = "unknown-fitness"
            path.write_text(json.dumps(saved), encoding="utf-8")
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                load_run_record(path)
            self.assertEqual(path.read_bytes(), before)

            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["fitness_version"] = record_to_dict(record)["fitness_version"]
            saved["results"]["evolved"][0]["action_trace"] = [[0.0, 100.0]]
            path.write_text(json.dumps(saved), encoding="utf-8")
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                load_run_record(path)
            self.assertEqual(path.read_bytes(), before)
