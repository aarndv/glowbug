import json
import tempfile
from pathlib import Path
import unittest

from glowbug.run_records import (
    load_run_record, make_record, record_to_dict, save_run_record, verify_episode,
)
from glowbug.training import EpisodeResult, PolicyGenome, TrainingConfig, evaluate_policy
from glowbug.training import ReactivePolicy


class RunRecordTests(unittest.TestCase):
    def test_roundtrip_replay_and_reject_tampering_without_rewrite(self):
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
            self.assertEqual(record_to_dict(loaded), record_to_dict(record))
            verify_episode(loaded.results["evolved"][0])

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
