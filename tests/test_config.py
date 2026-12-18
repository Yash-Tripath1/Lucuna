import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lucuna.config import Config, INTERVENTIONS, MODELS


class ConfigTests(unittest.TestCase):
    def test_defaults_match_pilot_scale(self):
        config = Config().validated()
        self.assertEqual((config.agents, config.facts, config.top_k, config.rounds), (20, 24, 5, 100))
        self.assertEqual(config.seeds, tuple(range(1, 21)))
        self.assertEqual(config.models, MODELS)
        self.assertIn("social_rif", config.models)
        self.assertIn("force_private_recall", INTERVENTIONS)

    def test_json_round_trip_and_hash(self):
        config = Config(seeds=(7, 8), models=("baseline",), interventions=("none",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
            loaded = Config.from_json(path)
        self.assertEqual(loaded, config)
        self.assertEqual(loaded.sha256(), config.sha256())
        self.assertNotEqual(replace(config, seeds=(9,)).sha256(), config.sha256())

    def test_unknown_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown config keys"):
            Config.from_dict({"agent_count": 20})

    def test_invalid_values_are_rejected(self):
        cases = [
            replace(Config(), agents=1),
            replace(Config(), top_k=25),
            replace(Config(), categories=25),
            replace(Config(), seeds=(1, 1)),
            replace(Config(), seeds=(-1,)),
            replace(Config(), models=("not_a_model",)),
            replace(Config(), interventions=("swap_cue",), alternate_cue_category=0),
            replace(Config(), observation_noise=1.1),
            replace(Config(), cue_category=4),
            replace(Config(), null_permutations=-1),
            replace(Config(), record_recalls="yes"),
            replace(Config(), interventions=("mute_communication",), intervention_start=101),
            replace(Config(), cue_size=7),
        ]
        for config in cases:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    config.validated()

    def test_overrides(self):
        config = Config().with_overrides(seeds=(9,), record_recalls=False, observation_noise=0.2)
        self.assertEqual(config.seeds, (9,))
        self.assertFalse(config.record_recalls)
        self.assertEqual(config.observation_noise, 0.2)


if __name__ == "__main__":
    unittest.main()
