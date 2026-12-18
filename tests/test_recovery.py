import csv
import json
import tempfile
import unittest
from pathlib import Path

from lucuna.config import Config
from lucuna.recovery import Sample, classify_samples, extract_run_features
from lucuna.recovery_config import RecoveryConfig
from lucuna.recovery_output import run_recovery
from lucuna.simulation import simulate


def small_config():
    return Config(
        agents=4, facts=8, categories=2, top_k=2, rounds=3, seeds=(1, 2, 3),
        intervention_start=2, null_permutations=0, record_recalls=True,
    ).validated()


class RecoveryTests(unittest.TestCase):
    def test_recovery_config_rejects_seed_leakage(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            RecoveryConfig(train_seeds=(1, 2), test_seeds=(2, 3)).validated()

    def test_recovery_rejects_disabled_recall_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = small_config()
            (root / "base.json").write_text(json.dumps(base.to_dict()), encoding="utf-8")
            recovery = RecoveryConfig(simulation_config="base.json", simulation_overrides={"record_recalls": False}, observation_sets=("agreement_endpoint",))
            with self.assertRaisesRegex(ValueError, "record_recalls must be true"):
                recovery.resolve_simulation_config(root / "recovery.json")

    def test_feature_extraction_shapes(self):
        config = small_config()
        result = simulate(config, "baseline", "none", 1)
        features = extract_run_features(result, config)
        self.assertEqual(len(features.sequence), 3 * 4 * 2)
        self.assertIn("agreement_r001", features.numeric["agreement_trajectory"])
        self.assertIn("rank_agreement_r001", features.numeric["recall_order"])
        self.assertEqual(features.numeric["recall_order"]["set_stability_r001"], 0.0)

    def test_numeric_classifier_and_ties(self):
        samples = [
            Sample("A", 1, 0.0, {"agreement_endpoint": {"x": 0.0}}),
            Sample("B", 1, 0.0, {"agreement_endpoint": {"x": 1.0}}),
            Sample("A", 2, 0.0, {"agreement_endpoint": {"x": 0.1}}),
            Sample("B", 2, 0.0, {"agreement_endpoint": {"x": 0.9}}),
        ]
        predictions = classify_samples(samples, observation_set="agreement_endpoint", labels=("A", "B"), train_seeds=(1,), test_seeds=(2,), noise=0.0, sequence_k=1, tie_tolerance=1e-9)
        self.assertEqual([prediction.predicted for prediction in predictions], ["A", "B"])
        tied = [
            Sample("A", 1, 0.0, {"agreement_endpoint": {"x": 0.5}}),
            Sample("B", 1, 0.0, {"agreement_endpoint": {"x": 0.5}}),
            Sample("A", 2, 0.0, {"agreement_endpoint": {"x": 0.5}}),
        ]
        prediction = classify_samples(tied, observation_set="agreement_endpoint", labels=("A", "B"), train_seeds=(1,), test_seeds=(2,), noise=0.0, sequence_k=1, tie_tolerance=1e-9)[0]
        self.assertEqual(prediction.predicted, "ambiguous")
        self.assertEqual(prediction.tied_labels, ("A", "B"))

    def test_raw_sequence_classifier(self):
        samples = [
            Sample("A", 1, 0.0, {}, (0, 1)),
            Sample("B", 1, 0.0, {}, (2, 3)),
            Sample("A", 2, 0.0, {}, (0, 1)),
        ]
        prediction = classify_samples(samples, observation_set="full_recall_sequence", labels=("A", "B"), train_seeds=(1,), test_seeds=(2,), noise=0.0, sequence_k=1, tie_tolerance=1e-9)[0]
        self.assertEqual(prediction.predicted, "A")
        self.assertEqual(prediction.best_distance, 0.0)

    def test_recovery_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = small_config()
            (root / "base.json").write_text(json.dumps(base.to_dict()), encoding="utf-8")
            recovery_data = {
                "name": "test_recovery",
                "simulation_config": "base.json",
                "simulation_overrides": {"null_permutations": 0, "record_recalls": True},
                "models": ["baseline", "peer_copying"],
                "train_seeds": [1, 2],
                "test_seeds": [3],
                "interventions": ["none", "mute_communication"],
                "observation_sets": ["agreement_endpoint", "agreement_trajectory", "recall_order", "full_recall_sequence", "interventions"],
                "noise_levels": [0.0],
                "parameter_grid": [{"model": "peer_copying", "parameter": "copy_strength", "values": [0.05, 0.2]}],
                "parameter_observation_sets": ["agreement_trajectory"],
                "sequence_k": 1,
                "tie_tolerance": 1e-9,
            }
            config_path = root / "recovery.json"
            config_path.write_text(json.dumps(recovery_data), encoding="utf-8")
            config = RecoveryConfig.from_json(config_path)
            output = root / "out"
            manifest = run_recovery(config, config_path, output, mode="both", quiet=True)
            self.assertTrue((output / "model_recovery_report.html").exists())
            self.assertEqual(manifest["row_counts"]["model_recovery_summary"], 5)
            self.assertEqual(manifest["row_counts"]["parameter_recovery_summary"], 1)
            self.assertEqual(manifest["row_counts"]["model_pair_distances"], 5)
            self.assertEqual(manifest["row_counts"]["intervention_effects"], 2)
            self.assertEqual(manifest["row_counts"]["intervention_effect_summary"], 2)
            self.assertEqual(manifest["row_counts"]["parameter_confusion_matrices"], 6)
            self.assertTrue((output / "model_pair_distances.csv").exists())
            with (output / "model_predictions.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 10)
            sequence_rows = [row for row in rows if row["observation_set"] == "full_recall_sequence"]
            self.assertEqual(len(sequence_rows), 2)
            with (output / "model_pair_distances.csv").open(newline="") as handle:
                pairs = list(csv.DictReader(handle))
            self.assertTrue(all(row["method"] in {"standardized_rms", "matched_seed_hamming"} for row in pairs))
            self.assertTrue(all(row["seed_count"] == "2" for row in pairs))
            feature_names = json.loads((output / "feature_names.json").read_text(encoding="utf-8"))
            self.assertEqual(feature_names["models"]["full_recall_sequence"], {"type": "categorical", "length": 24})
            with (output / "intervention_effects.csv").open(newline="") as handle:
                effects = list(csv.DictReader(handle))
            self.assertEqual({row["seed"] for row in effects}, {"3"})
            self.assertTrue(all(row["intervention"] == "mute_communication" for row in effects))


if __name__ == "__main__":
    unittest.main()
