import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from lucuna.cli import main
from lucuna.config import Config


def write_config(path: Path) -> Config:
    config = Config(
        name="test", agents=4, facts=8, categories=2, top_k=2, rounds=3,
        seeds=(1, 2), models=("baseline", "peer_copying"), interventions=("none",),
        intervention_start=2, null_permutations=3, null_pairs=0, null_swaps=20,
        record_recalls=True,
    ).validated()
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    return config


def csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class CliTests(unittest.TestCase):
    def test_run_outputs_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config = write_config(config_path)
            output = root / "out"
            self.assertEqual(main(["run", "--config", str(config_path), "--output", str(output), "--quiet"]), 0)
            self.assertEqual(len(csv_rows(output / "facts.csv")), 8)
            self.assertEqual(len(csv_rows(output / "rounds.csv")), 12)
            self.assertEqual(len(csv_rows(output / "recalls.csv")), 96)
            self.assertEqual(len(csv_rows(output / "summary.csv")), 4)
            self.assertEqual(len(csv_rows(output / "aggregate.csv")), 2)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["seeds"], [1, 2])
            self.assertEqual(manifest["config_sha256"], config.sha256())
            self.assertEqual(manifest["row_counts"]["recalls"], 96)
            self.assertEqual(json.loads((output / "config.json").read_text(encoding="utf-8")), config.to_dict())

    def test_overwrite_guard_and_no_recalls_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            write_config(config_path)
            output = root / "out"
            args = ["run", "--config", str(config_path), "--output", str(output), "--quiet"]
            self.assertEqual(main(args), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 2)
            self.assertEqual(main(args + ["--overwrite", "--no-recalls", "--seeds", "9"]), 0)
            self.assertFalse((output / "recalls.csv").exists())
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["seeds"], [9])
            self.assertEqual(manifest["row_counts"]["recalls"], 0)

    def test_validate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            write_config(path)
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(main(["validate", "--config", str(path)]), 0)
            self.assertIn("Valid configuration: test", captured.getvalue())

    def test_validate_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_config(root / "base.json")
            recovery_path = root / "recovery.json"
            recovery_path.write_text(json.dumps({
                "name": "test_recovery",
                "simulation_config": "base.json",
                "models": ["baseline", "peer_copying"],
                "train_seeds": [1],
                "test_seeds": [2],
                "observation_sets": ["agreement_endpoint"],
            }), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(main(["validate-recovery", "--config", str(recovery_path)]), 0)
            self.assertIn("Valid recovery configuration: test_recovery", captured.getvalue())


if __name__ == "__main__":
    unittest.main()
