"""Command-line interface and reproducible output files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from contextlib import ExitStack
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .analysis import AGGREGATE_FIELDS, SUMMARY_FIELDS, aggregate_summaries, summarize_run
from .config import Config, INTERVENTIONS
from .recovery_config import RecoveryConfig
from .recovery_output import run_recovery
from .simulation import RecallEvent, RoundMetrics, category_items, make_facts, simulate

OUTPUT_FILES = ("facts.csv", "rounds.csv", "recalls.csv", "summary.csv", "aggregate.csv", "config.json", "manifest.json")
ROUND_FIELDS = ["model", "intervention", "seed", *(field.name for field in fields(RoundMetrics))]
RECALL_FIELDS = ["model", "intervention", "seed", *(field.name for field in fields(RecallEvent))]
FACT_FIELDS = ["fact", "category", "initial_strength", "default_cue", "alternate_cue", "private_probe"]


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.8f}"
    return value


def csv_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: csv_value(value) for key, value in row.items()}


def writer(handle: Any, fieldnames: list[str]) -> csv.DictWriter:
    output = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
    output.writeheader()
    return output


def package_sha256() -> str:
    digest = hashlib.sha256()
    package_dir = Path(__file__).resolve().parent
    for path in sorted(package_dir.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path is not a directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_FILES if (output / name).exists()]
    if existing and not overwrite:
        raise ValueError(f"Output already contains Lucuna files ({', '.join(existing)}). Use --overwrite to replace them.")
    if overwrite:
        for name in existing:
            (output / name).unlink()


def parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ValueError("--seeds must be comma-separated integers, e.g. 1,2,3") from error
    if not seeds:
        raise ValueError("--seeds cannot be empty.")
    return seeds


def run_experiment(config: Config, output: Path, *, config_path: Path, overwrite: bool = False, quiet: bool = False) -> dict[str, Any]:
    config = config.validated()
    prepare_output(output, overwrite)
    started_at = datetime.now(timezone.utc).isoformat()
    facts = make_facts(config)
    summaries: list[dict[str, Any]] = []
    row_counts = {"facts": 0, "rounds": 0, "recalls": 0, "summary": 0, "aggregate": 0}
    default_cue = set(category_items(facts, config.cue_category)[: config.cue_size])
    alternate_cue = set(category_items(facts, config.alternate_cue_category)[: config.cue_size])
    private_probe = set(category_items(facts, config.private_probe_category)[: config.private_probe_size])

    with ExitStack() as stack:
        facts_handle = stack.enter_context((output / "facts.csv").open("w", encoding="utf-8", newline=""))
        rounds_handle = stack.enter_context((output / "rounds.csv").open("w", encoding="utf-8", newline=""))
        summary_handle = stack.enter_context((output / "summary.csv").open("w", encoding="utf-8", newline=""))
        aggregate_handle = stack.enter_context((output / "aggregate.csv").open("w", encoding="utf-8", newline=""))
        facts_writer = writer(facts_handle, FACT_FIELDS)
        rounds_writer = writer(rounds_handle, ROUND_FIELDS)
        summary_writer = writer(summary_handle, SUMMARY_FIELDS)
        aggregate_writer = writer(aggregate_handle, AGGREGATE_FIELDS)
        recalls_writer = None
        if config.record_recalls:
            recalls_handle = stack.enter_context((output / "recalls.csv").open("w", encoding="utf-8", newline=""))
            recalls_writer = writer(recalls_handle, RECALL_FIELDS)
        for fact in facts:
            facts_writer.writerow(csv_row({
                "fact": fact.id,
                "category": fact.category,
                "initial_strength": fact.initial_strength,
                "default_cue": fact.index in default_cue,
                "alternate_cue": fact.index in alternate_cue,
                "private_probe": fact.index in private_probe,
            }))
            row_counts["facts"] += 1
        for model in config.models:
            for intervention in config.interventions:
                if not quiet:
                    print(f"Running {model} / {intervention} ({len(config.seeds)} seeds)...", flush=True)
                for seed in config.seeds:
                    result = simulate(config, model, intervention, seed)
                    for row in result.rounds:
                        rounds_writer.writerow(csv_row({"model": model, "intervention": intervention, "seed": seed, **asdict(row)}))
                        row_counts["rounds"] += 1
                    if recalls_writer is not None:
                        for event in result.recalls:
                            recalls_writer.writerow(csv_row({"model": model, "intervention": intervention, "seed": seed, **asdict(event)}))
                            row_counts["recalls"] += 1
                    summary = summarize_run(result, config)
                    summaries.append(summary)
                    summary_writer.writerow(csv_row(summary))
                    row_counts["summary"] += 1
        for row in aggregate_summaries(summaries):
            aggregate_writer.writerow(csv_row(row))
            row_counts["aggregate"] += 1

    write_json(output / "config.json", config.to_dict())
    manifest = {
        "project": "Lucuna",
        "version": __version__,
        "config_file": str(config_path),
        "config_sha256": config.sha256(),
        "source_sha256": package_sha256(),
        "seeds": list(config.seeds),
        "models": list(config.models),
        "interventions": list(config.interventions),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_counts": row_counts,
        "output_files": [name for name in OUTPUT_FILES if (output / name).exists() or name == "manifest.json"],
        "note": "Simulation output only. No human data or identifiability claim is implied.",
    }
    write_json(output / "manifest.json", manifest)
    if not quiet:
        print(f"Done. {row_counts['rounds']} round rows; {row_counts['recalls']} recall rows. Output: {output}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lucuna", description="Lucuna: a seeded simulation of group recall agreement.")
    parser.add_argument("--version", action="version", version=f"Lucuna {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run a config-driven simulation sweep.")
    run.add_argument("--config", type=Path, default=Path("configs/pilot.json"), help="JSON config path (default: configs/pilot.json).")
    run.add_argument("--output", type=Path, default=Path("results/pilot"), help="Output directory (default: results/pilot).")
    run.add_argument("--seeds", type=parse_seeds, help="Override seeds, e.g. 1,2,3.")
    run.add_argument("--intervention", action="append", choices=INTERVENTIONS, help="Override interventions; may be repeated.")
    run.add_argument("--observation-noise", type=float, help="Override observation noise in [0, 1].")
    run.add_argument("--no-recalls", action="store_true", help="Do not write recalls.csv (reduces output size).")
    run.add_argument("--overwrite", action="store_true", help="Replace known Lucuna output files in the output directory.")
    run.add_argument("--quiet", action="store_true", help="Suppress progress messages.")
    validate = subparsers.add_parser("validate", help="Validate a JSON config without running it.")
    validate.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    recovery = subparsers.add_parser("recover", help="Run held-out model and parameter recovery.")
    recovery.add_argument("--config", type=Path, default=Path("configs/recovery.json"), help="Recovery JSON config path.")
    recovery.add_argument("--output", type=Path, default=Path("results/recovery"), help="Recovery output directory.")
    recovery.add_argument("--mode", choices=("both", "models", "parameters"), default="both", help="Analysis mode (default: both).")
    recovery.add_argument("--overwrite", action="store_true", help="Replace known recovery output files.")
    recovery.add_argument("--quiet", action="store_true", help="Suppress progress messages.")
    validate_recovery = subparsers.add_parser("validate-recovery", help="Validate a recovery JSON config without running it.")
    validate_recovery.add_argument("--config", type=Path, default=Path("configs/recovery.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in ("recover", "validate-recovery"):
            recovery_config = RecoveryConfig.from_json(args.config)
            if args.command == "validate-recovery":
                simulation_config = recovery_config.resolve_simulation_config(args.config)
                print(f"Valid recovery configuration: {recovery_config.name} | {len(recovery_config.models)} models | {len(recovery_config.train_seeds)} train seeds | {len(recovery_config.test_seeds)} test seeds | {simulation_config.rounds} rounds")
                return 0
            run_recovery(recovery_config, args.config, args.output, mode=args.mode, overwrite=args.overwrite, quiet=args.quiet)
            return 0
        config = Config.from_json(args.config)
        if args.command == "validate":
            model_word = "model" if len(config.models) == 1 else "models"
            intervention_word = "intervention" if len(config.interventions) == 1 else "interventions"
            seed_word = "seed" if len(config.seeds) == 1 else "seeds"
            round_word = "round" if config.rounds == 1 else "rounds"
            print(f"Valid configuration: {config.name} | {len(config.models)} {model_word} × {len(config.interventions)} {intervention_word} × {len(config.seeds)} {seed_word} × {config.rounds} {round_word}")
            return 0
        config = config.with_overrides(
            seeds=args.seeds,
            interventions=tuple(args.intervention) if args.intervention else None,
            record_recalls=False if args.no_recalls else None,
            observation_noise=args.observation_noise,
        )
        run_experiment(config, args.output, config_path=args.config, overwrite=args.overwrite, quiet=args.quiet)
        return 0
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
