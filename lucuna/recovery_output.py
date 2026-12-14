"""Recovery analysis orchestration, CSV outputs, and an HTML report."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .recovery import (
    AMBIGUOUS,
    INTERVENTION_EFFECT_METRICS,
    Prediction,
    Sample,
    build_model_samples,
    build_parameter_samples,
    classify_samples,
    confusion_rows,
    intervention_effect_rows,
    intervention_effect_summary,
    model_summary,
    parameter_confusion_rows,
    parameter_prediction_row,
    parameter_summary,
    pairwise_model_distances,
    prediction_row,
    value_label,
)
from .recovery_config import RecoveryConfig

OUTPUT_FILES = (
    "model_recovery_summary.csv",
    "model_predictions.csv",
    "confusion_matrices.csv",
    "model_pair_distances.csv",
    "intervention_effects.csv",
    "intervention_effect_summary.csv",
    "parameter_recovery_summary.csv",
    "parameter_predictions.csv",
    "parameter_confusion_matrices.csv",
    "feature_names.json",
    "recovery_config.json",
    "simulation_config.json",
    "manifest.json",
    "model_recovery_report.html",
)

MODEL_SUMMARY_FIELDS = ["observation_set", "noise", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "balanced_accuracy", "chance_accuracy", "correct", "total", "ambiguous", "ambiguous_rate", "mean_margin"]
MODEL_PREDICTION_FIELDS = ["observation_set", "noise", "seed", "true_label", "predicted_label", "correct", "ambiguous", "best_distance", "second_distance", "margin", "tied_labels"]
CONFUSION_FIELDS = ["observation_set", "noise", "true_label", "predicted_label", "count", "rate"]
PAIR_DISTANCE_FIELDS = ["observation_set", "noise", "model_a", "model_b", "centroid_distance", "matched_seed_distance", "seed_count", "method"]
INTERVENTION_EFFECT_FIELDS = ["model", "intervention", "noise", "seed", *(f"delta_{metric}" for metric in INTERVENTION_EFFECT_METRICS)]
INTERVENTION_SUMMARY_FIELDS = ["model", "intervention", "noise", "held_out_seeds", *(field for metric in INTERVENTION_EFFECT_METRICS for field in (f"mean_delta_{metric}", f"sd_delta_{metric}"))]
PARAMETER_SUMMARY_FIELDS = ["model", "parameter", "observation_set", "noise", "exact_accuracy", "chance_accuracy", "mae_nonambiguous", "rmse_nonambiguous", "ambiguous", "ambiguous_rate", "nonambiguous", "total"]
PARAMETER_PREDICTION_FIELDS = ["model", "parameter", "observation_set", "noise", "seed", "true_value", "predicted_value", "absolute_error", "relative_error", "correct", "ambiguous", "best_distance", "second_distance", "margin", "tied_labels"]
PARAMETER_CONFUSION_FIELDS = ["model", "parameter", "observation_set", "noise", "true_value", "predicted_value", "ambiguous", "count", "rate"]


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.8f}"
    return value


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path is not a directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_FILES if (output / name).exists()]
    if existing and not overwrite:
        raise ValueError(f"Output already contains recovery files ({', '.join(existing)}). Use --overwrite to replace them.")
    if overwrite:
        for name in existing:
            (output / name).unlink()


def _source_sha256() -> str:
    digest = hashlib.sha256()
    package_dir = Path(__file__).resolve().parent
    for path in sorted(package_dir.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _feature_names(samples: list[Sample], observation_sets: tuple[str, ...]) -> dict[str, Any]:
    if not samples:
        return {}
    sample = samples[0]
    output: dict[str, Any] = {}
    for observation_set in observation_sets:
        if observation_set == "full_recall_sequence":
            output[observation_set] = {"type": "categorical", "length": len(sample.sequence or ())}
        else:
            output[observation_set] = {"type": "numeric", "features": sorted(sample.features[observation_set])}
    return output


def _html_escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _format_optional(value: Any) -> str:
    return "" if value is None else f"{value:.3f}"


def _confusion_table(rows: list[dict[str, Any]], labels: tuple[str, ...], observation_set: str, noise: float) -> str:
    lookup = {(row["true_label"], row["predicted_label"]): row for row in rows if row["observation_set"] == observation_set and row["noise"] == noise}
    header = "".join(f"<th>{_html_escape(label)}</th>" for label in (*labels, AMBIGUOUS))
    body: list[str] = []
    for true_label in labels:
        cells: list[str] = []
        for predicted in (*labels, AMBIGUOUS):
            row = lookup.get((true_label, predicted), {"count": 0, "rate": 0.0})
            count = int(row["count"])
            rate = float(row["rate"])
            intensity = int(round(180 * rate))
            color = f"rgb({232 - intensity}, {246 - intensity // 2}, {246 - intensity // 2})" if rate else "#ffffff"
            text_color = "#ffffff" if rate >= 0.6 else "#14213d"
            cells.append(f'<td style="background:{color};color:{text_color}">{count}<span style="color:{text_color}">{rate:.0%}</span></td>')
        body.append(f"<tr><th>{_html_escape(true_label)}</th>{''.join(cells)}</tr>")
    return f'<div class="matrix"><h3>{_html_escape(observation_set)} | noise {_html_escape(noise)}</h3><table><thead><tr><th>True / predicted</th>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _top_confusions(rows: list[dict[str, Any]], observation_set: str, noise: float, limit: int = 5) -> list[dict[str, Any]]:
    pairs = [row for row in rows if row["observation_set"] == observation_set and row["noise"] == noise and row["true_label"] != row["predicted_label"] and row["count"] > 0]
    return sorted(pairs, key=lambda row: (-row["count"], row["true_label"], row["predicted_label"]))[:limit]


def write_report(path: Path, config: RecoveryConfig, model_summaries: list[dict[str, Any]], confusion: list[dict[str, Any]], parameter_summaries: list[dict[str, Any]], intervention_summaries: list[dict[str, Any]]) -> None:
    model_rows = "".join(
        f'<tr><td>{_html_escape(row["observation_set"])}</td><td>{row["noise"]:.2f}</td><td>{row["accuracy"]:.3f}</td><td>{_format_optional(row["accuracy_ci_low"])} to {_format_optional(row["accuracy_ci_high"])}</td><td>{row["balanced_accuracy"]:.3f}</td><td>{row["chance_accuracy"]:.3f}</td><td>{row["ambiguous"]} ({row["ambiguous_rate"]:.0%})</td><td>{row["total"]}</td></tr>'
        for row in model_summaries
    )
    parameter_rows = "".join(
        f'<tr><td>{_html_escape(row["model"])}</td><td>{_html_escape(row["parameter"])}</td><td>{_html_escape(row["observation_set"])}</td><td>{row["noise"]:.2f}</td><td>{row["exact_accuracy"]:.3f}</td><td>{row["chance_accuracy"]:.3f}</td><td>{_format_optional(row["mae_nonambiguous"])}</td><td>{row["ambiguous"]} ({row["ambiguous_rate"]:.0%})</td></tr>'
        for row in parameter_summaries
    )
    intervention_rows = "".join(
        f'<tr><td>{_html_escape(row["model"])}</td><td>{_html_escape(row["intervention"])}</td><td>{row["noise"]:.2f}</td><td>{_format_optional(row["mean_delta_agreement_post_mean"])}</td><td>{_format_optional(row["mean_delta_unique_post_mean"])}</td><td>{_format_optional(row["mean_delta_rank_agreement_post_mean"])}</td><td>{row["held_out_seeds"]}</td></tr>'
        for row in intervention_summaries
    )
    matrices = "".join(_confusion_table(confusion, config.models, observation_set, noise) for observation_set in config.observation_sets for noise in config.noise_levels) if model_summaries else '<p class="muted">Model recovery was not run.</p>'
    confusion_notes: list[str] = []
    for observation_set in config.observation_sets:
        for noise in config.noise_levels:
            top = _top_confusions(confusion, observation_set, noise)
            if top:
                items = "; ".join(f'{row["true_label"]} to {row["predicted_label"]}: {row["count"]}' for row in top)
                confusion_notes.append(f'<li><strong>{_html_escape(observation_set)} | noise {noise:.2f}:</strong> {_html_escape(items)}</li>')
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lucuna Model Recovery Report</title>
<style>
body{{font-family:Arial,sans-serif;color:#14213d;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.5}}
h1,h2,h3{{color:#14213d}}.note{{background:#e8f6f6;border-left:4px solid #087e8b;padding:14px 18px}}table{{width:100%;border-collapse:collapse;margin:14px 0 24px;font-size:13px}}th,td{{border:1px solid #d9e2ec;padding:8px;text-align:left}}thead th{{background:#14213d;color:white}}.matrix{{margin:28px 0}}.matrix td{{text-align:center;min-width:70px}}.matrix td span{{display:block;font-size:10px;color:#52606d}}.muted{{color:#52606d}}code{{color:#06616b}}
</style></head><body>
<h1>Lucuna Model Recovery Report</h1><p class="muted">Configuration: {_html_escape(config.name)} | Training seeds: {_html_escape(config.train_seeds)} | Test seeds: {_html_escape(config.test_seeds)}</p>
<div class="note"><strong>Interpretation:</strong> This is exploratory simulation-based recovery. Accuracy is conditional on the selected classifier, feature sets, parameter ranges, and seeds. Ambiguous predictions are counted as incorrect. No human-data inference is made.</div>
<h2>Model recovery summary</h2>{'<table><thead><tr><th>Observation set</th><th>Noise</th><th>Accuracy</th><th>95% Wilson interval</th><th>Balanced accuracy</th><th>Chance</th><th>Ambiguous</th><th>Total</th></tr></thead><tbody>' + model_rows + '</tbody></table>' if model_summaries else '<p class="muted">Model recovery was not run.</p>'}
<h2>Confusion matrices</h2>{matrices}
<h2>Largest confusions and ambiguities</h2>{'<ul>' + ''.join(confusion_notes) + '</ul>' if confusion_notes else '<p class="muted">No nonmatching predictions or ambiguities were recorded, or model recovery was not run.</p>'}
<h2>Parameter recovery summary</h2>{'<table><thead><tr><th>Model</th><th>Parameter</th><th>Observation set</th><th>Noise</th><th>Exact accuracy</th><th>Chance</th><th>MAE, nonambiguous</th><th>Ambiguous</th></tr></thead><tbody>' + parameter_rows + '</tbody></table>' if parameter_summaries else '<p class="muted">Parameter recovery was not run.</p>'}
<h2>Held-out intervention responses</h2>{'<p class="muted">Values are mean intervention-minus-none deltas in the post-intervention period. They are descriptive, not inferential tests. Unique facts are normalized by total facts.</p><table><thead><tr><th>Model</th><th>Intervention</th><th>Noise</th><th>Agreement delta</th><th>Unique-fact delta</th><th>Rank-agreement delta</th><th>Held-out seeds</th></tr></thead><tbody>' + intervention_rows + '</tbody></table>' if intervention_summaries else '<p class="muted">No model intervention responses were requested.</p>'}
<p class="muted">Raw sequence recovery uses Hamming distance on ordered item IDs. It is label-sensitive and may be affected by seed-specific tie order. A low score is not proof of structural non-identifiability.</p>
</body></html>'''
    path.write_text(html, encoding="utf-8")


def run_recovery(config: RecoveryConfig, config_path: Path, output: Path, *, mode: str = "both", overwrite: bool = False, quiet: bool = False) -> dict[str, Any]:
    if mode not in ("both", "models", "parameters"):
        raise ValueError("mode must be both, models, or parameters.")
    if mode in ("both", "parameters") and not config.parameter_grid:
        if mode == "parameters":
            raise ValueError("No parameter_grid is defined in the recovery config.")
    config = config.validated()
    simulation_config = config.resolve_simulation_config(config_path)
    _prepare_output(output, overwrite)
    started_at = datetime.now(timezone.utc).isoformat()
    model_summaries: list[dict[str, Any]] = []
    model_predictions: list[dict[str, Any]] = []
    confusion: list[dict[str, Any]] = []
    pair_distances: list[dict[str, Any]] = []
    intervention_effects: list[dict[str, Any]] = []
    intervention_summaries: list[dict[str, Any]] = []
    parameter_summaries: list[dict[str, Any]] = []
    parameter_predictions: list[dict[str, Any]] = []
    parameter_confusion: list[dict[str, Any]] = []
    feature_names: dict[str, Any] = {}
    if mode in ("both", "models"):
        if not quiet:
            print("Building model recovery samples...", flush=True)
        samples = build_model_samples(config, simulation_config)
        intervention_effects = intervention_effect_rows(samples, config)
        intervention_summaries = intervention_effect_summary(intervention_effects, config)
        feature_names["models"] = _feature_names(samples, config.observation_sets)
        for observation_set in config.observation_sets:
            for noise in config.noise_levels:
                predictions = classify_samples(samples, observation_set=observation_set, labels=config.models, train_seeds=config.train_seeds, test_seeds=config.test_seeds, noise=noise, sequence_k=config.sequence_k, tie_tolerance=config.tie_tolerance)
                model_summaries.append(model_summary(predictions, config.models, observation_set, noise))
                model_predictions.extend(prediction_row(prediction) for prediction in predictions)
                confusion.extend(confusion_rows(predictions, config.models, observation_set, noise))
                pair_distances.extend(pairwise_model_distances(samples, config.models, config.train_seeds, observation_set, noise))
    if mode in ("both", "parameters") and config.parameter_grid:
        if not quiet:
            print("Building parameter recovery samples...", flush=True)
        parameter_samples = build_parameter_samples(config, simulation_config)
        for spec in config.parameter_grid:
            samples = parameter_samples[(spec.model, spec.parameter)]
            feature_names[f"{spec.model}.{spec.parameter}"] = _feature_names(samples, config.parameter_observation_sets)
            labels = tuple(value_label(value) for value in spec.values)
            for observation_set in config.parameter_observation_sets:
                for noise in config.noise_levels:
                    predictions = classify_samples(samples, observation_set=observation_set, labels=labels, train_seeds=config.train_seeds, test_seeds=config.test_seeds, noise=noise, sequence_k=config.sequence_k, tie_tolerance=config.tie_tolerance)
                    parameter_summaries.append(parameter_summary(predictions, spec, observation_set, noise))
                    parameter_predictions.extend(parameter_prediction_row(prediction) for prediction in predictions)
                    parameter_confusion.extend(parameter_confusion_rows(predictions, spec, observation_set, noise))
    _write_csv(output / "model_recovery_summary.csv", MODEL_SUMMARY_FIELDS, model_summaries)
    _write_csv(output / "model_predictions.csv", MODEL_PREDICTION_FIELDS, model_predictions)
    _write_csv(output / "confusion_matrices.csv", CONFUSION_FIELDS, confusion)
    _write_csv(output / "model_pair_distances.csv", PAIR_DISTANCE_FIELDS, pair_distances)
    _write_csv(output / "intervention_effects.csv", INTERVENTION_EFFECT_FIELDS, intervention_effects)
    _write_csv(output / "intervention_effect_summary.csv", INTERVENTION_SUMMARY_FIELDS, intervention_summaries)
    _write_csv(output / "parameter_recovery_summary.csv", PARAMETER_SUMMARY_FIELDS, parameter_summaries)
    _write_csv(output / "parameter_predictions.csv", PARAMETER_PREDICTION_FIELDS, parameter_predictions)
    _write_csv(output / "parameter_confusion_matrices.csv", PARAMETER_CONFUSION_FIELDS, parameter_confusion)
    _write_json(output / "feature_names.json", feature_names)
    _write_json(output / "recovery_config.json", config.to_dict())
    _write_json(output / "simulation_config.json", simulation_config.to_dict())
    write_report(output / "model_recovery_report.html", config, model_summaries, confusion, parameter_summaries, intervention_summaries)
    row_counts = {
        "model_recovery_summary": len(model_summaries),
        "model_predictions": len(model_predictions),
        "confusion_matrices": len(confusion),
        "model_pair_distances": len(pair_distances),
        "intervention_effects": len(intervention_effects),
        "intervention_effect_summary": len(intervention_summaries),
        "parameter_recovery_summary": len(parameter_summaries),
        "parameter_predictions": len(parameter_predictions),
        "parameter_confusion_matrices": len(parameter_confusion),
    }
    manifest = {
        "project": "Lucuna",
        "version": __version__,
        "mode": mode,
        "config_file": str(config_path),
        "config_sha256": config.sha256(),
        "simulation_config_sha256": simulation_config.sha256(),
        "source_sha256": _source_sha256(),
        "train_seeds": list(config.train_seeds),
        "test_seeds": list(config.test_seeds),
        "models": list(config.models),
        "interventions": list(config.interventions),
        "observation_sets": list(config.observation_sets),
        "noise_levels": list(config.noise_levels),
        "parameter_grid": [
            {"model": spec.model, "parameter": spec.parameter, "values": list(spec.values)}
            for spec in config.parameter_grid
        ],
        "classifier": {"numeric": "nearest_centroid", "full_recall_sequence": "class_conditional_nearest_neighbor", "sequence_k": config.sequence_k, "tie_tolerance": config.tie_tolerance},
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_counts": row_counts,
        "output_files": [name for name in OUTPUT_FILES if (output / name).exists()],
        "note": "Exploratory simulation-based recovery. No human-data inference is made.",
    }
    _write_json(output / "manifest.json", manifest)
    if not quiet:
        print(f"Recovery complete. Output: {output}")
    return manifest
