"""Held-out model and parameter recovery from simulated observations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .config import Config
from .recovery_config import OBSERVATION_SETS, ParameterSpec, RecoveryConfig
from .simulation import RunResult, simulate

AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class RunFeatures:
    numeric: dict[str, dict[str, float]]
    summary: dict[str, float]
    sequence: tuple[int, ...]


@dataclass(frozen=True)
class Sample:
    label: str
    seed: int
    noise: float
    features: dict[str, dict[str, float]]
    sequence: tuple[int, ...] | None = None
    model: str | None = None
    parameter: str | None = None
    value: float | None = None


@dataclass(frozen=True)
class Prediction:
    label: str
    seed: int
    noise: float
    observation_set: str
    predicted: str
    correct: bool
    ambiguous: bool
    best_distance: float
    second_distance: float
    margin: float
    tied_labels: tuple[str, ...]
    model: str | None = None
    parameter: str | None = None
    value: float | None = None


def value_label(value: float) -> str:
    return format(value, ".12g")


def _ordered_recalls(result: RunResult, config: Config) -> list[list[tuple[int, ...]]]:
    grouped: list[list[list[tuple[int, int]]]] = [
        [[] for _ in range(config.agents)] for _ in range(config.rounds)
    ]
    for event in result.recalls:
        grouped[event.round - 1][event.agent].append((event.rank, int(event.fact[1:])))
    output: list[list[tuple[int, ...]]] = []
    for round_index, agents in enumerate(grouped, start=1):
        round_recalls: list[tuple[int, ...]] = []
        for agent, entries in enumerate(agents):
            if len(entries) != config.top_k:
                raise ValueError(f"Missing recall events for round {round_index}, agent {agent}.")
            ordered = tuple(item for _, item in sorted(entries))
            if len(set(ordered)) != config.top_k:
                raise ValueError(f"Duplicate recall items for round {round_index}, agent {agent}.")
            round_recalls.append(ordered)
        output.append(round_recalls)
    return output


def _jaccard(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    a, b = set(left), set(right)
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _rank_metrics(recalls: list[tuple[int, ...]], previous: list[tuple[int, ...]] | None, speaker: int, facts: int) -> dict[str, float]:
    agents = len(recalls)
    top_k = len(recalls[0])
    pairs = agents * (agents - 1) // 2
    rank_agreement = 0.0
    rank_entropy = 0.0
    rank_top_share = 0.0
    entropy_denominator = math.log2(min(agents, facts)) if min(agents, facts) > 1 else 1.0
    for rank in range(top_k):
        counts = Counter(items[rank] for items in recalls)
        matching_pairs = sum(count * (count - 1) // 2 for count in counts.values())
        rank_agreement += matching_pairs / pairs if pairs else 0.0
        entropy = -sum((count / agents) * math.log2(count / agents) for count in counts.values())
        rank_entropy += entropy / entropy_denominator
        rank_top_share += max(counts.values(), default=0) / agents
    rank_agreement /= top_k
    rank_entropy /= top_k
    rank_top_share /= top_k
    if previous is None:
        set_stability = 0.0
        rank_stability = 0.0
    else:
        set_stability = statistics.fmean(_jaccard(current, prior) for current, prior in zip(recalls, previous))
        rank_stability = statistics.fmean(
            sum(a == b for a, b in zip(current, prior)) / top_k
            for current, prior in zip(recalls, previous)
        )
    speaker_rank_overlap = statistics.fmean(
        sum(a == b for a, b in zip(recalls[speaker], items)) / top_k
        for agent, items in enumerate(recalls) if agent != speaker
    )
    return {
        "rank_agreement": rank_agreement,
        "rank_entropy": rank_entropy,
        "rank_top_share": rank_top_share,
        "set_stability": set_stability,
        "rank_stability": rank_stability,
        "speaker_rank_overlap": speaker_rank_overlap,
    }


def extract_run_features(result: RunResult, config: Config) -> RunFeatures:
    """Extract nested observation sets from one run, including ordered recall."""
    if not config.record_recalls:
        raise ValueError("record_recalls must be true for recovery feature extraction.")
    ordered = _ordered_recalls(result, config)
    agreement: dict[str, float] = {}
    diversity: dict[str, float] = {}
    order: dict[str, float] = {}
    rank_values: dict[str, list[float]] = defaultdict(list)
    previous: list[tuple[int, ...]] | None = None
    for round_index, (row, recalls) in enumerate(zip(result.rounds, ordered), start=1):
        key = f"r{round_index:03d}"
        agreement[f"agreement_{key}"] = row.agreement_jaccard
        diversity[f"unique_{key}"] = row.unique_facts / config.facts
        diversity[f"top_share_{key}"] = row.top_item_share
        rank = _rank_metrics(recalls, previous, row.speaker_agent, config.facts)
        for name, value in rank.items():
            order[f"{name}_{key}"] = value
            rank_values[name].append(value)
        order[f"speaker_set_overlap_{key}"] = row.speaker_overlap
        previous = recalls
    agreement_values = [row.agreement_jaccard for row in result.rounds]
    unique_values = [row.unique_facts / config.facts for row in result.rounds]
    agreement_summary = {
        "agreement_final": agreement_values[-1],
        "agreement_mean": statistics.fmean(agreement_values),
        "agreement_std": statistics.pstdev(agreement_values) if len(agreement_values) > 1 else 0.0,
        "agreement_slope": (agreement_values[-1] - agreement_values[0]) / max(1, len(agreement_values) - 1),
    }
    post_rows = [row for row in result.rounds if row.round >= config.intervention_start]
    post_agreement = [row.agreement_jaccard for row in post_rows]
    post_unique = [row.unique_facts / config.facts for row in post_rows]
    summary = {
        **agreement_summary,
        "agreement_post_mean": statistics.fmean(post_agreement) if post_agreement else agreement_values[-1],
        "unique_final": unique_values[-1],
        "unique_mean": statistics.fmean(unique_values),
        "unique_post_mean": statistics.fmean(post_unique) if post_unique else unique_values[-1],
    }
    for name, values in rank_values.items():
        summary[f"{name}_mean"] = statistics.fmean(values)
        post = values[config.intervention_start - 1 :]
        summary[f"{name}_post_mean"] = statistics.fmean(post) if post else values[-1]
    numeric = {
        "agreement_endpoint": {"agreement_final": agreement_values[-1]},
        "agreement_trajectory": {**agreement, **agreement_summary},
        "agreement_diversity": {**agreement, **agreement_summary, **diversity, "unique_mean": summary["unique_mean"], "unique_final": summary["unique_final"]},
        "recall_order": {**agreement, **agreement_summary, **diversity, **order, **{key: value for key, value in summary.items() if key not in agreement_summary}},
    }
    sequence = tuple(item for round_recalls in ordered for agent_recalls in round_recalls for item in agent_recalls)
    return RunFeatures(numeric, summary, sequence)


def intervention_features(none: RunFeatures, runs: dict[str, RunFeatures], interventions: tuple[str, ...], config: Config) -> dict[str, float]:
    features = dict(none.numeric["recall_order"])
    for intervention in interventions:
        if intervention == "none":
            continue
        current = runs[intervention]
        for name, baseline_value in none.summary.items():
            features[f"{intervention}.delta_{name}"] = current.summary[name] - baseline_value
        for round_index in range(config.intervention_start, config.rounds + 1):
            key = f"r{round_index:03d}"
            for metric in ("agreement", "unique"):
                feature = f"{metric}_{key}"
                baseline = none.numeric["agreement_diversity"][feature]
                features[f"{intervention}.delta_{feature}"] = current.numeric["agreement_diversity"][feature] - baseline
    return features


def _simulate_bundle(
    base_config: Config,
    model: str,
    seed: int,
    noise: float,
    interventions: tuple[str, ...],
    need_interventions: bool,
    parameter: str | None = None,
    value: float | None = None,
) -> tuple[RunFeatures, dict[str, RunFeatures]]:
    overrides: dict[str, Any] = {"observation_noise": noise}
    if parameter is not None and value is not None:
        overrides[parameter] = value
    config = replace(base_config, **overrides).validated()
    active = interventions if need_interventions else ("none",)
    runs: dict[str, RunFeatures] = {}
    for intervention in active:
        result = simulate(config, model, intervention, seed)
        runs[intervention] = extract_run_features(result, config)
    return runs["none"], runs


def build_model_samples(recovery: RecoveryConfig, base_config: Config) -> list[Sample]:
    samples: list[Sample] = []
    seeds = recovery.train_seeds + recovery.test_seeds
    need_interventions = "interventions" in recovery.observation_sets
    for noise in recovery.noise_levels:
        for model in recovery.models:
            for seed in seeds:
                none, runs = _simulate_bundle(base_config, model, seed, noise, recovery.interventions, need_interventions)
                features = dict(none.numeric)
                if need_interventions:
                    features["interventions"] = intervention_features(none, runs, recovery.interventions, base_config)
                sequence = none.sequence if "full_recall_sequence" in recovery.observation_sets else None
                samples.append(Sample(model, seed, noise, features, sequence, model=model))
    return samples


def build_parameter_samples(recovery: RecoveryConfig, base_config: Config) -> dict[tuple[str, str], list[Sample]]:
    output: dict[tuple[str, str], list[Sample]] = {}
    seeds = recovery.train_seeds + recovery.test_seeds
    need_interventions = "interventions" in recovery.parameter_observation_sets
    for spec in recovery.parameter_grid:
        samples: list[Sample] = []
        for noise in recovery.noise_levels:
            for value in spec.values:
                for seed in seeds:
                    none, runs = _simulate_bundle(base_config, spec.model, seed, noise, recovery.interventions, need_interventions, spec.parameter, value)
                    features = dict(none.numeric)
                    if need_interventions:
                        features["interventions"] = intervention_features(none, runs, recovery.interventions, base_config)
                    sequence = none.sequence if "full_recall_sequence" in recovery.parameter_observation_sets else None
                    samples.append(Sample(value_label(value), seed, noise, features, sequence, model=spec.model, parameter=spec.parameter, value=value))
        output[(spec.model, spec.parameter)] = samples
    return output


def _numeric_keys(samples: list[Sample], observation_set: str) -> list[str]:
    keys = sorted(samples[0].features[observation_set])
    for sample in samples[1:]:
        if sorted(sample.features[observation_set]) != keys:
            raise ValueError(f"Feature dimensions differ for {observation_set}.")
    return keys


def _standardization(samples: list[Sample], observation_set: str, keys: list[str]) -> dict[str, float]:
    scales: dict[str, float] = {}
    for key in keys:
        values = [sample.features[observation_set][key] for sample in samples]
        deviation = statistics.pstdev(values) if len(values) > 1 else 0.0
        scales[key] = deviation if deviation > 1e-12 else 1.0
    return scales


def _numeric_distance(left: dict[str, float], right: dict[str, float], keys: list[str], scales: dict[str, float]) -> float:
    return math.sqrt(statistics.fmean(((left[key] - right[key]) / scales[key]) ** 2 for key in keys))


def _hamming(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("Raw recall sequences have different lengths.")
    if not left:
        return 0.0
    return sum(a != b for a, b in zip(left, right)) / len(left)


def _choose(distances: dict[str, float], labels: tuple[str, ...], tolerance: float) -> tuple[str, float, float, float, tuple[str, ...]]:
    ordered = sorted(labels, key=lambda label: distances[label])
    best = distances[ordered[0]]
    second = distances[ordered[1]] if len(ordered) > 1 else best
    tied = tuple(label for label in labels if distances[label] <= best + tolerance)
    predicted = AMBIGUOUS if len(tied) > 1 else ordered[0]
    return predicted, best, second, second - best, tied if len(tied) > 1 else ()


def classify_samples(
    samples: list[Sample],
    *,
    observation_set: str,
    labels: tuple[str, ...],
    train_seeds: tuple[int, ...],
    test_seeds: tuple[int, ...],
    noise: float,
    sequence_k: int,
    tie_tolerance: float,
) -> list[Prediction]:
    selected = [sample for sample in samples if sample.noise == noise]
    train = [sample for sample in selected if sample.seed in train_seeds]
    test = [sample for sample in selected if sample.seed in test_seeds]
    if not train or not test:
        raise ValueError("No training or test samples for the selected noise level.")
    if observation_set == "full_recall_sequence":
        if any(sample.sequence is None for sample in train + test):
            raise ValueError("Raw recall sequences are unavailable.")
        predictions: list[Prediction] = []
        for sample in test:
            distances: dict[str, float] = {}
            for label in labels:
                class_samples = [item for item in train if item.label == label]
                if not class_samples:
                    raise ValueError(f"No training samples for {label}.")
                values = sorted(_hamming(sample.sequence or (), item.sequence or ()) for item in class_samples)
                k = min(sequence_k, len(values))
                distances[label] = statistics.fmean(values[:k])
            predicted, best, second, margin, tied = _choose(distances, labels, tie_tolerance)
            predictions.append(Prediction(sample.label, sample.seed, noise, observation_set, predicted, predicted == sample.label, predicted == AMBIGUOUS, best, second, margin, tied, sample.model, sample.parameter, sample.value))
        return predictions
    keys = _numeric_keys(train, observation_set)
    scales = _standardization(train, observation_set, keys)
    centroids: dict[str, dict[str, float]] = {}
    for label in labels:
        class_samples = [sample for sample in train if sample.label == label]
        if not class_samples:
            raise ValueError(f"No training samples for {label}.")
        centroids[label] = {key: statistics.fmean(sample.features[observation_set][key] for sample in class_samples) for key in keys}
    predictions = []
    for sample in test:
        distances = {label: _numeric_distance(sample.features[observation_set], centroids[label], keys, scales) for label in labels}
        predicted, best, second, margin, tied = _choose(distances, labels, tie_tolerance)
        predictions.append(Prediction(sample.label, sample.seed, noise, observation_set, predicted, predicted == sample.label, predicted == AMBIGUOUS, best, second, margin, tied, sample.model, sample.parameter, sample.value))
    return predictions


def pairwise_model_distances(
    samples: list[Sample],
    labels: tuple[str, ...],
    train_seeds: tuple[int, ...],
    observation_set: str,
    noise: float,
) -> list[dict[str, Any]]:
    selected = [sample for sample in samples if sample.noise == noise and sample.seed in train_seeds]
    rows: list[dict[str, Any]] = []
    if observation_set == "full_recall_sequence":
        by_key = {(sample.label, sample.seed): sample.sequence or () for sample in selected}
        for left, right in combinations(labels, 2):
            distances = [_hamming(by_key[(left, seed)], by_key[(right, seed)]) for seed in train_seeds]
            rows.append({"observation_set": observation_set, "noise": noise, "model_a": left, "model_b": right, "centroid_distance": None, "matched_seed_distance": statistics.fmean(distances), "seed_count": len(distances), "method": "matched_seed_hamming"})
        return rows
    keys = _numeric_keys(selected, observation_set)
    scales = _standardization(selected, observation_set, keys)
    by_key = {(sample.label, sample.seed): sample.features[observation_set] for sample in selected}
    centroids = {
        label: {key: statistics.fmean(sample.features[observation_set][key] for sample in selected if sample.label == label) for key in keys}
        for label in labels
    }
    for left, right in combinations(labels, 2):
        matched = [_numeric_distance(by_key[(left, seed)], by_key[(right, seed)], keys, scales) for seed in train_seeds]
        rows.append({"observation_set": observation_set, "noise": noise, "model_a": left, "model_b": right, "centroid_distance": _numeric_distance(centroids[left], centroids[right], keys, scales), "matched_seed_distance": statistics.fmean(matched), "seed_count": len(matched), "method": "standardized_rms"})
    return rows


INTERVENTION_EFFECT_METRICS = (
    "agreement_final", "agreement_post_mean", "unique_final", "unique_post_mean",
    "rank_agreement_post_mean", "rank_entropy_post_mean", "rank_top_share_post_mean",
    "set_stability_post_mean", "rank_stability_post_mean", "speaker_rank_overlap_post_mean",
)


def intervention_effect_rows(samples: list[Sample], config: RecoveryConfig) -> list[dict[str, Any]]:
    if "interventions" not in config.observation_sets:
        return []
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if sample.seed not in config.test_seeds:
            continue
        features = sample.features["interventions"]
        for intervention in config.interventions:
            if intervention == "none":
                continue
            row: dict[str, Any] = {"model": sample.label, "intervention": intervention, "noise": sample.noise, "seed": sample.seed}
            for metric in INTERVENTION_EFFECT_METRICS:
                row[f"delta_{metric}"] = features[f"{intervention}.delta_{metric}"]
            rows.append(row)
    return rows


def intervention_effect_summary(rows: list[dict[str, Any]], config: RecoveryConfig) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for model in config.models:
        for intervention in config.interventions:
            if intervention == "none":
                continue
            for noise in config.noise_levels:
                selected = [row for row in rows if row["model"] == model and row["intervention"] == intervention and row["noise"] == noise]
                summary: dict[str, Any] = {"model": model, "intervention": intervention, "noise": noise, "held_out_seeds": len(selected)}
                for metric in INTERVENTION_EFFECT_METRICS:
                    values = [row[f"delta_{metric}"] for row in selected]
                    summary[f"mean_delta_{metric}"] = statistics.fmean(values) if values else None
                    summary[f"sd_delta_{metric}"] = statistics.stdev(values) if len(values) > 1 else None
                summaries.append(summary)
    return summaries


def confusion_rows(predictions: list[Prediction], labels: tuple[str, ...], observation_set: str, noise: float) -> list[dict[str, Any]]:
    counts = Counter((prediction.label, prediction.predicted) for prediction in predictions)
    rows: list[dict[str, Any]] = []
    for true_label in labels:
        total = sum(counts[(true_label, predicted)] for predicted in (*labels, AMBIGUOUS))
        for predicted in (*labels, AMBIGUOUS):
            count = counts[(true_label, predicted)]
            rows.append({"observation_set": observation_set, "noise": noise, "true_label": true_label, "predicted_label": predicted, "count": count, "rate": count / total if total else 0.0})
    return rows


def _wilson_interval(correct: int, total: int) -> tuple[float | None, float | None]:
    if total == 0:
        return None, None
    z = 1.96
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def model_summary(predictions: list[Prediction], labels: tuple[str, ...], observation_set: str, noise: float) -> dict[str, Any]:
    total = len(predictions)
    correct = sum(prediction.correct for prediction in predictions)
    ci_low, ci_high = _wilson_interval(correct, total)
    recalls: list[float] = []
    for label in labels:
        group = [prediction for prediction in predictions if prediction.label == label]
        recalls.append(sum(prediction.correct for prediction in group) / len(group) if group else 0.0)
    return {
        "observation_set": observation_set,
        "noise": noise,
        "accuracy": correct / total if total else 0.0,
        "accuracy_ci_low": ci_low,
        "accuracy_ci_high": ci_high,
        "balanced_accuracy": statistics.fmean(recalls),
        "chance_accuracy": 1 / len(labels),
        "correct": correct,
        "total": total,
        "ambiguous": sum(prediction.ambiguous for prediction in predictions),
        "ambiguous_rate": sum(prediction.ambiguous for prediction in predictions) / total if total else 0.0,
        "mean_margin": statistics.fmean(prediction.margin for prediction in predictions) if predictions else 0.0,
    }


def parameter_summary(predictions: list[Prediction], spec: ParameterSpec, observation_set: str, noise: float) -> dict[str, Any]:
    total = len(predictions)
    nonambiguous = [prediction for prediction in predictions if not prediction.ambiguous]
    errors = [abs(float(prediction.predicted) - float(prediction.label)) for prediction in nonambiguous]
    return {
        "model": spec.model,
        "parameter": spec.parameter,
        "observation_set": observation_set,
        "noise": noise,
        "exact_accuracy": sum(prediction.correct for prediction in predictions) / total if total else 0.0,
        "chance_accuracy": 1 / len(spec.values),
        "mae_nonambiguous": statistics.fmean(errors) if errors else None,
        "rmse_nonambiguous": math.sqrt(statistics.fmean(error * error for error in errors)) if errors else None,
        "ambiguous": sum(prediction.ambiguous for prediction in predictions),
        "ambiguous_rate": sum(prediction.ambiguous for prediction in predictions) / total if total else 0.0,
        "nonambiguous": len(nonambiguous),
        "total": total,
    }


def prediction_row(prediction: Prediction) -> dict[str, Any]:
    return {
        "observation_set": prediction.observation_set,
        "noise": prediction.noise,
        "seed": prediction.seed,
        "true_label": prediction.label,
        "predicted_label": prediction.predicted,
        "correct": prediction.correct,
        "ambiguous": prediction.ambiguous,
        "best_distance": prediction.best_distance,
        "second_distance": prediction.second_distance,
        "margin": prediction.margin,
        "tied_labels": "|".join(prediction.tied_labels),
    }


def parameter_prediction_row(prediction: Prediction) -> dict[str, Any]:
    true_value = float(prediction.label)
    predicted_value = None if prediction.ambiguous else float(prediction.predicted)
    absolute_error = None if predicted_value is None else abs(predicted_value - true_value)
    relative_error = None if absolute_error is None or true_value == 0 else absolute_error / abs(true_value)
    return {
        "model": prediction.model,
        "parameter": prediction.parameter,
        "observation_set": prediction.observation_set,
        "noise": prediction.noise,
        "seed": prediction.seed,
        "true_value": true_value,
        "predicted_value": predicted_value,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
        "correct": prediction.correct,
        "ambiguous": prediction.ambiguous,
        "best_distance": prediction.best_distance,
        "second_distance": prediction.second_distance,
        "margin": prediction.margin,
        "tied_labels": "|".join(prediction.tied_labels),
    }


def parameter_confusion_rows(predictions: list[Prediction], spec: ParameterSpec, observation_set: str, noise: float) -> list[dict[str, Any]]:
    labels = tuple(value_label(value) for value in spec.values)
    rows = confusion_rows(predictions, labels, observation_set, noise)
    for row in rows:
        row["model"] = spec.model
        row["parameter"] = spec.parameter
        row["true_value"] = float(row.pop("true_label"))
        row["predicted_value"] = None if row["predicted_label"] == AMBIGUOUS else float(row["predicted_label"])
        row["ambiguous"] = row["predicted_label"] == AMBIGUOUS
        row.pop("predicted_label")
    return rows
