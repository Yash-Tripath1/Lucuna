"""Per-seed summaries and seed-level aggregation (not model recovery)."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Iterable

from .config import Config
from .simulation import RunResult

SUMMARY_FIELDS = [
    "model", "intervention", "seed", "rounds", "final_agreement", "mean_agreement",
    "final_unique_facts", "mean_unique_facts", "final_agreement_above_chance",
    "mean_agreement_above_chance", "final_agreement_above_uniform_chance",
    "mean_agreement_above_uniform_chance", "pre_mean_agreement", "post_mean_agreement",
    "delta_agreement", "final_speaker_overlap", "mean_speaker_overlap",
    "final_true_agreement", "mean_true_agreement",
]

AGGREGATE_FIELDS = [
    "model", "intervention", "seed_count", "mean_final_agreement", "sd_final_agreement",
    "mean_mean_agreement", "sd_mean_agreement", "mean_final_unique_facts", "sd_final_unique_facts",
    "mean_mean_unique_facts", "sd_mean_unique_facts", "mean_final_agreement_above_chance",
    "sd_final_agreement_above_chance", "mean_final_agreement_above_uniform_chance",
    "sd_final_agreement_above_uniform_chance", "mean_delta_agreement", "sd_delta_agreement",
    "mean_pre_mean_agreement", "mean_post_mean_agreement",
]


def mean_present(values: Iterable[float | int | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.fmean(present) if present else None


def sd_present(values: Iterable[float | int | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.stdev(present) if len(present) > 1 else 0.0


def summarize_run(result: RunResult, config: Config) -> dict[str, Any]:
    rounds = result.rounds
    final = rounds[-1]
    pre = [row.agreement_jaccard for row in rounds if row.round < config.intervention_start]
    post = [row.agreement_jaccard for row in rounds if row.round >= config.intervention_start]
    pre_mean = statistics.fmean(pre) if pre else None
    post_mean = statistics.fmean(post) if post else None
    return {
        "model": result.model,
        "intervention": result.intervention,
        "seed": result.seed,
        "rounds": len(rounds),
        "final_agreement": final.agreement_jaccard,
        "mean_agreement": statistics.fmean(row.agreement_jaccard for row in rounds),
        "final_unique_facts": final.unique_facts,
        "mean_unique_facts": statistics.fmean(row.unique_facts for row in rounds),
        "final_agreement_above_chance": final.agreement_above_chance,
        "mean_agreement_above_chance": mean_present(row.agreement_above_chance for row in rounds),
        "final_agreement_above_uniform_chance": final.agreement_above_uniform_chance,
        "mean_agreement_above_uniform_chance": statistics.fmean(row.agreement_above_uniform_chance for row in rounds),
        "pre_mean_agreement": pre_mean,
        "post_mean_agreement": post_mean,
        "delta_agreement": None if pre_mean is None or post_mean is None else post_mean - pre_mean,
        "final_speaker_overlap": final.speaker_overlap,
        "mean_speaker_overlap": statistics.fmean(row.speaker_overlap for row in rounds),
        "final_true_agreement": final.true_agreement_jaccard,
        "mean_true_agreement": statistics.fmean(row.true_agreement_jaccard for row in rounds),
    }


def aggregate_summaries(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        groups[(row["model"], row["intervention"])].append(row)
    output: list[dict[str, Any]] = []
    for (model, intervention), rows in groups.items():
        output.append({
            "model": model,
            "intervention": intervention,
            "seed_count": len(rows),
            "mean_final_agreement": mean_present(row["final_agreement"] for row in rows),
            "sd_final_agreement": sd_present(row["final_agreement"] for row in rows),
            "mean_mean_agreement": mean_present(row["mean_agreement"] for row in rows),
            "sd_mean_agreement": sd_present(row["mean_agreement"] for row in rows),
            "mean_final_unique_facts": mean_present(row["final_unique_facts"] for row in rows),
            "sd_final_unique_facts": sd_present(row["final_unique_facts"] for row in rows),
            "mean_mean_unique_facts": mean_present(row["mean_unique_facts"] for row in rows),
            "sd_mean_unique_facts": sd_present(row["mean_unique_facts"] for row in rows),
            "mean_final_agreement_above_chance": mean_present(row["final_agreement_above_chance"] for row in rows),
            "sd_final_agreement_above_chance": sd_present(row["final_agreement_above_chance"] for row in rows),
            "mean_final_agreement_above_uniform_chance": mean_present(row["final_agreement_above_uniform_chance"] for row in rows),
            "sd_final_agreement_above_uniform_chance": sd_present(row["final_agreement_above_uniform_chance"] for row in rows),
            "mean_delta_agreement": mean_present(row["delta_agreement"] for row in rows),
            "sd_delta_agreement": sd_present(row["delta_agreement"] for row in rows),
            "mean_pre_mean_agreement": mean_present(row["pre_mean_agreement"] for row in rows),
            "mean_post_mean_agreement": mean_present(row["post_mean_agreement"] for row in rows),
        })
    return output
