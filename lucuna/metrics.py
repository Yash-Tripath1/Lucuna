"""Recall-agreement metrics and a seeded, fixed-margin permutation null."""

from __future__ import annotations

import math
import random
import statistics
from itertools import combinations
from typing import Iterable


def uniform_chance_jaccard(n_facts: int, recall_size: int) -> float:
    """Exact expected Jaccard for two independent uniform fixed-size recall sets."""
    if n_facts <= 0:
        return 0.0
    if recall_size == 0:
        return 1.0
    k = min(recall_size, n_facts)
    denominator = math.comb(n_facts, k)
    minimum = max(0, 2 * k - n_facts)
    total = 0.0
    for intersection in range(minimum, k + 1):
        ways = math.comb(k, intersection) * math.comb(n_facts - k, k - intersection)
        total += (ways / denominator) * (intersection / (2 * k - intersection))
    return total


def mask_from_items(items: Iterable[int]) -> int:
    mask = 0
    for item in items:
        mask |= 1 << item
    return mask


def jaccard_masks(left: int, right: int) -> float:
    union = (left | right).bit_count()
    if union == 0:
        return 1.0
    return (left & right).bit_count() / union


def mean_jaccard(recall_sets: list[set[int]]) -> float:
    """Mean Jaccard over all unordered agent pairs."""
    if len(recall_sets) < 2:
        return 0.0
    masks = [mask_from_items(items) for items in recall_sets]
    values = [jaccard_masks(left, right) for left, right in combinations(masks, 2)]
    return statistics.fmean(values)


def unique_facts(recall_sets: list[set[int]]) -> int:
    return len(set().union(*recall_sets)) if recall_sets else 0


def top_item_share(recall_sets: list[set[int]]) -> float:
    if not recall_sets:
        return 0.0
    counts: dict[int, int] = {}
    for items in recall_sets:
        for item in items:
            counts[item] = counts.get(item, 0) + 1
    return max(counts.values(), default=0) / len(recall_sets)


def speaker_overlap(recall_sets: list[set[int]], speaker: int) -> float:
    if len(recall_sets) < 2:
        return 0.0
    speaker_mask = mask_from_items(recall_sets[speaker])
    values = [
        jaccard_masks(speaker_mask, mask_from_items(items))
        for agent, items in enumerate(recall_sets)
        if agent != speaker
    ]
    return statistics.fmean(values)


def degree_preserving_shuffle(
    recall_sets: list[set[int]], rng: random.Random, swaps: int
) -> list[set[int]]:
    """Swap item incidences between agents without changing row or item totals."""
    shuffled = [set(items) for items in recall_sets]
    n_agents = len(shuffled)
    if n_agents < 2:
        return shuffled
    for _ in range(swaps):
        left = rng.randrange(n_agents)
        right = rng.randrange(n_agents - 1)
        if right >= left:
            right += 1
        only_left = sorted(shuffled[left] - shuffled[right])
        only_right = sorted(shuffled[right] - shuffled[left])
        if not only_left or not only_right:
            continue
        left_item = rng.choice(only_left)
        right_item = rng.choice(only_right)
        shuffled[left].remove(left_item)
        shuffled[left].add(right_item)
        shuffled[right].remove(right_item)
        shuffled[right].add(left_item)
    return shuffled


def permutation_chance(
    recall_sets: list[set[int]],
    *,
    permutations: int,
    pairs: int,
    swaps: int,
    rng: random.Random,
) -> tuple[float | None, float | None]:
    """Return mean and SD of Jaccard under a seeded fixed-margin null.

    Each permutation starts from the observed matrix and applies degree-preserving
    switches. Every agent keeps its set size and every item keeps its popularity.
    ``pairs=0`` evaluates all unordered agent pairs; a positive value samples that
    many pairs per permutation. ``swaps=0`` uses agents * recall_size attempts.
    """
    if permutations == 0:
        return None, None
    if len(recall_sets) < 2:
        return 0.0, 0.0
    observed = mean_jaccard(recall_sets)
    masks = [mask_from_items(items) for items in recall_sets]
    if len(set(masks)) == 1:
        return observed, 0.0
    agent_pairs = list(combinations(range(len(recall_sets)), 2))
    if pairs == 0 or pairs >= len(agent_pairs):
        selected_pairs = agent_pairs
    else:
        selected_pairs = None
    attempts = swaps if swaps > 0 else max(20, len(recall_sets) * len(recall_sets[0]))
    values: list[float] = []
    for _ in range(permutations):
        shuffled = degree_preserving_shuffle(recall_sets, rng, attempts)
        shuffled_masks = [mask_from_items(items) for items in shuffled]
        if selected_pairs is None:
            chosen = rng.sample(agent_pairs, pairs)
        else:
            chosen = selected_pairs
        values.append(statistics.fmean(jaccard_masks(shuffled_masks[a], shuffled_masks[b]) for a, b in chosen))
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0
