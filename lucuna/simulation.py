"""Mechanistic, seeded simulation of group recall."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable

from .config import Config, INTERVENTIONS, MODELS
from .metrics import mean_jaccard, permutation_chance, speaker_overlap, top_item_share, uniform_chance_jaccard, unique_facts


def seeded_rng(seed: int, stream: str) -> random.Random:
    """Stable, separate random streams for initialization, retrieval, noise and nulls."""
    digest = hashlib.blake2b(f"lucuna:{seed}:{stream}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def fact_id(index: int) -> str:
    return f"F{index:02d}"


@dataclass(frozen=True)
class Fact:
    index: int
    category: int
    initial_strength: float

    @property
    def id(self) -> str:
        return fact_id(self.index)


@dataclass(frozen=True)
class RoundMetrics:
    round: int
    speaker_agent: int
    communication_active: bool
    cue_active: bool
    cue_category: int | None
    private_probe_active: bool
    agreement_jaccard: float
    chance_jaccard: float | None
    chance_jaccard_sd: float | None
    agreement_above_chance: float | None
    uniform_chance_jaccard: float
    agreement_above_uniform_chance: float
    unique_facts: int
    top_item_share: float
    speaker_overlap: float
    true_agreement_jaccard: float


@dataclass(frozen=True)
class RecallEvent:
    round: int
    agent: int
    rank: int
    fact: str
    true_fact: str
    category: int
    is_speaker: bool
    is_noisy: bool


@dataclass(frozen=True)
class RunResult:
    model: str
    intervention: str
    seed: int
    rounds: list[RoundMetrics]
    recalls: list[RecallEvent]


def make_facts(config: Config) -> list[Fact]:
    facts: list[Fact] = []
    for index in range(config.facts):
        if config.facts == 1 or config.initial_strength_spread == 0:
            offset = 0.0
        else:
            offset = config.initial_strength_spread * (1.0 - 2.0 * index / (config.facts - 1))
        facts.append(Fact(index, index % config.categories, config.initial_strength + offset))
    return facts


def category_items(facts: list[Fact], category: int) -> list[int]:
    return [fact.index for fact in facts if fact.category == category]


def suppression_targets(
    practiced: Iterable[int], facts: list[Fact], protected: Iterable[int] | None = None
) -> list[int]:
    """Related competitors not in the practiced/protected set; each target once."""
    practiced_set = set(practiced)
    if not practiced_set:
        return []
    protected_set = practiced_set | set(protected or ())
    categories = {facts[index].category for index in practiced_set}
    return [fact.index for fact in facts if fact.category in categories and fact.index not in protected_set]


def intervention_flags(config: Config, intervention: str, round_index: int) -> tuple[bool, bool, int | None, bool]:
    active = intervention != "none" and round_index >= config.intervention_start
    communication = not (active and intervention == "mute_communication")
    cue_active = not (active and intervention == "remove_cue")
    cue_category = config.alternate_cue_category if active and intervention == "swap_cue" else config.cue_category
    private_probe = active and intervention == "force_private_recall"
    return communication, cue_active, cue_category if cue_active else None, private_probe


class Simulator:
    """One model/intervention/seed run; public state is useful for unit tests."""

    def __init__(self, config: Config, model: str, intervention: str, seed: int):
        self.config = config.validated()
        if model not in MODELS:
            raise ValueError(f"Unknown model: {model}")
        if intervention not in INTERVENTIONS:
            raise ValueError(f"Unknown intervention: {intervention}")
        self.model = model
        self.intervention = intervention
        self.seed = seed
        self.facts = make_facts(config)
        self.uniform_chance = uniform_chance_jaccard(config.facts, config.top_k)
        self.accessibility = [[fact.initial_strength for fact in self.facts] for _ in range(config.agents)]
        self.tie_rank = self._tie_ranks()
        self.speaker_order = list(range(config.agents))
        seeded_rng(seed, "speaker-order").shuffle(self.speaker_order)
        self.previous_true_recalls: list[tuple[int, ...]] | None = None
        self.current_round = 0

    def _tie_ranks(self) -> list[list[int]]:
        rng = seeded_rng(self.seed, "tie-order")
        ranks: list[list[int]] = []
        for _ in range(self.config.agents):
            order = list(range(self.config.facts))
            rng.shuffle(order)
            rank = [0] * self.config.facts
            for position, index in enumerate(order):
                rank[index] = position
            ranks.append(rank)
        return ranks

    def _recover(self) -> None:
        for agent in range(self.config.agents):
            for fact in self.facts:
                current = self.accessibility[agent][fact.index]
                self.accessibility[agent][fact.index] = current + self.config.recovery_rate * (fact.initial_strength - current)

    def _boost(self, agent: int, items: Iterable[int], strength: float) -> None:
        for item in items:
            self.accessibility[agent][item] = min(1.0, self.accessibility[agent][item] + strength)

    def _suppress(self, agent: int, items: Iterable[int], strength: float) -> None:
        for item in items:
            self.accessibility[agent][item] = max(0.0, self.accessibility[agent][item] - strength)

    def _recall(self, agent: int, round_index: int) -> tuple[int, ...]:
        noise = self.config.retrieval_noise
        rng = seeded_rng(self.seed, f"retrieval:{round_index}:{agent}")
        scores = []
        for fact in self.facts:
            jitter = rng.uniform(-noise, noise) if noise > 0 else 0.0
            scores.append((-(self.accessibility[agent][fact.index] + jitter), self.tie_rank[agent][fact.index], fact.index))
        scores.sort()
        return tuple(item for _, _, item in scores[: self.config.top_k])

    def _observe(self, true_recall: tuple[int, ...], round_index: int, agent: int) -> tuple[int, ...]:
        if self.config.observation_noise == 0:
            return true_recall
        rng = seeded_rng(self.seed, f"observation:{round_index}:{agent}")
        observed = list(true_recall)
        true_set = set(true_recall)
        observed_set = set(observed)
        for rank, item in enumerate(true_recall):
            if rng.random() >= self.config.observation_noise:
                continue
            candidates = [index for index in range(self.config.facts) if index not in true_set and index not in observed_set]
            if not candidates:
                continue
            replacement = rng.choice(candidates)
            observed_set.remove(item)
            observed_set.add(replacement)
            observed[rank] = replacement
        return tuple(observed)

    def _before_speaker(self, round_index: int, cue_active: bool, cue_category: int | None, private_probe: bool) -> None:
        if round_index > 1:
            self._recover()
        if self.model == "shared_cue" and cue_active and cue_category is not None:
            cue_items = category_items(self.facts, cue_category)[: self.config.cue_size]
            for agent in range(self.config.agents):
                self._boost(agent, cue_items, self.config.cue_strength)
        if self.model == "random_forgetting" and round_index > 1 and self.config.random_forgetting_fraction > 0:
            count = max(1, round(self.config.facts * self.config.random_forgetting_fraction))
            for agent in range(self.config.agents):
                rng = seeded_rng(self.seed, f"mechanism:{round_index}:{agent}")
                targets = rng.sample(range(self.config.facts), min(count, self.config.facts))
                self._suppress(agent, targets, self.config.forgetting_rate)
        if self.model == "selective_decay" and round_index > 1:
            targets = category_items(self.facts, self.config.selective_decay_category)
            for agent in range(self.config.agents):
                self._suppress(agent, targets, self.config.forgetting_rate)
        if self.model == "private_rif":
            probe = category_items(self.facts, self.config.private_probe_category)[: self.config.private_probe_size] if private_probe else []
            for agent in range(self.config.agents):
                practiced = set(self.previous_true_recalls[agent]) if self.previous_true_recalls is not None else set()
                practiced.update(probe)
                targets = suppression_targets(practiced, self.facts)
                self._suppress(agent, targets, self.config.rif_strength)

    def _social_update(self, speaker: int, speaker_recall: tuple[int, ...], communication: bool, round_index: int) -> None:
        if not communication:
            return
        if self.model == "peer_copying":
            for agent in range(self.config.agents):
                if agent != speaker:
                    self._boost(agent, speaker_recall, self.config.copy_strength)
        if self.model == "social_rif":
            for agent in range(self.config.agents):
                if agent == speaker:
                    continue
                rng = seeded_rng(self.seed, f"mechanism:{round_index}:{agent}")
                co_retrieved = {
                    item for item in speaker_recall
                    if rng.random() < self.config.co_retrieval_probability
                }
                targets = suppression_targets(co_retrieved, self.facts, protected=speaker_recall)
                self._suppress(agent, targets, self.config.rif_strength)

    def step(self, round_index: int) -> tuple[RoundMetrics, list[RecallEvent]]:
        if round_index != self.current_round + 1:
            raise ValueError(f"Expected round {self.current_round + 1}, got {round_index}.")
        communication, cue_active, cue_category, private_probe = intervention_flags(self.config, self.intervention, round_index)
        self._before_speaker(round_index, cue_active, cue_category, private_probe)
        speaker = self.speaker_order[(round_index - 1) % self.config.agents]
        true_recalls: list[tuple[int, ...]] = [()] * self.config.agents
        true_recalls[speaker] = self._recall(speaker, round_index)
        self._social_update(speaker, true_recalls[speaker], communication, round_index)
        for agent in range(self.config.agents):
            if agent != speaker:
                true_recalls[agent] = self._recall(agent, round_index)
        observed_recalls = [self._observe(items, round_index, agent) for agent, items in enumerate(true_recalls)]
        observed_sets = [set(items) for items in observed_recalls]
        true_sets = [set(items) for items in true_recalls]
        observed_agreement = mean_jaccard(observed_sets)
        chance, chance_sd = permutation_chance(
            observed_sets,
            permutations=self.config.null_permutations,
            pairs=self.config.null_pairs,
            swaps=self.config.null_swaps,
            rng=seeded_rng(self.seed, f"null:{round_index}"),
        )
        metrics = RoundMetrics(
            round=round_index,
            speaker_agent=speaker,
            communication_active=communication,
            cue_active=cue_active,
            cue_category=cue_category,
            private_probe_active=private_probe,
            agreement_jaccard=observed_agreement,
            chance_jaccard=chance,
            chance_jaccard_sd=chance_sd,
            agreement_above_chance=None if chance is None else observed_agreement - chance,
            uniform_chance_jaccard=self.uniform_chance,
            agreement_above_uniform_chance=observed_agreement - self.uniform_chance,
            unique_facts=unique_facts(observed_sets),
            top_item_share=top_item_share(observed_sets),
            speaker_overlap=speaker_overlap(observed_sets, speaker),
            true_agreement_jaccard=mean_jaccard(true_sets),
        )
        events: list[RecallEvent] = []
        if self.config.record_recalls:
            for agent, (observed, true) in enumerate(zip(observed_recalls, true_recalls)):
                for rank, (item, true_item) in enumerate(zip(observed, true), start=1):
                    events.append(RecallEvent(
                        round=round_index,
                        agent=agent,
                        rank=rank,
                        fact=fact_id(item),
                        true_fact=fact_id(true_item),
                        category=self.facts[item].category,
                        is_speaker=agent == speaker,
                        is_noisy=item != true_item,
                    ))
        self.previous_true_recalls = true_recalls
        self.current_round = round_index
        return metrics, events


def simulate(config: Config, model: str, intervention: str, seed: int) -> RunResult:
    """Run a single model/intervention/seed combination."""
    simulator = Simulator(config, model, intervention, seed)
    rounds: list[RoundMetrics] = []
    recalls: list[RecallEvent] = []
    for round_index in range(1, config.rounds + 1):
        metrics, events = simulator.step(round_index)
        rounds.append(metrics)
        recalls.extend(events)
    return RunResult(model, intervention, seed, rounds, recalls)
