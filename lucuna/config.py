"""Configuration loading and validation for Lucuna."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

MODELS = (
    "baseline",
    "random_forgetting",
    "selective_decay",
    "peer_copying",
    "shared_cue",
    "private_rif",
    "social_rif",
)

INTERVENTIONS = (
    "none",
    "mute_communication",
    "remove_cue",
    "swap_cue",
    "force_private_recall",
)


@dataclass(frozen=True)
class Config:
    """All simulation settings. Unknown JSON keys are rejected to catch typos."""

    name: str = "lucuna"
    agents: int = 20
    facts: int = 24
    categories: int = 4
    top_k: int = 5
    rounds: int = 100
    seeds: tuple[int, ...] = tuple(range(1, 21))
    models: tuple[str, ...] = MODELS
    interventions: tuple[str, ...] = ("none",)
    intervention_start: int = 51
    initial_strength: float = 0.6
    initial_strength_spread: float = 0.0
    recovery_rate: float = 0.05
    copy_strength: float = 0.18
    cue_strength: float = 0.18
    forgetting_rate: float = 0.08
    rif_strength: float = 0.12
    random_forgetting_fraction: float = 0.15
    co_retrieval_probability: float = 0.75
    cue_category: int = 0
    alternate_cue_category: int = 1
    cue_size: int = 3
    selective_decay_category: int = 0
    private_probe_category: int = 0
    private_probe_size: int = 2
    retrieval_noise: float = 0.0
    observation_noise: float = 0.0
    null_permutations: int = 20
    null_pairs: int = 0
    null_swaps: int = 0
    record_recalls: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown config keys: {', '.join(unknown)}")
        converted = dict(data)
        for key in ("seeds", "models", "interventions"):
            if key in converted and isinstance(converted[key], list):
                converted[key] = tuple(converted[key])
        return cls(**converted).validated()

    @classmethod
    def from_json(cls, path: str | Path) -> Config:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Config must be a JSON object.")
        return cls.from_dict(data)

    def validated(self) -> Config:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        for key in ("agents", "facts", "categories", "top_k", "rounds", "intervention_start"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if self.agents < 2:
            raise ValueError("agents must be at least 2 to measure agreement.")
        if self.categories > self.facts:
            raise ValueError("categories cannot exceed facts.")
        if self.top_k > self.facts:
            raise ValueError("top_k cannot exceed facts.")
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("seeds must be a non-empty list of integers.")
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("Every seed must be a non-negative integer.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates.")
        for key, allowed in (("models", MODELS), ("interventions", INTERVENTIONS)):
            values = getattr(self, key)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{key} must be a non-empty list.")
            if any(not isinstance(value, str) or value not in allowed for value in values):
                raise ValueError(f"{key} must contain only: {', '.join(allowed)}.")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} must not contain duplicates.")
        if any(value != "none" for value in self.interventions) and self.intervention_start > self.rounds:
            raise ValueError("intervention_start cannot exceed rounds when an intervention is enabled.")
        for key in ("cue_category", "alternate_cue_category", "selective_decay_category", "private_probe_category"):
            value = getattr(self, key)
            if type(value) is not int or not 0 <= value < self.categories:
                raise ValueError(f"{key} must be between 0 and categories - 1.")
        if "swap_cue" in self.interventions and self.cue_category == self.alternate_cue_category:
            raise ValueError("swap_cue needs distinct cue_category and alternate_cue_category values.")
        for key, category in (("cue_size", self.cue_category), ("private_probe_size", self.private_probe_category)):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
            category_size = sum(index % self.categories == category for index in range(self.facts))
            if value > category_size:
                raise ValueError(f"{key} cannot exceed the number of facts in its category ({category_size}).")
        if "swap_cue" in self.interventions:
            alternate_size = sum(index % self.categories == self.alternate_cue_category for index in range(self.facts))
            if self.cue_size > alternate_size:
                raise ValueError(f"cue_size cannot exceed alternate cue category size ({alternate_size}).")
        for key in (
            "initial_strength", "initial_strength_spread", "recovery_rate", "copy_strength",
            "cue_strength", "forgetting_rate", "rif_strength", "random_forgetting_fraction",
            "co_retrieval_probability", "retrieval_noise", "observation_noise",
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{key} must be a number between 0 and 1.")
        if self.initial_strength - self.initial_strength_spread < 0 or self.initial_strength + self.initial_strength_spread > 1:
            raise ValueError("initial_strength plus/minus initial_strength_spread must stay within [0, 1].")
        for key in ("null_permutations", "null_pairs", "null_swaps"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a non-negative integer.")
        if type(self.record_recalls) is not bool:
            raise ValueError("record_recalls must be true or false.")
        return self

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("seeds", "models", "interventions"):
            data[key] = list(data[key])
        return data

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def with_overrides(
        self,
        *,
        seeds: tuple[int, ...] | None = None,
        interventions: tuple[str, ...] | None = None,
        record_recalls: bool | None = None,
        observation_noise: float | None = None,
    ) -> Config:
        changes: dict[str, Any] = {}
        if seeds is not None:
            changes["seeds"] = seeds
        if interventions is not None:
            changes["interventions"] = interventions
        if record_recalls is not None:
            changes["record_recalls"] = record_recalls
        if observation_noise is not None:
            changes["observation_noise"] = observation_noise
        return replace(self, **changes).validated()
