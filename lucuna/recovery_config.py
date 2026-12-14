"""Configuration for model and parameter recovery analyses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .config import Config, INTERVENTIONS, MODELS

OBSERVATION_SETS = (
    "agreement_endpoint",
    "agreement_trajectory",
    "agreement_diversity",
    "recall_order",
    "full_recall_sequence",
    "interventions",
)

PARAMETER_NAMES = (
    "copy_strength",
    "cue_strength",
    "forgetting_rate",
    "rif_strength",
    "random_forgetting_fraction",
    "co_retrieval_probability",
    "recovery_rate",
)


@dataclass(frozen=True)
class ParameterSpec:
    model: str
    parameter: str
    values: tuple[float, ...]


@dataclass(frozen=True)
class RecoveryConfig:
    name: str = "recovery"
    simulation_config: str = "pilot.json"
    simulation_overrides: dict[str, Any] = field(default_factory=dict)
    models: tuple[str, ...] = MODELS
    train_seeds: tuple[int, ...] = tuple(range(1, 13))
    test_seeds: tuple[int, ...] = tuple(range(13, 21))
    interventions: tuple[str, ...] = INTERVENTIONS
    observation_sets: tuple[str, ...] = OBSERVATION_SETS
    noise_levels: tuple[float, ...] = (0.0, 0.15)
    parameter_grid: tuple[ParameterSpec, ...] = ()
    parameter_observation_sets: tuple[str, ...] = OBSERVATION_SETS
    sequence_k: int = 3
    tie_tolerance: float = 1e-9

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecoveryConfig:
        if not isinstance(data, dict):
            raise ValueError("Recovery config must be a JSON object.")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown recovery config keys: {', '.join(unknown)}")
        converted = dict(data)
        for key in ("models", "train_seeds", "test_seeds", "interventions", "observation_sets", "noise_levels", "parameter_observation_sets"):
            if key in converted and isinstance(converted[key], list):
                converted[key] = tuple(converted[key])
        if "parameter_grid" in converted:
            grid = converted["parameter_grid"]
            if not isinstance(grid, list):
                raise ValueError("parameter_grid must be a list.")
            specs: list[ParameterSpec] = []
            for item in grid:
                if not isinstance(item, dict):
                    raise ValueError("Each parameter_grid entry must be an object.")
                allowed = {"model", "parameter", "values"}
                extra = sorted(set(item) - allowed)
                if extra:
                    raise ValueError(f"Unknown parameter_grid keys: {', '.join(extra)}")
                if not {"model", "parameter", "values"}.issubset(item):
                    raise ValueError("Each parameter_grid entry requires model, parameter, and values.")
                if not isinstance(item["values"], list):
                    raise ValueError("Parameter values must be a list.")
                specs.append(ParameterSpec(item["model"], item["parameter"], tuple(item["values"])))
            converted["parameter_grid"] = tuple(specs)
        return cls(**converted).validated()

    @classmethod
    def from_json(cls, path: str | Path) -> RecoveryConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def validated(self) -> RecoveryConfig:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(self.simulation_config, str) or not self.simulation_config.strip():
            raise ValueError("simulation_config must be a non-empty path string.")
        if not isinstance(self.simulation_overrides, dict):
            raise ValueError("simulation_overrides must be an object.")
        reserved = {"seeds", "models", "interventions", "observation_noise"}
        if reserved.intersection(self.simulation_overrides):
            raise ValueError("Use recovery config fields for seeds, models, interventions, and observation_noise.")
        for key, allowed in (("models", MODELS), ("interventions", INTERVENTIONS), ("observation_sets", OBSERVATION_SETS), ("parameter_observation_sets", OBSERVATION_SETS)):
            values = getattr(self, key)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{key} must be a non-empty list.")
            if any(value not in allowed for value in values):
                raise ValueError(f"{key} must contain only: {', '.join(allowed)}.")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} must not contain duplicates.")
        if len(self.models) < 2:
            raise ValueError("At least two models are required for model recovery.")
        if "none" not in self.interventions:
            raise ValueError("interventions must include none as the comparison condition.")
        if "interventions" in self.observation_sets and len(self.interventions) < 2:
            raise ValueError("The interventions observation set needs at least one non-none intervention.")
        if "interventions" in self.parameter_observation_sets and len(self.interventions) < 2:
            raise ValueError("Parameter intervention analysis needs at least one non-none intervention.")
        for key in ("train_seeds", "test_seeds"):
            values = getattr(self, key)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{key} must be a non-empty list.")
            if any(type(seed) is not int or seed < 0 for seed in values):
                raise ValueError(f"{key} must contain non-negative integers.")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} must not contain duplicates.")
        if set(self.train_seeds).intersection(self.test_seeds):
            raise ValueError("train_seeds and test_seeds must be disjoint to avoid leakage.")
        if not isinstance(self.noise_levels, tuple) or not self.noise_levels:
            raise ValueError("noise_levels must be a non-empty list.")
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in self.noise_levels):
            raise ValueError("noise_levels must contain numbers between 0 and 1.")
        if len(set(self.noise_levels)) != len(self.noise_levels):
            raise ValueError("noise_levels must not contain duplicates.")
        if type(self.sequence_k) is not int or self.sequence_k < 1:
            raise ValueError("sequence_k must be a positive integer.")
        if type(self.tie_tolerance) not in (int, float) or self.tie_tolerance < 0:
            raise ValueError("tie_tolerance must be a non-negative number.")
        if not isinstance(self.parameter_grid, tuple):
            raise ValueError("parameter_grid must be a list.")
        seen: set[tuple[str, str]] = set()
        for spec in self.parameter_grid:
            if not isinstance(spec, ParameterSpec):
                raise ValueError("parameter_grid entries must be parameter specifications.")
            if spec.model not in MODELS:
                raise ValueError(f"Unknown parameter model: {spec.model}")
            if spec.parameter not in PARAMETER_NAMES:
                raise ValueError(f"Unsupported parameter: {spec.parameter}")
            if (spec.model, spec.parameter) in seen:
                raise ValueError("Duplicate model/parameter grid entry.")
            seen.add((spec.model, spec.parameter))
            if not isinstance(spec.values, tuple) or len(spec.values) < 2:
                raise ValueError("Each parameter grid needs at least two values.")
            if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in spec.values):
                raise ValueError("Parameter values must be numbers between 0 and 1.")
            if len(set(spec.values)) != len(spec.values):
                raise ValueError("Parameter values must not contain duplicates.")
        return self

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("models", "train_seeds", "test_seeds", "interventions", "observation_sets", "noise_levels", "parameter_observation_sets"):
            data[key] = list(data[key])
        data["parameter_grid"] = [
            {"model": spec.model, "parameter": spec.parameter, "values": list(spec.values)}
            for spec in self.parameter_grid
        ]
        return data

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def resolve_simulation_config(self, config_path: str | Path) -> Config:
        candidate = Path(self.simulation_config)
        if not candidate.is_absolute():
            candidate = Path(config_path).resolve().parent / candidate
        if not candidate.exists():
            raise FileNotFoundError(f"Simulation config not found: {candidate}")
        base = Config.from_json(candidate).to_dict()
        base.update(self.simulation_overrides)
        base["seeds"] = list(self.train_seeds + self.test_seeds)
        base["models"] = list(self.models)
        base["interventions"] = list(self.interventions)
        if "record_recalls" not in self.simulation_overrides:
            base["record_recalls"] = True
        if not base["record_recalls"]:
            raise ValueError("record_recalls must be true for recovery feature extraction.")
        return Config.from_dict(base)
