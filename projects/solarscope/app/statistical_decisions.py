"""Multiplicity control, paired effect sizes and bootstrap rank stability."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


def adjust_pvalues(
    p_values: Mapping[str, float], *, method: str = "holm"
) -> dict[str, Any]:
    """Adjust a family of p-values using Holm FWER or Benjamini-Hochberg FDR."""
    if not isinstance(p_values, Mapping) or not p_values:
        raise ValueError("p_values must be a non-empty mapping")
    if method not in {"holm", "benjamini-hochberg"}:
        raise ValueError("method must be 'holm' or 'benjamini-hochberg'")
    normalized: dict[str, float] = {}
    for name, value in p_values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("hypothesis names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"p-value for {name!r} must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric) or not 0 <= numeric <= 1:
            raise ValueError(f"p-value for {name!r} must be between zero and one")
        normalized[name] = numeric

    ordered = sorted(normalized, key=lambda name: (normalized[name], name))
    count = len(ordered)
    adjusted: dict[str, float] = {}
    if method == "holm":
        running_max = 0.0
        for index, name in enumerate(ordered):
            candidate = min(1.0, (count - index) * normalized[name])
            running_max = max(running_max, candidate)
            adjusted[name] = running_max
        interpretation = "Holm step-down family-wise error-rate control."
    else:
        running_min = 1.0
        for reverse_index in range(count - 1, -1, -1):
            name = ordered[reverse_index]
            candidate = min(
                1.0,
                normalized[name] * count / (reverse_index + 1),
            )
            running_min = min(running_min, candidate)
            adjusted[name] = running_min
        interpretation = "Benjamini-Hochberg false-discovery-rate control."

    return {
        "method": method,
        "hypothesis_count": count,
        "adjusted_p_values": {name: adjusted[name] for name in p_values},
        "interpretation": interpretation,
    }


def paired_effect_size(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: str = "minimize",
) -> dict[str, Any]:
    """Return paired standardized effect (Cohen dz and small-sample Hedges gz).

    Positive values always favor candidate. The standardizer is the sample
    standard deviation of paired, direction-adjusted differences.
    """
    if isinstance(reference, (str, bytes)) or isinstance(candidate, (str, bytes)):
        raise TypeError("reference and candidate must be numeric sequences")
    if not isinstance(reference, Sequence) or not isinstance(candidate, Sequence):
        raise TypeError("reference and candidate must be numeric sequences")
    if len(reference) != len(candidate) or len(reference) < 2:
        raise ValueError("paired inputs must have equal lengths of at least two")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be 'minimize' or 'maximize'")
    differences = []
    for index, (ref, cand) in enumerate(zip(reference, candidate, strict=True)):
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (ref, cand)
        ):
            raise TypeError(f"paired values at index {index} must be numeric")
        if not math.isfinite(float(ref)) or not math.isfinite(float(cand)):
            raise ValueError(f"paired values at index {index} must be finite")
        difference = ref - cand if direction == "minimize" else cand - ref
        differences.append(float(difference))

    count = len(differences)
    mean_difference = sum(differences) / count
    variance = sum(
        (value - mean_difference) ** 2 for value in differences
    ) / (count - 1)
    standard_deviation = math.sqrt(variance)
    if standard_deviation == 0:
        effect = (
            None if mean_difference == 0 else math.copysign(math.inf, mean_difference)
        )
        hedges = effect
        status = "zero_variance_differences"
    else:
        effect = mean_difference / standard_deviation
        correction = 1.0 - 3.0 / (4.0 * count - 5.0)
        hedges = effect * correction
        status = "estimated"

    return {
        "paired_observation_count": count,
        "mean_paired_improvement": mean_difference,
        "paired_difference_sd": standard_deviation,
        "cohen_dz": effect,
        "hedges_gz": hedges,
        "status": status,
        "interpretation": (
            "Positive effects favor candidate. Standardized magnitude is "
            "descriptive and must be interpreted in domain context; it is not "
            "a substitute for raw-unit effects or uncertainty intervals."
        ),
    }


def bootstrap_rank_stability(
    scores: Mapping[str, Sequence[float]],
    *,
    direction: str = "minimize",
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Assess rank stability by paired-row bootstrap across candidate systems.

    Each sequence must contain scores on the same evaluation units in the same
    order. Rows are resampled jointly, preserving paired comparisons.
    """
    if not isinstance(scores, Mapping) or len(scores) < 2:
        raise ValueError("scores must contain at least two candidates")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be 'minimize' or 'maximize'")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int):
        raise TypeError("n_bootstrap must be an integer")
    if n_bootstrap < 1000:
        raise ValueError("n_bootstrap must be at least 1000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float)
    ):
        raise TypeError("confidence_level must be numeric")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")

    normalized: dict[str, list[float]] = {}
    lengths = set()
    for name, values in scores.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("candidate names must be non-empty strings")
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or not values
        ):
            raise ValueError(
                f"scores for {name!r} must be a non-empty numeric sequence"
            )
        converted = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"score {index} for {name!r} must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"score {index} for {name!r} must be finite")
            converted.append(numeric)
        normalized[name] = converted
        lengths.add(len(converted))
    if len(lengths) != 1:
        raise ValueError("all candidates must have the same paired observation count")
    observation_count = lengths.pop()
    if observation_count < 2:
        raise ValueError("at least two paired evaluation units are required")

    rng = random.Random(seed)
    rank_samples = {name: [] for name in normalized}
    top_count = {name: 0 for name in normalized}
    for _ in range(n_bootstrap):
        indices = [rng.randrange(observation_count) for _ in range(observation_count)]
        means = {
            name: sum(values[index] for index in indices) / observation_count
            for name, values in normalized.items()
        }
        ordered = sorted(
            means,
            key=lambda name: (
                means[name] if direction == "minimize" else -means[name],
                name,
            ),
        )
        for rank, name in enumerate(ordered, start=1):
            rank_samples[name].append(rank)
        top_count[ordered[0]] += 1

    alpha = (1.0 - float(confidence_level)) / 2.0

    def percentile(values: list[int], probability: float) -> float:
        ordered_values = sorted(values)
        position = (len(ordered_values) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return float(ordered_values[lower])
        fraction = position - lower
        return (
            ordered_values[lower] * (1.0 - fraction)
            + ordered_values[upper] * fraction
        )

    summaries = {}
    for name, ranks in rank_samples.items():
        summaries[name] = {
            "mean_rank": sum(ranks) / n_bootstrap,
            "rank_interval": {
                "lower": percentile(ranks, alpha),
                "upper": percentile(ranks, 1.0 - alpha),
                "confidence_level": float(confidence_level),
            },
            "top_rank_probability": top_count[name] / n_bootstrap,
        }
    return {
        "candidate_count": len(normalized),
        "paired_observation_count": observation_count,
        "bootstrap_resamples": n_bootstrap,
        "direction": direction,
        "seed": seed,
        "candidates": summaries,
        "interpretation": (
            "Rank probabilities quantify resampling stability on the supplied "
            "paired evaluation units. They are not posterior probabilities, "
            "guarantees of future performance, or evidence of significance."
        ),
    }
