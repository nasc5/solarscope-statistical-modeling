"""Temporal, regime, subgroup and adverse-scenario stability diagnostics."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


def _numeric(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    if len(values) < 2:
        raise ValueError(f"{name} must contain at least two observations")
    result = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        result.append(number)
    return result


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def temporal_block_bootstrap(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: str = "minimize",
    block_length: int = 2,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular moving-block bootstrap for ordered paired differences."""
    ref = _numeric(reference, "reference")
    cand = _numeric(candidate, "candidate")
    if len(ref) != len(cand):
        raise ValueError("paired inputs must have equal lengths")
    count = len(ref)
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be 'minimize' or 'maximize'")
    if isinstance(block_length, bool) or not isinstance(block_length, int):
        raise TypeError("block_length must be an integer")
    if not 2 <= block_length <= count:
        raise ValueError("block_length must be between 2 and observation count")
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

    differences = [
        a - b if direction == "minimize" else b - a
        for a, b in zip(ref, cand, strict=True)
    ]
    observed = sum(differences) / count
    rng = random.Random(seed)
    estimates = []
    blocks_needed = math.ceil(count / block_length)
    for _ in range(n_bootstrap):
        sample = []
        for _ in range(blocks_needed):
            start = rng.randrange(count)
            sample.extend(
                differences[(start + offset) % count]
                for offset in range(block_length)
            )
        estimates.append(sum(sample[:count]) / count)
    alpha = (1 - float(confidence_level)) / 2
    return {
        "paired_observation_count": count,
        "block_length": block_length,
        "mean_paired_improvement": observed,
        "confidence_level": float(confidence_level),
        "bootstrap_resamples": n_bootstrap,
        "seed": seed,
        "interval": {
            "lower": _quantile(estimates, alpha),
            "upper": _quantile(estimates, 1 - alpha),
            "method": "circular_moving_block_percentile",
        },
        "interpretation": (
            "Block resampling preserves local order within sampled blocks. "
            "Results depend on block length and do not guarantee stationarity "
            "or remove long-range dependence."
        ),
    }


def distribution_shift_diagnostics(
    baseline: Sequence[float],
    current: Sequence[float],
) -> dict[str, Any]:
    """Compare two periods using standardized mean shift, variance ratio and KS D."""
    first = _numeric(baseline, "baseline")
    second = _numeric(current, "current")
    mean_first = sum(first) / len(first)
    mean_second = sum(second) / len(second)

    def sample_variance(values: list[float], mean: float) -> float:
        return sum((value - mean) ** 2 for value in values) / (len(values) - 1)

    var_first = sample_variance(first, mean_first)
    var_second = sample_variance(second, mean_second)
    pooled = math.sqrt(
        ((len(first) - 1) * var_first + (len(second) - 1) * var_second)
        / (len(first) + len(second) - 2)
    )
    standardized_shift = (
        (mean_second - mean_first) / pooled if pooled > 0 else None
    )
    variance_ratio = (
        var_second / var_first if var_first > 0 else None
    )
    support = sorted(set(first + second))
    ks_distance = max(
        abs(
            sum(value <= point for value in first) / len(first)
            - sum(value <= point for value in second) / len(second)
        )
        for point in support
    )
    return {
        "baseline_count": len(first),
        "current_count": len(second),
        "baseline_mean": mean_first,
        "current_mean": mean_second,
        "standardized_mean_shift": standardized_shift,
        "variance_ratio_current_to_baseline": variance_ratio,
        "empirical_ks_distance": ks_distance,
        "interpretation": (
            "These are descriptive drift diagnostics. No p-value is reported; "
            "serial dependence, seasonality, covariate mix and sampling design "
            "must be considered before declaring a regime change."
        ),
    }


def subgroup_heterogeneity(
    paired_improvements: Mapping[str, Sequence[float]],
    *,
    minimum_group_size: int = 5,
) -> dict[str, Any]:
    """Summarize paired improvements by pre-defined subgroup."""
    if not isinstance(paired_improvements, Mapping) or not paired_improvements:
        raise ValueError("paired_improvements must be a non-empty mapping")
    if isinstance(minimum_group_size, bool) or not isinstance(minimum_group_size, int):
        raise TypeError("minimum_group_size must be an integer")
    if minimum_group_size < 2:
        raise ValueError("minimum_group_size must be at least two")
    summaries = {}
    means = []
    for name, raw_values in paired_improvements.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("group names must be non-empty strings")
        values = _numeric(raw_values, f"group {name!r}")
        mean_value = sum(values) / len(values)
        variance = sum((value - mean_value) ** 2 for value in values) / (
            len(values) - 1
        )
        summaries[name] = {
            "count": len(values),
            "mean_improvement": mean_value,
            "median_improvement": _quantile(values, 0.5),
            "sample_sd": math.sqrt(variance),
            "precision_warning": len(values) < minimum_group_size,
        }
        means.append(mean_value)
    return {
        "group_count": len(summaries),
        "groups": summaries,
        "between_group_mean_range": {
            "lower": min(means),
            "upper": max(means),
            "spread": max(means) - min(means),
        },
        "interpretation": (
            "Subgroup summaries are descriptive. Small groups are flagged; "
            "do not infer interaction or subgroup significance without a "
            "pre-specified model and adequate independent sample sizes."
        ),
    }


def adverse_scenario_analysis(
    paired_improvements: Sequence[float],
    scenarios: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Apply explicit additive and multiplicative shocks to paired improvements."""
    values = _numeric(paired_improvements, "paired_improvements")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a non-empty mapping")
    summaries = {}
    for name, shock in scenarios.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("scenario names must be non-empty strings")
        if not isinstance(shock, Mapping):
            raise TypeError(f"scenario {name!r} must be a mapping")
        additive = shock.get("additive_shock", 0.0)
        multiplier = shock.get("multiplier", 1.0)
        for field, value in (
            ("additive_shock", additive),
            ("multiplier", multiplier),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field} in scenario {name!r} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{field} in scenario {name!r} must be finite")
        stressed = [
            value * float(multiplier) + float(additive)
            for value in values
        ]
        summaries[name] = {
            "mean_improvement": sum(stressed) / len(stressed),
            "median_improvement": _quantile(stressed, 0.5),
            "positive_improvement_share": sum(value > 0 for value in stressed)
            / len(stressed),
            "worst_observed_improvement": min(stressed),
        }
    return {
        "paired_observation_count": len(values),
        "baseline_mean_improvement": sum(values) / len(values),
        "scenarios": summaries,
        "interpretation": (
            "Shock parameters are user-specified what-if assumptions, not "
            "estimated probabilities or forecasts. Positive values favor "
            "candidate under the supplied direction convention."
        ),
    }
