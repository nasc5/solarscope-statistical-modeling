"""Robustness diagnostics and approximate paired-study planning."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any


def _values(items: Sequence[float], name: str) -> list[float]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    if len(items) < 2:
        raise ValueError(f"{name} must contain at least two observations")
    result = []
    for index, value in enumerate(items):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        result.append(number)
    return result


def _quantile(items: list[float], probability: float) -> float:
    ordered = sorted(items)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def paired_bootstrap_intervals(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: str = "minimize",
    confidence_level: float = 0.95,
    n_bootstrap: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Return percentile and BCa intervals for paired mean improvement."""
    ref = _values(reference, "reference")
    cand = _values(candidate, "candidate")
    if len(ref) != len(cand):
        raise ValueError("paired inputs must have equal lengths")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("invalid direction")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int):
        raise TypeError("n_bootstrap must be an integer")
    if n_bootstrap < 1000:
        raise ValueError("n_bootstrap must be at least 1000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if (
        not isinstance(confidence_level, (int, float))
        or isinstance(confidence_level, bool)
    ):
        raise TypeError("confidence_level must be numeric")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")

    differences = [
        a - b if direction == "minimize" else b - a
        for a, b in zip(ref, cand, strict=True)
    ]
    n = len(differences)
    observed = sum(differences) / n
    rng = random.Random(seed)
    estimates = [
        sum(rng.choices(differences, k=n)) / n for _ in range(n_bootstrap)
    ]
    alpha = (1 - float(confidence_level)) / 2
    percentile = [
        _quantile(estimates, alpha),
        _quantile(estimates, 1 - alpha),
    ]

    less = sum(value < observed for value in estimates)
    equal = sum(value == observed for value in estimates)
    proportion = (less + 0.5 * equal) / n_bootstrap
    epsilon = 0.5 / n_bootstrap
    proportion = min(1 - epsilon, max(epsilon, proportion))
    normal = NormalDist()
    bias = normal.inv_cdf(proportion)
    jackknife = [(sum(differences) - value) / (n - 1) for value in differences]
    jack_mean = sum(jackknife) / n
    centered = [jack_mean - value for value in jackknife]
    sum_sq = sum(value**2 for value in centered)
    acceleration = (
        sum(value**3 for value in centered) / (6 * sum_sq**1.5)
        if sum_sq > 0
        else 0.0
    )

    def adjusted_probability(probability: float) -> float:
        z = normal.inv_cdf(probability)
        denominator = 1 - acceleration * (bias + z)
        if denominator == 0:
            return 0.0 if bias + z < 0 else 1.0
        adjusted_z = bias + (bias + z) / denominator
        return min(1.0, max(0.0, normal.cdf(adjusted_z)))

    adjusted = [
        adjusted_probability(alpha),
        adjusted_probability(1 - alpha),
    ]
    return {
        "paired_observation_count": n,
        "mean_paired_improvement": observed,
        "confidence_level": float(confidence_level),
        "bootstrap_resamples": n_bootstrap,
        "seed": seed,
        "percentile_interval": {
            "lower": percentile[0],
            "upper": percentile[1],
        },
        "bca_interval": {
            "lower": _quantile(estimates, adjusted[0]),
            "upper": _quantile(estimates, adjusted[1]),
            "bias_correction": bias,
            "acceleration": acceleration,
        },
        "interpretation": (
            "Intervals describe paired resampling uncertainty; BCa does not "
            "repair dependence, selection bias, or non-representative sampling."
        ),
    }


def paired_difference_sensitivity(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: str = "minimize",
    trim_fraction: float = 0.10,
) -> dict[str, Any]:
    """Compare mean, median, trimmed/winsorized means and leave-one-out range."""
    ref = _values(reference, "reference")
    cand = _values(candidate, "candidate")
    if len(ref) != len(cand):
        raise ValueError("paired inputs must have equal lengths")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("invalid direction")
    if isinstance(trim_fraction, bool) or not isinstance(trim_fraction, (int, float)):
        raise TypeError("trim_fraction must be numeric")
    if not 0 <= trim_fraction < 0.5:
        raise ValueError("trim_fraction must be in [0, 0.5)")
    values = sorted(
        a - b if direction == "minimize" else b - a
        for a, b in zip(ref, cand, strict=True)
    )
    n = len(values)
    trim = int(n * float(trim_fraction))
    retained = values[trim : n - trim] if trim else values
    lower_index = min(n - 1, trim)
    upper_index = max(0, n - trim - 1)
    winsorized = [
        min(values[upper_index], max(values[lower_index], value))
        for value in values
    ]
    mean_value = sum(values) / n
    median_value = _quantile(values, 0.5)
    deviations = [abs(value - median_value) for value in values]
    mad = _quantile(deviations, 0.5)
    leave_one_out = [(sum(values) - value) / (n - 1) for value in values]
    return {
        "paired_observation_count": n,
        "mean_improvement": mean_value,
        "median_improvement": median_value,
        "trimmed_mean_improvement": sum(retained) / len(retained),
        "winsorized_mean_improvement": sum(winsorized) / n,
        "leave_one_out_mean_range": {
            "lower": min(leave_one_out),
            "upper": max(leave_one_out),
        },
        "median_absolute_deviation": mad,
        "potential_outlier_count_mad_3_5": (
            sum(abs(value - median_value) > 3.5 * 1.4826 * mad for value in values)
            if mad > 0
            else 0
        ),
        "interpretation": (
            "Sensitivity summaries are diagnostics, not automatic grounds for "
            "deleting observations. Report the pre-specified primary estimand."
        ),
    }


def paired_power_planning(
    standardized_effect: float,
    *,
    alpha: float = 0.05,
    target_power: float = 0.80,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Normal-approximation planning for a two-sided paired mean test."""
    if isinstance(standardized_effect, bool) or not isinstance(
        standardized_effect, (int, float)
    ):
        raise TypeError("standardized_effect must be numeric")
    effect = abs(float(standardized_effect))
    if not math.isfinite(effect) or effect <= 0:
        raise ValueError("standardized_effect must be finite and greater than zero")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not 0.5 < target_power < 1:
        raise ValueError("target_power must be between 0.5 and one")
    normal = NormalDist()
    critical = normal.inv_cdf(1 - alpha / 2)
    target_z = normal.inv_cdf(target_power)
    required = max(2, math.ceil(((critical + target_z) / effect) ** 2))
    result = {
        "method": "normal_approximation_paired_two_sided",
        "standardized_effect": effect,
        "alpha": alpha,
        "target_power": target_power,
        "required_paired_units_approx": required,
        "assumptions": (
            "Independent paired units and planned standardized effect; normal "
            "approximation excludes clustering, multiplicity and attrition."
        ),
    }
    if sample_size is not None:
        if isinstance(sample_size, bool) or not isinstance(sample_size, int):
            raise TypeError("sample_size must be an integer")
        if sample_size < 2:
            raise ValueError("sample_size must be at least two")
        noncentrality = math.sqrt(sample_size) * effect
        achieved = normal.cdf(noncentrality - critical) + normal.cdf(
            -noncentrality - critical
        )
        result.update({
            "sample_size_paired_units": sample_size,
            "approximate_achieved_power": achieved,
            "target_met": achieved >= target_power,
        })
    return result
