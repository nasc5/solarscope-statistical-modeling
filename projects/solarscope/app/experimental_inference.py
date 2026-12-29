"""Paired resampling inference and multiplicity control for benchmark studies."""
from __future__ import annotations

import math
import random


def _finite_vector(values: object, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        raise ValueError(f"{name} must contain at least two paired values")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must contain only numeric values")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"{name} must contain only finite values")
        result.append(converted)
    return result


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_bootstrap_mean_difference(
    baseline: list[float] | tuple[float, ...],
    candidate: list[float] | tuple[float, ...],
    *,
    confidence_level: float = 0.95,
    resamples: int = 2000,
    random_seed: int = 42,
) -> dict[str, float | int | str]:
    """Estimate candidate-minus-baseline paired mean difference and percentile CI.

    Inputs must represent the same evaluation units in the same order. The
    interval quantifies resampling uncertainty conditional on those units; it
    does not correct dataset shift, dependence between units, or selection bias.
    """
    left = _finite_vector(baseline, "baseline")
    right = _finite_vector(candidate, "candidate")
    if len(left) != len(right):
        raise ValueError("baseline and candidate must have equal paired lengths")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    if isinstance(resamples, bool) or not isinstance(resamples, int):
        raise TypeError("resamples must be an integer")
    if resamples < 1000:
        raise ValueError("resamples must be greater than or equal to 1000")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("random_seed must be an integer")

    differences = [new - old for old, new in zip(left, right)]
    observed = math.fsum(differences) / len(differences)
    rng = random.Random(random_seed)
    samples = []
    size = len(differences)
    for _ in range(resamples):
        draw = (differences[rng.randrange(size)] for _ in range(size))
        samples.append(math.fsum(draw) / size)

    tail = (1.0 - confidence_level) / 2.0
    return {
        "n_pairs": size,
        "resamples": resamples,
        "confidence_level": confidence_level,
        "mean_difference": observed,
        "ci_lower": _quantile(samples, tail),
        "ci_upper": _quantile(samples, 1.0 - tail),
        "seed": random_seed,
        "estimand": "candidate_minus_baseline",
        "method": "paired_nonparametric_percentile_bootstrap",
        "interpretation": (
            "Positive values favor the candidate only when larger metric values "
            "are desirable; reverse the interpretation for loss/error metrics."
        ),
    }


def paired_sign_flip_test(
    baseline: list[float] | tuple[float, ...],
    candidate: list[float] | tuple[float, ...],
    *,
    resamples: int = 10000,
    random_seed: int = 42,
) -> dict[str, float | int | str]:
    """Monte Carlo two-sided paired sign-flip test under symmetry about zero."""
    left = _finite_vector(baseline, "baseline")
    right = _finite_vector(candidate, "candidate")
    if len(left) != len(right):
        raise ValueError("baseline and candidate must have equal paired lengths")
    if isinstance(resamples, bool) or not isinstance(resamples, int):
        raise TypeError("resamples must be an integer")
    if resamples < 1000:
        raise ValueError("resamples must be greater than or equal to 1000")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("random_seed must be an integer")

    differences = [new - old for old, new in zip(left, right)]
    observed = abs(math.fsum(differences) / len(differences))
    rng = random.Random(random_seed)
    exceedances = 0
    for _ in range(resamples):
        statistic = abs(
            math.fsum(value if rng.getrandbits(1) else -value for value in differences)
            / len(differences)
        )
        if statistic >= observed:
            exceedances += 1
    p_value = (exceedances + 1) / (resamples + 1)
    return {
        "n_pairs": len(differences),
        "resamples": resamples,
        "absolute_observed_mean_difference": observed,
        "p_value_two_sided": p_value,
        "seed": random_seed,
        "method": "paired_monte_carlo_sign_flip",
        "null_hypothesis": "paired differences are symmetric about zero",
        "assumption": "sign-flip validity requires symmetry of paired differences under the null",
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Return Holm step-down adjusted p-values, preserving input key order."""
    if not isinstance(p_values, dict) or not p_values:
        raise ValueError("p_values must be a non-empty dictionary")
    checked = {}
    for name, value in p_values.items():
        if not isinstance(name, str):
            raise TypeError("p-value names must be strings")
        if not name.strip():
            raise ValueError("p-value names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"p-value for {name!r} must be numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"p-value for {name!r} must be between zero and one")
        checked[name] = number

    ordered = sorted(checked, key=checked.__getitem__)
    count = len(ordered)
    adjusted = {}
    running_max = 0.0
    for rank, name in enumerate(ordered):
        candidate = min(1.0, (count - rank) * checked[name])
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return {name: adjusted[name] for name in p_values}
