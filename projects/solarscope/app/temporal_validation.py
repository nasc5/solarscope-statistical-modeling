"""Leakage-safe temporal validation and predictive monitoring diagnostics."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def _finite(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    result = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        result.append(number)
    if not result:
        raise ValueError(f"{name} must contain at least one observation")
    return result


def walk_forward_splits(
    n_observations: int,
    *,
    initial_train_size: int,
    test_size: int,
    step_size: int | None = None,
    gap: int = 0,
    expanding: bool = True,
) -> dict[str, Any]:
    """Create ordered train/test index ranges without shuffling observations.

    Ranges are half-open. The gap excludes observations immediately before
    each test block from training, reducing leakage from overlapping labels.
    """
    for name, value in (
        ("n_observations", n_observations),
        ("initial_train_size", initial_train_size),
        ("test_size", test_size),
        ("gap", gap),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if step_size is None:
        step_size = test_size
    if isinstance(step_size, bool) or not isinstance(step_size, int):
        raise TypeError("step_size must be an integer")
    if n_observations < 1 or initial_train_size < 1 or test_size < 1:
        raise ValueError("observation and window sizes must be positive")
    if step_size < 1 or gap < 0:
        raise ValueError("step_size must be positive and gap non-negative")
    if not isinstance(expanding, bool):
        raise TypeError("expanding must be boolean")
    if initial_train_size + gap + test_size > n_observations:
        raise ValueError("insufficient observations for the first train/test split")

    folds = []
    test_start = initial_train_size + gap
    while test_start + test_size <= n_observations:
        train_end = test_start - gap
        train_start = 0 if expanding else train_end - initial_train_size
        if train_start < 0:
            break
        folds.append({
            "fold": len(folds) + 1,
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_start + test_size,
            "train_count": train_end - train_start,
            "test_count": test_size,
        })
        test_start += step_size
    if not folds:
        raise ValueError("configuration produces no complete validation folds")
    return {
        "method": "expanding_window" if expanding else "sliding_window",
        "observation_count": n_observations,
        "gap": gap,
        "folds": folds,
        "interpretation": (
            "Indices are chronological and half-open. Fit preprocessing and "
            "feature selection using each training range only; never inspect "
            "test outcomes when constructing a fold."
        ),
    }


def cusum_change_diagnostic(
    values: Sequence[float],
    *,
    threshold: float = 1.36,
) -> dict[str, Any]:
    """Exploratory two-sided standardized CUSUM diagnostic for a mean shift."""
    data = _finite(values, "values")
    if len(data) < 4:
        raise ValueError("at least four observations are required")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be numeric")
    if not math.isfinite(float(threshold)) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    count = len(data)
    mean_value = sum(data) / count
    variance = sum((item - mean_value) ** 2 for item in data) / (count - 1)
    standard_deviation = math.sqrt(variance)
    if standard_deviation == 0:
        return {
            "observation_count": count,
            "mean": mean_value,
            "standard_deviation": 0.0,
            "max_abs_cusum": 0.0,
            "candidate_change_index": None,
            "threshold": float(threshold),
            "signal": False,
            "interpretation": "No variation is present in the supplied series.",
        }
    cumulative = 0.0
    path = []
    for item in data:
        cumulative += (item - mean_value) / standard_deviation
        path.append(cumulative / math.sqrt(count))
    index = max(range(count - 1), key=lambda i: abs(path[i]))
    maximum = abs(path[index])
    return {
        "observation_count": count,
        "mean": mean_value,
        "standard_deviation": standard_deviation,
        "max_abs_cusum": maximum,
        "candidate_change_index": index + 1,
        "threshold": float(threshold),
        "signal": maximum > threshold,
        "interpretation": (
            "Exploratory change-point flag, not a calibrated hypothesis test. "
            "Autocorrelation, seasonality, multiple looks and threshold choice "
            "affect false-alarm rates; confirm with domain review."
        ),
    }


def degradation_monitor(
    baseline_metrics: Sequence[float],
    recent_metrics: Sequence[float],
    *,
    direction: str = "higher",
    alert_threshold: float = 2.0,
) -> dict[str, Any]:
    """Compare baseline and recent metric windows using pooled standardized shift."""
    baseline = _finite(baseline_metrics, "baseline_metrics")
    recent = _finite(recent_metrics, "recent_metrics")
    if len(baseline) < 2 or len(recent) < 2:
        raise ValueError("each monitoring window needs at least two observations")
    if direction not in {"higher", "lower"}:
        raise ValueError("direction must be 'higher' or 'lower'")
    if isinstance(alert_threshold, bool) or not isinstance(
        alert_threshold, (int, float)
    ):
        raise TypeError("alert_threshold must be numeric")
    if not math.isfinite(float(alert_threshold)) or alert_threshold <= 0:
        raise ValueError("alert_threshold must be finite and positive")

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def variance(values: list[float]) -> float:
        center = mean(values)
        return sum((item - center) ** 2 for item in values) / (len(values) - 1)

    baseline_mean = mean(baseline)
    recent_mean = mean(recent)
    pooled_variance = (
        (len(baseline) - 1) * variance(baseline)
        + (len(recent) - 1) * variance(recent)
    ) / (len(baseline) + len(recent) - 2)
    pooled_sd = math.sqrt(pooled_variance)
    raw_change = recent_mean - baseline_mean
    oriented_change = -raw_change if direction == "higher" else raw_change
    standardized = (
        oriented_change / pooled_sd if pooled_sd > 0
        else (math.inf if oriented_change > 0 else
              -math.inf if oriented_change < 0 else 0.0)
    )
    return {
        "baseline_count": len(baseline),
        "recent_count": len(recent),
        "baseline_mean": baseline_mean,
        "recent_mean": recent_mean,
        "raw_change": raw_change,
        "direction": direction,
        "standardized_degradation": standardized,
        "alert_threshold": float(alert_threshold),
        "alert": standardized >= alert_threshold,
        "interpretation": (
            "Window comparison is a monitoring heuristic, not a causal or "
            "formal sequential test. Use fixed windows and calibrate thresholds "
            "on historical data to control false alarms."
        ),
    }


def interval_calibration(
    observed: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    nominal_coverage: float = 0.95,
) -> dict[str, Any]:
    """Evaluate empirical interval coverage, width and Winkler interval score."""
    actual = _finite(observed, "observed")
    lows = _finite(lower, "lower")
    highs = _finite(upper, "upper")
    if len(actual) != len(lows) or len(actual) != len(highs):
        raise ValueError("observed and interval bounds must have equal lengths")
    if isinstance(nominal_coverage, bool) or not isinstance(
        nominal_coverage, (int, float)
    ):
        raise TypeError("nominal_coverage must be numeric")
    if not 0 < nominal_coverage < 1:
        raise ValueError("nominal_coverage must be between zero and one")
    if any(lo > hi for lo, hi in zip(lows, highs, strict=True)):
        raise ValueError("each lower bound must be less than or equal to upper")
    count = len(actual)
    covered = [
        lo <= value <= hi
        for value, lo, hi in zip(actual, lows, highs, strict=True)
    ]
    widths = [hi - lo for lo, hi in zip(lows, highs, strict=True)]
    alpha = 1.0 - float(nominal_coverage)
    scores = []
    for value, lo, hi in zip(actual, lows, highs, strict=True):
        width = hi - lo
        penalty = 0.0
        if value < lo:
            penalty = (2.0 / alpha) * (lo - value)
        elif value > hi:
            penalty = (2.0 / alpha) * (value - hi)
        scores.append(width + penalty)
    coverage = sum(covered) / count
    return {
        "observation_count": count,
        "nominal_coverage": float(nominal_coverage),
        "empirical_coverage": coverage,
        "coverage_gap": coverage - float(nominal_coverage),
        "mean_interval_width": sum(widths) / count,
        "mean_winkler_score": sum(scores) / count,
        "covered_count": sum(covered),
        "interpretation": (
            "Coverage is empirical on the supplied holdout observations. "
            "Assess uncertainty in coverage and evaluate calibration on data "
            "not used to fit or tune the prediction intervals."
        ),
    }
