"""Dependence-aware inference for rolling-origin forecast comparisons."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from scipy.stats import t


def _paired_errors(
    actual: Any, baseline_forecast: Any, candidate_forecast: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = [
        np.asarray(values, dtype=float).reshape(-1)
        for values in (actual, baseline_forecast, candidate_forecast)
    ]
    if any(array.size < 8 for array in arrays):
        raise ValueError("At least eight paired forecast observations are required")
    if len({array.size for array in arrays}) != 1:
        raise ValueError("Actual and forecast arrays must have equal lengths")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Actual and forecast arrays must contain finite values")
    return tuple(arrays)


def diebold_mariano_test(
    actual: Any,
    baseline_forecast: Any,
    candidate_forecast: Any,
    *,
    horizon: int = 1,
    max_lag: int | None = None,
    power: int = 2,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Compare paired forecast losses using a Bartlett HAC variance estimate.

    The loss differential is candidate loss minus baseline loss; positive values
    therefore indicate worse candidate forecasts. For overlapping h-step
    forecasts, the default HAC lag is h-1. The HLN finite-sample adjustment is
    applied. The test assumes a covariance-stationary loss-differential series.
    """
    y, baseline, candidate = _paired_errors(
        actual, baseline_forecast, candidate_forecast
    )
    n = y.size
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon < n
    ):
        raise ValueError("horizon must be an integer between 1 and n-1")
    if isinstance(power, bool) or power not in (1, 2):
        raise ValueError("power must be 1 (absolute) or 2 (squared) loss")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be two-sided, greater or less")
    lag = horizon - 1 if max_lag is None else max_lag
    if isinstance(lag, bool) or not isinstance(lag, int) or not 0 <= lag < n:
        raise ValueError("max_lag must be an integer between 0 and n-1")

    baseline_error = y - baseline
    candidate_error = y - candidate
    if power == 1:
        differential = np.abs(candidate_error) - np.abs(baseline_error)
        loss_name = "absolute_error"
    else:
        differential = candidate_error**2 - baseline_error**2
        loss_name = "squared_error"
    mean_difference = float(differential.mean())
    centered = differential - mean_difference
    long_run_variance = float(centered @ centered / n)
    for offset in range(1, lag + 1):
        autocovariance = float(centered[offset:] @ centered[:-offset] / n)
        weight = 1.0 - offset / (lag + 1)
        long_run_variance += 2.0 * weight * autocovariance
    if long_run_variance <= 0 or not math.isfinite(long_run_variance):
        raise ValueError("HAC long-run variance is not positive; test is undefined")
    standard_error = math.sqrt(long_run_variance / n)
    dm_raw = mean_difference / standard_error
    correction_squared = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if correction_squared <= 0:
        raise ValueError("Insufficient observations for the HLN correction")
    statistic = dm_raw * math.sqrt(correction_squared)
    if alternative == "two-sided":
        p_value = float(2 * t.sf(abs(statistic), df=n - 1))
    elif alternative == "greater":
        p_value = float(t.sf(statistic, df=n - 1))
    else:
        p_value = float(t.cdf(statistic, df=n - 1))
    return {
        "n_forecasts": int(n),
        "loss": loss_name,
        "mean_loss_difference_candidate_minus_baseline": mean_difference,
        "hac_standard_error": standard_error,
        "diebold_mariano_statistic": statistic,
        "p_value": p_value,
        "alternative": alternative,
        "horizon": horizon,
        "hac_max_lag": lag,
        "hln_correction_applied": True,
        "interpretation": (
            "Positive loss difference means the candidate has higher loss; "
            "negative means the candidate has lower loss."
        ),
        "assumptions": [
            "Forecasts are paired on identical target observations and origins.",
            "The loss-differential process is covariance stationary.",
            "The HAC lag is adequate for serial dependence and forecast overlap.",
        ],
    }


def moving_block_bootstrap_mean(
    values: Any,
    *,
    block_length: int,
    resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Percentile interval for a mean using non-circular moving time blocks."""
    series = np.asarray(values, dtype=float).reshape(-1)
    n = series.size
    if n < 8 or not np.isfinite(series).all():
        raise ValueError("values must contain at least eight finite observations")
    if (
        isinstance(block_length, bool)
        or not isinstance(block_length, int)
        or not 1 <= block_length <= n
    ):
        raise ValueError("block_length must be an integer between 1 and n")
    if isinstance(resamples, bool) or not isinstance(resamples, int):
        raise TypeError("resamples must be an integer")
    if resamples < 1000:
        raise ValueError("resamples must be at least 1000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if (
        not isinstance(confidence_level, (int, float))
        or isinstance(confidence_level, bool)
    ):
        raise TypeError("confidence_level must be numeric")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")

    rng = random.Random(seed)
    estimates = []
    blocks_needed = math.ceil(n / block_length)
    starts = range(n - block_length + 1)
    for _ in range(resamples):
        sample = []
        for _ in range(blocks_needed):
            start = rng.choice(starts)
            sample.extend(series[start : start + block_length])
        estimates.append(float(np.mean(sample[:n])))
    alpha = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
    return {
        "n_observations": int(n),
        "block_length": block_length,
        "resamples": resamples,
        "confidence_level": float(confidence_level),
        "mean": float(series.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "seed": seed,
        "method": "non_circular_moving_block_percentile_bootstrap",
        "warning": (
            "The interval depends on block length and approximate stationarity. "
            "It does not correct model-selection bias or structural breaks."
        ),
    }
