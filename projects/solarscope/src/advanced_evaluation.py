"""Advanced, dependency-light evaluation tools for time-series forecasts.

These functions compare forecasts on the same chronological observations.
They do not select or promote a production model. For dependent time series,
use chronological holdouts and interpret bootstrap/conformal coverage with
care: serial dependence can invalidate exchangeability-based guarantees.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class DieboldMarianoResult:
    statistic: float | None
    p_value_two_sided: float | None
    mean_loss_difference: float
    observations: int
    hac_lags: int
    interpretation: str


def _paired_arrays(actual: Any, forecast_a: Any, forecast_b: Any) -> tuple[np.ndarray, ...]:
    arrays = [np.asarray(value, dtype=float).reshape(-1) for value in (actual, forecast_a, forecast_b)]
    if len({array.size for array in arrays}) != 1 or arrays[0].size < 3:
        raise ValueError("Inputs must have equal length and at least three observations")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Inputs must contain only finite values")
    return arrays[0], arrays[1], arrays[2]


def diebold_mariano_test(
    actual: Any,
    forecast_a: Any,
    forecast_b: Any,
    *,
    horizon: int = 1,
    loss: str = "squared",
    hac_lags: int | None = None,
) -> dict[str, Any]:
    """Two-sided Diebold-Mariano test with Bartlett HAC variance and HLN correction.

    The loss differential is loss(A)-loss(B): positive values indicate A has
    larger average loss. For overlapping h-step forecasts, the default HAC
    lag is h-1. The normal approximation is reported; small samples need care.
    """
    y, a, b = _paired_arrays(actual, forecast_a, forecast_b)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if loss == "squared":
        differential = (y - a) ** 2 - (y - b) ** 2
    elif loss == "absolute":
        differential = np.abs(y - a) - np.abs(y - b)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")

    n = differential.size
    if hac_lags is not None and (isinstance(hac_lags, bool) or not isinstance(hac_lags, int) or hac_lags < 0):
        raise ValueError("hac_lags must be a non-negative integer")
    max_lags = min(n - 1, horizon - 1 if hac_lags is None else hac_lags)
    centered = differential - differential.mean()
    long_run_variance = float(np.dot(centered, centered) / n)
    for lag in range(1, max_lags + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run_variance += 2.0 * (1.0 - lag / (max_lags + 1.0)) * covariance

    correction_squared = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if correction_squared <= 0:
        raise ValueError("sample size is too small for the requested horizon and HLN correction")
    if long_run_variance <= np.finfo(float).eps:
        # A constant loss differential has no estimable sampling variance.
        # Returning p=0 or p=1 would create false inferential certainty.
        statistic = None
        p_value = None
    else:
        statistic = float(differential.mean() / np.sqrt(long_run_variance / n))
        statistic *= float(np.sqrt(correction_squared))
        p_value = float(2.0 * norm.sf(abs(statistic)))

    mean_difference = float(differential.mean())
    interpretation = (
        "The loss differential has zero estimated variance; inferential testing is undefined."
        if statistic is None
        else "Forecast A has higher average loss than forecast B."
        if mean_difference > 0
        else "Forecast A has lower average loss than forecast B."
        if mean_difference < 0
        else "Forecasts have equal average loss on this sample."
    )
    return asdict(DieboldMarianoResult(
        statistic=statistic,
        p_value_two_sided=p_value,
        mean_loss_difference=mean_difference,
        observations=n,
        hac_lags=max_lags,
        interpretation=interpretation,
    ))


def paired_block_bootstrap_mae(
    actual: Any,
    forecast_a: Any,
    forecast_b: Any,
    *,
    block_length: int = 3,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Circular moving-block bootstrap CI for MAE(A)-MAE(B).

    Resampling paired time blocks preserves local serial dependence better
    than an IID bootstrap. It is still an approximation, not a guarantee.
    """
    y, a, b = _paired_arrays(actual, forecast_a, forecast_b)
    n = y.size
    if isinstance(block_length, bool) or not isinstance(block_length, int) or not 1 <= block_length <= n:
        raise ValueError("block_length must be between 1 and sample size")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    point = float(np.mean(np.abs(y - a) - np.abs(y - b)))
    rng = np.random.default_rng(random_state)
    n_blocks = int(np.ceil(n / block_length))
    offsets = np.arange(block_length)
    estimates = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        sample_idx = ((starts[:, None] + offsets) % n).reshape(-1)[:n]
        estimates[index] = np.mean(np.abs(y[sample_idx] - a[sample_idx]) - np.abs(y[sample_idx] - b[sample_idx]))

    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return {
        "mae_difference_a_minus_b": point,
        "confidence_level": confidence_level,
        "confidence_interval": [float(lower), float(upper)],
        "block_length": block_length,
        "n_resamples": n_resamples,
        "random_state": random_state,
        "interpretation": (
            "A has lower MAE" if upper < 0 else
            "A has higher MAE" if lower > 0 else
            "The interval includes zero; the ranking is uncertain"
        ),
    }


def conformal_prediction_interval(
    calibration_actual: Any,
    calibration_prediction: Any,
    test_prediction: Any,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Symmetric split-conformal intervals from a chronological calibration set.

    Supply a calibration segment that occurs strictly before the test segment.
    The finite-sample 'higher' quantile is used. Coverage guarantees require
    exchangeability; time-series dependence can weaken nominal coverage.
    """
    y = np.asarray(calibration_actual, dtype=float).reshape(-1)
    pred = np.asarray(calibration_prediction, dtype=float).reshape(-1)
    future = np.asarray(test_prediction, dtype=float).reshape(-1)
    if y.size != pred.size or y.size < 1 or future.size < 1:
        raise ValueError("Calibration arrays must match and test predictions cannot be empty")
    if not (np.isfinite(y).all() and np.isfinite(pred).all() and np.isfinite(future).all()):
        raise ValueError("Inputs must contain only finite values")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    scores = np.abs(y - pred)
    rank = int(np.ceil((scores.size + 1) * (1.0 - alpha)))
    # The formal finite-sample split-conformal quantile is +infinity when
    # the requested order statistic exceeds the calibration sample size.
    radius = float("inf") if rank > scores.size else float(np.sort(scores)[rank - 1])
    return {
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
        "calibration_size": int(scores.size),
        "quantile_rank": rank,
        "interval_radius": radius,
        "lower": (future - radius).tolist(),
        "prediction": future.tolist(),
        "upper": (future + radius).tolist(),
        "finite_sample_quantile_available": rank <= scores.size,
        "coverage_assumption": "Exchangeability; assess empirical chronological coverage under serial dependence.",
    }
