"""Chronological rolling conformal intervals and empirical coverage diagnostics."""
from __future__ import annotations

import numpy as np


def rolling_conformal_intervals(
    actual,
    prediction,
    *,
    calibration_window: int = 30,
    alpha: float = 0.10,
) -> dict[str, object]:
    """Construct one-step-ahead intervals using only earlier absolute errors.

    The first calibration_window rows are warm-up observations and have no
    interval. At time t, the quantile uses residuals from [t-window, t), so
    the current outcome never leaks into its own interval.
    """
    y = np.asarray(actual, dtype=float).reshape(-1)
    pred = np.asarray(prediction, dtype=float).reshape(-1)
    if y.size != pred.size or y.size == 0:
        raise ValueError("actual and prediction must have equal non-zero length")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("actual and prediction must be finite")
    if isinstance(calibration_window, bool) or not isinstance(calibration_window, int) or calibration_window < 2:
        raise ValueError("calibration_window must be an integer >= 2")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    lower = np.full(y.size, np.nan)
    upper = np.full(y.size, np.nan)
    radius = np.full(y.size, np.nan)
    errors = np.abs(y - pred)
    for index in range(calibration_window, y.size):
        scores = errors[index - calibration_window:index]
        rank = int(np.ceil((calibration_window + 1) * (1 - alpha)))
        if rank > calibration_window:
            continue
        width = float(np.sort(scores)[rank - 1])
        radius[index] = width
        lower[index] = pred[index] - width
        upper[index] = pred[index] + width
    valid = np.isfinite(radius)
    covered = (y[valid] >= lower[valid]) & (y[valid] <= upper[valid])
    return {
        "lower": lower.tolist(),
        "prediction": pred.tolist(),
        "upper": upper.tolist(),
        "radius": radius.tolist(),
        "warmup_observations": min(calibration_window, int(y.size)),
        "interval_count": int(valid.sum()),
        "empirical_coverage": float(covered.mean()) if covered.size else None,
        "empirical_mean_width": float((upper[valid] - lower[valid]).mean()) if valid.any() else None,
        "alpha": float(alpha),
        "calibration_window": calibration_window,
        "warning": "Rolling chronological calibration avoids using future outcomes, but serial dependence can invalidate nominal conformal coverage. Monitor coverage on a later untouched period.",
    }
