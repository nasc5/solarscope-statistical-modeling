"""Sequential monitoring for forecast errors.

These diagnostics are operational alarms, not hypothesis tests or proof of
concept drift. Inputs must be ordered by forecast origin.
"""
from __future__ import annotations

import numpy as np


def page_hinkley(
    values,
    *,
    delta: float = 0.005,
    threshold: float = 5.0,
    min_instances: int = 20,
) -> dict[str, object]:
    """Detect a sustained upward shift in a finite numeric sequence.

    The detector monitors deviations from the running mean. It returns the
    first alarm index (zero-based), or None when no alarm occurs.
    """
    if isinstance(min_instances, bool) or not isinstance(min_instances, int) or min_instances < 2:
        raise ValueError("min_instances must be an integer >= 2")
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and >= 0")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and > 0")
    data = np.asarray(values, dtype=float)
    if data.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(data) < min_instances:
        raise ValueError("Insufficient observations for sequential monitoring")
    if not np.isfinite(data).all():
        raise ValueError("values must contain only finite observations")

    mean = 0.0
    cumulative = 0.0
    minimum = 0.0
    alarm_index = None
    for index, value in enumerate(data, start=1):
        mean += (float(value) - mean) / index
        cumulative += float(value) - mean - delta
        minimum = min(minimum, cumulative)
        if index >= min_instances and cumulative - minimum > threshold:
            alarm_index = index - 1
            break
    return {
        "alarm": alarm_index is not None,
        "alarm_index": alarm_index,
        "observations": int(len(data)),
        "delta": float(delta),
        "threshold": float(threshold),
        "method": "one-sided Page-Hinkley on ordered values",
        "interpretation": "Screening alarm only; calibrate threshold on historical in-control data.",
    }
