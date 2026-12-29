from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from projects.solarscope.src.statistical_forecasting import (
    compare_univariate_forecasters,
)


def test_rolling_origin_comparison_is_chronological():
    index = pd.date_range("2018-01-01", periods=48, freq="MS")
    values = 100 + np.arange(48) * 1.5 + 8 * np.sin(2 * np.pi * np.arange(48) / 12)
    series = pd.Series(values, index=index)

    predictions, metrics, failures = compare_univariate_forecasters(
        series, initial_train_size=30, horizon=4, step=6, seasonal_periods=12
    )

    assert set(metrics["model"]) >= {"naive", "ets_additive_damped", "arima_111"}
    assert "ets_additive_seasonal" in set(metrics["model"])
    assert metrics["fold"].nunique() == 3
    assert (metrics["train_size"] >= 30).all()
    assert (predictions["date"] > pd.Timestamp("2020-06-01")).all()
    assert np.isfinite(metrics[["mae", "rmse", "bias"]].to_numpy()).all()
    assert list(failures.columns) == [
        "fold", "model", "train_end", "error_type", "error"
    ]


def test_sarima_requires_three_complete_seasonal_cycles():
    index = pd.date_range("2020-01-01", periods=32, freq="MS")
    series = pd.Series(np.arange(32, dtype=float) + 10, index=index)
    _, metrics, _ = compare_univariate_forecasters(
        series, initial_train_size=24, horizon=2, step=2, seasonal_periods=12
    )
    assert "sarima_111_111" not in set(metrics["model"])


def test_invalid_series_and_windows_are_rejected():
    with pytest.raises(ValueError, match="chronological"):
        compare_univariate_forecasters(
            pd.Series([1.0] * 12, index=list(range(11, -1, -1))),
            initial_train_size=8,
        )
    with pytest.raises(ValueError, match="initial_train_size"):
        compare_univariate_forecasters(
            pd.Series(np.arange(12, dtype=float)), initial_train_size=12
        )
