import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from projects.solarscope.src.temporal_validation import expanding_window_backtest


def test_expanding_window_uses_future_periods_only_for_testing():
    dates = pd.date_range("2022-01-01", periods=36, freq="MS")
    frame = pd.DataFrame({
        "month": dates,
        "x": np.arange(36, dtype=float),
        "target": np.arange(36, dtype=float) * 2,
        "baseline": np.arange(36, dtype=float) * 2 + 1,
    })
    predictions, report = expanding_window_backtest(
        frame, date_col="month", target_col="target",
        feature_cols=["x"], estimator=LinearRegression(),
        baseline_col="baseline", min_train_periods=18,
        test_periods=3, step_periods=3,
    )
    assert report["fold_count"] == 6
    assert predictions["month"].min() > dates[17]
    assert report["promotion_eligible"] is True
    assert (predictions["prediction"] - predictions["actual"]).abs().max() < 1e-8


def test_rejects_missing_columns():
    frame = pd.DataFrame({"month": pd.date_range("2024-01-01", periods=3, freq="MS")})
    with pytest.raises(ValueError, match="Missing required columns"):
        expanding_window_backtest(
            frame, date_col="month", target_col="target",
            feature_cols=["x"], estimator=LinearRegression(),
            baseline_col="baseline",
        )


def test_rejects_insufficient_history():
    frame = pd.DataFrame({
        "month": pd.date_range("2024-01-01", periods=5, freq="MS"),
        "x": range(5), "target": range(5), "baseline": range(5),
    })
    with pytest.raises(ValueError, match="Insufficient distinct periods"):
        expanding_window_backtest(
            frame, date_col="month", target_col="target",
            feature_cols=["x"], estimator=LinearRegression(),
            baseline_col="baseline", min_train_periods=4, test_periods=3,
        )
