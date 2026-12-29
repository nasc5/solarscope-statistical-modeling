"""Synthetic temporal stress tests for SolarScope validation gates."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from projects.solarscope.src.temporal_validation import expanding_window_backtest


def _panel():
    rng = np.random.default_rng(41)
    periods = pd.date_range("2021-01-01", periods=42, freq="MS")
    trend = np.arange(len(periods), dtype=float)
    return pd.DataFrame({
        "month": periods,
        "signal": trend + rng.normal(0, 0.2, len(periods)),
        "target": 2.0 * trend + rng.normal(0, 0.5, len(periods)),
        "baseline": 2.0 * trend + 3.0,
    })


def _run(frame):
    estimator = make_pipeline(SimpleImputer(strategy="median"), DummyRegressor())
    return expanding_window_backtest(
        frame, date_col="month", target_col="target",
        feature_cols=["signal"], estimator=estimator,
        baseline_col="baseline", min_train_periods=24,
        test_periods=3, step_periods=3,
    )


def test_expanding_windows_never_train_on_test_periods():
    predictions, summary = _run(_panel())
    assert summary["fold_count"] == 6
    assert len(predictions) == 18
    for fold in summary["folds"]:
        assert fold["train_end"] < fold["test_start"]
        assert fold["n_train"] >= 24
        assert fold["n_test"] == 3


def test_missing_predictors_are_imputed_inside_each_training_pipeline():
    frame = _panel()
    frame.loc[[2, 8, 25], "signal"] = np.nan
    predictions, summary = _run(frame)
    assert len(predictions) == 18
    assert np.isfinite(predictions["prediction"]).all()
    assert summary["fold_count"] == 6


def test_extreme_feature_shock_does_not_change_temporal_fold_boundaries():
    baseline = _panel()
    shocked = baseline.copy()
    shocked.loc[shocked.index >= 30, "signal"] += 1_000_000
    _, first = _run(baseline)
    _, second = _run(shocked)
    assert [(x["train_end"], x["test_start"], x["test_end"]) for x in first["folds"]] == [
        (x["train_end"], x["test_start"], x["test_end"]) for x in second["folds"]
    ]


def test_insufficient_history_fails_closed():
    with pytest.raises(ValueError, match="Insufficient distinct periods"):
        expanding_window_backtest(
            _panel().iloc[:25], date_col="month", target_col="target",
            feature_cols=["signal"], estimator=DummyRegressor(),
            baseline_col="baseline", min_train_periods=24, test_periods=3,
        )
