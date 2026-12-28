import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from projects.solarscope.src.model_comparison import (
    candidate_estimators,
    compare_estimators_expanding_window,
    residual_diagnostics,
)


def test_candidate_estimators_are_reproducible():
    assert set(candidate_estimators()) == {"random_forest", "extra_trees", "hist_gradient_boosting"}


def test_comparison_uses_same_chronological_folds():
    periods = pd.date_range("2020-01-01", periods=12, freq="MS")
    frame = pd.DataFrame({"month": np.repeat(periods, 2), "x": np.tile([0.0, 1.0], len(periods)), "y": np.repeat(np.arange(12, dtype=float), 2) + np.tile([0.0, 1.0], len(periods))})
    predictions, metrics = compare_estimators_expanding_window(
        frame, date_col="month", target_col="y", feature_cols=["x"],
        estimators={"linear": LinearRegression()}, min_train_periods=6, test_periods=2, step_periods=2,
    )
    assert metrics["fold"].tolist() == [1, 2, 3]
    assert metrics["test_start"].tolist() == ["2020-07-01", "2020-09-01", "2020-11-01"]
    assert predictions.groupby("fold")["month"].min().is_monotonic_increasing


def test_comparison_rejects_insufficient_periods():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5, freq="MS"), "y": range(5), "x": range(5)})
    with pytest.raises(ValueError, match="Insufficient"):
        compare_estimators_expanding_window(frame, date_col="date", target_col="y", feature_cols=["x"], estimators={"linear": LinearRegression()}, min_train_periods=4, test_periods=2)


def test_residual_diagnostics_reports_acf_and_ljung_box():
    actual = np.arange(30, dtype=float)
    result = residual_diagnostics(actual, actual + np.sin(np.arange(30)), max_lag=5)
    assert len(result["acf"]) == 6
    assert 0 <= result["ljung_box_p_value"] <= 1


def test_residual_diagnostics_rejects_short_input():
    with pytest.raises(ValueError):
        residual_diagnostics([1, 2], [1, 2])


def test_residual_stability_reports_each_fold_and_bias_interval():
    from projects.solarscope.src.model_comparison import residual_stability_by_fold

    predictions = pd.DataFrame({
        "fold": [1, 1, 1, 2, 2, 2],
        "actual": [10, 10, 10, 10, 10, 10],
        "prediction": [9, 10, 11, 12, 12, 12],
    })
    result = residual_stability_by_fold(predictions)
    assert result["fold"].tolist() == [1, 2]
    assert result["n"].tolist() == [3, 3]
    assert result.loc[0, "bias"] == pytest.approx(0.0)
    assert result.loc[1, "bias"] == pytest.approx(2.0)
    assert result.loc[1, "mae"] == pytest.approx(2.0)
    assert result.loc[1, "bias_ci_lower"] <= 2.0 <= result.loc[1, "bias_ci_upper"]


def test_residual_stability_single_observation_has_no_interval():
    from projects.solarscope.src.model_comparison import residual_stability_by_fold

    result = residual_stability_by_fold(pd.DataFrame({
        "fold": [1], "actual": [5], "prediction": [7],
    }))
    assert result.loc[0, "bias"] == pytest.approx(2.0)
    assert np.isnan(result.loc[0, "bias_ci_lower"])


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"fold": [1], "actual": [1], "prediction": [np.inf]}),
    pd.DataFrame({"fold": [None], "actual": [1], "prediction": [1]}),
    pd.DataFrame({"fold": [1], "actual": [1]}),
])
def test_residual_stability_rejects_invalid_input(frame):
    from projects.solarscope.src.model_comparison import residual_stability_by_fold

    with pytest.raises(ValueError):
        residual_stability_by_fold(frame)
