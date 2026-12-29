import numpy as np
import pytest

from projects.solarscope.src.advanced_evaluation import (
    conformal_prediction_interval,
    diebold_mariano_test,
    paired_block_bootstrap_mae,
)


def test_diebold_mariano_detects_clear_loss_difference():
    actual = np.arange(40, dtype=float)
    index = np.arange(40)
    better = actual + 0.1 + 0.05 * (index % 3)
    worse = actual + 1.5 + 0.5 * (index % 4)
    result = diebold_mariano_test(actual, better, worse, loss="absolute")
    assert result["mean_loss_difference"] < 0
    assert result["p_value_two_sided"] is not None
    assert result["p_value_two_sided"] < 0.05
    assert "lower average loss" in result["interpretation"]


def test_diebold_mariano_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="equal length"):
        diebold_mariano_test([1, 2], [1, 2], [1])


def test_block_bootstrap_is_reproducible_and_paired():
    actual = np.sin(np.arange(60) / 4)
    a = actual + 0.1
    b = actual + 0.8
    first = paired_block_bootstrap_mae(actual, a, b, block_length=4, n_resamples=300)
    second = paired_block_bootstrap_mae(actual, a, b, block_length=4, n_resamples=300)
    assert first == second
    assert first["confidence_interval"][1] < 0


def test_conformal_interval_uses_finite_sample_order_statistic():
    result = conformal_prediction_interval(
        [1, 2, 3, 4, 5], [1, 2, 3, 4, 7], [10, 20], alpha=0.2
    )
    assert result["interval_radius"] == 2
    assert result["lower"] == [8.0, 18.0]
    assert result["upper"] == [12.0, 22.0]


def test_conformal_uses_infinite_radius_when_finite_sample_rank_is_unavailable():
    result = conformal_prediction_interval([1], [1], [5], alpha=0.1)
    assert result["quantile_rank"] == 2
    assert result["interval_radius"] == float("inf")
    assert result["lower"] == [float("-inf")]
    assert result["upper"] == [float("inf")]
    assert not result["finite_sample_quantile_available"]


def test_diebold_mariano_does_not_claim_significance_with_zero_variance():
    result = diebold_mariano_test([1, 2, 3], [2, 3, 4], [1, 2, 3])
    assert result["statistic"] is None
    assert result["p_value_two_sided"] is None
    assert "undefined" in result["interpretation"]


def test_conformal_rejects_invalid_alpha():
    with pytest.raises(ValueError, match="alpha"):
        conformal_prediction_interval([1], [1], [2], alpha=1.0)

def test_diebold_mariano_rejects_boolean_horizon_and_hac_lags():
    with pytest.raises(ValueError, match="horizon"):
        diebold_mariano_test([1, 2, 3], [1, 2, 3], [2, 3, 4], horizon=True)
    with pytest.raises(ValueError, match="hac_lags"):
        diebold_mariano_test([1, 2, 3], [1, 2, 3], [2, 3, 4], hac_lags=True)


def test_conformal_rejects_non_finite_alpha():
    with pytest.raises(ValueError, match="alpha"):
        conformal_prediction_interval([1], [1], [2], alpha=float("nan"))
