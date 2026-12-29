import numpy as np
import pytest

from projects.solarscope.src.forecast_inference import (
    diebold_mariano_test,
    moving_block_bootstrap_mean,
)


def test_diebold_mariano_detects_paired_candidate_improvement():
    actual = np.linspace(10.0, 30.0, 40)
    baseline = actual + 2.0 + np.sin(np.arange(40))
    candidate = actual + 0.5 + 0.1 * np.sin(np.arange(40))
    result = diebold_mariano_test(actual, baseline, candidate, horizon=3)
    assert result["mean_loss_difference_candidate_minus_baseline"] < 0
    assert result["p_value"] < 0.05
    assert result["hln_correction_applied"] is True
    assert result["hac_max_lag"] == 2


def test_diebold_mariano_supports_absolute_loss_and_alternatives():
    actual = np.arange(20, dtype=float)
    baseline = actual + 2 + np.sin(np.arange(20))
    candidate = actual + 0.5 + 0.1 * np.sin(np.arange(20))
    result = diebold_mariano_test(
        actual, baseline, candidate, power=1, alternative="less"
    )
    assert result["loss"] == "absolute_error"
    assert 0 <= result["p_value"] <= 1


def test_diebold_mariano_rejects_unpaired_and_invalid_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        diebold_mariano_test(range(10), range(9), range(10))
    with pytest.raises(ValueError, match="horizon"):
        diebold_mariano_test(range(10), range(10), range(10), horizon=10)
    with pytest.raises(ValueError, match="finite"):
        diebold_mariano_test([1, 2, 3, 4, 5, 6, 7, np.inf], range(8), range(8))


def test_moving_block_bootstrap_is_reproducible_and_order_aware():
    values = np.sin(np.arange(80) / 4)
    first = moving_block_bootstrap_mean(
        values, block_length=5, resamples=1000, seed=13
    )
    second = moving_block_bootstrap_mean(
        values, block_length=5, resamples=1000, seed=13
    )
    assert first == second
    assert first["ci_lower"] <= first["mean"] <= first["ci_upper"]
    assert first["method"].startswith("non_circular_moving_block")


def test_moving_block_bootstrap_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="block_length"):
        moving_block_bootstrap_mean(range(10), block_length=0)
    with pytest.raises(ValueError, match="at least 1000"):
        moving_block_bootstrap_mean(range(10), block_length=2, resamples=999)
