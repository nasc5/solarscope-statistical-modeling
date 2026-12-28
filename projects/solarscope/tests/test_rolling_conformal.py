import numpy as np
import pytest

from projects.solarscope.src.rolling_conformal import rolling_conformal_intervals


def test_intervals_use_only_prior_observations():
    actual = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    prediction = np.zeros(7)
    result = rolling_conformal_intervals(actual, prediction, calibration_window=3, alpha=0.25)
    assert result["interval_count"] == 4
    assert np.isnan(result["lower"][2])
    assert result["radius"][3] == pytest.approx(2.0)
    assert result["radius"][4] == pytest.approx(3.0)


def test_no_interval_when_finite_sample_rank_exceeds_window():
    result = rolling_conformal_intervals([1, 2, 3], [1, 2, 3], calibration_window=2, alpha=0.1)
    assert result["interval_count"] == 0
    assert result["empirical_coverage"] is None


@pytest.mark.parametrize("kwargs", [
    {"calibration_window": 1}, {"alpha": 1.0}
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        rolling_conformal_intervals([1, 2, 3], [1, 2, 3], **kwargs)
