import numpy as np
import pytest

from projects.solarscope.src.forecast_monitoring import page_hinkley


def test_page_hinkley_does_not_alarm_on_constant_sequence():
    result = page_hinkley(np.zeros(80), threshold=8, min_instances=15)
    assert result["alarm"] is False
    assert result["alarm_index"] is None


def test_page_hinkley_detects_sustained_upward_shift():
    values = np.r_[np.zeros(40), np.full(40, 2.0)]
    result = page_hinkley(values, delta=0.01, threshold=5, min_instances=15)
    assert result["alarm"] is True
    assert 40 <= result["alarm_index"] < 80


@pytest.mark.parametrize("values", [[1, np.nan], [[1, 2], [3, 4]], []])
def test_page_hinkley_rejects_invalid_or_insufficient_data(values):
    with pytest.raises(ValueError):
        page_hinkley(values)
