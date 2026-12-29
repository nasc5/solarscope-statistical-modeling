import pytest

from projects.solarscope.app.robustness import (
    paired_bootstrap_intervals,
    paired_difference_sensitivity,
    paired_power_planning,
)


def test_bootstrap_intervals_are_reproducible_and_include_estimate():
    args = {
        "reference": [5, 7, 8, 9, 10, 12],
        "candidate": [4, 6, 7, 8, 8, 11],
        "n_bootstrap": 1000,
        "seed": 31,
    }
    first = paired_bootstrap_intervals(**args)
    assert first == paired_bootstrap_intervals(**args)
    assert first["percentile_interval"]["lower"] <= first["mean_paired_improvement"]
    assert first["percentile_interval"]["upper"] >= first["mean_paired_improvement"]
    assert "bca_interval" in first


def test_bootstrap_respects_maximize_direction():
    result = paired_bootstrap_intervals(
        [0.1, 0.2, 0.3], [0.2, 0.3, 0.4],
        direction="maximize", n_bootstrap=1000
    )
    assert result["mean_paired_improvement"] == pytest.approx(0.1)


def test_sensitivity_reports_robust_summaries():
    result = paired_difference_sensitivity(
        [1, 1, 1, 1, 100], [0, 0, 0, 0, 0], trim_fraction=0.2
    )
    assert result["mean_improvement"] == pytest.approx(20.8)
    assert result["median_improvement"] == 1.0
    assert result["trimmed_mean_improvement"] == 1.0
    assert result["leave_one_out_mean_range"]["lower"] == pytest.approx(1.0)


def test_sensitivity_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_difference_sensitivity([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="trim_fraction"):
        paired_difference_sensitivity([1, 2], [0, 1], trim_fraction=0.5)


def test_power_planning_returns_required_n_and_achieved_power():
    plan = paired_power_planning(0.5, target_power=0.8)
    assert plan["required_paired_units_approx"] > 2
    achieved = paired_power_planning(
        0.5, sample_size=plan["required_paired_units_approx"], target_power=0.8
    )
    assert achieved["target_met"] is True
    assert achieved["approximate_achieved_power"] >= 0.8


def test_power_planning_rejects_invalid_effect_and_n():
    with pytest.raises(ValueError, match="greater than zero"):
        paired_power_planning(0)
    with pytest.raises(ValueError, match="at least two"):
        paired_power_planning(0.5, sample_size=1)
