import pytest

from projects.solarscope.app.regime_stability import (
    adverse_scenario_analysis,
    distribution_shift_diagnostics,
    subgroup_heterogeneity,
    temporal_block_bootstrap,
)


def test_temporal_block_bootstrap_is_reproducible_and_reports_block_length():
    args = {
        "reference": [5, 6, 7, 8, 9, 10],
        "candidate": [4, 5, 6, 7, 8, 9],
        "block_length": 2,
        "n_bootstrap": 1000,
        "seed": 11,
    }
    first = temporal_block_bootstrap(**args)
    assert first == temporal_block_bootstrap(**args)
    assert first["mean_paired_improvement"] == 1.0
    assert first["interval"]["lower"] == pytest.approx(1.0)
    assert first["interval"]["upper"] == pytest.approx(1.0)


def test_temporal_bootstrap_rejects_invalid_block_and_unpaired_data():
    with pytest.raises(ValueError, match="equal lengths"):
        temporal_block_bootstrap([1, 2], [0, 1, 2], block_length=2)
    with pytest.raises(ValueError, match="block_length"):
        temporal_block_bootstrap(
            [1, 2, 3], [0, 1, 2], block_length=1, n_bootstrap=1000
        )


def test_distribution_shift_detects_location_and_scale_changes():
    result = distribution_shift_diagnostics(
        [1, 2, 3, 4], [5, 6, 7, 8]
    )
    assert result["current_mean"] > result["baseline_mean"]
    assert result["standardized_mean_shift"] > 0
    assert result["empirical_ks_distance"] == pytest.approx(1.0)


def test_distribution_shift_handles_zero_baseline_variance():
    result = distribution_shift_diagnostics([2, 2, 2], [3, 4, 5])
    assert result["standardized_mean_shift"] == pytest.approx(2.82842712474619)
    assert result["variance_ratio_current_to_baseline"] is None


def test_subgroup_heterogeneity_flags_small_groups():
    result = subgroup_heterogeneity(
        {"urban": [1, 2, 3, 4, 5], "rural": [-1, 0]},
        minimum_group_size=5,
    )
    assert result["groups"]["urban"]["precision_warning"] is False
    assert result["groups"]["rural"]["precision_warning"] is True
    assert result["between_group_mean_range"]["spread"] > 0


def test_subgroup_heterogeneity_rejects_invalid_groups():
    with pytest.raises(ValueError, match="non-empty mapping"):
        subgroup_heterogeneity({})
    with pytest.raises(ValueError, match="at least two"):
        subgroup_heterogeneity({"only": [1]}, minimum_group_size=1)


def test_adverse_scenarios_apply_explicit_shocks():
    result = adverse_scenario_analysis(
        [1, 2, 3],
        {
            "mild": {"additive_shock": -0.5, "multiplier": 1.0},
            "severe": {"additive_shock": -4.0, "multiplier": 1.0},
        },
    )
    assert result["scenarios"]["mild"]["mean_improvement"] == pytest.approx(1.5)
    assert result["scenarios"]["severe"]["positive_improvement_share"] == 0.0


def test_adverse_scenarios_reject_non_finite_shocks():
    with pytest.raises(ValueError, match="must be finite"):
        adverse_scenario_analysis(
            [1, 2], {"bad": {"additive_shock": float("inf")}}
        )
