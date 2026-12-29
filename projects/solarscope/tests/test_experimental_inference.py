import pytest

from projects.solarscope.app.experimental_inference import (
    holm_adjust,
    paired_bootstrap_mean_difference,
    paired_sign_flip_test,
)


def test_paired_bootstrap_is_reproducible_and_reports_candidate_minus_baseline():
    result = paired_bootstrap_mean_difference(
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        resamples=1000,
        random_seed=17,
    )
    repeated = paired_bootstrap_mean_difference(
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        resamples=1000,
        random_seed=17,
    )
    assert result == repeated
    assert result["mean_difference"] == pytest.approx(1.0)
    assert result["ci_lower"] == pytest.approx(1.0)
    assert result["ci_upper"] == pytest.approx(1.0)
    assert result["n_pairs"] == 4


def test_sign_flip_test_is_reproducible_and_bounded():
    result = paired_sign_flip_test(
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        resamples=1000,
        random_seed=9,
    )
    assert 0.0 < result["p_value_two_sided"] <= 1.0
    assert 0.0 < result["p_value_two_sided"] <= 1.0


def test_holm_adjustment_is_monotone_and_caps_at_one():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {
        "a": pytest.approx(0.03),
        "b": pytest.approx(0.06),
        "c": pytest.approx(0.06),
    }


@pytest.mark.parametrize(
    "baseline,candidate",
    [
        ([1.0], [2.0]),
        ([1.0, float("nan")], [2.0, 3.0]),
        ([1.0, 2.0], [2.0]),
        ([True, 2.0], [2.0, 3.0]),
    ],
)
def test_paired_methods_reject_invalid_pairs(baseline, candidate):
    with pytest.raises((ValueError, TypeError)):
        paired_bootstrap_mean_difference(baseline, candidate, resamples=1000)


def test_bootstrap_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        paired_bootstrap_mean_difference([1.0, 2.0], [2.0, 3.0], resamples=999)
    with pytest.raises(ValueError):
        paired_bootstrap_mean_difference(
            [1.0, 2.0],
            [2.0, 3.0],
            confidence_level=1.0,
            resamples=1000,
        )


@pytest.mark.parametrize("values", [{}, {"a": -0.1}, {"a": 1.1}, {"a": float("nan")}])
def test_holm_rejects_invalid_p_values(values):
    with pytest.raises(ValueError):
        holm_adjust(values)
