import math

import pytest

from projects.solarscope.app.statistical_decisions import (
    adjust_pvalues,
    bootstrap_rank_stability,
    paired_effect_size,
)


def test_holm_adjustment_matches_known_values_and_preserves_names():
    result = adjust_pvalues(
        {"h1": 0.01, "h2": 0.04, "h3": 0.03}, method="holm"
    )
    assert result["adjusted_p_values"] == {
        "h1": pytest.approx(0.03),
        "h2": pytest.approx(0.06),
        "h3": pytest.approx(0.06),
    }


def test_benjamini_hochberg_is_monotone_in_sorted_p_values():
    result = adjust_pvalues(
        {"a": 0.01, "b": 0.04, "c": 0.03}, method="benjamini-hochberg"
    )
    adjusted = result["adjusted_p_values"]
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.045)
    assert adjusted["b"] == pytest.approx(0.045)


def test_pvalue_adjustment_rejects_invalid_values_and_method():
    with pytest.raises(ValueError, match="between zero and one"):
        adjust_pvalues({"bad": 1.2})
    with pytest.raises(ValueError, match="method"):
        adjust_pvalues({"h1": 0.01}, method="bonferroni")


def test_paired_effect_size_reports_direction_and_hedges_correction():
    result = paired_effect_size([5, 6, 7, 8], [4, 5, 6, 7])
    assert result["mean_paired_improvement"] == 1.0
    assert result["cohen_dz"] == math.inf
    assert result["status"] == "zero_variance_differences"


def test_paired_effect_size_handles_nonconstant_differences():
    result = paired_effect_size([5, 6, 8, 9], [4, 5, 6, 8])
    assert result["cohen_dz"] > 0
    assert result["hedges_gz"] < result["cohen_dz"]
    assert result["status"] == "estimated"


def test_paired_effect_size_rejects_bad_pairs():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_effect_size([1, 2], [1])
    with pytest.raises(ValueError, match="finite"):
        paired_effect_size([1, float("nan")], [0, 1])


def test_rank_stability_is_reproducible_and_respects_direction():
    scores = {
        "A": [1, 2, 3, 4],
        "B": [2, 3, 4, 5],
        "C": [4, 3, 2, 1],
    }
    first = bootstrap_rank_stability(scores, n_bootstrap=1000, seed=7)
    second = bootstrap_rank_stability(scores, n_bootstrap=1000, seed=7)
    assert first == second
    assert first["candidates"]["A"]["top_rank_probability"] == 1.0
    maximized = bootstrap_rank_stability(
        scores, direction="maximize", n_bootstrap=1000
    )
    assert maximized["candidates"]["C"]["top_rank_probability"] == 1.0


def test_rank_stability_rejects_unpaired_or_invalid_scores():
    with pytest.raises(ValueError, match="same paired"):
        bootstrap_rank_stability({"A": [1, 2], "B": [1, 2, 3]})
    with pytest.raises(ValueError, match="finite"):
        bootstrap_rank_stability({"A": [1, float("nan")], "B": [2, 3]})
