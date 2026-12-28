import pytest

from projects.solarscope.app.paired_inference import paired_cluster_inference


def test_paired_inference_detects_candidate_improvement_for_minimized_metric():
    result = paired_cluster_inference(
        [5.0, 6.0, 7.0, 8.0],
        [4.0, 5.0, 6.0, 7.0],
        n_bootstrap=1000,
        seed=13,
    )
    assert result["mean_paired_improvement"] == 1.0
    assert result["bootstrap_interval"]["lower"] == 1.0
    assert result["bootstrap_interval"]["upper"] == 1.0
    assert result["permutation_test"]["p_value"] == 0.125
    assert result["permutation_test"]["method"] == "exact_cluster_sign_flip"


def test_paired_inference_respects_maximized_metric_direction():
    result = paired_cluster_inference(
        [0.5, 0.6, 0.7, 0.8],
        [0.6, 0.7, 0.8, 0.9],
        direction="maximize",
        n_bootstrap=1000,
    )
    assert result["mean_paired_improvement"] == pytest.approx(0.1)


def test_cluster_bootstrap_keeps_observations_in_same_cluster_together():
    result = paired_cluster_inference(
        [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        [4.0, 5.0, 6.0, 8.0, 9.0, 10.0],
        cluster_ids=["a", "a", "a", "b", "b", "b"],
        n_bootstrap=1000,
    )
    assert result["paired_observation_count"] == 6
    assert result["independent_cluster_count"] == 2
    assert result["mean_paired_improvement"] == pytest.approx(0.5)
    assert result["permutation_test"]["permutations"] == 4


def test_paired_inference_is_reproducible():
    args = {
        "reference": [1, 2, 3, 4, 5],
        "candidate": [1.1, 1.8, 2.7, 3.9, 4.2],
        "n_bootstrap": 1000,
        "n_permutations": 999,
        "seed": 17,
    }
    assert paired_cluster_inference(**args) == paired_cluster_inference(**args)


def test_paired_inference_rejects_unpaired_or_invalid_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_cluster_inference([1, 2], [1], n_bootstrap=1000)
    with pytest.raises(ValueError, match="independent clusters"):
        paired_cluster_inference(
            [1, 2], [0, 1], cluster_ids=["same", "same"], n_bootstrap=1000
        )
    with pytest.raises(ValueError, match="finite"):
        paired_cluster_inference([1, float("nan")], [0, 1], n_bootstrap=1000)
    with pytest.raises(ValueError, match="at least 1000"):
        paired_cluster_inference([1, 2], [0, 1], n_bootstrap=100)


def test_paired_inference_rejects_invalid_direction_and_cluster_lengths():
    with pytest.raises(ValueError, match="direction"):
        paired_cluster_inference([1, 2], [0, 1], direction="higher")
    with pytest.raises(ValueError, match="cluster_ids must match"):
        paired_cluster_inference(
            [1, 2], [0, 1], cluster_ids=["a"], n_bootstrap=1000
        )
