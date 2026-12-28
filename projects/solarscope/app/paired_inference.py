"""Paired cluster-aware bootstrap and randomization inference."""
from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from collections.abc import Sequence


def _validate_values(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    if not values:
        raise ValueError(f"{name} must not be empty")
    normalized = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name}[{index}] must be finite")
        normalized.append(numeric)
    return normalized


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def paired_cluster_inference(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    direction: str = "minimize",
    cluster_ids: Sequence[str] | None = None,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    n_permutations: int = 9999,
    seed: int = 42,
) -> dict[str, object]:
    """Estimate paired improvement with cluster bootstrap CI and sign-flip test.

    Pairing must represent the same evaluation unit under both systems.
    Positive differences always mean candidate improvement. If cluster_ids
    are supplied, clusters are the independent sampling/randomization units;
    observations are averaged within each cluster, and clusters receive equal
    weight. The inference assumes independent clusters and exchangeability of
    paired cluster differences under the null.
    """
    reference_values = _validate_values(reference, "reference")
    candidate_values = _validate_values(candidate, "candidate")
    if len(reference_values) != len(candidate_values):
        raise ValueError("reference and candidate must have equal lengths")
    if len(reference_values) < 2:
        raise ValueError("at least two paired observations are required")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be 'minimize' or 'maximize'")
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float)
    ):
        raise TypeError("confidence_level must be numeric")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int):
        raise TypeError("n_bootstrap must be an integer")
    if n_bootstrap < 1000:
        raise ValueError("n_bootstrap must be at least 1000")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, int):
        raise TypeError("n_permutations must be an integer")
    if n_permutations < 999:
        raise ValueError("n_permutations must be at least 999")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    if cluster_ids is None:
        normalized_clusters = [
            f"unit-{index}" for index in range(len(reference_values))
        ]
    else:
        if isinstance(cluster_ids, (str, bytes)) or not isinstance(
            cluster_ids, Sequence
        ):
            raise TypeError("cluster_ids must be a sequence of non-empty strings")
        if len(cluster_ids) != len(reference_values):
            raise ValueError("cluster_ids must match the paired observation count")
        if any(not isinstance(item, str) or not item.strip() for item in cluster_ids):
            raise ValueError("cluster_ids must contain non-empty strings")
        normalized_clusters = list(cluster_ids)

    paired_differences = [
        (ref - cand) if direction == "minimize" else (cand - ref)
        for ref, cand in zip(reference_values, candidate_values, strict=True)
    ]
    grouped: dict[str, list[float]] = defaultdict(list)
    for cluster, difference in zip(
        normalized_clusters, paired_differences, strict=True
    ):
        grouped[cluster].append(difference)
    cluster_means = [sum(values) / len(values) for _, values in sorted(grouped.items())]
    cluster_count = len(cluster_means)
    if cluster_count < 2:
        raise ValueError("at least two independent clusters are required")

    observed = sum(cluster_means) / cluster_count
    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sampled = [rng.choice(cluster_means) for _ in range(cluster_count)]
        bootstrap_means.append(sum(sampled) / cluster_count)

    alpha = (1.0 - float(confidence_level)) / 2.0
    lower = _percentile(bootstrap_means, alpha)
    upper = _percentile(bootstrap_means, 1.0 - alpha)

    absolute_observed = abs(observed)
    exceedances = 0
    if cluster_count <= 16:
        assignments = itertools.product((-1.0, 1.0), repeat=cluster_count)
        permutation_count = 2**cluster_count
        for signs in assignments:
            permuted = sum(
                value * sign for value, sign in zip(cluster_means, signs, strict=True)
            ) / cluster_count
            if abs(permuted) >= absolute_observed - 1e-15:
                exceedances += 1
        p_value = exceedances / permutation_count
        permutation_method = "exact_cluster_sign_flip"
    else:
        for _ in range(n_permutations):
            permuted = sum(
                value * rng.choice((-1.0, 1.0)) for value in cluster_means
            ) / cluster_count
            if abs(permuted) >= absolute_observed - 1e-15:
                exceedances += 1
        p_value = (exceedances + 1) / (n_permutations + 1)
        permutation_method = "monte_carlo_cluster_sign_flip"

    return {
        "paired_observation_count": len(paired_differences),
        "independent_cluster_count": cluster_count,
        "direction": direction,
        "estimand": "equal_weight_mean_of_cluster_mean_paired_improvements",
        "mean_paired_improvement": observed,
        "bootstrap_confidence_level": float(confidence_level),
        "bootstrap_interval": {
            "lower": lower,
            "upper": upper,
            "resamples": n_bootstrap,
            "method": "percentile_cluster_bootstrap",
        },
        "permutation_test": {
            "null_hypothesis": "mean paired cluster improvement equals zero",
            "alternative": "two-sided",
            "p_value": p_value,
            "method": permutation_method,
            "permutations": (
                permutation_count if cluster_count <= 16 else n_permutations
            ),
        },
        "seed": seed,
        "interpretation": (
            "Positive improvement favors the candidate. The interval and p-value "
            "depend on independent clusters and exchangeability under the null. "
            "Pairing must be preserved; this is not a causal estimate and does "
            "not correct selection bias or distribution shift."
        ),
    }
