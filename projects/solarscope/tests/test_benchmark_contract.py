import copy

import pytest

from projects.solarscope.app.benchmark_contract import (
    compare_benchmark_records,
    validate_benchmark_record,
)


def _record(value=0.25):
    return {
        "schema_version": "1.0",
        "project": "example",
        "benchmark_id": "experiment-001",
        "created_at": "2026-12-28T12:00:00Z",
        "dataset": {
            "name": "synthetic",
            "version": "1",
            "fingerprint": "a" * 64,
        },
        "protocol": {"validation_strategy": "chronological_holdout", "random_seed": 42},
        "metrics": {"mae": value},
        "metric_metadata": {"mae": {"unit": "kWh", "direction": "minimize"}},
        "limitations": ["Synthetic data; not evidence of production performance."],
    }


def test_valid_record_passes_contract():
    assert validate_benchmark_record(_record()) == []


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: row.update({"created_at": "2026-12-28T12:00:00"}),
        lambda row: row["dataset"].update({"fingerprint": "not-a-hash"}),
        lambda row: row["protocol"].update({"random_seed": True}),
        lambda row: row["metrics"].update({"mae": float("nan")}),
        lambda row: row.update({"limitations": []}),
    ],
)
def test_invalid_record_is_rejected(mutation):
    record = _record()
    mutation(record)
    assert validate_benchmark_record(record)


def test_comparison_identifies_improvement_for_minimized_metric():
    result = compare_benchmark_records(_record(0.4), _record(0.3), metric="mae")
    assert result["winner"] == "candidate"
    assert result["absolute_difference"] == pytest.approx(-0.1)


def test_comparison_rejects_different_dataset_or_protocol():
    baseline = _record()
    candidate = copy.deepcopy(baseline)
    candidate["dataset"]["version"] = "2"
    with pytest.raises(ValueError, match="Dataset metadata"):
        compare_benchmark_records(baseline, candidate, metric="mae")

    candidate = copy.deepcopy(baseline)
    candidate["protocol"]["random_seed"] = 7
    with pytest.raises(ValueError, match="random_seed"):
        compare_benchmark_records(baseline, candidate, metric="mae")


def test_zero_baseline_has_no_relative_change_and_ties_are_reported():
    result = compare_benchmark_records(_record(0.0), _record(0.0), metric="mae")
    assert result["winner"] == "tie"
    assert result["relative_change"] is None
