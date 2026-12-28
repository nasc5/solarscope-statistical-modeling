import copy
import json
from pathlib import Path
import json
from pathlib import Path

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


def test_python_validator_and_json_schema_share_strict_contract():
    schema_path = (
        Path(__file__).parents[1] / "schemas" / "benchmark_record.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["$id"] == "urn:energy-statistical-benchmark:benchmark-record:1.0"
    assert set(schema["required"]) == {
        "schema_version",
        "project",
        "benchmark_id",
        "created_at",
        "dataset",
        "protocol",
        "metrics",
        "metric_metadata",
        "limitations",
    }
    assert schema["additionalProperties"] is False
    assert schema["properties"]["dataset"]["additionalProperties"] is False
    assert schema["properties"]["protocol"]["additionalProperties"] is False


def test_python_validator_rejects_unknown_fields_at_every_level():
    record = _record()
    record["unexpected"] = "not portable"
    errors = validate_benchmark_record(record)
    assert any("unexpected field" in error for error in errors)

    record = _record()
    record["dataset"]["unexpected"] = "not portable"
    errors = validate_benchmark_record(record)
    assert any("unexpected dataset field" in error for error in errors)

    record = _record()
    record["protocol"]["unexpected"] = "not portable"
    errors = validate_benchmark_record(record)
    assert any("unexpected protocol field" in error for error in errors)

    record = _record()
    record["metric_metadata"]["mae"]["unexpected"] = "not portable"
    errors = validate_benchmark_record(record)
    assert any("unexpected metadata field" in error for error in errors)


def test_python_validator_requires_rfc3339_timestamp():
    record = _record()
    record["created_at"] = "2026-12-28 12:00:00+00:00"
    errors = validate_benchmark_record(record)
    assert any("RFC-3339" in error for error in errors)


def test_python_validator_and_json_schema_share_strict_contract():
    schema_path = Path(__file__).parents[1] / "schemas" / "benchmark_record.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["$id"] == "urn:energy-statistical-benchmark:benchmark-record:1.0"
    assert set(schema["required"]) == {
        "schema_version", "project", "benchmark_id", "created_at", "dataset",
        "protocol", "metrics", "metric_metadata", "limitations",
    }
    assert schema["additionalProperties"] is False
    assert schema["properties"]["dataset"]["additionalProperties"] is False
    assert schema["properties"]["protocol"]["additionalProperties"] is False


def test_python_validator_rejects_unknown_fields_at_every_level():
    record = _record()
    record["unexpected"] = "not portable"
    assert any("unexpected field" in error for error in validate_benchmark_record(record))
    record = _record()
    record["dataset"]["unexpected"] = "not portable"
    assert any("unexpected dataset field" in error for error in validate_benchmark_record(record))
    record = _record()
    record["protocol"]["unexpected"] = "not portable"
    assert any("unexpected protocol field" in error for error in validate_benchmark_record(record))
    record = _record()
    record["metric_metadata"]["mae"]["unexpected"] = "not portable"
    assert any("unexpected metadata field" in error for error in validate_benchmark_record(record))


def test_python_validator_requires_rfc3339_timestamp():
    record = _record()
    record["created_at"] = "2026-12-28 12:00:00+00:00"
    assert any("RFC-3339" in error for error in validate_benchmark_record(record))
