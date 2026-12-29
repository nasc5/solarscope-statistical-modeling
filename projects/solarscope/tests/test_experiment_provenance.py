import hashlib
import json

import pytest

from projects.solarscope.app.experiment_provenance import (
    build_benchmark_record,
    fingerprint_file,
    read_benchmark_record,
    write_benchmark_record,
)


def _record(dataset_path):
    return build_benchmark_record(
        project="solarscope",
        benchmark_id="unit-test-001",
        dataset_name="synthetic-fixture",
        dataset_version="1",
        dataset_path=dataset_path,
        validation_strategy="expanding_window",
        random_seed=42,
        metrics={"mae": 0.25},
        metric_metadata={"mae": {"unit": "kWh", "direction": "minimize"}},
        limitations=["Synthetic fixture; not evidence of real-world performance."],
        created_at="2026-12-29T00:00:00+00:00",
    )


def test_fingerprint_matches_standard_sha256(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_bytes(b"period,value\n2026-01,1\n")
    assert fingerprint_file(dataset) == hashlib.sha256(dataset.read_bytes()).hexdigest()


def test_manifest_round_trip_preserves_contract_and_fingerprint(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_bytes(b"period,value\n2026-01,1\n")
    record = _record(dataset)
    destination = tmp_path / "artifacts" / "benchmark.json"
    assert write_benchmark_record(record, destination) == destination
    assert read_benchmark_record(destination) == record
    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved["dataset"]["fingerprint"] == fingerprint_file(dataset)


def test_manifest_rejects_invalid_metrics_before_writing(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("x\n1\n", encoding="utf-8")
    record = _record(dataset)
    record["metrics"]["mae"] = float("nan")
    destination = tmp_path / "benchmark.json"
    with pytest.raises(ValueError, match="violates v1.0 contract"):
        write_benchmark_record(record, destination)
    assert not destination.exists()


def test_fingerprint_rejects_missing_files_and_invalid_chunk_size(tmp_path):
    with pytest.raises(FileNotFoundError):
        fingerprint_file(tmp_path / "missing.csv")
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chunk_size"):
        fingerprint_file(dataset, chunk_size=0)


def test_builder_rejects_invalid_record_metadata(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="violates v1.0 contract"):
        build_benchmark_record(
            project="solarscope",
            benchmark_id="invalid",
            dataset_name="synthetic",
            dataset_version="1",
            dataset_path=dataset,
            validation_strategy="expanding_window",
            random_seed=True,
            metrics={"mae": 0.1},
            metric_metadata={"mae": {"unit": "kWh", "direction": "minimize"}},
            limitations=["test"],
        )
