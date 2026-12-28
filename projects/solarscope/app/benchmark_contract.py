"""Shared benchmark record contract and like-for-like comparison utilities."""
from __future__ import annotations

import datetime
import math
import re

_REQUIRED_FIELDS = {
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


def validate_benchmark_record(record: object) -> list[str]:
    """Return validation errors for a portable, reproducible benchmark record."""
    if not isinstance(record, dict):
        return ["record must be a dictionary"]

    missing = sorted(_REQUIRED_FIELDS - record.keys())
    if missing:
        return [f"missing required field: {field}" for field in missing]
    extra = sorted(record.keys() - _REQUIRED_FIELDS)
    errors = [f"unexpected field: {field}" for field in extra]

    if record["schema_version"] != "1.0":
        errors.append("schema_version must be '1.0'")
    for field in ("project", "benchmark_id"):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field} must be a non-empty string")

    created_at = record["created_at"]
    if not isinstance(created_at, str):
        errors.append("created_at must be an RFC-3339 date-time string")
    else:
        try:
            if not re.fullmatch(
                r"\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?(?:Z|[+-]\\d{2}:\\d{2})",
                created_at,
            ):
                raise ValueError
            parsed = datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                errors.append("created_at must include a timezone")
        except ValueError:
            errors.append("created_at must be a valid RFC-3339 date-time")

    dataset = record["dataset"]
    if not isinstance(dataset, dict):
        errors.append("dataset must be a dictionary")
    else:
        expected_dataset_fields = {"name", "version", "fingerprint"}
        for field in sorted(dataset.keys() - expected_dataset_fields):
            errors.append(f"unexpected dataset field: {field}")
        for field in sorted(expected_dataset_fields - dataset.keys()):
            errors.append(f"missing dataset field: {field}")
        for field in ("name", "version", "fingerprint"):
            value = dataset.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"dataset.{field} must be a non-empty string")
        fingerprint = dataset.get("fingerprint")
        if isinstance(fingerprint, str) and not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
            errors.append("dataset.fingerprint must be a 64-character SHA-256 hex digest")

    protocol = record["protocol"]
    if not isinstance(protocol, dict):
        errors.append("protocol must be a dictionary")
    else:
        expected_protocol_fields = {"validation_strategy", "random_seed"}
        for field in sorted(protocol.keys() - expected_protocol_fields):
            errors.append(f"unexpected protocol field: {field}")
        for field in sorted(expected_protocol_fields - protocol.keys()):
            errors.append(f"missing protocol field: {field}")
        strategy = protocol.get("validation_strategy")
        if not isinstance(strategy, str) or not strategy.strip():
            errors.append("protocol.validation_strategy must be a non-empty string")
        seed = protocol.get("random_seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            errors.append("protocol.random_seed must be an integer or null")

    metrics = record["metrics"]
    if not isinstance(metrics, dict) or not metrics:
        errors.append("metrics must be a non-empty dictionary")
        metrics = {}
    else:
        for name, value in metrics.items():
            if not isinstance(name, str) or not name.strip():
                errors.append("metric names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"metric {name!r} must be numeric")
            elif not math.isfinite(value):
                errors.append(f"metric {name!r} must be finite")

    metadata = record["metric_metadata"]
    if not isinstance(metadata, dict):
        errors.append("metric_metadata must be a dictionary")
    else:
        if set(metadata) != set(metrics):
            errors.append("metric_metadata keys must exactly match metrics")
        for name, item in metadata.items():
            if not isinstance(item, dict):
                errors.append(f"metadata for metric {name!r} must be a dictionary")
                continue
            expected_metadata_fields = {"unit", "direction"}
            for field in sorted(item.keys() - expected_metadata_fields):
                errors.append(f"unexpected metadata field for metric {name!r}: {field}")
            for field in sorted(expected_metadata_fields - item.keys()):
                errors.append(f"missing metadata field for metric {name!r}: {field}")
            unit = item.get("unit")
            direction = item.get("direction")
            if not isinstance(unit, str) or not unit.strip():
                errors.append(f"metric {name!r} requires a non-empty unit")
            if direction not in {"minimize", "maximize"}:
                errors.append(f"metric {name!r} direction must be minimize or maximize")

    limitations = record["limitations"]
    if (
        not isinstance(limitations, list)
        or not limitations
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        errors.append("limitations must be a non-empty list of non-empty strings")

    return errors


def compare_benchmark_records(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    metric: str,
) -> dict[str, object]:
    """Compare one metric only when dataset and evaluation protocol match."""
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        errors = validate_benchmark_record(record)
        if errors:
            raise ValueError(f"{label} benchmark record is invalid: {errors}")

    if metric not in baseline["metrics"] or metric not in candidate["metrics"]:
        raise ValueError(f"Metric {metric!r} must exist in both records")

    baseline_dataset = baseline["dataset"]
    candidate_dataset = candidate["dataset"]
    baseline_protocol = baseline["protocol"]
    candidate_protocol = candidate["protocol"]
    if baseline_dataset != candidate_dataset:
        raise ValueError("Dataset metadata must match exactly for comparison")
    for field in ("validation_strategy", "random_seed"):
        if baseline_protocol[field] != candidate_protocol[field]:
            raise ValueError(f"Protocol field {field!r} must match")
    baseline_meta = baseline["metric_metadata"][metric]
    candidate_meta = candidate["metric_metadata"][metric]
    if baseline_meta != candidate_meta:
        raise ValueError("Metric unit and optimization direction must match")

    baseline_value = float(baseline["metrics"][metric])
    candidate_value = float(candidate["metrics"][metric])
    difference = candidate_value - baseline_value
    direction = baseline_meta["direction"]
    if difference == 0:
        winner = "tie"
    elif (difference < 0 and direction == "minimize") or (
        difference > 0 and direction == "maximize"
    ):
        winner = "candidate"
    else:
        winner = "baseline"

    relative_change = (
        difference / abs(baseline_value) if baseline_value != 0 else None
    )
    return {
        "metric": metric,
        "unit": baseline_meta["unit"],
        "direction": direction,
        "baseline_value": baseline_value,
        "candidate_value": candidate_value,
        "absolute_difference": difference,
        "relative_change": relative_change,
        "winner": winner,
        "comparison_valid": True,
        "warning": (
            "A like-for-like metric comparison is descriptive; it does not "
            "establish statistical significance or practical importance."
        ),
    }

