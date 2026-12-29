"""Methodologically guarded portfolio comparison for benchmark records."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from .benchmark_contract import validate_benchmark_record


def _compatibility_key(record: dict[str, Any], metric: str) -> tuple[Any, ...]:
    metadata = record["metric_metadata"][metric]
    dataset = record["dataset"]
    protocol = record["protocol"]
    return (
        dataset["name"],
        dataset["version"],
        dataset["fingerprint"].lower(),
        protocol["validation_strategy"],
        protocol["random_seed"],
        metadata["unit"],
        metadata["direction"],
    )


def compare_benchmark_portfolio(
    records: list[dict[str, Any]], *, metric: str
) -> dict[str, Any]:
    """Rank records only inside exact dataset/protocol/metric compatibility groups.

    This function is descriptive. It deliberately refuses to combine results
    from different data fingerprints, dataset versions, validation strategies,
    seeds, metric units or optimization directions. It does not calculate
    statistical significance or infer causal superiority.
    """
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty string")

    seen_ids: set[tuple[str, str]] = set()
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        errors = validate_benchmark_record(record)
        if errors:
            raise ValueError(f"record at index {index} is invalid: {errors}")
        project = record["project"]
        benchmark_id = record["benchmark_id"]
        identity = (project, benchmark_id)
        if identity in seen_ids:
            raise ValueError(f"duplicate project/benchmark_id pair: {identity}")
        seen_ids.add(identity)
        if metric not in record["metrics"]:
            raise ValueError(
                f"record {benchmark_id!r} from {project!r} does not contain {metric!r}"
            )
        grouped[_compatibility_key(record, metric)].append(record)

    comparable_groups = []
    incomparable_records = []
    for key, group_records in grouped.items():
        projects = [record["project"] for record in group_records]
        if len(set(projects)) != len(projects):
            raise ValueError(
                "each compatibility group may contain only one record per project"
            )
        if len(group_records) < 2:
            record = group_records[0]
            incomparable_records.append({
                "project": record["project"],
                "benchmark_id": record["benchmark_id"],
                "reason": "no second project has an identical compatibility signature",
            })
            continue

        direction = key[-1]
        ordered = sorted(
            group_records,
            key=lambda record: (
                float(record["metrics"][metric])
                if direction == "minimize"
                else -float(record["metrics"][metric]),
                record["project"],
                record["benchmark_id"],
            ),
        )
        signature = {
            "dataset_name": key[0],
            "dataset_version": key[1],
            "dataset_fingerprint": key[2],
            "validation_strategy": key[3],
            "random_seed": key[4],
            "metric": metric,
            "unit": key[5],
            "direction": direction,
        }
        group_id = hashlib.sha256(
            json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        comparable_groups.append({
            "group_id": group_id,
            "compatibility": signature,
            "ranking": [
                {
                    "rank": rank,
                    "project": record["project"],
                    "benchmark_id": record["benchmark_id"],
                    "value": float(record["metrics"][metric]),
                }
                for rank, record in enumerate(ordered, start=1)
            ],
            "comparison_type": "descriptive_like_for_like",
            "statistical_significance_assessed": False,
        })

    comparable_groups.sort(key=lambda group: group["group_id"])
    incomparable_records.sort(
        key=lambda record: (record["project"], record["benchmark_id"])
    )
    return {
        "schema_version": "1.0",
        "metric": metric,
        "input_record_count": len(records),
        "comparable_group_count": len(comparable_groups),
        "incomparable_record_count": len(incomparable_records),
        "comparable_groups": comparable_groups,
        "incomparable_records": incomparable_records,
        "interpretation": (
            "Rankings are descriptive and valid only within each exact "
            "compatibility group. They do not establish statistical significance, "
            "practical importance, causal effects or general superiority across "
            "different datasets and evaluation protocols."
        ),
    }
