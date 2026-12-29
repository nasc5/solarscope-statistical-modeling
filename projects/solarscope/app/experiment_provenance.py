"""Reproducible dataset fingerprints and validated benchmark manifests."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from projects.solarscope.app.benchmark_contract import validate_benchmark_record


def fingerprint_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file, streaming without loading it all."""
    source = Path(path)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not source.is_file():
        raise FileNotFoundError(f"dataset file does not exist: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_benchmark_record(
    *,
    project: str,
    benchmark_id: str,
    dataset_name: str,
    dataset_version: str,
    dataset_path: str | Path,
    validation_strategy: str,
    random_seed: int | None,
    metrics: dict[str, int | float],
    metric_metadata: dict[str, dict[str, str]],
    limitations: list[str],
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build and validate a portable record using the repository's v1.0 contract."""
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    record = {
        "schema_version": "1.0",
        "project": project,
        "benchmark_id": benchmark_id,
        "created_at": timestamp,
        "dataset": {
            "name": dataset_name,
            "version": dataset_version,
            "fingerprint": fingerprint_file(dataset_path),
        },
        "protocol": {
            "validation_strategy": validation_strategy,
            "random_seed": random_seed,
        },
        "metrics": metrics,
        "metric_metadata": metric_metadata,
        "limitations": limitations,
    }
    errors = validate_benchmark_record(record)
    if errors:
        raise ValueError(f"benchmark record violates v1.0 contract: {errors}")
    return record


def write_benchmark_record(
    record: dict[str, Any],
    destination: str | Path,
) -> Path:
    """Validate then atomically write a UTF-8 JSON benchmark record."""
    errors = validate_benchmark_record(record)
    if errors:
        raise ValueError(f"benchmark record violates v1.0 contract: {errors}")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise
    return target


def read_benchmark_record(source: str | Path) -> dict[str, Any]:
    """Read a JSON record and enforce the repository's v1.0 contract."""
    path = Path(source)
    with path.open("r", encoding="utf-8") as stream:
        record = json.load(stream)
    errors = validate_benchmark_record(record)
    if errors:
        raise ValueError(f"benchmark record violates v1.0 contract: {errors}")
    return record
