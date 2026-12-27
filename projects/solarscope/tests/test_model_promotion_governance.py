from __future__ import annotations

import json

import pandas as pd

from projects.solarscope.src import train


def test_single_holdout_never_promotes_or_overwrites_champion(tmp_path, monkeypatch):
    rows = []
    months = pd.date_range("2019-01-01", periods=60, freq="MS")
    for month_idx, month in enumerate(months):
        for project_idx in range(1, month_idx + 2):
            rows.append(
                {
                    "project_id": f"p-{project_idx}",
                    "reference_month": month.strftime("%Y-%m-%d"),
                    "municipality": "Joao Pessoa",
                    "state": "PB",
                    "capacity_kw": 5.0,
                }
            )
    source = tmp_path / "snapshots.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    champion = artifacts / "municipal_growth_model.joblib"
    champion.write_bytes(b"existing-approved-artifact")
    monkeypatch.setattr(train, "ART", artifacts)

    metrics = train.run(source)

    assert metrics["promotion_status"] == "not_promoted"
    assert metrics["holdout_comparison"] in {
        "ridge_below_baseline_mae",
        "baseline_equal_or_below_ridge_mae",
    }
    assert (artifacts / "candidate_ridge_model.joblib").exists()
    assert champion.read_bytes() == b"existing-approved-artifact"
    persisted = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    assert persisted["promotion_status"] == "not_promoted"
