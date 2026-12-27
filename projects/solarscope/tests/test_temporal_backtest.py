from __future__ import annotations

import pandas as pd

from projects.solarscope.src import temporal_backtest


def test_backtest_writes_predictions_and_metrics(tmp_path, monkeypatch):
    rows = []
    months = pd.date_range("2019-01-01", periods=60, freq="MS")
    for month_idx, month in enumerate(months):
        for project_idx in range(1, month_idx + 2):
            rows.append({
                "project_id": f"p-{project_idx}",
                "reference_month": month.strftime("%Y-%m-%d"),
                "municipality": "Joao Pessoa",
                "state": "PB",
                "capacity_kw": 5.0,
            })
    source = tmp_path / "snapshots.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    monkeypatch.setattr(temporal_backtest, "ARTIFACTS", tmp_path / "artifacts")

    report = temporal_backtest.run(
        source, min_train_periods=24, test_periods=3, step_periods=3
    )

    assert report["fold_count"] > 0
    assert report["validation"] == "expanding_window"
    assert (tmp_path / "artifacts" / "expanding_window_predictions.csv").exists()
    assert (tmp_path / "artifacts" / "expanding_window_metrics.json").exists()
