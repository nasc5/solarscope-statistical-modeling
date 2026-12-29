import pandas as pd
import pytest

from projects.solarscope.src.empirical_profile import (
    MIN_MONTHS_FOR_BACKTEST,
    build_profile,
    temporal_eligibility,
)


def sample_data():
    return pd.DataFrame(
        {
            "project_id": ["a", "b", "c", "d"],
            "reference_month": [
                "2025-01-01", "2025-01-01", "2025-02-01", "2025-02-01"
            ],
            "municipality": ["Joao Pessoa", "Campina Grande", "Joao Pessoa", "Patos"],
            "state": ["PB", "PB", "PB", "PB"],
            "capacity_kw": [10.0, 20.0, 15.0, 5.0],
        }
    )


def test_profile_calculates_real_data_descriptive_metrics():
    report, state, municipality = build_profile(sample_data())

    assert report["valid_rows"] == 4
    assert report["unique_projects"] == 2
    assert report["unique_projects_all_snapshots"] == 4
    assert report["n_reference_months"] == 2
    assert report["capacity_kw"]["total_latest_snapshot"] == 20.0
    assert report["profile_reference_month"] == "2025-02"
    assert state.iloc[0]["state"] == "PB"
    assert municipality.iloc[0]["municipality"] == "Joao Pessoa"
    assert report["temporal_backtest"]["status"] == "insufficient_historical_snapshots"


def test_profile_removes_duplicate_project_month_records():
    frame = sample_data()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    report, _, _ = build_profile(frame)

    assert report["duplicate_project_month_rows_removed"] == 1
    assert report["valid_rows"] == 4


def test_profile_requires_complete_core_schema():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_profile(pd.DataFrame({"project_id": ["a"]}))


def test_backtest_history_requirement_is_explicit():
    report, _, _ = build_profile(sample_data())

    assert report["temporal_backtest"]["minimum_months_required"] == MIN_MONTHS_FOR_BACKTEST
    assert report["temporal_backtest"]["months_available"] == 2


def test_temporal_eligibility_uses_distinct_archived_months():
    months = pd.date_range("2024-01-01", periods=MIN_MONTHS_FOR_BACKTEST, freq="MS")
    result = temporal_eligibility(months)

    assert result["eligible"] is True
    assert result["months_available"] == MIN_MONTHS_FOR_BACKTEST


def test_temporal_eligibility_rejects_repeated_snapshots_from_same_month():
    result = temporal_eligibility(["2026-12-01", "2026-12-15", "2026-12-29"])

    assert result["eligible"] is False
    assert result["months_available"] == 1
