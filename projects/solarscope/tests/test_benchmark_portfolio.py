import copy

import pytest

from projects.solarscope.app.benchmark_contract import validate_benchmark_record
from projects.solarscope.app.benchmark_portfolio import compare_benchmark_portfolio


def _record(project, value, *, dataset_version="1", seed=42, direction="minimize"):
    return {
        "schema_version": "1.0",
        "project": project,
        "benchmark_id": f"{project}-benchmark-001",
        "created_at": "2026-12-28T12:00:00Z",
        "dataset": {
            "name": "shared-synthetic",
            "version": dataset_version,
            "fingerprint": "a" * 64,
        },
        "protocol": {
            "validation_strategy": "chronological_holdout",
            "random_seed": seed,
        },
        "metrics": {"score": value},
        "metric_metadata": {
            "score": {"unit": "unitless", "direction": direction}
        },
        "limitations": ["Synthetic fixture; not production evidence."],
    }


def test_portfolio_ranks_only_exactly_compatible_projects():
    records = [
        _record("SolarScope", 0.4),
        _record("GridFlow", 0.2),
        _record("RegulaDocs", 0.3),
        _record("EnergyAssist", 0.1, dataset_version="2"),
    ]
    result = compare_benchmark_portfolio(records, metric="score")
    assert result["comparable_group_count"] == 1
    assert result["incomparable_record_count"] == 1
    ranking = result["comparable_groups"][0]["ranking"]
    assert [item["project"] for item in ranking] == [
        "GridFlow", "RegulaDocs", "SolarScope"
    ]
    assert result["incomparable_records"][0]["project"] == "EnergyAssist"
    assert result["comparable_groups"][0]["statistical_significance_assessed"] is False


def test_portfolio_respects_maximize_direction_and_deterministic_ties():
    records = [
        _record("ProjectB", 0.8, direction="maximize"),
        _record("ProjectA", 0.8, direction="maximize"),
        _record("ProjectC", 0.5, direction="maximize"),
    ]
    result = compare_benchmark_portfolio(records, metric="score")
    ranking = result["comparable_groups"][0]["ranking"]
    assert [item["project"] for item in ranking] == [
        "ProjectA", "ProjectB", "ProjectC"
    ]
    assert [item["rank"] for item in ranking] == [1, 2, 3]


def test_portfolio_separates_different_protocols_and_fingerprints():
    first = _record("ProjectA", 0.2)
    second = _record("ProjectB", 0.3, seed=7)
    third = _record("ProjectC", 0.4)
    third["dataset"]["fingerprint"] = "b" * 64
    result = compare_benchmark_portfolio([first, second, third], metric="score")
    assert result["comparable_group_count"] == 0
    assert result["incomparable_record_count"] == 3


def test_portfolio_rejects_duplicate_projects_within_same_group():
    first = _record("ProjectA", 0.2)
    second = copy.deepcopy(first)
    second["benchmark_id"] = "another-run"
    with pytest.raises(ValueError, match="only one record per project"):
        compare_benchmark_portfolio([first, second], metric="score")


def test_portfolio_rejects_duplicate_record_ids_and_missing_metrics():
    first = _record("ProjectA", 0.2)
    with pytest.raises(ValueError, match="duplicate project/benchmark_id"):
        compare_benchmark_portfolio([first, copy.deepcopy(first)], metric="score")
    second = _record("ProjectB", 0.3)
    second["metrics"] = {"other": 1.0}
    second["metric_metadata"] = {
        "other": {"unit": "unitless", "direction": "minimize"}
    }
    with pytest.raises(ValueError, match="does not contain"):
        compare_benchmark_portfolio([first, second], metric="score")


@pytest.mark.parametrize("records,metric", [([], "score"), ([_record("A", 1)], "")])
def test_portfolio_rejects_empty_inputs(records, metric):
    with pytest.raises(ValueError):
        compare_benchmark_portfolio(records, metric=metric)


def test_portfolio_rejects_invalid_benchmark_record():
    invalid = _record("ProjectA", float("nan"))
    with pytest.raises(ValueError, match="invalid"):
        compare_benchmark_portfolio([invalid], metric="score")


def test_fixture_records_satisfy_shared_contract():
    assert validate_benchmark_record(_record("ProjectA", 0.2)) == []
