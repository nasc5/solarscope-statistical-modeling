from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED = {
    "project_id", "reference_month", "municipality", "state", "capacity_kw"
}
MIN_MONTHS_FOR_BACKTEST = 39  # 24 train + 12-month target + 3 test months


def _concentration(values: pd.Series) -> tuple[float, float]:
    positive = values[values > 0].astype(float)
    if positive.empty:
        return 0.0, 0.0
    shares = positive / positive.sum()
    hhi = float((shares**2).sum())
    n = len(shares)
    normalized = 1.0 if n == 1 else float((hhi - 1 / n) / (1 - 1 / n))
    return hhi, max(0.0, min(1.0, normalized))


def temporal_eligibility(reference_months: pd.Series | list) -> dict:
    dates = pd.to_datetime(pd.Series(reference_months), errors="coerce")
    months = sorted(dates.dropna().dt.to_period("M").astype(str).unique().tolist())
    eligible = len(months) >= MIN_MONTHS_FOR_BACKTEST
    return {
        "eligible": eligible,
        "months_available": len(months),
        "minimum_months_required": MIN_MONTHS_FOR_BACKTEST,
        "status": "eligible" if eligible else "insufficient_historical_snapshots",
        "reason": (
            "At least 39 distinct monthly snapshots are required for the "
            "configured 24-month initial training window, 12-month target "
            "and 3-month test window."
            if not eligible
            else "The minimum chronological history requirement is met; "
            "run the expanding-window backtest and inspect its fold diagnostics."
        ),
        "reference_months": months,
    }


def build_profile(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = frame.copy()
    input_rows = len(data)
    data["reference_month"] = (
        pd.to_datetime(data["reference_month"], errors="coerce")
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    data["capacity_kw"] = pd.to_numeric(data["capacity_kw"], errors="coerce")
    for column in ("project_id", "municipality", "state"):
        data[column] = data[column].astype("string").str.strip()

    invalid_mask = (
        data[["reference_month", "capacity_kw", "project_id", "municipality", "state"]]
        .isna()
        .any(axis=1)
        | data["capacity_kw"].lt(0)
        | data["project_id"].eq("")
        | data["municipality"].eq("")
        | data["state"].eq("")
    )
    invalid_rows = int(invalid_mask.sum())
    data = data.loc[~invalid_mask].copy()
    duplicate_rows = int(
        data.duplicated(["project_id", "reference_month"]).sum()
    )
    data = data.drop_duplicates(
        ["project_id", "reference_month"], keep="last"
    ).reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid observations remain after data-quality checks.")

    latest_month = data["reference_month"].max()
    latest = data.loc[data["reference_month"].eq(latest_month)].copy()

    municipality = (
        latest.groupby(["state", "municipality"], as_index=False)
        .agg(
            projects=("project_id", "nunique"),
            capacity_kw=("capacity_kw", "sum"),
        )
        .sort_values("capacity_kw", ascending=False)
        .reset_index(drop=True)
    )
    state = (
        latest.groupby("state", as_index=False)
        .agg(
            projects=("project_id", "nunique"),
            municipalities=("municipality", "nunique"),
            capacity_kw=("capacity_kw", "sum"),
        )
        .sort_values("capacity_kw", ascending=False)
        .reset_index(drop=True)
    )

    total_capacity = float(latest["capacity_kw"].sum())
    state_hhi, state_hhi_normalized = _concentration(state["capacity_kw"])
    municipality_hhi, municipality_hhi_normalized = _concentration(
        municipality["capacity_kw"]
    )
    months = sorted(data["reference_month"].dt.strftime("%Y-%m").unique().tolist())
    eligible = len(months) >= MIN_MONTHS_FOR_BACKTEST

    report = {
        "dataset": "ANEEL MMGD - real public observations",
        "input_rows": int(input_rows),
        "valid_rows": len(data),
        "invalid_rows_removed": invalid_rows,
        "duplicate_project_month_rows_removed": duplicate_rows,
        "profile_reference_month": latest_month.strftime("%Y-%m"),
        "latest_snapshot_rows": len(latest),
        "unique_projects": int(latest["project_id"].nunique()),
        "unique_projects_all_snapshots": int(data["project_id"].nunique()),
        "unique_states": int(latest["state"].nunique()),
        "unique_municipalities": int(municipality.shape[0]),
        "reference_months": months,
        "n_reference_months": len(months),
        "capacity_kw": {
            "total_latest_snapshot": total_capacity,
            "mean_per_project_latest_snapshot": float(latest["capacity_kw"].mean()),
            "median_per_project_latest_snapshot": float(latest["capacity_kw"].median()),
            "p25_per_project_latest_snapshot": float(latest["capacity_kw"].quantile(0.25)),
            "p75_per_project_latest_snapshot": float(latest["capacity_kw"].quantile(0.75)),
            "maximum_per_project_latest_snapshot": float(latest["capacity_kw"].max()),
        },
        "concentration": {
            "state_hhi": state_hhi,
            "state_hhi_normalized": state_hhi_normalized,
            "municipality_hhi": municipality_hhi,
            "municipality_hhi_normalized": municipality_hhi_normalized,
        },
        "temporal_backtest": {
            "eligible": eligible,
            "months_available": len(months),
            "minimum_months_required": MIN_MONTHS_FOR_BACKTEST,
            "status": "eligible" if eligible else "insufficient_historical_snapshots",
            "reason": (
                "At least 39 distinct monthly snapshots are required for the "
                "configured 24-month initial training window, 12-month target "
                "and 3-month test window."
                if not eligible
                else "The minimum chronological history requirement is met; "
                "run the expanding-window backtest and inspect its fold diagnostics."
            ),
        },
        "interpretation_limits": [
            "AnmPeriodoReferencia is the dataset reference/snapshot month, not the original connection date.",
            "Cross-sectional concentration measures are descriptive and do not establish causality.",
            "Temporal forecasting must not be evaluated until sufficient distinct monthly snapshots exist.",
        ],
    }
    return report, state, municipality


def run(
    input_path: str | Path,
    output_dir: str | Path,
    source_manifest: str | Path | None = None,
    history_input: str | Path | None = None,
) -> dict:
    frame = pd.read_csv(input_path)
    report, state, municipality = build_profile(frame)
    if source_manifest:
        manifest_path = Path(source_manifest)
        report["source_provenance"] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    if history_input:
        history = pd.read_csv(history_input, usecols=["reference_month"])
        report["temporal_backtest"] = temporal_eligibility(history["reference_month"])
        report["history_archive"] = {
            "path": str(history_input),
            "municipality_month_rows": int(len(history)),
            "distinct_reference_months": report["temporal_backtest"]["months_available"],
        }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "real_data_profile.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    state.to_csv(output / "real_data_state_summary.csv", index=False)
    municipality.to_csv(output / "real_data_municipality_summary.csv", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile real ANEEL MMGD data.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="projects/solarscope/artifacts")
    parser.add_argument("--source-manifest", default=None)
    parser.add_argument("--history-input", default=None)
    args = parser.parse_args()
    run(args.input, args.output_dir, args.source_manifest, args.history_input)
