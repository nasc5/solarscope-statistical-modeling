"""Run leakage-safe expanding-window backtests for SolarScope.

Example:
python -m projects.solarscope.src.temporal_backtest --input data/aneel.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .features import build_monthly_panel, make_supervised
    from .temporal_validation import expanding_window_backtest
    from .train import FEATURES, load
except ImportError:
    from features import build_monthly_panel, make_supervised
    from temporal_validation import expanding_window_backtest
    from train import FEATURES, load

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

NUMERIC = [
    "month_num", "elapsed_months", "cumulative_connections",
    "stock_projects", "capacity_stock_kw", "growth_3m", "lag_1",
    "lag_3_mean", "lag_6_mean", "capacity_rolling_6",
]


def build_estimator() -> Pipeline:
    """Build the same preprocessing/model family used by the main training flow."""
    preprocessing = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["state", "municipality"]),
    ])
    return Pipeline([
        ("prep", preprocessing),
        ("model", Ridge(alpha=10.0)),
    ])


def run(
    input_path: str | Path,
    *,
    min_train_periods: int = 24,
    test_periods: int = 3,
    step_periods: int = 3,
) -> dict:
    raw = load(input_path)
    panel = build_monthly_panel(raw)
    data = make_supervised(panel)
    if data.empty:
        raise ValueError("Nenhuma observação supervisionada foi gerada.")

    # Baseline definido antes da validação: média móvel mensal recente anualizada.
    data = data.copy()
    data["baseline_lag3_annualized"] = (data["lag_3_mean"] * 12).clip(lower=0)

    predictions, summary = expanding_window_backtest(
        data,
        date_col="month",
        target_col="target_next_12m",
        feature_cols=FEATURES,
        estimator=build_estimator(),
        baseline_col="baseline_lag3_annualized",
        min_train_periods=min_train_periods,
        test_periods=test_periods,
        step_periods=step_periods,
    )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(ARTIFACTS / "expanding_window_predictions.csv", index=False)
    report = {
        **summary,
        "input_file": str(input_path),
        "min_train_periods": min_train_periods,
        "test_periods": test_periods,
        "step_periods": step_periods,
        "model": "Ridge(alpha=10.0)",
        "baseline": "max(0, lag_3_mean * 12)",
        "promotion_policy": (
            "eligible only when model MAE beats baseline MAE in every fold; "
            "this report does not promote or overwrite the champion model"
        ),
    }
    (ARTIFACTS / "expanding_window_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV de entrada ANEEL")
    parser.add_argument("--min-train-periods", type=int, default=24)
    parser.add_argument("--test-periods", type=int, default=3)
    parser.add_argument("--step-periods", type=int, default=3)
    args = parser.parse_args()
    run(
        args.input,
        min_train_periods=args.min_train_periods,
        test_periods=args.test_periods,
        step_periods=args.step_periods,
    )
