"""Leakage-safe expanding-window validation for monthly forecasting.

The evaluator accepts a pandas DataFrame with a chronological column and
compares a caller-provided estimator against a caller-provided baseline.
All preprocessing/model fitting must happen inside the estimator pipeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass(frozen=True)
class FoldMetrics:
    fold: int
    train_end: str
    test_start: str
    test_end: str
    n_train: int
    n_test: int
    model_mae: float
    baseline_mae: float
    model_rmse: float
    baseline_rmse: float


def expanding_window_backtest(
    frame: pd.DataFrame,
    *,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    estimator: Any,
    baseline_col: str,
    min_train_periods: int = 24,
    test_periods: int = 3,
    step_periods: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run expanding-window folds; no row from a test period enters training."""
    required = {date_col, target_col, baseline_col, *feature_cols}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if min_train_periods < 2 or test_periods < 1 or step_periods < 1:
        raise ValueError("Window sizes must be positive and min_train_periods >= 2")

    data = frame.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.dropna(subset=[date_col, target_col, baseline_col])
    data = data.sort_values(date_col, kind="stable").reset_index(drop=True)
    periods = np.array(sorted(data[date_col].drop_duplicates()))
    if len(periods) < min_train_periods + test_periods:
        raise ValueError("Insufficient distinct periods for requested temporal folds")

    rows: list[dict[str, Any]] = []
    fold_metrics: list[FoldMetrics] = []
    fold = 0
    train_end_idx = min_train_periods
    while train_end_idx + test_periods <= len(periods):
        train_periods = periods[:train_end_idx]
        test_periods_values = periods[train_end_idx : train_end_idx + test_periods]
        train = data[data[date_col].isin(train_periods)]
        test = data[data[date_col].isin(test_periods_values)]
        model = clone(estimator)
        model.fit(train[feature_cols], train[target_col])
        prediction = np.asarray(model.predict(test[feature_cols]), dtype=float)
        baseline = test[baseline_col].to_numpy(dtype=float)
        actual = test[target_col].to_numpy(dtype=float)
        model_mae = float(mean_absolute_error(actual, prediction))
        baseline_mae = float(mean_absolute_error(actual, baseline))
        model_rmse = float(mean_squared_error(actual, prediction) ** 0.5)
        baseline_rmse = float(mean_squared_error(actual, baseline) ** 0.5)
        fold += 1
        fold_metrics.append(FoldMetrics(
            fold=fold,
            train_end=str(pd.Timestamp(train[date_col].max()).date()),
            test_start=str(pd.Timestamp(test[date_col].min()).date()),
            test_end=str(pd.Timestamp(test[date_col].max()).date()),
            n_train=len(train),
            n_test=len(test),
            model_mae=model_mae,
            baseline_mae=baseline_mae,
            model_rmse=model_rmse,
            baseline_rmse=baseline_rmse,
        ))
        for idx, (_, row) in enumerate(test.iterrows()):
            rows.append({
                date_col: row[date_col],
                "actual": float(actual[idx]),
                "prediction": float(prediction[idx]),
                "baseline": float(baseline[idx]),
                "fold": fold,
            })
        train_end_idx += step_periods

    if not fold_metrics:
        raise ValueError("No complete temporal folds could be generated")
    result = pd.DataFrame(rows)
    summary = {
        "folds": [asdict(item) for item in fold_metrics],
        "fold_count": len(fold_metrics),
        "model_mae_mean": float(np.mean([m.model_mae for m in fold_metrics])),
        "baseline_mae_mean": float(np.mean([m.baseline_mae for m in fold_metrics])),
        "model_rmse_mean": float(np.mean([m.model_rmse for m in fold_metrics])),
        "baseline_rmse_mean": float(np.mean([m.baseline_rmse for m in fold_metrics])),
        "promotion_eligible": bool(all(m.model_mae < m.baseline_mae for m in fold_metrics)),
        "validation": "expanding_window",
    }
    return result, summary
