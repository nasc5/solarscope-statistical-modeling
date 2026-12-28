"""Multi-model temporal comparison and residual diagnostics.

All estimators are cloned and fitted independently inside each chronological
fold. This module reports evidence; it never promotes a model.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


def candidate_estimators(random_state: int = 42) -> dict[str, Any]:
    """Return reproducible tree-based candidates; caller supplies preprocessing."""
    return {
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=1),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, l2_regularization=1.0, random_state=random_state),
    }


def compare_estimators_expanding_window(
    frame: pd.DataFrame, *, date_col: str, target_col: str,
    feature_cols: list[str], estimators: dict[str, Any],
    min_train_periods: int = 24, test_periods: int = 3, step_periods: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare estimators on identical chronological folds and observations."""
    required = {date_col, target_col, *feature_cols}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not estimators:
        raise ValueError("At least one estimator is required")
    if min_train_periods < 2 or test_periods < 1 or step_periods < 1:
        raise ValueError("Invalid temporal window sizes")
    data = frame.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")
    data = data.dropna(subset=[date_col, target_col]).sort_values(date_col, kind="stable")
    periods = np.array(sorted(data[date_col].unique()))
    if len(periods) < min_train_periods + test_periods:
        raise ValueError("Insufficient distinct periods for requested folds")
    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    fold, start = 0, min_train_periods
    while start + test_periods <= len(periods):
        train = data[data[date_col].isin(periods[:start])]
        test = data[data[date_col].isin(periods[start:start + test_periods])]
        y = test[target_col].to_numpy(dtype=float)
        for name, estimator in estimators.items():
            model = clone(estimator)
            model.fit(train[feature_cols], train[target_col])
            pred = np.asarray(model.predict(test[feature_cols]), dtype=float).reshape(-1)
            if pred.size != y.size or not np.isfinite(pred).all():
                raise ValueError(f"Estimator {name!r} returned invalid predictions")
            metrics.append({
                "model": name, "fold": fold + 1,
                "train_end": str(train[date_col].max().date()),
                "test_start": str(test[date_col].min().date()),
                "test_end": str(test[date_col].max().date()),
                "n_train": len(train), "n_test": len(test),
                "mae": float(mean_absolute_error(y, pred)),
                "rmse": float(mean_squared_error(y, pred) ** 0.5),
                "bias": float(np.mean(pred - y)),
            })
            for row_idx, (_, row) in enumerate(test.iterrows()):
                predictions.append({
                    date_col: row[date_col], "fold": fold + 1, "model": name,
                    "actual": float(y[row_idx]), "prediction": float(pred[row_idx]),
                })
        fold += 1
        start += step_periods
    return pd.DataFrame(predictions), pd.DataFrame(metrics)


def residual_diagnostics(actual: Any, predicted: Any, *, max_lag: int = 12) -> dict[str, Any]:
    """Report residual bias, RMSE, ACF and Ljung-Box Q statistic."""
    y = np.asarray(actual, dtype=float).reshape(-1)
    p = np.asarray(predicted, dtype=float).reshape(-1)
    if y.size != p.size or y.size < 8 or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Need equal-length finite arrays with at least eight observations")
    if max_lag < 1 or max_lag >= y.size:
        raise ValueError("max_lag must be between 1 and n-1")
    residual = y - p
    centered = residual - residual.mean()
    denom = float(centered @ centered)
    acf = [1.0] + ([0.0] * max_lag if denom <= np.finfo(float).eps else [
        float(centered[lag:] @ centered[:-lag] / denom) for lag in range(1, max_lag + 1)
    ])
    n = y.size
    q_stat = float(n * (n + 2) * sum(acf[lag] ** 2 / (n - lag) for lag in range(1, max_lag + 1)))
    from scipy.stats import chi2
    p_value = float(chi2.sf(q_stat, df=max_lag))
    return {
        "n": int(n), "mean_residual": float(residual.mean()),
        "rmse": float(np.sqrt(np.mean(residual ** 2))), "acf": acf,
        "ljung_box_q": q_stat, "ljung_box_df": max_lag,
        "ljung_box_p_value": p_value,
        "interpretation": "Residual autocorrelation signal detected" if p_value < 0.05 else "No strong residual autocorrelation signal at selected lags",
    }


def residual_stability_by_fold(
    predictions: pd.DataFrame, *, fold_col: str = "fold",
    actual_col: str = "actual", prediction_col: str = "prediction",
) -> pd.DataFrame:
    """Summarize forecast-error stability separately for each temporal fold.

    Bias is prediction minus actual. The confidence interval is a descriptive
    t interval for the within-fold mean error; serial dependence and clustered
    observations can invalidate its nominal coverage, so it is not a formal
    time-series inference procedure.
    """
    required = {fold_col, actual_col, prediction_col}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    data = predictions.loc[:, [fold_col, actual_col, prediction_col]].copy()
    if data.empty or data[fold_col].isna().any():
        raise ValueError("Predictions must contain non-empty, non-missing folds")
    data[actual_col] = pd.to_numeric(data[actual_col], errors="coerce")
    data[prediction_col] = pd.to_numeric(data[prediction_col], errors="coerce")
    values = data[[actual_col, prediction_col]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Actual and prediction values must be finite numeric values")
    from scipy.stats import t

    rows: list[dict[str, Any]] = []
    for fold, group in data.groupby(fold_col, sort=True, dropna=False):
        errors = (
            group[prediction_col].to_numpy(dtype=float)
            - group[actual_col].to_numpy(dtype=float)
        )
        n = int(errors.size)
        bias = float(errors.mean())
        if n >= 2:
            standard_error = float(errors.std(ddof=1) / np.sqrt(n))
            critical = float(t.ppf(0.975, df=n - 1))
            lower, upper = bias - critical * standard_error, bias + critical * standard_error
        else:
            standard_error, lower, upper = float("nan"), float("nan"), float("nan")
        rows.append({
            "fold": fold,
            "n": n,
            "bias": bias,
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "residual_std": float(np.std(errors, ddof=1)) if n >= 2 else float("nan"),
            "bias_se": standard_error,
            "bias_ci_lower": float(lower),
            "bias_ci_upper": float(upper),
        })
    return pd.DataFrame(rows)
