"""Leakage-safe rolling-origin benchmarks for univariate monthly series.

These statistical models are appropriate for a clearly defined aggregate
series, not for treating a sparse municipality panel as one time series.
Seasonal candidates are enabled only when the training history is long enough.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _validate_series(series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series with a chronological index")
    if len(series) < 12:
        raise ValueError("At least 12 observations are required")
    if not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError("Series index must be strictly chronological and unique")
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Series must contain only finite numeric observations")
    return values.astype(float)


def _forecast_naive(train: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(train[-1], horizon).astype(float)


def _forecast_seasonal_naive(
    train: np.ndarray, horizon: int, seasonal_periods: int
) -> np.ndarray:
    return np.resize(train[-seasonal_periods:], horizon).astype(float)


def _forecast_ets(train: np.ndarray, horizon: int) -> np.ndarray:
    fitted = ExponentialSmoothing(
        train, trend="add", damped_trend=True, initialization_method="estimated"
    ).fit(optimized=True)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _forecast_seasonal_ets(
    train: np.ndarray, horizon: int, seasonal_periods: int
) -> np.ndarray:
    fitted = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    ).fit(optimized=True)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _forecast_arima(train: np.ndarray, horizon: int) -> np.ndarray:
    fitted = ARIMA(
        train, order=(1, 1, 1), enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    return np.asarray(fitted.forecast(steps=horizon), dtype=float)


def _forecast_sarima(
    train: np.ndarray, horizon: int, seasonal_periods: int
) -> np.ndarray:
    fitted = ARIMA(
        train, order=(1, 1, 1),
        seasonal_order=(1, 1, 1, seasonal_periods),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit()
    return np.asarray(fitted.forecast(steps=horizon), dtype=float)


def compare_univariate_forecasters(
    series: pd.Series,
    *,
    initial_train_size: int,
    horizon: int = 3,
    step: int = 3,
    seasonal_periods: int | None = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare naive, ETS and ARIMA-family forecasts on rolling origins.

    Returns (predictions, fold_metrics, model_failures). A failed model fit is
    recorded explicitly and never silently treated as a valid forecast.
    Seasonal ETS requires two full cycles; SARIMA requires three. Seasonal
    naive requires one complete cycle.
    """
    data = _validate_series(series)
    if initial_train_size < 8 or initial_train_size >= len(data):
        raise ValueError("initial_train_size must be >= 8 and smaller than series length")
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be positive integers")
    if seasonal_periods is not None and seasonal_periods < 2:
        raise ValueError("seasonal_periods must be >= 2 or None")

    values = data.to_numpy(dtype=float)
    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    fold, cutoff = 0, initial_train_size

    while cutoff + horizon <= len(data):
        train = values[:cutoff]
        actual = values[cutoff:cutoff + horizon]
        dates = data.index[cutoff:cutoff + horizon]
        candidates: dict[str, Callable[[], np.ndarray]] = {
            "naive": lambda train=train: _forecast_naive(train, horizon),
            "ets_additive_damped": lambda train=train: _forecast_ets(train, horizon),
            "arima_111": lambda train=train: _forecast_arima(train, horizon),
        }
        if seasonal_periods is not None and len(train) >= seasonal_periods:
            candidates["seasonal_naive"] = (
                lambda train=train: _forecast_seasonal_naive(
                    train, horizon, seasonal_periods
                )
            )
        if seasonal_periods is not None and len(train) >= 2 * seasonal_periods:
            candidates["ets_additive_seasonal"] = (
                lambda train=train: _forecast_seasonal_ets(
                    train, horizon, seasonal_periods
                )
            )
        if seasonal_periods is not None and len(train) >= 3 * seasonal_periods:
            candidates["sarima_111_111"] = (
                lambda train=train: _forecast_sarima(
                    train, horizon, seasonal_periods
                )
            )

        for model_name, forecast_fn in candidates.items():
            try:
                forecast = np.asarray(forecast_fn(), dtype=float).reshape(-1)
                if forecast.size != horizon or not np.isfinite(forecast).all():
                    raise ValueError("Model returned a non-finite or incorrectly sized forecast")
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                failures.append({
                    "fold": fold + 1, "model": model_name,
                    "train_end": str(data.index[cutoff - 1]),
                    "error_type": type(exc).__name__, "error": str(exc)[:500],
                })
                continue

            metric_rows.append({
                "fold": fold + 1, "model": model_name,
                "train_size": int(cutoff), "horizon": int(horizon),
                "train_end": str(data.index[cutoff - 1]),
                "test_start": str(dates[0]), "test_end": str(dates[-1]),
                "mae": float(mean_absolute_error(actual, forecast)),
                "rmse": float(mean_squared_error(actual, forecast) ** 0.5),
                "bias": float(np.mean(forecast - actual)),
            })
            for date, observed, predicted in zip(dates, actual, forecast, strict=True):
                prediction_rows.append({
                    "date": date, "fold": fold + 1, "model": model_name,
                    "actual": float(observed), "forecast": float(predicted),
                })
        fold += 1
        cutoff += step

    if not metric_rows:
        raise RuntimeError("No statistical forecasting candidate produced valid predictions")
    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(metric_rows),
        pd.DataFrame(failures, columns=[
            "fold", "model", "train_end", "error_type", "error"
        ]),
    )
