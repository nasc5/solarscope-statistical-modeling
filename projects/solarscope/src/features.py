from __future__ import annotations

import pandas as pd


def build_monthly_panel(df: pd.DataFrame) -> pd.DataFrame:
    aggregate_schema = {
        "reference_month",
        "municipality",
        "state",
        "stock_projects",
        "capacity_stock_kw",
    }
    if aggregate_schema.issubset(df.columns):
        x = df.copy()
        x["month"] = (
            pd.to_datetime(x.reference_month, errors="coerce")
            .dt.to_period("M")
            .dt.to_timestamp()
        )
        x["stock_projects"] = pd.to_numeric(x.stock_projects, errors="coerce")
        x["capacity_stock_kw"] = pd.to_numeric(
            x.capacity_stock_kw, errors="coerce"
        )
        x = x.dropna(
            subset=[
                "month",
                "municipality",
                "state",
                "stock_projects",
                "capacity_stock_kw",
            ]
        )
        snap = (
            x.groupby(["state", "municipality", "month"], as_index=False)
            .agg(
                stock_projects=("stock_projects", "last"),
                capacity_stock_kw=("capacity_stock_kw", "last"),
            )
        )
    else:
        required = {
            "reference_month",
            "municipality",
            "state",
            "capacity_kw",
            "project_id",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Campos ausentes: {sorted(missing)}")
        x = df.copy()
        x["month"] = (
            pd.to_datetime(x.reference_month, errors="coerce")
            .dt.to_period("M")
            .dt.to_timestamp()
        )
        x = x.dropna(subset=["month", "municipality", "state", "project_id"])
        snap = (
            x.groupby(["state", "municipality", "month"])
            .agg(
                stock_projects=("project_id", "nunique"),
                capacity_stock_kw=("capacity_kw", "sum"),
            )
            .reset_index()
        )

    full = []
    for (state, mun), group in snap.groupby(["state", "municipality"]):
        group = group.set_index("month").sort_index()
        index = pd.date_range(group.index.min(), group.index.max(), freq="MS")
        group = group.reindex(index)
        group.index.name = "month"
        group["snapshot_missing"] = group.stock_projects.isna()
        group[["stock_projects", "capacity_stock_kw"]] = (
            group[["stock_projects", "capacity_stock_kw"]].ffill().fillna(0)
        )
        group["state"] = state
        group["municipality"] = mun
        full.append(group.reset_index())

    out = pd.concat(full, ignore_index=True) if full else pd.DataFrame()
    if out.empty:
        return out

    out = out.sort_values(["state", "municipality", "month"])
    group = out.groupby(["state", "municipality"], group_keys=False)
    out["new_connections"] = (
        group.stock_projects.diff().fillna(out.stock_projects).clip(lower=0)
    )
    out["new_capacity_kw"] = (
        group.capacity_stock_kw.diff().fillna(out.capacity_stock_kw).clip(lower=0)
    )
    out["lag_1"] = group.new_connections.shift(1).fillna(0)
    out["lag_3_mean"] = group.new_connections.transform(
        lambda series: series.shift(1).rolling(3, min_periods=1).mean()
    ).fillna(0)
    out["lag_6_mean"] = group.new_connections.transform(
        lambda series: series.shift(1).rolling(6, min_periods=1).mean()
    ).fillna(0)
    out["capacity_rolling_6"] = group.new_capacity_kw.transform(
        lambda series: series.shift(1).rolling(6, min_periods=1).sum()
    ).fillna(0)
    out["month_num"] = out.month.dt.month
    out["elapsed_months"] = group.cumcount()
    out["cumulative_connections"] = group.new_connections.cumsum()
    out["growth_3m"] = group.new_connections.transform(
        lambda series: series.shift(1).rolling(3, min_periods=1).sum()
    ).fillna(0)
    return out


def make_supervised(panel: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    x = panel.copy()
    group = x.groupby(["state", "municipality"], group_keys=False)
    x["target_next_12m"] = group.new_connections.transform(
        lambda series: series.shift(-1)
        .rolling(horizon, min_periods=horizon)
        .sum()
        .shift(-(horizon - 1))
    )
    return x.dropna(subset=["target_next_12m"]).copy()
