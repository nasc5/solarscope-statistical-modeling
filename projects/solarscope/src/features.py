from __future__ import annotations

import pandas as pd


def build_monthly_panel(df:pd.DataFrame)->pd.DataFrame:
    required={'reference_month','municipality','state','capacity_kw','project_id'}
    missing=required-set(df.columns)
    if missing: raise ValueError(f'Campos ausentes: {sorted(missing)}')
    x=df.copy(); x['month']=pd.to_datetime(x.reference_month,errors='coerce').dt.to_period('M').dt.to_timestamp()
    x=x.dropna(subset=['month','municipality','state','project_id'])
    snap=(x.groupby(['state','municipality','month']).agg(stock_projects=('project_id','nunique'),capacity_stock_kw=('capacity_kw','sum')).reset_index())
    full=[]
    for (state,mun),g in snap.groupby(['state','municipality']):
        g=g.set_index('month').sort_index(); idx=pd.date_range(g.index.min(),g.index.max(),freq='MS')
        g=g.reindex(idx); g.index.name='month'; g['snapshot_missing']=g.stock_projects.isna()
        g[['stock_projects','capacity_stock_kw']]=g[['stock_projects','capacity_stock_kw']].ffill().fillna(0)
        g['state']=state; g['municipality']=mun; full.append(g.reset_index())
    out=pd.concat(full,ignore_index=True) if full else pd.DataFrame()
    if out.empty:return out
    out=out.sort_values(['state','municipality','month']); grp=out.groupby(['state','municipality'],group_keys=False)
    out['new_connections']=grp.stock_projects.diff().fillna(out.stock_projects).clip(lower=0)
    out['new_capacity_kw']=grp.capacity_stock_kw.diff().fillna(out.capacity_stock_kw).clip(lower=0)
    out['lag_1']=grp.new_connections.shift(1).fillna(0)
    out['lag_3_mean']=grp.new_connections.transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean()).fillna(0)
    out['lag_6_mean']=grp.new_connections.transform(lambda s:s.shift(1).rolling(6,min_periods=1).mean()).fillna(0)
    out['capacity_rolling_6']=grp.new_capacity_kw.transform(lambda s:s.shift(1).rolling(6,min_periods=1).sum()).fillna(0)
    out['month_num']=out.month.dt.month; out['elapsed_months']=grp.cumcount()
    out['cumulative_connections']=grp.new_connections.cumsum()
    out['growth_3m']=grp.new_connections.transform(lambda s:s.shift(1).rolling(3,min_periods=1).sum()).fillna(0)
    return out

def make_supervised(panel:pd.DataFrame,horizon:int=12)->pd.DataFrame:
    x=panel.copy(); grp=x.groupby(['state','municipality'],group_keys=False)
    x['target_next_12m']=grp.new_connections.transform(lambda s:s.shift(-1).rolling(horizon,min_periods=horizon).sum().shift(-(horizon-1)))
    return x.dropna(subset=['target_next_12m']).copy()
