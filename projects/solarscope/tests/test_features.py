import pandas as pd

from projects.solarscope.src.features import build_monthly_panel, make_supervised


def test_panel_and_supervised_no_current_month_leakage():
    months=pd.date_range('2020-01-01',periods=36,freq='MS').strftime('%Y-%m')
    rows=[]
    for i,month in enumerate(months):
        for j in range(i+1): rows.append({'project_id':str(j),'reference_month':month,'municipality':'M','state':'PB','capacity_kw':5})
    panel=build_monthly_panel(pd.DataFrame(rows))
    assert panel.iloc[0].new_connections==1 and panel.iloc[1].new_connections==1
    assert panel.iloc[1].lag_1==1
    sup=make_supervised(panel)
    assert 'target_next_12m' in sup and len(sup)>0


def test_panel_accepts_persistent_aggregated_municipality_snapshots():
    months = pd.date_range("2023-01-01", periods=36, freq="MS")
    history = pd.DataFrame(
        {
            "reference_month": months,
            "state": ["PB"] * len(months),
            "municipality": ["Joao Pessoa"] * len(months),
            "stock_projects": range(1, 37),
            "capacity_stock_kw": [5 * value for value in range(1, 37)],
        }
    )

    panel = build_monthly_panel(history)
    supervised = make_supervised(panel)

    assert len(panel) == 36
    assert panel.iloc[0].new_connections == 1
    assert panel.iloc[1].new_connections == 1
    assert panel.iloc[1].lag_1 == 1
    assert len(supervised) > 0
