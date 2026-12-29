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
