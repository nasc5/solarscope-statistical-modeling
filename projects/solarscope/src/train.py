from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .features import build_monthly_panel, make_supervised
except ImportError:
    from features import build_monthly_panel, make_supervised

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'artifacts'; ART.mkdir(exist_ok=True)
FEATURES=['state','municipality','month_num','elapsed_months','cumulative_connections','stock_projects','capacity_stock_kw','growth_3m','lag_1','lag_3_mean','lag_6_mean','capacity_rolling_6']
def load(path):
    df=pd.read_csv(path)
    if 'project_id' not in df: df['project_id']=[f'row-{i}' for i in range(len(df))]
    return df
def run(input_path):
    raw=load(input_path); panel=build_monthly_panel(raw); data=make_supervised(panel)
    if len(data)<20: raise ValueError('Dados insuficientes para treino temporal. Use uma base municipal mensal com histórico suficiente.')
    dates=sorted(data.month.unique()); cutoff=pd.Timestamp(dates[max(1,int(len(dates)*.75))-1])
    train=data[data.month<=cutoff-pd.DateOffset(months=12)]; test=data[data.month>cutoff]
    if train.empty or test.empty: raise ValueError('Não foi possível formar partição temporal de treino/teste.')
    numeric=['month_num','elapsed_months','cumulative_connections','stock_projects','capacity_stock_kw','growth_3m','lag_1','lag_3_mean','lag_6_mean','capacity_rolling_6']
    prep=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('cat',OneHotEncoder(handle_unknown='ignore'),['state','municipality'])])
    model=Pipeline([('prep',prep),('model',Ridge(alpha=10.0))])
    model.fit(train[FEATURES],train.target_next_12m); pred=np.maximum(0,model.predict(test[FEATURES]))
    baseline=np.maximum(0,test.lag_3_mean*12)
    metrics={'train_rows':len(train),'test_rows':len(test),'temporal_cutoff':str(pd.Timestamp(cutoff).date()),'mae':float(mean_absolute_error(test.target_next_12m,pred)),'rmse':float(mean_squared_error(test.target_next_12m,pred)**.5),'r2':float(r2_score(test.target_next_12m,pred)),'baseline_mae':float(mean_absolute_error(test.target_next_12m,baseline)),'model':'Ridge(alpha=10.0)','note':'Métricas dependem da base carregada. Não promover o modelo se ele não superar o baseline em dados reais.'}
    joblib.dump(model,ART/'candidate_ridge_model.joblib')
    # A single holdout is diagnostic only. Never promote, overwrite or delete
    # a champion artifact here; promotion requires the separate expanding-window
    # governance protocol and an explicit human decision.
    metrics['holdout_comparison'] = (
        'ridge_below_baseline_mae' if metrics['mae'] < metrics['baseline_mae']
        else 'baseline_equal_or_below_ridge_mae'
    )
    metrics['promotion_status'] = 'not_promoted'
    metrics['promotion_note'] = (
        'Single temporal holdout is exploratory. Run temporal_backtest and '
        'review all folds before any separately approved promotion.'
    )
    result=test[['state','municipality','month','target_next_12m']].copy(); result['prediction']=pred; result['baseline']=baseline
    result.to_csv(ART/'backtest_predictions.csv',index=False)
    latest=panel.sort_values('month').groupby(['state','municipality']).tail(1).copy()
    if len(latest)>=3:
        cols=['lag_3_mean','lag_6_mean','capacity_rolling_6']; z=StandardScaler().fit_transform(latest[cols].fillna(0))
        latest['segment']=KMeans(n_clusters=min(3,len(latest)),random_state=42,n_init=20).fit_predict(z)
        latest[['state','municipality','segment']+cols].to_csv(ART/'municipality_segments.csv',index=False)
        latest['anomaly_flag']=IsolationForest(contamination='auto',random_state=42).fit_predict(z)==-1
        latest[['state','municipality','anomaly_flag']].to_csv(ART/'anomaly_review.csv',index=False)
    threshold=float(train.target_next_12m.quantile(.75)); y_train=(train.target_next_12m>=threshold).astype(int); y_test=(test.target_next_12m>=threshold).astype(int)
    if y_train.nunique()==2 and y_test.nunique()==2:
        clf=Pipeline([('prep',prep),('model',LogisticRegression(max_iter=1000,class_weight='balanced'))])
        clf.fit(train[FEATURES],y_train); proba=clf.predict_proba(test[FEATURES])[:,1]
        metrics['high_growth_threshold_train_p75']=threshold; metrics['high_growth_pr_auc']=float(average_precision_score(y_test,proba))
        joblib.dump(clf,ART/'high_growth_classifier.joblib')
    (ART/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2)); return metrics
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); args=p.parse_args(); run(args.input)
