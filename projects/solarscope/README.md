# SolarScope — modelagem estatística da expansão municipal de geração distribuída

Projeto aplicado para estimar o volume de novas conexões municipais em horizontes futuros, identificar padrões de crescimento e sinalizar observações anômalas a partir de snapshots mensais.

## Métodos
- Painel município-mês e features defasadas.
- Baseline ingênuo versus Ridge Regression, com avaliação exploratória em holdout temporal; nenhum modelo é promovido automaticamente.
- Logistic Regression para municípios com aceleração acima do percentil 75.
- K-means e Isolation Forest para análises exploratórias.
- Validação temporal, MAE, RMSE, R², PR-AUC e PSI.
- Teste A/B de duas proporções com efeito, intervalo de confiança e p-valor.
- Backtest com janela expansiva (expanding window), múltiplos folds cronológicos e comparação do Ridge com baseline em cada fold.

## Executar
```bash
pip install -r requirements.txt
pytest -q
python -m projects.solarscope.src.train --input caminho/para/gd_projects.csv
python -m projects.solarscope.src.temporal_backtest --input caminho/para/gd_projects.csv
```

O backtest aceita os parâmetros `--min-train-periods` (padrão 24), `--test-periods` (padrão 3) e `--step-periods` (padrão 3). Ele gera `projects/solarscope/artifacts/expanding_window_predictions.csv` e `expanding_window_metrics.json`. A elegibilidade exige que o MAE do Ridge seja inferior ao baseline em todos os folds. Tanto o treino exploratório quanto o backtest preservam qualquer artefato campeão existente: não promovem nem removem modelos automaticamente. Uma eventual promoção exige revisão explícita, validação em dados reais e decisão humana.

A entrada deve conter `reference_month`, `municipality`, `state`, `capacity_kw` e `project_id`. Pode ser preparada pelo GridFlow e copiada para o ambiente deste repositório.

## Limitações metodológicas
`AnmPeriodoReferencia` identifica o mês do snapshot, não a data original de conexão. O painel estima adições ao estoque entre snapshots. Não há dados de consumo, faturamento, churn ou LTV. A previsão é municipal e depende da continuidade e completude das publicações.


## Laboratório estatístico avançado

O módulo projects/solarscope/src/advanced_evaluation.py adiciona:
- Teste Diebold-Mariano para comparação pareada de perdas preditivas, com variância HAC de Bartlett e correção HLN.
- Bootstrap circular em blocos para intervalo de confiança da diferença de MAE.
- Intervalos split-conformal com calibração cronológica anterior ao período de teste.

Exemplo de uso:

```python
from projects.solarscope.src.advanced_evaluation import (
    conformal_prediction_interval,
    diebold_mariano_test,
    paired_block_bootstrap_mae,
)

comparison = diebold_mariano_test(actual, forecast_a, forecast_b, horizon=1)
uncertainty = paired_block_bootstrap_mae(actual, forecast_a, forecast_b, block_length=3)
intervals = conformal_prediction_interval(
    calibration_actual, calibration_prediction, future_prediction, alpha=0.10
)
```

As funções são ferramentas de avaliação: não treinam modelos, não escolhem vencedores
e não promovem artefatos. A inferência depende da adequação das hipóteses. Séries
temporais podem violar exchangeability; intervalos conformais devem ser avaliados
por cobertura empírica cronológica. Leia docs/ADVANCED_STATISTICAL_PROTOCOL.md antes
de interpretar os resultados. Nenhum desempenho empírico é alegado sem execução em
dados reais.


## Comparação avançada de modelos e diagnóstico de resíduos

O módulo `projects/solarscope/src/model_comparison.py` compara estimadores em janelas temporais expansivas idênticas. Inclui candidatos Random Forest, Extra Trees e HistGradientBoosting, além de diagnóstico de resíduos por ACF e Ljung-Box. Os candidatos precisam receber pipelines de pré-processamento ajustados dentro de cada fold. O módulo não faz tuning automático nem promoção de modelos. Consulte `docs/MODEL_COMPARISON_PROTOCOL.md`.

## Modelos estatísticos univariados (ETS, ARIMA e SARIMA)

O módulo `projects/solarscope/src/statistical_forecasting.py` acrescenta um
benchmark rolling-origin para séries mensais univariadas bem definidas:
baseline ingênuo, sazonal ingênuo, ETS com tendência amortecida, ETS sazonal,
ARIMA(1,1,1) e SARIMA sazonal quando há histórico suficiente. Os candidatos
são avaliados nos mesmos cortes cronológicos e horizontes. Falhas de ajuste
são registradas separadamente, em vez de serem ocultadas.

**Importante:** esses métodos não devem ser aplicados diretamente a um painel
municipal esparso. Primeiro é necessário definir e validar uma série agregada
com significado de negócio e periodicidade regular. Consulte
`docs/UNIVARIATE_FORECASTING_PROTOCOL.md`. Testes sintéticos verificam o
comportamento do código, não comprovam desempenho empírico.


## Proveniência e validação empírica

Use `projects/solarscope/app/experiment_provenance.py` para gerar SHA-256 do arquivo de entrada e salvar manifestos de benchmark validados pelo contrato v1.0. O protocolo específico de dados, métricas, cortes de validação e limitações está em [EMPIRICAL_VALIDATION_RUNBOOK.md](../../docs/EMPIRICAL_VALIDATION_RUNBOOK.md). As regras de interoperabilidade entre os quatro projetos estão em [CROSS_PROJECT_BENCHMARK_INTEROPERABILITY.md](../../docs/CROSS_PROJECT_BENCHMARK_INTEROPERABILITY.md).
