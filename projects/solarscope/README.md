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
