# SolarScope: métodos e avaliação estatística

O SolarScope reúne procedimentos para analisar a evolução municipal da geração distribuída a partir de snapshots mensais. O objetivo é estudar a variação do estoque de projetos, comparar modelos e identificar padrões que mereçam investigação.

## Métodos disponíveis

- Organização de painel município-mês e criação de variáveis defasadas.
- Comparação entre baseline ingênuo e Ridge Regression em cortes temporais.
- Regressão logística para identificar municípios com aceleração acima do percentil 75.
- K-means e Isolation Forest em análises exploratórias.
- Validação temporal com MAE, RMSE, R², PR-AUC e PSI.
- Teste Diebold-Mariano para comparação pareada de erros.
- Bootstrap circular em blocos para intervalos da diferença de MAE.
- Intervalos split-conformal com calibração cronológica.
- Comparação de modelos por janela expansiva e diagnóstico de resíduos.
- Benchmark univariado com ETS, ARIMA e SARIMA, quando a série possui histórico e periodicidade adequados.

## Execução

```bash
pip install -r requirements.txt
pytest -q
python -m projects.solarscope.src.train --input caminho/para/gd_projects.csv
python -m projects.solarscope.src.temporal_backtest --input caminho/para/gd_projects.csv
```

O backtest aceita `--min-train-periods` (padrão 24), `--test-periods` (padrão 3) e `--step-periods` (padrão 3). Os arquivos de previsão e métricas são gravados em `projects/solarscope/artifacts/`.

A elegibilidade configurada exige que o MAE do Ridge seja inferior ao MAE do baseline em todos os folds. O código não promove nem remove modelos automaticamente. A escolha de um modelo requer revisão dos resultados e validação em dados reais.

A entrada deve conter `reference_month`, `municipality`, `state`, `capacity_kw` e `project_id`. O GridFlow pode preparar esse arquivo.

## Avaliação avançada

O módulo `projects/solarscope/src/advanced_evaluation.py` contém procedimentos de comparação pareada, bootstrap em blocos e intervalos conformais. Essas funções avaliam previsões já produzidas. Não treinam modelos nem escolhem um vencedor automaticamente.

O módulo `projects/solarscope/src/model_comparison.py` compara estimadores nos mesmos cortes cronológicos. Entre os candidatos estão Random Forest, Extra Trees e HistGradientBoosting. O pré-processamento deve ser ajustado dentro de cada fold para evitar vazamento de informação.

O módulo `projects/solarscope/src/statistical_forecasting.py` compara métodos univariados em séries mensais regulares. Esses métodos não devem ser aplicados diretamente a um painel municipal esparso sem antes definir uma série agregada com significado claro e periodicidade consistente.

## Limitações

O campo `AnmPeriodoReferencia` informa o mês do snapshot, não a data original de conexão. A variação entre snapshots descreve mudanças no estoque observado. A base não contém dados de consumo, faturamento, churn ou LTV.

O histórico real persistente ainda não possui os 39 meses distintos necessários ao desenho configurado de treino, horizonte e teste. Assim, os testes sintéticos verificam o funcionamento do código, mas não demonstram desempenho preditivo real. Não há previsão temporal validada alegada nesta etapa.

Consulte os protocolos na pasta `docs/` antes de interpretar os resultados.
