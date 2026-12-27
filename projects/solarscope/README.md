# SolarScope — modelagem estatística da expansão municipal de geração distribuída

Projeto aplicado para estimar o volume de novas conexões municipais em horizontes futuros, identificar padrões de crescimento e sinalizar observações anômalas a partir de snapshots mensais.

## Métodos
- Painel município-mês e features defasadas.
- Baseline ingênuo versus Ridge Regression, com promoção condicionada ao desempenho.
- Logistic Regression para municípios com aceleração acima do percentil 75.
- K-means e Isolation Forest para análises exploratórias.
- Validação temporal, MAE, RMSE, R², PR-AUC e PSI.
- Teste A/B de duas proporções com efeito, intervalo de confiança e p-valor.

## Executar
```bash
pip install -r requirements.txt
pytest -q
python -m projects.solarscope.src.train --input caminho/para/gd_projects.csv
```
A entrada deve conter `reference_month`, `municipality`, `state`, `capacity_kw` e `project_id`. Pode ser preparada pelo GridFlow e copiada para o ambiente deste repositório.

## Limitações metodológicas
`AnmPeriodoReferencia` identifica o mês do snapshot, não a data original de conexão. O painel estima adições ao estoque entre snapshots. Não há dados de consumo, faturamento, churn ou LTV. A previsão é municipal e depende da continuidade e completude das publicações.
