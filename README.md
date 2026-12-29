# SolarScope: modelagem estatística aplicada à geração distribuída

[Demonstração no navegador](https://nasc5.github.io/solarscope-statistical-modeling/)

[![Testes](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/tests.yml) [![Qualidade e segurança](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/quality.yml) [![CodeQL](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/codeql.yml)

O SolarScope reúne métodos estatísticos para estudar a evolução da geração distribuída em nível municipal. O trabalho parte de snapshots mensais, organiza as observações em painel e compara modelos com baselines em cortes cronológicos.

O código inclui modelos de regressão e classificação, agrupamento, identificação exploratória de observações atípicas, análise de resíduos e procedimentos para comparar previsões. A escolha do modelo depende da estrutura dos dados e do resultado da validação, não apenas de uma métrica isolada.

## Métodos disponíveis

- Preparação de painel município-mês e criação de variáveis defasadas.
- Comparação de baseline ingênuo com Ridge Regression.
- Regressão logística para identificar municípios com aceleração acima de um percentil definido.
- K-means e Isolation Forest em análises exploratórias.
- Validação temporal com MAE, RMSE, R², PR-AUC e PSI.
- Comparação pareada de erros, bootstrap em blocos e intervalos conformais.
- Modelos univariados ETS, ARIMA e SARIMA para séries mensais regulares.

## Execução local

Requer Python 3.11 ou superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Treinamento exploratório:

```bash
python -m projects.solarscope.src.train --input caminho/para/gd_projects.csv
```

Backtest com janela expansiva:

```bash
python -m projects.solarscope.src.temporal_backtest --input caminho/para/gd_projects.csv
```

O backtest utiliza, por padrão, 24 períodos para o treinamento inicial, 3 períodos de teste e avanço de 3 períodos entre folds. Os resultados são gravados em `projects/solarscope/artifacts/`. O código não promove nem substitui automaticamente um modelo. Qualquer escolha de modelo exige avaliação dos resultados e revisão humana.

A entrada deve conter `reference_month`, `municipality`, `state`, `capacity_kw` e `project_id`. O GridFlow pode preparar essa base a partir dos dados da ANEEL.

## Perfil empírico da ANEEL

O módulo `projects/solarscope/src/empirical_profile.py` resume o snapshot mais recente da base pública de geração distribuída. Calcula indicadores por estado e município, distribuição da potência instalada e medidas de concentração, incluindo o HHI. O relatório mantém a referência ao manifesto de coleta e ao SHA-256 da fonte.

A análise transversal utiliza apenas o snapshot mais recente, evitando contar o mesmo projeto em vários meses. O histórico agregado por município e mês pode ser informado como entrada adicional.

## Limite da validação temporal

A base atual contém apenas um mês de referência distinto no histórico persistente. O desenho de backtest configurado exige pelo menos 39 meses: 24 para o treinamento inicial, 12 para o horizonte previsto e 3 para o teste. Enquanto esse histórico não estiver disponível, o projeto apresenta os indicadores descritivos e não declara desempenho preditivo validado com os dados reais.

O mês de referência do arquivo da ANEEL identifica o snapshot publicado, não a data original de conexão do sistema. A potência instalada também não representa geração efetiva ou consumo.

Consulte [projects/solarscope/README.md](projects/solarscope/README.md) para os comandos, as hipóteses e os detalhes dos métodos.

**Autora:** Teresa Nascimento
