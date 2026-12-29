# Protocolo de previsão estatística univariada

## Escopo e unidade de análise

ETS, ARIMA e SARIMA são métodos univariados. Devem ser aplicados a uma série
regular e bem definida (por exemplo, um agregado mensal validado de capacidade
instalada), e não a um painel município-mês esparso tratado como uma única
série. A regra de agregação e seu significado de negócio devem ser documentados
antes da modelagem.

## Avaliação rolling-origin

`statistical_forecasting.py` compara baseline ingênuo, baseline sazonal
ingênuo, ETS com tendência amortecida, ETS sazonal aditivo, ARIMA(1,1,1) e
SARIMA(1,1,1)(1,1,1,m), quando o histórico de treino permite. Todos usam os
mesmos cortes cronológicos e horizontes. Nenhuma observação futura entra no
ajuste.

O baseline sazonal exige pelo menos um ciclo completo; ETS sazonal exige dois;
SARIMA exige três. São salvaguardas mínimas de elegibilidade, não garantias de
adequação. Falhas de ajuste são registradas em tabela separada, com fold,
modelo, tipo de exceção e mensagem.

## Saídas

A função retorna:
- previsões por observação, fold e modelo;
- MAE, RMSE e viés por fold;
- tabela explícita de falhas dos modelos.

Compare distribuições e estabilidade entre folds, não apenas métricas
agregadas. Preserve um holdout cronológico final sem uso durante o
desenvolvimento. Não escolha o período sazonal apenas porque melhora o teste.

## Interpretação e limitações

As funções não inferem a data de instalação individual a partir do mês de
referência de snapshots. Se a entrada vier de snapshots da ANEEL, variações
do estoque observado podem incluir correções, revisões e remoções. Séries
agregadas devem ser descritas como evolução do estoque observado, e não
automaticamente como novas conexões ou geração de energia.

Testes com dados sintéticos verificam o comportamento do software, não
comprovam desempenho preditivo em dados reais. Nenhum modelo é promovido ou
implantado automaticamente.
