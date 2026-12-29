# Advanced Statistical Validation Protocol

## Purpose

This protocol defines how forecasting and predictive experiments must be designed, compared and reported. It is a methodological contract, not evidence that any model has already achieved a particular performance.

## 1. Define the prediction problem

Before fitting a model, record:

- observational unit and target variable;
- forecast origin, horizon and operational update frequency;
- information available at each forecast origin;
- whether the target is a regular univariate series or a panel;
- inclusion, exclusion and missing-data rules;
- the intended decision supported by the forecast.

Do not apply univariate seasonal models to irregular, sparse municipal panels by treating panel rows as one time series.

## 2. Temporal data integrity

Use chronological splits. All transformations that estimate parameters (imputation, scaling, feature selection and encoding) must be fitted using training data only and then applied to the corresponding validation window.

For rolling-origin evaluation, each fold must preserve time order. Store the training end, validation start/end, forecast horizon and number of observations for every fold. Prevent leakage from future revisions, target-derived features and overlapping labels.

## 3. Baselines and candidate models

At minimum, compare against a defensible naive baseline. Seasonal naive is admissible only when the series has a justified and sufficiently observed seasonal period. ETS, ARIMA and SARIMA require a regular univariate series and documented frequency. Failed fits must be reported, not silently omitted.

Complexity is not evidence of superiority. Select models using out-of-sample performance, stability across folds, bias, forecast horizon and operational relevance.

## 4. Metrics and uncertainty

Report MAE, RMSE and mean error/bias by fold and in aggregate. State the scale and units of the target. Do not compare metrics computed on different target transformations without converting them to a common scale.

Use paired comparisons only when forecasts are aligned on identical origins and horizons. Diebold-Mariano inference requires an appropriate loss differential and variance estimate; report an unavailable/degenerate inference result as unavailable, not as an artificial p-value. Account for serial dependence with a justified HAC lag choice.

For block bootstrap, document block construction, number of replicates and random seed. For conformal intervals, document calibration design, nominal coverage, finite-sample quantile availability and empirical coverage/width on held-out data. Do not claim nominal coverage as observed coverage.

## 5. Model and data stability

Inspect fold-to-fold variation, residual autocorrelation and structural changes. Report changes in data coverage, missingness, feature distributions and target distribution. Drift alarms are screening signals, not proof of model degradation or causal change.

## 6. Reproducibility record

Every experiment should record dataset provenance and checksum, extraction date, code commit, package versions, random seeds, split definitions, feature list, model parameters and complete fold-level predictions. Synthetic fixtures must be labelled synthetic and must never be presented as empirical evidence.

## 7. Minimum reporting table

| Item | Required reporting |
|---|---|
| Data | Source, period, frequency, rows, target units |
| Validation | Temporal design, folds, horizons, leakage controls |
| Models | Baselines, candidates, failed fits |
| Performance | MAE, RMSE, bias by fold and aggregate |
| Uncertainty | Interval coverage and width; paired-test assumptions |
| Stability | Fold variability, residual checks, drift diagnostics |
| Reproducibility | Commit, seed, dependencies, configuration |

## Interpretation limits

A lower average error alone does not establish a deployable model. Claims must be restricted to the dataset, period, horizon and validation design actually evaluated.