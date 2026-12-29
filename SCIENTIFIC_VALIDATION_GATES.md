# Scientific Validation and Model Promotion Gates

## Purpose

This protocol defines the minimum evidence required before a forecasting result is described as reliable or a model is promoted. Passing software tests is not evidence of predictive validity.

## Validation design

1. Freeze a data snapshot, extraction timestamp, geographic scope, target definition and unit.
2. Validate temporal regularity, duplicate periods, missingness, impossible values, revisions and structural breaks before fitting.
3. Use chronological outer evaluation windows. All preprocessing, feature selection and hyperparameter tuning must occur inside each training window.
4. Keep a final time-based holdout untouched until model and decision rules are frozen.
5. Compare every candidate on identical forecast origins and horizons against naive and seasonal-naive baselines.
6. Report MAE, RMSE, bias and horizon-specific errors. Report uncertainty for paired differences only when its assumptions and dependence treatment are documented.
7. Inspect residual autocorrelation, fold stability, regime sensitivity and performance by geography and system size where sample sizes permit.

## Stress and sensitivity scenarios

- Missing periods and irregular time steps.
- Outliers, zero/near-zero values and abrupt level shifts.
- Alternative training-window lengths and forecast horizons.
- Sensitivity to seasonal period and aggregation choices.
- Exclusion of revised or low-quality observations.
- Subgroup and geographic holdouts to expose leakage and poor transportability.

Synthetic tests must be labelled as software tests; they do not establish empirical performance.

## Acceptance gates

A candidate is eligible for human review only when:
- data and target definitions are versioned;
- leakage checks pass;
- evaluation uses common origins and a frozen holdout;
- the candidate beats or justifiably complements a baseline on predeclared metrics;
- uncertainty, residual and subgroup diagnostics are disclosed;
- limitations and failed scenarios are reported.

No automatic promotion is permitted. A small metric improvement without stable uncertainty or operational value is not sufficient.

## Required report

Record snapshot/hash, period, geography, target, horizons, folds, baseline, candidate, metrics, paired comparison method, intervals, residual diagnostics, stress results, exclusions and software versions.

## Interpretation limits

Time-series observations are dependent. Ordinary iid confidence intervals and random cross-validation can be misleading. Conformal coverage relies on exchangeability or suitable adaptations and must not be described as guaranteed under arbitrary drift. Forecast association is not causal inference.
