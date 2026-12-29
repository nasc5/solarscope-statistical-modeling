# Advanced statistical evaluation protocol

## Purpose

This protocol extends SolarScope from point-forecast benchmarking to uncertainty
quantification and paired statistical comparison. It does not automatically
select, promote, or deploy a model.

## Experimental design

1. Define the forecast target, unit of analysis, forecast horizon and data cutoff
   before model fitting.
2. Sort observations by reference month. Keep all observations from a month in
   the same temporal partition to avoid municipality-month leakage.
3. Fit preprocessing and feature selection inside each training fold.
4. Compare every candidate on identical forecast origins and identical rows.
5. Retain a simple seasonal or persistence baseline. A complex model is not
   useful merely because it beats another complex model.
6. Report fold-level results and dispersion, not only a pooled average.
7. Keep a final chronological holdout untouched until model development ends.

## Statistical comparison

The diebold_mariano_test function compares paired forecast losses and uses a
Bartlett HAC long-run variance estimate. For overlapping multi-step forecasts,
the default lag is horizon minus one. The Harvey-Leybourne-Newbold finite-sample
correction is applied before a two-sided normal approximation. Report the loss
function, horizon, sample size, statistic and p-value. The test does not correct
for multiple comparisons or repeated model selection; pre-specify the primary
comparison and adjust secondary comparisons where appropriate.

The paired_block_bootstrap_mae function resamples paired circular time blocks
and returns a percentile confidence interval for MAE(A)-MAE(B). Positive
differences mean A has higher MAE. Block length should reflect the data cadence
and dependence; sensitivity analysis over plausible block lengths is
recommended. This is an approximation and should not be interpreted as an
exact finite-sample guarantee.

## Prediction uncertainty

The conformal_prediction_interval function estimates a symmetric interval
radius from an earlier calibration segment. Calibration must be chronologically
prior to the test segment. Standard split-conformal finite-sample coverage relies
on exchangeability; serial dependence and structural change can invalidate that
assumption. Therefore, report empirical coverage and mean interval width by
forecast origin and horizon. Consider rolling recalibration and regime-specific
coverage diagnostics before operational use.

## Required reporting

- Data source, snapshot dates, extraction date and transformations.
- Target definition and treatment of missing months and zero increments.
- Forecast horizon, temporal folds and untouched final holdout.
- Baseline definition and candidate hyperparameters.
- MAE, RMSE, bias, fold-level metrics and interval coverage/width.
- Paired loss difference, confidence interval and DM test assumptions.
- Residual autocorrelation, structural breaks and drift diagnostics.
- Reproducible random seeds, software versions and limitations.

## Interpretation boundary

ANEEL's AnmPeriodoReferencia is the reference month of a published snapshot,
not the original connection date. Snapshot differences estimate net changes in
the observed stock and can reflect revisions, corrections or removals. They
must not automatically be labelled as new installations or electricity
generation. Synthetic fixtures are software tests, not empirical evidence.
not_promoted remains the default governance state until a human reviews
real-data evidence and the untouched holdout.
