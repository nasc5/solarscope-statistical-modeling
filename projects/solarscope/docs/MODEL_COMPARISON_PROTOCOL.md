# Multi-model forecasting comparison protocol

## Candidate families

The candidate set includes Random Forest, Extra Trees and histogram gradient
boosting. They are nonlinear benchmarks, not presumptive winners. Ridge and
the existing baseline remain reference points. ETS/SARIMA should be added only
when series length, seasonal structure and a defensible univariate series
definition justify them; do not fit them blindly to sparse municipality panels.

## Evaluation

Use identical forecast origins, training cutoffs, test months and rows for all
models. Keep municipalities from the same reference month in the same temporal
partition. Fit preprocessing within each fold. Report fold-level MAE, RMSE and
bias, then summarize variation. Preserve an untouched final chronological
holdout.

The expanding-window comparator clones and fits each candidate independently
inside each fold. It does not tune hyperparameters or promote a winner. Tuning
must be nested inside the training period to avoid future information leakage.

## Residual diagnostics

The diagnostics report mean residual, RMSE, autocorrelation function and
Ljung-Box Q statistic. Order residuals by forecast origin and interpret the
asymptotic p-value cautiously when folds overlap or residuals are
heteroskedastic. A significant result indicates remaining serial dependence,
not necessarily that a model is invalid.

## Statistical inference and governance

Do not declare a winner from the smallest pooled MAE alone. Use paired
forecast-origin comparisons, confidence intervals, pre-specified primary
metrics and multiplicity control for secondary comparisons. Model selection
must account for repeated experimentation. Promotion remains disabled until a
human reviews real-data results and the locked holdout.
