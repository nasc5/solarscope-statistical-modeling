# Empirical validation runbook — SolarScope

## Status and data boundary

The repository does not contain the real municipal distributed-generation dataset. Its documented training and backtest commands require an external CSV. Synthetic unit fixtures validate code paths only and must never be reported as real forecasting evidence.

## Required input

Provide the authorized ANEEL-derived municipal-month CSV with at least:
- `reference_month`
- `municipality`
- `state`
- `capacity_kw`
- `project_id`

Record source URL, retrieval timestamp, source publication/version, extraction procedure and SHA-256 fingerprint. Preserve the meaning of the reference month as a snapshot; do not reinterpret it as the original connection date.

## Execution protocol

1. Place the authorized file outside version control or in an approved private data location.
2. Install the project dependencies in a local Python 3.11+ environment.
3. Run the existing preparation/training and temporal backtest commands from `projects/solarscope/README.md`.
4. Use the same chronological folds and horizons for every candidate and baseline. Fit imputation, scaling, feature selection and tuning only inside each training fold.
5. Record per-fold MAE, RMSE and any pre-specified secondary metrics; report the naive baseline beside every candidate.
6. Inspect residual autocorrelation, temporal drift, interval coverage and subgroup performance. Do not select a model from one aggregate score alone.
7. Build and store a v1.0 benchmark manifest with `experiment_provenance.py`; retain the exact dataset fingerprint and protocol.

## Acceptance and reporting

Report fold-level results, aggregate uncertainty, missing periods, coverage limitations and any failed fits. Do not promote or overwrite a champion model automatically. A human review must approve any promotion.

No real-data score is asserted by this repository change.
