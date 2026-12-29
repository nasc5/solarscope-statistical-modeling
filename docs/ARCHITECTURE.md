# Architecture and engineering decisions

The project is a reproducible statistical-learning workflow with explicit feature generation, chronological validation, baseline comparison and artifact governance.

## Principles
- Split data by time, never randomly for forecasting.
- Build all features using information available at prediction time.
- Fit imputers, scalers and encoders only on training folds.
- Compare every candidate with a predeclared baseline.
- Store source checksum, code commit, environment and temporal split with model artifacts.
- Separate exploratory clustering/anomaly flags from predictive outcomes.
- Avoid individual-level or high-impact decisions.

## Production path
A managed model platform would additionally require a feature store, experiment registry, model registry, scheduled retraining, model-serving API, drift/error monitoring, lineage and rollback. These should be introduced only when a real operational use case and ownership model exist.
