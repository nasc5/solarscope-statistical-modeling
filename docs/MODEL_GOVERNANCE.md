# Model governance

## Intended use
Exploratory municipal-level forecasting and segmentation on public monthly distributed-generation snapshots. Not for individual credit, eligibility, pricing or decisions about people.

## Validation protocol
Use chronological splits and a forecast horizon consistent with the decision. Compare against simple baselines. Keep preprocessing inside the training pipeline. Prevent future information from entering features. Report uncertainty and subgroup errors where data volume permits.

## Promotion criteria
Promote a candidate only when it beats the predeclared baseline on out-of-time data, meets minimum coverage and passes stability checks. Record dataset checksum, code commit, package versions, split dates, metrics and model artifact checksum.

## Monitoring
Track missingness, schema drift, feature drift, prediction drift and error once outcomes arrive. PSI thresholds are screening heuristics, not universal statistical laws. Refit only after diagnosis and documented validation.
