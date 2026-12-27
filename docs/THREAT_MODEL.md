# Threat model

Assets include source datasets, derived features, model artifacts, evaluation results and credentials used by optional infrastructure.

Threats include malicious data files, schema drift, data poisoning, temporal leakage, dependency compromise, artifact tampering and accidental exposure of confidential datasets.

Controls: validate schema and value ranges; preserve raw data and checksums; use time-aware validation; record code/data versions; exclude credentials and private datasets from Git; pin deployment artifacts; review dependency alerts.

This document is a design aid, not a security certification. Production use requires an independent review of the actual data, infrastructure and decision context.
