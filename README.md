# SolarScope — Statistical Modeling & Validation

[**Open the live interactive demo**](https://nasc5.github.io/solarscope-statistical-modeling/) · Free GitHub Pages static demonstration.


[![Tests](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/tests.yml) [![Quality and security](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/quality.yml) [![CodeQL](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/nasc5/solarscope-statistical-modeling/actions/workflows/codeql.yml)

An applied statistical-learning project for exploring, training and validating models on energy-related panel data. It emphasizes reproducibility, temporal validation, transparent baselines and monitoring rather than optimizing a metric without context.

## Methods
- Data preparation and feature engineering.
- Regression and classification workflows.
- Time-aware train/validation design.
- Baseline comparison and experiment tracking.
- Monitoring utilities for prediction and data drift.

## Run locally
Use Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

See `projects/solarscope/README.md` for methodology, commands, assumptions and limitations.

## Responsible interpretation
Synthetic or example datasets are not evidence of real-world predictive performance. Model metrics must be regenerated on the documented dataset and temporal split before drawing conclusions. This repository does not claim a production model.

**Author:** Teresa Nascimento · Statistics · Python · R · Machine Learning


## Real ANEEL snapshot profiling

The module `projects/solarscope/src/empirical_profile.py` profiles the latest
reference-month snapshot from the normalized public ANEEL MMGD dataset. It
produces state and municipality summaries, installed-capacity distributions,
HHI concentration measures, and a report carrying the source retrieval
manifest and SHA-256 fingerprint.

Run it with:

```bash
python -m projects.solarscope.src.empirical_profile \
  --input caminho/para/gd_projects.csv \
  --source-manifest caminho/para/manifest.json \
  --history-input caminho/para/aneel_municipality_snapshots.csv
```

Cross-sectional statistics use only the latest snapshot to avoid double
counting projects across historical snapshots. The reference month is the
snapshot month, not the original connection date. The optional history file
contains privacy-safe municipality-month aggregates (project stock and
installed-capacity stock) and is maintained by the GridFlow workflow. The
temporal model accepts either project-level snapshots or these aggregates.
The configured 12-month forecast target, 24-month initial training window
and 3-month test window require at least 39 distinct monthly snapshots. Until
that history exists, the workflow reports descriptive results and explicitly
skips predictive backtesting rather than manufacturing a time series.
