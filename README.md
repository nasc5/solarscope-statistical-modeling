# SolarScope — Statistical Modeling & Validation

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
