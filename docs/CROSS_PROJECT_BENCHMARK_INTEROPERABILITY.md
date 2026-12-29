# Cross-project benchmark interoperability

## Canonical contract

All four repositories carry the same byte-identical JSON Schema:
`urn:energy-statistical-benchmark:benchmark-record:1.0`.

The schema defines the portable envelope for project identity, benchmark ID,
timezone-aware creation timestamp, dataset name/version/SHA-256 fingerprint,
validation strategy and random seed, numeric metrics, metric units/directions,
and explicit limitations. Each repository also validates records in Python.

## What interoperability guarantees

- A record emitted by one repository can be parsed and validated by another
  repository implementing contract version 1.0.
- Dataset fingerprints make accidental input substitution detectable.
- Metric metadata makes units and optimization direction explicit.
- Dataset and protocol metadata must match before a like-for-like metric
  comparison is accepted by the local comparison utility.

## What interoperability does not guarantee

- Equal metric names do not imply equal definitions, units, populations,
  horizons, labels, or sampling frames.
- Matching schema versions do not make unrelated datasets comparable.
- A benchmark record is not a raw dataset and does not transfer or disclose
  source data.
- Descriptive metric differences are not evidence of statistical significance,
  causality, or practical value.

## Required comparison gate

Before combining records across projects, a reviewer must verify semantic
equivalence of metric definitions, unit, direction, target population, time
window, label construction, exclusion rules, validation folds, and data
provenance. If any item differs, report the results separately rather than
pooling or ranking them.

## Reproducible manifest creation

Use `projects/solarscope/app/experiment_provenance.py` to fingerprint the exact
input file, construct a contract-compliant record and persist it atomically.
Keep raw datasets in their approved storage location; commit only public,
non-sensitive manifests when permitted.

The four repositories currently contain no shared empirical corpus. This
contract enables exchange of experiment metadata; it does not create a
cross-project empirical result by itself.
