# Beyond Aggregate SDG Scores

## The Productive Capacity Portfolio and Life Satisfaction Across 148 Countries

This repository provides the reproducibility materials for a cross-country
panel study of whether the composition of Sustainable Development Goal (SDG)
progress matters for life satisfaction. The principal specification examines
the SDG 7–8–9 productive-capacity portfolio in 148 countries over 2015–2023.
The evidence is interpreted as associational and compositional; it does not
identify a causal policy effect.

## Repository contents

- `processed_data/`: analysis-ready country-year datasets used for the main,
  current-validation, and policy-feasibility analyses.
- `scripts/`: data-construction, estimation, robustness, and output-generation
  code.
- `analysis/`: executed notebooks that present compact, reader-facing audits.
- `outputs/tables/`: machine-readable versions of reported and supplementary
  tables.
- `outputs/figures/`: publication-ready PNG figures.
- `outputs/logs/`: data-quality and policy-identification audit records.
- `OUTPUT_CROSSWALK.csv`: links manuscript exhibits to their repository files,
  principal inputs, and generating scripts.
- `REPRODUCIBILITY.md`: software setup, verification paths, and important
  limitations.
- `DATA_SOURCES.md` and `DATA_USE_NOTICE.md`: upstream sources and reuse terms.
- `SHA256SUMS.txt`: file-integrity hashes for the repository snapshot.

## Main analytical datasets

- `processed_data/master_panel_annual_strict_2015_2023.csv`: principal strict
  panel (1,185
  country-year observations; 148 countries).
- `processed_data/master_panel_annual_stable_2015_2023.csv`: stable-measure
  panel used by the principal estimation scripts.
- `processed_data/current_validation_stable_2015_2025.csv`: extended
  validation panel.
- `processed_data/itu_tracker_2007_2024.csv`: cleaned ITU regulatory-tracker
  panel used only
  for the exploratory policy-identification feasibility audit.

## Reproduction

Create a Python 3.12 environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the distinction between
verification from the included processed datasets and complete reconstruction
from upstream raw sources.

## Interpretive guardrail

The two-way fixed-effects estimates, compositional separation tests,
permutation benchmarks, covariance checks, country and period exclusions, and
current-data validation establish the robustness of the reported association.
They do not by themselves establish that changing a particular SDG component
will cause life satisfaction to change. The exploratory policy audit is
therefore reported as a feasibility exercise, not as the study's principal
causal evidence.

## Citation and archival version

A versioned archival DOI will be added after the first public release is
deposited. Until then, cite the repository URL and the release tag used in the
analysis.

## Licensing

The analysis code is released under the terms in `LICENSE_CODE`. Data files
combine or transform third-party sources and remain subject to the conditions
described in `DATA_USE_NOTICE.md`.
