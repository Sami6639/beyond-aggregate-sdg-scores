# Reproducibility guide

## Scope

The repository supports two distinct reproducibility tasks:

1. **Result verification.** The included processed panels, executed notebooks,
   machine-readable tables, figures, metadata, and audit files allow readers
   to inspect the analytical sample and verify the reported estimates and
   outputs.
2. **Full data reconstruction.** Rebuilding every analytical file from the
   original sources additionally requires downloading the upstream datasets
   listed in `DATA_SOURCES.md`. Some raw files are not redistributed because
   their terms of use remain under the control of their providers.

This distinction prevents the presence of processed data from being mistaken
for permission to redistribute every upstream source.

## Software environment

The analysis was prepared for Python 3.12. Pinned package versions are listed
in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Principal analysis sequence

From the repository root, the core analytical sequence is:

```bash
python scripts/09_build_stable_sdg_measures.py
python scripts/10_baseline_panel_models.py
python scripts/11_portfolio_robustness.py
python scripts/12b_temporal_falsification_fix.py
python scripts/14_current_validation.py
python scripts/15_reciprocal_dynamics.py
python scripts/17_advanced_portfolio_robustness.py
python scripts/18_q1_compositional_permutation_tests.py
python scripts/21_second_stage_q1_robustness.py
python scripts/23_policy_identification_audit.py
```

The scripts retain the directory conventions of the complete replication
package. If rebuilding outputs in a fresh clone, create the expected
intermediate and output directories or use the complete archived release.
The included executed notebooks and output files provide a stable verification
snapshot even when upstream data revisions make exact raw-data reconstruction
temporally sensitive.

## Evidence-level checks

Reviewers should distinguish:

- the principal 2015–2023 two-way fixed-effects association;
- robustness and compositional diagnostics;
- the 2015–2025 current-data validation;
- reciprocal and temporal tests that limit causal interpretation; and
- the exploratory ITU policy-feasibility audit.

The last component does not convert the main design into a causal evaluation.
The adoption dates are first-observed tracker transitions rather than
independently verified legal enactment dates, and the estimates are not used
as the basis for the manuscript's principal claim.

## Output verification

Use `OUTPUT_CROSSWALK.csv` to locate the repository file corresponding to each
reported exhibit. `SHA256SUMS.txt` records the byte-level integrity of this
snapshot.
