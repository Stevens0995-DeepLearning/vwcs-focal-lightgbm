# Regulatory penalty risk: 270-day temporal evaluation

This module rebuilds the 2021–2023 CMS analyses from public snapshots. It contains the fitting, scoring, sensitivity and bootstrap code and aggregate study outputs. No provider identifiers, raw CMS rows, model binaries or local machine paths are distributed here. Use of CMS source records is subject to CMS terms.

## Check the published aggregates (no downloads, standard Python only)

From the repository root:

    python -B temporal/check.py

This checks queue sizes, confusion counts, paired point estimates, utility calculations, sample counts and geographic aggregation. This step does **not** refit models or recreate bootstrap samples.

## Full independent rebuild

1. In a fresh environment install the original versions: `python -m pip install -r temporal/requirements.txt`. The reference used Python 3.14.6 on Windows; Python 3.11 or later is needed for hashlib.file_digest. Do not use `python -O`. Compiled library versions and hardware can affect tree splits or ties.
2. Download the **annual** 2021, 2022 and 2023 ZIPs from [CMS Nursing Homes archives](https://data.cms.gov/provider-data/archived-data/nursing-homes). Leave them intact together in a local folder, e.g. `../cms-annual`. See `annual.json` for SHA-256 values; nonmatching files stop the rebuild. Expected names: `nursing-homes_annual_2021.zip`, `nursing-homes_annual_2022.zip`, `nursing-homes_annual_2023.zip`.
3. From the repository root, choose a **new** work directory outside the repository:

       python -B temporal/run.py --data ../cms-annual --work ../cms-rebuild

   This creates local row-level outputs. Keep that directory outside the public repository. To check an existing completed run, use `python -B temporal/check.py --work ../cms-rebuild`. The script compares every shipped CSV to its regenerated counterpart in row order (absolute numeric tolerance 1e-10). The original archives, model fitting and 5,000 paired replicates take substantially longer than the aggregate check.

Optional source-overlap checks: put `NH_Penalties_May2026.csv` under the data folder's `optional/` subdirectory for comparison to the benchmark. With that file present, also supply `NH_Penalties_May2024.csv` and `NH_Penalties_May2025.csv` there to compare to historical snapshots. These optional files are used only for record overlap diagnostics, never for prediction, tuning or evaluation labels. The original hashes and counts are in `expected/event_audit.json`; the comparison only checks available audits, printing their names. Omitted optional inputs do not constitute a reproduction of those particular checks.

## Workflow and study interpretation

- `plan.md` gives the analysis rules. `expected/sources.json` and `expected/event_audit.json` identify the dated monthly archives and constituent files. The release dated 2023-12-21 contains the November penalty file. Follow-up windows are 2021-01-28 to 2021-10-24 and 2022-05-28 to 2023-02-21, inclusive. Nonoverlap refers to outcome windows, not distinct facilities.
- `source.py` and `fit.py` construct the rosters, tune and fit each model, and save a hash lock on the predictions. `train.py` repeats the fixed-setting input experiment and stores a second lock. The rebuild runs both steps before `score.py` links evaluation outcomes. The original fixed-setting study was an exploratory follow-up, not a prospective test. The hashes document the rebuild, not the original run time.
- `score.py`, `boot.py` and `verify.py` implement and check the main, later-snapshot, retained-roster and state-held-out comparisons. `audit.py`, `sample.py`, `summarize.py` and `verify_results.py` verify the fixed-setting estimates, interactions and paired utility contrasts. State-held-out folds are refitted without held-out jurisdictions or facilities; rounding within each fold gives 761 combined slots versus 760 for the whole-roster analysis.
- `main5/main7` denote development-based settings and threshold; `fixed5/fixed7` denote the earlier fixed-dollar/parameter sensitivity. `M0` in the temporal files is standard LightGBM, not the custom class-neutral BCE component of the separate benchmark. For stored inputs A/B/C/D/E read P1/P2/P3/P4/P5 in the article. The arm C denotes the equal-total-weight control, not predictor set C.
- Tables 10–11 and S21/S24: `primary.csv`, `paired.csv` (adjusted intervals only where family4 is true). For Tables 13–14 and S22–S23, see `results_5pct.csv`, `interactions.csv`, `metrics_raw.csv`, `geo_summary.csv`, `utility_by_budget.csv` and related focus tables. `metrics_raw.csv` is the full temporal grid, not individual records; `metrics.csv` is the utility and input-sensitivity grid. See also the explicit sensitivity comparisons in `contrasts.csv`. AP is computed over the full applicable roster, not only the selected list. The archived tables are numerical inputs to the article, not typeset tables or publication artwork.
