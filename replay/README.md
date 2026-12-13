# Replay the temporal point estimates without downloading CMS source files

Run `python -B replay/check.py` from the repository root using Python 3.11 or later. Only the standard library is required. The check reconstructs 155 model-by-budget rows and checks 23 values per row (3,565 numerical comparisons) against `reference.csv`, which is drawn from the frozen experiment summaries.

Each compressed CSV contains 15,197 records. The same permuted row order is used across files. The export omits provider identifiers, locations, raw dates, monetary amounts, and source covariates. No linkage key is distributed. These are derived facility-level research scores, not judgments about actual providers.

- `y`: binary penalty outcome for this analysis. `high`: indicator of membership in the high-vulnerability group.
- `s_X`: margin; `p_X`: calibrated probability. `tie_X` is a zero-based tie-breaker within an equal-margin group, preserving the original order without distributing the original row number.
- `main5`, `main7`: five and seven predictors with development-selected settings. `fixed5`, `fixed7`: alternative fixed monetary cutoff and training parameters. In the temporal analyses M0 denotes ordinary LightGBM. It is not the M0 component control of supplementary Table S5.
- `P1`–`P5`: follow Table 13. They correspond to A–E in the archived calculations and use common five-input settings. P1 repeats the F, Local and N1 predictions of main5 by design. The 31 configuration rows do not represent 31 independent cohorts.

Queues use decreasing margin and increasing tie-breaker. Each capacity is rounded up. Average precision (AP) uses complete tied groups; ROC-AUC credits half for tied positive-negative pairs. Brier scores use calibrated probabilities. H and O count detected positives inside and outside the high-vulnerability group. U is the scenario value λH + O. These checks use 1%, 3%, 5%, 10% and 15% budgets. They do not estimate uncertainty or fit models. Use the temporal workflow for the original facility and state-cluster resampling.
