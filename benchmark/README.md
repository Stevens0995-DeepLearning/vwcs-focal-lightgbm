# Benchmark reconstruction and paired comparisons

Run from the extracted repository root with the unchanged legacy ZIP alongside this directory. No CMS downloads or paths from the original workstation are needed for this module. The script reads data and metadata directly from the ZIP; it does not execute archived code.

```text
python -m pip install -r benchmark/requirements.txt
python -B benchmark/run.py --out benchmark_results
```

The default run trains 19 models at the recorded settings. To also rerun the tuning search (three candidates per objective and input set, 24 fits in addition to the 19 refits), use:

```text
python -B benchmark/run.py --retune --out benchmark_retuned
```

Use `--archive path/to/VWCS_Reproducibility_Package_1.0.4.8.zip` if the legacy file is elsewhere. Use a fresh output directory. Python 3.14.6 on Windows was used for the release check. The original runs used scikit-learn 1.9.0 and SciPy 1.18.0; requirements.txt pins the release-check environment. LightGBM training or Platt estimates can differ across builds. Assertions intentionally report drift; do not disable them with Python's optimization flags.

## What is reproduced

All experiments use the same 14,700 rows. Stratified splits are regenerated in the original order and checked against the archived ordered ID hashes and membership. Train and tune contain 10,290 and 1,470 rows. Refits use their concatenation. Logistic calibration uses only the 1,470 calibration rows. Average precision (AP) uses pre-calibration ranking on 1,470 test facilities (73 positives); Brier scores use calibrated probabilities. The eight generated indicators are conditional on the benchmark target. This benchmark is distinct from the temporal evaluation.

| Protocol | Fits | Interpretation |
|---|---:|---|
| reference | 3 | Table 6 first row and Table S18. Native categorical inputs; class-only focal gradient, unweighted positive curvature proxy and 931 rounds. Compare all 16 inputs, 13 after dropping three constant flags, and the five observed inputs. Both 16- and 13-input scores are checked against the Ref-F archive on calibration and test rows. This establishes a sufficient reconstruction, not the original case weights. |
| tuned | 8 | Table 6 other rows. Standard LightGBM (BCE) and three focal rules (F, U and Local), separately selected on 5 and 16 inputs. The optional tuning search uses tuning AP, a 1,000-round maximum and patience 100. |
| fixed | 8 | Table 8. F, U, C and N1 share the selected F settings within each input set: 184 rounds with five inputs, 526 with 16. Compare U against C and N1 against F at matched positive weight mass, using 74 reviews (5% rounded up; stable ordering). |

For tuned and fixed fits, numerical median imputation, standardization and categorical encoding are fitted on training data. F uses positive and negative weights of 0.9 and 0.1. U multiplies the positive weight by 1 + V. C applies its mean multiplier to every positive. N1 rescales the U multipliers to mean one among fitted positives. Local uses a normalized upper-tail multiplier above the training 75th percentile of V. The training-referenced index is checked against the archived auxiliary table; the observed-input fit does not include the ADL measure as a predictor. Tuned and fixed focal fits use a weight-scaled curvature proxy.

## Outputs and checks

The release check with `--retune` passed all 19 refits, 24 search candidates and 12 paired AP comparisons. The aggregate outputs in `verified/` come from this run. All 1,470 test margins and calibrated probabilities matched exactly for both the 16- and 13-input reconstructions, as did the calibration records. Five observed inputs gave AP 0.348136 versus 0.899882 for all 16 (difference 0.551746, 95% CI 0.417353 to 0.654432).

- `expected.csv` records settings and selected aggregate targets. `contrasts.csv` records the expected paired AP differences and percentile limits. Both files use unrounded archived estimates; they are checks, not model inputs other than the recorded design and hyperparameters.
- The run writes `metrics.csv`, `paired.csv`, `matches.csv`, `predictions.csv`, `refit_weights.csv`, and, with `--retune`, `grid.csv`. Predictions and weights use row keys from the benchmark; no new provider identifiers are exported. H74 and O74 count high-vulnerability and other detected positives at 74 slots. These columns describe a list, not a probability threshold.
- AP intervals use 2,000 paired, class-stratified facility draws (seed 42), without retraining. To match the original random streams, reference uses index sampling, tuned uses multinomial counts starting with positives, and fixed uses multinomial counts starting with negatives. The same counts are used for both members of each contrast and tied scores are grouped. Each contrast is left minus right.
- The run checks the historical margins, sigmoid scores and calibrated probabilities to absolute tolerance 1e-10 and reports exact agreement counts. It verifies AP, Brier, all listed differences and interval endpoints, fixed-budget counts and the two weight-mass equalities. The benchmark input hash and split hashes must match exactly.
