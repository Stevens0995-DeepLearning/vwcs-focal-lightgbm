# VWCS-Focal-LightGBM · replication release 1.1.0

Research materials for **Prioritizing Inspections in Social Welfare Institutions: Vulnerability-Weighted Cost-Sensitive Focal Learning for Regulatory Penalty Risk** (manuscript 1.0.6.2). The outcome is a recorded regulatory penalty. The main temporal question is how a fixed number of review slots is allocated, not whether every weighting rule improves global ranking.

## Start here

Download and extract the **full repository**. Run the following from its top directory using Python 3.11 or later, without optimization flags. No network, CMS download or nonstandard packages are needed for this check.

    python -B verify_release.py

This checks SHA-256 for all listed files, checks the two historical ZIPs, crosswalks the P1–P5 labels, tests temporal aggregate identities and recomputes point estimates from the [permuted score files](replay/README.md). It does not retrain the models. To avoid line-ending changes in a Git checkout, use the release ZIP.

| Question | Inputs and procedure | Key check |
| --- | --- | --- |
| How much does the semi-synthetic benchmark depend on the generated indicators? | [Benchmark](benchmark/README.md) on the same 1,470 test facilities | 931-round class-only reconstruction: AP 0.89988 with 16 or 13 inputs, 0.34814 with the five observed inputs. |
| How does prioritization change at fixed capacity? | [Temporal workflow](temporal/README.md) on public 2021–2023 CMS releases; [point replay](replay/README.md) without source downloads | Five inputs, 760 reviews: F detected 127 high-vulnerability and 22 other positives; Local detected 134 and 19. The planned seven-input N1 comparison yielded 137 and 14 versus 138 and 16 for F. |
| What changes with assumptions or inputs? | [Temporal output files](temporal/expected/) include alternative thresholds, data vintages, jurisdiction holdouts, detection values, input contrasts and interactions. | Development and evaluation outcomes cover separate 270-day windows. Facilities can recur across dates. List composition and AP are separate endpoints. |

## Refit and compare

The reference training environment is CPython 3.14.6 on Windows. Use a clean environment and new output directories outside the repository. The benchmark reads the original core ZIP in place. For temporal refitting, put the three intact [CMS annual archives](https://data.cms.gov/provider-data/archived-data/nursing-homes) in the input directory, matching [these filenames and hashes](temporal/annual.json).

    python -m pip install -r temporal/requirements.txt
    python -B benchmark/run.py --out ../benchmark-rebuild --retune
    python -B temporal/run.py --data ../cms-annual --work ../temporal-rebuild

Follow each module's README for inputs and checks. The new code implements reproducible configurations; the historical reference predictions do not establish which individual weights were used in the original run. The study did not use the generated benchmark indicators in the 2021–2023 temporal evaluation.

### Release validation

The benchmark run checked 24 search fits, 19 refits and 12 paired AP contrasts. For the temporal rebuild, the three annual archives listed in `temporal/annual.json` produced 99 fitted models. After decompression, all 19 score files saved before outcome linkage matched the study files byte for byte. All 16 aggregate CSVs in `temporal/expected/` also matched, including the paired intervals and input interactions. The optional 2024–2026 historical overlap checks were not rerun in this release test. These are computational checks on the same data, not new evidence from an independent population.

## Prior analyses retained from v1.0.1

The two ZIPs below are identical to the [v1.0.1 release](https://doi.org/10.5281/zenodo.24413088). Their original manuscript numbers and terminology are preserved. Use [the current crosswalk](RESULTS_MAP.md), not the old table numbers, for manuscript 1.0.6.2.

1. Extract `VWCS_Reproducibility_Package_1.0.4.8.zip` separately. From the directory containing `replay_archived_metrics.py`, run `python -B replay_archived_metrics.py --output-dir ../vwcs_replay_check`. This verifies 501 recorded quantities from predictions across 44 configurations. It is not historical retraining.
2. Extract `VWCS_Shared_Noise_Control.zip` separately. From the folder containing `verify_results.py`, run `python -B verify_results.py`. This checks 12 combinations and 17,640 predictions. The shared-noise experiment and the common-protocol sensitivity analysis in Table S17 are distinct.

## Citation and rights

See [CITATION.cff](CITATION.cff) for the authors and version, [LICENSE](LICENSE) for the authors' code, and [DATA_AND_RIGHTS.md](DATA_AND_RIGHTS.md) for data provenance. Cite the version DOI corresponding to the material you used. The earlier DOI above identifies v1.0.1 only.
