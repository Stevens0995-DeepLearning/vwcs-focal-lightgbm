# Results map · manuscript 1.0.6.2

Use the source folder named here. Numbers in the older ZIPs belong to earlier drafts. S denotes supplementary material. The files provide numerical records and analysis code, not a copy of the text, typeset tables, or figure artwork.

| Current article | Evidence and entry point | Interpretation |
| --- | --- | --- |
| Tables 1–5, Figures 1–2 | `temporal/plan.md`, `temporal/core.py`, `temporal/source.py`, `temporal/expected/sources.json`; original core ZIP → `data/` | Index, weight definitions, study clocks and benchmark partitions. |
| Table 6, Table S18 | `benchmark/run.py --retune`, `benchmark/verified/matches.csv`, `benchmark/verified/metrics.csv` and `benchmark/verified/paired.csv` | 931-round reconstruction, generated-feature comparison and separately tuned comparisons. Ref-F names the reference focal result. |
| Tables 7, 9, 12, S1–S17, Figures S1–S8 and S10 | Core ZIP → `replay_archived_metrics.py`, `historical/`, `revision/` and historical protocol records | Reference configurations, component ablations, threshold and cost scenarios. Older labels and run names remain in that archive. Not every historical run can be retrained from its saved metadata. |
| Table 8 | `benchmark/expected.csv`, `benchmark/verified/paired.csv`, protocol `fixed` | U vs C and N1 vs F with matched total positive weight within each pair. |
| Tables 10–11, Figure 3, Tables S20–S21 and S24 | `temporal/expected/`: primary.csv, paired.csv, switches.csv, sources.json and event_audit.json | 270-day follow-up, 15,197 facilities, 760 whole-roster review slots. See also `replay/check.py`. |
| Figure 4, Table S22 | `temporal/expected/`: utility_focus.csv and utility_by_budget.csv | Changes in detection value at the specified relative values and budgets. |
| Table 13 and Table S23 | `temporal/expected/`: results_5pct.csv, mechanism_5pct.csv, contrasts.csv, interactions.csv and interaction_focus.csv | Fixed settings across predictor sets. A–E in these CSVs map respectively to P1–P5 in the paper. |
| Table 14 | `temporal/expected/`: metrics_raw.csv and geo_summary.csv | Later records, retained roster and geographic refits. Five rounded fold budgets sum to 761, not 760. |
| Table S25 | Core ZIP → `data/cms_source_inventory.csv`, source extracts and benchmark matrix | Concordance of benchmark inputs with the CMS source records. |
| Tables S19 and S26 and Figure S9 | Core ZIP → earlier benchmark and retrospective records, including `revision/temporal/`; see the source inventory for snapshots | Earlier 2024–2025 retrospective analysis (738 slots), not the new evaluation. Historical audits and summaries are not all rebuilt by the point-estimate replay. |

For exact output names and dependencies see [Benchmark](benchmark/README.md), [Temporal](temporal/README.md) and [Score replay](replay/README.md). The code uses three distinct concepts: Ref-F is the historical reference, F is a class-weighted focal comparator, and RF denotes random forest. The legacy S5 component M0 is a class-neutral BCE control; temporal M0 is standard LightGBM.
