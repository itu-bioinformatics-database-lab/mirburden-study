# From pipeline outputs to the paper

`paper/make_paper_outputs.py` makes every figure and table from the tables that the pipeline writes. Each one is listed below with its script and the tables it reads.

The tables are in these folders:

| Run | Folder |
|---|---|
| run 18 | `results/miRBurden_algo/tables/` |
| run 16 | `results/miRBurden_decisive/tables/` |
| run 19 | `results/miRBurden_run19/` |
| run 20 | `results/miRBurden_run20/` (all models of runs 18–20; used instead of run 19 when present) |

## Main figures

| Figure | File | Script | Pipeline tables |
|---|---|---|---|
| 1 How miRBurden works | `figures/fig1_overview` | `fig1_overview.py` | none (schematic; cohort sizes from Supplementary Table S1) |
| 2 The learned ensemble improves classification | `figures/fig4_performance` | `fig2_performance.py` | run 18: A1b, A2; learner summary written by `sfigs_7learners_9.py` from L1 |
| 3 No single configuration works everywhere | `figures/fig2_landscape` | `fig3_landscape.py` | run 18: A1b, A3, G1, T4, T5 |
| 4 Pathway structure replicates in AD | `figures/fig_rosmap_replication` | `fig4_rosmap_replication.py` | run 18: A1b, G1, Q1, R1, T5 |
| 5 Which design choices matter | `figures/fig3_design_rules` | `fig5_design_rules.py` | run 18: G1, T1 |
| 6 Pathway inference is largely non-specific | `figures/fig5_target_specificity` | `fig6_target_specificity.py` | run 16: B2, I2 |

The file names are those used in the manuscript sources (`\includegraphics`). They follow the order of an earlier draft.

## Supplementary figures

| Figure | File | Script | Pipeline tables |
|---|---|---|---|
| S1 Interactions of collection with scoring rule and gene weight | `supp/sfig1_interactions` | `sfigs_1_to_6.py` | run 18: G1, T3 |
| S2 Choices selected inside the training folds | `supp/sfig2_selection_frequencies` | `sfigs_1_to_6.py` | run 18: A6 |
| S3 Best fixed recipes per disease family | `supp/sfig4_best_recipes_per_family` | `sfigs_1_to_6.py` | run 18: G3 |
| S4 Out-of-fold AUC of four models in every cohort | `supp/sfig3_per_cohort_auc` | `sfigs_1_to_6.py` | run 18: A1b |
| S5 Gains by disease family | `supp/sfig5_by_family` | `sfigs_1_to_6.py` | run 18: A2 |
| S6 Person-level risk strata | `supp/sfig6_person_level_strata` | `sfigs_1_to_6.py` | run 18: P1 |
| S7 miRBurden against 15 classifiers and AutoML | `supp/sfig7_ml_classifiers` | `sfig7_ml_classifiers.py` | run 18: A1b, L1 |
| S8 Pathway scores add to clinical covariates | `supp/sfig8_clinical` | `sfig8_clinical.py` | run 18: A1b, A2 |
| S9 20 repeated partitions of the AD and dementia cohorts | `supp/sfig9_ad_partitions` | `sfigs_7learners_9.py` | run 18: R2 |

## Tables

| Table | File | Script | Pipeline tables |
|---|---|---|---|
| 1 Summary of the main comparisons | in `main.tex` | numbers from A2 and run 19 (M1, M2) | |
| 2 Cohort-by-cohort comparison | `tables/st_headtohead.tex` | `tables_main.py` | run 18: A1b, G4; run 19: M1, M2 |
| S1 Cohorts | `tables/st_cohorts.tex` | `tables_part1.py` | run 18: A0 |
| S2 Target maps | `tables/st_maps.tex` | `tables_part1.py` | run 18: G0 |
| S3 Gene weights | `tables/st_weights.tex` | `tables_part1.py` | run 18: G0 |
| S4 Gene-set collections | `tables/st_collections.tex` | `tables_part1.py` | run 18: G1 |
| S5 Design rules | `tables/st_rules.tex` | assembled by hand from S8 and Figure 5 | run 18: T1 |
| S6 Out-of-fold AUC of every model in every cohort | `tables/st_per_cohort.tex` | `tables_part1.py` | run 18: A1b, G1 |
| S7 Recipes chosen on other cohorts | `tables/st_recipes.tex` | `tables_part1.py` | run 18: A3 |
| S8 Design-choice transitions | `tables/st_transitions.tex` | `tables_part1.py` | run 18: T1 |
| S9 Best fixed configurations | `tables/st_top_configs.tex` | `tables_part1.py` | run 18: G2 |
| S10 Model comparisons | `tables/st_summaries.tex` | `tables_part1.py` | run 18: A2 |
| S11 Machine-learning classifiers | `tables/st_learners.tex` | `tables_main.py` | run 18: L1 |
| S12 Clinical covariates | `tables/st_clinical.tex` | `tables_main.py` | run 18: A2 |
| S13 Repeated partitions | `tables/st_ad_repeats.tex` | `tables_main.py` | run 18: R2 |
| S14 Real against alternative target maps | `tables/st_altmaps.tex` | `tables_main.py` | run 16: B2 |
| S15 Pathway specificity | `tables/st_pathway_specificity.tex` | `tables_main.py` | run 16: I2 |
| S16 Map-specific pathways | `tables/st_specific_pathways.tex` | `tables_main.py` | run 16: I1b |
| S17 Held-out batches and hospitals | `tables/st_holdout.tex` | `tables_main.py` | run 16: G2 |
| S18 Best formula per cohort | `tables/st_best_formula.tex` | `tables_main.py` | run 18: G4 |
| S19 Transfer of best formulas | `tables/st_transfer.tex` | `tables_main.py` | run 18: G1, G4 |
| S20 Precision–recall and threshold metrics | `tables/st_metrics.tex` | `tables_main.py` | run 19: M1 |

## Checking a reproduction

```bash
python paper/verify_reproduction.py --run18 results/miRBurden_algo/tables --run19 results/miRBurden_run20 --tables paper_outputs/tables
```

The script makes two checks:

- It recomputes the headline numbers (abstract, Table 1) and compares them with `paper/reference/headline_numbers.json`.
- It compares each reproduced table with the manuscript's table in `paper/reference/manuscript_tables/`.

With the paper's own pipeline outputs, every headline number agrees and every generated table is byte-identical to the manuscript's. `st_rules.tex`, a hand-written summary of Supplementary Table S8, is the only table that is not generated.
