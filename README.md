# miRBurden study: reproduce the paper

This repository holds the code that produced every number, figure and table of:

> Kara K, Cakmak A. **miRBurden: personalized microRNA pathway burden scoring.** Submitted to *Nucleic Acids Research* (2026).

It starts from the public and controlled-access cohort data and ends with the manuscript's figures and tables. On the way, it checks itself against the published numbers.

**To use miRBurden on your own data, use the tool: [mirburden](https://github.com/itu-bioinformatics-database-lab/mirburden).** This repository is the record of the study. The tool runs the same computation (its tests compare it with this code) in a form that is easy to install and use.

---

## What is reproduced

| Part of the paper | Pipeline run | Code |
|---|---|---|
| Benchmark of 4,770–9,105 configurations in 42 cohorts (228,255 cohort–configuration evaluations); the miRBurden selected formula and ensemble; miRNA-level models; 15 machine-learning classifiers and AutoML; clinical covariates; design rules; recipes learned on other cohorts; 20 repeated partitions of the AD and dementia cohorts; person-level risk (Figures 1–5, Table 2, Supplementary Figures S1–S9, Tables S1–S13, S18–S19) | **run 18** | `pipeline/mirburden18.py` |
| Real against degree-preserving rewired and seed-family-permuted target maps; pathway specificity; power; held-out batches and hospitals (Figure 6, Supplementary Tables S14–S17) | **run 16** | `pipeline/mirburden16.py` |
| miRBurden ensemble + clinical; precision–recall and threshold-dependent metrics; per-cohort paired tests (Table 1, Table 2 significance marks, Supplementary Table S20) | **run 19** | `pipeline/ensclin19.py`, `pipeline/metrics19.py` |
| miRBurden hybrid (the ensemble's configurations stacked with miRNA ridge) and hybrid + clinical; metrics and paired tests of every model of runs 18–20, used for Table 1, Table 2 and Supplementary Table S20 | **run 20** | `pipeline/hybrid20.py`, `pipeline/metrics20.py` |
| Every figure and table | | `paper/` |

`pipeline/` is the **code of record**: the files that ran on the compute node for the paper, unchanged (`pipeline/MD5SUMS`). Runs 16 and 18 used the same versions of the shared modules. Each run module builds on the earlier ones (`mirburden.py` … `mirburden16.py`). So all of them are here, including analyses of earlier runs that the paper does not report.

## Requirements

- **Compute.** The paper's runs used one node with 128 cores (122 worker processes). Run 16 took 4.8 h and run 18 14.0 h; runs 19 and 20 reuse the outputs of run 18 and take minutes (run 20: 12.5 min). A smaller machine works but takes proportionally longer. Every stage can be resumed: finished jobs are kept.
- **Disk.** About 25 GB (inputs 3.7 GB, results 16 GB, environment 2.5 GB).
- **Software.** Python 3.11 with the package versions of the paper (`environment.yml`). Other versions run, but numbers can differ in the last digits.
- **Data access.** ROSMAP requires a Synapse account and the approved ROSMAP data use agreement. All other cohorts are public.

## Step by step

```bash
# 0. get the code and the environment
git clone https://github.com/itu-bioinformatics-database-lab/mirburden-study.git
cd mirburden-study
conda env create -f environment.yml
conda activate mirburden-study
bash tests/quick_check.sh            # a few minutes, no data: code intact, versions, numerical self-tests

# 1. data (docs/DATA.md lists every input)
PROJECT=$HOME/mirburden-project
python scripts/fetch_open_data.py --project $PROJECT      # GEO, TCGA, TargetScan, gnomAD, DepMap, gene sets
export SYNAPSE_AUTH_TOKEN=...                             # your token; do not write it into a file
python scripts/fetch_rosmap.py --project $PROJECT         # ROSMAP from Synapse
#    + manual downloads: miRTarBase, TarBase v9, CRISPRbrain screens, Recon3D, Human-GEM (docs/DATA.md)
python scripts/prepare_inputs.py --project $PROJECT       # checks the inputs and writes $PROJECT/config.json

# 2. the study: self-tests, synthetic study, runs 16, 18, 19 and 20, figures and tables, check against the paper
bash scripts/run_study.sh $PROJECT
#    or on a cluster:  edit scripts/slurm/run_study.sbatch, then  sbatch scripts/slurm/run_study.sbatch
```

You can also run selected stages: `bash scripts/run_study.sh $PROJECT run18 run19 run20 paper verify`. The stages are `selftest`, `synthetic`, `run16`, `run18`, `run19`, `run20`, `paper` and `verify`. Runs 19 and 20 only read the outputs of run 18 and take minutes.

## What you get

```
PROJECT/
├── results/
│   ├── miRBurden_decisive/       run 16: tables/, figures/, REPORT, logs
│   ├── miRBurden_algo/           run 18: tables/ (A*, G*, L*, P*, R*, T* tables), figures/, REPORT_algo.md
│   ├── miRBurden_run19/          run 19: M1 metrics, M2 paired tests, M3 checks
│   ├── miRBurden_run20/          run 20: the same tables with the hybrid models added (used by the paper stage when present)
│   ├── private_*/                individual-level files (never share them: data use agreements)
│   ├── selftest_*/, synthetic_algo/
├── paper_outputs/
│   ├── figures/                  Figures 1–6 (PDF and PNG)
│   ├── supp/                     Supplementary Figures S1–S9
│   └── tables/                   Table 2 and Supplementary Tables S1–S20 (LaTeX)
└── logs/
```

`docs/OUTPUTS.md` gives, for every figure and table, the script that makes it and the pipeline tables it reads.

## Checking the reproduction

The last stage (`verify`) recomputes the headline numbers of the abstract and of Table 1 from your results. It compares them with the published values (`paper/reference/headline_numbers.json`). It also compares every reproduced table with the manuscript's table (`paper/reference/manuscript_tables/`). With the paper's own pipeline outputs, every check passes and every generated table comes out byte-identical to the manuscript's. One table (`st_rules.tex`, the summary of the design rules) was written by hand from Supplementary Table S8 and is not generated.

```
1. Headline numbers (recomputed | published)
   [ok] mean_auc_mirburden_ensemble                0.6693 | 0.6693
   [ok] mean_auc_mirna_ridge                       0.6373 | 0.6373
   [ok] ensemble_minus_ridge_random_effects        0.0162 | 0.0162
   ...
2. Tables (reproduced | manuscript)
   [ok] st_headtohead.tex            identical
   ...
reproduction agrees with the paper
```

## How the analysis protects against leakage

- **Folds.** Every model of a cohort uses the same ten folds, stratified by outcome and grouped by person.
- **Training people only.** Everything estimated from data is estimated on the training people of the fold: standardization, transforms, PLAGE components, penalties, configuration ranks, stacking weights and classifier hyperparameters.
- **Self-tests.** Before every analysis, 11 self-tests (run 18) and 27 (run 16) check exact numerical identities against known answers. Examples: closed-form leave-one-out against refitting, DeLong, random effects, and training features that do not change when held-out data change. A failed exact test stops the job.
- **Synthetic study.** The complete study runs on synthetic cohorts before the real one.

Supplementary Note S2 of the paper describes the controls.

## Repository layout

```
pipeline/        code of record (runs 16, 18, 19, 20) and MD5SUMS
scripts/         fetch_open_data.py, fetch_rosmap.py, prepare_inputs.py, run_study.sh, check_environment.py, slurm/
paper/           figure and table scripts, make_paper_outputs.py, verify_reproduction.py, reference/
docs/            DATA.md (inputs), OUTPUTS.md (figure and table map)
tests/           quick_check.sh
environment.yml
```

## Citation

```
Kara K, Cakmak A. miRBurden: personalized microRNA pathway burden scoring. Submitted to Nucleic Acids Research (2026).
```

Please also cite the data resources: ROSMAP (Bennett et al. 2018), GSE120584, GSE211692, TCGA PanCanAtlas, miRTarBase, TarBase, TargetScan, gnomAD, CRISPRbrain, DepMap, Gene Ontology, KEGG, Recon3D and Human-GEM.

## Acknowledgments

ROSMAP data were provided by the Rush Alzheimer's Disease Center, Rush University Medical Center, Chicago. Results are in part based on data generated by the TCGA Research Network. Computing resources were provided by the National Center for High Performance Computing of Türkiye (UHEM).
