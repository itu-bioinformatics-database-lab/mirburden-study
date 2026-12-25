# Input data

Every input of the study, where it comes from and where the pipeline expects it. `PROJECT` is the folder you pass to the scripts. Paths are relative to it.

Two scripts download most of the inputs:

- `scripts/fetch_open_data.py` downloads every open input.
- `scripts/fetch_rosmap.py` downloads ROSMAP from Synapse, with your token.

The rest needs a manual download, because the sites ask you to register or accept terms. `python scripts/prepare_inputs.py --project PROJECT --check-only` lists what is present and what is missing.

## Cohorts

| Cohort(s) | Source | Access | Where | How |
|---|---|---|---|---|
| ROSMAP clinical data | AD Knowledge Portal, Synapse **syn3191087** (`ROSMAP_clinical.csv`) | ROSMAP data use agreement | `data/synapse/ROSMAP_clinical.csv` | `fetch_rosmap.py` |
| ROSMAP NanoString nCounter miRNA (dorsolateral prefrontal cortex) | Synapse **syn3387325** (folder; array file `ROSMAP_arraymiRNA.gct`, **syn3387327**) | ROSMAP DUA | `data/rosmap_omics/nanostring/` | `fetch_rosmap.py` |
| ROSMAP biospecimen metadata | Synapse **syn21323366** | ROSMAP DUA | `data/rosmap_omics/biospecimen/` | `fetch_rosmap.py` |
| ROSMAP ID key | `ROSMAP_IDkey.csv` (ROSMAP metadata, AD Knowledge Portal) | ROSMAP DUA | `data/rosmap_omics/idkey/` | `fetch_rosmap.py --idkey SYNID`, or copy |
| ROSMAP small RNA sequencing (DLPFC) | Synapse **syn51247298** (counts and sample tables) | ROSMAP DUA | `data/synapse_smallrna/` | `fetch_rosmap.py` |
| Dementia serum | GEO **GSE120584** (3D-Gene microarray), series matrix, supplementary tables and platform annotation | open | `data/geo/GSE120584/` | `fetch_open_data.py` |
| Serum cancers (12 types) | GEO **GSE211692** (3D-Gene microarray), series matrix and `GSE211692_processed_data_matrix.txt.gz` | open | `data/geo/GSE211692/` | `fetch_open_data.py` |
| TCGA tumour miRNA (27 types) | GDC PanCanAtlas: `pancanMiRs_EBadjOnProtocolPlatformWithoutRepsWithUnCorrectMiRs_08_04_16.csv` (UUID 1c6174d9-8ffb-466e-b5ee-07b204c15cf8) | open | `data/tcga/` | `fetch_open_data.py` |
| TCGA clinical outcomes | TCGA Clinical Data Resource, `TCGA-CDR-SupplementalTableS1.xlsx` (UUID 1b5f413e-a8d1-4d10-92eb-7c4ae739ed81) | open | `data/tcga/` | `fetch_open_data.py` |
| TCGA sample quality | `merged_sample_quality_annotations.tsv` (UUID 1a7d7be8-675d-4e60-a105-19d4121bdebf) | open | `data/tcga/` | `fetch_open_data.py` |

`fetch_open_data.py` also downloads the PanCanAtlas mRNA and protein matrices (`EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv`, `TCGA-RPPA-pancan-clean.txt`). Runs 16, 18 and 19 do not use them, because the original jobs left them out. You can delete them.

**ROSMAP NanoString.** The pipeline audits the full array set against a processed matrix (Supplementary Note S3). It uses the full set when the two agree for at least 550 people. In the paper's run they agreed exactly: 680 people mapped, median per-person Spearman 1.0. If you have no processed matrix, `prepare_inputs.py` writes one from the array file. It uses the pipeline's own reader, quality control and ID mapping. The audit then takes the same decision, and the analysed data are the same.

## Target maps

| Map | Source | Where | How |
|---|---|---|---|
| miRTarBase, current release (the paper's "miRTarBase current"; `hsa_MTI.csv`, miRTarBase 2025) | mirtarbase.cuhk.edu.cn, Download | `data/mirtarbase_current/hsa_MTI.csv` | manual |
| miRTarBase release file named v10 (the paper's "miRTarBase v10") | mirtarbase.cuhk.edu.cn, Download (archived releases) | `data/targets/miRTarBase_v10_hsa_MTI.csv` | manual |
| TarBase v9 (human) | DIANA-TarBase v9, Download | `data/targets/TarBase_v9_hsa.tsv.gz` | manual |
| TargetScan 8 (conserved and non-conserved predictions, miRNA families) | targetscan.org vert_80: `Summary_Counts.default_predictions.txt.zip`, `miR_Family_Info.txt.zip` | `downloads/` | `fetch_open_data.py` |

The consensus map (pairs in both miRTarBase current and TarBase), the evidence-level maps and the single-method maps are built by the pipeline.

The pipeline log records the files it read. Identical maps are used once (`S0_target_databases.tsv`). In the paper's run, the file named v10 had the same content as the v9 file. The current-release file had about four times as many pairs.

## Gene weights

| Weight | Source | Where | How |
|---|---|---|---|
| Loss-of-function constraint (LOEUF) | gnomAD v4.1 `gnomad.v4.1.constraint_metrics.tsv` | `downloads/` | `fetch_open_data.py` |
| CRISPRbrain neuronal survival and stress screens (AD and dementia cohorts) | crisprbrain.org: glutamatergic neuron CRISPRi screens `Glutamatergic Neuron-Survival-CRISPRi`, `-Day-14-`, `-Day-21-`, `-Day-28-Survival-CRISPRi`, `-No Antioxidants-Survival-CRISPRi`, `-PSAP KO-Survival-CRISPRi`, `-PSAP KO-No Antioxidants-Survival-CRISPRi` (gene-level tables; csv or csv.gz) | `data/crisprbrain/` | manual |
| DepMap lineage dependencies (cancers) | DepMap 24Q4 `CRISPRGeneEffect.csv` and `Model.csv` (figshare record 27993248) | `data/essentiality/` | `fetch_open_data.py` |
| Disease prior genes | Enrichr libraries DisGeNET and GWAS_Catalog_2025 | `data/genesets/raw/` | `fetch_open_data.py` |

## Gene-set collections

| Collection | Source | Where | How |
|---|---|---|---|
| KEGG, GO biological process, GO molecular function, GO cellular component (and Reactome, Hallmark) | Enrichr libraries (KEGG_2026 or KEGG_2021_Human; GO_*_2025 or 2023), with MSigDB 2024.1 as fallback | `data/genesets/*.gmt` | `fetch_open_data.py` |
| Recon3D subsystems | BiGG Models, `Recon3D.json` | `data/gem/` (the file name must contain "Recon3D") | manual; converted to `RECON3D.gmt` by the pipeline |
| Human-GEM subsystems | SysBioChalmers/Human-GEM GitHub release (zip) | `data/gem/` (the file name must contain "Human-GEM") | manual; converted to `HUMANGEM.gmt` by the pipeline |

## Layout

```
PROJECT/
├── config.json                     written by scripts/prepare_inputs.py
├── downloads/                      TargetScan, gnomAD
└── data/
    ├── synapse/                    ROSMAP_clinical.csv
    ├── rosmap_omics/{nanostring,biospecimen,idkey}/
    ├── rosmap_nanostring_reference/   written by prepare_inputs.py (if needed)
    ├── synapse_smallrna/
    ├── geo/{GSE120584,GSE211692}/
    ├── tcga/
    ├── mirtarbase_current/
    ├── targets/                    miRTarBase v10, TarBase v9
    ├── crisprbrain/
    ├── essentiality/               DepMap
    ├── genesets/                   *.gmt, raw/
    └── gem/                        Recon3D, Human-GEM
```

## Disk and access

In the paper's runs the inputs took 3.7 GB, without the TCGA mRNA and protein matrices. The results took 5.2 GB for run 16 and 11 GB for run 18, and run 19 adds little. The conda environment takes about 2.5 GB. Individual-level outputs are written to `results/private_*`. Do not share them: they are covered by the data use agreements.
