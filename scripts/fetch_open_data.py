"""Download every openly available input of the study into PROJECT/data and PROJECT/downloads.

usage:  python scripts/fetch_open_data.py --project PROJECT

The downloads use the pipeline's own functions (pipeline/mirburden5.py, mirburden6.py, mirburden9.py), so files land
where the pipeline looks for them:
  data/tcga/                TCGA PanCanAtlas miRNA matrix, clinical data resource (TCGA-CDR), sample quality (GDC)
  data/geo/GSE211692/       serum cancers (series matrix + processed matrix)
  data/geo/GSE120584/       dementia serum (series matrix, supplementary tables, platform annotation)
  data/genesets/            KEGG, GO BP/MF/CC, Reactome, Hallmark (Enrichr; MSigDB 2024.1 as fallback); DisGeNET and
                            GWAS Catalog libraries (disease prior)
  data/essentiality/        DepMap 24Q4 CRISPRGeneEffect.csv and Model.csv (figshare record 27993248)
  downloads/                TargetScan 8 predictions and miRNA families; gnomAD v4.1 constraint
Files already present are kept. Re-run the script after a failed download: it continues where it stopped.
Inputs that need an account or a manual choice (ROSMAP, miRTarBase, TarBase, CRISPRbrain, Recon3D, Human-GEM) are
described in docs/DATA.md; ROSMAP is downloaded by scripts/fetch_rosmap.py.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))

import mirburden as mb   # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden9 as m9  # noqa: E402

TARGETSCAN = {"Summary_Counts.default_predictions.txt.zip":
              "https://www.targetscan.org/vert_80/vert_80_data_download/Summary_Counts.default_predictions.txt.zip",
              "miR_Family_Info.txt.zip": "https://www.targetscan.org/vert_80/vert_80_data_download/miR_Family_Info.txt.zip"}
GNOMAD = "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv"


def depmap_gene_effect(project, log):
    dest = os.path.join(project, "data", "essentiality", "CRISPRGeneEffect.csv")
    if os.path.exists(dest):
        log("  DepMap CRISPRGeneEffect.csv present")
        return True
    try:
        files = json.loads(p5._get(p6.FIGSHARE_DEPMAP, 120).decode())
        url = next((f["download_url"] for f in files if f.get("name") == "CRISPRGeneEffect.csv"), None)
        if url is None:
            raise RuntimeError("CRISPRGeneEffect.csv is not in the DepMap 24Q4 figshare record")
        return p5._save(url, dest, log, limit=2e9)
    except Exception as e:  # noqa: BLE001
        log(f"  DepMap CRISPRGeneEffect.csv not downloaded ({e}); download it from depmap.org (24Q4) into data/essentiality/")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    a = ap.parse_args()
    project = os.path.abspath(a.project)
    for d in ("data", "downloads"):
        os.makedirs(os.path.join(project, d), exist_ok=True)
    log = mb.Log()
    log("TargetScan 8 and gnomAD v4.1")
    for f, url in TARGETSCAN.items():
        p5._save(url, os.path.join(project, "downloads", f), log)
    p5._save(GNOMAD, os.path.join(project, "downloads", "gnomad.v4.1.constraint_metrics.tsv"), log)
    log("TCGA PanCanAtlas, GSE211692, gene sets, GSE120584, disease prior libraries, DepMap model table")
    p6.fetch6(project, log)
    log("DepMap gene effects")
    depmap_gene_effect(project, log)
    log("GO molecular function and cellular component; Recon3D and Human-GEM gene sets (from data/gem, see docs/DATA.md)")
    m9.fetch9(project, log)
    log("done; check the list with:  python scripts/prepare_inputs.py --project " + project + " --check-only")


if __name__ == "__main__":
    main()
