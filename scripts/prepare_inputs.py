"""Check the inputs, prepare the ROSMAP NanoString reference matrix and write PROJECT/config.json.

usage:  python scripts/prepare_inputs.py --project PROJECT [--check-only]

1. Lists every input the pipeline reads (docs/DATA.md) and whether it is present.
2. ROSMAP NanoString: the pipeline audits the full array set (ROSMAP_arraymiRNA.gct) against a processed matrix and
   uses the full set when both agree (per-person Spearman >= 0.8) for >= 550 people. In the paper's run the two agreed
   exactly (median Spearman 1.0; Supplementary Note S3). If you have no processed matrix, this script writes one from
   the array file with the pipeline's own reader, quality control and ID mapping (pipeline/mirburden13.py), so the
   audit makes the same decision and the analysed data are the same.
3. Writes config.json with the paths of the inputs.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))

REQUIRED = [
    ("ROSMAP clinical table", "data/synapse/ROSMAP_clinical.csv", True),
    ("ROSMAP NanoString array file (GCT)", "data/rosmap_omics/nanostring/**/*.gct", True),
    ("ROSMAP biospecimen metadata", "data/rosmap_omics/biospecimen/*", True),
    ("ROSMAP ID key (optional with biospecimen metadata)", "data/rosmap_omics/idkey/*", False),
    ("ROSMAP small RNA-seq counts", "data/synapse_smallrna/*", True),
    ("TCGA PanCanAtlas miRNA matrix", "data/tcga/pancanMiRs_*.csv", True),
    ("TCGA clinical data resource", "data/tcga/TCGA-CDR-SupplementalTableS1.xlsx", True),
    ("TCGA sample quality", "data/tcga/merged_sample_quality_annotations.tsv", True),
    ("GSE211692 serum cancers", "data/geo/GSE211692/*processed_data_matrix*", True),
    ("GSE120584 dementia serum", "data/geo/GSE120584/*series_matrix*", True),
    ("miRTarBase current release (2025)", "data/mirtarbase_current/*", True),
    ("miRTarBase v10", "data/targets/*miRTarBase*v10*", True),
    ("TarBase v9", "data/targets/*TarBase*", True),
    ("TargetScan 8 predictions", "downloads/Summary_Counts.default_predictions.txt.zip", True),
    ("TargetScan 8 miRNA families", "downloads/miR_Family_Info.txt.zip", True),
    ("gnomAD v4.1 constraint", "downloads/gnomad.v4.1.constraint_metrics.tsv", True),
    ("CRISPRbrain screens (glutamatergic neuron survival and stress)", "data/crisprbrain/*.csv*", True),
    ("DepMap CRISPRGeneEffect", "data/essentiality/CRISPRGeneEffect.csv", True),
    ("DepMap Model table", "data/essentiality/Model.csv", True),
    ("gene sets: KEGG, GO BP, GO MF, GO CC", "data/genesets/GOBP.gmt", True),
    ("disease prior libraries (DisGeNET, GWAS Catalog)", "data/genesets/raw/DisGeNET.txt", True),
    ("Recon3D model", "data/gem/*[Rr]econ3[Dd]*", True),
    ("Human-GEM release", "data/gem/*[Hh]uman*[Gg][Ee][Mm]*", True),
]


def found(project, pat):
    return sorted(f for f in glob.glob(os.path.join(project, pat), recursive=True) if os.path.isfile(f))


def nanostring_reference(project, clinical, log=print):
    import numpy as np
    import pandas as pd
    import mirburden13 as m13
    out = os.path.join(project, "data", "rosmap_nanostring_reference", "mirna_processed.csv")
    if os.path.exists(out):
        log(f"  NanoString reference matrix present: {out}")
        return out
    gcts = found(project, "data/rosmap_omics/nanostring/**/*.gct")
    t = m13.read_gct(gcts[0])
    final, det, Q, notes = m13.ns_qc(t)
    clin = pd.read_csv(clinical, dtype=str, low_memory=False)
    clin.columns = [str(c).replace("\ufeff", "").strip() for c in clin.columns]
    tabs, used = m13.idkey_tables(project, {})
    resolve = m13.make_resolver(clin, tabs)
    Q["individualID"] = [resolve(c) for c in Q.index]
    ok = Q[Q.individualID.notna() & Q.qc_pass].copy()
    ok["rank"] = ok.groupby("individualID").detected_fraction.rank(ascending=False, method="first")
    kept = ok[ok["rank"] == 1]
    X = final[kept.index].T
    X.index = kept.individualID.values
    os.makedirs(os.path.dirname(out), exist_ok=True)
    X.to_csv(out)
    log(f"  NanoString reference matrix written from {os.path.basename(gcts[0])}: {X.shape[0]} people x {X.shape[1]} probes "
        f"(ID tables: {', '.join(os.path.basename(u) for u in used)})")
    if X.shape[0] < 550:
        log("  WARNING: fewer than 550 people mapped; check the ID key and biospecimen tables")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--processed-nanostring", help="your own processed ROSMAP NanoString matrix (people x miRNAs), if any")
    a = ap.parse_args()
    project = os.path.abspath(a.project)
    missing = []
    print(f"inputs in {project}:")
    for what, pat, need in REQUIRED:
        f = found(project, pat)
        print(f"  [{'ok' if f else ('MISSING' if need else 'optional')}] {what:62s} {pat}" + (f"  ({len(f)} files)" if len(f) > 1 else ""))
        if need and not f:
            missing.append(what)
    if a.check_only:
        print("\nall required inputs present" if not missing else f"\n{len(missing)} required inputs missing (see docs/DATA.md)")
        return 1 if missing else 0
    if missing:
        print(f"\n{len(missing)} required inputs missing (see docs/DATA.md); config.json is written with what is present")
    clinical = os.path.join(project, "data", "synapse", "ROSMAP_clinical.csv")
    proc = a.processed_nanostring
    if not proc and found(project, "data/rosmap_omics/nanostring/**/*.gct") and os.path.exists(clinical):
        proc = nanostring_reference(project, clinical)
    mtb_current = found(project, "data/mirtarbase_current/*")
    cfg = {
        "mirna_matrix": proc or "",
        "clinical": clinical,
        "gnomad": os.path.join(project, "downloads", "gnomad.v4.1.constraint_metrics.tsv"),
        "targetscan_summary": os.path.join(project, "downloads", "Summary_Counts.default_predictions.txt.zip"),
        "targetscan_family": os.path.join(project, "downloads", "miR_Family_Info.txt.zip"),
        "crispr_files": found(project, "data/crisprbrain/*.csv*"),
        "mirtarbase_candidates": mtb_current[:1],
        "rosmap_idkey_files": found(project, "data/rosmap_omics/idkey/*"),
        "seed": 20261214,
    }
    with open(os.path.join(project, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    print(f"\nwritten {os.path.join(project, 'config.json')}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
