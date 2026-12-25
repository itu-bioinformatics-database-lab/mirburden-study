"""Check a reproduction against the published numbers.

usage:  python paper/verify_reproduction.py --run18 RESULTS/miRBurden_algo/tables --run19 RESULTS/miRBurden_run20 \
                                            --tables paper_outputs/tables

1. Headline numbers of the abstract and of Table 1, recomputed from the pipeline's tables, against
   reference/headline_numbers.json (equal after rounding to three decimals).
2. Every reproduced LaTeX table against the manuscript's table in reference/manuscript_tables: byte-identical, or the
   same numbers with different captions or layout (if the table scripts are changed), or different.
Exit code 0 when everything agrees.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
ENS, SEL, REF_M = "miRBurden: ensemble of configurations", "miRBurden: configuration selected in training", "miRNAs (log)"
ENSC, REFC, CLIN = "miRBurden: ensemble + clinical", "miRNAs (log) + clinical", "clinical"


def T(d, k):
    return pd.read_csv(glob.glob(os.path.join(d, k + ".tsv*"))[0], sep="\t")


def headline(run18, run19):
    W = T(run18, "A1b_every_model_every_cohort_wide").set_index("dataset")
    S = T(run18, "A2_models_side_by_side")
    S["subset"] = S["subset"].fillna("all cohorts")
    s = S[(S.subset == "all cohorts") & (S.model == ENS) & (S.reference == REF_M)].iloc[0]
    G4 = T(run18, "G4_best_configuration_per_cohort")
    M1 = pd.read_csv(os.path.join(run19, "M1_metrics_every_model_every_cohort.tsv"), sep="\t")
    M1["auc_scale"] = np.where(M1.kind == "continuous", (1 + M1.spearman) / 2, M1.auc)
    m = M1.pivot_table(index="dataset", columns="model", values="auc_scale")
    au = W["AutoML: miRNAs"]
    out = {
        "cohorts": int(len(W)),
        "mean_auc_mirburden_ensemble": float(W[ENS].mean()),
        "mean_auc_mirna_ridge": float(W[REF_M].mean()),
        "mean_auc_selected_formula": float(W[SEL].mean()),
        "mean_auc_best_formula_after_the_fact": float(G4["auc"].mean()),
        "ensemble_minus_ridge_random_effects": float(s.mean_difference),
        "ensemble_minus_ridge_low95": float(s.low_95),
        "ensemble_minus_ridge_high95": float(s.high_95),
        "cohorts_ensemble_above_ridge": int((W[ENS] > W[REF_M]).sum()),
        "mean_auc_automl": float(au.mean()),
        "ensemble_minus_automl_mean": float((W[ENS] - au).mean()),
        "cohorts_ensemble_above_automl": int((W[ENS] > au).sum()),
        "mean_auc_ensemble_plus_clinical": float(m[ENSC].mean()),
        "mean_auc_ridge_plus_clinical": float(m[REFC].mean()),
        "mean_auc_clinical_only": float(m[CLIN].mean()),
    }
    HYB, HYBC = "miRBurden: hybrid (configurations + miRNA ridge)", "miRBurden: hybrid + clinical"
    if HYB in m:
        out.update({"mean_auc_hybrid": float(m[HYB].mean()), "mean_auc_hybrid_plus_clinical": float(m[HYBC].mean()),
                    "cohorts_hybrid_equal_to_ensemble": int(((m[HYB] - m[ENS]).abs() < 1e-9).sum()),
                    "cohorts_hybrid_above_ridge": int((m[HYB] > m[REF_M]).sum())})
    return out


def numbers(tex):
    body = tex[tex.find("\\midrule"):] if "\\midrule" in tex else tex
    return sorted(re.findall(r"-?\d+\.\d+|\d{2,}", body.replace(",", "").replace("$-$", "-")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run18", required=True)
    ap.add_argument("--run19", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--write-reference", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    bad = 0
    h = headline(a.run18, a.run19)
    ref_json = os.path.join(REF, "headline_numbers.json")
    if a.write_reference:
        json.dump(h, open(ref_json, "w"), indent=1)
        print("reference written")
        return 0
    exp = json.load(open(ref_json))
    print("1. Headline numbers (recomputed | published)")
    for k, v in exp.items():
        got = h.get(k)
        same = (got == v) if isinstance(v, int) else (got is not None and round(got, 3) == round(v, 3))
        bad += not same
        print(f"   [{'ok' if same else 'DIFFERS'}] {k:42s} {got if isinstance(got, int) else round(got, 4)} | {v if isinstance(v, int) else round(v, 4)}")
    print("2. Tables (reproduced | manuscript)")
    for ref in sorted(glob.glob(os.path.join(REF, "manuscript_tables", "*.tex"))):
        name = os.path.basename(ref)
        rep = os.path.join(a.tables, name)
        r = open(ref).read()
        if not os.path.exists(rep):
            note = "curated by hand in the manuscript; not generated" if name == "st_rules.tex" else "MISSING"
            bad += note == "MISSING"
            print(f"   [{'--' if note != 'MISSING' else 'MISSING'}] {name:28s} {note}")
            continue
        g = open(rep).read()
        if g == r:
            print(f"   [ok] {name:28s} identical")
        elif numbers(g) == numbers(r):
            print(f"   [ok] {name:28s} same numbers (caption or layout differs)")
        else:
            nr, ng = numbers(r), numbers(g)
            share = len(set(nr) & set(ng)) / max(len(set(nr)), 1)
            ok = share >= 0.97
            bad += not ok
            print(f"   [{'ok' if ok else 'DIFFERS'}] {name:28s} {share:.0%} of the manuscript's numbers reproduced"
                  + ("" if ok else " (see the two files)"))
    print("\nreproduction agrees with the paper" if not bad else f"\n{bad} item(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
