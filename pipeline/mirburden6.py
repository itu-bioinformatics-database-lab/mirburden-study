#!/usr/bin/env python
"""
miRBurden phase 6: the same gene-group miRNA score in every disease we can reach, with the gene weight as the object
of study. Which way of weighting genes makes miRNA scores (a) beat random gene groups, (b) survive removal of the
single strongest miRNA, (c) go with lower mRNA / protein of the targets in the same samples, (d) add predictive value
over the raw miRNA profile, and (e) replicate between tissue and serum of the same disease?

Score (unchanged):  Score_iS = sum_{g in S} w_g * sum_m x_im * T_mg
  x  : miRNA abundance, linear (RPM / CPM; log2 arrays back-transformed)
  T  : miRNA-target model:  validated (miRTarBase strong), all experimental (TarBase), predicted (TargetScan binary),
       predicted and graded (TargetScan cumulative weighted context++, -score)
  w  : gene weight, six methods, each fixed WITHOUT looking at the outcome
       UNIFORM     w = 1
       EXPRESSION  mean log2 mRNA of the gene in the disease tissue (a miRNA can only act on transcripts that exist)
       ENGAGEMENT  how much the gene's mRNA falls when its predicted miRNA input rises in the disease tissue
                   (w = max(0, -partial r), 5 mRNA PCs removed); own-tissue weights are cross-fitted (half A -> half B)
       CRISPR      lineage-matched DepMap essentiality (-Chronos / SD); dementia: CRISPRbrain neuron survival
       CONSTRAINT  gnomAD v4.1 LOEUF, 1 - percentile (dosage-sensitive genes are where partial repression matters)
       PRIOR       number of curated disease gene lists (DisGeNET, GWAS Catalog) naming the gene for this disease
Datasets: TCGA PanCanAtlas (33 cancers; miRNA, mRNA, RPPA, TCGA-CDR clinical), GSE211692 serum (13 cancers vs
non-cancer, 16,190 people), GSE120584 serum (AD, DLB, VaD, MCI vs NC), AD brain (ROSMAP NanoString and sequencing,
GSE354056, GSE309036, GSE48552).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden2 as m2  # noqa: E402
import mirburden3_core as c3  # noqa: E402
import mirburden4 as p4  # noqa: E402
import mirburden5 as p5  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "6.0.0"
WEIGHTS = ["UNIFORM", "EXPRESSION", "ENGAGEMENT", "CRISPR", "CONSTRAINT", "PRIOR"]
TMODELS = ["validated_mtb", "experimental_tarbase", "predicted_ts", "predicted_ts_graded"]
ML_COLLS = ["HALLMARK", "KEGG"]
PLAN6 = {
    "version": VERSION, "seed": 20261216,
    "score": "Score_iS = sum_{g in S} w_g sum_m x_im T_mg",
    "target_models": TMODELS,
    "weights": WEIGHTS,
    "weights_never_use_outcomes": True,
    "engagement_crossfit": "own-tissue ENGAGEMENT weights come from the other half of the samples",
    "outcomes_TCGA": "tumour vs normal, stage (I-IV), late stage, grade, age, overall survival, progression-free interval",
    "outcomes_serum": "each cancer vs non-cancer, cancer vs benign (same organ), stage, late stage, age; dementia types",
    "covariates": "age and sex (not for the outcome itself); survival also stage; NanoString batch",
    "association": "partial correlation (binary / continuous), Cox score test on covariate-residualised score (survival)",
    "null": "random gene groups matched for size and target degree (400 per size bin) -> competitive p",
    "robustness": "for every FDR<0.05 group, the score is recomputed without each single miRNA; robust = still p<0.05",
    "engagement_test": "group score vs mean z-mRNA (and RPPA protein) of the group's contributing genes, vs random",
    "ml": "repeated 5x3 cross-validation; ridge-logistic (AUC), ridge (Spearman), ridge-Cox (C-index); feature sets: "
          "covariates; + raw miRNA; + 20 miRNA PCs; + Hallmark/KEGG group scores (each T x W); + random-group scores; "
          "+ raw miRNA + group scores. Differences by Nadeau-Bengio corrected t",
    "league_table": "per T x W: competitive hit rate vs 5% chance, driver robustness, engagement, ML gain, tissue-serum "
                    "replication",
}
TCGA_FILES = {
    "mirna": ("pancanMiRs_EBadjOnProtocolPlatformWithoutRepsWithUnCorrectMiRs_08_04_16.csv",
              "1c6174d9-8ffb-466e-b5ee-07b204c15cf8"),
    "mrna": ("EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv", "3586c0da-64d0-4b74-a449-5ff4d9136611"),
    "rppa": ("TCGA-RPPA-pancan-clean.txt", "fcbb373e-28d4-4818-92f3-601ede3da5e1"),
    "cdr": ("TCGA-CDR-SupplementalTableS1.xlsx", "1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"),
    "quality": ("merged_sample_quality_annotations.tsv", "1a7d7be8-675d-4e60-a105-19d4121bdebf"),
}
GDC = "https://api.gdc.cancer.gov/data/{}"
SERUM_PAN = "GSE211692"
LINEAGE = {"BRCA": "breast", "LUAD": "lung", "LUSC": "lung", "COAD": "bowel", "READ": "bowel",
           "STAD": "esophagus/stomach", "ESCA": "esophagus/stomach", "LIHC": "liver", "PAAD": "pancreas",
           "CHOL": "biliary", "BLCA": "bladder", "OV": "ovary", "PRAD": "prostate", "SARC": "soft tissue|bone",
           "GBM": "cns/brain", "LGG": "cns/brain", "KIRC": "kidney", "KIRP": "kidney", "KICH": "kidney",
           "THCA": "thyroid", "SKCM": "skin", "UVM": "eye", "HNSC": "head and neck", "UCEC": "uterus", "UCS": "uterus",
           "CESC": "cervix", "LAML": "myeloid", "DLBC": "lymphoid", "PCPG": "peripheral nervous", "ACC": "adrenal",
           "MESO": "pleura", "TGCT": "testis", "THYM": "thymus"}
PRIOR_RX = {"BRCA": r"breast", "LUAD": r"lung|non-small", "LUSC": r"lung|non-small", "COAD": r"colorectal|colon",
            "READ": r"colorectal|rect", "STAD": r"stomach|gastric", "ESCA": r"esophag|oesophag",
            "LIHC": r"hepatocellular|liver (cancer|carcinoma|neoplasm)", "PAAD": r"pancrea", "CHOL": r"cholangio|biliary",
            "BLCA": r"bladder|urothelial", "OV": r"ovar", "PRAD": r"prostat", "SARC": r"sarcoma",
            "GBM": r"glioma|glioblastoma|astrocytoma", "LGG": r"glioma|astrocytoma|oligodendroglioma",
            "KIRC": r"renal cell|kidney (cancer|carcinoma|neoplasm)", "KIRP": r"renal cell|papillary renal",
            "KICH": r"renal cell|chromophobe", "THCA": r"thyroid (cancer|carcinoma|neoplasm)", "SKCM": r"melanoma",
            "UVM": r"uveal|melanoma", "HNSC": r"head and neck|oral|laryn|pharyn", "UCEC": r"endometri|uterine",
            "UCS": r"uterine|carcinosarcoma", "CESC": r"cervical|cervix", "LAML": r"acute myeloid|myeloid leuk",
            "DLBC": r"lymphoma", "PCPG": r"pheochromocytoma|paraganglioma", "ACC": r"adrenocortical",
            "MESO": r"mesothelioma", "TGCT": r"testicular|germ cell", "THYM": r"thymoma", "AD": r"alzheimer"}
SERUM_MAP = [(r"breast cancer", ["BRCA"]), (r"lung cancer", ["LUAD", "LUSC"]), (r"colorectal", ["COAD", "READ"]),
             (r"gastric", ["STAD"]), (r"prostate cancer", ["PRAD"]), (r"pancreatic", ["PAAD"]),
             (r"esophageal", ["ESCA"]), (r"biliary", ["CHOL"]), (r"ovarian cancer", ["OV"]), (r"bladder", ["BLCA"]),
             (r"hepatocellular", ["LIHC"]), (r"sarcoma", ["SARC"]), (r"intraparenchymal brain", ["GBM", "LGG"])]
BENIGN = {"PRAD": r"benign disease in the prostate", "SARC": r"benign disease in the bone",
          "BRCA": r"benign disease in the breast", "OV": r"benign disease in the ovary"}


# ======================================================================================================== downloads
FIGSHARE_DEPMAP = "https://api.figshare.com/v2/articles/27993248/files?page_size=1000"


def fetch_depmap_model(project, log):
    dest = os.path.join(project, "data", "essentiality", "Model.csv")
    if os.path.exists(dest):
        log("  DepMap Model.csv present")
        return
    try:
        files = json.loads(p5._get(FIGSHARE_DEPMAP, 120).decode())
        url = next((f["download_url"] for f in files if f.get("name") == "Model.csv"), None)
        if url is None:
            raise RuntimeError(f"Model.csv not among the {len(files)} files of the DepMap 24Q4 figshare record")
        p5._save(url, dest, log)
    except Exception as e:  # noqa: BLE001
        log(f"  DepMap Model.csv not downloaded ({e}); CRISPR weights will use the pan-cancer mean")


def fetch6(project, log):
    td = os.path.join(project, "data", "tcga")
    for key, (name, uuid) in TCGA_FILES.items():
        p5._save(GDC.format(uuid), os.path.join(td, name), log, limit=5e9)
    gd = os.path.join(project, "data", "geo", SERUM_PAN)
    m2.fetch(m2.geo_url(SERUM_PAN, "matrix"), os.path.join(gd, f"{SERUM_PAN}_series_matrix.txt.gz"), log)
    p5._save(m2.geo_url(SERUM_PAN, "suppl", f"{SERUM_PAN}_processed_data_matrix.txt.gz"),
             os.path.join(gd, f"{SERUM_PAN}_processed_data_matrix.txt.gz"), log, limit=2e9)
    fetch_depmap_model(project, log)
    p5.fetch_genesets(os.path.join(project, "data", "genesets"), log)
    p5.fetch_geo_extra(os.path.join(project, "data", "geo"), log)
    for lib in ("DisGeNET", "GWAS_Catalog_2025"):
        p5._save(p5.ENRICHR.format(lib), os.path.join(project, "data", "genesets", "raw", f"{lib}.txt"), log)


# ======================================================================================================== helpers
def stage_num(s):
    s = str(s).upper()
    m = re.search(r"STAGE\s*:?\s*(IV|III|II|I|[1-4])(?![IV])", s) or re.search(r"^\s*(IV|III|II|I|[1-4])(?![IV0-9])", s)
    if not m:
        return np.nan
    v = m.group(1)
    return {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}.get(v, float(v) if v.isdigit() else np.nan)


def grade_num(s):
    s = str(s).upper()
    m = re.search(r"G([1-4])", s)
    if m:
        return float(m.group(1))
    return 1.0 if "LOW GRADE" in s else 3.0 if "HIGH GRADE" in s else np.nan


def bc15(b):
    return str(b)[:15]


def zcols(A):
    A = np.asarray(A, float)
    sd = A.std(0)
    return (A - A.mean(0)) / np.where(sd > 0, sd, 1)


def cox_score_z(Z, time_, event):
    """Cox score test of every column of Z (already residualised and standardised): z and one-step log HR per SD."""
    o = np.argsort(time_, kind="mergesort")
    t, e, Z = time_[o], event[o].astype(bool), Z[o]
    n = len(t)
    first = np.searchsorted(t, t, side="left")
    S0 = (n - first).astype(float)
    cs1 = np.cumsum(Z[::-1], 0)[::-1]
    cs2 = np.cumsum((Z ** 2)[::-1], 0)[::-1]
    S1, S2 = cs1[first], cs2[first]
    mu = S1[e] / S0[e][:, None]
    U = (Z[e] - mu).sum(0)
    V = (S2[e] / S0[e][:, None] - mu ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = U / np.sqrt(V)
        b = U / V
    return np.where(V > 0, z, np.nan), np.where(V > 0, b, np.nan)


def cindex(time_, event, risk):
    t, e, r = np.asarray(time_, float), np.asarray(event, bool), np.asarray(risk, float)
    comp = conc = 0.0
    for i in np.where(e)[0]:
        m = t > t[i]
        comp += m.sum()
        conc += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
    return conc / comp if comp else np.nan


def cox_ridge(X, time_, event, lam):
    """L2-penalised Cox (Breslow), fitted by L-BFGS on standardised X."""
    o = np.argsort(time_, kind="mergesort")
    X, t, e = X[o], time_[o], event[o].astype(bool)
    n, p = X.shape
    first = np.searchsorted(t, t, side="left")
    ne = max(e.sum(), 1)

    def f(b):
        eta = X @ b
        eta = eta - eta.max()
        r = np.exp(eta)
        S0 = np.cumsum(r[::-1])[::-1][first]
        S1 = np.cumsum((r[:, None] * X)[::-1], 0)[::-1][first]
        ll = (eta[e] - np.log(S0[e])).sum()
        g = (X[e] - S1[e] / S0[e][:, None]).sum(0)
        return -ll / ne + 0.5 * lam * b @ b, -g / ne + lam * b

    res = minimize(f, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def nb_test(d, n_train, n_test):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return np.nan, np.nan
    v = (1 / len(d) + n_test / n_train) * d.var(ddof=1)
    if v <= 0:
        return d.mean(), np.nan
    t = d.mean() / np.sqrt(v)
    return d.mean(), 2 * stats.t.sf(abs(t), len(d) - 1)


# ======================================================================================================== loaders
def load_tcga(cfg, canon, log, min_tumours=60):
    td = os.path.join(cfg["project"], "data", "tcga")
    f = {k: os.path.join(td, v[0]) for k, v in TCGA_FILES.items()}
    if not all(os.path.exists(f[k]) for k in ("mirna", "cdr")):
        log("TCGA: miRNA or clinical file missing; TCGA not used")
        return []
    mi = pd.read_csv(f["mirna"], index_col=0)
    mi = mi.drop(columns=[c for c in mi.columns if not str(c).startswith("TCGA")])
    mi = mi.apply(pd.to_numeric, errors="coerce")
    bad = set()
    if os.path.exists(f["quality"]):
        q = pd.read_csv(f["quality"], sep="\t", dtype=str)
        cdnu = next((c for c in q.columns if c.lower() == "do_not_use"), None)
        cal = next((c for c in q.columns if "aliquot" in c.lower()), None)
        if cdnu and cal:
            bad = set(q.loc[q[cdnu].str.lower() == "true", cal].map(bc15))
    cols = [c for c in mi.columns if bc15(c) not in bad]
    mi = mi[cols]
    mi.columns = [bc15(c) for c in mi.columns]
    mi = mi.T.groupby(level=0).first()
    K = c3.to_keys(mi, canon).fillna(0).clip(lower=0)
    log(f"TCGA miRNA: {K.shape[0]} samples x {K.shape[1]} keys ({len(bad)} aliquots flagged do-not-use)")
    cdr = pd.read_excel(f["cdr"], sheet_name=0)
    cdr = cdr.drop_duplicates("bcr_patient_barcode").set_index("bcr_patient_barcode")
    pat = K.index.str[:12]
    stype = K.index.str[13:15].astype(int)
    keep = pat.isin(cdr.index)
    K, pat, stype = K[keep], pat[keep], stype[keep]
    cl = cdr.loc[pat]
    P = pd.DataFrame(index=K.index)
    P["cancer"] = cl["type"].values
    P["age"] = pd.to_numeric(cl["age_at_initial_pathologic_diagnosis"], errors="coerce").values
    P["female"] = (cl["gender"].astype(str).str.upper() == "FEMALE").astype(float).values
    st = cl["ajcc_pathologic_tumor_stage"].map(stage_num)
    if "clinical_stage" in cl:
        st = st.fillna(cl["clinical_stage"].map(stage_num))
    P["stage"] = st.values
    P["grade"] = cl["histological_grade"].map(grade_num).values if "histological_grade" in cl else np.nan
    for o in ("OS", "PFI"):
        P[o] = pd.to_numeric(cl[o], errors="coerce").values
        P[o + "_time"] = pd.to_numeric(cl[o + ".time"], errors="coerce").values
    P["tumour"] = np.isin(stype, [1, 3]).astype(float)
    P["normal"] = (stype == 11).astype(float)
    P = P[(P.tumour == 1) | (P.normal == 1)]
    K = K.loc[P.index]
    # mRNA and protein for the same samples
    mr = None
    if os.path.exists(f["mrna"]):
        head = pd.read_csv(f["mrna"], sep="\t", nrows=0).columns
        want = {bc15(c): c for c in head[1:] if bc15(c) in set(P.index)}
        use = [head[0]] + list(dict.fromkeys(want.values()))
        mr = pd.read_csv(f["mrna"], sep="\t", usecols=use, index_col=0, dtype={c: np.float32 for c in use[1:]})
        mr.index = mr.index.astype(str).str.split("|").str[0].str.upper()
        mr = mr[(mr.index != "?") & (mr.index != "")]
        mr = mr.groupby(level=0).mean()
        mr.columns = [bc15(c) for c in mr.columns]
        mr = mr.T.groupby(level=0).first()
        mr = np.log2(mr.clip(lower=0) + 1).astype(np.float32)
        log(f"TCGA mRNA: {mr.shape[0]} samples x {mr.shape[1]} genes")
    rp = None
    if os.path.exists(f["rppa"]):
        r = pd.read_csv(f["rppa"], sep="\t")
        sid = r.columns[0]
        r.index = r[sid].map(bc15)
        r = r.drop(columns=[c for c in r.columns if c in (sid, "TumorType")]).apply(pd.to_numeric, errors="coerce")
        tot = [c for c in r.columns if not re.search(r"_p[STY]\d|_P[STY]\d|phospho|cleaved|_c[A-Z]?\d", c)]
        r = r[tot]
        r.columns = [re.sub(r"[-_ ].*$", "", c).upper() for c in r.columns]
        rp = r.T.groupby(level=0).mean().T
        rp = rp.groupby(level=0).first()
        log(f"TCGA RPPA: {rp.shape[0]} samples x {rp.shape[1]} total-protein antibodies (named by gene)")
    out = []
    for ca, idx in P.groupby("cancer").groups.items():
        Pc = P.loc[idx]
        nt = int(Pc.tumour.sum())
        if nt < min_tumours:
            continue
        Xc = K.loc[idx]
        ex = c3.expressed_keys(Xc[Pc.tumour == 1], "normalized")
        d = dict(name=f"TCGA-{ca}", context=ca, tissue="tumour", X=Xc[ex], P=Pc, meta_group=None,
                 mrna=mr.reindex(Xc.index) if mr is not None else None,
                 rppa=rp.reindex(Xc.index) if rp is not None else None)
        d["specs"] = tcga_specs(Pc)
        out.append(d)
    log(f"TCGA: {len(out)} cancer types with >= {min_tumours} tumours")
    return out


def tcga_specs(P):
    """(name, kind, rows, y, covariate DataFrame) - tumours only, except tumour vs normal."""
    sp = []
    tum = P.tumour.values == 1
    cov = P[["age", "female"]]
    if (P.normal == 1).sum() >= 10:
        sp.append(("tumour_vs_normal", "binary", np.arange(len(P)), P.tumour.values, cov))
    if np.isfinite(P.stage[tum]).sum() >= 40 and P.stage[tum].nunique() >= 2:
        sp.append(("stage", "continuous", np.where(tum)[0], P.stage.values[tum], cov[tum]))
        ls = np.where(P.stage >= 3, 1.0, np.where(P.stage <= 2, 0.0, np.nan))[tum]
        sp.append(("late_stage", "binary", np.where(tum)[0], ls, cov[tum]))
    if np.isfinite(P.grade[tum]).sum() >= 40 and P.grade[tum].nunique() >= 2:
        sp.append(("grade", "continuous", np.where(tum)[0], P.grade.values[tum], cov[tum]))
    sp.append(("age", "continuous", np.where(tum)[0], P.age.values[tum], P[["female"]][tum]))
    for o in ("OS", "PFI"):
        ev = P[o].values[tum]
        if np.nansum(ev) >= 20:
            c = P[["age", "female", "stage"]][tum]
            if np.isfinite(c.stage).mean() < 0.7:
                c = c[["age", "female"]]
            sp.append((o, "survival", np.where(tum)[0], np.column_stack([P[o + "_time"].values[tum], ev]), c))
    return sp


def load_serum_pan(cfg, canon, log):
    d = os.path.join(cfg["geo_dir"], SERUM_PAN)
    mp_, vp = os.path.join(d, f"{SERUM_PAN}_series_matrix.txt.gz"), os.path.join(d, f"{SERUM_PAN}_processed_data_matrix.txt.gz")
    if not (os.path.exists(mp_) and os.path.exists(vp)):
        log(f"{SERUM_PAN}: files missing; pan-cancer serum not used")
        return []
    sm = m2.parse_series_matrix(mp_)
    sm.index = sm.title.astype(str)
    V = pd.read_csv(vp, sep="\t", index_col=0)
    V = V.apply(pd.to_numeric, errors="coerce")
    V = V[[c for c in V.columns if c in sm.index]]
    A = (2.0 ** V).T
    meta = sm.loc[A.index]
    col = lambda rx: next((c for c in meta.columns if re.search(rx, c, re.I)), None)  # noqa: E731
    ds = meta[col(r"disease")].astype(str).str.lower()
    age = c3.num(meta[col(r"^age")]) if col(r"^age") else np.full(len(meta), np.nan)
    sex = meta[col(r"^sex")].astype(str).str.lower() if col(r"^sex") else pd.Series("", index=meta.index)
    stg = meta[col(r"^stage")].map(stage_num) if col(r"^stage") else pd.Series(np.nan, index=meta.index)
    K = c3.to_keys(A, canon).fillna(0)
    ex = c3.expressed_keys(K, "normalized")
    K = K[ex]
    P = pd.DataFrame(dict(dx=ds.values, age=np.asarray(age, float), female=sex.str.startswith("f").astype(float).values,
                          stage=np.asarray(stg, float)), index=K.index)
    log(f"{SERUM_PAN}: {len(P)} serum samples x {K.shape[1]} keys; " + str(P.dx.value_counts().head(16).to_dict()))
    out = []
    ctrl = P.dx.str.contains("no cancer").values
    for rx, codes in SERUM_MAP:
        case = P.dx.str.contains(rx).values & ~P.dx.str.contains("benign").values
        if case.sum() < 30:
            continue
        ben = P.dx.str.contains(BENIGN.get(codes[0], "^$")).values if codes[0] in BENIGN else np.zeros(len(P), bool)
        sel = case | ctrl | ben
        Pc = P[sel].copy()
        cs, ct, bn = case[sel], ctrl[sel], ben[sel]
        cov = Pc[["age", "female"]]
        sp = [("cancer_vs_noncancer", "binary", np.where(cs | ct)[0], cs[cs | ct].astype(float), cov[cs | ct])]
        if bn.sum() >= 20:
            sp.append(("cancer_vs_benign", "binary", np.where(cs | bn)[0], cs[cs | bn].astype(float), cov[cs | bn]))
        stc = Pc.stage.values[cs]
        if np.isfinite(stc).sum() >= 40 and len(np.unique(stc[np.isfinite(stc)])) >= 2:
            sp.append(("stage", "continuous", np.where(cs)[0], stc, cov[cs]))
            sp.append(("late_stage", "binary", np.where(cs)[0], np.where(stc >= 3, 1.0, np.where(stc <= 2, 0.0, np.nan)),
                       cov[cs]))
        sp.append(("age", "continuous", np.where(cs)[0], Pc.age.values[cs], Pc[["female"]][cs]))
        name = re.sub(r"[^a-z]+", "_", rx).strip("_")
        out.append(dict(name=f"serum-{name}", context="+".join(codes), tissue="serum", X=K[sel], P=Pc, specs=sp,
                        meta_group=None, mrna=None, rppa=None))
    log(f"{SERUM_PAN}: {len(out)} cancer-vs-control serum datasets")
    return out


def rosmap_logcpm(cfg, log):
    """ROSMAP bulk RNA-seq, log2 CPM per individualID (for the AD expression and engagement weights)."""
    if not (cfg.get("bulk_counts") and os.path.exists(cfg["bulk_counts"]) and cfg.get("bulk_samples")):
        return None
    smp = pd.read_csv(cfg["bulk_samples"], sep="\t", dtype=str)
    sid = mb.find_col(smp.columns, exact=("specimenID", "sample", "sample_id"))
    ind = mb.find_col(smp.columns, exact=("individualID",))
    cnt = pd.read_csv(cfg["bulk_counts"], sep="\t", index_col=0).apply(pd.to_numeric, errors="coerce").fillna(0)
    smp = smp[smp[sid].isin(cnt.columns)].drop_duplicates(ind)
    cnt = cnt[smp[sid].values]
    cnt.columns = smp[ind].map(mb.clean_id).values
    ids = cnt.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
    if cfg.get("gene_annot") and os.path.exists(cfg["gene_annot"]) and ids.str.startswith("ENSG").mean() > 0.5:
        ga = pd.read_csv(cfg["gene_annot"], sep="\t", dtype=str)
        ce = mb.find_col(ga.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
        cs = mb.find_col(ga.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
        cnt.index = ids.map(dict(zip(ga[ce].str.replace(r"\.\d+$", "", regex=True), ga[cs].str.upper())))
    else:
        cnt.index = ids.str.upper()
    cnt = cnt[cnt.index.notna()].groupby(level=0).sum()
    L = np.log2(cnt / cnt.sum() * 1e6 + 1).T
    log(f"ROSMAP RNA-seq: {L.shape[0]} individuals x {L.shape[1]} genes")
    return L.astype(np.float32)


# ======================================================================================================== target models
def ts_graded(cfg, log):
    p = cfg.get("targetscan_summary")
    if not p or not os.path.exists(p):
        return None
    with zipfile.ZipFile(p) as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        d = pd.read_csv(z.open(name), sep="\t", usecols=["Gene Symbol", "Species ID", "Representative miRNA",
                                                         "Cumulative weighted context++ score"], dtype=str)
    d = d[d["Species ID"] == "9606"]
    d["w"] = -pd.to_numeric(d["Cumulative weighted context++ score"], errors="coerce")
    d = d[d.w > 0]
    out = pd.DataFrame(dict(mkey=d["Representative miRNA"].values, gene=d["Gene Symbol"].str.upper().values, w=d.w.values))
    log(f"TargetScan graded: {len(out)} miRNA-gene pairs with -cumulative weighted context++ > 0")
    return out


def target_matrix(src, canon, GI, keys_all):
    kpos = {k: i for i, k in enumerate(keys_all)}
    gpos = {g: i for i, g in enumerate(GI)}
    A = np.zeros((len(keys_all), len(GI)), np.float32)
    w = src.w.values if "w" in src else np.ones(len(src))
    cache = {}
    for mk, g, v in zip(src.mkey.values, src.gene.values, w):
        gi = gpos.get(g)
        if gi is None:
            continue
        if mk not in cache:
            st = c3.stems_of(mk)
            cache[mk] = kpos.get(canon.get(st[0], st[0])) if st else None
        ki = cache[mk]
        if ki is not None:
            A[ki, gi] = max(A[ki, gi], v)
    return A


# ======================================================================================================== weights
_ENG_CACHE = {}


def engagement_weights(X, keys_idx, A, mrna, GI, rows, n_pc=5):
    """w_g = max(0, -partial r) between log(1 + predicted miRNA input) and log mRNA over `rows` (5 mRNA PCs out).
    The mRNA part (z-scores, residuals on the PCs) depends only on the rows and is cached across target models."""
    gi = pd.Index(mrna.columns).get_indexer(GI)
    have = gi >= 0
    key = (id(mrna), len(GI), hash(np.asarray(rows).tobytes()))
    if key not in _ENG_CACHE:
        Mr = np.zeros((len(rows), len(GI)), np.float32)
        Mr[:, have] = mrna.values[rows][:, gi[have]]
        ok = np.isfinite(Mr).all(1)
        Mz = zcols(np.nan_to_num(Mr[ok]))
        U, _, _ = np.linalg.svd(Mz - Mz.mean(0), full_matrices=False)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(len(Mz)), U[:, :n_pc]]))
        _ENG_CACHE.clear()
        _ENG_CACHE[key] = (ok, Q, (Mz - Q @ (Q.T @ Mz)).astype(np.float32))
    ok, Q, Rr = _ENG_CACHE[key]
    E = np.log1p(X[rows][ok] @ A[keys_idx])
    Er = E - Q @ (Q.T @ E)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (Er * Rr).sum(0) / np.sqrt((Er ** 2).sum(0) * (Rr ** 2).sum(0))
    r = np.where(have & (A.sum(0) > 0), r, np.nan)
    return np.nan_to_num(np.maximum(0.0, -r)).astype(np.float32)


def depmap_lineage(cfg, log):
    p = cfg.get("depmap")
    if not p or not os.path.exists(p):
        return None, None
    d = pd.read_csv(p, index_col=0)
    d.columns = [re.sub(r" \(\d+\)$", "", c).upper() for c in d.columns]
    d = d.T.groupby(level=0).mean().T
    pan = -d.mean(axis=0)
    mpth = os.path.join(os.path.dirname(p), "Model.csv")
    lin = {}
    if os.path.exists(mpth):
        mdl = pd.read_csv(mpth, dtype=str).set_index("ModelID")
        col = "OncotreeLineage" if "OncotreeLineage" in mdl else mdl.columns[0]
        L = mdl.reindex(d.index)[col].astype(str).str.lower()
        for code, rx in LINEAGE.items():
            m = L.str.contains(rx, regex=True).values
            if m.sum() >= 5:
                lin[code] = -d[m].mean(axis=0)
        log(f"DepMap: {d.shape[0]} lines; lineage-matched weights for {len(lin)} TCGA codes (Model.csv)")
    else:
        log("DepMap: Model.csv not found next to CRISPRGeneEffect.csv -> pan-cancer mean for every cancer "
            "(put DepMap Model.csv there for lineage-matched weights)")
    return pan, lin


def prior_lists(gdir):
    out = []
    for lib in ("DisGeNET", "GWAS_Catalog_2025", "GWAS_Catalog_2023"):
        p = os.path.join(gdir, "raw", f"{lib}.txt")
        if os.path.exists(p):
            out += [(lib, n, g) for n, g in p5.read_gmt(p).items()]
    return out


# ======================================================================================================== workers
_G = {}


def _assoc(S, spec):
    """z and effect for every column of S (n x K) for one outcome spec (prepared)."""
    Sm = S[spec["rows"]]
    Sr = Sm - spec["Q"] @ (spec["Q"].T @ Sm)
    if spec["kind"] == "survival":
        sd = Sr.std(0)
        Z = Sr / np.where(sd > 0, sd, np.nan)
        z, b = cox_score_z(np.nan_to_num(Z), spec["t"], spec["e"])
        z = np.where(sd > 1e-12, z, np.nan)
        return z, b
    den = np.sqrt((Sr ** 2).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (Sr.T @ spec["yu"]) / den
    r = np.where(den > 1e-12 * (np.abs(Sm).max(0) + 1e-300), r, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(max(spec["neff"], 1))
    return z, r


def prep6(specs, n):
    out = []
    for name, kind, rows, y, cov in specs:
        rows = np.asarray(rows)
        C = cov.apply(pd.to_numeric, errors="coerce")
        ok = np.array(C.notna().all(axis=1).values, dtype=bool)
        if kind == "survival":
            ok &= np.isfinite(y).all(1) & (y[:, 0] > 0)
        else:
            ok &= np.isfinite(y)
        rows, Cv = rows[ok], C.values[ok].astype(float)
        yv = y[ok]
        if kind == "binary" and min((yv == 0).sum(), (yv == 1).sum()) < 10:
            continue
        if kind == "continuous" and (len(yv) < 30 or np.nanstd(yv) == 0):
            continue
        if kind == "survival" and yv[:, 1].sum() < 20:
            continue
        Cv = np.column_stack([np.ones(len(rows)), Cv[:, Cv.std(0) > 0]])
        Q, _ = np.linalg.qr(Cv)
        sp = dict(name=name, kind=kind, rows=rows, Q=Q, neff=len(rows) - Cv.shape[1] - 2, y=yv, C=Cv)
        if kind == "survival":
            sp["t"], sp["e"] = yv[:, 0], yv[:, 1]
        else:
            yr = yv - Q @ (Q.T @ yv)
            sp["yu"] = yr / np.sqrt((yr ** 2).sum())
        out.append(sp)
    return out


def _weights_for(d, T, W):
    """One weight vector, or (wA, wB) for own-tissue cross-fitted engagement."""
    G = _G
    ctx = d["context"]
    if W == "UNIFORM":
        return G["uniform"]
    if W == "CONSTRAINT":
        return G["constraint"]
    if W == "EXPRESSION":
        return G["expr"].get(ctx)
    if W == "CRISPR":
        return G["crispr"].get(ctx)
    if W == "PRIOR":
        return G["prior"].get(ctx)
    if W == "ENGAGEMENT":
        if d.get("engage_folds") is not None and (T, d["name"]) in G["engage_own"]:
            return G["engage_own"][(T, d["name"])]
        return G["engage_ctx"].get((T, ctx))
    return None


def _scores(d, T, w, cols=None):
    G = _G
    A = G["A"][T]
    Sall = G["Sall"][T] if cols is None else G["Sall"][T][cols]
    X = d["Xv"]
    if isinstance(w, tuple):
        S = np.zeros((X.shape[0], Sall.shape[0]))
        for half, wv in zip((0, 1), w):
            M = np.asarray((Sall @ (A * wv[None, :]).T).T, np.float64)[d["kidx"]]
            rows = d["engage_folds"] == half
            S[rows] = X[rows] @ M
        wref = w[0]
    else:
        M = np.asarray((Sall @ (A * w[None, :]).T).T, np.float64)[d["kidx"]]
        S = X @ M
        wref = w
    gok = ((A[d["kidx"]].sum(0) > 0) & (wref != 0)).astype(np.float32)
    ncon = np.asarray(Sall @ gok).ravel()
    S[:, ncon < G["min_contrib"]] = np.nan
    return S, ncon


def _grid_job(args):
    di, ti, wi = args
    G = _G
    d, T, W = G["datasets"][di], G["T"][ti], G["W"][wi]
    w = _weights_for(d, T, W)
    if w is None:
        return di, ti, wi, None
    S, ncon = _scores(d, T, w)
    K = G["K"]
    rb, rbx = G["rb_real"][T], G["rb_rand"][T]
    res, rows, keepz, tops = {}, [], {}, []
    for sp in d["specs"]:
        z, eff = _assoc(np.nan_to_num(S), sp)
        bad = ~np.isfinite(S).all(0)
        z[bad], eff[bad] = np.nan, np.nan
        zr, zx = z[:K], z[K:]
        p = 2 * stats.norm.sf(np.abs(zr))
        pc = np.full(K, np.nan)
        for b in np.unique(rb):
            rz = zx[(rbx == b) & np.isfinite(zx)]
            ix = np.where(rb == b)[0]
            if len(rz) >= 50:
                pc[ix] = (1 + (np.abs(rz)[None, :] >= np.abs(zr[ix])[:, None]).sum(1)) / (1 + len(rz))
        pc[~np.isfinite(zr)] = np.nan
        fdr, fdrc = np.full(K, np.nan), np.full(K, np.nan)
        for coll, ix in G["coll_idx"].items():
            fdr[ix] = p5.bh(p[ix])
            fdrc[ix] = p5.bh(pc[ix])
        # robustness: remove each single miRNA from the FDR<0.05 groups
        hit = np.where((fdr < 0.05) & np.isfinite(zr))[0]
        hit = hit[np.argsort(p[hit])][:60]
        rob = np.full(K, np.nan)
        drv = np.full(K, "", dtype=object)
        if len(hit):
            ws = list(w) if isinstance(w, tuple) else [w]
            Mfold = [np.asarray((G["Sall"][T][hit] @ (G["A"][T] * wv[None, :]).T).T)[d["kidx"]] for wv in ws]
            X = d["Xv"]
            xm = X.mean(0)
            for jj, j in enumerate(hit):
                mag = np.abs(Mfold[0][:, jj]) * xm
                nz = np.argsort(-mag)[:10]
                nz = nz[mag[nz] > 0]
                if len(nz) == 0:
                    continue
                if len(Mfold) == 2:
                    terms = np.where((d["engage_folds"] == 0)[:, None], X[:, nz] * Mfold[0][nz, jj],
                                     X[:, nz] * Mfold[1][nz, jj])
                else:
                    terms = X[:, nz] * Mfold[0][nz, jj]
                Sm = S[:, [j]] - terms
                zz, _ = _assoc(Sm, sp)
                same = np.sign(zz) == np.sign(zr[j])
                worst = np.where(same, np.abs(zz), 0.0)
                k = int(np.nanargmin(worst))
                rob[j] = worst[k]
                drv[j] = d["kidx_names"][nz[k]]
        keepz[sp["name"]] = zr.astype(np.float32)
        res[sp["name"]] = dict(z=zr.astype(np.float32), eff=eff[:K].astype(np.float32), p=p, p_comp=pc,
                               fdr=fdr, fdr_comp=fdrc, robust_z=rob)
        okp = np.isfinite(p)
        sel = okp & ((fdrc < 0.05) | (fdr < 0.05))
        sel[np.argsort(np.where(okp, p, np.inf))[:15]] = True
        sel &= okp
        for j in np.where(sel)[0][:300]:
            tops.append(dict(dataset=d["name"], target_model=T, weight=W, outcome=sp["name"], kind=sp["kind"],
                             collection=G["colls"][j], group_name=G["names"][j], n_contributing_genes=float(ncon[j]),
                             z=float(zr[j]), effect=float(eff[j]), p=float(p[j]), fdr=float(fdr[j]),
                             p_comp=float(pc[j]), fdr_comp=float(fdrc[j]), z_without_strongest_miRNA=float(rob[j]),
                             strongest_miRNA=drv[j]))
        for coll, ix in G["coll_idx"].items():
            ok = np.isfinite(p[ix])
            if not ok.any():
                continue
            both = (fdr[ix] < 0.05) & (fdrc[ix] < 0.05)
            h = fdr[ix] < 0.05
            j = ix[np.nanargmin(np.where(ok, p[ix], np.inf))]
            rows.append(dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], outcome=sp["name"],
                             kind=sp["kind"], n=len(sp["rows"]), target_model=T, weight=W, collection=coll,
                             n_groups=int(ok.sum()), n_fdr05=int(np.nansum(h)), n_comp_fdr05=int(np.nansum(fdrc[ix] < 0.05)),
                             n_both=int(np.nansum(both)), any_both=bool(np.nansum(both) > 0),
                             n_robust=int(np.nansum(h & (rob[ix] >= 1.96))),
                             n_robust_tested=int(np.isfinite(rob[ix]).sum()),
                             frac_robust=float(np.nansum(h & (rob[ix] >= 1.96)) / max(np.nansum(np.isfinite(rob[ix])), 1))
                             if np.nansum(np.isfinite(rob[ix])) else np.nan,
                             lambda_gc=float(np.nanmedian(zr[ix][ok] ** 2) / 0.4549),
                             top_group=G["names"][j], top_z=float(zr[j]), top_p=float(p[j]), top_p_comp=float(pc[j])))
    # engagement with mRNA and protein of the same samples
    eng = []
    circular = (W == "ENGAGEMENT" and d.get("engage_folds") is None and d["context"] == "AD")
    for layer in ("mrna", "rppa"):
        Mz = d.get(layer + "_z")
        if Mz is None or circular:
            continue
        has = d[layer + "_has"]
        wref = w[0] if isinstance(w, tuple) else w
        okg = (G["A"][T][d["kidx"]].sum(0) > 0) & (wref != 0) & has
        Sall = G["Sall"][T]
        cnt = np.asarray(Sall @ okg.astype(np.float32)).ravel()
        Em = np.asarray((Sall @ (Mz * okg[None, :]).T).T) / np.where(cnt > 0, cnt, np.nan)
        rows_ = d[layer + "_rows"]
        Q = d[layer + "_Q"]
        Ss = np.nan_to_num(S[rows_])
        Ee = np.nan_to_num(Em[rows_])
        Sr = Ss - Q @ (Q.T @ Ss)
        Er = Ee - Q @ (Q.T @ Ee)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (Sr * Er).sum(0) / np.sqrt((Sr ** 2).sum(0) * (Er ** 2).sum(0))
        mincnt = 5 if layer == "mrna" else 3
        r[(cnt < mincnt) | ~np.isfinite(S).all(0)] = np.nan
        for coll, ix in G["coll_idx"].items():
            rr = r[ix]
            if np.isfinite(rr).sum() < 5:
                continue
            rx_ = r[K:]
            eng.append(dict(dataset=d["name"], context=d["context"], layer=layer, target_model=T, weight=W,
                            collection=coll, n_groups=int(np.isfinite(rr).sum()), mean_r=float(np.nanmean(rr)),
                            mean_r_random=float(np.nanmean(rx_)), frac_negative=float(np.nanmean(rr[np.isfinite(rr)] < 0)),
                            z_vs_random=float((np.nanmean(rr) - np.nanmean(rx_)) / (np.nanstd(rx_) / np.sqrt(np.isfinite(rr).sum())))
                            if np.nanstd(rx_) > 0 else np.nan))
    np.savez_compressed(os.path.join(G["full_dir"], f"grid__{d['name']}__{T}__{W}.npz"),
                        **{f"{o}__{k}": v for o, r_ in res.items() for k, v in r_.items()}, ncon=ncon[:K])
    return di, ti, wi, dict(rows=rows, eng=eng, keepz=keepz, tops=tops)


def _ml_job(args):
    di, si = args
    G = _G
    d = G["datasets"][di]
    sp = d["specs"][si]
    rng = np.random.default_rng(PLAN6["seed"] + di * 100 + si)
    rows = sp["rows"]
    y = sp["y"]
    C = sp["C"][:, 1:]
    cap = int(G.get("ml_max_n", 1500))
    if len(rows) > cap:
        if sp["kind"] == "binary":
            pick = np.concatenate([rng.choice(np.where(y == v)[0], int(round(cap * (y == v).mean())), replace=False)
                                   for v in (0, 1)])
        else:
            pick = rng.choice(len(rows), cap, replace=False)
        pick = np.sort(pick)
        rows, y, C = rows[pick], y[pick], C[pick]
    Xraw = np.log2(d["Xv"][rows] + 1)
    Xraw = Xraw[:, Xraw.std(0) > 0]
    feats = {"covariates": C, "raw_miRNA": np.column_stack([C, Xraw]), "miRNA_PCs": ("pca", C, Xraw)}
    cols = G["ml_cols"]
    for T in G["T"]:
        rnd = G["ml_rand"][T]
        need = np.concatenate([cols, rnd])
        S_rand = None
        for W in G["W"]:
            w = _weights_for(d, T, W)
            if w is None:
                continue
            S, _ = _scores(d, T, w, need)
            S = S[rows]
            sc = S[:, : len(cols)]
            okc = np.isfinite(sc).all(0) & (np.nanstd(sc, 0) > 0)
            if okc.sum() < 5:
                continue
            feats[f"groups|{T}|{W}"] = np.column_stack([C, sc[:, okc]])
            if sp["kind"] != "survival":
                feats[f"raw+groups|{T}|{W}"] = np.column_stack([C, Xraw, sc[:, okc]])
            if S_rand is None and W == "UNIFORM":
                sr = S[:, len(cols):]
                okr = np.isfinite(sr).all(0) & (np.nanstd(sr, 0) > 0)
                S_rand = sr[:, okr]
        if S_rand is not None and S_rand.shape[1] >= 5:
            feats[f"random_groups|{T}|UNIFORM"] = np.column_stack([C, S_rand])
    kind = sp["kind"]
    n = len(rows)
    folds = []
    for rep in range(3):
        perm = rng.permutation(n)
        if kind == "binary":
            lab = y[perm]
            parts = [perm[lab == v] for v in (0, 1)]
            fold = np.zeros(n, int)
            for part in parts:
                fold[part] = np.arange(len(part)) % 5
        elif kind == "survival":
            lab = y[perm, 1]
            fold = np.zeros(n, int)
            for v in (0, 1):
                part = perm[lab == v]
                fold[part] = np.arange(len(part)) % 5
        else:
            fold = np.zeros(n, int)
            fold[perm] = np.arange(n) % 5
        folds += [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    out = []
    for name, F in feats.items():
        scores_ = []
        for tr, te in folds:
            try:
                scores_.append(_fit_eval(F, tr, te, y, kind))
            except Exception:  # noqa: BLE001
                scores_.append(np.nan)
        out.append(dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], outcome=sp["name"], kind=kind,
                        n=n, feature_set=name, metric=("AUC" if kind == "binary" else "C-index" if kind == "survival"
                                                       else "Spearman"),
                        mean=float(np.nanmean(scores_)), sd=float(np.nanstd(scores_)), folds=json.dumps(
                            [None if not np.isfinite(s) else round(float(s), 5) for s in scores_])))
    return out


def _fit_eval(F, tr, te, y, kind):
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    if isinstance(F, tuple):
        _, C, Xr = F
        mu, sd = Xr[tr].mean(0), Xr[tr].std(0)
        sd[sd == 0] = 1
        Z = (Xr - mu) / sd
        _, _, Vt = np.linalg.svd(Z[tr], full_matrices=False)
        F = np.column_stack([C, Z @ Vt[:20].T])
    mu, sd = F[tr].mean(0), F[tr].std(0)
    sd[sd == 0] = 1
    Z = (F - mu) / sd
    if kind == "binary":
        m = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1], cv=3, scoring="roc_auc", max_iter=2000)
        m.fit(Z[tr], y[tr])
        pr = m.decision_function(Z[te])
        return float(_auc(y[te], pr))
    if kind == "continuous":
        m = RidgeCV(alphas=np.logspace(-2, 4, 7))
        m.fit(Z[tr], y[tr])
        return float(stats.spearmanr(m.predict(Z[te]), y[te])[0])
    t, e = y[:, 0], y[:, 1]
    best, bl = -1, None
    inner = np.arange(len(tr)) % 3
    for lam in (0.01, 0.1, 1.0, 10.0):
        cs = []
        for k in range(3):
            a, b = tr[inner != k], tr[inner == k]
            beta = cox_ridge(Z[a], t[a], e[a], lam)
            cs.append(cindex(t[b], e[b], Z[b] @ beta))
        if np.nanmean(cs) > best:
            best, bl = np.nanmean(cs), lam
    beta = cox_ridge(Z[tr], t[tr], e[tr], bl)
    return float(cindex(t[te], e[te], Z[te] @ beta))


def _auc(y, s):
    y = np.asarray(y, bool)
    r = stats.rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


# ======================================================================================================== phase 6
class Phase6(p5.Phase5):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.FULL = os.path.join(self.PRIV, "grid")
        os.makedirs(self.FULL, exist_ok=True)
        self.summary["version"] = VERSION
        self.rng = np.random.default_rng(PLAN6["seed"])

    def step(self, name, fn):
        self.log(f"===== PHASE 6 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------------------------------------ inputs
    def load6(self):
        log, cfg = self.log, self.cfg
        p4.Phase4.load(self)
        for f in (os.path.join(self.T, "S1_gene_weights.tsv"),):
            if os.path.exists(f):
                os.remove(f)
        if os.path.isdir(self.G) and not os.listdir(self.G):
            os.rmdir(self.G)
        self.gs = p5.load_gene_sets(cfg["geneset_dir"], log)
        canon = self.canon
        D = []
        # AD brain
        for x in self.C:
            if x["short"] == "ROSMAP_SEQ_all":
                continue
            specs = p5.specs_for(x["P"], x["y"], x.get("braak"), x.get("covs", []))
            sp6 = []
            for name, rows, yv, Cm in specs:
                kind = "binary" if set(np.unique(yv)) <= {0.0, 1.0} else "continuous"
                sp6.append((name, kind, np.asarray(rows), yv, pd.DataFrame(Cm[:, 1:])))
            D.append(dict(name=f"AD-brain-{x['short']}", context="AD", tissue="brain", X=x["X"], P=x["P"], specs=sp6,
                          meta_group="AD_brain", indiv=x["indiv"], mrna=None, rppa=None))
        # dementia serum
        s2 = p5.load_serum_big(cfg["geo_dir"], canon, log)
        if s2 is not None:
            P = s2["P"]
            Kk = c3.to_keys(s2["A"], canon)
            ex = c3.expressed_keys(Kk, "normalized")
            X = (2 ** c3.logcpm(Kk)[ex] - 1).clip(lower=0)
            d5 = P.dx5.values
            cov = P[[c for c in ("age", "female") if c in P]]
            sp = []
            for nm, a, b in (("AD_vs_NC", "AD", ["NC"]), ("MCI_vs_NC", "MCI", ["NC"]), ("DLB_vs_NC", "DLB", ["NC"]),
                             ("VaD_vs_NC", "VaD", ["NC"]), ("AD_vs_other_dementia", "AD", ["DLB", "VaD"])):
                m = (d5 == a) | np.isin(d5, b)
                sp.append((nm, "binary", np.where(m)[0], (d5[m] == a).astype(float), cov[m]))
            if "apoe4" in P:
                sp.append(("apoe4", "continuous", np.arange(len(P)), P.apoe4.values.astype(float), cov))
            m = d5 == "AD"
            sp.append(("age", "continuous", np.where(m)[0], P.age.values[m], P[["female"]][m]))
            D.append(dict(name="serum-dementia-GSE120584", context="AD", tissue="serum", X=X, P=P, specs=sp,
                          meta_group=None, mrna=None, rppa=None))
        D += load_serum_pan(cfg, canon, log)
        cfg["project"] = cfg.get("project") or os.path.dirname(cfg["geo_dir"].rstrip("/")).rsplit("/data", 1)[0]
        D += load_tcga(cfg, canon, log)
        self.D = D
        self.tsv(pd.DataFrame([dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], n=len(d["X"]),
                                    n_mirna_keys=d["X"].shape[1], has_mrna=d.get("mrna") is not None,
                                    has_protein=d.get("rppa") is not None,
                                    outcomes=",".join(f"{s[0]}({s[1]})" for s in d["specs"])) for d in D]),
                 "C0_datasets.tsv")
        log(f"{len(D)} datasets")

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        log, cfg = self.log, self.cfg
        gs = self.gs
        prior = prior_lists(cfg["geneset_dir"])
        ctx_all = sorted(set(c for d in self.D for c in d["context"].split("+")))
        # disease gene groups (one per curated list term matching the context) added to the gene groups
        extra = []
        for c in ctx_all:
            rx = PRIOR_RX.get(c)
            if not rx:
                continue
            for lib, nm, g in prior:
                if re.search(rx, nm, re.I) and 5 <= len(g) <= 3000:
                    extra.append(dict(collection="DISEASE", name=f"{c}: {lib}: {nm}", size=len(g), genes=tuple(sorted(g))))
        if extra:
            ex = pd.DataFrame(extra).drop_duplicates("name")
            gs = pd.concat([gs, ex], ignore_index=True)
        self.gs = gs
        GI = pd.Index(sorted(set().union(*map(set, gs.genes))))
        gpos = {g: i for i, g in enumerate(GI)}
        set_idx = [np.array(sorted(gpos[g] for g in s)) for s in gs.genes]
        keys_all = sorted(set().union(*[set(d["X"].columns) for d in self.D]))
        kpos = {k: i for i, k in enumerate(keys_all)}
        # target models
        src = {"validated_mtb": self.eng.src.get(self.T_safe_name()), "experimental_tarbase": self.eng.src.get("tarbase_all"),
               "predicted_ts": self.eng.src.get("targetscan"), "predicted_ts_graded": ts_graded(cfg, log)}
        src = {k: v for k, v in src.items() if v is not None and len(v)}
        A = {T: target_matrix(s, self.canon, GI, keys_all) for T, s in src.items()}
        for T, a in A.items():
            log(f"target model {T}: {int((a > 0).sum())} key-gene links, {int((a.sum(0) > 0).sum())} genes")
        Sreal = p5.sets_matrix(set_idx, len(GI))
        G = dict(T=list(A), W=list(WEIGHTS), K=len(gs), names=list(gs.name), colls=list(gs.collection), A=A, Sall={},
                 rb_real={}, rb_rand={},
                 coll_idx={c: np.where(gs.collection.values == c)[0] for c in gs.collection.unique()},
                 min_contrib=5, full_dir=self.FULL)
        for T in A:
            deg = (A[T] > 0).sum(0).astype(float)
            rand, rbin, rb = p5.random_sets(set_idx, deg, int(cfg.get("n_random_per_bin", 400)), self.rng)
            G["Sall"][T] = sparse.vstack([Sreal, p5.sets_matrix(rand, len(GI))]).tocsr()
            G["rb_real"][T], G["rb_rand"][T] = rb, rbin
        # weights
        G["uniform"] = np.ones(len(GI), np.float32)
        lo = getattr(self.eng, "loeuf", None)
        if lo is None:
            lo = mb.load_loeuf(cfg.get("gnomad"), log)
        if lo is not None:
            pct = lo.rank(pct=True)
            G["constraint"] = (1 - pct).reindex(GI).fillna(0).values.astype(np.float32)
        else:
            G["constraint"] = None
        pan, lin = depmap_lineage(cfg, log)
        Wcr, Wmeta, Wprim = p5.load_weights(cfg, lambda *a: None)
        crispr = {}
        for c in ctx_all:
            if c == "AD":
                crispr[c] = Wcr[Wprim]
            elif pan is not None:
                crispr[c] = lin.get(c, pan)
        G["crispr"] = {}
        for d in self.D:
            parts = [crispr.get(c) for c in d["context"].split("+") if crispr.get(c) is not None]
            if parts:
                v = pd.concat(parts, axis=1).mean(axis=1)
                v = v / v.std()
                G["crispr"][d["context"]] = v.reindex(GI).fillna(0).values.astype(np.float32)
        G["prior"] = {}
        for d in self.D:
            cnt = pd.Series(0.0, index=GI)
            for c in d["context"].split("+"):
                rx = PRIOR_RX.get(c)
                if not rx:
                    continue
                for lib, nm, g in prior:
                    if re.search(rx, nm, re.I):
                        cnt[cnt.index.isin(list(g))] += 1
            if (cnt > 0).sum() >= 20:
                G["prior"][d["context"]] = cnt.values.astype(np.float32)
        # expression and engagement contexts
        expr_ctx, eng_ctx = {}, {}
        tc = {d["context"]: d for d in self.D if d["name"].startswith("TCGA-")}
        for c, d in tc.items():
            if d.get("mrna") is None:
                continue
            tum = (d["P"].tumour == 1).values & d["mrna"].notna().all(axis=1).values
            mm = d["mrna"][tum]
            expr_ctx[c] = mm.mean(axis=0).reindex(GI).fillna(0).clip(lower=0)
        L = rosmap_logcpm(cfg, log)
        ad_eng_src = None
        if L is not None:
            expr_ctx["AD"] = L.mean(axis=0).reindex(GI).fillna(0).clip(lower=0)
            sq = next((x for x in self.C if x["short"] == "ROSMAP_SEQ_all"), None)
            if sq is not None:
                ids = pd.Index(np.asarray(sq["indiv"]).astype(str))
                common = [i for i in ids if i in L.index]
                if len(common) >= 60:
                    ad_eng_src = (sq["X"].iloc[[ids.get_loc(i) for i in common]], L.loc[common])
        G["expr"] = {}
        for d in self.D:
            parts = [expr_ctx[c] for c in d["context"].split("+") if c in expr_ctx]
            if parts:
                G["expr"][d["context"]] = pd.concat(parts, axis=1).mean(axis=1).values.astype(np.float32)
        for d in self.D:
            d["kidx"] = np.array([kpos[k] for k in d["X"].columns])
            d["kidx_names"] = np.array(list(d["X"].columns))
            d["Xv"] = d["X"].values.astype(np.float64)
        G["engage_own"], G["engage_ctx"] = {}, {}
        for c, d in tc.items():
            if d.get("mrna") is None:
                continue
            tum = np.where((d["P"].tumour == 1).values & d["mrna"].notna().all(axis=1).values)[0]
            if len(tum) < 60:
                continue
            f = np.zeros(len(d["Xv"]), int)
            f[self.rng.permutation(len(f))[: len(f) // 2]] = 1
            d["engage_folds"] = f
            for rs, tag in ((tum, "full"), (np.intersect1d(tum, np.where(f == 0)[0]), 0),
                            (np.intersect1d(tum, np.where(f == 1)[0]), 1)):
                for T in A:
                    w_ = engagement_weights(d["Xv"], d["kidx"], A[T], d["mrna"], GI, rs)
                    if tag == "full":
                        G["engage_ctx"][(T, c)] = w_
                    else:
                        G["engage_own"].setdefault((T, d["name"]), [None, None])[tag] = w_
        for k_, v_ in list(G["engage_own"].items()):
            G["engage_own"][k_] = (v_[1], v_[0])  # rows in fold 0 are scored with weights from fold 1, and vice versa
        self.log(f"engagement weights: {len(G['engage_ctx'])} tissue contexts, {len(G['engage_own'])} cross-fitted")
        for T in A:
            if ad_eng_src is not None:
                Xs, Ls = ad_eng_src
                ki = np.array([kpos[k] for k in Xs.columns if k in kpos])
                Xv = Xs[[k for k in Xs.columns if k in kpos]].values.astype(float)
                G["engage_ctx"][(T, "AD")] = engagement_weights(Xv, ki, A[T], Ls, GI, np.arange(len(Xv)))
        for d in self.D:
            for c in [d["context"]]:
                if "+" in c:
                    for T in A:
                        parts = [G["engage_ctx"].get((T, cc)) for cc in c.split("+")]
                        parts = [p for p in parts if p is not None]
                        if parts:
                            G["engage_ctx"][(T, c)] = np.mean(parts, axis=0).astype(np.float32)
        # outcome specs, mRNA and protein layers
        for d in self.D:
            d["specs"] = prep6(d["specs"], len(d["X"]))
            for layer in ("mrna", "rppa"):
                Mx = d.get(layer)
                if Mx is None:
                    continue
                rows = np.where(Mx.notna().all(axis=1).values & (d["P"].tumour == 1).values)[0] if "tumour" in d["P"] \
                    else np.where(Mx.notna().all(axis=1).values)[0]
                if len(rows) < 40:
                    continue
                gi = pd.Index(Mx.columns).get_indexer(GI)
                has = gi >= 0
                Z = np.zeros((len(Mx), len(GI)), np.float32)
                Z[np.ix_(rows, np.where(has)[0])] = zcols(Mx.values[rows][:, gi[has]])
                d[layer + "_z"], d[layer + "_has"], d[layer + "_rows"] = Z, has, rows
                Cv = d["P"][["age", "female"]].iloc[rows].apply(pd.to_numeric, errors="coerce")
                Cv = Cv.fillna(Cv.median())
                d[layer + "_Q"], _ = np.linalg.qr(np.column_stack([np.ones(len(rows)), Cv.values]))
        # ML columns: Hallmark + KEGG, random groups matched by bin
        cols = np.where(np.isin(gs.collection.values, ML_COLLS))[0]
        G["ml_cols"] = cols
        G["ml_rand"] = {}
        for T in A:
            rb, rbx = G["rb_real"][T], G["rb_rand"][T]
            pick = []
            for j in cols:
                cand = np.where(rbx == rb[j])[0]
                if len(cand):
                    pick.append(len(gs) + int(self.rng.choice(cand)))
            G["ml_rand"][T] = np.array(pick)
        G["datasets"] = self.D
        G["ml_max_n"] = int(cfg.get("ml_max_n", 1500))
        _G.clear()
        _G.update(G)
        self.GI, self.keys_all = GI, keys_all
        wrows = []
        for W in WEIGHTS:
            for d in self.D:
                w = None
                for T in A:
                    w = _weights_for(d, T, W)
                    if w is not None:
                        break
                v = w[0] if isinstance(w, tuple) else w
                wrows.append(dict(weight=W, dataset=d["name"], context=d["context"], available=v is not None,
                                  n_nonzero=int((v != 0).sum()) if v is not None else 0,
                                  crossfitted=isinstance(w, tuple)))
        self.tsv(pd.DataFrame(wrows), "W0_weight_availability.tsv")
        # how similar are the weighting methods? (rank correlation over genes, one context per tissue)
        sim = []
        for d in self.D[:: max(1, len(self.D) // 12)]:
            vec = {}
            for W in WEIGHTS:
                w = _weights_for(d, G["T"][0], W)
                if w is not None:
                    vec[W] = w[0] if isinstance(w, tuple) else w
            for a in vec:
                for b in vec:
                    if a < b:
                        m = (vec[a] != 0) | (vec[b] != 0)
                        sim.append(dict(dataset=d["name"], weight_a=a, weight_b=b,
                                        spearman=c3.spearman(vec[a][m], vec[b][m])[0]))
        self.tsv(pd.DataFrame(sim), "W1_weight_method_similarity.tsv")
        log(f"prepared: {len(self.D)} datasets x {len(A)} target models x {len(WEIGHTS)} weights x {len(gs)} groups")

    def T_safe_name(self):
        newest = getattr(self.eng, "newest_mtb", None)
        for k in ([f"mtb_{newest}_strong"] if newest else []) + [s for s in self.sources if s.endswith("_strong")]:
            if k in self.eng.src:
                return k
        return self.sources[0]

    # ------------------------------------------------------------------------------------------------ grid
    def grid6(self):
        G = _G
        jobs = [(di, ti, wi) for di in range(len(self.D)) for ti in range(len(G["T"])) for wi in range(len(G["W"]))]
        nw = int(self.cfg.get("workers", max(1, min(32, (os.cpu_count() or 2) // 4))))
        rows, eng, tops, self.keepz, done = [], [], [], {}, set()
        t0 = time.time()
        self.log(f"grid: {len(jobs)} dataset x target model x weight jobs on {nw} processes")

        def collect(di, ti, wi, out):
            if out is None:
                return
            rows.extend(out["rows"])
            eng.extend(out["eng"])
            key = (self.D[di]["name"], G["T"][ti], G["W"][wi])
            self.keepz[key] = out["keepz"]
            tops.extend(out["tops"])

        if nw > 1:
            try:
                with mp.get_context("fork").Pool(nw) as pool:
                    for n, (di, ti, wi, out) in enumerate(pool.imap_unordered(_grid_job, jobs, chunksize=1)):
                        collect(di, ti, wi, out)
                        done.add((di, ti, wi))
                        if n % 50 == 0:
                            self.log(f"  grid {n + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
            except Exception as e:  # noqa: BLE001
                self.log(f"  worker pool failed ({e}); continuing in this process")
        for j in [j for j in jobs if j not in done]:
            collect(*_grid_job(j))
        self.A1 = pd.DataFrame(rows)
        self.E1 = pd.DataFrame(eng)
        self.tsv(self.A1, "A1_association_summary.tsv.gz")
        self.tsv(self.E1, "E1_engagement_summary.tsv")
        self.TOP = pd.DataFrame(tops)
        self.tsv(self.TOP, "A2_top_groups.tsv.gz")

    # ------------------------------------------------------------------------------------------------ tables
    def tables6(self):
        # tissue vs serum replication (same cancer, same target model and weight)
        rows = []
        tz = {k: v for k, v in self.keepz.items()}
        for d in self.D:
            if d["tissue"] != "serum" or d["context"] == "AD":
                continue
            codes = d["context"].split("+")
            for (dn, T, W), zz in tz.items():
                if dn != d["name"] or "cancer_vs_noncancer" not in zz:
                    continue
                zs = zz["cancer_vs_noncancer"]
                for c in codes:
                    t = tz.get((f"TCGA-{c}", T, W), {})
                    if "tumour_vs_normal" not in t:
                        continue
                    zt = t["tumour_vs_normal"]
                    m = np.isfinite(zs) & np.isfinite(zt)
                    if m.sum() < 50:
                        continue
                    rows.append(dict(serum=d["name"], tissue=f"TCGA-{c}", target_model=T, weight=W, n_groups=int(m.sum()),
                                     spearman=c3.spearman(zs[m], zt[m])[0]))
        self.R1 = pd.DataFrame(rows)
        self.tsv(self.R1, "R1_tissue_vs_serum_replication.tsv")
        # AD brain: NanoString vs sequencing (different people) and meta-analysis
        rows = []
        for (dn, T, W), zz in tz.items():
            if dn != "AD-brain-ROSMAP_NS":
                continue
            other = tz.get(("AD-brain-ROSMAP_SEQ_new", T, W), {})
            for o in ("AD_vs_CTRL", "braak", "mmse_lv"):
                if o in zz and o in other:
                    m = np.isfinite(zz[o]) & np.isfinite(other[o])
                    rows.append(dict(pair="ROSMAP_NS vs ROSMAP_SEQ_new", outcome=o, target_model=T, weight=W,
                                     n_groups=int(m.sum()), spearman=c3.spearman(zz[o][m], other[o][m])[0]))
        self.R2 = pd.DataFrame(rows)
        self.tsv(self.R2, "R2_AD_brain_replication.tsv")

    # ------------------------------------------------------------------------------------------------ ML
    def ml6(self):
        G = _G
        tasks = [(di, si) for di, d in enumerate(self.D) for si, sp in enumerate(d["specs"])
                 if not (sp["kind"] == "binary" and min((sp["y"] == 0).sum(), (sp["y"] == 1).sum()) < 20)]
        nw = int(self.cfg.get("workers", 8))
        out, done = [], set()
        t0 = time.time()
        self.log(f"ML: {len(tasks)} dataset x outcome tasks")
        try:
            with mp.get_context("fork").Pool(nw) as pool:
                for n, res in enumerate(pool.imap_unordered(_ml_job, tasks, chunksize=1)):
                    out += res
                    if res:
                        done.add((res[0]["dataset"], res[0]["outcome"]))
                    if n % 20 == 0:
                        self.log(f"  ML {n + 1}/{len(tasks)} ({time.time() - t0:.0f}s)")
        except Exception as e:  # noqa: BLE001
            self.log(f"  ML pool failed ({e}); continuing in this process")
        for di, si in tasks:
            if (self.D[di]["name"], self.D[di]["specs"][si]["name"]) not in done:
                out += _ml_job((di, si))
        M1 = pd.DataFrame(out)
        self.tsv(M1.drop(columns=["folds"]), "M1_ml_performance.tsv")
        rows = []
        for (dn, o), d in M1.groupby(["dataset", "outcome"]):
            fl = {r.feature_set: np.array([np.nan if v is None else v for v in json.loads(r.folds)]) for r in d.itertuples()}
            n = int(d.n.iloc[0])
            for fs, v in fl.items():
                if not fs.startswith(("groups|", "raw+groups|")):
                    continue
                _, T, W = fs.split("|")
                refs = {"covariates": fl.get("covariates"), "raw_miRNA": fl.get("raw_miRNA"),
                        "miRNA_PCs": fl.get("miRNA_PCs"), "random_groups": fl.get(f"random_groups|{T}|UNIFORM")}
                for rn, rv in refs.items():
                    if rv is None:
                        continue
                    dlt, pv = nb_test(v - rv, 0.8 * n, 0.2 * n)
                    rows.append(dict(dataset=dn, context=d.context.iloc[0], tissue=d.tissue.iloc[0], outcome=o,
                                     kind=d.kind.iloc[0], feature_set=fs.split("|")[0], target_model=T, weight=W,
                                     reference=rn, delta=dlt, p=pv, metric=d.metric.iloc[0]))
        self.M2 = pd.DataFrame(rows)
        self.tsv(self.M2, "M2_ml_gain_vs_references.tsv")

    # ------------------------------------------------------------------------------------------------ league table
    def league(self):
        rows = []
        A1 = self.A1
        for (T, W), d in A1.groupby(["target_model", "weight"]):
            per = d.groupby(["dataset", "outcome"]).agg(any_both=("any_both", "max"), n_tested=("n_robust_tested", "sum"),
                                                        n_rob=("n_robust", "sum")).reset_index()
            r = dict(target_model=T, weight=W, n_dataset_outcomes=len(per),
                     pct_with_specific_hit=100 * per.any_both.mean(),
                     pct_hits_robust_to_single_miRNA=100 * per.n_rob.sum() / max(per.n_tested.sum(), 1))
            e = self.E1[(self.E1.target_model == T) & (self.E1.weight == W)] if len(self.E1) else pd.DataFrame()
            for layer in ("mrna", "rppa"):
                ee = e[e.layer == layer] if len(e) else e
                if len(ee):
                    r[f"{layer}_mean_r_minus_random"] = float((ee.mean_r - ee.mean_r_random).mean())
                    r[f"{layer}_pct_datasets_more_negative_than_random"] = float(100 * (ee.groupby("dataset").apply(
                        lambda x: (x.mean_r - x.mean_r_random).mean() < 0)).mean())
            if hasattr(self, "R1") and len(self.R1):
                rr = self.R1[(self.R1.target_model == T) & (self.R1.weight == W)]
                r["tissue_serum_median_spearman"] = float(rr.spearman.median()) if len(rr) else np.nan
            if hasattr(self, "M2") and len(self.M2):
                m = self.M2[(self.M2.target_model == T) & (self.M2.weight == W) & (self.M2.feature_set == "groups")]
                for ref in ("raw_miRNA", "random_groups", "miRNA_PCs", "covariates"):
                    mm = m[m.reference == ref]
                    if len(mm):
                        r[f"ml_median_gain_vs_{ref}"] = float(mm.delta.median())
                        r[f"ml_pct_sig_better_than_{ref}"] = float(100 * ((mm.delta > 0) & (mm.p < 0.05)).mean())
                mc = self.M2[(self.M2.target_model == T) & (self.M2.weight == W) & (self.M2.feature_set == "raw+groups")
                             & (self.M2.reference == "raw_miRNA")]
                if len(mc):
                    r["ml_median_gain_raw_plus_groups_vs_raw"] = float(mc.delta.median())
                    r["ml_pct_sig_raw_plus_groups_better"] = float(100 * ((mc.delta > 0) & (mc.p < 0.05)).mean())
            rows.append(r)
        L1 = pd.DataFrame(rows)
        self.tsv(L1, "L1_league_table_target_model_x_weight.tsv")
        self.L1 = L1
        by = []
        for (ctx, W), d in A1.groupby(["context", "weight"]):
            per = d.groupby(["dataset", "outcome", "target_model"]).any_both.max()
            by.append(dict(context=ctx, weight=W, pct_with_specific_hit=100 * per.mean(), n=len(per)))
        self.tsv(pd.DataFrame(by), "L2_specific_hits_by_disease_and_weight.tsv")

    # ------------------------------------------------------------------------------------------------ figures and report
    def figures6(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        L1 = self.L1
        mets = [c for c in L1.columns if c not in ("target_model", "weight", "n_dataset_outcomes")]
        if len(L1):
            fig, axes = plt.subplots(1, len(mets), figsize=(2.3 * len(mets) + 1, 0.35 * len(L1) + 2), sharey=True)
            axes = np.atleast_1d(axes)
            lab = [f"{a} | {b}" for a, b in zip(L1.target_model, L1.weight)]
            for ax, m in zip(axes, mets):
                v = L1[m].values.astype(float)
                ax.barh(range(len(v)), np.nan_to_num(v), color=["C0" if x >= 0 else "C3" for x in np.nan_to_num(v)])
                ax.set_title(m.replace("_", " "), fontsize=6)
                ax.tick_params(labelsize=6)
                if m.startswith("pct_with_specific"):
                    ax.axvline(5, color="k", lw=0.6, ls="--")
            axes[0].set_yticks(range(len(lab)))
            axes[0].set_yticklabels(lab, fontsize=6)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F1_league_table.png"), dpi=150)
            plt.close(fig)
        if hasattr(self, "M2") and len(self.M2):
            m = self.M2[(self.M2.feature_set == "groups") & (self.M2.reference.isin(["raw_miRNA", "random_groups"]))]
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
            for ax, ref in zip(axes, ("raw_miRNA", "random_groups")):
                mm = m[m.reference == ref]
                data = [mm[mm.weight == W].delta.dropna().values for W in WEIGHTS]
                ax.boxplot([x if len(x) else [np.nan] for x in data], showfliers=False)
                ax.set_xticks(range(1, len(WEIGHTS) + 1))
                ax.set_xticklabels(WEIGHTS)
                ax.axhline(0, color="k", lw=0.6)
                ax.set_title(f"gain of group scores over {ref.replace('_', ' ')}", fontsize=9)
                ax.tick_params(axis="x", rotation=30, labelsize=7)
            axes[0].set_ylabel("difference in AUC / C-index / Spearman (cross-validated)")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F2_ml_gain_by_weight.png"), dpi=150)
            plt.close(fig)
        if len(self.E1):
            e = self.E1[self.E1.layer == "mrna"].assign(diff=lambda x: x.mean_r - x.mean_r_random)
            fig, ax = plt.subplots(figsize=(7, 4))
            data = [e[e.weight == W].groupby("dataset")["diff"].mean().values for W in WEIGHTS]
            ax.boxplot([x if len(x) else [np.nan] for x in data], showfliers=False)
            ax.set_xticks(range(1, len(WEIGHTS) + 1))
            ax.set_xticklabels(WEIGHTS)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_ylabel("score-mRNA r, real minus random groups\n(negative = targets are lower when score is higher)")
            ax.tick_params(axis="x", rotation=30, labelsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F3_engagement_by_weight.png"), dpi=150)
            plt.close(fig)

    def report6(self):
        L = [f"# miRBurden phase 6 (v{VERSION})", "", "```", json.dumps(PLAN6, indent=1), "```", "", "## Steps", ""]
        L += [f"- {k}: {v}" for k, v in self.summary.get("steps", {}).items()]
        if hasattr(self, "L1") and len(self.L1):
            L += ["", "## League table (target model x weight)", "", "```", self.L1.round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_phase6.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_phase6.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.load6()
        self.step("prepare", self.prepare)
        self.step("grid", self.grid6)
        if hasattr(self, "A1"):
            self.step("tables", self.tables6)
            self.step("ml", self.ml6)
            self.step("league", self.league)
            self.step("figures", self.figures6)
        self.step("report", self.report6)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# ======================================================================================================== self-test
def selftest6(out, log):
    os.makedirs(out, exist_ok=True)
    res = dict(p5.selftest5(out, lambda *a: None))
    res = {f"phase5_{k}": v for k, v in res.items()}
    rng = np.random.default_rng(6)
    # Cox score test vs statsmodels PHReg Wald z (single covariate)
    import statsmodels.api as sm
    n = 400
    x = rng.normal(size=n)
    t = rng.exponential(np.exp(-0.4 * x))
    c = rng.exponential(2, n)
    e = (t <= c).astype(float)
    tt = np.minimum(t, c)
    z, b = cox_score_z(((x - x.mean()) / x.std())[:, None], tt, e)
    fit = sm.PHReg(tt, (x - x.mean()) / x.std(), status=e, ties="breslow").fit()
    res["cox_score_z_matches_phreg"] = bool(abs(z[0] - fit.params[0] / fit.bse[0]) < 0.35)
    res["cox_one_step_hr_close"] = bool(abs(b[0] - fit.params[0]) < 0.06)
    beta = cox_ridge(((x - x.mean()) / x.std())[:, None], tt, e, 1e-6)
    res["cox_ridge_matches_phreg"] = bool(abs(beta[0] - fit.params[0]) < 0.02)
    res["cindex_sensible"] = bool(cindex(tt, e, x) > 0.6)
    # engagement weights find the genes a miRNA represses
    n, m, G = 300, 20, 400
    X = rng.lognormal(3, 0.7, (n, m))
    A = (rng.random((m, G)) < 0.1).astype(np.float32)
    true = np.zeros(G, bool)
    true[:80] = True
    A[0, :80] = 1
    base = rng.normal(5, 1, (n, G))
    mr = base - 0.8 * np.log1p(X @ A) * true + rng.normal(0, 0.3, (n, G))
    mrna = pd.DataFrame(mr, columns=[f"G{i}" for i in range(G)])
    w = engagement_weights(X, np.arange(m), A, mrna, pd.Index(mrna.columns), np.arange(n), n_pc=2)
    res["engagement_weights_find_repressed_genes"] = bool(w[true].mean() > 3 * w[~true].mean())
    # Nadeau-Bengio: no difference -> large p; consistent difference -> small p
    d0 = rng.normal(0, 0.02, 15)
    d1 = rng.normal(0.05, 0.02, 15)
    res["nb_test_null"] = bool(nb_test(d0, 400, 100)[1] > 0.05)
    res["nb_test_effect"] = bool(nb_test(d1, 400, 100)[1] < 0.05)
    res["stage_parsing"] = bool(stage_num("Stage IIIB") == 3 and stage_num("Stage IV") == 4 and stage_num("Stage I") == 1
                                and np.isnan(stage_num("[Not Available]")) and stage_num("Stage: 2") == 2)
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool))
    with open(os.path.join(out, "selftest_phase6.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"phase-6 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--project", required=True)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    b.add_argument("--project", required=True)
    b.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "selftest":
        log = mb.Log(os.path.join(args.out, "selftest_phase6.log"))
        return 0 if selftest6(args.out, log)["passed"] else 2
    if args.cmd == "fetch":
        log = mb.Log()
        fetch6(args.project, log)
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase6")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase6.log"))
    log(f"miRBurden phase 6 v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_phase6")
    for ov in ("config_phase2_overrides.json", "config_phase6_overrides.json"):
        p = os.path.join(args.project, ov)
        if os.path.exists(p):
            cfg.update(json.load(open(p)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_phase6.json"), "w") as fh:
        json.dump(dict(PLAN6, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Phase6(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
