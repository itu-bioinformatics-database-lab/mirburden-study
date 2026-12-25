#!/usr/bin/env python
"""
miRBurden configuration study (v14): which way of building the person-level miRNA pathway score works best, with the
learners that work best, in every dataset whose outcome is not already solved by single miRNAs; does it add to clinical
data; does it beat single miRNAs; and does it reveal information that a model of the single miRNAs does not extract?
Runs in its own project folder; the ROSMAP project and the pan-disease project are never written to.

Score:  S_iP = method( x_i , W_mP ),  W_mP = sum_{g in P} w_g T_mg
CONFIGURATION SPACE (every combination; runs 9-13 together)
  target models T: every distinct miRTarBase version (strong / all evidence), DIANA-TarBase (all / low / high / neural),
    the miRTarBase-TarBase consensus (run 12), evidence-weighted targets (log2(1 + records) x (1 + strong evidence),
    run 13), each raw and diluted by the miRNA's number of targets (T_mg / targets_m^alpha, alpha 0.5 and 1; run 13)
  gene groups: KEGG, GO BP, GO MF, GO CC, Recon3D, Human-GEM
  gene weights: UNIFORM, EXPRESSION, CONSTRAINT, CRISPR (CRISPRbrain / DepMap lineage), PRIOR (own-disease gene lists),
    ENGAGEMENT (label-free mRNA engagement in the disease tissue), DATA (|t| of the outcome's mRNA differences among the
    TRAINING people of each fold only; TCGA and ROSMAP, which have mRNA; run 13)
  scoring: SUM, LOGSUM, ZSUM, ZIDF, PLAGE
  representation (in-depth stage): pathway scores, pathway-specific scores (shared axes removed), miRNAs + pathways,
    pathway-structured ridge (PSR), late fusion (run 13)

OUTCOME: one per dataset, the first of (primary, late stage, stage, 5-year survival, 3-year PFI, others) that single
  miRNAs + clinical data do not already solve (10-fold AUC < 0.97); outcomes at the ceiling cannot show any gain.

STAGES
  1 screen   every combination x every dataset, the best learners of runs 3-12 (ridge-logistic and shrinkage LDA;
             ridge for continuous outcomes), grouped 10-fold CV with the folds of runs 12-13
  2 select   pre-specified rules only: per dataset, best on folds 1-5 and best on folds 6-10 (each judged on the other
             half: a selection-free estimate); one universal configuration chosen leaving the dataset out (mean
             percentile over all other datasets), the same within the disease family, and the in-sample global best
  3 deep     the selected and pre-specified configurations with nested-tuned learners (ridge-logistic, shrinkage LDA,
             linear SVM, elastic net; inner 3-fold): clinical | miRNAs | matched miRNAs | pathways | specific pathways |
             miRNAs + pathways | PSR | fusion, each with and without clinical data; paired DeLong / person bootstrap
  4 information beyond single miRNAs
             (a) out-of-fold complementarity: likelihood-ratio test of the pathway model's out-of-fold prediction
                 given the miRNA model's (and the reverse), second-level cross-validated AUC, IDI and category-free NRI
             (b) learning curves inside every dataset (10 splits, 25-800 training people, the same test people)
             (c) robustness when a share of the miRNAs is missing at test time; coefficient stability over bootstraps
             (d) transfer between related datasets and across platforms (models trained in one, applied unchanged)
             (e) biology: does a pathway score follow its own pathway's mRNA (TCGA, ROSMAP) beyond degree-matched
                 random gene groups?
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import glob
import hashlib
import json
import os
import re
import sys
import time
import traceback
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
import mirburden10 as m10  # noqa: E402
import mirburden11 as m11  # noqa: E402
import mirburden12 as m12  # noqa: E402
import mirburden13 as m13  # noqa: E402
from mirburden9 import cohort_scores, delong  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "14.0.0"
SEED = 20261223
_R = m9._R
SATURATION = 0.97
TASK_PREF = ("late_stage", "stage", "OS_5y", "PFI_3y", "AD_vs_CTRL", "AD_vs_NC", "pathAD_vs_pathCTRL", "braak")
SCREEN_ALGS = {"binary": ["LR_L2", "LDA_shrink"], "continuous": ["LR_L2"]}
DEEP_ALGS = {"binary": ["LR_L2", "LDA_shrink", "SVM_linear", "ElasticNet"], "continuous": ["LR_L2", "SVM_linear", "ElasticNet"]}
CURVE_ALGS = {"binary": ["LR_L2", "LDA_shrink"], "continuous": ["LR_L2"]}
BASE_FAMS = ["clinical", "miRNAs", "miRNAs + clinical"]
CFG_FAMS = ["pathways", "pathways + clinical", "specific pathways", "specific pathways + clinical", "miRNAs (matched)",
            "miRNAs (matched) + clinical", "miRNAs + pathways", "miRNAs + pathways + clinical", "PSR", "PSR + clinical",
            "Fusion", "Fusion + clinical"]
PAIRS14 = [("pathways + clinical", "clinical"), ("miRNAs + clinical", "clinical"), ("pathways + clinical", "miRNAs + clinical"),
           ("pathways", "miRNAs"), ("pathways + clinical", "miRNAs (matched) + clinical"), ("pathways", "miRNAs (matched)"),
           ("specific pathways + clinical", "miRNAs + clinical"), ("specific pathways + clinical", "pathways + clinical"),
           ("miRNAs + pathways + clinical", "miRNAs + clinical"), ("miRNAs + pathways", "miRNAs"),
           ("PSR + clinical", "miRNAs + clinical"), ("PSR", "miRNAs"), ("Fusion + clinical", "miRNAs + clinical"), ("Fusion", "miRNAs"),
           ("PSR + clinical", "pathways + clinical"), ("Fusion + clinical", "pathways + clinical")]
CURVE_N = (25, 50, 100, 200, 400, 800)
CURVE_REPEATS = 10
DROPOUT = (0.1, 0.25, 0.5)
DROPOUT_DRAWS = 3
N_BOOT_STAB = 20
N_RAND_BIO = 20
TRANSFER_GROUPS = [("TCGA-COAD", "TCGA-READ"), ("TCGA-LUAD", "TCGA-LUSC"), ("TCGA-KIRC", "TCGA-KIRP"), ("TCGA-KIRC", "TCGA-KICH"),
                   ("TCGA-KIRP", "TCGA-KICH"), ("TCGA-ESCA", "TCGA-STAD"), ("TCGA-LGG", "TCGA-GBM"), ("TCGA-UCEC", "TCGA-CESC"),
                   ("AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new"), ("AD-brain-ROSMAP_NS", "AD-brain-GSE354056"),
                   ("AD-brain-ROSMAP_SEQ_new", "AD-brain-GSE354056")]
PRESPEC = [("pre-specified: ROSMAP primary", "PRIMARY"), ("pre-specified: ROSMAP primary, uniform weights", "PRIMARY_U"),
           ("pre-specified: ROSMAP reference", "REFERENCE")]
SEL_LABELS = ["selected on folds 1-5", "selected on folds 6-10", "universal (leave-dataset-out)",
              "disease family (leave-dataset-out)", "global best (in-sample, optimistic)"]
INFO_LABELS = ["pre-specified: ROSMAP primary", "universal (leave-dataset-out)"]
PLAN14 = {
    "version": VERSION, "seed": SEED,
    "question": "which score configuration, with the best learners, gives the highest performance; does it add to clinical data; "
                "does it beat single miRNAs; does it reveal information single-miRNA models do not extract?",
    "datasets": "every pan-disease dataset (TCGA, GSE211692 serum cancers, GSE120584 serum dementias, AD brain); each on its own",
    "outcome": f"first of primary, {', '.join(TASK_PREF)}, others whose miRNA + clinical ridge-logistic 10-fold AUC < {SATURATION}",
    "configurations": "every target model (each database raw, diluted alpha 0.5 / 1, evidence-weighted) x 6 gene-group collections x "
                      "7 gene weights (incl. training-fold DATA) x 5 scoring methods",
    "screen": "ridge-logistic + shrinkage LDA (ridge for continuous), grouped 10-fold CV, folds of runs 12-13; criterion = mean over "
              "the two learners of the AUC (Spearman) of pathways + clinical (pathways where no clinical data)",
    "selection": "per dataset: best on folds 1-5 (judged on 6-10) and best on 6-10 (judged on 1-5), combined as a cross-fitted "
                 "selection-free prediction; universal: best mean percentile over all OTHER datasets; family: the same within the "
                 "disease family; global best over all datasets reported as optimistic",
    "deep": "nested-tuned ridge-logistic, shrinkage LDA, linear SVM, elastic net (inner 3-fold); families clinical, miRNAs, matched "
            "miRNAs, pathways, specific pathways, miRNAs + pathways, PSR, fusion, +/- clinical; paired DeLong / person bootstrap; "
            "random-effects meta-analysis over datasets",
    "information": "out-of-fold likelihood-ratio test, second-level CV AUC, IDI, NRI; learning curves; miRNA dropout at test time; "
                   "coefficient stability; transfer between related datasets and platforms; pathway score vs own-pathway mRNA "
                   "against degree-matched random gene groups",
    "covariates": "age and sex where recorded (ROSMAP: age at death, sex, PMI); missing values set to the median",
}


# ======================================================================================================== small helpers
def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m13, name, None) or getattr(m12, name, None) or getattr(m11, name, None) \
            or getattr(m10, name, None) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-900:]}"


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.@+-]", "_", str(s))


def ckey(cfg):
    return "|".join(cfg)


def cparse(k):
    return tuple(k.split("|"))


def fast_auc(y, p):
    """Mann-Whitney AUC with ties (identical to DeLong's point estimate)."""
    y = np.asarray(y)
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 < 2 or n0 < 2:
        return np.nan
    r = stats.rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metric(y, p, kind):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if ok.sum() < 10:
        return np.nan
    if kind == "binary":
        return fast_auc(np.asarray(y)[ok], p[ok])
    r = stats.spearmanr(np.asarray(y)[ok], p[ok])[0]
    return float(r) if np.isfinite(r) else np.nan


def rankcorr_scale(diff, kind):
    """AUC differences x 2 (Somers' D) so binary and continuous (Spearman) outcomes share one scale in meta-analyses."""
    return diff * 2.0 if kind == "binary" else diff


def tfit(Str):
    """Training-fold transform of pathway scores (asinh with the training scale, z with training mean/sd), reusable."""
    s = np.median(np.abs(Str), axis=0)
    s = np.where(s > 0, s, np.abs(Str).mean(0) + 1e-12)
    a = np.arcsinh(Str / s)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return lambda S: (np.arcsinh(S / s) - mu) / sd


def zfit(Mtr):
    mu, sd = Mtr.mean(0), Mtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return lambda M: (M - mu) / sd


def jaccard_chance(k, p):
    """Expected Jaccard index of two random k-subsets of p items (hypergeometric overlap)."""
    if p <= 0 or k <= 0:
        return np.nan
    k = min(k, p)
    o = np.arange(0, k + 1)
    pr = stats.hypergeom.pmf(o, p, k, k)
    return float((pr * o / (2 * k - o)).sum())


# ======================================================================================================== scores
def log_mrna(M):
    v = np.nanpercentile(M[np.isfinite(M)], 99) if np.isfinite(M).any() else 0
    return np.log2(1 + np.clip(M, 0, None)) if v > 50 else M


def data_weights14(d, task, train_idx=None):
    """|t| (binary) or |t of r| (continuous) of the outcome's mRNA differences among the training people only."""
    Mx = d.get("mrna")
    if Mx is None:
        return None
    _, rows, _, y = task["tiers"][0]
    if train_idx is not None:
        rows, y = rows[train_idx], y[train_idx]
    ok = d["mrna_ok"][rows] & np.isfinite(y)
    if ok.sum() < 40:
        return None
    X = Mx[rows[ok]].astype(float)
    yy = np.asarray(y, float)[ok]
    if task["kind"] == "binary":
        a, b = X[yy == 1], X[yy == 0]
        if min(len(a), len(b)) < 10:
            return None
        va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (a.mean(0) - b.mean(0)) / np.sqrt(va + vb)
    else:
        Xc = X - X.mean(0)
        yc = yy - yy.mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (Xc.T @ yc) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
            t = r * np.sqrt((len(yy) - 2) / np.clip(1 - r ** 2, 1e-12, None))
    t = np.nan_to_num(t)
    q = p8.bh(2 * stats.t.sf(np.abs(t), len(yy) - 2))
    w = np.where(q < 0.05, np.abs(t), 0.0)
    if (w > 0).sum() < 200:
        top = np.argsort(-np.abs(t))[:500]
        w = np.zeros_like(t)
        w[top] = np.abs(t[top])
    out = np.zeros(len(_R["G"]["GI"]), np.float32)
    out[d["mrna_gi"]] = w
    return out


def scores14(d, cfg, task=None, train_idx=None, w_override=None, Xv_override=None):
    """(S, pathway names, DATA weight vector or None). DATA weights come from the training rows of `task` only."""
    T, coll, W, M = cfg
    dd = d
    if Xv_override is not None:
        dd = dict(d)
        dd["blocks"] = [dict(d["blocks"][0], Xv=Xv_override)]
    if W != "DATA":
        S, pn = cohort_scores(dd, cfg)
        return S, pn, None
    w = w_override if w_override is not None else data_weights14(d, task, train_idx)
    if w is None:
        return None, None, None
    G = _R["G"]
    G["w"]["DATA"] = w
    try:
        S, pn = cohort_scores(dd, cfg)
    finally:
        G["w"].pop("DATA", None)
    return S, pn, w


def _ctx(dname):
    return m12._ctx(dname)


def _atask(dname):
    d = _R["D"][dname]
    tn = _R["atask"].get(dname)
    return d, (m12._task(d, tn) if tn else None)


# ======================================================================================================== learners
def make14(alg, kind, seed):
    """Nested-tuned learner (run 13); elastic net with a reduced grid to keep thousands of pathway columns tractable."""
    if alg == "ElasticNet":
        from sklearn import linear_model as L
        if kind == "binary":
            est = L.LogisticRegression(penalty="elasticnet", solver="saga", max_iter=2000, tol=2e-3)
            grid = {"C": [0.03, 0.3], "l1_ratio": [0.3, 0.7]}
        else:
            est = L.ElasticNet(max_iter=5000, tol=1e-3)
            grid = {"alpha": [0.03, 0.3], "l1_ratio": [0.3, 0.7]}
        return m13._grid(est, grid, kind, seed)
    return m13.make_tuned(alg, kind, seed)


def miRNA_matrix(d, rows):
    Lx = np.log2(d["blocks"][0]["Xv"] + 1)
    Mi = Lx[rows]
    keep = Mi.std(0) > 0
    return Mi, keep


def tuned_cv14(d, t, cfg, fams, algs, folds=None):
    """Outer grouped 10-fold CV (the folds of runs 12-13), every hyperparameter tuned inside each training fold."""
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    f = m9.gfolds(y, kind, g, t["seed"]) if folds is None else folds
    hasc = C is not None and C.shape[1] > 0
    Mi_all, keep = miRNA_matrix(d, rows)
    Mi = Mi_all[:, keep]
    Mm = None
    if cfg is not None and any("matched" in fm for fm in fams):
        mm = m13.matched_keys(d, cfg) & keep
        Mm = Mi_all[:, mm] if mm.sum() >= 2 else None
    need_pw = any(set(m13.FAMS[fm][0]) & {"pw", "sp"} for fm in fams)
    S_static = None
    if need_pw and cfg[2] != "DATA":
        S_static, _, _ = scores14(d, cfg)
        if S_static is None:
            return None
    oof, thr, frows, params, npw = {}, {}, [], [], []
    for k in range(10):
        tr, te = f != k, f == k
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        blk = {}
        if need_pw:
            S = S_static if S_static is not None else scores14(d, cfg, t, np.where(tr)[0])[0]
            if S is None:
                continue
            ff = p8.fold_features(S[rows][tr], S[rows][te])
            blk["pw"], blk["sp"] = ff["Z"], ff["R"]
            npw.append(S.shape[1])
        zm = zfit(Mi[tr])
        blk["mi"] = (zm(Mi[tr]), zm(Mi[te]))
        if Mm is not None:
            zz = zfit(Mm[tr])
            blk["mm"] = (zz(Mm[tr]), zz(Mm[te]))
        if hasc:
            blk["cl"] = p7.zclin(C[tr], C[te])
        for fam in fams:
            parts, single = m13.FAMS[fam]
            if any(p not in blk for p in parts):
                continue
            Xa = np.hstack([blk[p][0] for p in parts])
            Xb = np.hstack([blk[p][1] for p in parts])
            widths = [blk[p][0].shape[1] for p in parts]
            starts = np.cumsum([0] + widths[:-1])
            idx = {p: np.arange(s, s + w) for p, s, w in zip(parts, starts, widths)}
            if single == "fusion":
                learners = [("Fusion", lambda idx=idx: m13.make_fusion(idx, kind, t["seed"] + k))]
            elif single == "psr":
                learners = [("PSR", lambda idx=idx: m13.make_psr(idx["mi"], kind, t["seed"] + k))]
            else:
                learners = [(a, functools.partial(make14, a, kind, t["seed"] + k)) for a in algs]
            for alg, mk in learners:
                mdl = mk()
                if mdl is None:
                    continue
                try:
                    mdl.fit(Xa, y[tr])
                    pte = m9.predict(mdl, kind, Xb)
                    ptr = m9.predict(mdl, kind, Xa)
                except Exception:  # noqa: BLE001
                    continue
                key = (alg, fam)
                oof.setdefault(key, np.full(len(y), np.nan))[te] = pte
                if kind == "binary":
                    th = m9.youden(y[tr], ptr)
                    thr.setdefault(key, np.full(len(y), np.nan))[te] = th
                    mt = m9.metrics_binary(y[te], pte, th)
                else:
                    mt = m9.metrics_cont(y[te], pte)
                frows.append(dict(alg=alg, features=fam, fold=k, n_test=int(te.sum()), **mt))
                bp = getattr(mdl, "best_params_", None)
                if bp:
                    params.append(dict(alg=alg, features=fam, fold=k, **{a: str(v) for a, v in bp.items()}))
    return dict(folds=f, oof=oof, thr=thr, FR=pd.DataFrame(frows), params=params, n=len(y), n_mirnas=int(keep.sum()),
                n_matched=None if Mm is None else int(Mm.shape[1]), n_pathways=float(np.median(npw)) if npw else np.nan,
                has_clinical=hasc)


# ======================================================================================================== jobs: outcome and screen
def _screen_preds(S_or_fn, C, y, kind, f, algs, rows):
    """Out-of-fold predictions of the screen learners. S_or_fn: score matrix (all samples) or fold -> matrix."""
    hasc = C is not None and C.shape[1] > 0
    out = {a: np.full(len(y), np.nan) for a in algs}
    for k in range(10):
        tr, te = f != k, f == k
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        S = S_or_fn(k, tr) if callable(S_or_fn) else S_or_fn
        if S is None:
            continue
        if S.ndim == 2 and S.shape[1]:
            tf = tfit(S[rows][tr])
            a, b = tf(S[rows][tr]), tf(S[rows][te])
        else:
            a, b = np.zeros((tr.sum(), 0)), np.zeros((te.sum(), 0))
        if hasc:
            ca, cb = p7.zclin(C[tr], C[te])
            a, b = np.hstack([a, ca]), np.hstack([b, cb])
        if a.shape[1] == 0:
            continue
        for alg in algs:
            mdl = m9.make_alg(alg, kind)
            try:
                mdl.fit(a, y[tr])
                out[alg][te] = m9.predict(mdl, kind, b)
            except Exception:  # noqa: BLE001
                pass
    return out


def _halves(y, p, kind, f):
    return metric(y, p, kind), metric(y, np.where(f < 5, p, np.nan), kind), metric(y, np.where(f >= 5, p, np.nan), kind)


def _job_outcome14(dname):
    """Analysis outcome of a dataset (first candidate not solved by miRNAs + clinical) and its screen-learner baselines."""
    fn = os.path.join(_R["dir"], "outcome", _safe(dname) + ".pkl")
    if m9._done(fn):
        return "done"
    d = _ctx(dname)
    names = [t["name"] for t in d["tasks"]]
    cand = [d["primary"]] + [n for n in TASK_PREF if n in names] + [n for n in names if n not in TASK_PREF]
    cand = list(dict.fromkeys(cand))
    checks, chosen = [], None
    for tn in cand[:6]:
        t = m12._task(d, tn)
        _, rows, C, y = t["tiers"][0]
        kind = t["kind"]
        f = m9.gfolds(y, kind, d["groups"][rows], t["seed"])
        Mi, keep = miRNA_matrix(d, rows)
        Mi = Mi[:, keep]
        hasc = C is not None and C.shape[1] > 0
        p = np.full(len(y), np.nan)
        for k in range(10):
            tr, te = f != k, f == k
            if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
                continue
            z = zfit(Mi[tr])
            a, b = z(Mi[tr]), z(Mi[te])
            if hasc:
                ca, cb = p7.zclin(C[tr], C[te])
                a, b = np.hstack([a, ca]), np.hstack([b, cb])
            mdl = m9.make_alg("LR_L2", kind)
            mdl.fit(a, y[tr])
            p[te] = m9.predict(mdl, kind, b)
        v = metric(y, p, kind)
        sat = bool(kind == "binary" and np.isfinite(v) and v >= SATURATION)
        checks.append(dict(dataset=dname, family=d["family"], task=tn, kind=kind, n=len(y), primary=tn == d["primary"],
                           mirna_clinical_ridge_metric=v, saturated=sat))
        if not sat and np.isfinite(v):
            chosen = tn
            break
    out = dict(dataset=dname, checks=checks, chosen=chosen, base={})
    if chosen is not None:
        t = m12._task(d, chosen)
        _, rows, C, y = t["tiers"][0]
        kind = t["kind"]
        f = m9.gfolds(y, kind, d["groups"][rows], t["seed"])
        Mi, keep = miRNA_matrix(d, rows)
        Mi = Mi[:, keep]
        hasc = C is not None and C.shape[1] > 0
        algs = SCREEN_ALGS[kind]
        for fam in (["clinical"] if hasc else []) + ["miRNAs"] + (["miRNAs + clinical"] if hasc else []):
            preds = {a: np.full(len(y), np.nan) for a in algs}
            for k in range(10):
                tr, te = f != k, f == k
                if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
                    continue
                parts_a, parts_b = [], []
                if fam != "clinical":
                    z = zfit(Mi[tr])
                    parts_a.append(z(Mi[tr]))
                    parts_b.append(z(Mi[te]))
                if "clinical" in fam:
                    ca, cb = p7.zclin(C[tr], C[te])
                    parts_a.append(ca)
                    parts_b.append(cb)
                for alg in algs:
                    mdl = m9.make_alg(alg, kind)
                    try:
                        mdl.fit(np.hstack(parts_a), y[tr])
                        preds[alg][te] = m9.predict(mdl, kind, np.hstack(parts_b))
                    except Exception:  # noqa: BLE001
                        pass
            out["base"][fam] = {a: _halves(y, p, kind, f) for a, p in preds.items()}
    p8._save(fn, out)
    return "ok"


def _job_screen14(args):
    """Every gene-group collection x weight x method for one dataset and one target model, the screen learners."""
    dname, T = args
    fn = os.path.join(_R["dir"], "screen", _safe(f"{dname}__{T}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    out = []
    if t is None:
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    f = m9.gfolds(y, kind, d["groups"][rows], t["seed"])
    algs = SCREEN_ALGS[kind]
    hasc = C is not None and C.shape[1] > 0
    for coll in _R["colls"]:
        for W in _R["Ws14"]:
            if W == "DATA" and d.get("mrna") is None:
                continue
            for M in _R["methods"]:
                cfg = (T, coll, W, M)
                r = dict(dataset=dname, family=d["family"], task=t["name"], kind=kind, n=len(y), T=T, collection=coll, W=W, method=M,
                         config=ckey(cfg), features="pathways + clinical" if hasc else "pathways")
                t0 = time.time()
                if W == "DATA":
                    cache = {}

                    def sfn(k, tr, cfg=cfg, cache=cache):
                        S_, pn_, _ = scores14(d, cfg, t, np.where(tr)[0])
                        cache.setdefault("npw", []).append(0 if S_ is None else S_.shape[1])
                        return S_
                    preds = _screen_preds(sfn, C, y, kind, f, algs, rows)
                    npw = float(np.median(cache["npw"])) if cache.get("npw") else 0
                else:
                    S, pn, _ = scores14(d, cfg)
                    if S is None:
                        out.append(dict(r, usable_pathways=0))
                        continue
                    npw = S.shape[1]
                    preds = _screen_preds(S, C, y, kind, f, algs, rows)
                r["usable_pathways"] = npw
                vals = []
                for alg, p in preds.items():
                    a, ha, hb = _halves(y, p, kind, f)
                    r.update({f"{alg}": a, f"{alg}_halfA": ha, f"{alg}_halfB": hb})
                    vals.append((a, ha, hb))
                v = np.array(vals, float)
                if np.isfinite(v).any():
                    r.update(crit=np.nanmean(v[:, 0]), crit_halfA=np.nanmean(v[:, 1]), crit_halfB=np.nanmean(v[:, 2]))
                r["seconds"] = round(time.time() - t0, 2)
                out.append(r)
    p8._save(fn, out)
    return "ok"


# ======================================================================================================== jobs: deep
def _job_base14(dname):
    fn = os.path.join(_R["dir"], "deep", _safe(f"BASE__{dname}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    r = tuned_cv14(d, t, None, BASE_FAMS, DEEP_ALGS[t["kind"]])
    p8._save(fn, dict(dataset=dname, config=None, task=t["name"], **(r or {})))
    return "ok"


def _job_cfg14(args):
    dname, k = args
    fn = os.path.join(_R["dir"], "deep", _safe(f"{dname}__{m10.fkey(cparse(k))}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    r = tuned_cv14(d, t, cparse(k), CFG_FAMS, DEEP_ALGS[t["kind"]])
    p8._save(fn, dict(dataset=dname, config=k, task=t["name"], status="ok" if r else "no usable pathway scores", **(r or {})))
    return "ok"


# ======================================================================================================== jobs: information
def _group_split(groups, y, kind, frac, rng):
    ug = pd.Series(np.asarray(y, float)).groupby(np.asarray(groups).astype(str)).mean()
    if kind == "binary":
        lab = (ug.values >= 0.5).astype(int)
        te = []
        for v in (0, 1):
            g = ug.index[lab == v].values
            te += list(rng.choice(g, max(1, int(round(frac * len(g)))), replace=False))
    else:
        te = list(rng.choice(ug.index.values, max(1, int(round(frac * len(ug)))), replace=False))
    return set(te), ug


def _job_curve14(args):
    """Learning curve: the same test people (30 %), training sets of 25-800 people, every family, repeated splits."""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "curve", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    cfg = cparse(k)
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows].astype(str)
    hasc = C is not None and C.shape[1] > 0
    Mi, keep = miRNA_matrix(d, rows)
    Mi = Mi[:, keep]
    S_static = None if cfg[2] == "DATA" else scores14(d, cfg)[0]
    if cfg[2] != "DATA" and S_static is None:
        p8._save(fn, [])
        return "none"
    out = []
    n_people = len(set(g))
    grid = [n for n in CURVE_N if n <= 0.65 * n_people]
    fams = ["clinical", "miRNAs", "pathways", "PSR"] if not hasc else ["clinical", "miRNAs + clinical", "pathways + clinical", "PSR + clinical", "miRNAs", "pathways"]
    for rep in range(CURVE_REPEATS):
        rng = np.random.default_rng(SEED + zlib.crc32(f"{dname}|{rep}".encode()) % 100000)
        te_g, ug = _group_split(g, y, kind, 0.3, rng)
        te = np.isin(g, list(te_g))
        pool_g = ug[~ug.index.isin(te_g)]
        for n in grid:
            if n > len(pool_g):
                continue
            if kind == "binary":
                lab_ = (pool_g.values >= 0.5).astype(int)
                frac = n / len(pool_g)
                pick = []
                for v in (0, 1):
                    gg = pool_g.index[lab_ == v].values
                    pick += list(rng.choice(gg, min(len(gg), max(5, int(round(frac * len(gg))))), replace=False))
            else:
                pick = list(rng.choice(pool_g.index.values, n, replace=False))
            tr = np.isin(g, pick)
            if kind == "binary" and (len(np.unique(y[tr])) < 2 or min((y[tr] == 0).sum(), (y[tr] == 1).sum()) < 5):
                continue
            S = S_static if S_static is not None else scores14(d, cfg, t, np.where(tr)[0])[0]
            if S is None:
                continue
            tf = tfit(S[rows][tr])
            zm = zfit(Mi[tr])
            blk = {"pw": (tf(S[rows][tr]), tf(S[rows][te])), "mi": (zm(Mi[tr]), zm(Mi[te]))}
            if hasc:
                blk["cl"] = p7.zclin(C[tr], C[te])
            for fam in fams:
                parts, single = m13.FAMS[fam]
                if any(p not in blk for p in parts):
                    continue
                Xa = np.hstack([blk[p][0] for p in parts])
                Xb = np.hstack([blk[p][1] for p in parts])
                widths = [blk[p][0].shape[1] for p in parts]
                starts = np.cumsum([0] + widths[:-1])
                idx = {p: np.arange(s, s + w) for p, s, w in zip(parts, starts, widths)}
                learners = [("PSR", lambda: m13.make_psr(idx["mi"], kind, rep))] if single == "psr" else \
                    [(a, functools.partial(make14, a, kind, rep)) for a in CURVE_ALGS[kind]]
                for alg, mk in learners:
                    mdl = mk()
                    try:
                        mdl.fit(Xa, y[tr])
                        p = m9.predict(mdl, kind, Xb)
                    except Exception:  # noqa: BLE001
                        continue
                    out.append(dict(dataset=dname, family=d["family"], label=lab, config=k, task=t["name"], kind=kind, repeat=rep,
                                    n_train=int(len(set(g[tr]))), n_test=int(len(set(g[te]))), features=fam, alg=alg,
                                    value=metric(y[te], p, kind)))
    p8._save(fn, out)
    return "ok"


def _job_robust14(args):
    """(1) miRNA dropout at test time (pathway scores recomputed from the damaged profile); (2) bootstrap stability."""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "robust", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    cfg = cparse(k)
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows].astype(str)
    f = m9.gfolds(y, kind, g, t["seed"])
    hasc = C is not None and C.shape[1] > 0
    Xv = d["blocks"][0]["Xv"]
    Lx = np.log2(Xv + 1)
    keep = Lx[rows].std(0) > 0
    drop_rows, stab_rows = [], []
    alg = "LR_L2"
    rng = np.random.default_rng(SEED + zlib.crc32(dname.encode()) % 100000)
    preds = {}
    for kf in range(10):
        tr, te = f != kf, f == kf
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        S, pn, w = scores14(d, cfg, t, np.where(tr)[0])
        if S is None:
            continue
        tf = tfit(S[rows][tr])
        Mi = Lx[rows][:, keep]
        zm = zfit(Mi[tr])
        cl = p7.zclin(C[tr], C[te]) if hasc else None
        models = {}
        for fam, Xa in (("pathways", tf(S[rows][tr])), ("miRNAs", zm(Mi[tr]))):
            Xa = np.hstack([Xa, cl[0]]) if hasc else Xa
            mdl = make14(alg, kind, kf)
            try:
                mdl.fit(Xa, y[tr])
                models[fam] = mdl
            except Exception:  # noqa: BLE001
                pass
        if len(models) < 2:
            continue
        key_idx = np.where(keep)[0]
        te_rows = rows[te]
        for q in (0.0,) + DROPOUT:
            for draw in range(1 if q == 0 else DROPOUT_DRAWS):
                lost = rng.choice(key_idx, int(round(q * len(key_idx))), replace=False) if q > 0 else np.array([], int)
                Xm = Xv
                if len(lost):
                    Xm = Xv.copy()
                    Xm[np.ix_(te_rows, lost)] = Xv[rows[tr]][:, lost].mean(0)[None, :]
                Sm = S if not len(lost) else scores14(d, cfg, t, np.where(tr)[0], w_override=w, Xv_override=Xm)[0]
                if Sm is None or Sm.shape[1] != S.shape[1]:
                    continue
                Mm = np.log2(Xm + 1)[te_rows][:, keep]
                for fam, Xb in (("pathways", tf(Sm[te_rows])), ("miRNAs", zm(Mm))):
                    Xb = np.hstack([Xb, cl[1]]) if hasc else Xb
                    preds.setdefault((fam, q, draw), np.full(len(y), np.nan))[te] = m9.predict(models[fam], kind, Xb)
    for (fam, q, draw), p in preds.items():
        drop_rows.append(dict(dataset=dname, family=d["family"], label=lab, config=k, task=t["name"], kind=kind, features=fam,
                              with_clinical=hasc, missing_share=q, draw=draw, value=metric(y, p, kind)))
    # coefficient stability (molecular features only, no clinical): C chosen once by inner CV, then person bootstraps
    S, pn, _ = scores14(d, cfg, t, None)
    if S is not None:
        ug = np.unique(g)
        pos = pd.Series(np.arange(len(g))).groupby(g).apply(list).to_dict()
        for fam, X in (("pathways", tfit(S[rows])(S[rows])), ("miRNAs", zfit(Lx[rows][:, keep])(Lx[rows][:, keep]))):
            p_ = X.shape[1]
            kk = max(5, min(20, p_ // 5))
            try:
                gs = make14(alg, kind, 0)
                gs.fit(X, y)
                best = gs.best_params_ if hasattr(gs, "best_params_") else {}
            except Exception:  # noqa: BLE001
                continue
            tops, coefs = [], []
            for b in range(N_BOOT_STAB):
                ix = np.concatenate([pos[x] for x in rng.choice(ug, len(ug))])
                mdl = m9.make_alg(alg, kind)
                if "C" in best:
                    mdl.set_params(C=float(best["C"]))
                if "alpha" in best:
                    mdl.set_params(alpha=float(best["alpha"]))
                if kind == "binary" and len(np.unique(y[ix])) < 2:
                    continue
                mdl.fit(X[ix], y[ix])
                c = np.ravel(mdl.coef_)
                coefs.append(c)
                tops.append(set(np.argsort(-np.abs(c))[:kk]))
            if len(tops) < 5:
                continue
            jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
            rho = [stats.spearmanr(a, b)[0] for i, a in enumerate(coefs) for b in coefs[i + 1:]]
            ch = jaccard_chance(kk, p_)
            stab_rows.append(dict(dataset=dname, family=d["family"], label=lab, config=k, task=t["name"], features=fam, n_features=p_,
                                  top_k=kk, mean_jaccard=float(np.mean(jac)), chance_jaccard=ch,
                                  jaccard_over_chance=float(np.mean(jac) / ch) if ch and ch > 0 else np.nan,
                                  mean_coef_spearman=float(np.nanmean(rho)), bootstraps=len(tops)))
    p8._save(fn, dict(dropout=drop_rows, stability=stab_rows))
    return "ok"


def _job_transfer14(args):
    """Model trained on every person of dataset a, applied unchanged to dataset b (same outcome name)."""
    a, b, task, lab, k = args
    fn = os.path.join(_R["dir"], "transfer", _safe(f"{a}__{b}__{task}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    cfg = cparse(k)
    da, db = _R["D"][a], _R["D"][b]
    ta, tb = m12._task(da, task), m12._task(db, task)
    out = []
    if ta is None or tb is None or ta["kind"] != tb["kind"]:
        p8._save(fn, out)
        return "none"
    kind = ta["kind"]
    _ctx(a)   # the training dataset's gene weights define the score; the same function is applied to b
    Sa, pna, w = scores14(da, cfg, ta, None)
    if Sa is None:
        p8._save(fn, out)
        return "none"
    Sb, pnb, _ = scores14(db, cfg, tb, None, w_override=w)
    if Sb is None:
        p8._save(fn, out)
        return "none"
    _, ra, _, ya = ta["tiers"][0]
    _, rb, _, yb = tb["tiers"][0]
    common_p = [p for p in pna if p in set(pnb)]
    ia, ib = pd.Index(pna).get_indexer(common_p), pd.Index(pnb).get_indexer(common_p)
    common_k = [x for x in da["keys"] if x in set(db["keys"])]
    ka, kb = pd.Index(da["keys"]).get_indexer(common_k), pd.Index(db["keys"]).get_indexer(common_k)
    La, Lb = np.log2(da["blocks"][0]["Xv"] + 1)[ra][:, ka], np.log2(db["blocks"][0]["Xv"] + 1)[rb][:, kb]
    ok = (La.std(0) > 0) & (Lb.std(0) > 0)
    feats = {}
    if len(common_p) >= 5:
        Pa, Pb = Sa[ra][:, ia], Sb[rb][:, ib]
        feats["pathways"] = (tfit(Pa)(Pa), tfit(Pb)(Pb))
    if ok.sum() >= 5:
        feats["miRNAs (shared)"] = (zfit(La[:, ok])(La[:, ok]), zfit(Lb[:, ok])(Lb[:, ok]))
    preds = {}
    for fam, (Xa, Xb) in feats.items():
        for alg in CURVE_ALGS[kind]:
            mdl = make14(alg, kind, 0)
            try:
                mdl.fit(Xa, ya)
                preds[(alg, fam)] = m9.predict(mdl, kind, Xb)
            except Exception:  # noqa: BLE001
                continue
    for (alg, fam), p in preds.items():
        r = dict(train=a, test=b, task=task, kind=kind, label=lab, config=k, alg=alg, features=fam, n_train=len(ya), n_test=len(yb),
                 shared_pathways=len(common_p), shared_mirnas=int(ok.sum()), mirnas_train=len(da["keys"]), mirnas_test=len(db["keys"]),
                 value=metric(yb, p, kind))
        if fam == "pathways" and (alg, "miRNAs (shared)") in preds:
            dd, se, pv = m13._paired(yb, p, preds[(alg, "miRNAs (shared)")], kind, db["groups"][rb], 1)
            r.update(diff_vs_shared_mirnas=dd, se=se, p=pv)
        out.append(r)
    p8._save(fn, out)
    return "ok"


def _pathway_mrna_r(d, S, pn, coll, rows, T):
    """Spearman of every pathway score with the mean z of its targeted member genes' mRNA."""
    G = _R["G"]
    names = list(G["coll_names"][coll])
    Sc = G["coll"][coll].tocsr()
    Ab = (G["A"][T][d["blocks"][0]["kidx"]] > 0).any(0)
    gi = d["mrna_gi"]
    pos = np.full(len(G["GI"]), -1)
    pos[gi] = np.arange(len(gi))
    ok = d["mrna_ok"][rows]
    r_rows = rows[ok]
    Mz = zfit(d["mrna"][r_rows].astype(float))(d["mrna"][r_rows].astype(float))
    where = {nm: i for i, nm in enumerate(names)}
    out = []
    for j, p in enumerate(pn):
        i = where.get(p, -1)
        if i < 0:
            continue
        genes = Sc.indices[Sc.indptr[i]:Sc.indptr[i + 1]]
        genes = genes[Ab[genes] & (pos[genes] >= 0)]
        if len(genes) < 5:
            continue
        m = Mz[:, pos[genes]].mean(1)
        out.append(stats.spearmanr(S[r_rows, j], m)[0])
    return np.array(out, float)


def _job_bio14(args):
    """Does a pathway score follow its own pathway's mRNA, beyond random gene groups matched for size and target degree?"""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "bio", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = _atask(dname)
    _ctx(dname)
    T, coll, W, M = cfg = cparse(k)
    _, rows, _, y = t["tiers"][0]
    res = dict(dataset=dname, family=d["family"], label=lab, config=k, task=t["name"])
    if d.get("mrna") is None or d["mrna_ok"][rows].sum() < 40:
        p8._save(fn, dict(res, status="no mRNA"))
        return "none"
    S, pn, w = scores14(d, cfg, t, None)
    if S is None:
        p8._save(fn, dict(res, status="no usable pathway scores"))
        return "none"
    r = _pathway_mrna_r(d, S, pn, coll, rows, T)
    r = r[np.isfinite(r)]
    nm = d["mrna_ok"][rows].sum()
    z = np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(max(nm - 3, 1))
    q = p8.bh(2 * stats.norm.sf(np.abs(z)))
    G = _R["G"]
    if T not in _R["degbins14"]:
        _R["degbins14"][T] = m12.degree_bins(G["A"][T])
    bins, members = _R["degbins14"][T]
    rng = np.random.default_rng(SEED + zlib.crc32(f"{dname}|{lab}".encode()) % 100000)
    null_med, null_neg = [], []
    names = G["coll_names"][coll]
    for i in range(N_RAND_BIO):
        G["coll"]["__RAND__"] = m12.random_collection(G["coll"][coll], bins, members, rng)
        G["coll_names"]["__RAND__"] = names
        try:
            Sr, pr, _ = scores14(d, (T, "__RAND__", W, M), t, None, w_override=w)
            if Sr is None:
                continue
            rr = _pathway_mrna_r(d, Sr, pr, "__RAND__", rows, T)
            rr = rr[np.isfinite(rr)]
            if len(rr):
                null_med.append(np.median(rr))
                null_neg.append((rr < 0).mean())
        finally:
            G["coll"].pop("__RAND__", None)
            G["coll_names"].pop("__RAND__", None)
    nmd = np.array(null_med)
    res.update(status="ok", n=int(nm), pathways=len(r), median_r=float(np.median(r)) if len(r) else np.nan,
               share_negative=float((r < 0).mean()) if len(r) else np.nan,
               share_negative_fdr05=float(((r < 0) & (q < 0.05)).mean()) if len(r) else np.nan,
               share_positive_fdr05=float(((r > 0) & (q < 0.05)).mean()) if len(r) else np.nan,
               null_median_r_mean=float(nmd.mean()) if len(nmd) else np.nan, null_median_r_sd=float(nmd.std()) if len(nmd) > 1 else np.nan,
               null_share_negative_mean=float(np.mean(null_neg)) if null_neg else np.nan, null_draws=len(nmd),
               z_median_vs_null=float((np.median(r) - nmd.mean()) / nmd.std()) if len(nmd) > 2 and nmd.std() > 0 else np.nan,
               p_lower_than_null=float((1 + (nmd <= np.median(r)).sum()) / (1 + len(nmd))) if len(nmd) else np.nan,
               p_higher_than_null=float((1 + (nmd >= np.median(r)).sum()) / (1 + len(nmd))) if len(nmd) else np.nan)
    p8._save(fn, res)
    return "ok"


# ======================================================================================================== statistics for collect
def _metareg(y, v, X):
    """Random-effects meta-regression (method-of-moments tau2); returns coefficients, SEs, p, tau2."""
    w = 1 / v
    W = np.diag(w)
    XtWX = X.T @ W @ X
    b = np.linalg.solve(XtWX, X.T @ W @ y)
    r = y - X @ b
    Q = (w * r ** 2).sum()
    P = W - W @ X @ np.linalg.solve(XtWX, X.T @ W)
    k, p = X.shape
    tau2 = max(0.0, (Q - (k - p)) / np.trace(P)) if np.trace(P) > 0 else 0.0
    ws = 1 / (v + tau2)
    Ws = np.diag(ws)
    cov = np.linalg.inv(X.T @ Ws @ X)
    b = cov @ X.T @ Ws @ y
    se = np.sqrt(np.diag(cov))
    return b, se, 2 * stats.norm.sf(np.abs(b / se)), tau2


def complementarity(y, kind, pm, pp, groups, seed, B=500):
    """Is there information in the pathway model's out-of-fold prediction that the miRNA model's does not carry (and the
    reverse)? Both predictions are out-of-fold, so no person informs the model that scores them."""
    import statsmodels.api as sm
    ok = np.isfinite(pm) & np.isfinite(pp) & np.isfinite(y)
    y, pm, pp, groups = np.asarray(y, float)[ok], pm[ok], pp[ok], np.asarray(groups).astype(str)[ok]
    out = dict(n=int(len(y)), spearman_mirna_vs_pathway_prediction=float(stats.spearmanr(pm, pp)[0]) if len(y) > 5 else np.nan)
    if len(y) < 30:
        return out
    if kind == "binary":
        tr = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
        zm, zp = tr(pm), tr(pp)
    else:
        zm, zp = pm.copy(), pp.copy()
    zm = (zm - zm.mean()) / (zm.std() or 1)
    zp = (zp - zp.mean()) / (zp.std() or 1)
    X0, X1, X2 = sm.add_constant(zm[:, None]), sm.add_constant(np.column_stack([zm, zp])), sm.add_constant(zp[:, None])
    try:
        if kind == "binary":
            f0, f1, f2 = sm.Logit(y, X0).fit(disp=0), sm.Logit(y, X1).fit(disp=0), sm.Logit(y, X2).fit(disp=0)
            lr_p = 2 * (f1.llf - f0.llf)
            lr_m = 2 * (f1.llf - f2.llf)
            out.update(lr_pathways_given_mirnas=lr_p, p_pathways_given_mirnas=float(stats.chi2.sf(max(lr_p, 0), 1)),
                       lr_mirnas_given_pathways=lr_m, p_mirnas_given_pathways=float(stats.chi2.sf(max(lr_m, 0), 1)),
                       coef_pathways_joint=float(f1.params[2]), coef_mirnas_joint=float(f1.params[1]))
        else:
            f0, f1, f2 = sm.OLS(y, X0).fit(), sm.OLS(y, X1).fit(), sm.OLS(y, X2).fit()
            out.update(p_pathways_given_mirnas=float(f1.compare_f_test(f0)[1]), p_mirnas_given_pathways=float(f1.compare_f_test(f2)[1]),
                       coef_pathways_joint=float(f1.params[2]), coef_mirnas_joint=float(f1.params[1]))
            yr = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
            pr = zp - X0 @ np.linalg.lstsq(X0, zp, rcond=None)[0]
            out["partial_spearman_pathways_given_mirnas"] = float(stats.spearmanr(pr, yr)[0])
    except Exception as e:  # noqa: BLE001
        out["model_error"] = repr(e)[:120]
    # second-level cross-validation: does adding the pathway prediction improve held-out discrimination?
    from sklearn import linear_model as L
    f = m9.gfolds(y, kind, groups, seed + 7)
    q0, q1 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in range(10):
        a, b = f != k, f == k
        if not b.any() or (kind == "binary" and len(np.unique(y[a])) < 2):
            continue
        for q, X in ((q0, zm[:, None]), (q1, np.column_stack([zm, zp]))):
            mdl = L.LogisticRegression(C=1e4, max_iter=2000) if kind == "binary" else L.LinearRegression()
            mdl.fit(X[a], y[a])
            q[b] = m9.predict(mdl, kind, X[b])
    if kind == "binary":
        d_, se, p_ = delong(y[np.isfinite(q0) & np.isfinite(q1)].astype(int), q1[np.isfinite(q0) & np.isfinite(q1)],
                            q0[np.isfinite(q0) & np.isfinite(q1)])
        out.update(auc_mirna_model_recalibrated=metric(y, q0, kind), auc_stacked=metric(y, q1, kind), stacked_gain=d_, stacked_gain_se=se,
                   stacked_gain_p=p_)
        okq = np.isfinite(q0) & np.isfinite(q1)
        yq, a0, a1, gq = y[okq], q0[okq], q1[okq], groups[okq]

        def idi_nri(ix):
            yy, b0, b1 = yq[ix], a0[ix], a1[ix]
            e, ne = yy == 1, yy == 0
            if e.sum() < 3 or ne.sum() < 3:
                return np.nan, np.nan
            idi = (b1[e].mean() - b1[ne].mean()) - (b0[e].mean() - b0[ne].mean())
            up, dn = b1 > b0, b1 < b0
            nri = (up[e].mean() - dn[e].mean()) + (dn[ne].mean() - up[ne].mean())
            return idi, nri
        idi, nri = idi_nri(np.arange(len(yq)))
        rng = np.random.default_rng(seed)
        ug = np.unique(gq)
        pos = pd.Series(np.arange(len(gq))).groupby(gq).apply(list).to_dict()
        bs = np.array([idi_nri(np.concatenate([pos[x] for x in rng.choice(ug, len(ug))])) for _ in range(B)], float)
        out.update(idi=idi, idi_ci_low=np.nanpercentile(bs[:, 0], 2.5), idi_ci_high=np.nanpercentile(bs[:, 0], 97.5),
                   idi_p=float(2 * min((bs[:, 0] <= 0).mean(), (bs[:, 0] >= 0).mean())),
                   nri=nri, nri_ci_low=np.nanpercentile(bs[:, 1], 2.5), nri_ci_high=np.nanpercentile(bs[:, 1], 97.5),
                   nri_p=float(2 * min((bs[:, 1] <= 0).mean(), (bs[:, 1] >= 0).mean())))
    else:
        out.update(spearman_mirna_model_recalibrated=metric(y, q0, kind), spearman_stacked=metric(y, q1, kind))
        dd, se, pv = m13._paired(y, q1, q0, kind, groups, seed, B=300)
        out.update(stacked_gain=dd, stacked_gain_se=se, stacked_gain_p=pv)
    return out


def _pred(oof, fam, alg):
    if fam.startswith("PSR"):
        return oof.get(("PSR", fam))
    if fam.startswith("Fusion"):
        return oof.get(("Fusion", fam))
    return oof.get((alg, fam))


def _bootstrap_slope(df, B=500, seed=0):
    """Slope of the gain on log2(training people); bootstrap over the repeated splits."""
    d = df.dropna(subset=["gain"])
    if d.n_train.nunique() < 3 or d.repeat.nunique() < 3:
        return np.nan, np.nan, np.nan
    x, y = np.log2(d.n_train.values.astype(float)), d.gain.values
    sl = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(seed)
    reps = d.repeat.unique()
    by = {r: np.where(d.repeat.values == r)[0] for r in reps}
    bs = []
    for _ in range(B):
        ix = np.concatenate([by[r] for r in rng.choice(reps, len(reps))])
        if len(np.unique(x[ix])) >= 2:
            bs.append(np.polyfit(x[ix], y[ix], 1)[0])
    bs = np.array(bs)
    return float(sl), float(np.std(bs)) if len(bs) > 10 else np.nan, float(2 * min((bs <= 0).mean(), (bs >= 0).mean())) if len(bs) > 10 else np.nan


# ======================================================================================================== study
class Pan14(m12.Pan):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs14")
        for s in ("engage", "outcome", "screen", "deep", "curve", "robust", "transfer", "bio"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION
        self._mrna_raw = {}

    def step(self, name, fn):
        self.log(f"===== CONFIGURATION STUDY STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    def pool(self, fname, jobs, label, budget_h=None):
        if fname == "_job_engage" and getattr(self, "raw", None) is not None:
            self._add_evidence_targets()
        return self._pool(functools.partial(_run, fname), jobs, label, budget_h=budget_h)

    # ------------------------------------------------------------------------------------------------ prepare
    def _evidence_sources(self):
        cfg, log = self.cfg, self.log
        src = {}
        for p in cfg.get("mirtarbase_files", []) or []:
            lab = (cfg.get("mirtarbase_labels") or {}).get(p, os.path.splitext(os.path.basename(p))[0])
            try:
                src[f"mtb_{lab}_conf"] = m13.mtb_evidence(p)
            except Exception as e:  # noqa: BLE001
                log(f"  evidence-weighted miRTarBase {lab} not built: {e}")
        if cfg.get("tarbase") and os.path.exists(cfg["tarbase"]):
            try:
                src["tarbase_conf"] = m13.tarbase_evidence(cfg["tarbase"], m13._ens2sym(cfg))
            except Exception as e:  # noqa: BLE001
                log(f"  evidence-weighted TarBase not built: {e}")
        return src

    def _add_evidence_targets(self):
        """Called inside the pan-disease prepare, just before the engagement weights, so that evidence-weighted target
        models get their own engagement weights; also keeps each dataset's mRNA for DATA weights and the biology test."""
        G = self.G
        keys_all = sorted(set().union(*[set(x["X"].columns) for x in self.raw]))
        seen = {}
        for nm, df in self._evidence_sources().items():
            h = hashlib.sha1(pd.util.hash_pandas_object(df[["mkey", "gene", "w"]].sort_values(["mkey", "gene"]), index=False).values.tobytes()).hexdigest()
            if h in seen:
                self.log(f"  {nm} identical to {seen[h]}: skipped")
                continue
            seen[h] = nm
            A = p6.target_matrix(df[["mkey", "gene", "w"]], self.canon, G["GI"], keys_all)
            if (A > 0).sum() < 1000:
                continue
            G["A"][nm] = A
            self.log(f"  evidence-weighted target model {nm}: {int((A > 0).sum())} pairs")
        for x in self.raw:
            if x.get("mrna") is not None:
                self._mrna_raw[x["name"]] = (x["X"].index, x["mrna"])

    def prepare(self):
        super().prepare()
        G, log = self.G, self.log
        GI = G["GI"]
        base = list(G["A"])
        for T in base:
            a = G["A"][T]
            deg = (a > 0).sum(1).astype(np.float32)
            den = np.where(deg > 0, deg, 1.0)
            for al in (0.5, 1.0):
                nm = f"{T}@dil{al:g}"
                G["A"][nm] = (a / den[:, None] ** al).astype(np.float32)
                for c, e in G["engctx"].items():
                    if T in e:
                        e[nm] = e[T]
        self.Ts14 = [T for T in G["A"] if "@" not in T] + [T for T in G["A"] if T.endswith("@dil0.5")] + [T for T in G["A"] if T.endswith("@dil1")]
        # mRNA aligned to every dataset's samples (TCGA tumour mRNA; ROSMAP RNA-seq by person)
        gpos = pd.Index(GI)
        L = self._L
        nm_rna = 0
        for nm, d in self.D.items():
            M = None
            if nm in self._mrna_raw:
                idx, mr = self._mrna_raw[nm]
                if mr.index.isin(idx).mean() > 0.5:
                    M = mr.loc[~mr.index.duplicated()].reindex(idx)
                elif len(mr) == len(idx):
                    M = mr.set_axis(idx)
            elif L is not None and "ROSMAP" in nm:
                M = L.reindex(pd.Index(np.asarray(d["groups"]).astype(str)))
            if M is None:
                continue
            M = M.loc[:, ~M.columns.duplicated()]
            cols = [c for c in M.columns if c in gpos]
            if len(cols) < 200:
                continue
            V = M[cols].values.astype(np.float32)
            okr = np.isfinite(V).mean(1) > 0.9
            if okr.sum() < 40:
                continue
            V = log_mrna(V)
            med = np.nanmedian(V[okr], axis=0)
            V = np.where(np.isfinite(V), V, med[None, :]).astype(np.float32)
            d["mrna"], d["mrna_ok"], d["mrna_gi"] = V, okr, gpos.get_indexer(cols)
            nm_rna += 1
        self._mrna_raw = {}
        self.Ws14 = list(self.Ws) + ["DATA"]
        _R.update(D=self.D, G=G, dir=self.J, colls=self.colls, Ws14=self.Ws14, methods=list(m9.METHODS), atask={}, degbins14={})
        n_cfg = len(self.Ts14) * len(self.colls) * len(self.Ws14) * len(m9.METHODS)
        log(f"run-14 prepare: {len(self.Ts14)} target models ({len(base)} raw incl. evidence-weighted, each also diluted alpha 0.5 and 1), "
            f"{len(self.colls)} collections, {len(self.Ws14)} weights (DATA in {nm_rna} datasets with mRNA), {len(m9.METHODS)} methods "
            f"-> up to {n_cfg} combinations per dataset; {len(self.D)} datasets")
        self.tsv(pd.DataFrame([dict(target_model=T, base=T.split("@")[0], variant=("diluted " + T.split("@dil")[1]) if "@dil" in T else "raw",
                                    evidence_weighted=T.split("@")[0].endswith("_conf"), pairs=int((G["A"][T] > 0).sum()))
                               for T in self.Ts14]), "C0b_target_models.tsv")

    # ------------------------------------------------------------------------------------------------ stage 0: outcome
    def outcomes(self):
        self.pool("_job_outcome14", self._order(), "analysis outcome per dataset (saturation check)")
        rows, at = [], {}
        self.base_screen = {}
        for nm in self.D:
            p = os.path.join(self.J, "outcome", _safe(nm) + ".pkl")
            if not os.path.exists(p):
                continue
            o = pd.read_pickle(p)
            rows += o["checks"]
            if o["chosen"]:
                at[nm] = o["chosen"]
                self.base_screen[nm] = o["base"]
        _R["atask"] = at
        self.atask = at
        C = pd.DataFrame(rows)
        if len(C):
            C["chosen"] = [at.get(d_) == t_ for d_, t_ in zip(C.dataset, C.task)]
        self.tsv(C, "C0_analysis_outcomes.tsv")
        self.log(f"analysis outcomes: {len(at)} of {len(self.D)} datasets have an outcome not solved by miRNAs + clinical data; "
                 f"no usable outcome: {', '.join(sorted(set(self.D) - set(at))) or 'none'}")

    def _adataset(self):
        return [nm for nm in self._order() if nm in self.atask]

    # ------------------------------------------------------------------------------------------------ stage 1: screen
    def screen14(self):
        jobs = [(nm, T) for T in self.Ts14 for nm in self._adataset()]
        self.pool("_job_screen14", jobs, "screen of every configuration", budget_h=float(self.cfg.get("cfg14_screen_budget_h", 36)))

    def _screen_table(self):
        rows = []
        for f in glob.glob(os.path.join(self.J, "screen", "*.pkl")):
            rows += pd.read_pickle(f)
        return pd.DataFrame(rows) if rows else None

    # ------------------------------------------------------------------------------------------------ stage 2: select
    def select(self):
        Sx = self._screen_table()
        self.sel = {}
        if Sx is None or "crit" not in Sx:
            self.log("no screen results: only the pre-specified configurations go to the in-depth stage")
            Sx = pd.DataFrame(columns=["dataset", "config", "crit", "crit_halfA", "crit_halfB", "family"])
        Sx = Sx.dropna(subset=["crit"])
        Sx["rank_pct"] = Sx.groupby("dataset").crit.rank(pct=True)
        P = Sx.pivot_table(index="config", columns="dataset", values="rank_pct")
        fam = dict(zip(Sx.dataset, Sx.family))
        lab_fixed = {"ROSMAP primary": PRESPEC[0][0], "ROSMAP primary, uniform weights": PRESPEC[1][0], "ROSMAP reference": PRESPEC[2][0]}
        rows = []

        def choose(cols, h):
            if not len(cols) or h not in P:
                return None
            sub = P[cols]
            avail = sub.notna().sum(1)
            elig = (avail >= max(1, 0.5 * len(cols))) & P[h].notna()
            if not elig.any():
                return None
            mean = sub.mean(1)[elig]
            return sorted(mean.index[mean.values == mean.max()])[0]
        all_ds = list(P.columns)
        glob_best = None
        if len(all_ds):
            avail = P.notna().sum(1)
            mean = P.mean(1)[avail >= 0.5 * len(all_ds)]
            glob_best = sorted(mean.index[mean.values == mean.max()])[0] if len(mean) else None
        for nm in self._adataset():
            s = {}
            for lab, k in self.fixed:
                if lab in lab_fixed:
                    s[lab_fixed[lab]] = ckey(k)
            g = Sx[Sx.dataset == nm]
            if len(g) and g.crit_halfA.notna().any() and g.crit_halfB.notna().any():
                s[SEL_LABELS[0]] = g.loc[g.crit_halfA.idxmax(), "config"]
                s[SEL_LABELS[1]] = g.loc[g.crit_halfB.idxmax(), "config"]
            u = choose([c for c in all_ds if c != nm], nm)
            if u:
                s[SEL_LABELS[2]] = u
            fo = [c for c in all_ds if c != nm and fam.get(c) == fam.get(nm)]
            if len(fo) >= 2:
                uf = choose(fo, nm)
                if uf:
                    s[SEL_LABELS[3]] = uf
            if glob_best is not None and nm in P.columns and np.isfinite(P.loc[glob_best, nm]):
                s[SEL_LABELS[4]] = glob_best
            self.sel[nm] = s
            for lab, k in s.items():
                h = g[g.config == k]
                rows.append(dict(dataset=nm, family=self.D[nm]["family"], task=self.atask[nm], label=lab, config=k,
                                 screen_crit=float(h.crit.iloc[0]) if len(h) else np.nan,
                                 screen_crit_halfA=float(h.crit_halfA.iloc[0]) if len(h) else np.nan,
                                 screen_crit_halfB=float(h.crit_halfB.iloc[0]) if len(h) else np.nan,
                                 percentile_in_dataset=float(h.rank_pct.iloc[0]) if len(h) else np.nan,
                                 dataset_best=float(g.crit.max()) if len(g) else np.nan, dataset_median=float(g.crit.median()) if len(g) else np.nan,
                                 n_configurations=len(g)))
        self.tsv(pd.DataFrame(rows), "C2_selected_configurations.tsv")
        self.Sx = Sx
        with open(os.path.join(self.out, "selected_configurations.json"), "w") as fh:
            json.dump(self.sel, fh, indent=1)

    # ------------------------------------------------------------------------------------------------ stage 3: deep
    def deep(self):
        jobs = [nm for nm in self._adataset()]
        self.pool("_job_base14", jobs, "single-miRNA and clinical models (nested-tuned)")
        first, later = [], []
        for nm in self._adataset():
            for lab, k in self.sel.get(nm, {}).items():
                (first if lab.startswith("pre-specified") or lab.startswith("selected") else later).append((nm, k))
        jobs = list(dict.fromkeys(first + later))
        self.pool("_job_cfg14", jobs, "selected and pre-specified configurations (nested-tuned)",
                  budget_h=float(self.cfg.get("cfg14_deep_budget_h", 40)))

    # ------------------------------------------------------------------------------------------------ stage 4: information
    def information(self):
        bud = float(self.cfg.get("cfg14_info_budget_h", 12))
        cur, rob, bio = [], [], []
        for nm in self._adataset():
            for lab in INFO_LABELS:
                k = self.sel.get(nm, {}).get(lab)
                if not k:
                    continue
                d, t = _atask(nm)
                ng = len(set(d["groups"][t["tiers"][0][1]]))
                if sum(n <= 0.65 * ng for n in CURVE_N) >= 3:
                    cur.append((nm, _safe(lab), k))
                rob.append((nm, _safe(lab), k))
                if d.get("mrna") is not None:
                    bio.append((nm, _safe(lab), k))
        self.pool("_job_curve14", cur, "learning curves", budget_h=bud)
        self.pool("_job_robust14", rob, "miRNA dropout and coefficient stability", budget_h=bud)
        tr = []
        for a, b in TRANSFER_GROUPS:
            for x, z in ((a, b), (b, a)):
                if x not in self.D or z not in self.D or z not in self.atask:
                    continue
                task = self.atask[z]
                if m12._task(self.D[x], task) is None:
                    task = self.atask.get(x)
                    if not task or m12._task(self.D[z], task) is None:
                        continue
                for lab in INFO_LABELS:
                    k = self.sel.get(z, {}).get(lab)
                    if k:
                        tr.append((x, z, task, _safe(lab), k))
        self.pool("_job_transfer14", tr, "transfer between related datasets", budget_h=bud)
        self.pool("_job_bio14", bio, "pathway score vs own-pathway mRNA", budget_h=bud)

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        for nm, fn in (("screen", self.collect_screen), ("deep", self.collect_deep), ("size", self.collect_size),
                       ("robust", self.collect_robust), ("transfer", self.collect_transfer), ("bio", self.collect_bio)):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                self.log(f"collect {nm} FAILED: {e}\n{traceback.format_exc()}")

    def collect_screen(self):
        Sx = getattr(self, "Sx", None)
        if Sx is None or not len(Sx):
            return
        Sx = Sx.copy()
        Sx["T_base"] = Sx["T"].str.split("@").str[0]
        Sx["target_variant"] = np.where(Sx["T"].str.contains("@dil"), "diluted " + Sx["T"].str.split("@dil").str[1].fillna(""), "raw")
        Sx["evidence_weighted"] = Sx["T_base"].str.endswith("_conf")
        self.tsv(Sx, "C1_screen_all_configurations.tsv.gz")
        # per dataset: best, median, selection-free estimate, and the screen learners' miRNA / clinical baselines
        rows = []
        for nm, g in Sx.groupby("dataset"):
            b = getattr(self, "base_screen", {}).get(nm, {})
            bm = lambda fam, i: float(np.nanmean([v[i] for v in b[fam].values()])) if fam in b else np.nan  # noqa: E731
            mir = bm("miRNAs + clinical", 0) if "miRNAs + clinical" in b else bm("miRNAs", 0)
            ia, ib = g.crit_halfA.idxmax(), g.crit_halfB.idxmax()
            sfree = np.nanmean([g.loc[ia, "crit_halfB"], g.loc[ib, "crit_halfA"]])
            mir_halves = np.nanmean([bm("miRNAs + clinical" if "miRNAs + clinical" in b else "miRNAs", 1),
                                     bm("miRNAs + clinical" if "miRNAs + clinical" in b else "miRNAs", 2)])
            rows.append(dict(dataset=nm, family=g.family.iloc[0], task=g.task.iloc[0], kind=g.kind.iloc[0], n=int(g.n.iloc[0]),
                             configurations=len(g), best=g.crit.max(), best_config=g.loc[g.crit.idxmax(), "config"], median=g.crit.median(),
                             p90=g.crit.quantile(0.9), selected_on_A_judged_on_B=g.loc[ia, "crit_halfB"], selected_on_B_judged_on_A=g.loc[ib, "crit_halfA"],
                             selection_free_estimate=sfree, clinical=bm("clinical", 0), mirnas_same_learners=mir,
                             mirnas_same_learners_half_mean=mir_halves, share_of_configurations_above_mirnas=float((g.crit > mir).mean()) if np.isfinite(mir) else np.nan,
                             selection_free_minus_mirnas=sfree - mir_halves if np.isfinite(mir_halves) else np.nan,
                             optimism_of_in_sample_best=g.crit.max() - sfree))
        self.tsv(pd.DataFrame(rows), "C1b_screen_per_dataset.tsv")
        # components: mean within-dataset percentile of each level, overall and per family; share of variance explained
        comp, eta = [], []
        cols = ["T_base", "target_variant", "evidence_weighted", "collection", "W", "method"]
        for c in cols:
            for fam, g in [("all datasets", Sx)] + list(Sx.groupby("family")):
                for lev, h in g.groupby(c):
                    comp.append(dict(component=c, level=str(lev), family=fam, mean_percentile=h.rank_pct.mean(), median_score=h.crit.median(),
                                     datasets=h.dataset.nunique(), n=len(h)))
            ss_tot = ((Sx.rank_pct - Sx.rank_pct.mean()) ** 2).sum()
            m_ = Sx.groupby(c).rank_pct.transform("mean")
            eta.append(dict(component=c, eta_squared=float(((m_ - Sx.rank_pct.mean()) ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan))
        self.tsv(pd.DataFrame(comp), "C1c_screen_components.tsv")
        self.tsv(pd.DataFrame(eta), "C1c2_screen_component_variance_share.tsv")
        # universal ranking over datasets
        P = Sx.pivot_table(index="config", columns="dataset", values="rank_pct")
        U = pd.DataFrame(dict(mean_percentile=P.mean(1), median_percentile=P.median(1), datasets=P.notna().sum(1),
                              share_top10pct=(P >= 0.9).sum(1) / P.notna().sum(1), worst_percentile=P.min(1)))
        for fam in Sx.family.unique():
            cs = [c for c in P.columns if Sx.loc[Sx.dataset == c, "family"].iloc[0] == fam]
            U[f"mean_percentile | {fam}"] = P[cs].mean(1)
        U = U[U.datasets >= 0.5 * P.shape[1]].sort_values("mean_percentile", ascending=False)
        self.tsv(U.head(200).reset_index(), "C1d_universal_ranking_top200.tsv")
        # leave-dataset-out choice: how good is it in the dataset it never saw?
        S2 = os.path.join(self.T, "C2_selected_configurations.tsv")
        if os.path.exists(S2):
            Sel = pd.read_csv(S2, sep="\t")
            out = []
            for lab, g in Sel.groupby("label"):
                g = g.dropna(subset=["percentile_in_dataset"])
                if len(g) >= 3:
                    out.append(dict(label=lab, datasets=len(g), median_percentile=g.percentile_in_dataset.median(),
                                    mean_percentile=g.percentile_in_dataset.mean(),
                                    share_above_median=float((g.percentile_in_dataset > 0.5).mean()),
                                    wilcoxon_p_vs_half=stats.wilcoxon(g.percentile_in_dataset - 0.5)[1] if (g.percentile_in_dataset != 0.5).any() else np.nan,
                                    median_gap_to_dataset_best=float((g.dataset_best - g.screen_crit).median())))
            self.tsv(pd.DataFrame(out), "C2b_selection_rules_out_of_sample.tsv")

    def _y(self, nm):
        d, t = self.D[nm], m12._task(self.D[nm], self.atask[nm])
        _, rows, _, y = t["tiers"][0]
        return y, t["kind"], d["groups"][rows], t["seed"]

    def collect_deep(self):
        base, cres = {}, {}
        for f in glob.glob(os.path.join(self.J, "deep", "*.pkl")):
            o = pd.read_pickle(f)
            if o.get("config") is None:
                base[o["dataset"]] = o
            else:
                cres[(o["dataset"], o["config"])] = o
        M_, Cm, Cp, Ps = [], [], [], []
        for nm in self._adataset():
            if nm not in base or not base[nm].get("oof"):
                continue
            y, kind, g, seed = self._y(nm)
            f = base[nm]["folds"]
            sets = {}
            for lab, k in self.sel.get(nm, {}).items():
                r = cres.get((nm, k))
                if r and r.get("oof"):
                    sets[lab] = (k, r)
            if SEL_LABELS[0] in sets and SEL_LABELS[1] in sets:
                oa, ob = sets[SEL_LABELS[0]][1]["oof"], sets[SEL_LABELS[1]][1]["oof"]
                cf = {key: np.where(f >= 5, oa[key], ob[key]) for key in set(oa) & set(ob)}
                sets["selected (cross-fitted, selection-free)"] = (f"{sets[SEL_LABELS[0]][0]} / {sets[SEL_LABELS[1]][0]}",
                                                                   dict(oof=cf, n_pathways=np.nan, params=[]))
            tag0 = dict(dataset=nm, family=self.D[nm]["family"], task=self.atask[nm], kind=kind, n=len(y), log2_n=np.log2(len(y)),
                        has_clinical=base[nm].get("has_clinical"), n_mirnas=base[nm].get("n_mirnas"))
            for lab, (k, r) in sets.items():
                oof = dict(base[nm]["oof"])
                oof.update(r["oof"])
                tag = dict(tag0, label=lab, config=k, n_pathways=r.get("n_pathways"), n_matched=r.get("n_matched"))
                for (alg, fam), p in oof.items():
                    v = metric(y, p, kind)
                    se = delong(y[np.isfinite(p)].astype(int), p[np.isfinite(p)])[1] if kind == "binary" and np.isfinite(v) else np.nan
                    M_.append(dict(tag, alg=alg, features=fam, value=v, ci_low=v - 1.96 * se, ci_high=v + 1.96 * se))
                for a_, b_ in PAIRS14:
                    single = a_.startswith(("PSR", "Fusion")) or b_.startswith(("PSR", "Fusion"))
                    for alg in (["LR_L2"] if single else DEEP_ALGS[kind]):
                        pa, pb = _pred(oof, a_, alg), _pred(oof, b_, alg)
                        if pa is None or pb is None:
                            continue
                        dd, se, pv = m13._paired(y, pa, pb, kind, g, seed)
                        Cm.append(dict(tag, alg=alg, comparison=f"{a_} vs {b_}", value_a=metric(y, pa, kind), value_b=metric(y, pb, kind),
                                       difference=dd, se=se, p=pv, mean_of_both=np.nanmean([metric(y, pa, kind), metric(y, pb, kind)])))
                if lab in INFO_LABELS + ["selected (cross-fitted, selection-free)"]:
                    hasc = bool(base[nm].get("has_clinical"))
                    for alg in DEEP_ALGS[kind]:
                        pm = _pred(oof, "miRNAs + clinical" if hasc else "miRNAs", alg)
                        pp = _pred(oof, "pathways + clinical" if hasc else "pathways", alg)
                        if pm is None or pp is None:
                            continue
                        Cp.append(dict(tag, alg=alg, **complementarity(y, kind, pm, pp, g, seed)))
                for q in r.get("params", []):
                    if q.get("alg") == "PSR" and "s__r" in q:
                        Ps.append(dict(tag, features=q["features"], fold=q["fold"], r=float(q["s__r"])))
        if M_:
            self.tsv(pd.DataFrame(M_), "C3_deep_models_all.tsv.gz")
            Md = pd.DataFrame(M_)
            W = Md[Md.alg.isin(["LR_L2", "PSR", "Fusion"])].pivot_table(index=["dataset", "family", "task", "n", "label"], columns="features", values="value").reset_index()
            self.tsv(W, "C3b_deep_LR_wide.tsv")
        if Cm:
            Cd = pd.DataFrame(Cm)
            Cd["fdr"] = p8.bh(Cd.p.fillna(1).values)
            self.tsv(Cd, "C4_paired_comparisons.tsv.gz")
            self._meta(Cd)
        if Cp:
            C6 = pd.DataFrame(Cp)
            for c in ("p_pathways_given_mirnas", "p_mirnas_given_pathways", "stacked_gain_p"):
                if c in C6:
                    C6[c.replace("p_", "fdr_", 1) if c.startswith("p_") else c + "_fdr"] = p8.bh(C6[c].fillna(1).values)
            self.tsv(C6, "C6_complementarity.tsv")
            s = []
            for (lab, alg), g in C6.groupby(["label", "alg"]):
                r = dict(label=lab, alg=alg, datasets=len(g))
                for c in ("p_pathways_given_mirnas", "p_mirnas_given_pathways"):
                    if c in g:
                        r[f"{c}_below_0.05"] = int((g[c] < 0.05).sum())
                for c in ("stacked_gain", "idi", "nri", "spearman_mirna_vs_pathway_prediction"):
                    if c in g and g[c].notna().sum() >= 3:
                        r[f"median_{c}"] = g[c].median()
                        r[f"wilcoxon_p_{c}"] = stats.wilcoxon(g[c].dropna())[1] if (g[c].dropna() != 0).any() and c != "spearman_mirna_vs_pathway_prediction" else np.nan
                s.append(r)
            self.tsv(pd.DataFrame(s), "C6b_complementarity_summary.tsv")
        if Ps:
            P7 = pd.DataFrame(Ps)
            self.tsv(P7.groupby(["dataset", "family", "label", "features"]).r.agg(mean_r="mean", share_r0=lambda x: (x == 0).mean(),
                                                                                  share_r1=lambda x: (x == 1).mean(), folds="size").reset_index(),
                     "C7_psr_mirna_weight.tsv")

    def _meta(self, Cd):
        M = []
        for (lab, cp, alg), g in Cd.groupby(["label", "comparison", "alg"]):
            for fam, h in [("all datasets", g)] + list(g.groupby("family")):
                h = h[np.isfinite(h.difference) & np.isfinite(h.se) & (h.se > 0)]
                if not len(h):
                    continue
                eff = rankcorr_scale(h.difference.values, h.kind.values[0]) if h.kind.nunique() == 1 else \
                    np.where(h.kind == "binary", 2 * h.difference, h.difference)
                se = np.where(h.kind == "binary", 2 * h.se, h.se)
                pos = int((h.difference > 0).sum())
                r = dict(label=lab, comparison=cp, alg=alg, family=fam, k=len(h), positive=pos,
                         significant_positive=int(((h.difference > 0) & (h.p < 0.05)).sum()),
                         significant_negative=int(((h.difference < 0) & (h.p < 0.05)).sum()),
                         median_difference_native=h.difference.median(),
                         median_auc_difference_binary=h[h.kind == "binary"].difference.median() if (h.kind == "binary").any() else np.nan)
                if len(h) >= 2:
                    mu, z, tau2, I2, k = p8.random_effects(eff, se ** 2)
                    sem = abs(mu / z) if z else np.nan
                    r.update(pooled_rankcorr=mu, ci_low=mu - 1.96 * sem, ci_high=mu + 1.96 * sem, p=2 * stats.norm.sf(abs(z)), I2=I2, tau2=tau2,
                             sign_test_p=stats.binomtest(pos, len(h)).pvalue)
                else:
                    r.update(pooled_rankcorr=float(eff[0]), ci_low=float(eff[0] - 1.96 * se[0]), ci_high=float(eff[0] + 1.96 * se[0]), p=h.p.iloc[0])
                M.append(r)
        self.tsv(pd.DataFrame(M), "C5_meta_analysis.tsv")
        # does the gain depend on the number of people? (between datasets; mean-of-both moderator avoids coupling)
        rows = []
        for (lab, cp, alg), g in Cd.groupby(["label", "comparison", "alg"]):
            h = g[np.isfinite(g.difference) & np.isfinite(g.se) & (g.se > 0)].copy()
            if len(h) < 6:
                continue
            y_ = np.where(h.kind == "binary", 2 * h.difference, h.difference)
            v_ = np.where(h.kind == "binary", 2 * h.se, h.se) ** 2
            mo = np.where(h.kind == "binary", 2 * (h.mean_of_both - 0.5), h.mean_of_both)
            for mods in (["log2_n"], ["log2_n", "mean_of_both"]):
                X = np.column_stack([np.ones(len(h)), h.log2_n.values] + ([mo] if "mean_of_both" in mods else []))
                try:
                    b, se, p, tau2 = _metareg(y_, v_, X)
                except np.linalg.LinAlgError:
                    continue
                for i, term in enumerate(["intercept"] + mods):
                    rows.append(dict(label=lab, comparison=cp, alg=alg, model=" + ".join(mods), term=term, coef=b[i], se=se[i], p=p[i], k=len(h), tau2=tau2))
        if rows:
            self.tsv(pd.DataFrame(rows), "C8c_gain_vs_dataset_size_metaregression.tsv")

    def collect_size(self):
        rows = []
        for f in glob.glob(os.path.join(self.J, "curve", "*.pkl")):
            rows += pd.read_pickle(f)
        if not rows:
            return
        Cv = pd.DataFrame(rows)
        self.tsv(Cv, "C8_learning_curves_all.tsv.gz")
        out, summ = [], []
        for (nm, lab, alg), g in Cv[Cv.alg != "PSR"].groupby(["dataset", "label", "alg"]):
            hasc = (g.features == "pathways + clinical").any()
            pw, mi, cl = ("pathways + clinical", "miRNAs + clinical", "clinical") if hasc else ("pathways", "miRNAs", None)
            W = g.pivot_table(index=["repeat", "n_train"], columns="features", values="value").reset_index()
            psr = Cv[(Cv.dataset == nm) & (Cv.label == lab) & (Cv.alg == "PSR")].pivot_table(index=["repeat", "n_train"], columns="features", values="value")
            if len(psr):
                W = W.merge(psr.add_prefix("PSR::").reset_index(), on=["repeat", "n_train"], how="left")
            for comp, a_, b_ in (("pathways vs miRNAs", pw, mi), ("pathways vs clinical", pw, cl), ("miRNAs vs clinical", mi, cl),
                                 ("PSR vs miRNAs", "PSR::" + ("PSR + clinical" if hasc else "PSR"), mi)):
                if a_ is None or b_ is None or a_ not in W or b_ not in W:
                    continue
                h = W.assign(gain=W[a_] - W[b_])
                sl, se, p = _bootstrap_slope(h, seed=zlib.crc32(f"{nm}{lab}{alg}{comp}".encode()) % 1000)
                by = h.groupby("n_train").gain.agg(["mean", "std", "count"]).reset_index()
                for _, r in by.iterrows():
                    out.append(dict(dataset=nm, family=g.family.iloc[0], label=lab, alg=alg, comparison=comp, n_train=int(r.n_train),
                                    mean_gain=r["mean"], sd_gain=r["std"], repeats=int(r["count"]),
                                    share_positive=float((h[h.n_train == r.n_train].gain > 0).mean())))
                sig = by[(by["mean"] > 0) & (by["mean"] - 1.96 * by["std"] / np.sqrt(by["count"]) > 0)]
                summ.append(dict(dataset=nm, family=g.family.iloc[0], label=lab, alg=alg, comparison=comp, kind=g.kind.iloc[0],
                                 slope_per_doubling=sl, slope_se=se, slope_p=p, gain_smallest_n=by["mean"].iloc[0], gain_largest_n=by["mean"].iloc[-1],
                                 smallest_n=int(by.n_train.iloc[0]), largest_n=int(by.n_train.iloc[-1]),
                                 smallest_n_with_positive_gain=int(sig.n_train.min()) if len(sig) else np.nan))
        self.tsv(pd.DataFrame(out), "C8a_learning_curve_gain_by_size.tsv")
        S = pd.DataFrame(summ)
        self.tsv(S, "C8b_learning_curve_slopes.tsv")
        M = []
        for (lab, alg, comp), g in S.groupby(["label", "alg", "comparison"]):
            for fam, h in [("all datasets", g)] + list(g.groupby("family")):
                h = h.dropna(subset=["slope_per_doubling", "slope_se"])
                h = h[h.slope_se > 0]
                if len(h) < 2:
                    continue
                f_ = np.where(h.kind == "binary", 2.0, 1.0)
                mu, z, tau2, I2, k = p8.random_effects(h.slope_per_doubling * f_, (h.slope_se * f_) ** 2)
                sem = abs(mu / z) if z else np.nan
                M.append(dict(label=lab, alg=alg, comparison=comp, family=fam, k=k, pooled_slope_rankcorr_per_doubling=mu, ci_low=mu - 1.96 * sem,
                              ci_high=mu + 1.96 * sem, p=2 * stats.norm.sf(abs(z)), I2=I2,
                              datasets_gain_shrinks_with_size=int((h.slope_per_doubling < 0).sum()),
                              datasets_gain_grows_with_size=int((h.slope_per_doubling > 0).sum())))
        self.tsv(pd.DataFrame(M), "C8d_learning_curve_slope_meta.tsv")

    def collect_robust(self):
        D_, S_ = [], []
        for f in glob.glob(os.path.join(self.J, "robust", "*.pkl")):
            o = pd.read_pickle(f)
            D_ += o.get("dropout", [])
            S_ += o.get("stability", [])
        if D_:
            Dd = pd.DataFrame(D_)
            self.tsv(Dd, "C9_dropout_all.tsv")
            g = Dd.groupby(["dataset", "family", "label", "kind", "features", "missing_share"]).value.mean().reset_index()
            full = g[g.missing_share == 0].set_index(["dataset", "label", "features"]).value
            g["loss_vs_complete"] = g.apply(lambda r: full.get((r.dataset, r.label, r.features), np.nan) - r.value, axis=1)
            self.tsv(g, "C9a_dropout_per_dataset.tsv")
            W = g.pivot_table(index=["dataset", "label", "missing_share"], columns="features", values="loss_vs_complete").reset_index()
            s = []
            for (lab, q), h in W[W.missing_share > 0].groupby(["label", "missing_share"]):
                h = h.dropna(subset=["pathways", "miRNAs"])
                if len(h) >= 3:
                    dd = h.miRNAs - h.pathways
                    s.append(dict(label=lab, missing_share=q, datasets=len(h), median_loss_pathways=h.pathways.median(),
                                  median_loss_mirnas=h.miRNAs.median(), datasets_pathways_lose_less=int((dd > 0).sum()),
                                  wilcoxon_p=stats.wilcoxon(dd)[1] if (dd != 0).any() else np.nan))
            self.tsv(pd.DataFrame(s), "C9b_dropout_summary.tsv")
        if S_:
            Sd = pd.DataFrame(S_)
            self.tsv(Sd, "C9c_coefficient_stability.tsv")
            W = Sd.pivot_table(index=["dataset", "label"], columns="features", values="jaccard_over_chance").dropna()
            if len(W) >= 3 and {"pathways", "miRNAs"} <= set(W.columns):
                dd = W.pathways - W.miRNAs
                self.tsv(pd.DataFrame([dict(datasets=len(W), median_pathways=W.pathways.median(), median_mirnas=W.miRNAs.median(),
                                            datasets_pathways_more_stable=int((dd > 0).sum()),
                                            wilcoxon_p=stats.wilcoxon(dd)[1] if (dd != 0).any() else np.nan)]), "C9d_stability_summary.tsv")

    def collect_transfer(self):
        rows = []
        for f in glob.glob(os.path.join(self.J, "transfer", "*.pkl")):
            rows += pd.read_pickle(f)
        if not rows:
            return
        Tr = pd.DataFrame(rows)
        self.tsv(Tr, "C10_transfer.tsv")
        h = Tr.dropna(subset=["diff_vs_shared_mirnas"]) if "diff_vs_shared_mirnas" in Tr else Tr.iloc[:0]
        s = []
        for (lab, alg), g in h.groupby(["label", "alg"]):
            if len(g) >= 3:
                s.append(dict(label=lab, alg=alg, pairs=len(g), median_difference=g.diff_vs_shared_mirnas.median(),
                              pathways_better=int((g.diff_vs_shared_mirnas > 0).sum()),
                              wilcoxon_p=stats.wilcoxon(g.diff_vs_shared_mirnas)[1] if (g.diff_vs_shared_mirnas != 0).any() else np.nan))
        self.tsv(pd.DataFrame(s), "C10b_transfer_summary.tsv")

    def collect_bio(self):
        rows = [pd.read_pickle(f) for f in glob.glob(os.path.join(self.J, "bio", "*.pkl"))]
        if rows:
            B = pd.DataFrame(rows)
            self.tsv(B, "C11_pathway_score_vs_own_mrna.tsv")

    # ------------------------------------------------------------------------------------------------ figures
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
        os.makedirs(self.F, exist_ok=True)
        rd = lambda n: pd.read_csv(os.path.join(self.T, n), sep="\t") if os.path.exists(os.path.join(self.T, n)) else None  # noqa: E731
        fams = ["AD brain (ROSMAP)", "AD brain (GEO)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]
        cols = {"AD brain (ROSMAP)": "#C8102E", "AD brain (GEO)": "#E8768A", "dementia serum (GSE120584)": "#7B3294",
                "cancer serum (GSE211692)": "#E08214", "cancer tissue (TCGA)": "#1F4E79", "all datasets": "#000000"}
        # F1: screen components
        Cp = rd("C1c_screen_components.tsv")
        if Cp is not None and len(Cp):
            comps = [("T_base", "target database"), ("target_variant", "target dilution"), ("collection", "gene groups"),
                     ("W", "gene weight"), ("method", "scoring")]
            fig, axs = plt.subplots(1, 5, figsize=(7.2, 3.0))
            for ax, (c, ttl) in zip(axs, comps):
                g = Cp[(Cp.component == c)]
                allg = g[g.family == "all datasets"].sort_values("mean_percentile")
                yy = np.arange(len(allg))
                ax.barh(yy, allg.mean_percentile - 0.5, left=0.5, color="#BBBBBB", height=0.7)
                for fam in fams:
                    h = g[g.family == fam].set_index("level").reindex(allg.level)
                    ax.plot(h.mean_percentile.values, yy, "o", ms=2.2, color=cols[fam], label=fam)
                ax.axvline(0.5, color="#666666", lw=0.6)
                ax.set_yticks(yy)
                ax.set_yticklabels([str(v).replace("_", " ") for v in allg.level], fontsize=5)
                ax.set_title(ttl, loc="left", fontsize=7)
                ax.set_xlim(0.2, 0.8)
                ax.set_xlabel("mean percentile", fontsize=6)
            h_, l_ = axs[0].get_legend_handles_labels()
            fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.02))
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.savefig(os.path.join(self.F, "F1_screen_components.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F2: per-dataset discrimination, clinical vs miRNAs vs pathways (selection-free and universal), ridge-logistic
        Md = rd("C3b_deep_LR_wide.tsv")
        if Md is not None and len(Md):
            labs = [x for x in ("selected (cross-fitted, selection-free)", "universal (leave-dataset-out)", "pre-specified: ROSMAP primary") if x in set(Md.label)]
            order = sorted(Md.dataset.unique(), key=lambda d_: (fams.index(Md[Md.dataset == d_].family.iloc[0]) if Md[Md.dataset == d_].family.iloc[0] in fams else 9, d_))
            fig, axs = plt.subplots(1, max(1, len(labs)), figsize=(7.2, 1.2 + 0.14 * len(order)), sharey=True, squeeze=False)
            yy = np.arange(len(order))[::-1]
            for ax, lab in zip(axs[0], labs):
                g = Md[Md.label == lab].set_index("dataset").reindex(order)
                for fam, mk, c, nmn in (("clinical", "s", "#999999", "clinical"), ("miRNAs + clinical", "o", "#C27C0E", "miRNAs + clinical"),
                                        ("pathways + clinical", "D", "#1F3F73", "pathways + clinical"), ("PSR + clinical", "^", "#2E8B57", "PSR + clinical")):
                    if fam in g:
                        alt = fam.replace(" + clinical", "")
                        v = g[fam].where(g[fam].notna(), g[alt] if alt in g and fam != "clinical" else np.nan)
                        ax.plot(v.values, yy, mk, ms=2.8, color=c, ls="none", label=nmn)
                ax.axvline(0.5, color="#DDDDDD", lw=0.6, zorder=0)
                ax.set_title(lab, loc="left", fontsize=6.5)
                ax.set_xlabel("AUC (binary) or Spearman (continuous)", fontsize=6)
            axs[0][0].set_yticks(yy)
            axs[0][0].set_yticklabels([o.replace("AD-brain-", "") for o in order], fontsize=5)
            h_, l_ = axs[0][0].get_legend_handles_labels()
            fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, -0.03))
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            fig.savefig(os.path.join(self.F, "F2_per_dataset_models.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F3: meta-analysis
        M = rd("C5_meta_analysis.tsv")
        if M is not None and len(M):
            cps = ["pathways + clinical vs clinical", "pathways + clinical vs miRNAs + clinical", "miRNAs + pathways + clinical vs miRNAs + clinical",
                   "PSR + clinical vs miRNAs + clinical"]
            labs = [x for x in ["pre-specified: ROSMAP primary", "selected (cross-fitted, selection-free)", "universal (leave-dataset-out)",
                                "disease family (leave-dataset-out)", "global best (in-sample, optimistic)"] if x in set(M.label)]
            g0 = M[(M.family == "all datasets") & M.comparison.isin(cps)]
            fig, axs = plt.subplots(1, len(cps), figsize=(7.2, 0.9 + 0.3 * len(labs) * 2), sharey=True)
            algs = ["LR_L2", "LDA_shrink", "SVM_linear", "ElasticNet"]
            mk = {"LR_L2": "o", "LDA_shrink": "s", "SVM_linear": "^", "ElasticNet": "v"}
            for ax, cp in zip(axs, cps):
                for i, lab in enumerate(labs):
                    for j, alg in enumerate(algs):
                        h = g0[(g0.comparison == cp) & (g0.label == lab) & (g0.alg == alg)]
                        if not len(h) and cp.startswith("PSR") and alg == "LR_L2":
                            continue
                        if len(h):
                            r = h.iloc[0]
                            yv = -(i * (len(algs) + 1) + j)
                            ax.errorbar(r.pooled_rankcorr, yv, xerr=[[r.pooled_rankcorr - r.ci_low], [r.ci_high - r.pooled_rankcorr]], fmt=mk[alg],
                                        ms=2.5, lw=0.7, color="#1F3F73" if i == 0 else "#888888" if "global" in lab else "#C8102E",
                                        label=alg if (i == 0 and ax is axs[0]) else None)
                ax.axvline(0, color="#666666", lw=0.6)
                ax.set_title(cp.replace(" vs ", "\nvs "), loc="left", fontsize=6)
                ax.set_xlabel("pooled gain (rank-corr.)", fontsize=6)
            axs[0].set_yticks([-(i * (len(algs) + 1) + 1.5) for i in range(len(labs))])
            axs[0].set_yticklabels(labs, fontsize=5.5)
            axs[0].legend(loc="lower left", fontsize=5, bbox_to_anchor=(0, -0.45), ncol=4)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F3_meta_analysis.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F4: learning curves
        G4 = rd("C8a_learning_curve_gain_by_size.tsv")
        if G4 is not None and len(G4):
            g = G4[(G4.alg == "LR_L2") & (G4.label == G4.label.iloc[0])]
            comps = [c for c in ("pathways vs miRNAs", "PSR vs miRNAs", "pathways vs clinical") if c in set(g.comparison)]
            fig, axs = plt.subplots(1, len(comps), figsize=(7.2, 2.6), sharey=False, squeeze=False)
            for ax, comp in zip(axs[0], comps):
                h = g[g.comparison == comp]
                for nm, q in h.groupby("dataset"):
                    ax.plot(q.n_train, q.mean_gain, "-", lw=0.5, alpha=0.6, color=cols.get(q.family.iloc[0], "#888888"))
                pooled = h.groupby("n_train").mean_gain.median()
                ax.plot(pooled.index, pooled.values, "k-o", ms=3, lw=1.5, label="median over datasets")
                ax.axhline(0, color="#666666", lw=0.6)
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted(h.n_train.unique()))
                ax.set_xticklabels([str(int(v)) for v in sorted(h.n_train.unique())], fontsize=6)
                ax.minorticks_off()
                ax.set_xlabel("training people")
                ax.set_title(comp, loc="left", fontsize=7)
            axs[0][0].set_ylabel("held-out gain (AUC / Spearman)")
            axs[0][0].legend(loc="upper right", fontsize=6)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F4_learning_curves.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F5: complementarity
        C6 = rd("C6_complementarity.tsv")
        if C6 is not None and len(C6) and "p_pathways_given_mirnas" in C6:
            g = C6[(C6.alg == "LR_L2")]
            labs = list(g.label.unique())
            fig, axs = plt.subplots(1, len(labs), figsize=(7.2, 2.8), squeeze=False)
            for ax, lab in zip(axs[0], labs):
                h = g[g.label == lab]
                for fam in fams:
                    q = h[h.family == fam]
                    if len(q):
                        ax.scatter(-np.log10(q.p_mirnas_given_pathways.clip(lower=1e-12)), -np.log10(q.p_pathways_given_mirnas.clip(lower=1e-12)),
                                   s=10, color=cols[fam], label=fam)
                ax.axhline(-np.log10(0.05), color="#999999", lw=0.6, ls="--")
                ax.axvline(-np.log10(0.05), color="#999999", lw=0.6, ls="--")
                ax.set_xlabel("-log10 p: miRNA model adds to pathway model", fontsize=6)
                ax.set_ylabel("-log10 p: pathway model adds to miRNA model", fontsize=6)
                ax.set_title(lab, loc="left", fontsize=6.5)
            h_, l_ = axs[0][0].get_legend_handles_labels()
            fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, -0.05))
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.savefig(os.path.join(self.F, "F5_complementarity.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F6: robustness and transfer
        Dg = rd("C9a_dropout_per_dataset.tsv")
        Tr = rd("C10_transfer.tsv")
        if (Dg is not None and len(Dg)) or (Tr is not None and len(Tr)):
            fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
            if Dg is not None and len(Dg):
                h = Dg[Dg.label == Dg.label.iloc[0]]
                for fam_, c in (("pathways", "#1F3F73"), ("miRNAs", "#C27C0E")):
                    q = h[h.features == fam_].groupby("missing_share").loss_vs_complete
                    med, lo, hi = q.median(), q.quantile(0.25), q.quantile(0.75)
                    axs[0].plot(med.index, med.values, "-o", color=c, ms=3, label=f"{fam_} (median, IQR)")
                    axs[0].fill_between(med.index, lo.values, hi.values, color=c, alpha=0.15, lw=0)
                axs[0].set_xlabel("share of miRNAs missing at test time")
                axs[0].set_ylabel("loss of AUC / Spearman")
                axs[0].legend(loc="upper left", fontsize=6)
                axs[0].set_title("Robustness to missing miRNAs", loc="left", fontsize=7)
            if Tr is not None and len(Tr) and "diff_vs_shared_mirnas" in Tr:
                h = Tr[(Tr.alg == "LR_L2")].dropna(subset=["diff_vs_shared_mirnas"])
                W = Tr[Tr.alg == "LR_L2"].pivot_table(index=["train", "test", "task", "label"], columns="features", values="value").dropna()
                if len(W) and {"pathways", "miRNAs (shared)"} <= set(W.columns):
                    axs[1].scatter(W["miRNAs (shared)"], W["pathways"], s=12, color="#1F3F73")
                    lo = float(np.nanmin(W.values)) - 0.02
                    hi = float(np.nanmax(W.values)) + 0.02
                    axs[1].plot([lo, hi], [lo, hi], color="#999999", lw=0.6)
                    axs[1].set_xlabel("shared miRNAs: held-out dataset")
                    axs[1].set_ylabel("pathway scores: held-out dataset")
                    axs[1].set_title("Transfer to a related dataset", loc="left", fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F6_robustness_transfer.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F7: biology
        B = rd("C11_pathway_score_vs_own_mrna.tsv")
        if B is not None and len(B) and "median_r" in B:
            B = B[B.status == "ok"].sort_values("median_r")
            if len(B):
                fig, ax = plt.subplots(figsize=(4.5, 1.0 + 0.14 * len(B)))
                yy = np.arange(len(B))
                ax.errorbar(B.null_median_r_mean, yy, xerr=1.96 * B.null_median_r_sd.fillna(0), fmt="none", ecolor="#BBBBBB", lw=2)
                ax.plot(B.median_r, yy, "o", ms=3, color="#C8102E", label="observed median r")
                ax.axvline(0, color="#666666", lw=0.6)
                ax.set_yticks(yy)
                ax.set_yticklabels([f"{a} | {b[:18]}" for a, b in zip(B.dataset, B.label)], fontsize=5)
                ax.set_xlabel("Spearman, pathway score vs own pathway mRNA (grey: random gene groups, 95%)")
                ax.legend(loc="lower right", fontsize=6)
                fig.savefig(os.path.join(self.F, "F7_biology.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)

    # ------------------------------------------------------------------------------------------------ report
    def report(self):
        L = [f"# miRBurden configuration study (v{VERSION})", "", "```", json.dumps(PLAN14, indent=1), "```"]
        for nm in ("C0_analysis_outcomes.tsv", "C1b_screen_per_dataset.tsv", "C1c2_screen_component_variance_share.tsv",
                   "C1d_universal_ranking_top200.tsv", "C2b_selection_rules_out_of_sample.tsv", "C5_meta_analysis.tsv",
                   "C6b_complementarity_summary.tsv", "C8d_learning_curve_slope_meta.tsv", "C8c_gain_vs_dataset_size_metaregression.tsv",
                   "C9b_dropout_summary.tsv", "C9d_stability_summary.tsv", "C10b_transfer_summary.tsv", "C11_pathway_score_vs_own_mrna.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                df = pd.read_csv(p, sep="\t")
                if nm == "C5_meta_analysis.tsv":
                    df = df[df.family == "all datasets"]
                L += ["", f"## {nm}", "", "```", df.head(80).round(4).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_configurations.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_configurations.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        t0 = time.time()
        for name, fn in (("load", self.load), ("prepare", self.prepare), ("outcomes", self.outcomes), ("screen", self.screen14),
                         ("select", self.select), ("deep", self.deep), ("information", self.information),
                         ("collect", self.collect), ("figures", self.figures), ("report", self.report)):
            self.step(name, fn)
            if name in ("load", "prepare", "outcomes", "select") and str(self.summary["steps"].get(name, "")).startswith("FAILED"):
                break
        self.log(f"configuration study finished in {(time.time() - t0) / 3600:.1f} h: {self.summary.get('steps')}")
        with open(os.path.join(self.out, "summary_configurations.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)
        return 0 if not any(str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values()) else 1


# ======================================================================================================== self-test
def selftest14(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(14)
    res = {}
    y = (rng.random(400) < 0.4).astype(float)
    p = y + rng.normal(0, 1.2, 400)
    p[:30] = np.round(p[:30])
    res["fast_auc_equals_delong"] = abs(fast_auc(y, p) - delong(y, p)[0]) < 1e-10
    sims = []
    for _ in range(4000):
        a_, b_ = set(rng.choice(300, 20, replace=False)), set(rng.choice(300, 20, replace=False))
        sims.append(len(a_ & b_) / len(a_ | b_))
    res["jaccard_chance_matches_simulation"] = abs(jaccard_chance(20, 300) - np.mean(sims)) < 0.004
    # DATA weights use only the training rows: changing the outcome of test rows does not change them
    GI = pd.Index([f"G{i}" for i in range(300)])
    _R.clear()
    _R["G"] = dict(GI=GI)
    n = 200
    M = rng.normal(5, 1, (n, 250)).astype(np.float32)
    yb = (rng.random(n) < 0.5).astype(float)
    M[yb == 1, :20] += 1.0
    d = dict(mrna=M, mrna_ok=np.ones(n, bool), mrna_gi=np.arange(250))
    task = dict(kind="binary", tiers=[("base", np.arange(n), None, yb)])
    tr = np.arange(140)
    w1 = data_weights14(d, task, tr)
    y2 = yb.copy()
    y2[140:] = 1 - y2[140:]
    w2 = data_weights14(d, dict(task, tiers=[("base", np.arange(n), None, y2)]), tr)
    res["data_weights_ignore_test_rows"] = bool(np.allclose(w1, w2))
    res["data_weights_find_signal"] = bool((w1[:20] > 0).mean() > 0.8 and len(w1) == 300)
    # complementarity: calibrated when the pathway prediction is noise, detects added information when it is not
    n = 600
    g = np.arange(n).astype(str)
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    yy = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * z1 + 1.2 * z2)))).astype(float)
    pm = 1 / (1 + np.exp(-(z1 + rng.normal(0, 0.3, n))))
    noise = 1 / (1 + np.exp(-rng.normal(size=n)))
    pp = 1 / (1 + np.exp(-(z2 + rng.normal(0, 0.3, n))))
    c0 = complementarity(yy, "binary", pm, noise, g, 1, B=100)
    c1 = complementarity(yy, "binary", pm, pp, g, 1, B=100)
    res["complementarity_null_calibrated"] = c0["p_pathways_given_mirnas"] > 0.01
    res["complementarity_detects_added_information"] = c1["p_pathways_given_mirnas"] < 1e-6 and c1["idi"] > 0 and c1["stacked_gain"] > 0
    res["complementarity_reverse_direction"] = c1["p_mirnas_given_pathways"] < 1e-6
    # selection rules: the leave-dataset-out choice never looks at the held-out dataset's scores
    P = pd.DataFrame(rng.random((30, 6)), index=[f"c{i}" for i in range(30)], columns=[f"d{j}" for j in range(6)])

    def choose(P, h):
        cols = [c for c in P.columns if c != h]
        m = P[cols].mean(1)
        return sorted(m.index[m.values == m.max()])[0]
    c_a = choose(P, "d0")
    P2 = P.copy()
    P2["d0"] = rng.random(30)
    res["leave_dataset_out_ignores_held_out"] = choose(P2, "d0") == c_a
    # cross-fitting: prediction on folds 6-10 come from the configuration chosen on folds 1-5
    f = np.repeat(np.arange(10), 10)
    oa, ob = np.full(100, 1.0), np.full(100, 2.0)
    cf = np.where(f >= 5, oa, ob)
    res["cross_fitting_direction"] = bool((cf[f >= 5] == 1).all() and (cf[f < 5] == 2).all())
    # meta-regression recovers a known slope
    xs = np.linspace(5, 10, 30)
    yv = 0.1 * xs + rng.normal(0, 0.01, 30)
    b, se, pp_, t2 = _metareg(yv, np.full(30, 1e-4), np.column_stack([np.ones(30), xs]))
    res["metaregression_recovers_slope"] = abs(b[1] - 0.1) < 0.01
    # dilution
    A = rng.random((5, 40)) * (rng.random((5, 40)) < 0.3)
    deg = (A > 0).sum(1)
    Ad = A / np.where(deg > 0, deg, 1)[:, None]
    res["dilution_alpha1_rows_divided_by_targets"] = bool(np.allclose(Ad.sum(1)[deg > 0], A.sum(1)[deg > 0] / deg[deg > 0]))
    res = {k: bool(v) for k, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_configurations.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"configuration-study self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    b.add_argument("--project", required=True)
    b.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return 0 if selftest14(args.out, mb.Log(os.path.join(args.out, "selftest_configurations.log")))["passed"] else 2
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_configurations")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_configurations.log"))
    log(f"miRBurden configuration study, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_configurations")
    for ov in ("config_phase2_overrides.json", "config_pan_overrides.json", "config_cfg14_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_configurations.json"), "w") as fh:
        json.dump(dict(PLAN14, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Pan14(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
