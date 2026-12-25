#!/usr/bin/env python
"""
miRBurden algorithm study (v18): a person-level, disease-specific miRNA burden score built from the targets of each miRNA, the
importance of those targets for the disease cell type, and the pathways they belong to.

    S = X W,   W = T diag(w) G           (person x miRNA abundance, miRNA x gene targets, gene weights, gene x pathway membership)

The study is about the ALGORITHM: which design choices make a good score, how performance moves when one choice changes, which
recipe works for which disease, how the score is used for classification, and what it says about each person.

  G  configurations   every target map (miRTarBase newest and v10, all and strong evidence; single laboratory methods: reporter,
                      western blot, qPCR, CLIP; TarBase all / high / low / neural; miRTarBase-TarBase consensus; TargetScan) x
                      dilution 0 / 0.5 / 1 x every gene-set collection x every gene weight (uniform, gnomAD constraint, CRISPR:
                      CRISPRbrain neuron survival for dementia and DepMap lineage dependency for cancer, CRISPRbrain oxidative-stress,
                      lysosomal and lysosomal + oxidative-stress screens, expression, disease prior) x scoring (SUM, LOGSUM, ZSUM,
                      ZIDF, PLAGE), in every cohort, closed-form ridge, the folds of runs 12-16
  T  transitions      paired change in performance when one design choice changes, two-way interactions, variance shared by all
                      cohorts vs cohort-specific, transfer of configuration rankings, best recipes per disease family, design rules
  A  algorithm        (1) configuration selected inside every training fold (leave-one-out error of the training people),
                      (2) ensemble of the best configurations (non-negative stacking), (3) a ready recipe learned on the OTHER cohorts
  L  learners         the 15 tuned learners of runs 12-16 on pathway scores, miRNAs, both, each with and without clinical data;
                      AutoML (learner chosen by inner cross-validation)
  R  AD               20 fold splits (5 for the learners) in the AD cohorts; models trained in ROSMAP applied to the small GEO brain cohorts
  P  persons          pathway burden profile of every person, risk strata, pathways that carry each person's predicted risk

Every scale, penalty, configuration, ensemble weight and learner is chosen on the training people of the fold. Individual-level files
stay in results/private_algo.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gc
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
import scipy.sparse as sp
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirb16_core as k16  # noqa: E402
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
import mirburden12 as m12  # noqa: E402
import mirburden13 as m13  # noqa: E402
import mirburden14 as m14  # noqa: E402
import mirburden15 as m15  # noqa: E402
import mirburden16 as m16  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "18.0.0"
SEED = 20261223
_R = m16._R
_safe = m14._safe
K = 10

METHODS = ("SUM", "LOGSUM", "ZSUM", "ZIDF", "PLAGE")
METHOD_LABEL = {"SUM": "abundance sum", "LOGSUM": "sum of log target load per gene", "ZSUM": "sum of standardised log expression",
                "ZIDF": "ZSUM weighted by targeting specificity", "PLAGE": "first principal component of the targeting miRNAs"}
WEIGHTS = ("UNIFORM", "CONSTRAINT", "CRISPR", "CRISPR_OXIDATIVE", "CRISPR_LYSOSOMAL", "CRISPR_LYSO_OXIDATIVE", "EXPRESSION", "PRIOR")
WEIGHT_LABEL = {"UNIFORM": "uniform", "CONSTRAINT": "gnomAD constraint (LOEUF)", "CRISPR": "CRISPR (CRISPRbrain neuron survival / DepMap lineage)",
                "CRISPR_OXIDATIVE": "CRISPRbrain oxidative stress", "CRISPR_LYSOSOMAL": "CRISPRbrain lysosomal failure",
                "CRISPR_LYSO_OXIDATIVE": "CRISPRbrain lysosomal + oxidative stress", "EXPRESSION": "tissue expression", "PRIOR": "disease prior genes"}
CRISPR_CONTEXTS = {"CRISPR_OXIDATIVE": (r"antioxidant", r"psap"), "CRISPR_LYSOSOMAL": (r"psap", r"antioxidant"), "CRISPR_LYSO_OXIDATIVE": (r"psap.*antioxidant|antioxidant.*psap", None)}
ALPHAS = (0.0, 0.5, 1.0)
PLAGE_MAX_PATHWAYS = 1000                 # PLAGE (one eigenvector per pathway and fold) for collections up to this size
MIR_REPS = ("miRNAs (log)", "miRNAs (abundance)", "miRNAs (log, unscaled)", "seed families", "PCA of miRNAs")
REF = "miRNAs (log)"
LEARNERS = ("LR_L2", "LDA_shrink", "NaiveBayes", "kNN", "LR_L1", "SVM_linear", "RF", "ExtraTrees", "HistGB", "XGBoost", "SVM_RBF", "MLP",
            "ElasticNet", "SoftVoting", "Stacking")
NO_INNER = ("SoftVoting", "Stacking")
LREPS = ("miRNAs", "pathway scores (selected)", "pathway scores (recipe)", "miRNAs + pathway scores")
REPEATS = 20
LEARNER_REPEATS = 5
TOP_LIBRARY = 200
ALGO = {"sel": "miRBurden: configuration selected in training", "ens": "miRBurden: ensemble of configurations",
        "rec": "miRBurden: recipe learned on other cohorts", "recf": "miRBurden: recipe learned on other cohorts of the same disease family",
        "top": "miRBurden: top-10 configurations averaged", "plus": "miRBurden + miRNAs: ensemble", "mens": "miRNAs: ensemble of miRNA models",
        "msel": "miRNAs: model selected in training", "after": "best configuration chosen after the fact (optimistic reference)"}
MAP_LABEL = {"consensus_mtb_tarbase": "consensus miRTarBase-TarBase", "tarbase_all": "TarBase all", "tarbase_high": "TarBase high",
             "tarbase_low": "TarBase low", "tarbase_neural": "TarBase neural", "targetscan": "TargetScan"}

PLAN18 = {
    "version": VERSION, "seed": SEED,
    "aim": "a person-level, disease-specific miRNA burden score: which design choices make it good, which recipe for which disease, how it "
           "classifies with 15 learners, and what it says about each person",
    "score": "S = X W, W = T diag(w) G; scored per person; every scale estimated on the training people",
    "cohorts": "42 main cohorts (AD brain NanoString and small RNA-seq, dementia serum, 13 serum cancers, 26 TCGA tumour types); 3 small GEO AD "
               "brain cohorts for external application",
    "algorithm": {k: ALGO[k] for k in ("sel", "ens", "rec", "recf", "plus")},
    "performance": "out-of-fold AUC (Spearman for the three stage outcomes) on the folds of runs 12-16; differences shown with 95 % intervals "
                   "(random effects over cohorts, influence-function standard errors per cohort) and the share of cohorts in which the score is higher",
    "reference_models": "miRNA ridge (log), miRNA ensembles, clinical variables, the same 15 learners on miRNAs",
}


# ======================================================================================================== infrastructure
def _run18(name, args):
    fn = globals().get(name)
    if fn is None:
        return m16._run(name, args)
    try:
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-900:]}"


def _out18(sub, *parts, ext=".pkl"):
    return os.path.join(_R["dir18"], sub, _safe("__".join(map(str, parts))) + ext)


def cid_of(base, alpha, coll, W, M):
    return f"{base}@{alpha:g}|{coll}|{W}|{M}"


def parse_cid(c):
    a, coll, W, M = c.split("|")
    base, alpha = a.rsplit("@", 1)
    return base, float(alpha), coll, W, M


def folds18(c, rep):
    if rep == 0:
        return m16.cv_folds(c)
    return m9.gfolds(c["y"], c["kind"], c["groups"], (int(c["seed"]) + 104729 * int(rep)) % (2 ** 31))


def map_matrix(base, alpha):
    A = _R["csr"][base]
    if alpha == 0:
        return A
    deg = np.diff(A.indptr).astype(float)
    f = np.where(deg > 0, deg, 1.0) ** -float(alpha)
    return (sp.diags(f.astype(np.float32)) @ A).tocsr()


def gene_weight(context, W):
    return m16.gene_weight(context, W)


def weights_for(c):
    return [W for W in WEIGHTS if gene_weight(c["context"], W) is not None]


def collections():
    return list(_R["G"]["coll"])


def sum_scores(X, Wm):
    S = X @ Wm
    good = S.std(0) > 1e-12 * np.maximum(np.abs(S).mean(0), 1e-300)
    return S, good


def zidf_weights(A, Sc_ok, Wm):
    """ZIDF: c_mP x log2(1 + enrichment of P among m's targets) (runs 9-13)."""
    Ab = (A > 0).astype(np.float32)
    tm = np.asarray(Ab.sum(1)).ravel()
    N = max(int((np.asarray(Ab.sum(0)).ravel() > 0).sum()), 1)
    size = np.asarray(Sc_ok.sum(1)).ravel()
    frac = np.asarray((Ab @ Sc_ok.T).todense()) / np.where(size > 0, size, 1)[None, :]
    enr = frac / np.where(tm > 0, tm / N, 1)[:, None]
    return Wm * np.log2(1 + enr)


def plage_block(Zt, Ze, Wm, iters=60):
    """PLAGE on the training people: first principal component of the z-scored targeting miRNAs of each pathway, each miRNA scaled by
    sign(c_mP) sqrt|c_mP| (runs 9-13); all pathways at once by block power iteration on the training correlation matrix; sign set to
    agree with ZSUM on the training people. -> z-scored (train, test)"""
    n = Zt.shape[0]
    C = (Zt.T @ Zt) / n
    Wm = np.asarray(Wm, float)
    D = np.sign(Wm) * np.sqrt(np.abs(Wm))
    V = np.abs(D)
    V /= np.where(np.linalg.norm(V, axis=0) > 0, np.linalg.norm(V, axis=0), 1)[None, :]
    for _ in range(iters):
        V = D * (C @ (D * V))
        nv = np.linalg.norm(V, axis=0)
        V /= np.where(nv > 0, nv, 1)[None, :]
    Uload = D * V
    a, b = Zt @ Uload, Ze @ Uload
    ref = Zt @ Wm
    sgn = np.sign(((a - a.mean(0)) * (ref - ref.mean(0))).sum(0))
    sgn[sgn == 0] = 1
    a, b = a * sgn, b * sgn
    z = k16.fit_z(a)
    return k16.apply_z(a, z), k16.apply_z(b, z)


def logsum_load(X, A):
    """Target load of every gene: U_ig = sum_m x_im A_mg (n x genes, dense)."""
    return np.asarray((A.T @ X.T).T, dtype=np.float32)


def logsum_fold(U, tr, te):
    """log(1 + U / median of the training people's positive load) per gene."""
    Ut = U[tr]
    med = np.nanmedian(np.where(Ut > 0, Ut, np.nan), axis=0)
    med = np.where(np.isfinite(med) & (med > 0), med, 1.0).astype(np.float32)
    return np.log1p(np.clip(U[tr], 0, None) / med), np.log1p(np.clip(U[te], 0, None) / med)


def fold_features_cfg(M, tr, te, S=None, Zt=None, Ze=None, Wm=None, Wz=None, LUt=None, LUe=None, Sw=None):
    """Pathway features of training and test people for one aggregation; every location and scale from the training people."""
    if M == "SUM":
        a, b = S[tr], S[te]
        p = k16.fit_scale(a)
        return k16.apply_scale(a, p), k16.apply_scale(b, p)
    if M in ("ZSUM", "ZIDF"):
        Wx = Wm if M == "ZSUM" else Wz
        a, b = Zt @ Wx, Ze @ Wx
        p = k16.fit_scale(a)
        return k16.apply_scale(a, p), k16.apply_scale(b, p)
    if M == "LOGSUM":
        a, b = np.asarray((Sw @ LUt.T).T), np.asarray((Sw @ LUe.T).T)
        z = k16.fit_z(a)
        return k16.apply_z(a, z), k16.apply_z(b, z)
    if M == "PLAGE":
        return plage_block(Zt, Ze, Wm)
    raise ValueError(M)


def config_parts(c, cidv):
    """Weights of one configuration for the miRNAs of dataset c: (Wm, Wz, Sw, cols, A) or None."""
    base, alpha, coll, W, M = parse_cid(cidv)
    if base not in _R["csr"] or coll not in _R["G"]["coll"]:
        return None
    w = gene_weight(c["context"], W)
    if w is None:
        return None
    A = map_matrix(base, alpha)[c["kidx"]]
    Sc = _R["G"]["coll"][coll]
    Wm, ok = k16.pathway_weights(A, w, Sc)
    if ok.sum() < 5:
        return None
    cols = np.where(ok)[0]
    Sc_ok = Sc[cols]
    Wm = Wm[:, cols]
    Wz = zidf_weights(A, Sc_ok, Wm) if M == "ZIDF" else None
    Sw = sp.csr_matrix(Sc_ok.multiply(np.asarray(w, np.float32)[None, :])) if M == "LOGSUM" else None
    return dict(Wm=Wm, Wz=Wz, Sw=Sw, cols=cols, A=A, M=M, coll=coll)


def features_for(c, cidv, tr, te, X=None, L=None):
    """Pathway features of configuration cidv (fold-specific scales from the training people)."""
    P = config_parts(c, cidv)
    if P is None:
        return None
    X = c["X"] if X is None else X
    L = c["L"] if L is None else L
    M = P["M"]
    if M == "SUM":
        S, good = sum_scores(X, P["Wm"])
        if good.sum() < 5:
            return None
        return fold_features_cfg("SUM", tr, te, S=S[:, good])
    if M == "LOGSUM":
        U = logsum_load(X, P["A"])
        LUt, LUe = logsum_fold(U, tr, te)
        return fold_features_cfg("LOGSUM", tr, te, LUt=LUt, LUe=LUe, Sw=P["Sw"])
    z = k16.fit_z(L[tr])
    Zt, Ze = k16.apply_z(L[tr], z), k16.apply_z(L[te], z)
    return fold_features_cfg(M, tr, te, Zt=Zt, Ze=Ze, Wm=P["Wm"], Wz=P["Wz"])


def pca_block(a, b, y, ks=(2, 5, 10, 20, 40)):
    U, s, Vt = np.linalg.svd(a, full_matrices=False)
    best = None
    for k in ks:
        if k > min(len(s), len(y) - 2):
            continue
        A_, B_ = U[:, :k] * s[:k], b @ Vt[:k].T
        pr, inf = k16.ridge_blocks([A_], [B_], y)
        if best is None or inf["press"] < best[2]["press"]:
            best = (A_, B_, inf, pr)
    return best


def mir_block(c, rname, tr, te):
    B = m16.base_blocks(c, tr, te)
    key = {"miRNAs (log)": "miRNAs (log, ridge)", "miRNAs (abundance)": "miRNAs (abundance scale, ridge)",
           "miRNAs (log, unscaled)": "miRNAs (log, unscaled ridge)", "seed families": "seed families"}.get(rname)
    if key:
        return B[key]
    a, b = B["miRNAs (log, ridge)"]
    r = pca_block(a, b, c["y"][tr])
    return (r[0], r[1]) if r is not None else (a, b)


def nnls_stack(Ztr, ytr, Zte):
    ym, zm = ytr.mean(), Ztr.mean(0)
    try:
        w, _ = nnls(Ztr - zm, ytr - ym, maxiter=50 * Ztr.shape[1])
    except Exception:  # noqa: BLE001
        w = np.zeros(Ztr.shape[1])
    if not np.isfinite(w).all() or w.sum() <= 0:
        j = int(np.argmin(((Ztr - ytr[:, None]) ** 2).sum(0)))
        w = np.zeros(Ztr.shape[1])
        w[j] = 1.0
    return ym + (Zte - zm) @ w, w


def ridge_coef(a, y, lam):
    """Coefficients of ridge_blocks' single-block model (block scaled by 1/sqrt(p), free intercept) at penalty lam, on the original columns."""
    A = a / np.sqrt(max(a.shape[1], 1))
    yc = y - y.mean()
    if A.shape[1] <= A.shape[0]:
        beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yc)
    else:
        beta = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(A.shape[0]), yc)
    return beta / np.sqrt(max(a.shape[1], 1)), float(y.mean())


def resampled_interval(d, k=K):
    """Mean of a difference over repeated k-fold splits with the corrected resampled interval (Nadeau & Bengio 2003)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    R = len(d)
    if R < 2:
        return dict(R=R, mean=float(d.mean()) if R else np.nan, low=np.nan, high=np.nan)
    se = np.sqrt((1.0 / R + 1.0 / (k - 1)) * d.var(ddof=1))
    q = stats.t.ppf(0.975, R - 1)
    return dict(R=R, mean=float(d.mean()), low=float(d.mean() - q * se), high=float(d.mean() + q * se))


def inner_score(mdl, a, y, kind, seed):
    if hasattr(mdl, "best_score_"):
        s = float(mdl.best_score_)
        return s if np.isfinite(s) else np.nan
    from sklearn.metrics import make_scorer
    from sklearn.model_selection import cross_val_score
    sc = "roc_auc" if kind == "binary" else make_scorer(m13._spearman_score)
    try:
        return float(np.nanmean(cross_val_score(mdl, a, y, cv=m13._inner(kind, seed), scoring=sc, error_score=np.nan)))
    except Exception:  # noqa: BLE001
        return np.nan


def metric(y, p, kind):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if ok.sum() < 6 or (kind == "binary" and len(np.unique(y[ok])) < 2):
        return np.nan
    return float(k16.metric_cols(y[ok], p[ok], kind))


# ======================================================================================================== G configurations
def _job_grid(args):
    """Every gene weight x scoring of one target map, dilution and collection in one cohort and fold split (closed-form ridge)."""
    dname, task, base, alpha, coll, rep = args
    fn = _out18("grid", dname, task, rep, base, alpha, coll)
    if os.path.exists(fn):
        return "done"
    c = m16.ctx(dname, task)
    y, n = c["y"], len(c["y"])
    f = folds18(c, rep)
    folds = [(k, f != k, f == k) for k in range(K) if m16.usable(c, f != k, f == k)]
    A = map_matrix(base, alpha)[c["kidx"]]
    Sc = _R["G"]["coll"][coll]
    methods = [M for M in METHODS if M != "PLAGE" or (Sc.shape[0] <= PLAGE_MAX_PATHWAYS and rep == 0)]
    prep = {}
    for W in weights_for(c):
        w = gene_weight(c["context"], W)
        Wm, ok = k16.pathway_weights(A, w, Sc)
        if ok.sum() < 5:
            continue
        cols = np.where(ok)[0]
        Sc_ok = Sc[cols]
        Wm = Wm[:, cols]
        S, good = sum_scores(c["X"], Wm)
        prep[W] = dict(Wm=Wm.astype(np.float32), cols=cols, S=S[:, good] if good.sum() >= 5 else None, scols=cols[good],
                       Wz=zidf_weights(A, Sc_ok, Wm).astype(np.float32) if "ZIDF" in methods else None,
                       Sw=sp.csr_matrix(Sc_ok.multiply(np.asarray(w, np.float32)[None, :])) if "LOGSUM" in methods else None)
    res = {}
    for W, P in prep.items():
        for M in methods:
            if M == "SUM" and P["S"] is None:
                continue
            res[cid_of(base, alpha, coll, W, M)] = dict(mse=np.full(K, np.nan), oof=np.full(n, np.nan, np.float32),
                                                       loo=np.full((n, K), np.nan, np.float16), lam=np.full(K, np.nan),
                                                       npw=int(len(P["scols"]) if M == "SUM" else len(P["cols"])),
                                                       cols=P["scols"] if M == "SUM" else P["cols"])
    U = logsum_load(c["X"], A) if "LOGSUM" in methods and prep else None
    for k, tr, te in folds:
        z = k16.fit_z(c["L"][tr])
        Zt, Ze = k16.apply_z(c["L"][tr], z), k16.apply_z(c["L"][te], z)
        LUt, LUe = logsum_fold(U, tr, te) if U is not None else (None, None)
        for W, P in prep.items():
            for M in methods:
                q = cid_of(base, alpha, coll, W, M)
                if q not in res:
                    continue
                a, b = fold_features_cfg(M, tr, te, S=P["S"], Zt=Zt, Ze=Ze, Wm=P["Wm"], Wz=P["Wz"], LUt=LUt, LUe=LUe, Sw=P["Sw"])
                pr, inf = k16.ridge_blocks([a], [b], y[tr])
                o = res[q]
                o["oof"][te] = pr
                o["loo"][tr, k] = inf["loo"]
                o["mse"][k] = inf["press"] / tr.sum()
                o["lam"][k] = inf["lam"]
    meta = {}
    for q, o in res.items():
        o["metric"] = metric(y, o["oof"], c["kind"])
        meta[q] = dict(metric=o["metric"], npw=o["npw"])
    p8._save(fn, dict(dataset=dname, task=task, rep=rep, base=base, alpha=alpha, coll=coll, n=n, res=res))
    p8._save(_out18("gridmeta", dname, task, rep, base, alpha, coll), dict(dataset=dname, task=task, rep=rep, kind=c["kind"], meta=meta))
    return "ok"


# ======================================================================================================== M miRNA models
def _job_mir(args):
    dname, task, rep = args
    fn = _out18("mir", dname, task, rep)
    if os.path.exists(fn):
        return "done"
    c = m16.ctx(dname, task)
    y, n = c["y"], len(c["y"])
    f = folds18(c, rep)
    res = {r: dict(mse=np.full(K, np.nan), oof=np.full(n, np.nan, np.float32), loo=np.full((n, K), np.nan, np.float16)) for r in MIR_REPS}
    lasso = np.full(n, np.nan)
    for k in range(K):
        tr, te = f != k, f == k
        if not m16.usable(c, tr, te):
            continue
        B = m16.base_blocks(c, tr, te)
        for r, key in (("miRNAs (log)", "miRNAs (log, ridge)"), ("miRNAs (abundance)", "miRNAs (abundance scale, ridge)"),
                       ("miRNAs (log, unscaled)", "miRNAs (log, unscaled ridge)"), ("seed families", "seed families")):
            a, b = B[key]
            pr, inf = k16.ridge_blocks([a], [b], y[tr])
            res[r]["oof"][te], res[r]["loo"][tr, k], res[r]["mse"][k] = pr, inf["loo"], inf["press"] / tr.sum()
        a, b = B["miRNAs (log, ridge)"]
        pc = pca_block(a, b, y[tr])
        if pc is not None:
            res["PCA of miRNAs"]["oof"][te], res["PCA of miRNAs"]["loo"][tr, k] = pc[3], pc[2]["loo"]
            res["PCA of miRNAs"]["mse"][k] = pc[2]["press"] / tr.sum()
        if rep == 0:
            lasso[te] = m16.lasso_predict(a, b, y[tr], c["kind"], c["groups"][tr], c["seed"] + k)
    for o in res.values():
        o["metric"] = metric(y, o["oof"], c["kind"])
    p8._save(fn, dict(dataset=dname, task=task, rep=rep, n=n, res=res, lasso=lasso))
    return "ok"


# ======================================================================================================== A algorithm
def grid_files(dname, task, rep, meta=False):
    sub = "gridmeta" if meta else "grid"
    return [_out18(sub, dname, task, rep, b, a, coll) for b in _R["csr"] for a in ALPHAS for coll in collections()]


def load_grid(dname, task, rep):
    out = {}
    for fn in grid_files(dname, task, rep):
        if os.path.exists(fn):
            out.update(pd.read_pickle(fn)["res"])
    return out


def _job_ens(args):
    dname, task, rep = args
    fn = _out18("ens", dname, task, rep)
    if os.path.exists(fn):
        return "done"
    need = grid_files(dname, task, rep) + [_out18("mir", dname, task, rep)] + ([_out18("recipe", "all", ext=".json")] if rep == 0 else [])
    if not all(os.path.exists(x) for x in need):      # never select or stack over an incomplete grid
        return "missing inputs"
    c = m16.ctx(dname, task)
    y, n, hasc = c["y"], len(c["y"]), c["C"] is not None
    f = folds18(c, rep)
    G = load_grid(dname, task, rep)
    mfile = pd.read_pickle(_out18("mir", dname, task, rep))
    Mi = mfile["res"]
    lib_pw, lib_mi = sorted(G), [r for r in MIR_REPS if r in Mi]
    allres = dict(G, **{r: Mi[r] for r in lib_mi})
    P = {ALGO[k]: np.full(n, np.nan) for k in ("sel", "ens", "top", "plus", "mens", "msel")}
    choice = {ALGO["sel"]: [None] * K, ALGO["msel"]: [None] * K}
    stackw = {ALGO["ens"]: {}, ALGO["plus"]: {}}
    if lib_pw:
        best_after = max(lib_pw, key=lambda q: G[q]["metric"] if np.isfinite(G[q]["metric"]) else -9)
        P[ALGO["after"]] = G[best_after]["oof"].astype(float)
    else:
        best_after = None
    for k in range(K):
        tr, te = f != k, f == k
        if not m16.usable(c, tr, te):
            continue

        def cand(lib):
            return [q for q in lib if np.isfinite(allres[q]["mse"][k]) and np.isfinite(allres[q]["oof"][te]).all()
                    and np.isfinite(allres[q]["loo"][tr, k].astype(float)).all()]
        cp, cm = cand(lib_pw), cand(lib_mi)
        cp = sorted(cp, key=lambda z: G[z]["mse"][k])
        if cp:
            choice[ALGO["sel"]][k] = cp[0]
            P[ALGO["sel"]][te] = G[cp[0]]["oof"][te]
            P[ALGO["top"]][te] = np.mean([G[q]["oof"][te] for q in cp[:10]], axis=0)
        if cm:
            q = min(cm, key=lambda z: Mi[z]["mse"][k])
            choice[ALGO["msel"]][k] = q
            P[ALGO["msel"]][te] = Mi[q]["oof"][te]
        for lab, lib in ((ALGO["ens"], cp[:TOP_LIBRARY]), (ALGO["mens"], cm), (ALGO["plus"], cp[:TOP_LIBRARY] + cm)):
            if not lib:
                continue
            Ztr = np.column_stack([allres[q]["loo"][tr, k] for q in lib]).astype(float)
            Zte = np.column_stack([allres[q]["oof"][te] for q in lib]).astype(float)
            pr, w = nnls_stack(Ztr, y[tr], Zte)
            P[lab][te] = pr
            if lab in stackw:
                for q, v in zip(lib, w):
                    if v > 0:
                        stackw[lab][q] = stackw[lab].get(q, 0.0) + float(v / w.sum()) / K
    recipe = {}
    if rep == 0:
        rc = json.load(open(_out18("recipe", "all", ext=".json")))
        for key, lab in (("other cohorts", ALGO["rec"]), ("same family", ALGO["recf"])):
            q = rc.get(dname, {}).get(key)
            if q and q in G:
                P[lab] = G[q]["oof"].astype(float)
                recipe[lab] = q
    q1 = cid_of("consensus_mtb_tarbase", 1.0, "RECON3D", "CONSTRAINT", "SUM")
    if q1 in G:
        P["miRBurden: P1 (run-13 configuration)"] = G[q1]["oof"].astype(float)
    for r in lib_mi:
        P[r] = Mi[r]["oof"].astype(float)
    if rep == 0 and np.isfinite(mfile["lasso"]).any():
        P["miRNAs (lasso)"] = mfile["lasso"]
    if hasc and rep == 0:
        for lab in ("clinical", "miRNAs (log) + clinical", "miRBurden (selected) + clinical", "miRBurden (selected) + miRNAs (log) + clinical"):
            P[lab] = np.full(n, np.nan)
        for k in range(K):
            tr, te = f != k, f == k
            if not m16.usable(c, tr, te):
                continue
            cl = m16.clin_block(c, tr, te)
            P["clinical"][te] = k16.ridge_blocks([cl[0]], [cl[1]], y[tr])[0]
            ml = mir_block(c, "miRNAs (log)", tr, te)
            P["miRNAs (log) + clinical"][te] = k16.ridge_blocks([ml[0], cl[0]], [ml[1], cl[1]], y[tr], m16.W_CL)[0]
            q = choice[ALGO["sel"]][k]
            pw = features_for(c, q, tr, te) if q else None
            if pw is not None:
                P["miRBurden (selected) + clinical"][te] = k16.ridge_blocks([pw[0], cl[0]], [pw[1], cl[1]], y[tr], m16.W_CL)[0]
                P["miRBurden (selected) + miRNAs (log) + clinical"][te] = k16.ridge_blocks([ml[0], pw[0], cl[0]], [ml[1], pw[1], cl[1]], y[tr], m16.W_ADCL)[0]
    met = {m: metric(y, p, c["kind"]) for m, p in P.items()}
    p8._save(fn, dict(dataset=dname, task=task, rep=rep, kind=c["kind"], n=n, y=y, folds=f, oof=P, metric=met, choice=choice, stack=stackw,
                      best_after=best_after, recipe=recipe, n_configs=len(lib_pw), groups=c["groups"]))
    return "ok"


# ======================================================================================================== L learners
def learner_block(c, rname, tr, te, k, rep):
    clin = rname.endswith(" + clinical")
    base = rname[: -len(" + clinical")] if clin else rname
    if base == "miRNAs":
        a, b = mir_block(c, "miRNAs (log)", tr, te)
        used = "miRNAs (log)"
    else:
        e = _out18("ens", c["name"], c["task"], rep)
        if not os.path.exists(e):
            raise RuntimeError("the algorithm stage of this dataset is not finished; submit the same sbatch again")
        e = pd.read_pickle(e)
        q = e["choice"][ALGO["sel"]][k] if base in ("pathway scores (selected)", "miRNAs + pathway scores") else e["recipe"].get(ALGO["rec"])
        if q is None:
            return None, None
        pw = features_for(c, q, tr, te)
        if pw is None:
            return None, None
        a, b = pw
        used = q
        if base == "miRNAs + pathway scores":
            ma, mb_ = mir_block(c, "miRNAs (log)", tr, te)
            a, b = np.hstack([ma, a]), np.hstack([mb_, b])
    if clin:
        cl = m16.clin_block(c, tr, te)
        a, b = np.hstack([a, cl[0]]), np.hstack([b, cl[1]])
    return (a, b), used


def _job_learn(args):
    dname, task, rep, rname, alg = args
    fn = _out18("learn", dname, task, rep, rname, alg)
    if os.path.exists(fn):
        return "done"
    c = m16.ctx(dname, task)
    y, n = c["y"], len(c["y"])
    if m14.make14(alg, c["kind"], 0) is None:
        p8._save(fn, dict(dataset=dname, rep=rep, rep_name=rname, learner=alg, skipped=True))
        return "none"
    f = folds18(c, rep)
    oof, inner, used, secs = np.full(n, np.nan), np.full(K, np.nan), [None] * K, 0.0
    for k in range(K):
        tr, te = f != k, f == k
        if not m16.usable(c, tr, te):
            continue
        blk, q = learner_block(c, rname, tr, te, k, rep)
        if blk is None:
            continue
        a, b = blk
        t0 = time.time()
        seed = (int(c["seed"]) + k) % (2 ** 31)
        mdl = m14.make14(alg, c["kind"], seed)
        mdl.fit(a, y[tr])
        oof[te] = m9.predict(mdl, c["kind"], b)
        inner[k] = inner_score(mdl, a, y[tr], c["kind"], seed) if alg not in NO_INNER else np.nan
        used[k] = q
        secs += time.time() - t0
    p8._save(fn, dict(dataset=dname, task=task, rep=rep, rep_name=rname, learner=alg, kind=c["kind"], oof=oof, inner=inner, used=used,
                      metric=metric(y, oof, c["kind"]), seconds=secs))
    return "ok"


# ======================================================================================================== R external AD brain cohorts
def _job_ext(args):
    """Models trained on a whole ROSMAP cohort applied unchanged to a small GEO AD brain cohort (common miRNAs; each cohort standardised
    within itself)."""
    src, stask, tgt, ttask = args
    fn = _out18("ext", src, tgt)
    if os.path.exists(fn):
        return "done"
    cs, ct = m16.ctx(src, stask), m16.ctx(tgt, ttask)
    if cs is None or ct is None:
        return "none"
    common = np.intersect1d(cs["kidx"], ct["kidx"])
    if len(common) < 20:
        p8._save(fn, dict(source=src, target=tgt, common=len(common), rows=[]))
        return "none"
    js, jt = [int(np.where(cs["kidx"] == k)[0][0]) for k in common], [int(np.where(ct["kidx"] == k)[0][0]) for k in common]
    S = dict(cs, X=cs["X"][:, js], L=cs["L"][:, js], kidx=common, keys=[cs["keys"][j] for j in js])
    T = dict(ct, X=ct["X"][:, jt], L=ct["L"][:, jt], kidx=common, keys=[ct["keys"][j] for j in jt])
    ys, yt = S["y"], T["y"]
    alls, allt = np.ones(len(ys), bool), np.ones(len(yt), bool)
    e = pd.read_pickle(_out18("ens", src, stask, 0))
    sel = pd.Series([q for q in e["choice"][ALGO["sel"]] if q]).value_counts()
    cands = {"miRBurden: configuration selected most often in the source cohort": sel.index[0] if len(sel) else None,
             "miRBurden: P1 (run-13 configuration)": cid_of("consensus_mtb_tarbase", 1.0, "RECON3D", "CONSTRAINT", "SUM")}
    rows, preds = [], {}
    zs, zt = k16.fit_z(S["L"]), k16.fit_z(T["L"])
    a, b = k16.apply_z(S["L"], zs), k16.apply_z(T["L"], zt)
    pr, inf = k16.ridge_blocks([a], [b], ys)
    preds["miRNAs (log)"] = pr
    for lab, q in cands.items():
        if q is None:
            continue
        fa = features_for(S, q, alls, alls)
        ft = features_for(T, q, allt, allt)
        if fa is None or ft is None or fa[0].shape[1] != ft[0].shape[1]:
            continue
        preds[lab] = k16.ridge_blocks([fa[0]], [ft[0]], ys)[0]
        rows.append(dict(method=lab, configuration=q))
    out = []
    for lab, p in preds.items():
        if p is None:
            continue
        m = metric(yt, p, T["kind"])
        se = np.nan
        if T["kind"] == "binary" and np.isfinite(m):
            I = k16.influence(yt, p[:, None], "binary")[:, 0]
            se = k16.influence_se(yt, I, "binary")
        out.append(dict(source=src, target=tgt, target_outcome=ttask, n_target=len(yt), common_mirnas=len(common), method=lab, metric=m, se=se,
                        configuration=next((r["configuration"] for r in rows if r["method"] == lab), "")))
    p8._save(fn, dict(source=src, target=tgt, rows=out))
    return "ok"


# ======================================================================================================== P persons
def _job_person(args):
    """Final model of one cohort: the configuration selected most often, ridge on all people. Per person: pathway scores, the pathways that
    carry the predicted risk, out-of-fold risk and its stratum (private); aggregate summaries returned."""
    dname, task = args
    fn = _out18("person", dname, task)
    if os.path.exists(fn):
        return "done"
    c = m16.ctx(dname, task)
    y, n = c["y"], len(c["y"])
    e = pd.read_pickle(_out18("ens", dname, task, 0))
    sel = pd.Series([q for q in e["choice"][ALGO["sel"]] if q]).value_counts()
    if not len(sel):
        p8._save(fn, dict(dataset=dname, rows=[]))
        return "none"
    q = sel.index[0]
    allp = np.ones(n, bool)
    P = config_parts(c, q)
    Z, _ = features_for(c, q, allp, allp)
    if q.endswith("|SUM"):
        S, good = sum_scores(c["X"], P["Wm"])
        cols = P["cols"][good]
    else:
        cols = P["cols"]
    names = np.array(_R["G"]["coll_names"][parse_cid(q)[2]])[cols]
    _, inf = k16.ridge_blocks([Z], [Z[:1]], y)
    beta, b0 = ridge_coef(Z, y, inf["lam"])
    contrib = Z * beta[None, :]
    risk = np.asarray(e["oof"][ALGO["sel"]], float)
    ok = np.isfinite(risk)
    strata = np.full(n, -1)
    if ok.sum() >= 25:
        strata[ok] = pd.qcut(pd.Series(risk[ok]).rank(method="first"), 5, labels=False).values
    top = np.argsort(-contrib, axis=1)[:, :3]
    priv = os.path.join(_R["private18"], "persons")
    os.makedirs(priv, exist_ok=True)
    ids = np.asarray(c["groups"]).astype(str)
    pd.DataFrame(dict(person=ids, outcome=y, out_of_fold_risk=risk, risk_quintile=strata + 1,
                      top_pathway_1=names[top[:, 0]], contribution_1=contrib[np.arange(n), top[:, 0]],
                      top_pathway_2=names[top[:, 1]], contribution_2=contrib[np.arange(n), top[:, 1]],
                      top_pathway_3=names[top[:, 2]], contribution_3=contrib[np.arange(n), top[:, 2]])).to_csv(
        os.path.join(priv, _safe(f"{dname}__{task}") + "__risk_and_top_pathways.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(Z, index=ids, columns=names).to_csv(os.path.join(priv, _safe(f"{dname}__{task}") + "__pathway_scores.tsv.gz"), sep="\t")
    rows = []
    for s in range(5):
        m = strata == s
        if m.sum():
            rows.append(dict(dataset=dname, outcome=task, configuration=q, risk_quintile=s + 1, people=int(m.sum()),
                             case_rate=float(y[m].mean()) if c["kind"] == "binary" else np.nan, mean_outcome=float(y[m].mean())))
    path = []
    case = y == 1 if c["kind"] == "binary" else y > np.median(y)
    order = np.argsort(-np.abs(beta))[:25]
    for j in order:
        in_top = (top == j).any(1)
        path.append(dict(dataset=dname, outcome=task, configuration=q, pathway=names[j], coefficient=float(beta[j]),
                         share_of_cases_with_pathway_in_top3=float(in_top[case].mean()) if case.any() else np.nan,
                         share_of_others_with_pathway_in_top3=float(in_top[~case].mean()) if (~case).any() else np.nan,
                         mean_score_cases=float(Z[case, j].mean()) if case.any() else np.nan, mean_score_others=float(Z[~case, j].mean()) if (~case).any() else np.nan))
    p8._save(fn, dict(dataset=dname, task=task, configuration=q, strata=rows, pathways=path, n_pathways=len(names)))
    return "ok"


# ======================================================================================================== study
class Study18(m16.Study16):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J18 = os.path.join(self.PRIV, "jobs18")
        for s in ("grid", "gridmeta", "mir", "recipe", "ens", "learn", "ext", "person"):
            os.makedirs(os.path.join(self.J18, s), exist_ok=True)
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}
        self.scale = float(cfg.get("algo_scale", 1.0))
        self.repeats = REPEATS if self.scale >= 1 else 3
        self.lrepeats = LEARNER_REPEATS if self.scale >= 1 else 2
        env = os.environ.get("MIRB18_LEARNERS")
        self.learners = tuple(env.split(",")) if env else (LEARNERS if self.scale >= 1 else ("LR_L2", "LDA_shrink", "kNN", "RF", "SoftVoting"))

    # ------------------------------------------------------------------------------------------------ pool
    def pool(self, fname, jobs, label, budget_h=None, max_workers=None):
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        from multiprocessing import get_context
        if fname == "_job_engage":
            return []
        nw = int(self.cfg.get("workers", max(1, (os.cpu_count() or 2) - 4)))
        nw = min(nw, max_workers) if max_workers else nw
        t0, todo, out, errs, waiting = time.time(), list(jobs), [], 0, 0
        self.log(f"{label}: {len(todo)} jobs on {nw} processes" + (f", time budget {budget_h} h" if budget_h else ""))
        for attempt in range(5):
            if not todo:
                break
            left, broken = [], False
            with ProcessPoolExecutor(max_workers=min(nw, max(1, len(todo))), mp_context=get_context("fork")) as ex:
                it, pend = iter(todo), {}
                while True:
                    while len(pend) < 2 * nw and not broken and not (budget_h and time.time() - t0 > budget_h * 3600):
                        j = next(it, None)
                        if j is None:
                            break
                        try:
                            pend[ex.submit(_run18, fname, j)] = j
                        except BrokenProcessPool:
                            broken = True
                            left.append(j)
                    if not pend:
                        break
                    done, _ = wait(list(pend), return_when=FIRST_COMPLETED, timeout=60)
                    for fu in done:
                        j = pend.pop(fu)
                        try:
                            v = fu.result()
                            if v == "missing inputs":
                                waiting += 1
                                continue
                            out.append(v)
                            if isinstance(v, str) and v.startswith("ERROR"):
                                errs += 1
                                if errs <= 20:
                                    self.log(f"  {v[:700]}")
                            if len(out) % 1000 == 0:
                                self.log(f"  {label} {len(out)}/{len(jobs)} ({(time.time() - t0) / 60:.0f} min)")
                        except BrokenProcessPool:
                            broken = True
                            left.append(j)
                left += list(it) if broken else []
            if not broken:
                break
            nw = max(2, nw // 2)
            self.log(f"  a worker process died (memory?); {len(left)} jobs are submitted again on {nw} processes")
            todo = left
        self.summary.setdefault("jobs", {})[label] = dict(jobs=len(jobs), finished=len(out), errors=errs, waiting_for_inputs=waiting,
                                                          minutes=round((time.time() - t0) / 60, 1))
        self.log(f"{label}: {len(out)} of {len(jobs)} jobs in {(time.time() - t0) / 60:.1f} min, {errs} errors"
                 + (" (unfinished: submit the same sbatch again to continue)" if len(out) < len(jobs) else ""))
        return out

    # ------------------------------------------------------------------------------------------------ data
    def prepare(self):
        extra = [("X_tarbase", "keeps TarBase", ("tarbase_all", "KEGG", "UNIFORM", "SUM"), dict(rewired=10, family=10)),
                 ("X_reference", "keeps the strong-evidence reference", ("REFERENCE", "KEGG", "UNIFORM", "SUM"), dict(rewired=10, family=10)),
                 ("X_targetscan", "keeps TargetScan", ("targetscan", "KEGG", "UNIFORM", "SUM"), dict(rewired=10, family=10))]
        have = {x[0] for x in m16.CONFIGS}
        m16.CONFIGS.extend([e for e in extra if e[0] not in have])
        keys_all = sorted(set().union(*[set(x["X"].columns) for x in self.raw]))
        super().prepare()
        _R["dir18"], _R["private18"] = self.J18, self.PRIV
        self._all_maps(keys_all)
        self._crispr_contexts()
        rows = []
        for b, a in _R["csr"].items():
            dg = np.diff(a.indptr)
            rows.append(dict(target_map=b, label=MAP_LABEL.get(b, b), pairs=int(a.nnz), mirnas_with_targets=int((dg > 0).sum()),
                             median_targets=float(np.median(dg[dg > 0])) if (dg > 0).any() else 0.0))
        self.tsv(pd.DataFrame(rows), "G0_target_maps.tsv")
        wr = []
        for ctxt, w in _R["G"]["wctx"].items():
            for W in WEIGHTS:
                if W in w:
                    v = np.asarray(w[W], float)
                    wr.append(dict(context=ctxt, gene_weight=W, label=WEIGHT_LABEL[W], genes_nonzero=int((v != 0).sum())))
        self.tsv(pd.DataFrame(wr), "G0_gene_weights.tsv")
        self.log(f"configuration space: {len(_R['csr'])} target maps x {len(ALPHAS)} dilutions x {len(collections())} collections "
                 f"({', '.join(f'{k} {v.shape[0]}' for k, v in _R['G']['coll'].items())}) x gene weights per context x {len(METHODS)} scorings")

    def _all_maps(self, keys_all):
        """Every target resource of the engine as a target map (binary), duplicates removed."""
        G = self.G
        seen = {}
        for b, a in _R["csr"].items():
            seen[hash((a.indptr.tobytes(), a.indices.tobytes()))] = b
        for nm, df in getattr(self.eng, "src", {}).items():
            if nm in _R["csr"] or df is None or not len(df):
                continue
            try:
                A = sp.csr_matrix((p6.target_matrix(df[["mkey", "gene"]], self.canon, G["GI"], keys_all) > 0).astype(np.float32))
            except Exception as e:  # noqa: BLE001
                self.log(f"  target map {nm} not built: {e}")
                continue
            A.sort_indices()
            if A.nnz < 500:
                self.log(f"  target map {nm}: {A.nnz} pairs, too few: skipped")
                continue
            h = hash((A.indptr.tobytes(), A.indices.tobytes()))
            if h in seen:
                self.log(f"  target map {nm} is identical to {seen[h]}: skipped")
                continue
            seen[h] = nm
            _R["csr"][nm] = A
        self.log(f"target maps: {list(_R['csr'])}")

    def _crispr_contexts(self):
        """CRISPRbrain oxidative-stress, lysosomal and lysosomal + oxidative-stress survival screens as gene weights for dementia contexts
        (same transform as the CRISPR weight of runs 12-16)."""
        try:
            Wcr, meta, prim = p5.load_weights(self.cfg, lambda *a: None)
        except Exception as e:  # noqa: BLE001
            self.log(f"  CRISPRbrain screens not available for the extra contexts: {e}")
            return
        GI = self.G["GI"]
        chosen = {}
        for W, (inc, exc) in CRISPR_CONTEXTS.items():
            cands = [lab for lab in Wcr if re.search(inc, lab, re.I) and (exc is None or not re.search(exc, lab, re.I))]
            if W != "CRISPR_LYSO_OXIDATIVE":
                cands = [lab for lab in cands if not (re.search("psap", lab, re.I) and re.search("antioxidant", lab, re.I))]
            pref = [lab for lab in cands if re.search("crispri", lab, re.I) and re.search("neuron|glutamatergic", lab, re.I)] or cands
            if not pref:
                continue
            lab = max(pref, key=lambda s: len(Wcr[s]))
            v = Wcr[lab]
            chosen[W] = lab
            vec = (v / v.std()).reindex(GI).fillna(0).values.astype(np.float32)
            for ctxt, w in self.G["wctx"].items():
                if "AD" in ctxt.split("+"):
                    w[W] = vec
        self.log(f"  CRISPRbrain screens used as gene weights: {chosen or 'none found'}")
        self.summary["crispr_contexts"] = chosen

    def outcomes(self):
        super().outcomes()
        self.conf = [n for n in self.main if self.confirmatory(n)]
        self.adsets = [n for n in self.main if self.D[n]["context"] == "AD"]
        self.brain = [n for n in self.adsets if self.D[n]["tissue"] == "brain"]
        self.ext = [n for n in self.D if self.D[n]["role"] == "external" and self.D[n]["context"] == "AD"]
        self.log(f"main cohorts {len(self.main)}; AD cohorts with repeated splits {self.adsets}; learner repeats in {self.brain}; external {self.ext}")

    def _size(self, n):
        c = m16.ctx(n)
        return len(c["y"]) * (c["L"].shape[1] + 1)

    def _reps(self, n, learners=False):
        if learners:
            return range(self.lrepeats) if n in self.brain else range(1)
        return range(self.repeats) if n in self.adsets else range(1)

    # ------------------------------------------------------------------------------------------------ stages
    def stage_mir(self):
        jobs = [(n, self.atask[n], r) for n in sorted(self.main, key=self._size, reverse=True) for r in self._reps(n)]
        self.pool("_job_mir", jobs, "M: miRNA models", 6)

    def stage_grid(self):
        order = sorted(self.main, key=self._size, reverse=True)
        big = sorted(collections(), key=lambda k: -_R["G"]["coll"][k].shape[0])
        jobs = [(n, self.atask[n], b, a, coll, r) for r in range(self.repeats) for n in order if r in self._reps(n)
                for b in _R["csr"] for a in ALPHAS for coll in big]
        self.pool("_job_grid", jobs, "G: every configuration in every cohort", 40)

    def stage_recipe(self):
        """Ready recipe for every cohort: the configuration with the best mean gain over miRNA ridge in the OTHER cohorts (all, or the same
        disease family); cohorts that share people are left out together."""
        D = self._grid_long(0)
        if not len(D):
            return
        Dl = D.pivot_table(index="config", columns="dataset", values="delta")
        rec = {}
        rows = []
        for h in Dl.columns:
            cl = self.cluster(h, self.atask[h])
            r = {}
            for key, pool_ in (("other cohorts", [x for x in Dl.columns if x != h and self.cluster(x, self.atask[x]) != cl]),
                               ("same family", [x for x in Dl.columns if x != h and self.D[x]["family"] == self.D[h]["family"] and self.cluster(x, self.atask[x]) != cl])):
                if len(pool_) < 2:
                    continue
                sub = Dl[pool_]
                good = sub.notna().mean(1) >= 0.8
                if not good.any():
                    continue
                q = sub[good].mean(1).idxmax()
                r[key] = q
                rows.append(dict(cohort=h, family=self.D[h]["family"], learned_on=key, cohorts_used=len(pool_), configuration=q,
                                 mean_gain_in_training_cohorts=float(sub.loc[q].mean()), gain_in_this_cohort=float(Dl.loc[q, h]) if np.isfinite(Dl.loc[q, h]) else np.nan))
            rec[h] = r
        with open(_out18("recipe", "all", ext=".json"), "w") as fh:
            json.dump(rec, fh, indent=1)
        self.tsv(pd.DataFrame(rows), "A3_recipe_learned_on_other_cohorts_per_cohort.tsv")

    def stage_ens(self):
        jobs = [(n, self.atask[n], r) for n in sorted(self.main, key=self._size, reverse=True) for r in self._reps(n)]
        self.pool("_job_ens", jobs, "A: algorithm (selection, ensembles, recipes)", 10, max_workers=40)

    def stage_learn(self):
        cost = {a: i for i, a in enumerate(LEARNERS)}
        jobs = []
        for alg in sorted(self.learners, key=lambda a: cost.get(a, 99)):
            for n in sorted(self.main, key=self._size, reverse=True):
                reps = list(LREPS) + ([f"{r} + clinical" for r in LREPS] if m16.ctx(n)["C"] is not None else [])
                for r in self._reps(n, True):
                    for rn in reps:
                        jobs.append((n, self.atask[n], r, rn, alg))
        self.pool("_job_learn", jobs, "L: 15 tuned learners", 60)

    def stage_ext(self):
        jobs = []
        for s in [x for x in self.brain if x in self.main]:
            for t in self.ext:
                tt = m15._disease_task(self.D[t])
                if m12._task(self.D[t], tt) is not None:
                    jobs.append((s, self.atask[s], t, tt))
        self.pool("_job_ext", jobs, "R: ROSMAP models applied to small GEO AD brain cohorts", 2)

    def stage_person(self):
        jobs = [(n, self.atask[n]) for n in self.main]
        self.pool("_job_person", jobs, "P: person-level outputs", 4)

    # ------------------------------------------------------------------------------------------------ collection helpers
    def kind(self, n):
        return m12._task(self.D[n], self.atask[n])["kind"]

    def _grid_long(self, rep=0):
        rows, mir = [], {}
        for n in self.main:
            mf = _out18("mir", n, self.atask[n], rep)
            if os.path.exists(mf):
                mir[n] = m16.level_scale(pd.read_pickle(mf)["res"][REF]["metric"], self.kind(n))
            for fn in grid_files(n, self.atask[n], rep, meta=True):
                if not os.path.exists(fn):
                    continue
                g = pd.read_pickle(fn)
                for q, v in g["meta"].items():
                    base, alpha, coll, W, M = parse_cid(q)
                    rows.append(dict(dataset=n, config=q, target_map=base, dilution=alpha, collection=coll, gene_weight=W, scoring=M,
                                     pathways=v["npw"], auc=m16.level_scale(v["metric"], self.kind(n))))
        D = pd.DataFrame(rows)
        if len(D):
            D["mirna_ridge"] = D.dataset.map(mir)
            D["delta"] = D.auc - D.mirna_ridge
            D["family"] = D.dataset.map(lambda n: self.D[n]["family"])
        return D

    def _ens(self, rep=0):
        out = {}
        for n in self.main:
            fn = _out18("ens", n, self.atask[n], rep)
            if os.path.exists(fn):
                out[n] = pd.read_pickle(fn)
        return out

    def _learn(self, n, rep):
        out = {}
        for rn in list(LREPS) + [f"{r} + clinical" for r in LREPS]:
            for alg in self.learners:
                fn = _out18("learn", n, self.atask[n], rep, rn, alg)
                if os.path.exists(fn):
                    v = pd.read_pickle(fn)
                    if "oof" in v:
                        out[(rn, alg)] = v
        return out

    def _automl(self, L, f):
        """AutoML: in every outer fold the learner (x representation of the family) with the best inner-CV score."""
        fams = {"AutoML: miRNAs": ("miRNAs",), "AutoML: pathway scores": ("pathway scores (selected)", "pathway scores (recipe)"),
                "AutoML: miRNAs + pathway scores": ("miRNAs + pathway scores",)}
        res = {}
        for lab, fam in fams.items():
            for clin in ("", " + clinical"):
                reps = tuple(r + clin for r in fam)
                n = len(f)
                p = np.full(n, np.nan)
                picks = []
                for k in range(K):
                    te = f == k
                    cands = [(v["inner"][k], key) for key, v in L.items() if key[0] in reps and key[1] not in NO_INNER
                             and np.isfinite(v["inner"][k]) and np.isfinite(v["oof"][te]).all()]
                    if not cands:
                        continue
                    _, key = max(cands, key=lambda t: t[0])
                    p[te] = L[key]["oof"][te]
                    picks.append(key)
                if picks:
                    res[lab + clin] = (p, picks)
        return res

    def _preds(self, rep=0):
        E = self._ens(rep)
        out = {}
        for n, e in E.items():
            P = dict(e["oof"])
            L = self._learn(n, rep)
            for (rn, alg), v in L.items():
                P[f"{alg} on {rn}"] = v["oof"]
            for lab, (p, _) in self._automl(L, e["folds"]).items():
                P[lab] = p
            out[n] = dict(y=e["y"], kind=e["kind"], P=P, folds=e["folds"], L=L)
        return out

    def _pair(self, y, kind, pa, pb):
        ok = np.isfinite(pa) & np.isfinite(pb)
        if ok.sum() < 10 or (kind == "binary" and len(np.unique(y[ok])) < 2):
            return None
        Pm = np.column_stack([pa[ok], pb[ok]])
        ma, mb_ = k16.metric_cols(y[ok], Pm, kind)
        I = k16.influence(y[ok], Pm, kind)
        se = k16.influence_se(y[ok], I[:, 0] - I[:, 1], kind)
        return m16.auc_scale(ma - mb_, kind), m16.auc_scale(se, kind), m16.level_scale(ma, kind), m16.level_scale(mb_, kind)

    def _side_by_side(self, preds, a, b, names):
        rows = []
        for n in names:
            if n not in preds or a not in preds[n]["P"] or b not in preds[n]["P"]:
                continue
            r = self._pair(preds[n]["y"], preds[n]["kind"], np.asarray(preds[n]["P"][a], float), np.asarray(preds[n]["P"][b], float))
            if r is not None:
                rows.append(dict(dataset=n, outcome=self.atask[n], family=self.D[n]["family"], model=a, reference=b, auc_model=r[2], auc_reference=r[3],
                                 difference=r[0], se=r[1], cluster=self.cluster(n, self.atask[n])))
        return pd.DataFrame(rows)

    def _summary_of(self, df):
        if not len(df):
            return dict(cohorts=0)
        re_ = k16.random_effects(df.difference.values, df.se.values, df.cluster.values)
        return dict(cohorts=len(df), mean_auc_model=float(df.auc_model.mean()), mean_auc_reference=float(df.auc_reference.mean()),
                    mean_difference=re_["mean"], low_95=re_["low"], high_95=re_["high"], median_difference=float(df.difference.median()),
                    cohorts_higher=int((df.difference > 0).sum()), share_higher=float((df.difference > 0).mean()))

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        self.preds0 = self._preds(0)
        for fn in (self.c_landscape, self.c_transitions, self.c_algorithm, self.c_learners, self.c_ad, self.c_external, self.c_persons, self.c_run16,
                   self.c_headline):
            self.safe(fn)

    def c_landscape(self):
        D = self._grid_long(0)
        self.grid = D
        if not len(D):
            return
        self.tsv(D, "G1_every_configuration_every_cohort.tsv.gz")
        t = D.groupby("config").agg(cohorts=("dataset", "nunique"), mean_auc=("auc", "mean"), mean_gain_vs_mirna_ridge=("delta", "mean"),
                                    median_gain=("delta", "median"), share_cohorts_higher=("delta", lambda v: float((v > 0).mean())),
                                    median_pathways=("pathways", "median")).reset_index()
        t = t[t.cohorts >= 0.8 * D.dataset.nunique()].sort_values("mean_gain_vs_mirna_ridge", ascending=False)
        t["rank"] = np.arange(1, len(t) + 1)
        for col, i in (("target_map", 0), ("dilution", 1), ("collection", 2), ("gene_weight", 3), ("scoring", 4)):
            t[col] = t.config.map(lambda q, i=i: parse_cid(q)[i])
        self.tsv(t, "G2_configurations_ranked_over_all_cohorts.tsv")
        fam = []
        for f_, g in D.groupby("family"):
            s = g.groupby("config").agg(cohorts=("dataset", "nunique"), mean_auc=("auc", "mean"), mean_gain_vs_mirna_ridge=("delta", "mean"),
                                        share_cohorts_higher=("delta", lambda v: float((v > 0).mean()))).reset_index()
            s = s[s.cohorts >= max(1, 0.8 * g.dataset.nunique())].sort_values("mean_gain_vs_mirna_ridge", ascending=False).head(15)
            s.insert(0, "family", f_)
            fam.append(s)
        self.tsv(pd.concat(fam) if fam else pd.DataFrame(), "G3_best_recipes_per_disease_family.tsv")
        best = D.loc[D.groupby("dataset").auc.idxmax()][["dataset", "family", "config", "auc", "mirna_ridge", "delta"]]
        share = D.groupby("dataset").delta.agg(configurations="size", share_above_mirna_ridge=lambda v: float((v > 0).mean())).reset_index()
        self.tsv(best.merge(share, on="dataset"), "G4_best_configuration_per_cohort.tsv")

    def c_transitions(self):
        D = getattr(self, "grid", pd.DataFrame())
        if not len(D):
            return
        ref = {"target_map": "consensus_mtb_tarbase", "dilution": 0.0, "collection": "KEGG", "gene_weight": "UNIFORM", "scoring": "SUM"}
        facs = list(ref)
        rows = []
        for fac in facs:
            others = [x for x in facs if x != fac]
            P = D.pivot_table(index=["dataset"] + others, columns=fac, values="auc")
            levels = list(P.columns)
            for l0 in levels:
                for l1 in levels:
                    if l0 == l1:
                        continue
                    d = (P[l1] - P[l0]).dropna()
                    if not len(d):
                        continue
                    per = d.groupby(level="dataset").mean()
                    m, s, k = float(per.mean()), float(per.std(ddof=1)) if len(per) > 1 else np.nan, len(per)
                    q = stats.t.ppf(0.975, k - 1) if k > 1 else np.nan
                    rows.append(dict(factor=fac, change_from=str(l0), change_to=str(l1), is_reference_pair=str(l0) == str(ref[fac]), cohorts=k,
                                     matched_configurations=len(d), mean_change=m, low_95=m - q * s / np.sqrt(k) if k > 1 else np.nan,
                                     high_95=m + q * s / np.sqrt(k) if k > 1 else np.nan, share_cohorts_better=float((per > 0).mean()),
                                     share_configurations_better=float((d > 0).mean())))
        T = pd.DataFrame(rows)
        self.trans = T
        self.tsv(T, "T1_design_choice_transitions_all_pairs.tsv")
        # design rules: changes that help in most cohorts with an interval above zero (reported once per unordered pair)
        if len(T):
            R = T[(T.low_95 > 0) & (T.share_cohorts_better >= 0.7)].sort_values(["factor", "mean_change"], ascending=[True, False])
            R = R.assign(rule=[f"{r.factor.replace('_', ' ')}: use {r.change_to} instead of {r.change_from} (+{r.mean_change:.3f} AUC, better in "
                               f"{100 * r.share_cohorts_better:.0f} % of cohorts)" for r in R.itertuples()])
            self.rules = R
            self.tsv(R, "T2_design_rules.tsv")
        # two-way interactions: mean AUC (centred per cohort) of every pair of levels of two design choices
        D2 = D.copy()
        D2["c"] = D2.auc - D2.groupby("dataset").auc.transform("mean")
        inter = []
        for i, a in enumerate(facs):
            for b in facs[i + 1:]:
                g = D2.groupby([a, b]).c.agg(["mean", "count"]).reset_index()
                ma, mb_ = D2.groupby(a).c.mean(), D2.groupby(b).c.mean()
                for r in g.itertuples():
                    la, lb = getattr(r, a), getattr(r, b)
                    inter.append(dict(factor_a=a, level_a=str(la), factor_b=b, level_b=str(lb), mean_centred_auc=r.mean, configurations=r.count,
                                      interaction=r.mean - ma[la] - mb_[lb]))
        self.tsv(pd.DataFrame(inter), "T3_two_way_interactions.tsv")
        # variance between configurations: shared by all cohorts vs cohort-specific
        tot = float((D2.c ** 2).sum())
        vr = []
        for fac in facs:
            main_ = D2.groupby(fac).c.transform("mean")
            spec = D2.groupby(["dataset", fac]).c.transform("mean") - main_
            vr.append(dict(design_choice=fac, share_shared_by_all_cohorts=float((main_ ** 2).sum() / tot), share_cohort_specific=float((spec ** 2).sum() / tot)))
        used = sum(r["share_shared_by_all_cohorts"] + r["share_cohort_specific"] for r in vr)
        vr.append(dict(design_choice="combinations of design choices (rest)", share_shared_by_all_cohorts=np.nan, share_cohort_specific=max(0.0, 1 - used)))
        self.tsv(pd.DataFrame(vr), "T4_variance_between_configurations.tsv")
        # do configuration rankings transfer between cohorts?
        M = D.pivot_table(index="config", columns="dataset", values="auc").dropna()
        rt = []
        if M.shape[1] >= 2 and M.shape[0] >= 10:
            Rk = M.rank().corr()
            for i, a in enumerate(Rk.index):
                for b in Rk.index[i + 1:]:
                    rt.append(dict(cohort_a=a, cohort_b=b, family_a=self.D[a]["family"], family_b=self.D[b]["family"],
                                   same_family=self.D[a]["family"] == self.D[b]["family"], spearman=float(Rk.loc[a, b]), configurations=M.shape[0]))
        self.tsv(pd.DataFrame(rt), "T5_configuration_rankings_between_cohorts.tsv")

    def c_algorithm(self):
        P = self.preds0
        rows = []
        for n, d in P.items():
            for m, p in d["P"].items():
                if " on " in m:
                    continue
                v = metric(d["y"], p, d["kind"])
                if np.isfinite(v):
                    rows.append(dict(dataset=n, outcome=self.atask[n], family=self.D[n]["family"], kind=d["kind"], model=m, metric=v,
                                     auc_scale=m16.level_scale(v, d["kind"])))
        A = pd.DataFrame(rows)
        self.tsv(A, "A1_every_model_every_cohort.tsv")
        if len(A):
            W = A.pivot_table(index=["dataset", "family"], columns="model", values="auc_scale").reset_index()
            self.tsv(W, "A1b_every_model_every_cohort_wide.tsv")
        models = sorted({m for d in P.values() for m in d["P"] if " on " not in m})
        rows = []
        for m in models:
            for ref in (REF, ALGO["mens"], "clinical", "miRNAs (log) + clinical"):
                if m == ref:
                    continue
                if ref.endswith("clinical") and "clinical" not in m:
                    continue
                df = self._side_by_side(P, m, ref, self.main)
                if len(df) >= 3:
                    rows.append(dict(model=m, reference=ref, **self._summary_of(df)))
                    for fam, g in df.groupby("family"):
                        rows.append(dict(model=m, reference=ref, subset=fam, **self._summary_of(g)))
        S = pd.DataFrame(rows)
        if "subset" in S:
            S["subset"] = S.subset.fillna("all cohorts")
        self.side = S
        self.tsv(S, "A2_models_side_by_side.tsv")
        sel, st = [], []
        for n, d in self._ens(0).items():
            for lab, ch in d["choice"].items():
                for k, q in enumerate(ch):
                    if q:
                        r = dict(dataset=n, pipeline=lab, fold=k, choice=q)
                        if "|" in q:
                            r.update(zip(("target_map", "dilution", "collection", "gene_weight", "scoring"), parse_cid(q)))
                        sel.append(r)
            for lab, w in d["stack"].items():
                for q, v in sorted(w.items(), key=lambda t: -t[1])[:20]:
                    st.append(dict(dataset=n, ensemble=lab, member=q, mean_weight=v))
        S2 = pd.DataFrame(sel)
        self.tsv(S2, "A4_configurations_selected_in_training_folds.tsv")
        self.tsv(pd.DataFrame(st), "A5_ensemble_members.tsv")
        if len(S2) and "scoring" in S2:
            fr = []
            for col in ("target_map", "dilution", "collection", "gene_weight", "scoring"):
                v = S2[S2.pipeline == ALGO["sel"]][col].astype(str).value_counts(normalize=True)
                fr += [dict(design_choice=col, level=k, share_of_training_folds=float(x)) for k, x in v.items()]
            self.tsv(pd.DataFrame(fr), "A6_how_often_each_choice_was_selected.tsv")

    def c_learners(self):
        P = self.preds0
        rows, picks, secs = [], [], []
        for n, d in P.items():
            for (rn, alg), v in d["L"].items():
                m = metric(d["y"], v["oof"], d["kind"])
                rows.append(dict(dataset=n, family=self.D[n]["family"], learner=alg, representation=rn, metric=m, auc_scale=m16.level_scale(m, d["kind"])))
                secs.append(dict(learner=alg, representation=rn, seconds=v.get("seconds", np.nan)))
            for lab, (p, pk) in self._automl(d["L"], d["folds"]).items():
                for key in pk:
                    picks.append(dict(dataset=n, automl=lab, representation=key[0], learner=key[1]))
        Lr = pd.DataFrame(rows)
        self.tsv(Lr, "L1_every_learner_every_representation_every_cohort.tsv")
        if not len(Lr):
            return
        self.tsv(Lr.groupby(["representation", "learner"]).auc_scale.agg(["mean", "median", "count"]).reset_index().sort_values(["representation", "mean"], ascending=[True, False]),
                 "L2_learners_mean_auc.tsv")
        comp = []
        for alg in self.learners:
            for rn in [r for r in list(LREPS) + [f"{x} + clinical" for x in LREPS] if not r.startswith("miRNAs") or r.startswith("miRNAs +")]:
                refr = "miRNAs + clinical" if rn.endswith("clinical") else "miRNAs"
                df = self._side_by_side(P, f"{alg} on {rn}", f"{alg} on {refr}", self.main)
                if len(df) >= 3:
                    comp.append(dict(learner=alg, representation=rn, reference=f"same learner on {refr}", **self._summary_of(df)))
        for lab in ("AutoML: pathway scores", "AutoML: miRNAs + pathway scores", "AutoML: pathway scores + clinical", "AutoML: miRNAs + pathway scores + clinical"):
            refr = "AutoML: miRNAs + clinical" if lab.endswith("clinical") else "AutoML: miRNAs"
            df = self._side_by_side(P, lab, refr, self.main)
            if len(df) >= 3:
                comp.append(dict(learner="AutoML", representation=lab, reference=refr, **self._summary_of(df)))
        self.learn = pd.DataFrame(comp)
        self.tsv(self.learn, "L3_learners_pathway_scores_vs_mirnas.tsv")
        best = Lr.loc[Lr.dropna(subset=["auc_scale"]).groupby(["dataset"]).auc_scale.idxmax()]
        self.tsv(best, "L4_best_learner_and_representation_per_cohort.tsv")
        self.tsv(Lr.groupby(["family", "representation", "learner"]).auc_scale.mean().reset_index().sort_values(["family", "auc_scale"], ascending=[True, False]),
                 "L5_learners_per_disease_family.tsv")
        if picks:
            self.tsv(pd.DataFrame(picks).groupby(["automl", "representation", "learner"]).size().rename("folds").reset_index(), "L6_automl_choices.tsv")
        self.tsv(pd.DataFrame(secs).groupby(["learner", "representation"]).seconds.sum().reset_index(), "L7_compute_seconds.tsv")

    def c_ad(self):
        per, rows = [], []
        show = [REF, ALGO["msel"], ALGO["mens"], ALGO["sel"], ALGO["ens"], ALGO["top"], ALGO["plus"], "miRBurden: P1 (run-13 configuration)"]
        for n in self.adsets:
            for rep in range(self.repeats):
                fn = _out18("ens", n, self.atask[n], rep)
                if not os.path.exists(fn):
                    continue
                e = pd.read_pickle(fn)
                mets = {m: v for m, v in e["metric"].items() if m in show}
                if n in self.brain and rep < self.lrepeats:
                    L = self._learn(n, rep)
                    for lab, (p, _) in self._automl(L, e["folds"]).items():
                        if "clinical" not in lab:
                            mets[lab] = metric(e["y"], p, e["kind"])
                for m, v in mets.items():
                    per.append(dict(dataset=n, split=rep, model=m, auc=m16.level_scale(v, e["kind"])))
        Pp = pd.DataFrame(per)
        self.tsv(Pp, "R1_ad_cohorts_every_fold_split.tsv")
        if not len(Pp):
            return
        W = Pp.pivot_table(index=["dataset", "split"], columns="model", values="auc")
        for n in W.index.get_level_values(0).unique():
            w = W.loc[n]
            for refm in (REF, ALGO["mens"], "AutoML: miRNAs"):
                if refm not in w:
                    continue
                for m in w.columns:
                    if m == refm:
                        continue
                    d = (w[m] - w[refm]).dropna()
                    if len(d) < 2:
                        continue
                    ci = resampled_interval(d.values)
                    rows.append(dict(dataset=n, model=m, reference=refm, splits=ci["R"], mean_auc_model=float(w[m].dropna().mean()),
                                     sd_auc_model=float(w[m].dropna().std()), mean_auc_reference=float(w[refm].dropna().mean()), mean_difference=ci["mean"],
                                     low_95=ci["low"], high_95=ci["high"], share_splits_higher=float((d > 0).mean())))
        self.ad = pd.DataFrame(rows)
        self.tsv(self.ad, "R2_ad_cohorts_over_fold_splits.tsv")

    def c_external(self):
        rows = []
        for fn in sorted(os.listdir(os.path.join(self.J18, "ext"))):
            rows += pd.read_pickle(os.path.join(self.J18, "ext", fn))["rows"]
        self.tsv(pd.DataFrame(rows), "R3_rosmap_models_applied_to_small_geo_brain_cohorts.tsv")

    def c_persons(self):
        st, pw = [], []
        for n in self.main:
            fn = _out18("person", n, self.atask[n])
            if os.path.exists(fn):
                v = pd.read_pickle(fn)
                st += v.get("strata", [])
                pw += v.get("pathways", [])
        self.tsv(pd.DataFrame(st), "P1_risk_quintiles_per_cohort.tsv")
        self.tsv(pd.DataFrame(pw), "P2_pathways_that_carry_predicted_risk.tsv")

    def c_run16(self):
        p = self.cfg.get("run16_tables")
        f = os.path.join(p, "B3_every_representation_per_dataset.tsv") if p else None
        if not f or not os.path.exists(f):
            self.log("  run-16 tables not found: reproduction check skipped")
            return
        b = pd.read_csv(f, sep="\t")
        A = pd.read_csv(os.path.join(self.T, "A1_every_model_every_cohort.tsv"), sep="\t")
        rows = []
        for a, r16 in (("miRBurden: P1 (run-13 configuration)", "pathways (P1)"), (REF, "miRNAs (log, ridge)"), ("seed families", "seed families")):
            x = A[A.model == a].set_index("dataset").metric
            z = b[b.representation == r16].set_index("dataset").metric
            j = pd.concat([x.rename("this_run"), z.rename("run16")], axis=1).dropna()
            if len(j):
                rows.append(dict(this_run=a, run16=r16, cohorts=len(j), max_abs_difference=float((j.this_run - j.run16).abs().max())))
        self.tsv(pd.DataFrame(rows), "Z1_same_numbers_as_run16.tsv")

    def c_headline(self):
        L = ["# miRBurden algorithm study: headline numbers", ""]
        S = getattr(self, "side", pd.DataFrame())
        if len(S):
            S0 = S[(S.subset == "all cohorts") & (S.reference == REF)].sort_values("mean_difference", ascending=False)
            L += [f"## Against miRNA ridge, {S0.cohorts.max() if len(S0) else 0} cohorts", "",
                  "| model | mean AUC | miRNA ridge | difference (95 % interval) | cohorts higher |", "|---|---|---|---|---|"]
            for r in S0.itertuples():
                L.append(f"| {r.model} | {r.mean_auc_model:.3f} | {r.mean_auc_reference:.3f} | {r.mean_difference:+.3f} ({r.low_95:+.3f} to {r.high_95:+.3f}) | "
                         f"{r.cohorts_higher}/{r.cohorts} |")
        ad = getattr(self, "ad", pd.DataFrame())
        if len(ad):
            L += ["", "## AD cohorts over fold splits (against miRNA ridge)", "", "| cohort | model | mean AUC | difference (95 % interval) | splits higher |",
                  "|---|---|---|---|---|"]
            for r in ad[ad.reference == REF].sort_values(["dataset", "mean_difference"], ascending=[True, False]).itertuples():
                L.append(f"| {m16.short(r.dataset)} | {r.model} | {r.mean_auc_model:.3f} | {r.mean_difference:+.3f} ({r.low_95:+.3f} to {r.high_95:+.3f}) | "
                         f"{100 * r.share_splits_higher:.0f} % |")
        R = getattr(self, "rules", pd.DataFrame())
        if len(R):
            L += ["", "## Design rules (better in at least 70 % of cohorts, interval above zero)", ""] + [f"- {x}" for x in R.rule]
        with open(os.path.join(self.out, "HEADLINE_algo.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")

    # ------------------------------------------------------------------------------------------------ figures
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                             "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
        os.makedirs(self.F, exist_ok=True)
        for fn in (self.f_landscape, self.f_transitions, self.f_variance, self.f_algorithm, self.f_learners, self.f_ad, self.f_recipes, self.f_persons):
            try:
                fn(plt)
            except Exception as e:  # noqa: BLE001
                self.log(f"  figure {fn.__name__} failed: {e}\n{traceback.format_exc()[-600:]}")
            plt.close("all")

    def _save(self, fig, name):
        fig.savefig(os.path.join(self.F, name + ".png"))
        fig.savefig(os.path.join(self.F, name + ".pdf"))

    def f_landscape(self, plt):
        D = getattr(self, "grid", pd.DataFrame())
        if not len(D):
            return
        A = pd.read_csv(os.path.join(self.T, "A1_every_model_every_cohort.tsv"), sep="\t")
        sel = A[A.model == ALGO["sel"]].set_index("dataset").auc_scale
        order = D.groupby("dataset").delta.median().sort_values().index
        fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.16 * len(order) + 0.8)))
        data = [D[D.dataset == n].delta.dropna().values for n in order]
        ax.boxplot(data, vert=False, widths=0.6, showfliers=False, whis=(5, 95), patch_artist=True,
                   boxprops=dict(facecolor="#D6E4F0", edgecolor="#5A7A99", lw=0.6), medianprops=dict(color="#0B5FA5"), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        mr = D.groupby("dataset").mirna_ridge.first()
        pts = [(sel[n] - mr[n], i + 1) for i, n in enumerate(order) if n in sel.index]
        if pts:
            ax.scatter([p_[0] for p_ in pts], [p_[1] for p_ in pts], marker="D", s=12, color="#B8430F", zorder=3, label="configuration selected in training (out of fold)")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([m16.short(n) for n in order])
        ax.set_xlabel("AUC of a configuration minus AUC of miRNA ridge (boxes: all configurations, whiskers 5-95 %)")
        ax.set_title("Configuration landscape in every cohort", loc="left", pad=16)
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1)
        self._save(fig, "Algo01_configuration_landscape")

    def f_transitions(self, plt):
        T = getattr(self, "trans", pd.DataFrame())
        if not len(T):
            return
        T = T[T.is_reference_pair]
        rows, labels, heads = [], [], []
        for fac in dict.fromkeys(T.factor):
            d = T[T.factor == fac].sort_values("mean_change", ascending=False)
            ref = d.change_from.iloc[0]
            heads.append((len(rows), f"{fac.replace('_', ' ')} (vs {MAP_LABEL.get(ref, ref)})"))
            rows.append(None)
            labels.append("")
            for r in d.itertuples():
                rows.append(r)
                labels.append(MAP_LABEL.get(r.change_to, r.change_to).replace("_", " "))
        fig, ax = plt.subplots(figsize=(5.0, 0.17 * len(rows) + 0.8))
        for i, r in enumerate(rows):
            if r is None:
                continue
            col = "#0B5FA5" if r.low_95 > 0 else "#B8430F" if r.high_95 < 0 else "#9A9A9A"
            ax.hlines(i, r.low_95, r.high_95, color=col, lw=1)
            ax.scatter(r.mean_change, i, color=col, s=12, zorder=3)
        for i, h in heads:
            ax.text(0.0, i, h, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, fontweight="bold")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlabel("AUC change (mean over cohorts, 95 % interval)")
        ax.tick_params(axis="y", length=0)
        ax.set_title("Design-choice transitions", loc="left")
        self._save(fig, "Algo02_design_choice_transitions")

    def f_variance(self, plt):
        f4, f5 = os.path.join(self.T, "T4_variance_between_configurations.tsv"), os.path.join(self.T, "T5_configuration_rankings_between_cohorts.tsv")
        if not os.path.exists(f4):
            return
        V = pd.read_csv(f4, sep="\t")
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        ax = axs[0]
        v = V.dropna(subset=["share_shared_by_all_cohorts"])
        yv = np.arange(len(v))
        ax.barh(yv - 0.18, v.share_shared_by_all_cohorts, height=0.35, color="#0B5FA5", label="shared by all cohorts")
        ax.barh(yv + 0.18, v.share_cohort_specific, height=0.35, color="#C9A227", label="cohort-specific")
        ax.set_yticks(yv)
        ax.set_yticklabels([x.replace("_", " ") for x in v.design_choice])
        ax.set_xlabel("share of variance between configurations")
        ax.legend(frameon=False)
        ax.set_title("What drives performance", loc="left")
        ax = axs[1]
        if os.path.exists(f5):
            R = pd.read_csv(f5, sep="\t")
            for same, col, lab in ((True, "#0B5FA5", "same disease family"), (False, "#9A9A9A", "different families")):
                s = R[R.same_family == same].spearman
                if len(s):
                    ax.hist(s, bins=25, color=col, alpha=0.6, label=f"{lab} (median {s.median():.2f})")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_xlabel("Spearman correlation of configuration rankings")
            ax.set_ylabel("cohort pairs")
            ax.legend(frameon=False)
            ax.set_title("Do rankings transfer between cohorts?", loc="left")
        fig.tight_layout()
        self._save(fig, "Algo03_variance_and_transfer")

    def f_algorithm(self, plt):
        A = pd.read_csv(os.path.join(self.T, "A1_every_model_every_cohort.tsv"), sep="\t")
        W = A.pivot_table(index="dataset", columns="model", values="auc_scale")
        pairs = [(REF, ALGO["sel"]), (REF, ALGO["ens"]), (REF, ALGO["plus"])]
        pairs = [p for p in pairs if p[0] in W and p[1] in W]
        if not pairs:
            return
        fig, axs = plt.subplots(1, len(pairs), figsize=(7.2, 2.6))
        axs = np.atleast_1d(axs)
        for ax, (a, b) in zip(axs, pairs):
            d = W[[a, b]].dropna()
            col = ["#7B3F99" if n.startswith("AD-") or "dementia" in n else "#0B5FA5" if n.startswith("serum") else "#3A8F7B" for n in d.index]
            ax.scatter(d[a], d[b], s=12, c=col)
            lo, hi = min(d.min().min(), 0.4), max(d.max().max(), 1.0)
            ax.plot([lo, hi], [lo, hi], color="k", lw=0.6)
            ax.set_xlabel("miRNA ridge AUC")
            ax.set_ylabel(b.replace("miRBurden: ", "").replace("miRBurden + miRNAs: ", "+ miRNAs: "), fontsize=7)
            ax.set_title(f"higher in {(d[b] > d[a]).sum()}/{len(d)} cohorts", loc="left")
        fig.tight_layout()
        self._save(fig, "Algo04_algorithm_vs_mirna_ridge")

    def f_learners(self, plt):
        L = getattr(self, "learn", pd.DataFrame())
        if not len(L):
            return
        M = L.pivot_table(index="learner", columns="representation", values="mean_difference")
        fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(M) + 1.6))
        v = np.nanmax(np.abs(M.values)) if np.isfinite(M.values).any() else 0.05
        im = ax.imshow(M.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=30, ha="right")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M.values[i, j]):
                    ax.text(j, i, f"{M.values[i, j]:+.3f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, label="AUC difference vs the same learner on miRNAs")
        ax.set_title("Same learner, same tuning: pathway scores vs miRNAs", loc="left")
        self._save(fig, "Algo05_learners")

    def f_ad(self, plt):
        f = os.path.join(self.T, "R1_ad_cohorts_every_fold_split.tsv")
        if not os.path.exists(f):
            return
        P = pd.read_csv(f, sep="\t")
        show = [REF, ALGO["mens"], ALGO["sel"], ALGO["ens"], ALGO["plus"], "AutoML: miRNAs", "AutoML: pathway scores", "AutoML: miRNAs + pathway scores"]
        sets = list(dict.fromkeys(P.dataset))
        fig, axs = plt.subplots(1, len(sets), figsize=(7.2, 3.0))
        axs = np.atleast_1d(axs)
        for ax, n in zip(axs, sets):
            d = P[P.dataset == n]
            ms = [m for m in show if m in set(d.model)]
            data = [d[d.model == m].auc.values for m in ms]
            ax.boxplot(data, widths=0.6, showfliers=False)
            for i, v in enumerate(data):
                ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=4,
                           color="#B8430F" if ms[i].startswith(("miRNAs", "AutoML: miRNAs")) and "pathway" not in ms[i] else "#0B5FA5", alpha=0.6)
            ax.set_xticks(range(1, len(ms) + 1))
            ax.set_xticklabels([m.replace("miRBurden: ", "").replace("miRBurden + miRNAs: ", "+miRNAs ") for m in ms], rotation=60, ha="right", fontsize=5.5)
            ax.set_title(m16.short(n), loc="left", fontsize=7.5)
            ax.set_ylabel("AUC over fold splits")
        fig.tight_layout()
        self._save(fig, "Algo06_ad_cohorts_fold_splits")

    def f_recipes(self, plt):
        f = os.path.join(self.T, "G3_best_recipes_per_disease_family.tsv")
        if not os.path.exists(f):
            return
        G = pd.read_csv(f, sep="\t")
        if not len(G):
            return
        fams = list(dict.fromkeys(G.family))
        fig, axs = plt.subplots(len(fams), 1, figsize=(7.2, 1.4 * len(fams) + 0.6))
        axs = np.atleast_1d(axs)
        for ax, fm in zip(axs, fams):
            g = G[G.family == fm].head(8).iloc[::-1]
            ax.barh(range(len(g)), g.mean_gain_vs_mirna_ridge, color=np.where(g.mean_gain_vs_mirna_ridge > 0, "#0B5FA5", "#B8430F"))
            ax.set_yticks(range(len(g)))
            ax.set_yticklabels([q.replace("consensus_mtb_tarbase", "consensus").replace("|", " | ") for q in g.config], fontsize=5.5)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_title(fm, loc="left", fontsize=7)
        axs[-1].set_xlabel("mean AUC gain over miRNA ridge in the family's cohorts")
        fig.tight_layout()
        self._save(fig, "Algo07_best_recipes_per_family")

    def f_persons(self, plt):
        f = os.path.join(self.T, "P1_risk_quintiles_per_cohort.tsv")
        if not os.path.exists(f):
            return
        P = pd.read_csv(f, sep="\t")
        P = P[P.case_rate.notna()]
        if not len(P):
            return
        show = [n for n in P.dataset.unique() if n.startswith("AD-") or "dementia" in n][:3] or list(P.dataset.unique()[:3])
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for n in show:
            g = P[P.dataset == n]
            ax.plot(g.risk_quintile, g.case_rate, marker="o", ms=3, label=m16.short(n))
        ax.set_xlabel("quintile of out-of-fold pathway-score risk")
        ax.set_ylabel("share of cases")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.legend(frameon=False, fontsize=6)
        ax.set_title("Risk strata from person-level scores", loc="left")
        self._save(fig, "Algo08_person_level_risk_strata")

    # ------------------------------------------------------------------------------------------------ report and run
    def report(self):
        L = [f"# miRBurden algorithm study (v{VERSION})", ""]
        h = os.path.join(self.out, "HEADLINE_algo.md")
        if os.path.exists(h):
            L += [open(h).read(), ""]
        L += ["## Design", "", "```", json.dumps(PLAN18, indent=1), "```"]
        for f in sorted(os.listdir(self.T)) if os.path.isdir(self.T) else []:
            if not re.match(r"^[GTALRPZ]\d", f) or f.endswith(".gz"):
                continue
            try:
                d = pd.read_csv(os.path.join(self.T, f), sep="\t")
            except Exception:  # noqa: BLE001
                d = pd.DataFrame()
            L += ["", f"### {f}", ""] + (["_empty_"] if not len(d) else ["```", d.head(60).round(4).to_string(index=False), "```"])
        figs = sorted(x for x in os.listdir(self.F) if x.endswith(".png")) if os.path.isdir(self.F) else []
        L += ["", "## Figures", ""] + [f"- `{x}`" for x in figs]
        L += ["", "## Run", "", "```", json.dumps(self.summary, indent=1, default=str), "```"]
        with open(os.path.join(self.out, "REPORT_algo.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        self._summary()

    def _summary(self):
        with open(os.path.join(self.out, "summary_algo.json"), "w") as fh:
            json.dump(self.summary, fh, indent=1, default=str)

    def interim(self):
        self.collect()
        self.figures()
        self.report()
        mb.package(self.out, os.path.join(self.cfg["project"], "miRBurden_algo_interim.zip"), [], self.log)

    def run(self):
        t0 = time.time()
        must = ("load", "prepare", "outcomes")
        steps = (("load", self.load), ("sequencing_correction", self.seqfix), ("prepare", self.prepare), ("outcomes", self.outcomes),
                 ("mirna_models", self.stage_mir), ("configurations", self.stage_grid), ("recipes", self.stage_recipe), ("algorithm", self.stage_ens),
                 ("persons", self.stage_person), ("external", self.stage_ext), ("interim_results", self.interim), ("learners", self.stage_learn),
                 ("collect", self.collect), ("figures", self.figures), ("report", self.report))
        for name, fn in steps:
            self.step(name, fn)
            if name in must and str(self.summary["steps"].get(name, "")).startswith("FAILED"):
                self.log(f"step {name} is required; the run stops here")
                break
        bad = [k for k, v in self.summary.get("steps", {}).items() if str(v).startswith("FAILED")]
        errs = {k: v["errors"] for k, v in self.summary.get("jobs", {}).items() if v.get("errors")}
        unfinished = {k: f"{v['finished']}/{v['jobs']}" for k, v in self.summary.get("jobs", {}).items() if v.get("finished", 0) < v.get("jobs", 0)}
        self.summary.update(stages_with_job_errors=errs or "none", unfinished_stages=unfinished or "none", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        self.log(f"algorithm study finished in {(time.time() - t0) / 3600:.2f} h; failed steps: {bad or 'none'}; job errors: {errs or 'none'}; "
                 f"unfinished: {unfinished or 'none'}; collection errors: {self.summary.get('collect_errors', 'none')}")
        self.report()
        return 1 if bad or errs or self.summary.get("collect_errors") else (4 if unfinished else 0)


class Toy18(Study18):
    """The complete study on the synthetic cohorts of run 16 (outcomes follow shared targets), with synthetic CRISPRbrain context weights."""
    STRUCTURED = True
    load = m16.Toy16.load
    seqfix = m16.Toy16.seqfix

    def _crispr_contexts(self):
        rng = np.random.default_rng(18)
        GI = self.G["GI"]
        for W in CRISPR_CONTEXTS:
            v = rng.normal(size=len(GI)).astype(np.float32)
            for ctxt, w in self.G["wctx"].items():
                if "AD" in ctxt.split("+"):
                    w[W] = v / v.std()
        self.log("  synthetic CRISPRbrain context weights (self-test only)")


# ======================================================================================================== self-tests
def selftest18(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(18)
    r = {}
    n, p = 40, 60
    a = rng.normal(size=(n, p))
    a = (a - a.mean(0)) / a.std(0)
    y = (a[:, :3].sum(1) + rng.normal(size=n) > 0).astype(float)
    pr, inf = k16.ridge_blocks([a], [a[:5]], y)
    A = a / np.sqrt(p)
    lam = inf["lam"]
    loo = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        Am, ym = A[m] - A[m].mean(0), y[m] - y[m].mean()
        beta = np.linalg.solve(Am.T @ Am + lam * np.eye(p), Am.T @ ym)
        loo[i] = y[m].mean() + (A[i] - A[m].mean(0)) @ beta
    r["leave_one_out_identity"] = bool(np.allclose(loo, inf["loo"], atol=1e-8))
    beta, b0 = ridge_coef(a, y, lam)
    r["coefficients_reproduce_ridge_predictions"] = bool(np.allclose(b0 + a[:5] @ beta, pr, atol=1e-8))
    # every scoring: training features do not change when test people change
    nk, ng, npw = 30, 120, 12
    X = np.exp(rng.normal(3, 1, (n, nk)))
    L = np.log2(X + 1)
    Am_ = sp.csr_matrix((rng.random((nk, ng)) < 0.15).astype(np.float32))
    Sc = sp.csr_matrix((rng.random((npw, ng)) < 0.2).astype(np.float32))
    w = rng.random(ng).astype(np.float32)
    Wm, ok = k16.pathway_weights(Am_, w, Sc)
    cols = np.where(ok)[0]
    Wm, Sc_ok = Wm[:, cols], Sc[cols]
    Wz = zidf_weights(Am_, Sc_ok, Wm)
    Sw = sp.csr_matrix(Sc_ok.multiply(w[None, :]))
    tr, te = np.arange(n) < 30, np.arange(n) >= 30
    X2 = X.copy()
    X2[te] *= 7.0
    L2 = np.log2(X2 + 1)
    same = True
    for M in METHODS:
        feats = []
        for XX, LL in ((X, L), (X2, L2)):
            z = k16.fit_z(LL[tr])
            Zt, Ze = k16.apply_z(LL[tr], z), k16.apply_z(LL[te], z)
            U = logsum_load(XX, Am_)
            LUt, LUe = logsum_fold(U, tr, te)
            S, good = sum_scores(XX, Wm)
            feats.append(fold_features_cfg(M, tr, te, S=S, Zt=Zt, Ze=Ze, Wm=Wm, Wz=Wz, LUt=LUt, LUe=LUe, Sw=Sw)[0])
        same &= bool(np.allclose(feats[0], feats[1]))
    r["training_features_ignore_test_people_all_scorings"] = same
    c = dict(X=X, L=L)
    S, _ = sum_scores(X, Wm)
    a16 = m16.fold_features(c, dict(S=S, W=None), tr, te)
    a18 = fold_features_cfg("SUM", tr, te, S=S)
    z = k16.fit_z(L[tr])
    z16 = m16.fold_features(c, dict(S=None, W=Wm), tr, te)
    z18 = fold_features_cfg("ZSUM", tr, te, Zt=k16.apply_z(L[tr], z), Ze=k16.apply_z(L[te], z), Wm=Wm)
    r["sum_and_zsum_identical_to_run16"] = bool(np.allclose(a16[0], a18[0]) and np.allclose(a16[1], a18[1]) and np.allclose(z16[0], z18[0]))
    # PLAGE recovers a planted one-factor pathway
    f_ = rng.normal(size=200)
    Z = rng.normal(size=(200, 10)) * 0.3
    Z[:, :5] += f_[:, None]
    Z = (Z - Z.mean(0)) / Z.std(0)
    Wp = np.zeros((10, 1))
    Wp[:5, 0] = 1.0
    pa, _ = plage_block(Z, Z[:5], Wp)
    r["plage_recovers_planted_factor"] = bool(abs(np.corrcoef(pa[:, 0], f_)[0, 1]) > 0.95)
    # super learner
    Zs = rng.normal(size=(400, 4))
    yy = 0.6 * Zs[:, 0] + 0.4 * Zs[:, 1] + 0.01 * rng.normal(size=400)
    _, ws = nnls_stack(Zs[:300], yy[:300], Zs[300:])
    r["ensemble_recovers_weights"] = bool(abs(ws[0] - 0.6) < 0.02 and abs(ws[1] - 0.4) < 0.02 and ws[2] < 0.02 and ws[3] < 0.02)
    q = cid_of("consensus_mtb_tarbase", 1.0, "RECON3D", "CONSTRAINT", "SUM")
    r["configuration_id_round_trip"] = parse_cid(q) == ("consensus_mtb_tarbase", 1.0, "RECON3D", "CONSTRAINT", "SUM")
    r["p1_matches_run16_definition"] = q.replace("@1|", "@dil1|") == "|".join(m16.CONFIGS[0][2])
    d = np.array([0.01, 0.02, 0.015, 0.005, 0.012, 0.018, 0.009, 0.011, 0.016, 0.014])
    ci = resampled_interval(d)
    se = np.sqrt((1 / 10 + 1 / 9) * d.var(ddof=1))
    r["resampled_interval_exact"] = bool(np.isclose(ci["high"] - ci["mean"], stats.t.ppf(0.975, 9) * se))
    Xs = rng.normal(size=(120, 5))
    ys = (Xs[:, 0] + rng.normal(size=120) > 0).astype(float)
    mdl = m14.make14("LR_L2", "binary", 3).fit(Xs, ys)
    r["inner_score_is_inner_cv_score"] = bool(np.isclose(inner_score(mdl, Xs, ys, "binary", 3), mdl.best_score_))
    yb = (rng.random(200) < 0.4).astype(float)
    p1 = yb + rng.normal(size=200)
    I = k16.influence(yb, np.column_stack([p1, p1]), "binary")
    r["difference_se_zero_for_identical_models"] = bool(np.isclose(k16.influence_se(yb, I[:, 0] - I[:, 1], "binary"), 0))
    r["passed"] = all(v for k, v in r.items())
    pd.Series(r).to_csv(os.path.join(out, "selftest_algo.tsv"), sep="\t", header=["passed"])
    log(f"self-tests: {sum(bool(v) for k, v in r.items() if k != 'passed')}/{len(r) - 1} passed" + ("" if r["passed"] else f"; FAILED: {[k for k, v in r.items() if not v]}"))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    t = sub.add_parser("toy")
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--scale", type=float, default=0.1)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    b.add_argument("--project", required=True)
    b.add_argument("--workers", type=int, default=0)
    b.add_argument("--run16-tables", default="")
    args = ap.parse_args()
    if args.cmd == "selftest":
        r = selftest18(args.out, mb.Log(os.path.join(args.out, "selftest_algo.log")))
        return 0 if r["passed"] else 3
    if args.cmd == "toy":
        os.makedirs(os.path.join(args.out, "genesets"), exist_ok=True)
        log = mb.Log(os.path.join(args.out, "results", "analysis_algo.log"))
        cfg = dict(project=args.out, out_dir4=os.path.join(args.out, "results"), private_dir4=os.path.join(args.out, "private"),
                   geneset_dir=os.path.join(args.out, "genesets"), workers=args.workers, decisive_scale=args.scale, algo_scale=args.scale)
        return Toy18(cfg, log).run()
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_algo")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "design_algo.json"), "w") as fh:
        json.dump(dict(PLAN18, written_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    log = mb.Log(os.path.join(out_dir, "analysis_algo.log"))
    log(f"miRBurden algorithm study, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_algo")
    cfg["run16_tables"] = args.run16_tables
    for ov in ("config_phase2_overrides.json", "config_algo_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    return Study18(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
