#!/usr/bin/env python
"""
miRBurden decisive study (v16): is the value of an individual-level miRNA pathway score BIOLOGY, and when does it matter?
Runs beside run 15 in its own folder; it answers the questions run 15 does not ask.

Run 13 showed: (i) pathway scores predict AD in both ROSMAP cohorts, (ii) against the best single-miRNA learner the advantage is
about +0.01 AUC in the full cohorts, (iii) it is much larger with few training people. Work on mRNA pathway models found that random
pathways usually predict as well as real ones. So the question that decides the paper is whether the TRUE miRNA-target map does
better than alternative maps of the same shape, in full cohorts and in small ones.

  A  anatomy      true map vs rewired / family-permuted / miRNA-permuted maps, random gene groups, random sparse projections, PCA,
                  miRNA families, abundance-scale and log-scale single miRNAs, lasso; same folds, same closed-form ridge
  F  few-shot     the same comparison with 10 ... 800 training people; how many people the target knowledge is worth
  C  convergence  do miRNAs that target the same pathways have similar disease effects, given co-expression? (REML)
  R  replication  do OTHER miRNAs with similar targets replicate across cohorts when the same miRNA does not?
  T  portability  models trained in one cohort applied unchanged in another; few-shot adaptation
  B  hold-out     whole batches (ROSMAP) and whole hospitals (TCGA) held out; technical-only and batch-only models
  I  integrity    does each platform's profile match the same person's mRNA? adjustment for cell composition and technical variables;
                  age- and sex-matched pairs
  P  pathways     associations calibrated against the same alternative maps, replicated across cohorts
  W  power        simulated outcomes on the real miRNA data: power and type I error of the whole design
  U  utility      calibration and decision curves

Every hypothesis, dataset role, primary configuration and decision rule is written to analysis_plan_decisive.json before any
outcome is analysed. Individual-level files stay in results/private_decisive.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirb16_core as k16  # noqa: E402
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
import mirburden12 as m12  # noqa: E402
import mirburden14 as m14  # noqa: E402
import mirburden15 as m15  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "16.0.0"
SEED = 20261222
_R = m9._R
_safe = m14._safe

# id, description, (target model, gene groups, gene weight, scoring), maps per null kind
CONFIGS = [
    ("P1", "frozen winner of the NanoString discovery (run 13)", ("consensus_mtb_tarbase@dil1", "RECON3D", "CONSTRAINT", "SUM"),
     dict(rewired=1000, family=1000, mirna=200, groups=200, columns=200)),
    ("P2", "as P1 with sequence-predicted targets (no literature bias)", ("targetscan@dil1", "RECON3D", "CONSTRAINT", "SUM"),
     dict(rewired=500, family=500)),
    ("P3", "consensus targets, KEGG, uniform gene weight", ("consensus_mtb_tarbase@dil1", "KEGG", "UNIFORM", "SUM"),
     dict(rewired=500, family=500, mirna=200, groups=200, columns=200)),
    ("P4", "as P3 on the log scale (abundance scale removed)", ("consensus_mtb_tarbase@dil1", "KEGG", "UNIFORM", "ZSUM"),
     dict(rewired=300, family=300)),
    ("P5", "consensus targets, GO biological process, uniform", ("consensus_mtb_tarbase@dil1", "GOBP", "UNIFORM", "SUM"),
     dict(rewired=100, family=100)),
    ("P6", "ROSMAP primary of runs 9-15", ("tarbase_all", "KEGG", "PRIOR", "SUM"), dict(rewired=200, family=200)),
    ("P7", "ROSMAP reference of runs 1-15 (strong evidence)", ("REFERENCE", "KEGG", "UNIFORM", "SUM"), dict(rewired=200, family=200)),
]
PRIMARY = "P1"
DISCOVERY = "AD-brain-ROSMAP_NS"          # P1 was chosen in this cohort: never part of a confirmatory test of P1
FEW_CONFIGS = ("P1", "P2", "P3")
FEW_MAPS = 300
FEW_N = (10, 20, 30, 50, 100, 200, 400, 800)
FEW_PRIMARY_N = 30
CONV_MAPS = {"P1": 500, "P2": 300, "P3": 300}
REP_CONFIGS = ("P1", "P2", "P3", "P5", "P7")
PORT_MAPS = {"P1": 300, "P2": 200, "P3": 200}
PATH_CONFIGS = ("P1", "P2", "P3", "P5")
SWEEPS = 60
W_CL = [(1.0, 0.3), (1.0, 1.0), (1.0, 3.0), (1.0, 10.0)]
W_AD = [(1.0 - r, r) for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
W_ADCL = [(1.0 - r, r, c) for r in (0.0, 0.25, 0.5, 0.75, 1.0) for c in (0.3, 1.0, 3.0)]
MARGIN_BATCH = 0.05
DISCOVERY_FREE = ("P7",)                  # fixed before any NanoString result was seen; every other configuration was shaped by that cohort
CELL_MARKERS = {
    "excitatory": "SLC17A7 CAMK2A NRGN SATB2 NEUROD6 TBR1", "inhibitory": "GAD1 GAD2 SLC32A1 SST PVALB VIP",
    "astrocyte": "AQP4 GFAP SLC1A2 SLC1A3 GJA1 ALDH1L1", "oligodendrocyte": "MBP MOBP PLP1 MOG MAG CNP",
    "OPC": "PDGFRA VCAN CSPG4 OLIG1", "microglia": "CX3CR1 P2RY12 CSF1R C1QA C1QB AIF1", "vascular": "CLDN5 FLT1 VWF PECAM1 PDGFRB RGS5",
}
PLAN16 = {
    "version": VERSION, "seed": SEED,
    "question": "does the true miRNA-target map carry disease information beyond any map of the same shape, and at which sample sizes",
    "primary_configuration": "P1 = " + "|".join(CONFIGS[0][2]) + " (chosen in ROSMAP NanoString in run 13, before this study)",
    "confirmatory_datasets": "every main dataset except ROSMAP NanoString (the cohort in which P1 was chosen and which shaped P2-P6); one outcome per dataset, the first "
                             "not solved by single miRNAs + clinical data (AUC < 0.97), the rule of runs 14-15",
    "scores": "pathway score = the score of runs 9-15 (abundance scale, SUM); degree-corrected score = standardised log expression times the "
              "Pearson residuals of the target-pathway weights, which removes the built-in advantage of hub miRNAs and large pathways",
    "hypotheses": {
        "H1a": "full cohorts, pathway score: the true target map predicts better than rewired maps",
        "H1b": "full cohorts, degree-corrected score: the true target map predicts better than rewired maps",
        "H2a": f"small cohorts ({FEW_PRIMARY_N} training people), pathway score: true better than rewired",
        "H2b": f"small cohorts ({FEW_PRIMARY_N} training people), degree-corrected score: true better than rewired",
        "H3": "convergence: miRNAs with similar target pathways have similar disease effects given co-expression",
        "H4": "functional replication: effects of miRNAs in one cohort are predicted by OTHER miRNAs with similar targets in an "
              "independent cohort of the same or a related disease, given co-expression",
        "H5": "portability: degree-corrected models transfer between cohorts better than models built on rewired maps"},
    "test": "per hypothesis and kind of alternative map one exact permutation test: statistic summed over datasets, the same alternative map in every dataset",
    "decision": "TARGET BIOLOGY is claimed only if the true map beats BOTH rewired maps and family-permuted maps: the larger of the two p-values, Holm-corrected "
                "over the seven hypotheses, < 0.05. Beating rewired maps alone is called MAP STRUCTURE (seed families, diversity of the profiles), because simulations "
                "show that rewired maps alone are too lenient a comparison when single miRNAs drive the outcome",
    "literature_bias": "P2 repeats every test with sequence-predicted targets, which cannot be circular with published disease miRNAs",
    "comparator": "single miRNAs with the better of closed-form ridge, abundance-scale ridge and lasso, chosen in favour of the single miRNAs",
    "robustness": f"batches / hospitals held out: performance loss with 95 % CI against the margin {MARGIN_BATCH} AUC",
    "power": "simulated outcomes on the real miRNA matrices, so a negative result can be interpreted",
    "no_leakage": "scales, penalties and block weights are estimated in training people only; folds of runs 12-15; people never split",
}


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m15, name, None) or getattr(m14, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-900:]}"


def _out(sub, *parts):
    return os.path.join(_R["dir"], sub, _safe("__".join(map(str, parts))) + ".pkl")


def _cfg(cid):
    return _R["cfg16"][cid]


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


# ======================================================================================================== context of a dataset
def ctx(dname, task=None):
    """Everything an analysis of one outcome needs, once per process."""
    task = task or _R["atask"].get(dname)
    c = _R.setdefault("ctx_cache", {})
    if (dname, task) in c:
        return c[(dname, task)]
    d = _R["D"][dname]
    t = m12._task(d, task)
    if t is None:
        return None
    _, rows, C, y = t["tiers"][0]
    X = np.clip(np.asarray(d["blocks"][0]["Xv"][rows], float), 0, None)
    keep = X.std(0) > 0
    out = dict(name=dname, task=t["name"], kind=t["kind"], rows=rows, y=np.asarray(y, float), C=C if C is not None and C.shape[1] else None,
               X=X[:, keep], L=np.log2(X[:, keep] + 1), kidx=np.asarray(d["blocks"][0]["kidx"])[keep], keys=[k for k, u in zip(d["keys"], keep) if u],
               groups=np.asarray(d["groups"])[rows].astype(str), seed=t["seed"], family=d["family"], context=d["context"], tissue=d["tissue"],
               clin_names=t["clin_names"])
    while len(c) >= 3:
        c.pop(next(iter(c)))
    c[(dname, task)] = out
    return out


def gene_weight(context, W):
    w = _R["G"]["wctx"][context].get(W)
    return None if w is None else np.asarray(w, float)


# ======================================================================================================== alternative maps
def base_csr(T):
    return _R["csr"][T.split("@")[0]]


def dilute(A, T):
    m = re.search(r"@dil([\d.]+)$", T)
    if not m:
        return A
    deg = np.diff(A.indptr).astype(float)
    f = np.where(deg > 0, deg, 1.0) ** -float(m.group(1))
    return sp.diags(f.astype(np.float32)) @ A


def map_file(base, b):
    return os.path.join(_R["mapdir"], f"{_safe(base)}__rewired__{b}.npz")


def get_map(T, kind, b):
    """Alternative map number b of a target model (the same map in every dataset and analysis)."""
    base = T.split("@")[0]
    A = base_csr(T)
    if kind == "rewired":
        try:
            with np.load(map_file(base, b)) as z:
                A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=A.shape)
        except Exception:  # noqa: BLE001  (missing or damaged file: the seed gives the identical map again)
            rows, vals = k16.rows_of(A)
            A = k16.rewired_map(rows, vals, A.shape[1], np.random.default_rng(_seed("rewired", base, b)), SWEEPS)
    elif kind == "family":
        A = A[k16.permuted_families(_R["key_fam"], np.diff(A.indptr), np.random.default_rng(_seed("family", base, b)))]
    elif kind == "mirna":
        A = A[k16.permuted_keys(np.diff(A.indptr), np.random.default_rng(_seed("mirna", base, b)))]
    return dilute(A.tocsr(), T)


def _job_maps(args):
    base, lo, hi = args
    A = _R["csr"][base]
    rows, vals = k16.rows_of(A)
    for b in range(lo, hi):
        fn = map_file(base, b)
        if os.path.exists(fn):
            continue
        M = k16.rewired_map(rows, vals, A.shape[1], np.random.default_rng(_seed("rewired", base, b)), SWEEPS)
        tmp = fn[:-4] + f".part{os.getpid()}.npz"
        np.savez(tmp, data=M.data.astype(np.float32), indices=M.indices.astype(np.int32), indptr=M.indptr.astype(np.int64))
        os.replace(tmp, fn)
    return "ok"


def map_weights(c, cid, kind="true", b=0, kidx=None):
    """miRNA x pathway weights (all pathways of the collection) and the usable pathways for the miRNAs of dataset context c."""
    T, coll, W, _ = _cfg(cid)
    kidx = c["kidx"] if kidx is None else kidx
    w = gene_weight(c["context"], W)
    if w is None:
        return None, None
    Sc = _R["G"]["coll"][coll]
    if kind == "groups":
        bins, members = _R["degbins16"][T.split("@")[0]]
        Sc = m12.random_collection(Sc, bins, members, np.random.default_rng(_seed("groups", T.split("@")[0], coll, b)))
        A = dilute(base_csr(T), T)
    elif kind in ("true", "columns"):
        A = dilute(base_csr(T), T)
    else:
        A = get_map(T, kind, b)
    Wm, ok = k16.pathway_weights(A[kidx], w, Sc)
    if kind == "columns":
        Wm = k16.permute_columns(Wm, np.random.default_rng(_seed("columns", cid, b)))
    return Wm, ok


def scores_from(c, cid, Wm, ok, X=None, L=None):
    """Fold-independent part of the scores: SUM scores for every sample; for ZSUM the weights are returned and applied in the fold."""
    method = _cfg(cid)[3]
    if ok is None or ok.sum() < 5:
        return None
    if method == "SUM":
        S = (c["X"] if X is None else X) @ Wm[:, ok]
        good = S.std(0) > 1e-12 * np.maximum(np.abs(S).mean(0), 1e-300)
        return None if good.sum() < 5 else dict(S=S[:, good], W=None, ok=np.where(ok)[0][good])
    return dict(S=None, W=Wm[:, ok], ok=np.where(ok)[0])


def fold_features(c, sc, tr, te, L=None):
    """Pathway features of the training and test people; every scale estimated on the training people."""
    if sc["S"] is not None:
        a, b = sc["S"][tr], sc["S"][te]
    else:
        L = c["L"] if L is None else L
        z = k16.fit_z(L[tr])
        a, b = k16.apply_z(L[tr], z) @ sc["W"], k16.apply_z(L[te], z) @ sc["W"]
    p = k16.fit_scale(a)
    return k16.apply_scale(a, p), k16.apply_scale(b, p)


def clin_block(c, tr, te):
    return p7.zclin(c["C"][tr], c["C"][te])


def cv_folds(c):
    return m9.gfolds(c["y"], c["kind"], c["groups"], c["seed"])


def usable(c, tr, te):
    return te.any() and (c["kind"] != "binary" or (len(np.unique(c["y"][tr])) == 2 and len(np.unique(c["y"][te])) == 2))


# ======================================================================================================== A anatomy
DC = "degree-corrected"


def corrected_block(E, zt, ze):
    return k16.corrected_scores(zt, ze, E)


def _job_anatomy(args):
    """Out-of-fold performance of the scores built on maps lo ... hi-1 of one kind (closed-form ridge, folds of runs 12-15).
    pathways: the score of runs 9-15; degree-corrected: the score of this study; adaptive: single miRNAs plus the scores with a
    block weight chosen in the training people (0 = miRNAs only)."""
    dname, task, cid, kind, lo, hi = args
    fn = _out("anatomy", dname, task, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    y, n, hasc = c["y"], len(c["y"]), c["C"] is not None
    true = kind == "true"
    feats = ["pathways", DC] + (["pathways + clinical"] if hasc and (true or lo < 200) else [])
    if true:
        feats += ["adaptive", f"adaptive {DC}"] + ([f"{DC} + clinical", f"adaptive {DC} + clinical"] if hasc else [])
    elif cid == PRIMARY and kind in ("rewired", "family") and lo < 200:
        feats += [f"adaptive {DC}"]
    f = cv_folds(c)
    P = {a: np.full((n, hi - lo), np.nan) for a in feats}
    prob = {a: np.full(n, np.nan) for a in feats} if true and c["kind"] == "binary" else {}
    npw, rho = [], {}
    folds = []
    for k in range(10):
        tr, te = f != k, f == k
        if usable(c, tr, te):
            zm = k16.fit_z(c["L"][tr])
            folds.append((tr, te, clin_block(c, tr, te) if hasc else None, (k16.apply_z(c["L"][tr], zm), k16.apply_z(c["L"][te], zm))))
    for j, b in enumerate(range(lo, hi)):
        Wm, ok = map_weights(c, cid, kind, b)
        sc = scores_from(c, cid, Wm, ok) if Wm is not None else None
        if sc is None:
            continue
        E = k16.target_profile(Wm[:, ok])
        npw.append(len(sc["ok"]))
        for tr, te, cl, mi in folds:
            pw = fold_features(c, sc, tr, te)
            dc = corrected_block(E, *mi)
            blocks = {"pathways": ([pw], None), DC: ([dc], None), "adaptive": ([mi, pw], W_AD), f"adaptive {DC}": ([mi, dc], W_AD)}
            if hasc:
                blocks.update({"pathways + clinical": ([pw, cl], W_CL), f"{DC} + clinical": ([dc, cl], W_CL), f"adaptive {DC} + clinical": ([mi, dc, cl], W_ADCL)})
            for ft in feats:
                bl, grid = blocks[ft]
                pr, inf = k16.ridge_blocks([x[0] for x in bl], [x[1] for x in bl], y[tr], grid)
                if true and ft.startswith("adaptive"):
                    rho.setdefault(ft, []).append(inf["weights"][1])
                P[ft][te, j] = pr
                if ft in prob:
                    prob[ft][te] = k16.platt(inf["loo"], y[tr], pr)
    out = dict(dataset=dname, task=task, config=cid, kind=kind, lo=lo, hi=hi, n=n, metric={}, inf={}, n_maps={}, pathways=npw,
               adaptive_weight={a: float(np.mean(v)) for a, v in rho.items()})
    for ft in feats:
        ok = np.isfinite(P[ft]).any(1)
        m = np.full(hi - lo, np.nan)
        if ok.any():
            good = np.isfinite(P[ft][ok]).all(0)
            m[good] = k16.metric_cols(y[ok], P[ft][ok][:, good], c["kind"])
            I = np.full(n, np.nan)
            I[ok] = k16.influence(y[ok], P[ft][ok][:, good], c["kind"]).sum(1)
            out["inf"][ft], out["n_maps"][ft] = I, int(good.sum())
        out["metric"][ft] = m
    if true:
        out.update(oof={ft: P[ft][:, 0] for ft in feats}, prob=prob, y=y, folds=f)
    p8._save(fn, out)
    return "ok"


BASE_REPS = ("miRNAs (log, ridge)", "miRNAs (abundance scale, ridge)", "miRNAs (log, unscaled ridge)", "PCA of miRNAs", "seed families", "miRNAs (lasso)")


def base_blocks(c, tr, te):
    """Knowledge-free representations of the training and test people."""
    out = {}
    z = k16.fit_z(c["L"][tr])
    a, b = k16.apply_z(c["L"][tr], z), k16.apply_z(c["L"][te], z)
    out["miRNAs (log, ridge)"] = (a, b)
    X = c["X"]
    mu = X[tr].mean(0)
    s = np.sqrt((X[tr].std(0) ** 2).mean())
    out["miRNAs (abundance scale, ridge)"] = ((X[tr] - mu) / s, (X[te] - mu) / s)
    mu = c["L"][tr].mean(0)
    s = np.sqrt((c["L"][tr].std(0) ** 2).mean())
    out["miRNAs (log, unscaled ridge)"] = ((c["L"][tr] - mu) / s, (c["L"][te] - mu) / s)
    fam = pd.Series([k16.key_family(k) for k in c["keys"]])
    codes, _ = pd.factorize(fam)
    F = np.zeros((len(codes), codes.max() + 1))
    F[np.arange(len(codes)), codes] = 1.0
    S = np.log2(X @ F + 1)
    zf = k16.fit_z(S[tr])
    out["seed families"] = (k16.apply_z(S[tr], zf), k16.apply_z(S[te], zf))
    return out


def pca_predict(a, b, y, ks=(2, 5, 10, 20, 40)):
    """Ridge on the first k principal components of the training people, k and penalty by leave-one-out error."""
    U, s, Vt = np.linalg.svd(a, full_matrices=False)
    best = None
    for k in ks:
        if k > min(len(s), len(y) - 2):
            continue
        A, B = U[:, :k] * s[:k], b @ Vt[:k].T
        pr, inf = k16.ridge_blocks([A], [B], y)
        if best is None or inf["press"] < best[1]["press"]:
            best = (pr, inf)
    return best if best is not None else k16.ridge_blocks([a], [b], y)


def lasso_predict(a, b, y, kind, groups, seed, Cs=None, extra=None):
    """L1 model, penalty by inner 3-fold cross-validation of the training people."""
    from sklearn.linear_model import Lasso, LogisticRegression
    if extra is not None:
        a, b = np.hstack([a, extra[0]]), np.hstack([b, extra[1]])
    grid = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    mk = (lambda v: LogisticRegression(penalty="l1", solver="liblinear", C=v, max_iter=2000, random_state=0)) if kind == "binary" \
        else (lambda v: Lasso(alpha=0.1 / v * max(np.std(y), 1e-9), max_iter=5000))
    pred = (lambda m, x: m.decision_function(x)) if kind == "binary" else (lambda m, x: m.predict(x))
    rng = np.random.default_rng(seed)
    f = np.zeros(len(y), int)
    if kind == "binary":
        for v in (0, 1):
            ix = rng.permutation(np.where(y == v)[0])
            f[ix] = np.arange(len(ix)) % 3
    else:
        f = rng.permutation(np.arange(len(y)) % 3)
    if groups is not None:                       # samples of one person stay together
        first = pd.Series(f).groupby(np.asarray(groups)).transform("first").values
        f = first
    sc = np.zeros(len(grid))
    for i, v in enumerate(grid):
        o = np.full(len(y), np.nan)
        for k in range(3):
            tr, te = f != k, f == k
            if not te.any() or (kind == "binary" and len(np.unique(y[tr])) < 2):
                continue
            p = pred(mk(v).fit(a[tr], y[tr]), a[te])
            o[te] = (p - p.mean()) if te.sum() > 3 else p
        ok = np.isfinite(o)
        s = k16.metric_cols(y[ok], o[ok], kind) if ok.sum() > 5 else np.nan
        sc[i] = s if np.isfinite(s) else -1
    return pred(mk(grid[int(np.argmax(sc))]).fit(a, y), b)


def _job_base(args):
    dname, task = args
    fn = _out("base", dname, task)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    y, n, hasc = c["y"], len(c["y"]), c["C"] is not None
    f = cv_folds(c)
    P, prob = {}, {}
    for k in range(10):
        tr, te = f != k, f == k
        if not usable(c, tr, te):
            continue
        B = base_blocks(c, tr, te)
        cl = clin_block(c, tr, te) if hasc else None
        res = {}
        if hasc:
            res["clinical"] = k16.ridge_blocks([cl[0]], [cl[1]], y[tr])
        for r, (a, b) in B.items():
            res[r] = k16.ridge_blocks([a], [b], y[tr])
            if hasc:
                res[r + " + clinical"] = k16.ridge_blocks([a, cl[0]], [b, cl[1]], y[tr], W_CL)
        a, b = B["miRNAs (log, ridge)"]
        res["PCA of miRNAs"] = pca_predict(a, b, y[tr])
        res["miRNAs (lasso)"] = (lasso_predict(a, b, y[tr], c["kind"], c["groups"][tr], c["seed"] + k), None)
        if hasc:
            res["miRNAs (lasso) + clinical"] = (lasso_predict(a, b, y[tr], c["kind"], c["groups"][tr], c["seed"] + k, extra=cl), None)
        for r, (pr, inf) in res.items():
            P.setdefault(r, np.full(n, np.nan))[te] = pr
            if inf is not None and c["kind"] == "binary":
                prob.setdefault(r, np.full(n, np.nan))[te] = k16.platt(inf["loo"], y[tr], pr)
    ok = np.isfinite(next(iter(P.values())))
    out = dict(dataset=dname, task=task, kind=c["kind"], n=n, metric={r: float(k16.metric_cols(y[ok], p[ok], c["kind"])) for r, p in P.items()},
               inf={}, oof=P, prob=prob, y=y, C=c["C"], clin_names=c["clin_names"], n_mirnas=c["L"].shape[1], rows=c["rows"])
    for r, p in P.items():
        I = np.full(n, np.nan)
        I[ok] = k16.influence(y[ok], p[ok], c["kind"])[:, 0]
        out["inf"][r] = I
    p8._save(fn, out)
    return "ok"


def _job_learner(args):
    """Does the result depend on the learner? Nested-tuned ridge-logistic and lasso-logistic (ridge / lasso for continuous outcomes)."""
    dname, task, cid, kind, b, alg = args
    fn = _out("learner", dname, task, cid, kind, b, alg)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    y, n = c["y"], len(c["y"])
    f = cv_folds(c)
    sc = None
    if kind != "miRNAs":
        Wm, ok = map_weights(c, cid, kind, b)
        sc = scores_from(c, cid, Wm, ok) if Wm is not None else None
        if sc is None:
            p8._save(fn, dict(dataset=dname, metric=np.nan))
            return "none"
    p = np.full(n, np.nan)
    for k in range(10):
        tr, te = f != k, f == k
        if not usable(c, tr, te):
            continue
        if sc is None:
            z = k16.fit_z(c["L"][tr])
            a, t_ = k16.apply_z(c["L"][tr], z), k16.apply_z(c["L"][te], z)
        else:
            a, t_ = fold_features(c, sc, tr, te)
        mdl = m14.make14(alg, c["kind"], c["seed"] + k)
        mdl.fit(a, y[tr])
        p[te] = m9.predict(mdl, c["kind"], t_)
    ok = np.isfinite(p)
    p8._save(fn, dict(dataset=dname, task=task, config=cid, kind=kind, map=b, learner=alg, metric=float(k16.metric_cols(y[ok], p[ok], c["kind"]))))
    return "ok"


# ======================================================================================================== F few-shot
def few_splits(c, ns=FEW_N):
    """Training sets of n people (binary outcomes: n/2 per class, one sample per person); test: everybody else (at most 400 samples,
    outcome-stratified). The same splits for every representation and map."""
    key = ("few", c["name"], c["task"]) + (() if ns == FEW_N else tuple(ns))
    cache = _R.setdefault("few_cache", {})
    if key in cache:
        return cache[key]
    rng = np.random.default_rng(_seed(*key))
    y, g = c["y"], c["groups"]
    first = pd.Series(np.arange(len(y))).sample(frac=1.0, random_state=int(rng.integers(2 ** 31)))
    one = np.sort(first[~pd.Series(g[first.values], index=first.index).duplicated()].values)
    out = []
    for n in ns:
        reps = 100 if n <= 50 else 50 if n <= 200 else 20
        if c["kind"] == "binary":
            p1, p0 = one[y[one] == 1], one[y[one] == 0]
            if n // 2 > 0.7 * min(len(p1), len(p0)) or min(len(p1), len(p0)) - n // 2 < 8:
                continue
        elif n > 0.7 * len(one) or len(one) - n < 20:
            continue
        for r in range(reps):
            tr = np.concatenate([rng.choice(p1, n // 2, replace=False), rng.choice(p0, n // 2, replace=False)]) if c["kind"] == "binary" \
                else rng.choice(one, n, replace=False)
            rest = np.where(~np.isin(g, g[tr]))[0]
            if len(rest) > 400:
                if c["kind"] == "binary":
                    a, b = rest[y[rest] == 1], rest[y[rest] == 0]
                    na = int(np.clip(round(400 * len(a) / len(rest)), min(len(a), 40), 400 - min(len(b), 40)))
                    rest = np.concatenate([rng.choice(a, min(na, len(a)), replace=False), rng.choice(b, min(400 - na, len(b)), replace=False)])
                else:
                    rest = rng.choice(rest, 400, replace=False)
            out.append((n, r, np.sort(tr), np.sort(rest)))
    cache.clear()
    cache[key] = out
    return out


def _job_few(args):
    dname, task, cid, kind, lo, hi = args
    fn = _out("few", dname, task, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    y = c["y"]
    sp_ = few_splits(c)
    ns = sorted(set(s[0] for s in sp_))
    M = {ft: np.full((hi - lo, len(sp_)), np.nan) for ft in ("pathways", DC)}
    maps = []                                   # splits outside, maps inside: one split's features in memory at a time
    for b in range(lo, hi):
        Wm, ok = map_weights(c, cid, kind, b)
        sc = scores_from(c, cid, Wm, ok) if Wm is not None else None
        maps.append(None if sc is None else (sc, k16.target_profile(Wm[:, ok])))
    for i, (n, r, tr, te) in enumerate(sp_):
        z = k16.fit_z(c["L"][tr])
        zt, ze = k16.apply_z(c["L"][tr], z), k16.apply_z(c["L"][te], z)
        for j, mp in enumerate(maps):
            if mp is None:
                continue
            for ft, (a, t_) in (("pathways", fold_features(c, mp[0], tr, te)), (DC, corrected_block(mp[1], zt, ze))):
                M[ft][j, i] = k16.metric_cols(y[te], k16.ridge_blocks([a], [t_], y[tr])[0], c["kind"])
    nn = np.array([s[0] for s in sp_])
    out = dict(dataset=dname, task=task, config=cid, kind=kind, lo=lo, hi=hi, ns=ns, outcome_kind=c["kind"],
               mean={ft: np.array([[np.nanmean(v[j, nn == n]) for n in ns] for j in range(hi - lo)]).reshape(hi - lo, len(ns)) for ft, v in M.items()})
    if kind == "true":
        out.update(per_split={ft: v[0] for ft, v in M.items()}, split_n=nn)
    p8._save(fn, out)
    return "ok"


def _job_fewbase(args):
    """Knowledge-free representations and the adaptive model on the same small training sets."""
    dname, task = args
    fn = _out("fewbase", dname, task)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    y = c["y"]
    sp_ = few_splits(c)
    nn = np.array([s[0] for s in sp_])
    reps = list(BASE_REPS) + [f"adaptive ({cid})" for cid in FEW_CONFIGS if cid in _R["cfg16"]] + (["clinical"] if c["C"] is not None else [])
    M = {r: np.full(len(sp_), np.nan) for r in reps}
    scs = {}
    for cid in FEW_CONFIGS:
        if cid in _R["cfg16"]:
            Wm, ok = map_weights(c, cid)
            scs[cid] = dict(E=k16.target_profile(Wm[:, ok])) if Wm is not None and ok.sum() >= 5 else None
    for i, (n, r, tr, te) in enumerate(sp_):
        B = base_blocks(c, tr, te)
        ev = lambda p: k16.metric_cols(y[te], p, c["kind"])  # noqa: E731
        for rp, (a, b) in B.items():
            M[rp][i] = ev(k16.ridge_blocks([a], [b], y[tr])[0])
        a, b = B["miRNAs (log, ridge)"]
        M["PCA of miRNAs"][i] = ev(pca_predict(a, b, y[tr])[0])
        try:
            M["miRNAs (lasso)"][i] = ev(lasso_predict(a, b, y[tr], c["kind"], None, _seed("few", i)))
        except Exception:  # noqa: BLE001
            pass
        if c["C"] is not None:
            q = clin_block(c, tr, te)
            M["clinical"][i] = ev(k16.ridge_blocks([q[0]], [q[1]], y[tr])[0])
        for cid, sc in scs.items():
            if sc is not None:
                p, q = corrected_block(sc["E"], a, b)
                M[f"adaptive ({cid})"][i] = ev(k16.ridge_blocks([a, p], [b, q], y[tr], W_AD)[0])
    p8._save(fn, dict(dataset=dname, task=task, outcome_kind=c["kind"], split_n=nn, per_split=M))
    return "ok"


# ======================================================================================================== C convergence
def _job_conv(args):
    dname, task, cid, kind, lo, hi = args
    fn = _out("conv", dname, task, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    Z = k16.apply_z(c["L"], k16.fit_z(c["L"]))
    Pz = k16.reml_setup(Z, c["y"], c["C"])
    base = k16.reml_profile(Pz, np.eye(Pz["m"]))
    rows = []
    for b in range(lo, hi):
        Wm, ok = map_weights(c, cid, kind, b)
        if Wm is None or ok.sum() < 5:
            rows.append(dict(map=b, llr=np.nan))
            continue
        rows.append(dict(map=b, **k16.convergence_scan(Pz, k16.target_similarity(Wm[:, ok]), base=base)))
    out = dict(dataset=dname, task=task, config=cid, kind=kind, lo=lo, rows=rows)
    if kind == "true":                           # does the miRNA profile explain outcome variance at all? (people permuted)
        rng = np.random.default_rng(_seed("h2", dname, task))
        I = np.eye(Pz["m"])
        obs = 2 * (base[0] - base[2])
        # Freedman-Lane: residuals of the outcome given the covariates are permuted
        Q = np.column_stack([np.ones(len(c["y"]))] + ([c["C"]] if c["C"] is not None else []))
        fit = Q @ np.linalg.lstsq(Q, c["y"], rcond=None)[0]
        nul = []
        for _ in range(100):
            P2 = k16.reml_setup(Z, fit + rng.permutation(c["y"] - fit), c["C"])
            a = k16.reml_profile(P2, I)
            nul.append(2 * (a[0] - a[2]))
        out.update(h_mirna=base[1], llr_mirna=obs, p_mirna=float((1 + np.sum(np.array(nul) >= obs - 1e-12)) / 101), n=len(c["y"]), m=Pz["m"])
    p8._save(fn, out)
    return "ok"


# ======================================================================================================== R functional replication
def _job_effects(args):
    """Effect of every miRNA (z of the partial correlation given covariates) and the co-expression matrix."""
    dname, task = args
    fn = _out("effects", dname, task)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    Lr = c["L"]
    z = k16.partial_z(Lr, c["y"], c["C"])
    R = np.corrcoef(stats.rankdata(Lr, axis=0).T)
    p8._save(fn, dict(dataset=dname, task=task, n=len(c["y"]), keys=c["keys"], kidx=c["kidx"], z=z, coexpression=np.nan_to_num(R).astype(np.float32)))
    return "ok"


def pair_inputs(d1, t1, d2, t2):
    a, b = pd.read_pickle(_out("effects", d1, t1)), pd.read_pickle(_out("effects", d2, t2))
    pos = {k: i for i, k in enumerate(b["keys"])}
    i1 = np.array([i for i, k in enumerate(a["keys"]) if k in pos and np.isfinite(a["z"][i]) and np.isfinite(b["z"][pos[k]])], int)
    if len(i1) < 40:
        return None
    i2 = np.array([pos[a["keys"][i]] for i in i1])
    C1, C2 = a["coexpression"][np.ix_(i1, i1)], b["coexpression"][np.ix_(i2, i2)]
    keys = [a["keys"][i] for i in i1]
    excl = k16.related_mask(keys) | (np.maximum(np.abs(C1), np.abs(C2)) > 0.5)
    return dict(z1=a["z"][i1], z2=b["z"][i2], keys=keys, kidx=np.asarray(a["kidx"])[i1], C=0.5 * (C1 + C2), exclude=excl, n1=a["n"], n2=b["n"])


def _job_rep(args):
    pid, cid, kind, lo, hi = args
    fn = _out("rep", pid, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    q = _R["pairs"][pid]
    I = pair_inputs(q["d1"], q["t1"], q["d2"], q["t2"])
    out = dict(pair=pid, config=cid, kind=kind, lo=lo)
    if I is None:
        p8._save(fn, dict(out, func=np.full(hi - lo, np.nan), part=np.full(hi - lo, np.nan)))
        return "none"
    c = dict(kidx=I["kidx"], context=_R["D"][q["d1"]]["context"])
    fu, pa = [], []
    for b in range(lo, hi):
        Wm, ok = map_weights(c, cid, kind, b)
        r = (np.nan, np.nan) if Wm is None or ok.sum() < 5 else k16.functional_replication(I["z1"], I["z2"], k16.target_similarity(Wm[:, ok]), I["exclude"], I["C"])
        fu.append(r[0])
        pa.append(r[1])
    out.update(func=np.array(fu, float), part=np.array(pa, float))
    if kind == "true":
        z1, z2 = I["z1"], I["z2"]
        h1, h2 = np.abs(z1) > 1.96, np.abs(z2) > 1.96
        out.update(n1=I["n1"], n2=I["n2"], mirnas=len(z1), same_mirna_r=float(stats.spearmanr(z1, z2)[0]),
                   same_mirna_sign_agreement=float(np.mean(np.sign(z1) == np.sign(z2))), hits_1=int(h1.sum()), hits_2=int(h2.sum()),
                   hits_both=int((h1 & h2).sum()), hits_both_expected=float(h1.mean() * h2.mean() * len(z1)),
                   hits_both_opposite=int((h1 & h2 & (np.sign(z1) != np.sign(z2))).sum()), pairs_excluded_share=float(I["exclude"].mean()))
    p8._save(fn, out)
    return "ok"


# ======================================================================================================== T portability
def _rint(M):
    """Rank-based inverse normal transform of every column within a cohort (no outcome used)."""
    r = stats.rankdata(M, axis=0)
    return stats.norm.ppf((r - 0.375) / (len(M) + 0.25))


def port_pair(s, tg, cid, kind, b):
    """Representations of a source and a target cohort on the miRNAs they share; every column rank-normalised within its cohort."""
    pos = {k: i for i, k in enumerate(tg["keys"])}
    i1 = np.array([i for i, k in enumerate(s["keys"]) if k in pos], int)
    if len(i1) < 40:
        return {}
    i2 = np.array([pos[s["keys"][i]] for i in i1], int)
    ck = ("rint", s["name"], s["task"], tg["name"], tg["task"])
    cache = _R.setdefault("port_cache", {})
    if ck not in cache:
        if len(cache) > 24:
            cache.clear()
        cache[ck] = (_rint(s["L"][:, i1]), _rint(tg["L"][:, i2]))
    Z1, Z2 = cache[ck]
    Z1, Z2 = k16.apply_z(Z1, k16.fit_z(Z1)), k16.apply_z(Z2, k16.fit_z(Z2))
    if kind == "miRNAs":
        return {"miRNAs": (Z1, Z2)}
    Wm, ok = map_weights(s, cid, kind, b, kidx=s["kidx"][i1])
    if Wm is None or ok.sum() < 5:
        return {}
    out = {DC: k16.corrected_scores(Z1, Z2, k16.target_profile(Wm[:, ok]))}
    if _cfg(cid)[3] == "SUM":
        A, B = s["X"][:, i1] @ Wm[:, ok], tg["X"][:, i2] @ Wm[:, ok]
        g = (A.std(0) > 0) & (B.std(0) > 0)
        if g.sum() >= 5:
            A, B = _rint(A[:, g]), _rint(B[:, g])
            out["pathways"] = (k16.apply_z(A, k16.fit_z(A)), k16.apply_z(B, k16.fit_z(B)))
    return out


def _job_port(args):
    """Models trained in every source cohort (all people) and applied unchanged in the target cohort; several sources are averaged."""
    pid, cid, kind, lo, hi = args
    fn = _out("port", pid, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    q = _R["ports"][pid]
    tg = ctx_plain(q["target"], q["target_task"])
    src = [ctx_plain(s, t) for s, t in q["sources"]]
    y = tg["y"]
    fts = ("miRNAs",) if kind == "miRNAs" else ("pathways", DC)
    M = {ft: np.full(hi - lo, np.nan) for ft in fts}
    keepS = {}
    for j, b in enumerate(range(lo, hi)):
        ps = {ft: [] for ft in fts}
        for s in src:
            for ft, (A, B) in port_pair(s, tg, cid, kind, b).items():
                p, _ = k16.ridge_blocks([A], [B], s["y"])
                ps[ft].append((p - p.mean()) / (p.std() if p.std() > 0 else 1))
        for ft in fts:
            if ps[ft]:
                s_ = np.mean(ps[ft], axis=0)
                M[ft][j] = k16.metric_cols(y, s_, tg["kind"])
                if kind in ("true", "miRNAs"):
                    keepS[ft] = s_
    out = dict(port=pid, config=cid, kind=kind, lo=lo, zero=M)
    if keepS:
        out.update(y=y, n_target=len(y), n_sources=len(src), inf={ft: k16.influence(y, v, tg["kind"])[:, 0] for ft, v in keepS.items()}, few={})
        # adaptation with a few target people: source score plus the target's own features (block weight by leave-one-out error)
        E = None
        if kind == "true":
            Wm, ok = map_weights(tg, cid)
            E = k16.target_profile(Wm[:, ok]) if Wm is not None and ok.sum() >= 5 else None
        ft = "miRNAs" if kind == "miRNAs" else DC
        spl = few_splits(tg, (10, 20, 50)) if ft in keepS and (E is not None or kind == "miRNAs") else []
        ad = {k: np.full(len(spl), np.nan) for k in ("adapted", "target only", "source only")}
        for i, (n, r, tr, te) in enumerate(spl):
            z = k16.fit_z(tg["L"][tr])
            a, t_ = k16.apply_z(tg["L"][tr], z), k16.apply_z(tg["L"][te], z)
            if E is not None:
                a, t_ = k16.corrected_scores(a, t_, E)
            ss = keepS[ft][:, None]
            p, _ = k16.ridge_blocks([a, ss[tr] - ss[tr].mean()], [t_, ss[te] - ss[tr].mean()], y[tr], [(1.0, 0.0), (1.0, 1.0), (1.0, 10.0), (0.01, 1.0)])
            ad["adapted"][i] = k16.metric_cols(y[te], p, tg["kind"])
            ad["target only"][i] = k16.metric_cols(y[te], k16.ridge_blocks([a], [t_], y[tr])[0], tg["kind"])
            ad["source only"][i] = k16.metric_cols(y[te], keepS[ft][te], tg["kind"])
        if len(spl):
            out["few"][ft] = pd.DataFrame(dict(n=[s[0] for s in spl], **ad)).groupby("n").mean().reset_index()
    p8._save(fn, out)
    return "ok"


def ctx_plain(dname, task):
    """ctx() keeps only three datasets; a pooled source needs all of them at once."""
    c = ctx(dname, task)
    return dict(c)


# ======================================================================================================== B batches and hospitals
def clean_batch(v, lo=4, hi=80):
    """Usable batch label (between lo and hi groups of at least 3 people) from a raw label; tries the leading number of labels
    such as '12C' when the full label is almost unique."""
    v = pd.Series(v).astype(str).where(pd.Series(v).notna(), None)
    for f in (lambda x: x, lambda x: x.str.extract(r"^(\d+)")[0], lambda x: x.str.extract(r"([A-Za-z]+)$")[0]):
        u = f(v)
        vc = u.value_counts()
        good = vc[vc >= 3]
        if lo <= len(good) <= hi and good.sum() >= 0.8 * u.notna().sum() and u.notna().mean() > 0.7:
            return u.where(u.isin(good.index)).values
    return None


def group_kfold(y, kind, groups, k, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    lab = y.astype(int) if kind == "binary" else k16.strata_of(y, 5)
    f = np.full(len(y), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), lab, groups)):
        f[te] = i
    return f


def within_fold_metric(y, p, f, kind):
    """Per-fold metrics averaged with the number of comparable pairs as weight (offsets between folds do not matter).
    -> (mean, variance of the fold values, number of folds)"""
    v, w = [], []
    for k in np.unique(f):
        m = (f == k) & np.isfinite(p)
        q = float((y[m] == 1).sum() * (y[m] == 0).sum()) if kind == "binary" else float(m.sum() * (m.sum() >= 10))
        if q > 0:
            v.append(k16.metric_cols(y[m], p[m], kind))
            w.append(q)
    if not v:
        return np.nan, np.nan, 0
    v, w = np.array(v), np.array(w) / np.sum(w)
    mu = float(w @ v)
    return mu, float(w @ (v - mu) ** 2) * len(v) / max(len(v) - 1, 1), len(v)


def _job_batch(args):
    dname, task, cid = args
    fn = _out("batch", dname, task, cid)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    raw = _R["batches"].get(dname)
    out = dict(dataset=dname, task=task, config=cid, rows=[], status="no batch variable")
    if raw is None:
        p8._save(fn, out)
        return "none"
    bt = clean_batch(np.asarray(raw, object)[c["rows"]], lo=5)
    if bt is None:
        p8._save(fn, out)
        return "none"
    keep = pd.notna(bt)
    y, kind = c["y"][keep], c["kind"]
    sub = dict(c, X=c["X"][keep], L=c["L"][keep], y=y, C=c["C"][keep] if c["C"] is not None else None, groups=c["groups"][keep])
    bt = bt[keep].astype(str)
    # a person measured in two batches ties these batches together
    link = pd.DataFrame(dict(b=bt, g=sub["groups"]))
    root = {b: b for b in set(bt)}

    def find(x):
        while root[x] != x:
            x = root[x]
        return x
    for _, h in link.groupby("g"):
        u = h.b.unique()
        for v in u[1:]:
            root[find(v)] = find(u[0])
    bt = np.array([find(b) for b in bt])
    nb = len(set(bt))
    if nb < 5 or len(y) < 60 or (kind == "binary" and min((y == 1).sum(), (y == 0).sum()) < 20):
        p8._save(fn, dict(out, status=f"{nb} independent batches, {len(y)} samples: too few"))
        return "none"
    tech = _R["tech"].get(dname)
    Tq = None
    if tech is not None:
        V = np.asarray(tech, float)[c["rows"]][keep]
        V = np.where(np.isfinite(V), V, np.nanmedian(np.where(np.isfinite(V), V, np.nan), axis=0))
        V = np.nan_to_num(V)
        Tq = V[:, V.std(0) > 0] if V.shape[1] else None
        Tq = Tq if Tq is not None and Tq.shape[1] else None
    D = pd.get_dummies(pd.Series(bt)).values.astype(float)
    Lb = sub["L"] - D @ (np.linalg.pinv(D) @ sub["L"])          # miRNAs centred within batch (outcome not used)
    Wm, ok = map_weights(sub, cid)
    sc = scores_from(sub, cid, Wm, ok)
    E = k16.target_profile(Wm[:, ok]) if sc is not None else None
    rows = []
    for s in range(5):
        for design, g in (("random people", sub["groups"]), ("whole batches held out", bt)):
            f = group_kfold(y, kind, g, 5, _seed("batch", dname, s))
            P = {}
            for k in range(5):
                tr, te = f != k, f == k
                if not te.any() or (kind == "binary" and len(np.unique(y[tr])) < 2):
                    continue
                z = k16.fit_z(sub["L"][tr])
                a, b = k16.apply_z(sub["L"][tr], z), k16.apply_z(sub["L"][te], z)
                zb = k16.fit_z(Lb[tr])
                R = {"miRNAs": k16.ridge_blocks([a], [b], y[tr])[0],
                     "miRNAs, centred within batch": k16.ridge_blocks([k16.apply_z(Lb[tr], zb)], [k16.apply_z(Lb[te], zb)], y[tr])[0]}
                if sc is not None:
                    p, q = fold_features(sub, sc, tr, te)
                    R["pathways"] = k16.ridge_blocks([p], [q], y[tr])[0]
                    dp, dq = corrected_block(E, a, b)
                    R[DC] = k16.ridge_blocks([dp], [dq], y[tr])[0]
                    R[f"adaptive {DC}"] = k16.ridge_blocks([a, dp], [b, dq], y[tr], W_AD)[0]
                if sub["C"] is not None:
                    cl = p7.zclin(sub["C"][tr], sub["C"][te])
                    R["clinical"] = k16.ridge_blocks([cl[0]], [cl[1]], y[tr])[0]
                    if sc is not None:
                        R["pathways + clinical"] = k16.ridge_blocks([p, cl[0]], [q, cl[1]], y[tr], W_CL)[0]
                if Tq is not None:
                    tq = p7.zclin(Tq[tr], Tq[te])
                    R["technical variables only"] = k16.ridge_blocks([tq[0]], [tq[1]], y[tr])[0]
                if design == "random people":
                    R["batch identity only"] = k16.ridge_blocks([D[tr] - D[tr].mean(0)], [D[te] - D[tr].mean(0)], y[tr])[0]
                for r, v in R.items():
                    P.setdefault(r, np.full(len(y), np.nan))[te] = v
            for r, v in P.items():
                mu, var, nf = within_fold_metric(y, v, f, kind)
                rows.append(dict(design=design, seed=s, features=r, metric=mu, fold_variance=var, folds=nf))
    p8._save(fn, dict(out, status="ok", rows=rows, n=len(y), batches=nb, kind=kind))
    return "ok"


# ======================================================================================================== I integrity, adjustment
def cross_match(A, B, seed, k=5, pa=40, pb=30):
    """Do two layers of the same people belong together? B is predicted from A in other people; every test person's prediction is
    compared with every test person's measured profile. A, B: people x features (same order)."""
    rng = np.random.default_rng(seed)
    n = len(A)
    f = rng.permutation(np.arange(n) % k)
    same, other, rank = [], [], np.full(n, np.nan)
    for q in range(k):
        tr, te = f != q, f == q
        za, zb = k16.fit_z(A[tr]), k16.fit_z(B[tr])
        a, at, b, bt = k16.apply_z(A[tr], za), k16.apply_z(A[te], za), k16.apply_z(B[tr], zb), k16.apply_z(B[te], zb)
        U, s, Vt = np.linalg.svd(a, full_matrices=False)
        r = min(pa, len(s), tr.sum() // 4)
        Fa, Ft = U[:, :r] * np.sqrt(tr.sum()), at @ Vt[:r].T / s[:r] * np.sqrt(tr.sum())
        Ub, sb, Vb = np.linalg.svd(b, full_matrices=False)
        m = min(pb, len(sb), tr.sum() // 4)
        Y, Yt = b @ Vb[:m].T, bt @ Vb[:m].T
        sd = Y.std(0)
        P = np.column_stack([k16.ridge_blocks([Fa], [Ft], Y[:, j] / sd[j])[0] for j in range(m)])
        P = (P - P.mean(0)) * np.sqrt(np.clip(P.var(0), 0, None))[None, :]      # components that can be predicted count more
        Yt = Yt / sd
        C = np.corrcoef(P, Yt)[:te.sum(), te.sum():]
        d = np.diag(C)
        same += list(d)
        off = ~np.eye(len(C), dtype=bool)
        other += list(C[off])
        rank[te] = [(C[i] < C[i, i]).sum() / max(len(C) - 1, 1) for i in range(len(C))]
    v = np.r_[same, other]
    return float(k16.auc_cols(np.r_[np.ones(len(same)), np.zeros(len(other))], v)), rank


def _job_identity(args):
    a, b = args
    fn = _out("identity", a, b)
    if os.path.exists(fn):
        return "done"
    L1, L2 = _R["layers"].get(a), _R["layers"].get(b)
    if L1 is None or L2 is None:
        p8._save(fn, dict(a=a, b=b, status="layer missing"))
        return "none"
    com = [i for i in L1.index if i in L2.index]
    if len(com) < 60:
        p8._save(fn, dict(a=a, b=b, status=f"{len(com)} shared people: too few"))
        return "none"
    A, B = L1.loc[com].values.astype(float), L2.loc[com].values.astype(float)
    A, B = A[:, A.std(0) > 0], B[:, B.std(0) > 0]
    auc, rank = cross_match(A, B, SEED)
    rng = np.random.default_rng(SEED + 1)
    nul = []
    for i in range(50):
        nul.append(cross_match(A, B[rng.permutation(len(B))], SEED)[0])
    p8._save(fn, dict(a=a, b=b, status="ok", people=len(com), auc=auc, null_mean=float(np.mean(nul)), p=float((1 + np.sum(np.array(nul) >= auc)) / 51),
                      median_rank=float(np.median(rank)), share_below_median=float(np.mean(rank < 0.5)), ids=com, rank=rank))
    return "ok"


def _job_adjust(args):
    """Clinical + cell composition (mRNA markers) + technical variables, with and without miRNAs / pathway scores."""
    dname, task, cid = args
    fn = _out("adjust", dname, task, cid)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    cell, tech = _R["cells"].get(dname), _R["tech"].get(dname)
    parts, names = [], []
    keep = np.ones(len(c["y"]), bool)
    if c["C"] is not None:
        parts.append(c["C"])
        names.append("clinical")
    if cell is not None:
        V = np.asarray(cell, float)[c["rows"]]
        keep &= np.isfinite(V).all(1)
        parts.append(V)
        names.append("cell composition")
    if tech is not None:
        V = np.asarray(tech, float)[c["rows"]]
        med = np.nanmedian(np.where(np.isfinite(V), V, np.nan), axis=0)
        V = np.nan_to_num(np.where(np.isfinite(V), V, med))
        V = V[:, V.std(0) > 0]
        if V.shape[1]:
            parts.append(V)
            names.append("technical")
    out = dict(dataset=dname, task=task, config=cid, rows=[], status="no cell-composition or technical variables")
    if names in ([], ["clinical"]) or keep.sum() < 80:
        p8._save(fn, out)
        return "none"
    y = c["y"][keep]
    sub = dict(c, X=c["X"][keep], L=c["L"][keep], y=y, groups=c["groups"][keep])
    parts = [p[keep] for p in parts]
    f = m9.gfolds(y, c["kind"], sub["groups"], c["seed"])
    Wm, ok = map_weights(sub, cid)
    sc = scores_from(sub, cid, Wm, ok)
    E = k16.target_profile(Wm[:, ok]) if sc is not None else None
    sets = [("clinical", [0])] if names[0] == "clinical" else []
    sets += [(" + ".join(names), list(range(len(names))))]
    P = {}
    for k in range(10):
        tr, te = f != k, f == k
        if not te.any() or (c["kind"] == "binary" and len(np.unique(y[tr])) < 2):
            continue
        z = k16.fit_z(sub["L"][tr])
        a, b = k16.apply_z(sub["L"][tr], z), k16.apply_z(sub["L"][te], z)
        p, q = fold_features(sub, sc, tr, te) if sc is not None else (None, None)
        for nm, ix in sets:
            bl = [p7.zclin(parts[i][tr], parts[i][te]) for i in ix]
            G1 = [x[0] for x in bl]
            G2 = [x[1] for x in bl]
            one = [(1.0,) * len(ix)]
            P.setdefault((nm, "alone"), np.full(len(y), np.nan))[te] = k16.ridge_blocks(G1, G2, y[tr], one)[0]
            g = [(w,) + (v,) * len(ix) for w, v in ((1.0, 0.3), (1.0, 1.0), (1.0, 3.0), (1.0, 10.0))]
            P.setdefault((nm, "+ miRNAs"), np.full(len(y), np.nan))[te] = k16.ridge_blocks([a] + G1, [b] + G2, y[tr], g)[0]
            if p is not None:
                P.setdefault((nm, "+ pathways"), np.full(len(y), np.nan))[te] = k16.ridge_blocks([p] + G1, [q] + G2, y[tr], g)[0]
                dp, dq = corrected_block(E, a, b)
                P.setdefault((nm, f"+ {DC} pathways"), np.full(len(y), np.nan))[te] = k16.ridge_blocks([dp] + G1, [dq] + G2, y[tr], g)[0]
    okp = np.isfinite(next(iter(P.values())))
    for (nm, wh), v in P.items():
        r = dict(adjusted_for=nm, model=wh, metric=k16.metric_cols(y[okp], v[okp], c["kind"]), n=int(okp.sum()))
        if wh != "alone":
            I = k16.influence(y[okp], np.column_stack([v[okp], P[(nm, "alone")][okp]]), c["kind"])
            d = I[:, 0] - I[:, 1]
            r["gain"] = r["metric"] - k16.metric_cols(y[okp], P[(nm, "alone")][okp], c["kind"])
            r["gain_se"] = k16.influence_se(y[okp], d, c["kind"])
            r["p"] = float(2 * stats.norm.sf(abs(r["gain"]) / r["gain_se"])) if r["gain_se"] > 0 else np.nan
        out["rows"].append(r)
    p8._save(fn, dict(out, status="ok"))
    return "ok"


# ======================================================================================================== P pathways calibrated on maps
def _job_pathz(args):
    dname, task, cid, kind, lo, hi = args
    fn = _out("pathz", dname, task, cid, kind, lo)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    nP = _R["G"]["coll"][_cfg(cid)[1]].shape[0]
    Z = {ft: np.full((hi - lo, nP), np.nan, np.float32) for ft in ("pathways", DC)}
    allr = np.ones(len(c["y"]), bool)
    zl = k16.apply_z(c["L"], k16.fit_z(c["L"]))
    for j, b in enumerate(range(lo, hi)):
        Wm, ok = map_weights(c, cid, kind, b)
        sc = scores_from(c, cid, Wm, ok) if Wm is not None else None
        if sc is None:
            continue
        a, _ = fold_features(c, sc, allr, allr)
        Z["pathways"][j, sc["ok"]] = k16.partial_z(a, c["y"], c["C"])
        Z[DC][j, np.where(ok)[0]] = k16.partial_z(zl @ k16.target_profile(Wm[:, ok]), c["y"], c["C"])
    p8._save(fn, dict(dataset=dname, task=task, config=cid, kind=kind, lo=lo, n=len(c["y"]), z=Z))
    return "ok"


# ======================================================================================================== W power
POWER_H = (0.0, 0.05, 0.1, 0.2, 0.4)
POWER_SIMS = 100
POWER_MAPS = 99
POWER_SPLITS = 40


def _multi_ridge(F, Y, G):
    """Closed-form ridge for many outcomes at once; penalty per outcome by leave-one-out error."""
    F = F / np.sqrt(F.shape[1])
    G = G / np.sqrt(G.shape[1])
    ym = Y.mean(0)
    Yc = Y - ym
    n = len(F)
    pr = F.shape[1] <= n
    d, V = np.linalg.eigh(F.T @ F if pr else F @ F.T)
    d = np.clip(d, 0, None)
    U = F @ V if pr else V
    c = U.T @ Yc
    Gt = G @ V if pr else (G @ F.T) @ V
    best = np.full(Y.shape[1], np.inf)
    out = np.zeros((len(G), Y.shape[1]))
    U2 = U ** 2
    for lam in k16.LAM * n:
        g = 1.0 / (d + lam) if pr else d / (d + lam)
        r = (Yc - U @ (g[:, None] * c)) / np.clip(1 - U2 @ g - 1.0 / n, 1e-6, None)[:, None]
        e = (r ** 2).sum(0)
        b = e < best
        if b.any():
            best[b] = e[b]
            out[:, b] = (Gt @ ((1.0 / (d + lam))[:, None] * c[:, b]))
    return out + ym


def _job_power(args):
    """Outcomes simulated on the real miRNA matrix. Sources of the outcome: miRNA effects shared along
    the true targets, five true pathway scores, ten single miRNAs (no pathway structure), or three whole seed families. h: share of the liability explained. Balanced binary outcomes."""
    dname, task, kind, lo, hi = args
    fn = _out("power", dname, task, kind, lo)
    if os.path.exists(fn):
        return "done"
    c = ctx(dname, task)
    one = np.sort(pd.Series(np.arange(len(c["y"])))[~pd.Series(c["groups"]).duplicated()].values)
    rng = np.random.default_rng(_seed("power", dname))
    if len(one) > 400:
        one = np.sort(rng.choice(one, 400, replace=False))
    sub = dict(c, X=c["X"][one], L=c["L"][one], y=c["y"][one], groups=c["groups"][one], C=None)
    n = len(one)
    Wm, ok = map_weights(sub, PRIMARY)
    sc = scores_from(sub, PRIMARY, Wm, ok)
    if sc is None:
        p8._save(fn, dict(dataset=dname, status="no scores"))
        return "none"
    allr = np.ones(n, bool)
    S, _ = fold_features(sub, sc, allr, allr)
    Z = k16.apply_z(sub["L"], k16.fit_z(sub["L"]))
    E0 = k16.target_profile(Wm[:, ok])
    fam = np.array([k16.key_family(k) for k in sub["keys"]])
    big = [f for f in np.unique(fam) if (fam == f).sum() >= 2]
    conds, Y = [], []
    for s in range(int(_R.get("power_sims", POWER_SIMS))):
        for src in ("shared targets", "pathway scores", "single miRNAs", "seed families"):
            if src == "pathway scores":
                g = S[:, rng.choice(S.shape[1], min(5, S.shape[1]), replace=False)] @ rng.normal(size=min(5, S.shape[1]))
            elif src == "shared targets":              # miRNA effects drawn along the degree-corrected target profiles
                g = Z @ (E0 @ rng.normal(size=E0.shape[1]))
            elif src == "single miRNAs":
                g = Z[:, rng.choice(Z.shape[1], 10, replace=False)] @ rng.normal(size=10)
            else:
                if len(big) < 3:
                    g = np.zeros(n)
                else:
                    g = sum(Z[:, fam == f].mean(1) * rng.normal() for f in rng.choice(big, 3, replace=False))
            g = (g - g.mean()) / (g.std() if g.std() > 0 else 1)
            e = rng.normal(size=n)
            for h in POWER_H:
                if h == 0 and src != "shared targets":
                    continue
                l_ = np.sqrt(h) * g + np.sqrt(1 - h) * e
                Y.append((l_ > np.median(l_)).astype(float))
                conds.append((src if h > 0 else "nothing", h, s))
    Y = np.column_stack(Y)
    f = np.random.default_rng(_seed("pf", dname)).permutation(np.arange(n) % 10)
    r3 = np.random.default_rng(_seed("ps", dname))
    spl = [r3.permutation(n) for _ in range(POWER_SPLITS)]
    full = {ft: np.full((hi - lo, Y.shape[1]), np.nan) for ft in ("pathways", DC)}
    few = {ft: np.full((hi - lo, Y.shape[1]), np.nan) for ft in ("pathways", DC)}

    def aucs(Q, yt):
        rk = stats.rankdata(Q, axis=0)
        m1 = yt.sum(0)
        return ((rk * yt).sum(0) - m1 * (m1 + 1) / 2) / (m1 * (len(yt) - m1))
    zf = {}
    for i, tr in enumerate([f != k for k in range(10)] + [pm[:FEW_PRIMARY_N] for pm in spl]):
        te = ~tr if i < 10 else spl[i - 10][FEW_PRIMARY_N:]
        z = k16.fit_z(sub["L"][tr])
        zf[i] = (tr, te, k16.apply_z(sub["L"][tr], z), k16.apply_z(sub["L"][te], z))
    for j, b in enumerate(range(lo, hi)):
        Wb, okb = map_weights(sub, PRIMARY, kind, b)
        s_ = scores_from(sub, PRIMARY, Wb, okb)
        if s_ is None:
            continue
        E = k16.target_profile(Wb[:, okb])
        for ft in full:
            P = np.full(Y.shape, np.nan)
            acc = np.zeros(Y.shape[1])
            for i, (tr, te, zt, ze) in zf.items():
                a, t_ = fold_features(sub, s_, tr, te) if ft == "pathways" else corrected_block(E, zt, ze)
                q = _multi_ridge(a, Y[tr], t_)
                if i < 10:
                    P[te] = q
                else:
                    acc += aucs(q, Y[te])
            full[ft][j], few[ft][j] = aucs(P, Y), acc / len(spl)
    p8._save(fn, dict(dataset=dname, kind=kind, lo=lo, status="ok", conds=conds, full=full, few=few, n=n))
    return "ok"


# ======================================================================================================== study: data and jobs
AD_TASKS = ("AD_vs_CTRL", "AD_vs_NC")
RELATED = [p for p in m14.TRANSFER_GROUPS if p[0].startswith("TCGA")]
ORGAN = {"TCGA-COAD": "bowel", "TCGA-READ": "bowel", "TCGA-LUAD": "lung", "TCGA-LUSC": "lung", "TCGA-KIRC": "kidney", "TCGA-KIRP": "kidney",
         "TCGA-KICH": "kidney", "TCGA-ESCA": "upper GI", "TCGA-STAD": "upper GI", "TCGA-LGG": "brain tumour", "TCGA-GBM": "brain tumour",
         "TCGA-UCEC": "gynaecological", "TCGA-CESC": "gynaecological"}


def accession(name):
    m = re.search(r"GSE\d+", name)
    return m.group(0) if m else None


class Decisive16(m15.Paper15Steps):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs16")
        for s in ("outcome", "anatomy", "base", "learner", "few", "fewbase", "conv", "effects", "rep", "port", "batch", "identity", "adjust",
                  "pathz", "power"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.mapdir = os.path.join(self.PRIV, "maps16")
        os.makedirs(self.mapdir, exist_ok=True)
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}
        self.scale = float(cfg.get("decisive_scale", 1.0))         # < 1 only in the synthetic end-to-end test

    # ------------------------------------------------------------------------------------------------ process pool
    def pool(self, fname, jobs, label, budget_h=None):
        """Bounded fork pool. A worker that dies (memory) does not hang the run: the pool is rebuilt with half the workers and the
        unfinished jobs are submitted again; finished jobs are recognised by their files."""
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        from multiprocessing import get_context
        if fname == "_job_engage":                # ENGAGEMENT and DATA weights are not used by any configuration of this study
            return []
        nw = int(self.cfg.get("workers", max(1, (os.cpu_count() or 2) - 4)))
        t0, todo, out, errs = time.time(), list(jobs), [], 0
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
                            pend[ex.submit(_run, fname, j)] = j
                        except BrokenProcessPool:
                            broken = True
                            left.append(j)
                    if not pend:
                        break
                    done, _ = wait(list(pend), return_when=FIRST_COMPLETED, timeout=60)
                    for f in done:
                        j = pend.pop(f)
                        try:
                            v = f.result()
                            out.append(v)
                            if isinstance(v, str) and v.startswith("ERROR"):
                                errs += 1
                                if errs <= 20:
                                    self.log(f"  {v[:700]}")
                            if len(out) % 500 == 0:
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
        self.summary.setdefault("jobs", {})[label] = dict(jobs=len(jobs), finished=len(out), errors=errs, minutes=round((time.time() - t0) / 60, 1))
        self.log(f"{label}: {len(out)} of {len(jobs)} jobs in {(time.time() - t0) / 60:.1f} min, {errs} errors"
                 + (" (time budget reached; submit the same sbatch again to continue)" if len(out) < len(jobs) else ""))
        return out

    def _pool(self, fn, jobs, label, budget_h=None):
        name = fn.args[0] if isinstance(fn, functools.partial) and fn.args else getattr(fn, "__name__", "")
        return self.pool(name, jobs, label, budget_h)

    # ------------------------------------------------------------------------------------------------ data
    def _load_omics(self):
        self.log("  proteomics / metabolomics are analysed in run 15; not loaded here")

    def _add_evidence_targets(self):
        return None

    def load(self):
        super().load()
        for x in self.raw:                        # tumour mRNA and protein are not used here
            x["mrna"] = x["rppa"] = None

    def prepare(self):
        cfg, log = self.cfg, self.log
        ref = self.T_safe_name()
        have = [T for T in ("consensus_mtb_tarbase", "tarbase_all", ref) if T in self.eng.src and len(self.eng.src[T])]
        cfg["pan_targets"] = list(dict.fromkeys(have))
        keys_all = sorted(set().union(*[set(x["X"].columns) for x in self.raw]))
        layers = self._layers()
        super().prepare()
        G = self.G
        ts = self.eng.src.get("targetscan")
        if ts is not None and len(ts):
            A = (p6.target_matrix(ts[["mkey", "gene"]], self.canon, G["GI"], keys_all) > 0).astype(np.float32)
            if (A > 0).sum() >= 1000:
                deg = (A > 0).sum(1).astype(np.float32)
                G["A"]["targetscan"] = A
                G["A"]["targetscan@dil1"] = A / np.where(deg > 0, deg, 1)[:, None]
        # configurations of this study
        cfgs, used = {}, []
        for cid, desc, (T, coll, W, M), nmaps in CONFIGS:
            T = T.replace("REFERENCE", ref)
            if T.startswith("consensus") and T not in G["A"]:
                T = T.replace("consensus_mtb_tarbase", "tarbase_all")
            ok = T in G["A"] and coll in G["coll"] and any(W in w for w in G["wctx"].values())
            if ok:
                cfgs[cid] = (T, coll, W, M)
            used.append(dict(id=cid, description=desc, configuration="|".join((T, coll, W, M)), available=ok,
                             **{f"maps_{k}": max(10, int(v * self.scale)) for k, v in nmaps.items()}))
            if not ok:
                log(f"  configuration {cid} ({T}|{coll}|{W}|{M}) not available: skipped")
        if PRIMARY not in cfgs:
            raise RuntimeError(f"the primary configuration {CONFIGS[0][2]} cannot be built (targets {list(G['A'])}; gene groups {list(G['coll'])})")
        self.nmaps = {cid: {k: max(10, int(v * self.scale)) for k, v in n.items()} for cid, _, _, n in CONFIGS if cid in cfgs}
        self.tsv(pd.DataFrame(used), "A1_configurations.tsv")
        self.cfgs = cfgs
        bases = sorted(set(c[0].split("@")[0] for c in cfgs.values()))
        csr = {b: sp.csr_matrix(G["A"][b]) for b in bases}
        for b in bases:
            csr[b].sort_indices()
        degb = {b: m12.degree_bins(G["A"][b]) for b in bases}
        fam = np.array([k16.key_family(k) for k in keys_all])
        G["A"] = {T: a for T, a in G["A"].items() if T in {c[0] for c in cfgs.values()} | set(bases)}
        D = {n: d for n, d in self.D.items() if d["role"] in ("main", "external")}
        for d in D.values():
            d.pop("mrna", None)
        self.D = D
        self._technical(layers)
        _R.update(D=D, G=G, dir=self.J, mapdir=self.mapdir, cfg16=cfgs, csr=csr, degbins16=degb, key_fam=fam, keys_all=keys_all, layers=layers,
                  batches=self.batches, tech=self.tech, cells=self.cells, pairs={}, ports={}, atask={})
        rows = []
        for b in bases:
            a = csr[b]
            dg = np.diff(a.indptr)
            rows.append(dict(target_model=b, pairs=int(a.nnz), mirnas_with_targets=int((dg > 0).sum()), median_targets=float(np.median(dg[dg > 0])),
                             seed_families=len(set(fam[dg > 0])), families_with_several_members=int((pd.Series(fam[dg > 0]).value_counts() > 1).sum())))
        self.tsv(pd.DataFrame(rows), "A2_target_maps.tsv")
        gc.collect()

    def _layers(self):
        """Person-level layers for the identity check (kept in memory only)."""
        out = {}
        for x in self.raw:
            nm = {"AD-brain-ROSMAP_NS": "NanoString", "AD-brain-ROSMAP_SEQ_all": "small RNA-seq"}.get(x["name"])
            if nm:
                L = np.log2(x["X"].astype(float).clip(lower=0) + 1)
                L.index = np.asarray(x["indiv"]).astype(str)
                out[nm] = L[~L.index.duplicated()]
        if self._L is not None:
            M = self._L
            v = M.var(0).sort_values(ascending=False)
            out["bulk mRNA"] = M[v.index[:5000]][~M.index.duplicated()]
        return out

    def _technical(self, layers):
        """Batch labels, numeric technical variables and mRNA-based cell composition, aligned with the rows of every dataset."""
        self.batches, self.tech, self.cells = {}, {}, {}
        info = []
        for nm, d in self.D.items():
            ids = pd.Index(np.asarray(d["groups"]).astype(str))
            P = d["P"]
            T, B, src = None, None, ""
            try:
                if nm.startswith("TCGA-"):
                    B, src = np.asarray([str(i)[5:7] for i in P.index], object), "tissue source site (hospital)"
                elif nm == DISCOVERY:
                    mt = (self.ns_info or {}).get("meta")
                    if mt and os.path.exists(mt):
                        t = pd.read_csv(mt, dtype={"individualID": str}).drop_duplicates("individualID").set_index("individualID").reindex(ids)
                        B, src = t["batch"].values if "batch" in t else None, "nCounter cartridge"
                        num = [c for c in ("detected_fraction", "mean_correlation", "pos_factor", "content_factor", "linearity_r2") if c in t]
                        T = t[num].apply(pd.to_numeric, errors="coerce").values if num else None
                    if B is None and "batch" in P:
                        B, src = P["batch"].astype(str).values, "batch"
                elif "ROSMAP_SEQ" in nm:
                    q = self.qc.get("seq_technical")
                    if q is not None and len(q):
                        t = q[~q.index.duplicated()].reindex(ids)
                        for c in [c for c in t.columns if c.startswith("batch")]:
                            if clean_batch(t[c].values) is not None:
                                B, src = t[c].values, f"library batch ({c})"
                                break
                        num = [c for c in t.columns if not c.startswith("batch")]
                        T = t[num].apply(pd.to_numeric, errors="coerce").values if num else None
                elif "batch" in P:
                    B, src = P["batch"].astype(str).values, "batch"
                if "ROSMAP" in nm and "pmi" in P:
                    v = pd.to_numeric(P["pmi"], errors="coerce").values[:, None]
                    T = v if T is None else np.column_stack([T, v])
            except Exception as e:  # noqa: BLE001
                self.log(f"  technical variables of {nm} not read: {e}")
            if T is not None:
                T = np.asarray(T, float)
                T = T[:, np.isfinite(T).mean(0) > 0.7]
                T = T if T.shape[1] else None
            C = None
            if "ROSMAP" in nm and self._L is not None:
                L = self._L[~self._L.index.duplicated()].reindex(ids)
                cols = []
                for g in CELL_MARKERS.values():
                    gg = [x for x in g.split() if x in L.columns]
                    if len(gg) >= 2:
                        q = L[gg]
                        cols.append(((q - q.mean()) / q.std().replace(0, np.nan)).mean(1).values)
                C = np.column_stack(cols) if cols and np.isfinite(cols[0]).sum() >= 80 else None
            self.batches[nm], self.tech[nm], self.cells[nm] = B, T, C
            cb = clean_batch(B) if B is not None else None
            info.append(dict(dataset=nm, batch_variable=src if B is not None else "none", raw_batch_levels=int(pd.Series(B).nunique()) if B is not None else 0,
                             usable_batches=int(pd.Series(cb).nunique()) if cb is not None else 0, numeric_technical_variables=0 if T is None else T.shape[1],
                             people_with_cell_composition=0 if C is None else int(np.isfinite(C).all(1).sum())))
        self.tsv(pd.DataFrame(info), "A3_batches_and_technical_variables.tsv")

    def outcomes(self):
        super().outcomes()
        _R["atask"] = dict(self.atask)
        self.main = [n for n in self._names("main") if n in self.atask]
        rows = []
        for n in self.main + self._names("external"):
            d = self.D[n]
            tn = self.atask.get(n) or m15._disease_task(d)
            t = m12._task(d, tn)
            y = t["tiers"][0][3]
            rows.append(dict(dataset=n, role=d["role"], family=d["family"], tissue=d["tissue"], outcome=tn, kind=t["kind"], n=len(y),
                             cases=int((y == 1).sum()) if t["kind"] == "binary" else np.nan, mirnas=len(d["keys"]),
                             cluster=self.cluster(n, tn), confirmatory_for_P1=self.confirmatory(n), clinical=", ".join(t["clin_names"])))
        self.tsv(pd.DataFrame(rows), "A0_datasets.tsv")
        if not self.main:
            raise RuntimeError("no main dataset has an analysis outcome")
        self._pairs()

    def cluster(self, name, task):
        """Datasets that share people form one cluster (the 13 serum cancers share their non-cancer controls)."""
        return "GSE211692 shared controls" if name.startswith("serum-") and task == "cancer_vs_noncancer" else name

    def confirmatory(self, name):
        return self.D[name]["role"] == "main" and name != DISCOVERY

    def _size_ok(self, name, task):
        t = m12._task(self.D[name], task)
        if t is None:
            return False
        y = t["tiers"][0][3]
        return min((y == 1).sum(), (y == 0).sum()) >= 10 and len(y) >= 30 if t["kind"] == "binary" else len(y) >= 40

    def _pairs(self):
        """Independent cohorts of one disease (functional replication, portability) and pooled sources (portability)."""
        has = lambda n, t: n in self.D and m12._task(self.D[n], t) is not None  # noqa: E731
        P = []

        def add(d1, t1, d2, t2, group, typ):
            if accession(d1) and accession(d1) == accession(d2):
                return                            # the same study: people may overlap
            P.append(dict(d1=d1, t1=t1, d2=d2, t2=t2, group=group, type=typ, large_enough=self._size_ok(d1, t1) and self._size_ok(d2, t2),
                          discovery=DISCOVERY in (d1, d2)))
        ad = [(n, t) for n in self.D for t in AD_TASKS if has(n, t)]
        for i, (a, ta) in enumerate(ad):
            for b, tb in ad[i + 1:]:
                ti = sorted({self.D[a]["tissue"], self.D[b]["tissue"]})
                add(a, ta, b, tb, "AD", "–".join(ti) if len(ti) == 2 else f"{ti[0]}–{ti[0]}")
        for a, b in RELATED:
            for t in ("tumour_vs_normal", "late_stage"):
                if has(a, t) and has(b, t):
                    add(a, t, b, t, ORGAN.get(a, a), "related tumours")
        for s in [n for n in self.D if n.startswith("serum-") and accession(n) is None]:
            for c in self.D[s]["context"].split("+"):
                a = f"TCGA-{c}"
                for ta, tb in (("tumour_vs_normal", "cancer_vs_noncancer"), ("late_stage", "late_stage")):
                    if has(a, ta) and has(s, tb):
                        add(a, ta, s, tb, ORGAN.get(a, a), "tumour–serum")
        self.pairs = {f"{q['d1']}~{q['t1']}~{q['d2']}~{q['t2']}": q for q in P}
        ports = {}
        for pid, q in self.pairs.items():
            for (s, st_), (t, tt) in (((q["d1"], q["t1"]), (q["d2"], q["t2"])), ((q["d2"], q["t2"]), (q["d1"], q["t1"]))):
                if self._size_ok(s, st_) and self._size_ok(t, tt):
                    ports[f"{s}~{st_}>{t}~{tt}"] = dict(sources=[(s, st_)], target=t, target_task=tt, group=q["group"], type=q["type"],
                                                       discovery=q["discovery"], pooled=False)
        for pre, task in (("TCGA-", "late_stage"), ("TCGA-", "OS_5y"), ("serum-", "late_stage")):
            m = [n for n in self.D if n.startswith(pre) and has(n, task) and self._size_ok(n, task)]
            if len(m) >= 4:
                for t in m:
                    ports[f"pooled {pre}{task}>{t}"] = dict(sources=[(s, task) for s in m if s != t], target=t, target_task=task, group=ORGAN.get(t, t),
                                                            type=f"all other {'tumours' if pre == 'TCGA-' else 'serum cancers'}, {task}", discovery=False, pooled=True)
        self.ports = ports
        _R.update(pairs=self.pairs, ports=self.ports)
        self.tsv(pd.DataFrame([dict(pair=k, **q) for k, q in self.pairs.items()]), "A4_cohort_pairs.tsv")
        self.log(f"cohort pairs: {len(self.pairs)} ({sum(q['large_enough'] for q in self.pairs.values())} large enough); portability designs: {len(ports)}")

    # ------------------------------------------------------------------------------------------------ jobs
    def _chunks(self, n, size):
        return [(lo, min(lo + size, n)) for lo in range(0, n, size)]

    def maps(self):
        need = {}
        for cid, c in self.cfgs.items():
            b = c[0].split("@")[0]
            need[b] = max(need.get(b, 0), self.nmaps[cid]["rewired"], int(CONV_MAPS.get(cid, 0) * self.scale), int(FEW_MAPS * self.scale) if cid in FEW_CONFIGS else 0,
                          int(PORT_MAPS.get(cid, 0) * self.scale), (POWER_MAPS if self.scale >= 1 else 19) if cid == PRIMARY else 0)
        jobs = [(b, lo, hi) for b, n in need.items() for lo, hi in self._chunks(n, 5)]
        self.pool("_job_maps", jobs, f"degree-preserving rewired target maps ({', '.join(f'{b}: {n}' for b, n in need.items())})")
        rows = []
        for b, n in need.items():
            A = _R["csr"][b]
            for i in range(min(5, n)):
                M = get_map(b, "rewired", i)
                rows.append(dict(target_model=b, map=i, pairs=int(M.nnz), same_targets_per_mirna=bool(np.array_equal(np.diff(M.indptr), np.diff(A.indptr))),
                                 same_mirnas_per_gene=bool(np.array_equal(np.asarray((M > 0).sum(0)), np.asarray((A > 0).sum(0)))),
                                 share_of_true_pairs_kept=float((A > 0).multiply(M > 0).nnz / A.nnz)))
            miss = [i for i in range(n) if not os.path.exists(map_file(b, i))]
            if miss:
                raise RuntimeError(f"{len(miss)} rewired maps of {b} are missing")
        chk = pd.DataFrame(rows)
        self.tsv(chk, "A5_rewired_map_check.tsv")
        if not (chk.same_targets_per_mirna.all() and chk.same_mirnas_per_gene.all()):
            raise RuntimeError("rewired maps do not keep the number of targets")
        # the scores of the true map must equal those of run 15
        nm = min(self.main, key=lambda n: self.D[n]["n"])
        c = ctx(nm)
        Wm, ok = map_weights(c, PRIMARY)
        S = scores_from(c, PRIMARY, Wm, ok)["S"]
        m14._ctx(nm)
        S15, _, _ = m15.scores15(self.D[nm], self.cfgs[PRIMARY])
        a, b = np.sort(np.abs(S).sum(0)), np.sort(np.abs(np.asarray(S15)[c["rows"]]).sum(0))
        b = b[b > 0]
        same = len(a) == len(b) and np.allclose(a, b, rtol=1e-3)
        self.summary["scores_equal_run_15"] = bool(same)
        self.log(f"scores of the true map equal run 15's ({nm}, {S.shape[1]} pathways): {same}")

    def _order_tasks(self, names):
        return [(n, self.atask[n]) for n in names]

    def anatomy_primary(self):
        pr = self._order_tasks(self.main)
        jobs = [(n, t, PRIMARY, "true", 0, 1) for n, t in pr]
        for kind in ("rewired", "family", "mirna", "groups", "columns"):
            jobs += [(n, t, PRIMARY, kind, lo, hi) for lo, hi in self._chunks(self.nmaps[PRIMARY][kind], 25) for n, t in pr]
        self.pool("_job_base", pr, "A: knowledge-free models", 6)
        self.pool("_job_anatomy", jobs, "A: primary configuration, true and alternative maps", 10)

    def _few_tasks(self):
        out = [(n, self.atask[n]) for n in self.main]
        for n in self.main:                       # disease contrasts that are saturated in the full cohort are informative with few people
            t = m15._disease_task(self.D[n])
            if t != self.atask[n]:
                out.append((n, t))
        return out

    def few_shot(self):
        ft = self._few_tasks()
        nm = max(10, int(FEW_MAPS * self.scale))
        self.pool("_job_fewbase", ft, "F: few-shot, knowledge-free and adaptive models", 10)
        for cid in [c for c in FEW_CONFIGS if c in self.cfgs]:
            tt = ft if cid == PRIMARY else self._order_tasks(self.main)
            jobs = [(n, t, cid, "true", 0, 1) for n, t in tt]
            for kind in ("rewired", "family"):
                jobs += [(n, t, cid, kind, lo, hi) for lo, hi in self._chunks(nm, 25) for n, t in tt]
            self.pool("_job_few", jobs, f"F: few-shot, {cid}", 8)

    def convergence(self):
        pr = self._order_tasks(self.main)
        jobs = []
        for cid, nm in CONV_MAPS.items():
            if cid in self.cfgs:
                nm = max(10, int(nm * self.scale))
                jobs += [(n, t, cid, "true", 0, 1) for n, t in pr]
                for kind in ("rewired", "family"):
                    jobs += [(n, t, cid, kind, lo, hi) for lo, hi in self._chunks(nm, 20) for n, t in pr]
        self.pool("_job_conv", jobs, "C: convergence of miRNA effects (REML)", 10)

    def replication(self):
        eff = sorted(set((q["d1"], q["t1"]) for q in self.pairs.values()) | set((q["d2"], q["t2"]) for q in self.pairs.values()))
        self.pool("_job_effects", eff, "R: miRNA effects in every cohort")
        jobs = []
        for cid in [c for c in REP_CONFIGS if c in self.cfgs]:
            jobs += [(p, cid, "true", 0, 1) for p in self.pairs]
            for kind in ("rewired", "family"):
                jobs += [(p, cid, kind, lo, hi) for lo, hi in self._chunks(self.nmaps[cid][kind], 50) for p in self.pairs]
        self.pool("_job_rep", jobs, "R: functional replication between cohorts", 6)

    def portability(self):
        jobs = []
        for cid, nm in PORT_MAPS.items():
            if cid not in self.cfgs:
                continue
            nm = max(10, int(nm * self.scale))
            for p, q in self.ports.items():
                if cid == PRIMARY:
                    jobs.append((p, cid, "miRNAs", 0, 1))
                jobs.append((p, cid, "true", 0, 1))
                for kind in ("rewired", "family"):
                    jobs += [(p, cid, kind, lo, hi) for lo, hi in self._chunks(nm, 25)]
        self.pool("_job_port", jobs, "T: portability between cohorts", 8)

    def robustness(self):
        cs = [c for c in ("P1", "P3") if c in self.cfgs]
        tk = [(n, t) for n in self.main for t in dict.fromkeys([self.atask[n], m15._disease_task(self.D[n])])]
        self.pool("_job_batch", [(n, t, c) for c in cs for n, t in tk], "B: batches and hospitals held out", 3)
        ros = [(n, t["name"]) for n in self.main if "ROSMAP" in n for t in self.D[n]["tasks"]]
        self.pool("_job_adjust", [(n, t, c) for c in cs for n, t in ros], "I: adjustment for cell composition and technical variables", 2)
        lay = ("NanoString", "small RNA-seq", "bulk mRNA")
        self.pool("_job_identity", [(a, b) for i, a in enumerate(lay) for b in lay[i + 1:]], "I: do the layers of one person match", 2)

    def pathway_groups(self):
        """Groups of independent cohorts in which one pathway association is combined."""
        g = {}
        ad = [n for n in self.main if "ROSMAP" in n and m12._task(self.D[n], "AD_vs_CTRL") is not None]
        for t, lab in (("AD_vs_CTRL", "AD brain (ROSMAP)"), ("pathAD_vs_pathCTRL", "pathological AD brain (ROSMAP)"), ("mmse_lv", "last MMSE, brain (ROSMAP)")):
            m = [(n, t) for n in ad if m12._task(self.D[n], t) is not None]
            if len(m) >= 2:
                g[lab] = m
        for t, lab in (("tumour_vs_normal", "tumour vs normal (TCGA)"), ("late_stage", "late stage (TCGA)")):
            m = [(n, t) for n in self.main if n.startswith("TCGA-") and m12._task(self.D[n], t) is not None]
            if len(m) >= 3:
                g[lab] = m
        return g

    def pathway_maps(self):
        self.pgroups = self.pathway_groups()
        tk = sorted(set(x for m in self.pgroups.values() for x in m))
        jobs = []
        for cid in [c for c in PATH_CONFIGS if c in self.cfgs]:
            jobs += [(n, t, cid, "true", 0, 1) for n, t in tk]
            jobs += [(n, t, cid, "rewired", lo, hi) for lo, hi in self._chunks(min(self.nmaps[cid]["rewired"], 500), 50) for n, t in tk]
        self.pool("_job_pathz", jobs, "P: pathway associations on the true and the alternative maps", 5)

    def anatomy_other(self):
        pr = self._order_tasks(self.main)
        jobs = []
        for cid in [c for c in self.cfgs if c != PRIMARY]:
            jobs += [(n, t, cid, "true", 0, 1) for n, t in pr]
        order = ("P2", "P3", "P4", "P6", "P7", "P5")
        for kind in ("rewired", "family", "mirna", "groups", "columns"):
            for cid in [c for c in order if c in self.cfgs]:
                nm = self.nmaps[cid].get(kind, 0)
                jobs += [(n, t, cid, kind, lo, hi) for lo, hi in self._chunks(nm, 10 if cid == "P5" else 25) for n, t in pr]
        # every other outcome of the dementia cohorts, primary configuration
        ex = [(n, t["name"]) for n in self.main if self.D[n]["context"] == "AD" for t in self.D[n]["tasks"] if t["name"] != self.atask[n]]
        self.extra = ex
        self.pool("_job_base", ex, "A: knowledge-free models, further dementia outcomes", 2)
        nx = max(10, int(200 * self.scale))
        jobs += [(n, t, PRIMARY, "true", 0, 1) for n, t in ex]
        jobs += [(n, t, PRIMARY, kind, lo, hi) for kind in ("rewired", "family") for lo, hi in self._chunks(nx, 25) for n, t in ex]
        self.pool("_job_anatomy", jobs, "A: other configurations and outcomes", 14)

    def learners(self):
        nm = max(3, int(20 * self.scale))
        jobs = []
        for n, t in self._order_tasks(self.main):
            for alg in ("LR_L2", "LR_L1"):
                jobs.append((n, t, PRIMARY, "miRNAs", 0, alg))
                jobs.append((n, t, PRIMARY, "true", 0, alg))
                jobs += [(n, t, PRIMARY, "rewired", b, alg) for b in range(nm)]
        self.pool("_job_learner", jobs, "A: logistic learners (nested-tuned) on the true and rewired maps", 4)

    def power(self):
        nm = POWER_MAPS if self.scale >= 1 else 19
        self.power_maps = nm
        _R["power_sims"] = POWER_SIMS if self.scale >= 1 else 30
        jobs = [(n, self.atask[n], "true", 0, 1) for n in self.main]
        jobs += [(n, self.atask[n], k, lo, hi) for k in ("rewired", "family") for lo, hi in self._chunks(nm, 10) for n in self.main]
        self.pool("_job_power", jobs, "W: power and type I error on simulated outcomes", 8)


# ======================================================================================================== collection and inference
def _pickles(folder):
    if not os.path.isdir(folder):
        return
    for f in sorted(os.listdir(folder)):
        if f.endswith(".pkl"):
            try:
                yield pd.read_pickle(os.path.join(folder, f))
            except Exception:  # noqa: BLE001
                continue


def auc_scale(v, kind):
    """Differences on the AUC scale: a rank-correlation difference is halved (AUC = (D + 1) / 2)."""
    return v if kind == "binary" else v / 2.0


def level_scale(v, kind):
    return v if kind == "binary" else 0.5 + v / 2.0


SINGLE = ("miRNAs (log, ridge)", "miRNAs (abundance scale, ridge)", "miRNAs (log, unscaled ridge)", "miRNAs (lasso)")
KIND_LABEL = {"rewired": "rewired targets", "family": "family-permuted targets", "mirna": "miRNA-permuted targets", "groups": "random gene groups",
              "columns": "random miRNA sets"}


class Collect16(Decisive16):
    def safe(self, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            self.log(f"  {fn.__name__} FAILED: {e}\n{traceback.format_exc()}")
            self.summary.setdefault("collect_errors", []).append(f"{fn.__name__}: {e}")

    def kind_of(self, n, t):
        return m12._task(self.D[n], t)["kind"]

    def collect(self):
        self.hyp = {}
        for fn in (self.c_anatomy, self.c_representations, self.c_learners, self.c_few, self.c_conv, self.c_rep, self.c_port, self.c_batch, self.c_integrity,
                   self.c_pathways, self.c_power, self.c_utility, self.c_verdict):
            self.safe(fn)

    # ------------------------------------------------------------------------------------------------ A
    def c_anatomy(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "anatomy")):
            for ft, m in o["metric"].items():
                e = S.setdefault((o["dataset"], o["task"], o["config"], ft), {}).setdefault(o["kind"], dict(parts=[], inf=0.0, k=0))
                e["parts"].append((o["lo"], m))
                if ft in o["inf"]:
                    e["inf"] = e["inf"] + o["inf"][ft]
                    e["k"] += o["n_maps"][ft]
                if o["kind"] == "true":
                    e["n"], e["pw"], e["rho"], e["y"] = o["n"], int(np.median(o["pathways"])) if o["pathways"] else 0, o["adaptive_weight"].get(ft, np.nan), o["y"]
        self.base = {(o["dataset"], o["task"]): o for o in _pickles(os.path.join(self.J, "base"))}
        self.an = {}
        rows = []
        for (n, t, cid, ft), e in S.items():
            if "true" not in e or n not in self.D or cid not in self.cfgs:
                continue
            kind = self.kind_of(n, t)
            tr = e["true"]
            t0 = float(tr["parts"][0][1][0])
            b = self.base.get((n, t))
            suffix = " + clinical" if "clinical" in ft else ""
            single = max((b["metric"].get(r + suffix, np.nan) for r in SINGLE if np.isfinite(b["metric"].get(r + suffix, np.nan))), default=np.nan) if b else np.nan
            for nk, q in e.items():
                if nk == "true":
                    continue
                tb = np.concatenate([m for _, m in sorted(q["parts"], key=lambda z: z[0])])
                want = min(self.nmaps[cid].get(nk, 0), 200 if ft not in ("pathways", DC) or t != self.atask.get(n) else 10 ** 9)
                p, z = k16.map_p(t0, tb)
                se = np.nan
                if q["k"] and np.ndim(q["inf"]):
                    D = tr["inf"] - q["inf"] / q["k"]
                    ok = np.isfinite(D)
                    se = k16.influence_se(tr["y"][ok], D[ok], kind)
                d = t0 - np.nanmean(tb)
                self.an[(n, t, cid, ft, nk)] = tb
                self.an[(n, t, cid, ft, "true")] = t0
                rows.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, analysis_outcome=t == self.atask.get(n), kind=kind, n=tr["n"],
                                 config=cid, features=ft, alternative=nk, pathways=tr["pw"], true_map=t0, alternative_mean=float(np.nanmean(tb)),
                                 alternative_sd=float(np.nanstd(tb)), alternative_p95=float(np.nanpercentile(tb, 95)), difference=d, se_people=se,
                                 difference_auc_scale=auc_scale(d, kind), se_auc_scale=auc_scale(se, kind), z_maps=z, p_maps=p, maps=int(np.isfinite(tb).sum()),
                                 maps_complete=bool(len(tb) >= want), best_single_mirna_model=single, adaptive_weight_on_pathways=tr["rho"],
                                 cluster=self.cluster(n, t), confirmatory=self.confirmatory(n)))
        A = pd.DataFrame(rows)
        self.A = A
        self.tsv(A, "B1_true_map_vs_alternative_maps.tsv")
        if not len(A):
            return
        out = []
        for (cid, ft, nk), h in A[A.analysis_outcome].groupby(["config", "features", "alternative"]):
            for scope, g in [("confirmatory", h[h.confirmatory | (cid in DISCOVERY_FREE)])] + [("all main datasets", h)] + \
                            [(f, x) for f, x in h[h.confirmatory | (cid in DISCOVERY_FREE)].groupby("family")]:
                out.append(dict(config=cid, features=ft, alternative=nk, scope=scope, **self._global(g, lambda r: self.an[(r.dataset, r.outcome, cid, ft, "true")],
                                                                                                   lambda r: self.an[(r.dataset, r.outcome, cid, ft, nk)])))
        G = pd.DataFrame(out)
        self.GA = G
        self.tsv(G, "B2_global_tests_full_cohorts.tsv")
        pick = lambda c, ft: G[(G.config == c) & (G.features == ft) & (G.scope == "confirmatory")].set_index("alternative")  # noqa: E731
        self.hyp["H1a"] = self._hyp(pick(PRIMARY, "pathways"), pick("P2", "pathways"))
        self.hyp["H1b"] = self._hyp(pick(PRIMARY, DC), pick("P2", DC))

    def _global(self, g, f0, fb):
        """Exact global test over datasets (shared maps) and the random-effects mean of the difference."""
        T0, TB, cl = [], [], []
        for r in g.itertuples():
            t0, tb = f0(r), np.asarray(fb(r), float)
            if np.isfinite(t0) and len(tb) >= 10:
                T0.append(t0)
                TB.append(tb)
                cl.append(r.cluster)
        out = dict(datasets=len(T0))
        if T0:
            B = min(map(len, TB))
            out.update(k16.global_map_test(T0, np.array([x[:B] for x in TB]), cl))
        if "se_auc_scale" in g:
            m = k16.random_effects(g.difference_auc_scale, g.se_auc_scale, g.cluster)
            out.update({f"mean_difference_{a}": m[b] for a, b in (("auc", "mean"), ("low", "low"), ("high", "high"), ("p", "p"), ("i2", "i2"))})
            out["share_of_datasets_with_true_map_better"] = float((g.difference_auc_scale > 0).mean())
        return out

    @staticmethod
    def _hyp(q, q2=None):
        g = lambda t, k, c: float(t.loc[k, c]) if t is not None and k in t.index and c in t and np.isfinite(t.loc[k, c]) else np.nan  # noqa: E731
        return dict(p_rewired=g(q, "rewired", "p"), p_family=g(q, "family", "p"), z_rewired=g(q, "rewired", "z"), z_family=g(q, "family", "z"),
                    effect=g(q, "rewired", "mean_difference_auc"), low=g(q, "rewired", "mean_difference_low"), high=g(q, "rewired", "mean_difference_high"),
                    effect_family=g(q, "family", "mean_difference_auc"), datasets=g(q, "rewired", "n_datasets"), maps=g(q, "rewired", "n_maps"),
                    p_rewired_P2=g(q2, "rewired", "p"), p_family_P2=g(q2, "family", "p"))

    def c_representations(self):
        """What the gain is made of: every representation against the better single-miRNA model, analysis outcomes, molecular features only."""
        rows, comp = [], []
        for n in self.main:
            t = self.atask[n]
            b = self.base.get((n, t))
            if not b:
                continue
            kind = b["kind"]
            for r, v in b["metric"].items():
                rows.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, kind=kind, n=b["n"], representation=r, metric=v))
            for cid in self.cfgs:
                for ft in ("pathways", "pathways + clinical", DC, f"{DC} + clinical", "adaptive", f"adaptive {DC}", f"adaptive {DC} + clinical"):
                    v = self.an.get((n, t, cid, ft, "true"))
                    if v is not None:
                        rows.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, kind=kind, n=b["n"], representation=f"{ft} ({cid})", metric=v))
                for nk in KIND_LABEL:
                    for ft in ("pathways", DC):
                        v = self.an.get((n, t, cid, ft, nk))
                        if v is not None and cid in (PRIMARY, "P3"):
                            rows.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, kind=kind, n=b["n"],
                                             representation=f"{ft if ft == DC else 'pathway score'}, {KIND_LABEL[nk]} ({cid})", metric=float(np.nanmean(v))))
        M = pd.DataFrame(rows)
        self.M = M
        self.tsv(M, "B3_every_representation_per_dataset.tsv")
        if not len(M):
            return
        M["level"] = [level_scale(v, k) for v, k in zip(M.metric, M.kind)]
        W = M.pivot_table(index="dataset", columns="representation", values="level")
        for suf in ("", " + clinical"):
            cols = [r + suf for r in SINGLE if r + suf in W]
            if not cols:
                continue
            best = W[cols].max(axis=1)
            ref = W[SINGLE[0] + suf]
            for r in W.columns:
                if (" + clinical" in r) != (suf != "") or r == "clinical":
                    continue
                for lab, rf in (("best single-miRNA model (chosen after the fact)", best), ("miRNA ridge", ref)):
                    d = (W[r] - rf).dropna()
                    if len(d) < 2:
                        continue
                    cl = pd.Series([self.cluster(x, self.atask[x]) for x in d.index], index=d.index)
                    m = d.groupby(cl).mean()
                    s = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.nan
                    tq = stats.t.ppf(0.975, len(m) - 1) if len(m) > 1 else np.nan
                    comp.append(dict(representation=r, against=lab, datasets=len(d), mean_difference_auc=float(m.mean()), low=float(m.mean() - tq * s),
                                     high=float(m.mean() + tq * s), share_better=float((d > 0).mean()),
                                     p_wilcoxon=float(stats.wilcoxon(m).pvalue) if len(m) >= 6 and (m != 0).any() else np.nan))
        self.RP = pd.DataFrame(comp)
        self.tsv(self.RP, "B4_representations_vs_single_mirnas.tsv")

    def c_learners(self):
        L = pd.DataFrame([o for o in _pickles(os.path.join(self.J, "learner")) if "learner" in o])
        if not len(L):
            return
        rows = []
        for (n, t, a), h in L.groupby(["dataset", "task", "learner"]):
            k = self.kind_of(n, t)
            tr, rw, mi = h[h.kind == "true"].metric, h[h.kind == "rewired"].sort_values("map").metric.values, h[h.kind == "miRNAs"].metric
            if len(tr) and len(rw) >= 3:
                rows.append(dict(dataset=n, outcome=t, learner=a, true_map=float(tr.iloc[0]), rewired_mean=float(np.nanmean(rw)), single_mirnas=float(mi.iloc[0]) if len(mi) else np.nan,
                                 difference_auc_scale=auc_scale(float(tr.iloc[0] - np.nanmean(rw)), k), maps=len(rw), rank_of_true_map=int((rw >= tr.iloc[0]).sum()) + 1,
                                 confirmatory=self.confirmatory(n), cluster=self.cluster(n, t)))
        T = pd.DataFrame(rows)
        self.tsv(T, "B5_logistic_learners.tsv")
        s = []
        for a, h in T[T.confirmatory].groupby("learner") if len(T) else []:
            m = h.groupby("cluster").difference_auc_scale.mean()
            s.append(dict(learner=a, datasets=len(h), mean_difference_auc=float(m.mean()), share_true_better=float((h.difference_auc_scale > 0).mean()),
                          p_wilcoxon=float(stats.wilcoxon(m).pvalue) if len(m) >= 6 and (m != 0).any() else np.nan))
        self.tsv(pd.DataFrame(s), "B5b_logistic_learners_summary.tsv")

    # ------------------------------------------------------------------------------------------------ F
    def c_few(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "few")):
            e = S.setdefault((o["dataset"], o["task"], o["config"]), {})
            if o["kind"] == "true":
                e["true"] = o
            else:
                e.setdefault(o["kind"], []).append(o)
        FB = {(o["dataset"], o["task"]): o for o in _pickles(os.path.join(self.J, "fewbase"))}
        rows, eq = [], []
        self.fw = {}
        for (n, t, cid), e in S.items():
            b = FB.get((n, t))
            if "true" not in e or b is None or n not in self.D or not e["true"]["ns"]:
                continue
            kind, tr = self.kind_of(n, t), e["true"]
            ns, nn = tr["ns"], tr["split_n"]
            single = [r for r in SINGLE if r in b["per_split"]]
            mean = lambda v, m_: float(np.nanmean(v[m_])) if np.isfinite(v[m_]).any() else np.nan  # noqa: E731
            for ft, ps in tr["per_split"].items():
                if not np.isfinite(ps).any():
                    continue
                for i, k in enumerate(ns):
                    m_ = nn == k
                    q = {r: mean(v, m_) for r, v in b["per_split"].items()}
                    nm = max(single, key=lambda r: q[r] if np.isfinite(q[r]) else -9)
                    r_ = dict(dataset=n, family=self.D[n]["family"], outcome=t, analysis_outcome=t == self.atask.get(n), kind=kind, config=cid, score=ft, n_train=k,
                              splits=int(m_.sum()), true_map=mean(ps, m_), best_single_mirna_model=q[nm], best_single_mirna_name=nm,
                              pca=q.get("PCA of miRNAs", np.nan), seed_families=q.get("seed families", np.nan), adaptive=q.get(f"adaptive ({cid})", np.nan),
                              clinical=q.get("clinical", np.nan), mirna_ridge=q[SINGLE[0]], cluster=self.cluster(n, t), confirmatory=self.confirmatory(n))
                    for kd in ("rewired", "family"):
                        if kd in e:
                            tb = np.concatenate([o["mean"][ft][:, i] for o in sorted(e[kd], key=lambda o: o["lo"])])
                            self.fw[(n, t, cid, ft, k, kd)] = tb
                            p, z = k16.map_p(r_["true_map"], tb)
                            r_.update({f"{kd}_mean": float(np.nanmean(tb)), f"p_{kd}": p, f"z_{kd}": z, f"maps_{kd}": int(np.isfinite(tb).sum())})
                    self.fw[(n, t, cid, ft, k, "true")] = r_["true_map"]
                    r_["gain_over_single_mirnas"] = auc_scale(r_["true_map"] - r_["best_single_mirna_model"], kind)
                    r_["adaptive_gain_over_single_mirnas"] = auc_scale(r_["adaptive"] - r_["best_single_mirna_model"], kind)
                    r_["difference_auc_scale"] = auc_scale(r_["true_map"] - r_.get("rewired_mean", np.nan), kind)
                    rows.append(r_)
                # how many people the target knowledge is worth (bootstrap over training sets)
                rng = np.random.default_rng(_seed("boot", n, t, cid, ft))
                idx = {k: np.where(nn == k)[0] for k in ns}
                for ref, nm in ((single, "best single-miRNA model"), (["PCA of miRNAs"], "PCA of miRNAs")):
                    for k in [k for k in ns if k in (20, 30, 50)]:
                        vals = []
                        for B in range(200):
                            ix = {q: (rng.choice(v, len(v)) if B else v) for q, v in idx.items()}
                            rc = [max(np.nanmean(b["per_split"][r][ix[q]]) for r in ref) for q in ns]
                            vals.append(k16.equivalent_n(ns, rc, np.nanmean(ps[ix[k]])))
                        v = np.array([x[0] for x in vals]) / k
                        eq.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, analysis_outcome=t == self.atask.get(n), config=cid, score=ft, n_train=k, reference=nm,
                                       equivalent_people=vals[0][0], multiplier=v[0], low=float(np.percentile(v[1:], 2.5)), high=float(np.percentile(v[1:], 97.5)),
                                       status=vals[0][1], largest_n=ns[-1]))
        F = pd.DataFrame(rows)
        self.Fw, self.Eq = F, pd.DataFrame(eq)
        self.tsv(F, "C1_few_shot_curves.tsv")
        self.tsv(self.Eq, "C3_people_worth_of_target_knowledge.tsv")
        if not len(F):
            return
        out = []
        for (cid, ft, k), h in F.groupby(["config", "score", "n_train"]):
            for scope, g in (("confirmatory", h[h.analysis_outcome & (h.confirmatory | (cid in DISCOVERY_FREE))]), ("disease contrasts incl. saturated", h)):
                for kd in ("rewired", "family"):
                    g2 = g[[(r.dataset, r.outcome, cid, ft, k, kd) in self.fw for r in g.itertuples()]]
                    if not len(g2):
                        continue
                    r = self._global(g2, lambda r: self.fw[(r.dataset, r.outcome, cid, ft, k, "true")], lambda r: self.fw[(r.dataset, r.outcome, cid, ft, k, kd)])
                    by = lambda v: pd.Series(np.asarray(v, float), index=g2.cluster).groupby(level=0).mean().dropna()  # noqa: E731
                    d = by([auc_scale(x.true_map - getattr(x, f"{kd}_mean"), x.kind) for x in g2.itertuples()])
                    for lab, v in (("mean_difference", d), ("gain_over_best_single_mirna_model", by(g2.gain_over_single_mirnas)),
                                   ("adaptive_gain_over_best_single_mirna_model", by(g2.adaptive_gain_over_single_mirnas))):
                        e_ = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                        tq = stats.t.ppf(0.975, len(v) - 1) if len(v) > 1 else np.nan
                        r.update({f"{lab}_auc": float(v.mean()), f"{lab}_low": float(v.mean() - tq * e_), f"{lab}_high": float(v.mean() + tq * e_)})
                    out.append(dict(config=cid, score=ft, n_train=k, scope=scope, alternative=kd, **r))
        G = pd.DataFrame(out)
        self.GF = G
        self.tsv(G, "C2_global_tests_few_shot.tsv")
        pick = lambda c, ft: G[(G.config == c) & (G.score == ft) & (G.n_train == FEW_PRIMARY_N) & (G.scope == "confirmatory")].set_index("alternative")  # noqa: E731
        self.hyp["H2a"] = self._hyp(pick(PRIMARY, "pathways"), pick("P2", "pathways"))
        self.hyp["H2b"] = self._hyp(pick(PRIMARY, DC), pick("P2", DC))

    # ------------------------------------------------------------------------------------------------ C
    def c_conv(self):
        S, H = {}, []
        for o in _pickles(os.path.join(self.J, "conv")):
            e = S.setdefault((o["dataset"], o["task"], o["config"]), {})
            if o["kind"] == "true":
                e["true"] = o
            else:
                e.setdefault(o["kind"], []).append((o["lo"], [r["llr"] for r in o["rows"]]))
        rows, cv = [], {}
        for (n, t, cid), e in S.items():
            if "true" not in e or n not in self.D:
                continue
            o = e["true"]
            r0 = o["rows"][0]
            if cid == PRIMARY or not any(h["dataset"] == n and h["outcome"] == t for h in H):
                H.append(dict(dataset=n, family=self.D[n]["family"], outcome=t, n=o["n"], mirnas=o["m"], variance_explained_by_mirnas=o["h_mirna"],
                              likelihood_ratio=o["llr_mirna"], p_people_permuted=o["p_mirna"]))
            r = dict(dataset=n, family=self.D[n]["family"], outcome=t, config=cid, n=o["n"], llr=r0.get("llr", np.nan), rho=r0.get("rho", np.nan),
                     h_mirna=o["h_mirna"], cluster=self.cluster(n, t), confirmatory=self.confirmatory(n))
            cv[(n, t, cid, "true")] = r["llr"]
            for kd in ("rewired", "family"):
                if kd in e:
                    tb = np.concatenate([np.asarray(v, float) for _, v in sorted(e[kd], key=lambda z: z[0])])
                    cv[(n, t, cid, kd)] = tb
                    p, z = k16.map_p(r["llr"], tb)
                    r.update({f"{kd}_mean": float(np.nanmean(tb)), f"p_{kd}": p, f"z_{kd}": z, f"maps_{kd}": int(np.isfinite(tb).sum())})
            rows.append(r)
        T = pd.DataFrame(rows)
        self.Cv = T
        self.tsv(pd.DataFrame(H), "D1_outcome_variance_explained_by_mirnas.tsv")
        self.tsv(T, "D2_convergence_of_mirna_effects.tsv")
        if not len(T):
            return
        out = []
        for cid, h in T.groupby("config"):
            for scope, g in [("confirmatory", h[h.confirmatory | (cid in DISCOVERY_FREE)]), ("all main datasets", h)] + [(f, x) for f, x in h.groupby("family")]:
                for kd in ("rewired", "family"):
                    g2 = g[[(r.dataset, r.outcome, cid, kd) in cv for r in g.itertuples()]]
                    if len(g2):
                        out.append(dict(config=cid, scope=scope, alternative=kd, median_rho=float(g2.rho.median()),
                                        **self._global(g2, lambda r: cv[(r.dataset, r.outcome, cid, "true")], lambda r: cv[(r.dataset, r.outcome, cid, kd)])))
        G = pd.DataFrame(out)
        self.GC = G
        self.tsv(G, "D3_global_tests_convergence.tsv")
        pick = lambda c: G[(G.config == c) & (G.scope == "confirmatory")].set_index("alternative")  # noqa: E731
        self.hyp["H3"] = self._hyp(pick(PRIMARY), pick("P2"))

    # ------------------------------------------------------------------------------------------------ R
    def c_rep(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "rep")):
            e = S.setdefault((o["pair"], o["config"]), {})
            if o["kind"] == "true":
                e["true"] = o
            else:
                e.setdefault(o["kind"], []).append(o)
        rows, rp = [], {}
        for (pid, cid), e in S.items():
            if "true" not in e or pid not in self.pairs:
                continue
            q, o = self.pairs[pid], e["true"]
            if "n1" not in o:
                continue
            r = dict(pair=pid, group=q["group"], type=q["type"], config=cid, large_enough=q["large_enough"], discovery_cohort_involved=q["discovery"],
                     cluster=f"{q['group']}|{q['type']}", **{k: o[k] for k in ("n1", "n2", "mirnas", "same_mirna_r", "same_mirna_sign_agreement", "hits_1", "hits_2",
                                                                              "hits_both", "hits_both_expected", "hits_both_opposite")},
                     functional_r=float(o["func"][0]), functional_r_given_coexpression=float(o["part"][0]))
            for fld, a in (("func", ""), ("part", "_given_coexpression")):
                rp[(pid, cid, "true", fld)] = float(o[fld][0])
                for kd in ("rewired", "family"):
                    if kd in e:
                        tb = np.concatenate([x[fld] for x in sorted(e[kd], key=lambda x: x["lo"])])
                        rp[(pid, cid, kd, fld)] = tb
                        p, z = k16.map_p(rp[(pid, cid, "true", fld)], tb)
                        r.update({f"{kd}_mean{a}": float(np.nanmean(tb)), f"p_{kd}{a}": p, f"z_{kd}{a}": z})
            rows.append(r)
        T = pd.DataFrame(rows)
        self.Rp = T
        self.tsv(T, "E1_functional_replication_pairs.tsv")
        if not len(T):
            return
        out = []
        for cid, h in T[T.large_enough].groupby("config"):
            c = h[(~h.discovery_cohort_involved) | (cid in DISCOVERY_FREE)]
            for scope, g in [("confirmatory", c), ("all pairs", h), ("AD cohorts", h[h.group == "AD"])] + [(x, y) for x, y in h.groupby("type")]:
                for kd in ("rewired", "family"):
                    for fld in ("func", "part"):
                        g2 = g[[(r.pair, cid, kd, fld) in rp and np.isfinite(rp[(r.pair, cid, "true", fld)]) for r in g.itertuples()]]
                        if len(g2):
                            out.append(dict(config=cid, scope=scope, alternative=kd, statistic="functional replication" + (" given co-expression" if fld == "part" else ""),
                                            mean_same_mirna_r=float(g2.same_mirna_r.mean()), mean_functional_r=float(np.mean([rp[(p, cid, "true", fld)] for p in g2.pair])),
                                            mean_alternative_r=float(np.mean([np.nanmean(rp[(p, cid, kd, fld)]) for p in g2.pair])),
                                            **self._global(g2, lambda r: rp[(r.pair, cid, "true", fld)], lambda r: rp[(r.pair, cid, kd, fld)])))
        G = pd.DataFrame(out)
        self.GR = G
        self.tsv(G, "E2_global_tests_functional_replication.tsv")
        if len(G):
            # confirmatory statistic: given co-expression, so shared co-expression of similar miRNAs cannot produce it
            pick = lambda c: G[(G.config == c) & (G.scope == "confirmatory") & (G.statistic == "functional replication given co-expression")].set_index("alternative")  # noqa: E731
            self.hyp["H4"] = self._hyp(pick(PRIMARY), pick("P2"))

    # ------------------------------------------------------------------------------------------------ T
    def c_port(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "port")):
            e = S.setdefault((o["port"], o["config"]), {})
            if o["kind"] in ("true", "miRNAs"):
                e[o["kind"]] = o
            else:
                e.setdefault(o["kind"], []).append(o)
        rows, few, pt = [], [], {}
        for (pid, cid), e in S.items():
            if "true" not in e or pid not in self.ports:
                continue
            q = self.ports[pid]
            kind = self.kind_of(q["target"], q["target_task"])
            o, mi = e["true"], S.get((pid, PRIMARY), {}).get("miRNAs")
            for ft in ("pathways", DC):
                v0 = float(o["zero"][ft][0])
                if not np.isfinite(v0):
                    continue
                r = dict(design=pid, group=q["group"], type=q["type"], pooled=q["pooled"], config=cid, score=ft, sources=len(q["sources"]), target=q["target"],
                         outcome=q["target_task"], n_target=o.get("n_target"), pathways_unchanged=v0, mirnas_unchanged=float(mi["zero"]["miRNAs"][0]) if mi is not None else np.nan,
                         discovery_cohort_involved=q["discovery"], cluster=f"{q['group']}|{q['type']}", kind=kind)
                pt[(pid, cid, ft, "true")] = v0
                if mi is not None and "miRNAs" in mi.get("inf", {}) and ft in o.get("inf", {}):
                    se = k16.influence_se(o["y"], o["inf"][ft] - mi["inf"]["miRNAs"], kind)
                    d = v0 - r["mirnas_unchanged"]
                    r.update(pathways_minus_mirnas=d, se=se, p_pathways_vs_mirnas=float(2 * stats.norm.sf(abs(d) / se)) if se > 0 else np.nan)
                for kd in ("rewired", "family"):
                    if kd in e:
                        tb = np.concatenate([x["zero"][ft] for x in sorted(e[kd], key=lambda x: x["lo"])])
                        pt[(pid, cid, ft, kd)] = tb
                        p, z = k16.map_p(v0, tb)
                        r.update({f"{kd}_mean": float(np.nanmean(tb)), f"p_{kd}": p, f"z_{kd}": z})
                r["difference_auc_scale"] = auc_scale(v0 - r.get("rewired_mean", np.nan), kind)
                rows.append(r)
            for x in (o, mi if cid == PRIMARY else None):
                for ft, h in (x or {}).get("few", {}).items():
                    few.append(h.assign(design=pid, config=cid, features=ft, type=q["type"], target=q["target"], outcome=q["target_task"]))
        T = pd.DataFrame(rows)
        self.Pt = T
        self.tsv(T, "F1_models_applied_unchanged_in_another_cohort.tsv")
        self.PtF = pd.concat(few) if few else pd.DataFrame()
        self.tsv(self.PtF, "F2_adaptation_with_few_target_people.tsv")
        if not len(T):
            return
        out = []
        for (cid, ft), h in T.groupby(["config", "score"]):
            single = h[~h.pooled]
            c = single[(~single.discovery_cohort_involved) | (cid in DISCOVERY_FREE)]
            for scope, g in [("confirmatory", c), ("all single-source designs", single), ("pooled sources", h[h.pooled]), ("AD cohorts", single[single.group == "AD"])] \
                    + [(x, y) for x, y in h.groupby("type")]:
                for kd in ("rewired", "family"):
                    g2 = g[[(r.design, cid, ft, kd) in pt for r in g.itertuples()]]
                    if len(g2):
                        d = pd.Series([auc_scale(pt[(r.design, cid, ft, "true")] - np.nanmean(pt[(r.design, cid, ft, kd)]), r.kind) for r in g2.itertuples()],
                                      index=g2.cluster).groupby(level=0).mean()
                        s = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                        tq = stats.t.ppf(0.975, len(d) - 1) if len(d) > 1 else np.nan
                        out.append(dict(config=cid, score=ft, scope=scope, alternative=kd, mean_pathways=float(g2.pathways_unchanged.mean()), mean_mirnas=float(g2.mirnas_unchanged.mean()),
                                        **self._global(g2, lambda r: pt[(r.design, cid, ft, "true")], lambda r: pt[(r.design, cid, ft, kd)]),
                                        mean_difference_auc=float(d.mean()), mean_difference_low=float(d.mean() - tq * s), mean_difference_high=float(d.mean() + tq * s)))
        G = pd.DataFrame(out)
        self.GP = G
        self.tsv(G, "F3_global_tests_portability.tsv")
        if len(G):
            pick = lambda c: G[(G.config == c) & (G.score == DC) & (G.scope == "confirmatory")].set_index("alternative")  # noqa: E731
            self.hyp["H5"] = self._hyp(pick(PRIMARY), pick("P2"))

    # ------------------------------------------------------------------------------------------------ B, I
    def c_batch(self):
        rows = []
        for o in _pickles(os.path.join(self.J, "batch")):
            if o.get("status") != "ok" or o["dataset"] not in self.D:
                continue
            h = pd.DataFrame(o["rows"])
            for f, g in h.groupby("features"):
                r = dict(dataset=o["dataset"], family=self.D[o["dataset"]]["family"], outcome=o["task"], config=o["config"], features=f, n=o["n"], batches=o["batches"], kind=o["kind"])
                for des, lab in (("random people", "random"), ("whole batches held out", "held_out")):
                    x = g[g.design == des]
                    if len(x):
                        r[lab] = float(x.metric.mean())
                        # fold-to-fold variance with the correction for overlapping training sets (5 x 5 folds, test / train = 1/4)
                        r[f"{lab}_var"] = float((1 / x.folds.sum() + 0.25) * x.fold_variance.mean())
                if "random" in r and "held_out" in r:
                    r["loss"] = auc_scale(r["random"] - r["held_out"], o["kind"])
                    se = auc_scale(np.sqrt(r["random_var"] + r["held_out_var"]), o["kind"])
                    r.update(loss_low=r["loss"] - 1.96 * se, loss_high=r["loss"] + 1.96 * se, loss_se=se, within_margin=bool(r["loss"] + 1.645 * se < MARGIN_BATCH))
                rows.append(r)
        T = pd.DataFrame(rows)
        self.Bt = T
        self.tsv(T, "G1_whole_batches_or_hospitals_held_out.tsv")
        if not len(T) or "loss" not in T:
            return
        out = []
        for (cid, f, fam), h in T.dropna(subset=["loss"]).assign(fam=np.where(T.dropna(subset=["loss"]).dataset.str.startswith("TCGA"), "TCGA hospitals", "ROSMAP / other batches")).groupby(
                ["config", "features", "fam"]):
            h = h[[self.atask.get(d) == t for d, t in zip(h.dataset, h.outcome)]]
            if len(h):
                m = k16.random_effects(h.loss, h.loss_se)
                out.append(dict(config=cid, features=f, setting=fam, datasets=len(h), mean_random=float(h.random.mean()), mean_held_out=float(h.held_out.mean()),
                                mean_loss=m["mean"], low=m["low"], high=m["high"]))
        self.Bs = pd.DataFrame(out)
        self.tsv(self.Bs, "G2_hold_out_summary.tsv")

    def c_integrity(self):
        rows = []
        for o in _pickles(os.path.join(self.J, "identity")):
            rows.append(dict(layer_1=o["a"], layer_2=o["b"], status=o["status"], people=o.get("people"), match_auc=o.get("auc"), null_mean=o.get("null_mean"), p=o.get("p"),
                             median_rank_of_own_profile=o.get("median_rank"), share_below_median=o.get("share_below_median")))
            if o["status"] == "ok":               # person-level ranks stay private
                pd.DataFrame(dict(individualID=o["ids"], rank_of_own_profile=o["rank"])).to_csv(
                    os.path.join(self.PRIV, _safe(f"identity_ranks_{o['a']}__{o['b']}") + ".tsv"), sep="\t", index=False)
        self.Id = pd.DataFrame(rows)
        self.tsv(self.Id, "H1_do_layers_of_one_person_match.tsv")
        rows = []
        for o in _pickles(os.path.join(self.J, "adjust")):
            rows += [dict(dataset=o["dataset"], outcome=o["task"], config=o["config"], **r) for r in o["rows"]]
        self.Ad = pd.DataFrame(rows)
        self.tsv(self.Ad, "H2_adjusted_for_cell_composition_and_technical_variables.tsv")
        # age- and sex-matched pairs from the out-of-fold predictions
        rows = []
        for (n, t), b in self.base.items():
            if b["kind"] != "binary" or b["C"] is None or n not in self.D:
                continue
            cn = [str(x).lower() for x in b["clin_names"]]
            ia = next((i for i, x in enumerate(cn) if x.startswith("age")), None)
            isx = next((i for i, x in enumerate(cn) if x in ("female", "msex", "sex")), None)
            P = self.D[n]["P"]
            col = next((c for c in ("age_death", "age") if c in P), None)
            age = pd.to_numeric(P[col], errors="coerce").values[b["rows"]] if col else (b["C"][:, ia] if ia is not None else None)
            sex = pd.to_numeric(P["female"], errors="coerce").fillna(-1).values[b["rows"]] if "female" in P else (b["C"][:, isx] if isx is not None else np.zeros(b["n"]))
            if age is None or np.nanstd(age) == 0:
                continue
            pr = k16.matched_pairs(b["y"], age, sex, 2.0, _seed("match", n, t))
            if len(pr) < 20:
                continue
            tr = next((o for o in [self._true_oof(n, t)] if o is not None), None)
            pred = {r: b["oof"][r] for r in ("clinical", "miRNAs (log, ridge)", "miRNAs (lasso)") if r in b["oof"]}
            if tr is not None:
                pred.update({k: v for k, v in tr["oof"].items()})
            for r, v in pred.items():
                a, c_ = v[pr[:, 0]], v[pr[:, 1]]
                ok = np.isfinite(a) & np.isfinite(c_)
                cc = (a[ok] > c_[ok]) + 0.5 * (a[ok] == c_[ok])
                fin = np.isfinite(v)
                rows.append(dict(dataset=n, outcome=t, features=r, matched_pairs=int(ok.sum()), age_difference=float(np.mean(age[pr[:, 0]] - age[pr[:, 1]])),
                                 concordance_in_matched_pairs=float(cc.mean()), se=float(cc.std(ddof=1) / np.sqrt(ok.sum())),
                                 auc_everybody=k16.metric_cols(b["y"][fin], v[fin], "binary")))
        self.Mp = pd.DataFrame(rows)
        self.tsv(self.Mp, "H3_age_and_sex_matched_pairs.tsv")

    def _true_oof(self, n, t):
        p = os.path.join(self.J, "anatomy", _safe("__".join(map(str, (n, t, PRIMARY, "true", 0)))) + ".pkl")
        return pd.read_pickle(p) if os.path.exists(p) else None

    # ------------------------------------------------------------------------------------------------ P
    def c_pathways(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "pathz")):
            S.setdefault((o["dataset"], o["task"], o["config"]), {}).setdefault(o["kind"], []).append((o["lo"], o["z"], o["n"]))
        if not S:
            return
        rows, summ = [], []
        for lab, mem in getattr(self, "pgroups", self.pathway_groups()).items():
            for cid, ft in [(c, s) for c in PATH_CONFIGS if c in self.cfgs for s in (DC, "pathways")]:
                E = [S.get((n, t, cid)) for n, t in mem]
                if any(e is None or "true" not in e or "rewired" not in e for e in E):
                    continue
                Z0 = np.array([e["true"][0][1][ft][0] for e in E], float)
                N = np.array([e["true"][0][2] for e in E], float)
                ZB = [np.concatenate([z[ft] for _, z, _ in sorted(e["rewired"], key=lambda x: x[0])]).astype(float) for e in E]
                B = min(map(len, ZB))
                ZB = np.array([z[:B] for z in ZB])                      # cohorts x maps x pathways
                w = np.sqrt(N)

                def comb(Z):
                    m = np.isfinite(Z)
                    ww = w.reshape((-1,) + (1,) * (Z.ndim - 1)) * m
                    den = np.sqrt((ww ** 2).sum(0))
                    return np.where(m.sum(0) >= 2, (np.where(m, Z, 0) * ww).sum(0) / np.where(den > 0, den, 1), np.nan), m.sum(0)
                c0, k0 = comb(Z0)
                cb, _ = comb(ZB)
                ok = np.isfinite(c0) & (np.isfinite(cb).mean(0) > 0.8)
                mu, sd = np.nanmean(cb, axis=0), np.nanstd(cb, axis=0)
                zmap = np.where(ok & (sd > 0), (c0 - mu) / np.where(sd > 0, sd, 1), np.nan)
                # empirical two-sided p on the maps (deviation from the map mean)
                pe = (1 + (np.abs(cb - mu) >= np.abs(c0 - mu)[None, :] - 1e-12).sum(0)) / (1 + np.isfinite(cb).sum(0))
                same = np.array([(np.sign(z[np.isfinite(z)]) == np.sign(c)).mean() if np.isfinite(c) else np.nan for z, c in zip(Z0.T, c0)])
                T = pd.DataFrame(dict(group=lab, config=cid, score=ft, pathway=self.G["coll_names"][self.cfgs[cid][1]], cohorts=k0, z_combined=c0, p_combined=2 * stats.norm.sf(np.abs(c0)),
                                      share_of_cohorts_same_direction=same, mean_z_of_alternative_maps=mu, z_against_maps=zmap, p_maps_empirical=np.where(ok, pe, np.nan)))
                T = T[ok].copy()
                T["p_maps"] = 2 * stats.norm.sf(np.abs(T.z_against_maps))
                T["fdr_combined"], T["fdr_maps"] = k16.bh(T.p_combined), k16.bh(T.p_maps)
                if len(mem) <= 3:
                    for i, (n, _) in enumerate(mem):
                        T[f"z_{n.replace('AD-brain-', '')}"] = Z0[i][ok]
                rows.append(T)
                rep = lambda Z: ((np.abs(Z) > 1.96).all(0) & (np.abs(np.sign(Z).sum(0)) == Z.shape[0])).sum(-1)  # noqa: E731
                if len(mem) == 2:
                    r0, rb = float(rep(Z0)), rep(ZB).astype(float)
                    rr = lambda a, b: stats.spearmanr(a, b, nan_policy="omit")[0]  # noqa: E731
                    c_ = rr(Z0[0], Z0[1])
                    cbs = np.array([rr(ZB[0, i], ZB[1, i]) for i in range(min(B, 200))])
                    extra = dict(replicated_pathways=r0, replicated_on_alternative_maps=float(rb.mean()), p_replicated=float((1 + (rb >= r0).sum()) / (1 + B)),
                                 correlation_between_cohorts=float(c_), correlation_on_alternative_maps=float(np.nanmean(cbs)),
                                 p_correlation=float((1 + (cbs >= c_).sum()) / (1 + len(cbs))))
                else:
                    extra = {}
                summ.append(dict(group=lab, config=cid, score=ft, cohorts=len(mem), pathways=len(T), associated_fdr05=int((T.fdr_combined < 0.05).sum()),
                                 map_specific_fdr05=int((T.fdr_maps < 0.05).sum()), associated_and_map_specific=int(((T.fdr_combined < 0.05) & (T.fdr_maps < 0.05)).sum()),
                                 maps=B, **extra))
        self.Pw = pd.concat(rows) if rows else pd.DataFrame()
        self.Ps = pd.DataFrame(summ)
        if len(self.Pw):
            self.Pw["associated_and_map_specific"] = (self.Pw.fdr_combined < 0.05) & (self.Pw.fdr_maps < 0.05)
            self.Pw = self.Pw.sort_values(["group", "config", "score", "associated_and_map_specific", "p_maps"], ascending=[True, True, True, False, True])
        self.tsv(self.Pw, "I1_pathways_calibrated_on_alternative_maps.tsv.gz")
        self.tsv(self.Pw.groupby(["group", "config", "score"]).head(20) if len(self.Pw) else self.Pw, "I1b_top_pathways.tsv")
        self.tsv(self.Ps, "I2_pathway_summary.tsv")

    # ------------------------------------------------------------------------------------------------ W
    def c_power(self):
        S = {}
        for o in _pickles(os.path.join(self.J, "power")):
            if o.get("status") == "ok":
                S.setdefault(o["dataset"], {}).setdefault(o["kind"], []).append(o)
        ds = [n for n in S if {"true", "rewired", "family"} <= set(S[n]) and n in self.main]
        if not ds:
            return
        nm = getattr(self, "power_maps", POWER_MAPS)
        X = {}
        for n in ds:
            for kd in ("rewired", "family"):
                pt = sorted(S[n][kd], key=lambda o: o["lo"])
                for fld in ("full", "few"):
                    for ft in ("pathways", DC):
                        X[(n, kd, fld, ft)] = np.vstack([o[fld][ft] for o in pt])[:nm]
        ds = [n for n in ds if all(len(X[(n, kd, "full", DC)]) == nm for kd in ("rewired", "family"))]
        conf = [n for n in ds if self.confirmatory(n)]
        if not conf:
            return
        rows = []
        conds = pd.DataFrame(S[conf[0]]["true"][0]["conds"], columns=["source", "h", "sim"])
        use = [n for n in conf if len(S[n]["true"][0]["conds"]) == len(conds)]
        hid = {("full", "pathways"): "H1a", ("full", DC): "H1b", ("few", "pathways"): "H2a", ("few", DC): "H2b"}
        for (src, h), g in conds.groupby(["source", "h"]):
            for (fld, ft), hy in hid.items():
                joint = []
                for kd in ("rewired", "family", "both"):
                    ps, one, lv = [], [], []
                    if kd == "both":                 # the decision rule: both kinds of alternative maps are beaten
                        ps, one = list(np.max(joint, axis=0)), [np.nan]
                        lv = [S[n]["true"][0][fld][ft][0, c] for c in g.index for n in use]
                    for c in g.index if kd != "both" else ():
                        T0 = np.array([S[n]["true"][0][fld][ft][0, c] for n in use])
                        TB = np.array([X[(n, kd, fld, ft)][:, c] for n in use])
                        ps.append(k16.global_map_test(T0, TB, use)["p"])
                        one += [k16.map_p(a, b)[0] for a, b in zip(T0, TB)]
                        lv += list(T0)
                    joint.append(ps)
                    rows.append(dict(hypothesis=hy, design="full cohorts" if fld == "full" else f"{FEW_PRIMARY_N} training people", score=ft, alternative=kd, source_of_outcome=src,
                                     liability_explained=h, simulations=len(ps), datasets=len(use), mean_auc_true_map=float(np.nanmean(lv)),
                                     power_global=float(np.mean(np.array(ps) <= 0.05)), power_one_dataset=float(np.nanmean(np.array(one) <= 0.05))))
        self.Pr = pd.DataFrame(rows)
        self.tsv(self.Pr, "J1_power_and_type_I_error.tsv")

    # ------------------------------------------------------------------------------------------------ U
    def c_utility(self):
        rows, dca = [], []
        for n in self.main:
            t = self.atask[n]
            b, tr = self.base.get((n, t)), self._true_oof(n, t)
            if b is None or tr is None or b["kind"] != "binary":
                continue
            pr = {r: b["prob"][r] for r in ("clinical", "miRNAs (log, ridge)", "miRNAs (log, ridge) + clinical") if r in b["prob"]}
            pr.update({k: v for k, v in tr["prob"].items()})
            y = b["y"]
            ok = np.all([np.isfinite(v) for v in pr.values()], axis=0)
            prev = y[ok].mean()
            for r, v in pr.items():
                rows.append(dict(dataset=n, outcome=t, features=r, n=int(ok.sum()), prevalence=float(prev), auc=k16.metric_cols(y[ok], v[ok], "binary"), **k16.calibration(y[ok], v[ok])))
                for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
                    dca.append(dict(dataset=n, outcome=t, features=r, threshold=th, net_benefit=k16.net_benefit(y[ok], v[ok], th),
                                    treat_all=prev - (1 - prev) * th / (1 - th)))
        self.Ut, self.Dc = pd.DataFrame(rows), pd.DataFrame(dca)
        self.tsv(self.Ut, "K1_calibration.tsv")
        self.tsv(self.Dc, "K2_decision_curves.tsv")

    # ------------------------------------------------------------------------------------------------ verdict
    def c_verdict(self):
        ids = list(PLAN16["hypotheses"])
        p = [self.hyp.get(h, {}).get("p_rewired", np.nan) for h in ids]
        pf_ = [self.hyp.get(h, {}).get("p_family", np.nan) for h in ids]
        joint = [max(a, b) if np.isfinite(a) and np.isfinite(b) else np.nan for a, b in zip(p, pf_)]
        ph, pj = k16.holm(p), k16.holm(joint)
        rows = []
        pw = getattr(self, "Pr", pd.DataFrame())
        for h, a, b, c, d in zip(ids, p, ph, joint, pj):
            q = self.hyp.get(h, {})
            power = np.nan
            if len(pw):
                src = "shared targets" if h.endswith("b") else "pathway scores"
                x = pw[(pw.source_of_outcome == src) & (pw.alternative == "both") & (pw.hypothesis == h) & (pw.liability_explained == 0.1)]
                power = float(x.power_global.iloc[0]) if len(x) else np.nan
            enough = (q.get("maps") or 0) >= 20 * len(ids)          # fewer maps cannot reach Holm-corrected significance
            if not np.isfinite(c):
                v = "not tested in this run"
            elif d < 0.05:
                v = "SUPPORTED: target biology"
            elif b < 0.05:
                v = "MAP STRUCTURE ONLY: better than rewired maps, not better than family-permuted maps"
            elif c < 0.05:
                v = "SUGGESTIVE: nominal p < 0.05 against both kinds of maps, not significant after Holm correction"
            elif np.isfinite(power) and power >= 0.8 and enough:
                v = "NOT SUPPORTED, with >= 80 % power for 10 % of liability: target identity adds little here"
            else:
                v = "NOT SUPPORTED (inconclusive: power low, not estimated, or too few maps)"
            rows.append(dict(hypothesis=h, statement=PLAN16["hypotheses"][h], datasets_or_pairs=q.get("datasets"), alternative_maps=q.get("maps"), effect_auc=q.get("effect", np.nan),
                             effect_low=q.get("low", np.nan), effect_high=q.get("high", np.nan), z_against_rewired=q.get("z_rewired"), p_rewired=a, p_family_permuted=q.get("p_family", np.nan),
                             p_both=c, p_both_holm=d, p_rewired_holm=b, p_rewired_sequence_targets=q.get("p_rewired_P2", np.nan), p_family_sequence_targets=q.get("p_family_P2", np.nan),
                             power_at_10_percent_liability=power, verdict=v))
        self.V = pd.DataFrame(rows)
        self.tsv(self.V, "V1_verdict.tsv")
        s = {r["hypothesis"]: ("bio" if r["verdict"].startswith("SUPPORTED") else "fam" if r["verdict"].startswith("MAP") else
                               "neg" if "with >= 80" in r["verdict"] else "open") for r in rows}
        L = ["# What this run supports", "", "Generated from V1_verdict.tsv by rules fixed before the data were analysed.", ""]
        for r in rows:
            if not np.isfinite(r["p_both"]):
                L.append(f"- **{r['hypothesis']}** {r['statement']}: not tested.")
                continue
            e = f" Effect against rewired maps {r['effect_auc']:+.3f} AUC (95 % CI {r['effect_low']:+.3f} to {r['effect_high']:+.3f})." if np.isfinite(r["effect_auc"]) else ""
            sq = f" With sequence-predicted targets: p = {r['p_rewired_sequence_targets']:.3g} (rewired), {r['p_family_sequence_targets']:.3g} (family)." \
                if np.isfinite(r["p_rewired_sequence_targets"]) else ""
            L.append(f"- **{r['hypothesis']}** {r['statement']}: **{r['verdict']}**.{e} p = {r['p_rewired']:.3g} (rewired), {r['p_family_permuted']:.3g} (family-permuted); "
                     f"both, Holm-corrected: {r['p_both_holm']:.3g}.{sq}")
        L += ["", "## Which paper these results support", ""]
        s["H1"] = "bio" if "bio" in (s["H1a"], s["H1b"]) else "fam" if "fam" in (s["H1a"], s["H1b"]) else "neg" if s["H1a"] == s["H1b"] == "neg" else "open"
        s["H2"] = "bio" if "bio" in (s["H2a"], s["H2b"]) else "fam" if "fam" in (s["H2a"], s["H2b"]) else "neg" if s["H2a"] == s["H2b"] == "neg" else "open"
        if s["H3"] == "bio" and s["H4"] == "bio":
            L.append("- Convergence and functional replication hold: the main message can be that different studies find different miRNAs because miRNAs with similar targets "
                     "stand in for each other. Lead with D2, E1 and E2.")
        if s["H2"] == "bio" and s["H1"] != "bio":
            L.append("- Target knowledge helps when people are few and stops mattering in large cohorts: the main message can be how many people the knowledge is worth (C1-C3).")
        if s["H1"] == "bio" and s["H2"] == "bio":
            L.append("- The true target map wins in full and in small cohorts: the main message can be that miRNA effects on disease are organised by target pathways (B1, B2, C2).")
        if s["H1a"] != "bio" and s["H1b"] == "bio" or s["H2a"] != "bio" and s["H2b"] == "bio":
            L.append("- Target biology shows only after degree correction: the usual pathway score is governed by hub miRNAs, and removing that bias is a methodological result of its own.")
        fam_only = "fam" in [s[h] for h in ids] and "bio" not in [s[h] for h in ids]
        if fam_only:
            L.append("- The gain comes from the structure of the map (seed families, diversity of the profiles), not from which genes are targeted. State this explicitly; a family-level score is then the simpler model.")
        if s["H1"] == "neg" and s["H2"] == "neg":
            L.append("- Alternative maps predict as well as the true one, with adequate power: the paper is then a well-powered test showing that miRNA pathway scores gain from "
                     "aggregation and abundance scale rather than from target biology (B2, B4, J1). Do not claim biological interpretability for the predictive pathways.")
        if L[-1] == "":
            L.append("- No pre-specified pattern is met; describe the hypotheses one by one from the table and do not build the title on any of them.")
        L += ["", "Pathway names may be interpreted only where I1 marks them associated_and_map_specific.",
              "ROSMAP NanoString is the discovery cohort of configuration P1; its P1 results are shown but never counted as confirmation."]
        with open(os.path.join(self.out, "VERDICT.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        self.log("verdict: " + "; ".join(f"{r['hypothesis']} {r['verdict'].split(':')[0].split('(')[0].split(',')[0].strip()}" for r in rows))


# ======================================================================================================== figures
COL = {"true": "#0B5FA5", "rewired": "#7A7A7A", "family": "#C77700", "single": "#B8430F", "pca": "#3A8F7B", "adaptive": "#4B2A84", "clinical": "#222222"}
SHORT = [("AD-brain-ROSMAP_NS", "ROSMAP NanoString"), ("AD-brain-ROSMAP_SEQ_new", "ROSMAP sequencing"), ("AD-brain-", "AD brain "), ("serum-dementia-GSE120584", "Dementia serum GSE120584"),
         ("serum-AD-", "AD serum "), ("TCGA-", "TCGA "), ("serum-", "Serum ")]
OUTC = {"AD_vs_CTRL": "AD", "AD_vs_NC": "AD", "late_stage": "late stage", "stage": "stage", "OS_5y": "5-y survival", "PFI_3y": "3-y progression", 
        "cancer_vs_noncancer": "vs no cancer", "cancer_vs_benign": "vs benign", "tumour_vs_normal": "vs normal"}


def short(n, t=None):
    for a, b in SHORT:
        if n.startswith(a):
            n = b + n[len(a):].replace("_", " ")
            break
    return n + (f", {OUTC.get(t, str(t).replace('_', ' '))}" if t else "")


class Figures16(Collect16):
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
                             "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "font.family": "DejaVu Sans"})
        for f in os.listdir(self.F) if os.path.isdir(self.F) else []:
            if f.endswith(".png"):
                os.remove(os.path.join(self.F, f))
        for fn in (self.f_anatomy, self.f_anatomy_dc, self.f_repr, self.f_curves, self.f_few_diff, self.f_worth, self.f_conv, self.f_rep, self.f_port, self.f_batch, self.f_path, self.f_power,
                   self.f_utility, self.f_identity):
            try:
                fn(plt)
            except Exception as e:  # noqa: BLE001
                self.log(f"  figure {fn.__name__} not drawn: {e!r} | {traceback.format_exc()[-400:]}")
            plt.close("all")

    def _save(self, fig, name):
        fig.savefig(os.path.join(self.F, name + ".png"))

    @staticmethod
    def _has(o, a):
        return hasattr(o, a) and isinstance(getattr(o, a), pd.DataFrame) and len(getattr(o, a)) > 0

    def f_anatomy_dc(self, plt):
        self.f_anatomy(plt, DC, "F01b_true_map_vs_alternative_maps_degree_corrected_score")

    def f_anatomy(self, plt, ft="pathways", name="F01a_true_map_vs_alternative_maps_pathway_score"):
        if not self._has(self, "A"):
            return
        A = self.A[(self.A.config == PRIMARY) & (self.A.features == ft) & self.A.analysis_outcome]
        G = self.GA[(self.GA.config == PRIMARY) & (self.GA.features == ft) & (self.GA.scope == "confirmatory")].set_index("alternative")
        ds = A[A.alternative == "rewired"].sort_values(["family", "difference_auc_scale"])
        if not len(ds):
            return
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.19 * (len(ds) + 5) + 0.7), sharey=True, sharex=True)
        fig.subplots_adjust(wspace=0.06)
        for ax, nk in zip(axs, ("rewired", "family")):
            h = A[A.alternative == nk].set_index("dataset").reindex(ds.dataset)
            y = np.arange(len(h))[::-1] + 3
            for i, (n, r) in zip(y, h.iterrows()):
                if not np.isfinite(r.difference_auc_scale):
                    continue
                e = 1.96 * r.se_auc_scale if np.isfinite(r.se_auc_scale) else 0
                ax.plot([r.difference_auc_scale - e, r.difference_auc_scale + e], [i, i], color=COL["true"], lw=1)
                ax.plot(r.difference_auc_scale, i, "o", ms=4, mfc=COL["true"] if r.confirmatory else "white", mec=COL["true"])
            if nk in G.index and np.isfinite(G.loc[nk, "mean_difference_auc"]):
                g = G.loc[nk]
                ax.fill([g.mean_difference_low, g.mean_difference_auc, g.mean_difference_high, g.mean_difference_auc], [1, 1.4, 1, 0.6], color="black")
                ax.text(0.98, 0.5 / (len(ds) + 5), f"global p = {g.p:.3g}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
            ax.axvline(0, color="#999999", lw=0.7)
            ax.set_title(f"True map minus {KIND_LABEL[nk]}")
            ax.set_xlabel("AUC difference")
        axs[0].set_yticks(list(np.arange(len(ds))[::-1] + 3) + [1])
        axs[0].set_yticklabels([short(n, t) for n, t in zip(ds.dataset, ds.outcome)] + ["Mean, confirmatory"])
        axs[0].set_ylim(-0.6, len(ds) + 3)
        self._save(fig, name)

    def f_repr(self, plt):
        if not self._has(self, "RP"):
            return
        h = self.RP[(self.RP.against.str.startswith("best")) & ~self.RP.representation.str.contains("clinical")]
        nul = [KIND_LABEL[k] for k in ("columns", "groups", "rewired", "mirna", "family")]
        order = ["PCA of miRNAs", "seed families"] + [f"pathway score, {x} (P1)" for x in nul] + [f"pathways (P{i})" for i in range(1, 8)] \
            + [f"{DC}, {x} (P1)" for x in nul] + [f"{DC} (P{i})" for i in (1, 2, 3, 5, 6, 7)] + [f"adaptive {DC} (P{i})" for i in (1, 2, 3)]
        h = h.set_index("representation").reindex([o for o in order if o in set(h.representation)])
        if not len(h):
            return
        fig, ax = plt.subplots(figsize=(5.2, 0.24 * len(h) + 0.8))
        y = np.arange(len(h))[::-1]
        for i, (r, q) in zip(y, h.iterrows()):
            c = COL["rewired"] if "," in r or r[:3] in ("PCA", "see") else COL["adaptive"] if r.startswith("adaptive") else COL["true"]
            ax.plot([q.low, q.high], [i, i], color=c, lw=1.2)
            ax.plot(q.mean_difference_auc, i, "s" if c == COL["rewired"] else "o", color=c, ms=5)
        ax.axvline(0, color="#999999", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"pathway score, true targets ({r[-3:-1]})" if r.startswith("pathways") else f"{DC}, true targets ({r[-3:-1]})" if r.startswith(f"{DC} (") else
                            f"miRNAs + {DC} ({r[-3:-1]})" if r.startswith("adaptive") else r for r in h.index])
        ax.set_xlabel("AUC difference to the best single-miRNA model (chosen after the fact)")
        ax.set_title("What the pathway score adds, and what random structure adds")
        self._save(fig, "F02_what_the_gain_is_made_of")

    def f_curves(self, plt):
        if not self._has(self, "Fw"):
            return
        F = self.Fw[(self.Fw.config == PRIMARY) & self.Fw.analysis_outcome].copy()
        F = F[F.score == DC].merge(F[F.score == "pathways"][["dataset", "outcome", "n_train", "true_map"]].rename(columns={"true_map": "pathway_score"}),
                                   on=["dataset", "outcome", "n_train"], how="left")
        fams = [f for f, g in F.groupby("family") if g.n_train.nunique() >= 3]
        if not fams:
            return
        nc = min(3, len(fams))
        nr = int(np.ceil(len(fams) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.3 * nr), squeeze=False)
        fig.subplots_adjust(wspace=0.3, hspace=0.75)
        S = [("best_single_mirna_model", "best single-miRNA model", "single", "s", "--"), ("pca", "PCA of miRNAs", "pca", "^", ":"), ("rewired_mean", "degree-corrected, rewired targets", "rewired", "v", "-."),
             ("family_mean", "degree-corrected, family-permuted", "family", "D", "-."), ("pathway_score", "pathway score of runs 9–15", "adaptive", "P", ":"),
             ("true_map", "degree-corrected, true targets", "true", "o", "-")]
        for ax in axs.ravel()[len(fams):]:
            ax.axis("off")
        for ax, f in zip(axs.ravel(), fams):
            g = F[F.family == f]
            full = g.groupby("n_train").dataset.nunique()
            ns = full.index[full >= max(1, 0.7 * full.max())]
            keep = g[g.n_train.isin(ns)].groupby("dataset").n_train.nunique()
            g = g[g.dataset.isin(keep.index[keep == len(ns)]) & g.n_train.isin(ns)]
            for c, lab, col, mk, ls in S:
                if c in g:
                    v = g.assign(v=[level_scale(a, k) for a, k in zip(g[c], g.kind)]).groupby("n_train").v.mean()
                    ax.plot(v.index, v.values, ls, marker=mk, ms=3.5, lw=1.8 if col == "true" else 1.1, color=COL[col], label=lab)
            ax.set_xscale("log")
            ax.set_xticks(list(ns))
            ax.set_xticklabels([str(int(x)) for x in ns])
            ax.minorticks_off()
            ax.set_title(f"{f}\n{g.dataset.nunique()} dataset{'s' if g.dataset.nunique() != 1 else ''}", fontsize=8)
            ax.margins(0.06)
        for r in range(nr):
            axs[r, 0].set_ylabel("AUC in held-out people")
        for ax in axs.ravel()[:len(fams)]:
            ax.set_xlabel("Training people")
        h, l_ = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.97 if nr > 1 else 1.08))
        self._save(fig, "F03_few_shot_learning_curves")

    def f_few_diff(self, plt):
        if not self._has(self, "GF"):
            return
        G = self.GF[(self.GF.scope == "confirmatory") & (self.GF.n_clusters >= 4)]       # an interval over fewer cohorts says nothing
        cs = [c for c in FEW_CONFIGS if c in set(G.config)]
        fig, axs = plt.subplots(2, len(cs), figsize=(2.4 * len(cs), 4.3), sharey="row", sharex="col", squeeze=False)
        fig.subplots_adjust(wspace=0.08, hspace=0.28)
        name = {"P1": "P1: consensus targets", "P2": "P2: sequence-predicted", "P3": "P3: KEGG"}
        for i, ft in enumerate(("pathways", DC)):
            for ax, c in zip(axs[i], cs):
                for kd, off, mk in (("rewired", 0.97, "o"), ("family", 1.03, "D")):
                    g = G[(G.config == c) & (G.alternative == kd) & (G.score == ft)].sort_values("n_train")
                    if not len(g):
                        continue
                    x, v, sig = (g.n_train * off).values, g.mean_difference_auc.values, (g.p < 0.05).values
                    cc = COL["family"] if kd == "family" else COL["true"]
                    ax.vlines(x, g.mean_difference_low, g.mean_difference_high, color=cc, lw=1)
                    ax.plot(x, v, "-", color=cc, lw=1)
                    ax.plot(x[~sig], v[~sig], mk, mfc="white", mec=cc, ms=4.5)
                    ax.plot(x[sig], v[sig], mk, color=cc, ms=4.5)
                ax.axhline(0, color="#999999", lw=0.7)
                ax.set_xscale("log")
                u = sorted(G[G.config == c].n_train.unique())
                ax.set_xticks(u)
                ax.set_xticklabels([str(int(q)) for q in u], rotation=45)
                ax.minorticks_off()
                if i:
                    ax.set_xlabel("Training people")
                if len(u):
                    ax.set_xlim(min(u) * 0.8, max(u) * 1.25)
                if not i:
                    ax.set_title(name.get(c, c), fontsize=8)
            axs[i, 0].set_ylabel(f"{'Pathway score' if ft == 'pathways' else 'Degree-corrected score'}\nAUC: true minus alternative")
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], color=COL["true"], marker="o", ms=4.5, label="minus rewired targets"), Line2D([], [], color=COL["family"], marker="D", ms=4.5, label="minus family-permuted targets"),
                            Line2D([], [], color="#555555", marker="o", ls="none", ms=4.5, label="global p < 0.05"), Line2D([], [], mfc="white", mec="#555555", marker="o", ls="none", ms=4.5, label="not significant")],
                   loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4)
        self._save(fig, "F04_true_map_advantage_by_training_size")

    def f_worth(self, plt):
        if not self._has(self, "Eq"):
            return
        E = self.Eq[(self.Eq.config == PRIMARY) & (self.Eq.score == DC) & self.Eq.analysis_outcome & (self.Eq.n_train == 30) & (self.Eq.reference == "best single-miRNA model")].sort_values("multiplier")
        if not len(E):
            return
        fig, ax = plt.subplots(figsize=(4.6, 0.18 * len(E) + 0.8))
        y = np.arange(len(E))
        for i, r in zip(y, E.itertuples()):
            ax.plot([r.low, r.high], [i, i], color=COL["true"], lw=1)
            ax.plot(r.multiplier, i, {"exact": "o", "above largest": ">", "below smallest": "<"}[r.status], color=COL["true"], ms=4.5)
        ax.axvline(1, color="#999999", lw=0.7)
        ax.set_xscale("log", base=2)
        t = [x for x in (0.25, 0.5, 1, 2, 4, 8, 16) if E.low.min() * 0.7 <= x <= E.high.max() * 1.4]
        ax.set_xticks(t)
        ax.set_xticklabels([f"{x:g}×" for x in t])
        ax.minorticks_off()
        ax.set_yticks(y)
        ax.set_yticklabels([short(a, b) for a, b in zip(E.dataset, E.outcome)])
        ax.set_xlabel("People a single-miRNA model needs to match\nthe degree-corrected score trained on 30 people\n(multiples of 30; arrows: outside the tested range)")
        ax.set_title("How many people the target knowledge is worth")
        self._save(fig, "F05_people_worth_of_target_knowledge")

    def f_conv(self, plt):
        if not self._has(self, "Cv"):
            return
        T = self.Cv[self.Cv.config == PRIMARY].sort_values(["family", "llr"])
        if "rewired_mean" not in T or not len(T):
            return
        fig, ax = plt.subplots(figsize=(5.4, 0.18 * len(T) + 0.9))
        y = np.arange(len(T))[::-1]
        for i, r in zip(y, T.itertuples()):
            ax.plot(r.rewired_mean, i, "v", color=COL["rewired"], ms=4, label="mean of rewired maps" if i == y[0] else None)
            ax.plot(getattr(r, "family_mean", np.nan), i, "D", color=COL["family"], ms=3.5, label="mean of family-permuted maps" if i == y[0] else None)
            ax.plot(r.llr, i, "o", ms=5, mfc=COL["true"] if r.p_rewired < 0.05 else "white", mec=COL["true"], label="true map (filled: p < 0.05)" if i == y[0] else None)
        ax.set_yticks(y)
        ax.set_yticklabels([short(a, b) for a, b in zip(T.dataset, T.outcome)])
        ax.set_xlabel("Likelihood ratio: effects shared between miRNAs with similar targets")
        g = self.GC[(self.GC.config == PRIMARY) & (self.GC.scope == "confirmatory")].set_index("alternative")
        ax.set_title("Convergence of miRNA effects on shared targets" + (f" (global p = {g.loc['rewired', 'p']:.3g})" if "rewired" in g.index else ""))
        ax.legend(loc="lower right")
        ax.margins(x=0.05)
        self._save(fig, "F06_convergence_of_mirna_effects")

    def f_rep(self, plt):
        if not self._has(self, "Rp"):
            return
        cid = PRIMARY
        T = self.Rp[(self.Rp.config == cid) & self.Rp.large_enough].sort_values(["type", "functional_r_given_coexpression"])
        if not len(T) or "rewired_mean_given_coexpression" not in T:
            return
        rh = min(0.19, 8.6 / len(T))              # never taller than a page
        fig, axs = plt.subplots(1, 2, figsize=(7.2, rh * len(T) + 0.9), sharey=True)
        fig.subplots_adjust(wspace=0.06)
        y = np.arange(len(T))[::-1]
        axs[0].plot(T.same_mirna_r, y, "s", color=COL["single"], ms=4.5)
        axs[0].set_title("Same miRNA in both cohorts")
        axs[0].set_xlabel("Rank correlation of effects, same miRNA")
        for i, r in zip(y, T.itertuples()):
            axs[1].plot([r.rewired_mean_given_coexpression, r.functional_r_given_coexpression], [i, i], color="#CCCCCC", lw=1)
        axs[1].plot(T.rewired_mean_given_coexpression, y, "v", color=COL["rewired"], ms=4, label="rewired maps")
        sig = T.p_rewired_given_coexpression.values < 0.05
        axs[1].plot(T.functional_r_given_coexpression[sig], y[sig], "o", color=COL["true"], ms=5, label="true map, p < 0.05")
        axs[1].plot(T.functional_r_given_coexpression[~sig], y[~sig], "o", mfc="white", mec=COL["true"], ms=5, label="true map, not significant")
        axs[1].set_title("Other miRNAs with similar targets")
        axs[1].set_xlabel("Partial rank correlation given co-expression")
        fig.legend(*axs[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.6, 0.11 - 0.55 / (rh * len(T) + 0.9)), ncol=3)
        for ax in axs:
            ax.axvline(0, color="#999999", lw=0.7)
            ax.margins(x=0.08)
        axs[0].set_yticks(y)
        lab = []
        for r in T.itertuples():
            q = self.pairs[r.pair]
            lab.append(f"{short(q['d1'])} – {short(q['d2'])}, {OUTC.get(q['t1'], q['t1'])}")
        axs[0].set_yticklabels(lab, fontsize=7 if rh > 0.16 else 6)
        axs[0].set_ylim(-0.8, len(T) - 0.2)
        self._save(fig, "F07_functional_replication")

    def f_port(self, plt):
        if not self._has(self, "Pt"):
            return
        T = self.Pt[(self.Pt.config == PRIMARY) & (self.Pt.score == DC)].copy()
        if not len(T) or "rewired_mean" not in T:
            return
        T["what"] = np.where(T.pooled, "pooled other cancers", np.where(T.group == "AD", "Alzheimer's disease cohorts", np.where(T.type == "related tumours", "related tumours", "tumour ↔ serum")))
        lv = lambda c: np.array([level_scale(v, k) for v, k in zip(T[c], T.kind)])  # noqa: E731
        T["y"], T["x1"], T["x2"] = lv("pathways_unchanged"), lv("mirnas_unchanged"), lv("rewired_mean")
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
        fig.subplots_adjust(wspace=0.1)
        sty = {"Alzheimer's disease cohorts": (COL["true"], "o"), "related tumours": (COL["family"], "D"), "tumour ↔ serum": (COL["pca"], "^"), "pooled other cancers": (COL["rewired"], "s")}
        lo = max(0.0, np.nanmin(T[["y", "x1", "x2"]].values) - 0.03)
        hi = min(1.03, np.nanmax(T[["y", "x1", "x2"]].values) + 0.03)
        for ax, x, lab, t in zip(axs, ("x1", "x2"), ("AUC, single miRNAs", "AUC, degree-corrected on rewired targets (mean)"), ("Against single miRNAs", "Against rewired target maps")):
            ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.7)
            for w, (c, mk) in sty.items():
                h = T[T.what == w]
                if len(h):
                    ax.plot(h[x], h.y, mk, color=c, ms=4, alpha=0.8, mew=0, label=f"{w} ({len(h)})")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_xlabel(lab)
            ax.set_title(t)
        axs[0].set_ylabel("AUC, degree-corrected on true targets")
        h, l_ = axs[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2)
        self._save(fig, "F08_portability")

    def f_batch(self, plt):
        if not self._has(self, "Bt") or "loss" not in self.Bt:
            return
        T = self.Bt[(self.Bt.config == PRIMARY) & self.Bt.features.isin(["miRNAs", DC]) & self.Bt.loss.notna()]
        T = T[[self.atask.get(d) == t for d, t in zip(T.dataset, T.outcome)]]
        if not len(T):
            return
        ds = list(dict.fromkeys(T.sort_values(["family", "held_out"]).dataset))
        fig, ax = plt.subplots(figsize=(5.0, 0.24 * len(ds) + 0.9))
        for j, d in enumerate(ds[::-1]):
            for f, off, c, mk in (("miRNAs", 0.16, COL["single"], "s"), (DC, -0.16, COL["true"], "o")):
                r = T[(T.dataset == d) & (T.features == f)]
                if len(r):
                    a, b = level_scale(r.random.iloc[0], r.kind.iloc[0]), level_scale(r.held_out.iloc[0], r.kind.iloc[0])
                    ax.plot([a, b], [j + off] * 2, color=c, lw=1)
                    ax.plot(a, j + off, mk, mfc="white", mec=c, ms=4.5, label=f"{f}, random people" if j == 0 else None)
                    ax.plot(b, j + off, mk, color=c, ms=4.5, label=f"{f}, whole batches / hospitals" if j == 0 else None)
        ax.axvline(0.5, color="#999999", lw=0.7)
        ax.set_yticks(range(len(ds)))
        ax.set_yticklabels([short(d, self.atask[d]) for d in ds[::-1]])
        ax.set_xlabel("AUC within held-out groups")
        ax.set_title("Performance when whole batches or hospitals are held out")
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.5 / (0.24 * len(ds) + 0.9)), ncol=2)
        self._save(fig, "F09_batches_and_hospitals_held_out")

    def f_path(self, plt):
        if not self._has(self, "Pw"):
            return
        T = self.Pw[(self.Pw.group == "AD brain (ROSMAP)") & (self.Pw.score == DC)]
        cs = [c for c in PATH_CONFIGS if c in set(T.config)]
        if not cs:
            return
        fig, axs = plt.subplots(1, min(2, len(cs)), figsize=(7.2, 3.0), squeeze=False)
        fig.subplots_adjust(wspace=0.3)
        for ax, c in zip(axs[0], [x for x in ("P1", "P3", "P2", "P5") if x in cs]):
            h = T[T.config == c]
            s = h.associated_and_map_specific.values
            ax.plot(h.mean_z_of_alternative_maps[~s], h.z_combined[~s], "o", color="#B5B5B5", ms=3, label="other pathways")
            ax.plot(h.mean_z_of_alternative_maps[s], h.z_combined[s], "o", color=COL["true"], ms=4.5, label="associated and map-specific (FDR < 0.05)")
            lim = np.nanmax(np.abs(np.r_[h.z_combined, h.mean_z_of_alternative_maps])) * 1.08
            ax.plot([-lim, lim], [-lim, lim], color="#999999", lw=0.7)
            ax.set_xlabel("Mean z on rewired maps")
            ax.set_ylabel("Combined z, true map")
            ax.set_title({"P1": "Recon3D subsystems", "P3": "KEGG pathways", "P2": "Recon3D, predicted targets", "P5": "GO processes"}[c] + ", AD vs control")
            for r in h[s].sort_values("p_maps").head(4).itertuples():
                ax.annotate(str(r.pathway)[:34], (r.mean_z_of_alternative_maps, r.z_combined), xytext=(4, 3), textcoords="offset points", fontsize=6)
        h, l_ = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=2)
        self._save(fig, "F10_pathway_associations_vs_rewired_maps")

    def f_power(self, plt):
        if not self._has(self, "Pr"):
            return
        P = self.Pr
        fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.6), sharey=True, sharex=True)
        fig.subplots_adjust(wspace=0.1, hspace=0.15)
        sty = {"shared targets": (COL["true"], "o", "-"), "pathway scores": (COL["adaptive"], "P", "-."), "seed families": (COL["family"], "D", "--"), "single miRNAs": (COL["single"], "s", ":")}
        for i, (kd, lab) in enumerate((("rewired", "beats rewired maps"), ("family", "beats family-permuted maps"), ("both", "beats both (decision rule)"))):
            for j, hy in enumerate(("H1a", "H1b", "H2a", "H2b")):
                ax = axs[i, j]
                h = P[(P.hypothesis == hy) & (P.alternative == kd)]
                z = h[h.source_of_outcome == "nothing"]
                for s, (c, mk, ls) in sty.items():
                    g = pd.concat([z, h[h.source_of_outcome == s]]).sort_values("liability_explained")
                    ax.plot(g.liability_explained, g.power_global, ls, marker=mk, ms=4, color=c, lw=1.2, label=f"outcome driven by {s}")
                ax.axhline(0.05, color="#999999", lw=0.7)
                if len(h) and not i:
                    ax.set_title(f"{hy}: {'pathway score' if h.score.iloc[0] == 'pathways' else DC},\n{h.design.iloc[0]}", fontsize=7.5)
                ax.set_ylim(-0.04, 1.04)
                if i == 2:
                    ax.set_xlabel("Liability explained")
            axs[i, 0].set_ylabel(f"Share of simulations:\n{lab}", fontsize=7)
        h, l_ = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=2)
        self._save(fig, "F11_power_of_the_design")

    def f_utility(self, plt):
        if not self._has(self, "Dc"):
            return
        ds = [n for n in self.main if self.D[n]["context"] == "AD" and n in set(self.Dc.dataset)][:4]
        if not ds:
            return
        fig, axs = plt.subplots(1, len(ds), figsize=(2.3 * len(ds) + 0.3, 2.3), squeeze=False)
        fig.subplots_adjust(wspace=0.35)
        S = [("clinical", "clinical", "clinical", "--"), ("miRNAs (log, ridge) + clinical", "miRNAs + clinical", "single", "-."), (f"{DC} + clinical", f"{DC} pathways + clinical", "true", "-")]
        for ax, n in zip(axs[0], ds):
            h = self.Dc[self.Dc.dataset == n]
            for r, lab, c, ls in S:
                g = h[h.features == r]
                ax.plot(g.threshold, g.net_benefit, ls, color=COL[c], lw=1.3, label=lab)
            g = h[h.features == h.features.iloc[0]]
            ax.plot(g.threshold, g.treat_all, ":", color="#999999", lw=1, label="everybody treated")
            ax.axhline(0, color="#999999", lw=0.7)
            ax.set_ylim(-0.05, max(0.05, h.net_benefit.max() * 1.1))
            ax.set_title(short(n), fontsize=8)
            ax.set_xlabel("Threshold probability")
        axs[0, 0].set_ylabel("Net benefit")
        h, l_ = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=4)
        self._save(fig, "F12_decision_curves")

    def f_identity(self, plt):
        if not self._has(self, "Id"):
            return
        h = self.Id[self.Id.status == "ok"]
        if not len(h):
            return
        fig, ax = plt.subplots(figsize=(4.2, 0.35 * len(h) + 0.8))
        y = np.arange(len(h))[::-1]
        ax.plot(h.null_mean, y, "v", color=COL["rewired"], ms=5, label="people shuffled")
        ax.plot(h.match_auc, y, "o", color=COL["true"], ms=6, label="same person")
        ax.axvline(0.5, color="#999999", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{a} – {b} (n = {int(n)})" for a, b, n in zip(h.layer_1, h.layer_2, h.people)])
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(-0.6, len(h) - 0.4)
        ax.set_xlabel("AUC: own profile vs other people's profiles")
        ax.set_title("Do two layers of one person belong together?")
        ax.legend(loc="lower right")
        self._save(fig, "F13_identity_of_layers")


CAPTIONS = {
    "F01a": "Pathway score of runs 9-15, full cohorts, molecular features only: AUC of the true target map minus the mean of the alternative maps, with 95 % intervals over people. "
            "Open circle: discovery cohort, not part of the mean. Diamond: random-effects mean over independent cohorts. Global p: exact test with the same alternative maps in every cohort.",
    "F01b": "The same for the degree-corrected score.",
    "F02": "Mean AUC difference to the best single-miRNA model of each dataset (the best of four, chosen after the fact, which favours the single miRNAs). Squares: representations without the "
           "true target map. Intervals over independent cohorts.",
    "F03": "Learning curves, mean over the datasets of a family that have every training size. Balanced training sets, 20-100 random draws, everybody else is the test set.",
    "F04": "True map minus alternative maps by number of training people; at least four independent cohorts per point; intervals over cohorts.",
    "F05": "Training people a single-miRNA model needs to reach the AUC of the degree-corrected score trained on 30 people; bootstrap intervals over training sets.",
    "F06": "Restricted likelihood ratio of a model in which miRNAs with similar target pathways have similar disease effects, against independent effects; co-expression is accounted for.",
    "F07": "Left: rank correlation of the effects of the same miRNA in two cohorts. Right: effect of a miRNA in one cohort against the effects of other miRNAs with similar targets in the other "
           "cohort (same miRNA, family, cluster and strongly co-expressed miRNAs excluded).",
    "F08": "Models trained in one or several source cohorts and applied unchanged; features rank-normalised within each cohort without using the outcome.",
    "F09": "Five-fold cross-validation with random people or with whole batches (ROSMAP) or hospitals (TCGA tissue source sites) held out; five repetitions.",
    "F10": "Pathway associations with AD in ROSMAP, both cohorts combined, against the mean of the same association on rewired target maps.",
    "F11": "Outcomes simulated on the real miRNA data. Lines for single miRNAs and seed families show false claims of target biology; the bottom row is the decision rule of this study.",
    "F12": "Decision curves from out-of-fold probabilities. Case-control sampling: net benefit does not transfer to other prevalences.",
    "F13": "Profile of one layer predicted from another layer in other people and compared with the measured profiles of everybody.",
}
REPORT = [
    ("1. Datasets, configurations, maps", ["A0_datasets.tsv", "A1_configurations.tsv", "A2_target_maps.tsv", "A3_batches_and_technical_variables.tsv", "A5_rewired_map_check.tsv"]),
    ("2. Full cohorts: true map vs alternative maps (H1)", ["B2_global_tests_full_cohorts.tsv", "B4_representations_vs_single_mirnas.tsv", "B5b_logistic_learners_summary.tsv"]),
    ("3. Few people (H2)", ["C2_global_tests_few_shot.tsv", "C3_people_worth_of_target_knowledge.tsv"]),
    ("4. Convergence of miRNA effects (H3)", ["D1_outcome_variance_explained_by_mirnas.tsv", "D3_global_tests_convergence.tsv"]),
    ("5. Functional replication (H4)", ["E1_functional_replication_pairs.tsv", "E2_global_tests_functional_replication.tsv"]),
    ("6. Portability (H5)", ["F1_models_applied_unchanged_in_another_cohort.tsv", "F3_global_tests_portability.tsv"]),
    ("7. Batches, hospitals, integrity, adjustment", ["G2_hold_out_summary.tsv", "H1_do_layers_of_one_person_match.tsv", "H2_adjusted_for_cell_composition_and_technical_variables.tsv",
                                                    "H3_age_and_sex_matched_pairs.tsv"]),
    ("8. Pathways", ["I2_pathway_summary.tsv", "I1b_top_pathways.tsv"]),
    ("9. Power and type I error", ["J1_power_and_type_I_error.tsv"]),
    ("10. Calibration", ["K1_calibration.tsv"]),
]


class Study16(Figures16):
    def report(self):
        L = [f"# miRBurden decisive study (v{VERSION})", ""]
        v = os.path.join(self.out, "VERDICT.md")
        if os.path.exists(v):
            L += [open(v).read(), ""]
        L += ["## Analysis plan", "", "```", json.dumps(PLAN16, indent=1), "```"]
        for title, files in REPORT:
            L += ["", f"## {title}"]
            for f in files:
                p = os.path.join(self.T, f)
                try:
                    d = pd.read_csv(p, sep="\t")
                except Exception:  # noqa: BLE001
                    d = pd.DataFrame()
                L += ["", f"### {f}", ""] + (["_not produced in this run_"] if not len(d) else ["```", d.head(80).round(4).to_string(index=False), "```"])
        figs = sorted(f for f in os.listdir(self.F) if f.endswith(".png")) if os.path.isdir(self.F) else []
        L += ["", "## Figures", ""] + [f"- `{f}`: {CAPTIONS.get(f.split('_')[0], '')}" for f in figs]
        L += ["", "## Run", "", "```", json.dumps({k: v for k, v in self.summary.items()}, indent=1, default=str), "```"]
        with open(os.path.join(self.out, "REPORT_decisive.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        self._summary()

    def _summary(self):
        with open(os.path.join(self.out, "summary_decisive.json"), "w") as fh:
            json.dump(self.summary, fh, indent=1, default=str)

    def interim(self):
        """Tables, figures and an archive of what is finished, so a job stopped by the queue still leaves a result."""
        self.collect()
        self.figures()
        self.report()
        z = os.path.join(self.cfg["project"], "miRBurden_decisive_interim.zip")
        mb.package(self.out, z, [], self.log)

    def step(self, name, fn):
        self.log(f"===== DECISIVE STUDY STEP {name} =====")
        t0 = time.time()
        e0 = sum(v.get("errors", 0) for v in self.summary.get("jobs", {}).values())
        try:
            fn()
            n = sum(v.get("errors", 0) for v in self.summary.get("jobs", {}).values()) - e0
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)" + (f", {n} jobs with errors" if n else "")
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")
        self._summary()

    def run(self):
        t0 = time.time()
        must = ("load", "sequencing_correction", "prepare", "outcomes", "maps")
        steps = (("load", self.load), ("sequencing_correction", self.seqfix), ("prepare", self.prepare), ("outcomes", self.outcomes), ("maps", self.maps),
                 ("anatomy_primary", self.anatomy_primary), ("few_shot", self.few_shot), ("convergence", self.convergence), ("replication", self.replication),
                 ("interim_results", self.interim), ("robustness_and_integrity", self.robustness), ("portability", self.portability), ("pathways", self.pathway_maps),
                 ("power", self.power), ("anatomy_other", self.anatomy_other), ("learners", self.learners), ("collect", self.collect), ("figures", self.figures),
                 ("report", self.report))
        for name, fn in steps:
            self.step(name, fn)
            if name in must and str(self.summary["steps"].get(name, "")).startswith("FAILED") and name != "sequencing_correction":
                self.log(f"step {name} is required; the run stops here")
                break
        bad = [k for k, v in self.summary.get("steps", {}).items() if str(v).startswith("FAILED")]
        errs = {k: v["errors"] for k, v in self.summary.get("jobs", {}).items() if v.get("errors")}
        self.summary["stages_with_job_errors"] = errs or "none"
        self.summary["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        self.log(f"decisive study finished in {(time.time() - t0) / 3600:.2f} h; failed steps: {bad or 'none'}; stages with job errors: {errs or 'none'}; collection errors: {self.summary.get('collect_errors', 'none')}")
        self.report()
        return 1 if bad or errs or self.summary.get("collect_errors") else 0


# ======================================================================================================== self-test
def _toy_maps(rng, keys, ng, strength=6.0):
    """Synthetic target map: 14 miRNA modules that prefer 14 gene modules; members of a seed family share a module."""
    fam = [k16.key_family(k) for k in keys]
    fm = {f: int(rng.integers(0, 14)) for f in dict.fromkeys(fam)}
    gm = rng.integers(0, 14, ng)
    rows = []
    for f in fam:
        w = np.where(gm == fm[f], strength, 1.0)
        rows.append(np.sort(rng.choice(ng, int(np.clip(rng.lognormal(3.4, 0.7), 8, 400)), replace=False, p=w / w.sum())))
    return rows, gm, fam


class Toy16(Study16):
    """The complete study on synthetic cohorts with a known answer; every step, table and figure runs exactly as on the real data."""
    STRUCTURED = True                         # False: effects of single miRNAs replicate between cohorts but do not follow shared targets

    def load(self):
        rng = np.random.default_rng(16)
        nk, ng = 150, 1500
        keys = [f"mir-{1400 + i}" for i in range(110)] + ["mir-20a", "mir-20b", "mir-93", "mir-106b", "mir-17", "mir-30a", "mir-30b", "mir-30c", "mir-30d", "mir-29a", "mir-29b", "mir-29c",
                                                         "let-7a", "let-7b", "let-7c", "let-7d", "mir-15a", "mir-16", "mir-195", "mir-497", "mir-23a", "mir-27a", "mir-24", "mir-221", "mir-222",
                                                         "mir-34a", "mir-34c", "mir-449a", "mir-19a", "mir-19b", "mir-92a", "mir-25", "mir-32", "mir-96", "mir-183", "mir-182", "mir-26a", "mir-26b", "mir-10a", "mir-10b"]
        genes = np.array([f"G{i:04d}" for i in range(ng)])
        rows, gm, fam = _toy_maps(rng, keys, ng)
        df = lambda R: pd.DataFrame(dict(mkey=np.repeat(keys, [len(r) for r in R]), gene=genes[np.concatenate(R)]))  # noqa: E731
        sub = [np.sort(rng.choice(r, max(5, int(0.6 * len(r))), replace=False)) for r in rows]
        pred = [np.unique(np.r_[rng.choice(r, max(4, int(0.5 * len(r))), replace=False), rng.integers(0, ng, 15)]) for r in rows]
        from types import SimpleNamespace
        self.eng = SimpleNamespace(src={"consensus_mtb_tarbase": df(rows), "tarbase_all": df(rows), "mtb_toy_strong": df(sub), "targetscan": df(pred)},
                                   loeuf=pd.Series(rng.random(ng), index=genes), newest_mtb="toy", family={})
        self.sources = ["mtb_toy_strong"]
        self.canon = {k: k for k in keys}
        gs = []
        for coll, n, size in (("KEGG", 45, 30), ("RECON3D", 35, 30), ("GOBP", 60, 25)):
            for i in range(n):
                m = np.where(gm == i % 14)[0]
                g = np.r_[rng.choice(m, min(len(m), int(0.8 * size)), replace=False), rng.integers(0, ng, int(0.2 * size))]
                gs.append(dict(collection=coll, name=f"{coll} group {i} (module {i % 14})", genes=tuple(sorted(set(genes[g])))))
        self.gs = pd.DataFrame(gs)
        self.gs["size"] = self.gs.genes.map(len)
        A = np.zeros((nk, ng))
        for i, r in enumerate(rows):
            A[i, r] = 1.0 / len(r)
        U = A @ np.column_stack([(gm == j).astype(float) for j in range(14)])
        U = (U - U.mean(1, keepdims=True))
        if not self.STRUCTURED:
            U = U[rng.permutation(nk)]
        # effects shared by miRNAs with the same targets; independent for every disease
        eff = lambda: (lambda u: u / u.std())(U @ rng.normal(size=14))  # noqa: E731
        base = rng.normal(4, 1.2, nk)
        load_ = rng.normal(0, 0.5, (6, nk))

        def cohort(n, u, platform, sd=0.7, shift=None):
            L = base + (0 if shift is None else shift) + rng.normal(size=(n, 6)) @ load_ + rng.normal(0, sd, (n, nk))
            Z = (L - L.mean(0)) / L.std(0)
            g = Z @ u
            g = (g - g.mean()) / g.std()
            X = pd.DataFrame(np.exp(L), columns=keys, index=[f"{platform}{i}" for i in range(n)])
            return X, g
        raw = []
        uad = eff()
        ids = np.array([f"R{i:05d}" for i in range(520)])
        L_ = pd.DataFrame(rng.normal(5, 1, (520, ng + 40)), index=ids, columns=list(genes) + sorted(set(" ".join(CELL_MARKERS.values()).split()))[:40]).astype(np.float32)
        for nm, sel in (("ROSMAP_NS", np.arange(0, 260)), ("ROSMAP_SEQ_new", np.arange(260, 470)), ("ROSMAP_SEQ_all", np.arange(180, 470))):
            n = len(sel)
            X, g = cohort(n, uad, nm, shift=rng.normal(0, 0.5, nk))
            lat = X.apply(np.log).values @ rng.normal(size=(nk, 30)) / 12
            L_.iloc[sel, :30] = (lat + rng.normal(0, 0.8, lat.shape)).astype(np.float32)
            y = (0.75 * g + rng.normal(0, 1, n) > 0).astype(float)
            P = pd.DataFrame(dict(age_death=85 + 2 * y + rng.normal(0, 5, n), female=rng.integers(0, 2, n).astype(float), pmi=rng.gamma(4, 2, n)), index=X.index)
            C = P[["age_death", "female", "pmi"]].reset_index(drop=True)
            sp_ = [("AD_vs_CTRL", "binary", np.arange(n), y, C), ("mmse_lv", "continuous", np.arange(n), 25 - 4 * y - 2 * g + rng.normal(0, 3, n), C)]
            raw.append(dict(name=f"AD-brain-{nm}", context="AD", tissue="brain", X=X, P=P, specs=sp_, indiv=ids[sel], mrna=None, rppa=None))
        X, g = cohort(44, uad, "G", shift=rng.normal(0, 0.5, nk))
        y = (g + rng.normal(0, 1, 44) > 0).astype(float)
        raw.append(dict(name="AD-brain-GSE354056", context="AD", tissue="brain", X=X, P=pd.DataFrame(index=X.index), indiv=np.asarray(X.index),
                        specs=[("AD_vs_CTRL", "binary", np.arange(44), y, pd.DataFrame(index=range(44)))], mrna=None, rppa=None))
        X, g = cohort(320, uad, "S", shift=rng.normal(0, 0.6, nk))
        y = (0.6 * g + rng.normal(0, 1, 320) > 0).astype(float)
        P = pd.DataFrame(dict(age=75 + 3 * y + rng.normal(0, 6, 320), female=rng.integers(0, 2, 320).astype(float)), index=X.index)
        raw.append(dict(name="serum-dementia-GSE120584", context="AD", tissue="serum", X=X, P=P, specs=[("AD_vs_NC", "binary", np.arange(320), y, P[["age", "female"]])], mrna=None, rppa=None))
        ucan = {o: eff() for o in ("lung", "kidney")}
        for c, o in (("LUAD", "lung"), ("LUSC", "lung"), ("KIRC", "kidney"), ("KIRP", "kidney"), ("BRCA", "x")):
            n = 200
            u = ucan.get(o, None)
            u = eff() if u is None else u
            X, g = cohort(n, u, f"{c}_")
            late = (0.6 * g + rng.normal(0, 1, n) > 0.3).astype(float)
            idx = [f"TCGA-{'ABCDEFGHJK'[i % 10]}{i % 7}-{i:04d}-01" for i in range(n)]
            norm = [f"{i[:12]}-11" for i in idx[:45]]
            Xn, _ = cohort(45, u, "N")
            Xn = Xn * np.exp(-0.5 * u)
            Xa = pd.concat([X, Xn])
            Xa.index = idx + norm
            tum = np.r_[np.ones(n), np.zeros(45)]
            P = pd.DataFrame(dict(age=rng.normal(62, 9, n + 45), female=rng.integers(0, 2, n + 45).astype(float), tumour=tum), index=Xa.index)
            t_ = rng.exponential(1500 * np.exp(-0.3 * np.r_[g, np.zeros(45)]))
            raw.append(dict(name=f"TCGA-{c}", context=c, tissue="tumour", X=Xa, P=P, mrna=None, rppa=None,
                            specs=[("tumour_vs_normal", "binary", np.arange(n + 45), tum, P[["age", "female"]]), ("late_stage", "binary", np.arange(n), late, P[["age", "female"]][:n]),
                                   ("OS", "survival", np.arange(n), np.column_stack([t_[:n], (rng.random(n) < 0.6).astype(float)]), P[["age", "female"]][:n])]))
        ctrl, _ = cohort(150, uad, "ctl", shift=np.full(nk, 0.3))
        for nm, ctxs, o in (("lung_cancer", "LUAD+LUSC", "lung"), ("breast_cancer", "BRCA", "x"), ("gastric", "STAD", "y"), ("bladder", "BLCA", "z")):
            u = ucan.get(o)
            u = eff() if u is None else u
            X, g = cohort(160, u, nm, shift=np.full(nk, 0.3))
            st = np.where(0.6 * g + rng.normal(0, 1, 160) > 0, 3.0, 2.0)
            Xa = pd.concat([X * np.exp(0.12 * u), ctrl])
            ca = np.r_[np.ones(160), np.zeros(150)]
            P = pd.DataFrame(dict(age=rng.normal(64, 9, 310), female=rng.integers(0, 2, 310).astype(float)), index=Xa.index)
            raw.append(dict(name=f"serum-{nm}", context=ctxs, tissue="serum", X=Xa, P=P, mrna=None, rppa=None,
                            specs=[("cancer_vs_noncancer", "binary", np.arange(310), ca, P[["age", "female"]]), ("late_stage", "binary", np.arange(160), (st >= 3).astype(float), P[["age", "female"]][:160])]))
        self.raw = raw
        self.role = {"AD-brain-ROSMAP_SEQ_all": "omics", "AD-brain-GSE354056": "external"}
        m15._X15["external_names"] = {"AD-brain-GSE354056"}
        m15._X15["covnames"] = {}
        self._L = L_
        sa = raw[2]
        self.C = [dict(short="ROSMAP_SEQ_all", indiv=sa["indiv"], X=sa["X"], P=sa["P"])]
        meta = os.path.join(self.PRIV, "toy_ns_meta.csv")
        pd.DataFrame(dict(individualID=raw[0]["indiv"], batch=[f"{i // 12}{'ABCDEFGHIJKL'[i % 12]}" for i in range(260)], detected_fraction=rng.random(260), pos_factor=rng.random(260))).to_csv(meta, index=False)
        self.ns_info = dict(meta=meta)
        self.qc = dict(seq_technical=pd.DataFrame(dict(rin=rng.normal(7, 1, 520), batch_plate=[f"plate{i % 9}" for i in range(520)], library_total_reads=rng.lognormal(14, 0.3, 520)), index=ids))

    def seqfix(self):
        self.log("synthetic data: no sequencing correction")


def selftest16(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(16)
    res = {}
    from sklearn.linear_model import Ridge
    # closed-form ridge and its leave-one-out predictions
    for n, p in ((60, 20), (40, 90)):
        X = rng.normal(size=(n, p))
        y = X[:, 0] + rng.normal(size=n)
        Xt = rng.normal(size=(15, p))
        z = k16.fit_z(X)
        Z, Zt = k16.apply_z(X, z), k16.apply_z(Xt, z)
        pr, inf = k16.ridge_blocks([Z], [Zt], y)
        res[f"ridge_equals_sklearn_{n}x{p}"] = np.allclose(pr, Ridge(alpha=inf["lam"] * p).fit(Z, y).predict(Zt), atol=1e-8)
        loo = [Ridge(alpha=inf["lam"] * p).fit(np.delete(Z, i, 0), np.delete(y, i)).predict(Z[i:i + 1])[0] for i in range(n)]
        res[f"leave_one_out_exact_{n}x{p}"] = np.allclose(loo, inf["loo"], atol=1e-8)
    Y = (rng.random((60, 5)) < 0.5).astype(float)
    F = rng.normal(size=(60, 25))
    F = F - F.mean(0)
    G = rng.normal(size=(9, 25))
    res["ridge_many_outcomes_equals_single"] = np.allclose(_multi_ridge(F, Y, G), np.column_stack([k16.ridge_blocks([F], [G], Y[:, j])[0] for j in range(5)]), atol=1e-8)
    # alternative maps
    keys = [f"mir-{i}" for i in range(100, 180)] + ["mir-20a", "mir-20b", "mir-93", "mir-17", "mir-30a", "mir-30b", "mir-30c", "let-7a", "let-7b", "let-7c"]
    rows, gm, fam = _toy_maps(rng, keys, 900)
    vals = [np.full(len(r), 1.0) for r in rows]
    A = k16.to_csr(rows, vals, 900)
    B = k16.rewired_map(rows, vals, 900, np.random.default_rng(1), SWEEPS)
    res["rewiring_keeps_targets_per_mirna"] = np.array_equal(np.diff(A.indptr), np.diff(B.indptr))
    res["rewiring_keeps_mirnas_per_gene"] = np.array_equal(np.asarray(A.sum(0)), np.asarray(B.sum(0))) and B.data.max() == 1.0
    ex = np.minimum(1, np.outer(np.diff(A.indptr), np.asarray(A.sum(0)).ravel()) / A.nnz)[A.nonzero()].mean()
    res["rewiring_reaches_chance_overlap"] = abs(A.multiply(B).nnz / A.nnz - ex) < 0.03
    fm = np.array(fam)
    q = k16.permuted_families(fm, np.diff(A.indptr), np.random.default_rng(2))
    f20 = np.where(fm == "mir-17")[0]
    res["family_permutation_keeps_families_together"] = len(set(fm[q[f20]])) == 1 and (q != np.arange(len(q))).mean() > 0.5
    res["mirna_permutation_is_a_permutation"] = np.array_equal(np.sort(k16.permuted_keys(np.diff(A.indptr), rng)), np.arange(len(fm)))
    # standard errors
    y = (rng.random(300) < 0.4).astype(int)
    a, b = y + rng.normal(size=300), 0.6 * y + rng.normal(size=300)
    I = k16.influence(y, np.column_stack([a, b]), "binary")
    res["difference_se_equals_delong"] = np.allclose(k16.influence_se(y, I[:, 0] - I[:, 1], "binary"), m9.delong(y, a, b)[1], rtol=1e-6)
    # global test: correct error rate with datasets that share people, and power
    ps = []
    for _ in range(300):
        c = rng.normal(size=100)
        T = 0.7 * c + rng.normal(size=(6, 100))
        ps.append(k16.global_map_test(T[:, 0], T[:, 1:], ["a", "a", "a", "b", "c", "d"])["p"])
    res["global_test_error_rate_with_dependent_datasets"] = 0.02 <= np.mean(np.array(ps) <= 0.05) <= 0.09
    T = rng.normal(size=(6, 200))
    T[:, 0] += 1.5
    res["global_test_finds_shared_effect"] = k16.global_map_test(T[:, 0], T[:, 1:], list("abcdef"))["p"] < 0.02
    m = k16.random_effects([0.02, 0.03, 0.01, 0.025], [0.01, 0.01, 0.01, 0.01])
    res["random_effects_interval_sensible"] = 0.01 < m["mean"] < 0.03 and m["low"] < m["mean"] < m["high"]
    # convergence and functional replication
    Sc = sp.csr_matrix(np.array([np.isin(np.arange(900), rng.choice(np.where(gm == j % 14)[0], 40)) for j in range(42)], float))
    W, ok = k16.pathway_weights(A, np.ones(900), Sc)
    R = k16.target_similarity(W[:, ok])
    res["similarity_is_positive_semidefinite"] = np.linalg.eigvalsh(R).min() > -1e-8 and np.allclose(np.diag(R), 1)
    RB = []
    for i in range(39):
        Wb, okb = k16.pathway_weights(k16.rewired_map(rows, vals, 900, np.random.default_rng(50 + i), 30), np.ones(900), Sc)
        RB.append(k16.target_similarity(Wb[:, okb]))
    M = len(keys)
    hit = dict(shared=0, independent=0)
    fr = dict(shared=0, independent=0)
    L = np.linalg.cholesky(R + 1e-6 * np.eye(M))
    e = np.eye(M, dtype=bool)
    for s in range(20):
        Z = rng.normal(size=(200, M)) + rng.normal(size=(200, 4)) @ rng.normal(size=(4, M)) * 0.4
        Z = (Z - Z.mean(0)) / Z.std(0)
        for lab in hit:
            u = (L if lab == "shared" else np.eye(M)) @ rng.normal(size=M)
            g = Z @ u
            yy = 0.8 * g / g.std() + rng.normal(size=200)
            Pz = k16.reml_setup(Z, yy)
            bs = k16.reml_profile(Pz, np.eye(M))
            t0 = k16.convergence_scan(Pz, R, (0, 0.5, 1.0), bs)["llr"]
            hit[lab] += k16.map_p(t0, [k16.convergence_scan(Pz, r, (0, 0.5, 1.0), bs)["llr"] for r in RB])[0] <= 0.05
            z1, z2 = u / u.std() + rng.normal(0, 1.3, M), u / u.std() + rng.normal(0, 1.3, M)
            fr[lab] += k16.map_p(k16.functional_replication(z1, z2, R, e)[0], [k16.functional_replication(z1, z2, r, e)[0] for r in RB])[0] <= 0.05
    res["convergence_detected_when_present"] = hit["shared"] >= 14
    res["convergence_not_claimed_when_absent"] = hit["independent"] <= 4
    res["functional_replication_detected_when_present"] = fr["shared"] >= 14
    res["functional_replication_not_claimed_when_absent"] = fr["independent"] <= 4
    P0 = k16.reml_setup(Z, Z @ rng.normal(size=M) / np.sqrt(M) + rng.normal(size=200))
    res["variance_explained_near_truth"] = 0.2 < k16.reml_profile(P0, np.eye(M))[1] < 0.8
    # scales use training people only
    c = dict(L=np.log2(np.exp(rng.normal(3, 1, (100, M))) + 1), X=np.exp(rng.normal(3, 1, (100, M))))
    sc = dict(S=c["X"] @ W[:, ok], W=None, ok=np.where(ok)[0])
    tr = np.arange(100) < 70
    f1 = fold_features(c, sc, tr, ~tr)[0]
    sc2 = dict(sc, S=sc["S"].copy())
    sc2["S"][70:] *= 7
    res["training_features_ignore_test_people"] = np.allclose(f1, fold_features(c, sc2, tr, ~tr)[0])
    # learning curves, utility, matching, batches
    v, st = k16.equivalent_n([10, 20, 40, 80], [0.5, 0.6, 0.7, 0.8], 0.65)
    res["equivalent_people"] = abs(v - 20 * np.sqrt(2)) < 1e-9 and st == "exact"
    pr = 1 / (1 + np.exp(-rng.normal(size=4000)))
    yy = (rng.random(4000) < pr).astype(float)
    cal = k16.calibration(yy, pr)
    res["calibration_of_true_probabilities"] = abs(cal["calibration_slope"] - 1) < 0.15 and abs(cal["calibration_intercept"]) < 0.12
    age = rng.normal(80, 6, 400)
    yb = (rng.random(400) < 1 / (1 + np.exp(-(age - 80) / 4))).astype(int)
    mp_ = k16.matched_pairs(yb, age, np.zeros(400), 2.0)
    res["matching_removes_the_age_difference"] = len(mp_) > 50 and abs((age[mp_[:, 0]] - age[mp_[:, 1]]).mean()) < 0.5 and len(set(mp_[:, 1])) == len(mp_)
    res["cartridge_from_almost_unique_labels"] = len(set(clean_batch([f"{i // 12}{'ABCDEFGHIJKL'[i % 12]}" for i in range(240)]))) == 20
    La = rng.normal(size=(150, 60)) @ rng.normal(size=(60, 60)) * 0.2
    Lb = La @ rng.normal(size=(60, 40)) * 0.3 + rng.normal(0, 1, (150, 40))
    res["identity_check_finds_matching_layers"] = cross_match(La, Lb, 1)[0] > 0.7
    res["identity_check_is_null_for_shuffled_people"] = abs(cross_match(La, Lb[rng.permutation(150)], 1)[0] - 0.5) < 0.12
    res = {k: bool(v) for k, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_decisive.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"decisive-study self-test {'PASSED' if res['passed'] else 'FAILED'}: {sum(res.values()) - res['passed']} of {len(res) - 1} checks passed"
        + ("" if res["passed"] else "; failed: " + ", ".join(k for k, v in res.items() if not v)))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest", help="statistics against known answers")
    a.add_argument("--out", required=True)
    t = sub.add_parser("toy", help="the complete study on synthetic cohorts")
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--scale", type=float, default=0.06)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    b.add_argument("--project", required=True)
    b.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "selftest":
        r = selftest16(args.out, mb.Log(os.path.join(args.out, "selftest_decisive.log")))
        rate = ("error_rate", "convergence_", "functional_", "variance_", "calibration_", "identity_", "matching_", "finds_")
        exact = [k for k, v in r.items() if k != "passed" and not v and not any(x in k for x in rate)]
        return 0 if r["passed"] else 3 if exact else 2      # 3: an exact numerical identity is violated, 2: a simulated rate is off
    if args.cmd == "toy":
        os.makedirs(os.path.join(args.out, "genesets"), exist_ok=True)
        log = mb.Log(os.path.join(args.out, "results", "analysis_decisive.log"))
        cfg = dict(project=args.out, out_dir4=os.path.join(args.out, "results"), private_dir4=os.path.join(args.out, "private"), geneset_dir=os.path.join(args.out, "genesets"),
                   workers=args.workers, decisive_scale=args.scale)
        return Toy16(cfg, log).run()
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_decisive")
    os.makedirs(out_dir, exist_ok=True)
    plan = os.path.join(out_dir, "analysis_plan_decisive.json")
    if not os.path.exists(plan):                  # the plan of the first submission stays; a re-submission cannot change it silently
        with open(plan, "w") as fh:
            json.dump(dict(PLAN16, configurations=[(c, d, "|".join(k), n) for c, d, k, n in CONFIGS], frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    log = mb.Log(os.path.join(out_dir, "analysis_decisive.log"))
    log(f"miRBurden decisive study, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_decisive")
    for ov in ("config_phase2_overrides.json", "config_decisive_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    return Study16(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
