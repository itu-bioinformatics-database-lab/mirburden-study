#!/usr/bin/env python
"""
miRBurden: the complete study in one run (v15). Every miRNA cohort is analysed together, with one analysis plan, one
set of person-level folds per outcome and no information from a test person in any model, weight, selection or scale.

DATA (all loaded together; individual-level files never leave results/private_paper)
  AD brain: ROSMAP NanoString (all 702 arrays, nCounter QC, mapped to people), ROSMAP small RNA-seq (people not on
    NanoString form the independent sequencing cohort; all sequenced people are used for the multi-omics layer),
    GEO brain cohorts (GSE354056 in cross-validation; cohorts too small for 10-fold CV are external validation only)
  AD serum: GSE120584 (AD, MCI, DLB, VaD vs normal cognition)
  cancer tissue: TCGA PanCanAtlas (every cancer type with >= 60 tumours; tumours and normals of one patient in one fold)
  cancer serum: GSE211692 (13 cancers vs non-cancer and vs benign disease)
SEQUENCING CORRECTION  candidate recipes (normalisation CPM / TMM / RLE x miRNA filter none / detection / MirGeneDB /
  technical / all x technical residualisation) scored on outcome-free technical criteria only (dependence on library size,
  share of the main expression axes explained by technical variables, agreement with NanoString in the people on both
  platforms, split-half reproducibility of the miRNA correlation structure); the recipe with the best mean rank is applied
  to every sequencing cohort with counts; performance before and after the correction is reported
SCORE   S_iP = method( x_i , W_mP ),  W_mP = sum_{g in P} w_g T_mg; every data-dependent quantity of a score (LOGSUM
  medians, z-score means and SDs, PLAGE loadings, DATA weights) is estimated in the training people of each fold
  group 1 (formula components): target database (miRTarBase versions, strong / all evidence and single lab-method tiers:
    reporter, western, qPCR, CLIP, expression; DIANA-TarBase all / low / high / neural; consensus) x gene groups (KEGG,
    GO BP / MF / CC, Recon3D, Human-GEM) x gene weight (UNIFORM, EXPRESSION, CONSTRAINT, CRISPR, PRIOR, ENGAGEMENT) x
    scoring (SUM, LOGSUM, ZSUM, ZIDF, PLAGE)
  group 2 (designed from what group 1 showed): target dilution (alpha 0.5 / 1), evidence-weighted targets, outcome-specific
    DATA weights (training people only), pathway-specific scores, pathway-structured ridge (PSR), late fusion
STAGES  outcome -> screen -> selection (cross-fitted, leave-dataset-out, disease family) -> 15 learners on the frozen panel
  -> nested-tuned models -> best algorithm per dataset / family / overall (selection-free) -> every outcome (classification,
  regression, Cox) with clinical covariates alone and in combination -> pathway concordance between cohorts and diseases
  -> individual level -> ROSMAP multi-omics (proteins, metabolites) -> learning curves, robustness, transfer, external
  cohorts, biology -> tables, figures, report in one archive
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import glob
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
import mirburden3_core as c3  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
import mirburden10 as m10  # noqa: E402
import mirburden11 as m11  # noqa: E402
import mirburden12 as m12  # noqa: E402
import mirburden13 as m13  # noqa: E402
import mirburden14 as m14  # noqa: E402
from mirburden14 import ckey, cparse, metric, tfit, zfit  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "15.0.0"
SEED = 20261224
_R = m9._R
_safe = m14._safe
LEARNER_TYPE = {"LR_L2": "penalised linear", "LR_L1": "penalised linear", "ElasticNet": "penalised linear",
                "LDA_shrink": "discriminant", "SVM_linear": "linear SVM", "SVM_RBF": "kernel SVM", "kNN": "nearest neighbours",
                "NaiveBayes": "naive Bayes", "RF": "bagged trees", "ExtraTrees": "bagged trees", "XGBoost": "boosted trees",
                "HistGB": "boosted trees", "MLP": "neural network", "Stacking": "ensemble", "SoftVoting": "ensemble"}
PANEL_FAMS = ["clinical", "miRNAs", "miRNAs + clinical", "pathways", "pathways + clinical"]
SEQ_MIN_KEYS = 60
EXTERNAL_MIN_CLASS = 5
N_RAND_CONC = 20
PLAN15 = {
    "version": VERSION, "seed": SEED,
    "aim": "an individual-level miRNA pathway score: which construction works, with which learners, in which diseases and tissues; "
           "what it adds to clinical data and to single miRNAs; what biology it carries",
    "cohorts": "AD brain (ROSMAP NanoString all arrays after QC; ROSMAP sequencing; GEO), AD serum (GSE120584), cancer tissue (TCGA), "
               "cancer serum (GSE211692); analysed together with one plan; never pooled into one model",
    "people": "person-level 10-fold CV everywhere (TCGA patient, GEO donor, ROSMAP individualID); folds written to disk",
    "no_leakage": "every weight, scale, score parameter, hyperparameter and selection is estimated in training people only; "
                  "selection is cross-fitted (folds 1-5 / 6-10) or leaves the dataset out",
    "sequencing_correction": "recipe chosen on outcome-free technical criteria (library-size dependence, technical share of the main "
                             "axes, NanoString agreement in shared people, split-half reproducibility); before / after reported",
    "outcomes": "analysis outcome per dataset = first not solved by miRNAs + clinical data (AUC < 0.97); every other outcome analysed "
                "too (MMSE, Braak, CERAD, APOE4, decline, resilience, stage, survival)",
    "learners": "15 learners (13 for continuous outcomes) on the frozen panel; Friedman + Nemenyi; mixed model; nested tuning for "
                "the four best",
    "statistics": "paired DeLong / person bootstrap; Nadeau-Bengio corrected t; random-effects meta-analysis; Wilcoxon / sign tests; "
                  "BH FDR; label permutations; degree-matched random gene groups",
}


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m14, name, None) or getattr(m13, name, None) or getattr(m12, name, None) \
            or getattr(m11, name, None) or getattr(m10, name, None) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-900:]}"


# ======================================================================================================== leakage-free scores
def block_scores_fit(b, T, coll, W, M, fit_rows=None):
    """m9.block_scores with every data-dependent quantity estimated on fit_rows (block rows) only."""
    G = _R["G"]
    w = m9.weight_vec(W, T)
    if w is None:
        return None
    A = G["A"][T][b["kidx"]]
    Sc = G["coll"][coll]
    Ab = (A > 0).astype(np.float32)
    gok = ((Ab.sum(0) > 0) & (w != 0)).astype(np.float32)
    ncon = np.asarray(Sc @ gok).ravel()
    Aw = A * w[None, :]
    Wk = np.asarray((Sc @ Aw.T).T)
    nmir = (np.asarray((Sc @ (Ab * (w != 0)[None, :]).T).T) > 0).sum(0)
    valid = (ncon >= 5) & (nmir >= 2)
    X = b["Xv"]
    fr = np.arange(len(X)) if fit_rows is None else np.asarray(fit_rows)
    if M == "SUM":
        S = X @ Wk
    elif M == "LOGSUM":
        U = X @ A
        U = np.where(U > 0, U, 0)
        Uf = U[fr]
        med = np.nanmedian(np.where(Uf > 0, Uf, np.nan), axis=0)
        med = np.where(np.isfinite(med) & (med > 0), med, 1.0)
        S = np.asarray((Sc @ (np.log1p(U / med[None, :]) * w[None, :]).T).T)
    else:
        Lx = np.log2(X + 1)
        mu, sd = Lx[fr].mean(0), Lx[fr].std(0)
        Zx = (Lx - mu) / np.where(sd > 0, sd, 1)
        wsize = np.asarray(Sc @ np.abs(w)).ravel()
        cov = Wk / np.where(wsize > 0, wsize, 1)[None, :]
        if M == "ZIDF":
            tm = Ab.sum(1)
            N = max((Ab.sum(0) > 0).sum(), 1)
            frac = np.asarray((Sc @ Ab.T).T) / np.asarray(Sc.sum(1)).ravel()[None, :]
            enr = frac / np.where(tm > 0, tm / N, 1)[:, None]
            cov = cov * np.log2(1 + enr)
        if M in ("ZSUM", "ZIDF"):
            S = Zx @ cov
        else:
            S = np.full((len(X), cov.shape[1]), np.nan)
            ref = Zx @ cov
            for p in np.where(valid)[0]:
                idx = np.where(np.abs(cov[:, p]) > 0)[0]
                Z = Zx[:, idx] * (np.sign(cov[idx, p]) * np.sqrt(np.abs(cov[idx, p])))[None, :]
                zc = Z[fr].mean(0)
                Zf = Z[fr] - zc
                v = np.ones(len(idx)) / np.sqrt(len(idx))
                for _ in range(50):
                    v2 = Zf.T @ (Zf @ v)
                    nv = np.linalg.norm(v2)
                    if nv == 0:
                        break
                    v = v2 / nv
                s = (Z - zc) @ v
                r = np.corrcoef(s[fr], ref[fr, p])[0, 1] if np.std(s[fr]) > 0 else 1.0
                S[:, p] = -s if r < 0 else s
    S = np.asarray(S, float)
    S[:, ~valid] = np.nan
    return S, Wk


def cohort_scores_fit(d, cfg, fit_samples=None, Xv_override=None):
    """Scores of every sample of dataset d (single block); parameters from fit_samples; columns usable in the fit samples."""
    T, coll, W, M = cfg
    names = np.array(_R["G"]["coll_names"][coll])
    b = d["blocks"][0] if Xv_override is None else dict(d["blocks"][0], Xv=Xv_override)
    r = block_scores_fit(b, T, coll, W, M, fit_samples)
    if r is None:
        return None, None
    S = r[0]
    fr = np.arange(len(S)) if fit_samples is None else np.asarray(fit_samples)
    good = np.isfinite(S).all(0) & (np.nan_to_num(S[fr]).std(0) > 0)
    if good.sum() < 5:
        return None, None
    return S[:, good], names[good]


def scores15(d, cfg, task=None, train_idx=None, w_override=None, Xv_override=None):
    """(S, names, DATA weights). train_idx: positions within the task's rows; every parameter is fitted on those people."""
    T, coll, W, M = cfg
    fit = None
    if task is not None and train_idx is not None:
        fit = task["tiers"][0][1][np.asarray(train_idx)]
    w = None
    if W == "DATA":
        w = w_override if w_override is not None else m14.data_weights14(d, task, train_idx)
        if w is None:
            return None, None, None
        _R["G"]["w"]["DATA"] = w
    try:
        S, pn = cohort_scores_fit(d, cfg, fit, Xv_override)
    finally:
        _R["G"]["w"].pop("DATA", None)
    return S, pn, w


def needs_fold_fit(cfg):
    return cfg[3] != "SUM" or cfg[2] == "DATA"


class FoldScores:
    """Pathway scores per fold: computed once when nothing in them is estimated from data (SUM, fixed weights)."""

    def __init__(self, d, t, cfg):
        self.d, self.t, self.cfg = d, t, cfg
        self.static = None if needs_fold_fit(cfg) else scores15(d, cfg)[0]
        self.fixed_failed = not needs_fold_fit(cfg) and self.static is None

    def __call__(self, tr_mask):
        if self.fixed_failed:
            return None
        if self.static is not None:
            return self.static
        return scores15(self.d, self.cfg, self.t, np.where(tr_mask)[0])[0]


# make every run-14 routine use the leakage-free scores
m14.scores14 = scores15
# run 13: the best single-miRNA learner was the lasso (L1) model, so every nested-tuned comparison includes it
m14.DEEP_ALGS = {"binary": ["LR_L2", "LR_L1", "LDA_shrink", "SVM_linear", "ElasticNet"], "continuous": ["LR_L2", "LR_L1", "SVM_linear", "ElasticNet"]}
m14.CURVE_ALGS = {"binary": ["LR_L2", "LR_L1", "LDA_shrink"], "continuous": ["LR_L2", "LR_L1"]}
HEAVY = ("Stacking", "SoftVoting", "RF", "ExtraTrees", "XGBoost", "SVM_RBF", "HistGB", "MLP")
CFG_PARTS = {"A": ["pathways", "pathways + clinical", "specific pathways", "specific pathways + clinical"],
             "B": ["miRNAs (matched)", "miRNAs (matched) + clinical", "miRNAs + pathways", "miRNAs + pathways + clinical"],
             "C": ["PSR", "PSR + clinical", "Fusion", "Fusion + clinical"]}


def config_group(T, W):
    base = T.split("@")[0]
    return "group 2" if ("@dil" in T or base.endswith("_conf") or W == "DATA") else "group 1"


def evidence_level(T):
    b = T.split("@")[0]
    if b.endswith("_conf"):
        return "evidence-weighted"
    if b.startswith("tier_"):
        return "single lab method: " + b.split("_")[1]
    if b.endswith("_strong") or b == "tarbase_high":
        return "strong / high confidence"
    if b.endswith("_all") or b in ("tarbase_low", "tarbase_neural", "consensus_mtb_tarbase"):
        return {"tarbase_low": "low confidence", "tarbase_neural": "neural tissues", "consensus_mtb_tarbase": "consensus"}.get(b, "all evidence")
    return "other"


def database_of(T):
    b = T.split("@")[0]
    return "miRTarBase" if b.startswith(("mtb_", "tier_")) else "TarBase" if b.startswith("tarbase") else "consensus" if b.startswith("consensus") else b


# ======================================================================================================== survival
def _risk_index(t_desc):
    """For times sorted in descending order: index of the last element of each element's tie group (Breslow)."""
    return np.searchsorted(-t_desc, -t_desc, side="right") - 1


def cox_fit(X, t, e, alpha):
    from scipy.optimize import minimize
    o = np.argsort(-t, kind="mergesort")
    Xs, ts, es = X[o], t[o], e[o].astype(bool)
    last = _risk_index(ts)

    def f(b):
        eta = Xs @ b
        eta = eta - eta.max()
        r = np.exp(eta)
        cs = np.cumsum(r)[last]
        cx = np.cumsum(r[:, None] * Xs, axis=0)[last]
        ll = (eta[es] - np.log(cs[es])).sum()
        g = (Xs[es] - cx[es] / cs[es][:, None]).sum(0)
        return -ll + 0.5 * alpha * b @ b, -g + alpha * b
    res = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return res.x


def cindex(t, e, risk):
    t, e, risk = np.asarray(t, float), np.asarray(e, bool), np.asarray(risk, float)
    ok = np.isfinite(risk)
    t, e, risk = t[ok], e[ok], risk[ok]
    if e.sum() < 3:
        return np.nan
    i = np.where(e)[0]
    comp = t[i][:, None] < t[None, :]
    conc = (risk[i][:, None] > risk[None, :]) & comp
    tie = (risk[i][:, None] == risk[None, :]) & comp
    n = comp.sum()
    return float((conc.sum() + 0.5 * tie.sum()) / n) if n else np.nan


def cox_cv_predict(Xtr, ttr, etr, Xte, seed, grid=(0.1, 1.0, 10.0, 100.0)):
    """Ridge Cox with alpha chosen by inner 3-fold C-index on the training people."""
    rng = np.random.default_rng(seed)
    f = rng.permutation(np.arange(len(ttr)) % 3)
    best, bv = grid[0], -1
    for a in grid:
        cs = []
        for k in range(3):
            tr, te = f != k, f == k
            if etr[tr].sum() < 3 or etr[te].sum() < 2:
                continue
            b = cox_fit(Xtr[tr], ttr[tr], etr[tr], a)
            cs.append(cindex(ttr[te], etr[te], Xtr[te] @ b))
        v = np.nanmean(cs) if cs else -1
        if v > bv:
            best, bv = a, v
    b = cox_fit(Xtr, ttr, etr, best)
    return Xte @ b, best


# ======================================================================================================== sequencing correction
def tmm_factors(K):
    """edgeR TMM normalisation factors (trim 30 % of M, 5 % of A), geometric mean 1."""
    K = np.asarray(K, float)
    lib = K.sum(1)
    cpm = K / lib[:, None]
    uq = np.array([np.percentile(r[r > 0], 75) if (r > 0).any() else 0 for r in cpm])
    ref = int(np.argmin(np.abs(uq - uq.mean())))
    out = np.ones(len(K))
    kr, Nr = K[ref], lib[ref]
    for i in range(len(K)):
        k, N = K[i], lib[i]
        ok = (k > 0) & (kr > 0)
        if ok.sum() < 10:
            continue
        M = np.log2((k[ok] / N) / (kr[ok] / Nr))
        A = 0.5 * np.log2((k[ok] / N) * (kr[ok] / Nr))
        v = (N - k[ok]) / (N * k[ok]) + (Nr - kr[ok]) / (Nr * kr[ok])
        lo_m, hi_m = np.percentile(M, [30, 70])
        lo_a, hi_a = np.percentile(A, [5, 95])
        keep = (M >= lo_m) & (M <= hi_m) & (A >= lo_a) & (A <= hi_a)
        if keep.sum() >= 5:
            out[i] = 2 ** (np.sum(M[keep] / v[keep]) / np.sum(1 / v[keep]))
    return out / np.exp(np.mean(np.log(out)))


def rle_factors(K):
    K = np.asarray(K, float)
    pos = (K > 0).all(0)
    if pos.sum() < 10:
        pos = (K > 0).mean(0) >= 0.9
    L = np.log(np.where(K[:, pos] > 0, K[:, pos], np.nan))
    gm = np.nanmean(L, axis=0)
    sf = np.exp(np.nanmedian(L - gm[None, :], axis=1))
    return sf / np.exp(np.mean(np.log(sf)))


def tech_design(tech, n):
    """Numeric technical design (log library size, RIN, batch dummies) for n samples; None if nothing usable."""
    if tech is None or not len(tech):
        return None
    cols = []
    for c in tech.columns:
        v = tech[c]
        num = pd.to_numeric(v, errors="coerce")
        if c.startswith("library") and num.notna().mean() > 0.8:
            cols.append(np.log(num.clip(lower=1)).fillna(np.log(num.median())).values)
        elif c == "rin" and num.notna().mean() > 0.8:
            cols.append(num.fillna(num.median()).values)
        elif c.startswith("batch") and 2 <= v.nunique() <= 30:
            dm = pd.get_dummies(v.astype(str), drop_first=True).values.astype(float)
            if dm.shape[1]:
                cols.append(dm)
    if not cols:
        return None
    X = np.column_stack(cols)
    X = X[:, X.std(0) > 0]
    return X if X.shape[1] else None


def apply_recipe(X, K, tech, fam, recipe):
    """X: samples x keys expression as loaded (CPM-like); K: raw counts on the same samples and keys (or None)."""
    norm, filt, resid = recipe
    keys = list(X.columns)
    if norm != "given" and K is not None:
        lib = K.sum(1).values.astype(float)
        f = tmm_factors(K.values) if norm == "TMM" else rle_factors(K.values) if norm == "RLE" else np.ones(len(K))
        eff = lib * f
        Y = K.div(eff, axis=0) * 1e6
    else:
        Y = X.copy()
    keep = pd.Series(True, index=keys)
    if filt in ("detection", "all") and K is not None:
        cpm = K.div(K.sum(1).replace(0, np.nan), axis=0) * 1e6
        keep &= ((K >= 10).mean() >= 0.9) & (cpm.median() >= 10)
    if filt in ("mirgenedb", "all") and fam:
        keep &= pd.Series([bool(m13.family_tokens(k)) and m13.family_tokens(k) <= fam for k in keys], index=keys)
    if filt in ("technical", "all"):
        lib = (K.sum(1) if K is not None else None)
        if lib is not None:
            ll = np.log(lib.clip(lower=1))
            lc = np.log2(Y + 1)
            rho = lc.apply(lambda c: stats.spearmanr(c, ll)[0] if c.std() > 0 else 0.0)
            keep &= rho.abs() < 0.5
        if tech is not None and "rin" in tech:
            rin = pd.to_numeric(tech["rin"], errors="coerce").values
            ok = np.isfinite(rin)
            if ok.sum() > 30:
                lc = np.log2(Y + 1)
                rr = lc.apply(lambda c: stats.spearmanr(c.values[ok], rin[ok])[0] if c.std() > 0 else 0.0)
                keep &= rr.abs() < 0.5
    Y = Y.loc[:, keep.values]
    if resid:
        D = tech_design(tech, len(Y))
        if K is not None:
            ll = np.log(K.sum(1).clip(lower=1)).values[:, None]
            D = ll if D is None else np.column_stack([ll, D])
        if D is not None:
            L = np.log2(Y.values + 1)
            Q = np.column_stack([np.ones(len(L)), (D - D.mean(0)) / np.where(D.std(0) > 0, D.std(0), 1)])
            beta = np.linalg.lstsq(Q, L, rcond=None)[0]
            L = L - Q[:, 1:] @ beta[1:]
            Y = pd.DataFrame(np.clip(2 ** L - 1, 0, None), index=Y.index, columns=Y.columns)
    return Y


def correction_criteria(Y, K, tech, ns_pair, rng):
    """Outcome-free technical criteria of one corrected matrix (rows = people)."""
    L = np.log2(Y + 1)
    L = L.loc[:, L.std() > 0]
    out = dict(mirna_keys=L.shape[1])
    if K is not None:
        ll = np.log(K.sum(1).clip(lower=1)).reindex(L.index).values
        out["library_size_dependence"] = float(np.nanmedian(np.abs([stats.spearmanr(L[c], ll)[0] for c in L.columns])))
    D = tech_design(tech, len(L))
    if K is not None:
        ll = np.log(K.sum(1).clip(lower=1)).reindex(L.index).values[:, None]
        D = ll if D is None else np.column_stack([ll, D])
    if D is not None and L.shape[1] >= 10:
        Z = (L - L.mean()) / L.std().replace(0, 1)
        U, s, _ = np.linalg.svd(Z.values - Z.values.mean(0), full_matrices=False)
        k = min(5, len(s))
        Q = np.column_stack([np.ones(len(D)), D])
        r2 = []
        for j in range(k):
            fit = Q @ np.linalg.lstsq(Q, U[:, j], rcond=None)[0]
            r2.append(1 - ((U[:, j] - fit) ** 2).sum() / ((U[:, j] - U[:, j].mean()) ** 2).sum())
        w = s[:k] ** 2
        out["technical_share_of_main_axes"] = float(np.sum(w * np.array(r2)) / w.sum())
    if ns_pair is not None:
        Ln, ids = ns_pair
        com = [i for i in L.index if i in Ln.index]
        ks = [k for k in L.columns if k in Ln.columns]
        if len(com) >= 30 and len(ks) >= 10:
            out["nanostring_agreement"] = float(np.nanmedian([stats.spearmanr(L.loc[com, k], Ln.loc[com, k])[0] for k in ks
                                                              if L.loc[com, k].std() > 0 and Ln.loc[com, k].std() > 0]))
            out["nanostring_shared_people"] = len(com)
    if L.shape[1] >= 10 and len(L) >= 40:
        reps = []
        for _ in range(5):
            p = rng.permutation(len(L))
            a, b = L.values[p[: len(L) // 2]], L.values[p[len(L) // 2:]]
            ca, cb = np.corrcoef(a.T), np.corrcoef(b.T)
            iu = np.triu_indices_from(ca, 1)
            ok = np.isfinite(ca[iu]) & np.isfinite(cb[iu])
            reps.append(stats.spearmanr(ca[iu][ok], cb[iu][ok])[0])
        out["split_half_reproducibility"] = float(np.mean(reps))
    return out


CRITERIA_DIRECTION = {"library_size_dependence": -1, "technical_share_of_main_axes": -1, "nanostring_agreement": 1,
                      "split_half_reproducibility": 1}


def choose_recipe(tab):
    """Mean rank over the available technical criteria (outcome-free); ties -> fewer processing steps."""
    t = tab[tab.mirna_keys >= SEQ_MIN_KEYS].copy()
    if not len(t):
        return None, t
    ranks = []
    for c, sgn in CRITERIA_DIRECTION.items():
        if c in t and t[c].notna().sum() >= 2:
            ranks.append((-sgn * t[c]).rank(method="average"))
    t["mean_rank"] = pd.concat(ranks, axis=1).mean(1) if ranks else 0.0
    t["steps"] = (t.norm != "CPM").astype(int) + (t["filter"] != "none").astype(int) + t.residualise.astype(int)
    t = t.sort_values(["mean_rank", "steps", "recipe"])
    return t.iloc[0].recipe, t


# ======================================================================================================== outcome lists
_make_tasks_orig = m12.make_tasks
_X15 = {}   # survives the _R.clear() inside the pan-disease prepare


def make_tasks_relaxed(name, specs, groups, cap, min_class=EXTERNAL_MIN_CLASS):
    out = []
    for sp in specs:
        tname, kind, rows, y, cov = sp
        if tname in m12.SKIP_TASKS or kind == "survival":
            continue
        rows, y = np.asarray(rows), np.asarray(y, float)
        C = cov.apply(pd.to_numeric, errors="coerce") if isinstance(cov, pd.DataFrame) else pd.DataFrame(np.asarray(cov, float))
        C = C.fillna(C.median()).fillna(0.0)
        C = C.loc[:, C.std() > 0] if len(C) else C
        ok = np.isfinite(y)
        rows, y, Cv = rows[ok], y[ok], C.values[ok].astype(float)
        if kind == "binary" and min((y == 0).sum(), (y == 1).sum()) < min_class:
            continue
        if kind == "continuous" and (len(y) < 10 or np.std(y) == 0):
            continue
        seed = zlib.crc32(f"{name}|{tname}".encode()) % (2 ** 31)
        out.append(dict(name=tname, kind=kind, seed=seed, tiers=[("base", rows, Cv if Cv.shape[1] else None, y)],
                        clin_names=list(map(str, C.columns)), n_before_cap=len(y), task_class=m12.task_class(tname)))
    return out


def make_tasks15(name, specs, groups, cap):
    surv = [s for s in specs if s[1] == "survival"]
    if surv:
        _R.setdefault("surv_specs", {})[name] = surv
    if name in _X15.get("external_names", set()):
        return make_tasks_relaxed(name, specs, groups, cap)
    out = _make_tasks_orig(name, specs, groups, cap)
    names = _X15.get("covnames", {}).get(name)
    for t in out:
        if names and len(names) == len(t["clin_names"]) and all(str(c).isdigit() for c in t["clin_names"]):
            t["clin_names"] = list(names)
    return out


m12.make_tasks = make_tasks15


# ======================================================================================================== study
class Paper15(m14.Pan14):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs15")
        for s in ("engage", "outcome", "screen", "panel", "panel_parts", "deep", "deep_parts", "curve", "robust", "transfer", "bio", "allout",
                  "cox", "assoc", "indiv", "omics", "folds"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION
        self.role = {}
        self.qc = {}
        self.prot = self.metab = None
        self.ns_info = None

    def step(self, name, fn):
        self.log(f"===== STUDY STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------------------------------------ load
    def load(self):
        cfg = self.cfg
        try:
            self.ns_info = m13.ns_audit(cfg["project"], cfg, self.log)
        except Exception as e:  # noqa: BLE001
            self.log(f"  NanoString audit failed ({e}); the processed NanoString file is used")
            self.ns_info = None
        if self.ns_info and self.ns_info.get("use_full"):
            cfg["mirna_matrix"] = self.ns_info["matrix"]
            cfg["mirna_meta"] = self.ns_info["meta"]
            self.log("  NanoString: every array that passed QC, mapped to people, replaces the processed file")
        if self.ns_info:
            for nm, tb in self.ns_info.get("tables", {}).items():
                if not len(tb):
                    continue
                if nm == "N2":
                    self.tsv(tb, "A2_nanostring_audit_summary.tsv")
                else:   # array- and person-level tables stay in the private folder
                    tb.to_csv(os.path.join(self.PRIV, {"N1": "A1_nanostring_arrays_qc.tsv", "N3": "A3_nanostring_full_vs_processed.tsv",
                                                       "N4": "A4_processed_people_not_in_full.tsv"}[nm]), sep="\t", index=False)
        self._load_core()
        for fn in (self._load_seq_info, self._load_omics, self._annotate_raw):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                self.log(f"  {fn.__name__} failed: {e}\n{traceback.format_exc()}")

    def _load_core(self):
        m12.Pan.load(self)

    def _load_seq_info(self):
        cfg, log = self.cfg, self.log
        clin = pd.read_csv(cfg["clinical"], dtype=str, low_memory=False) if cfg.get("clinical") and os.path.exists(cfg["clinical"]) else None
        if clin is not None:
            clin.columns = [str(c).replace("\ufeff", "").strip() for c in clin.columns]
        if cfg.get("smallrna_dir"):
            sq = c3.load_rosmap_smallrna(cfg, lambda *a, **k: None)
            if sq is not None:
                self.qc["seq_counts"] = c3.to_keys(sq["A"], self.canon)
                log(f"  small RNA-seq raw counts: {self.qc['seq_counts'].shape[0]} people x {self.qc['seq_counts'].shape[1]} miRNA keys")
        fam, src = m13.mirgenedb_families(cfg.get("smallrna_dir"))
        self.qc["mirgenedb"] = fam
        log(f"  MirGeneDB families: {len(fam) if fam else 0} ({src or 'none found'})")
        if clin is not None:
            self.qc["seq_technical"] = m13.seq_technical(cfg.get("smallrna_dir"), clin)
            log(f"  small RNA-seq technical variables: {', '.join(self.qc['seq_technical'].columns) or 'none'}")

    def _load_omics(self):
        cfg, log = self.cfg, self.log
        od = os.path.join(cfg["project"], "data", "rosmap_omics")
        if not os.path.isdir(od):
            log("  ROSMAP proteomics / metabolomics: data/rosmap_omics not found")
            return
        bios = None
        for f in glob.glob(os.path.join(od, "biospecimen", "*")):
            try:
                bios = m9._read_any(f)
                break
            except Exception:  # noqa: BLE001
                pass
        ros = [x for x in self.C if str(x.get("short", "")).startswith("ROSMAP")]
        Pall = pd.concat([x["P"].assign(individualID=np.asarray(x["indiv"]).astype(str)) for x in ros]).drop_duplicates("individualID")
        for kind in ("proteomics", "metabolomics"):
            if os.path.isdir(os.path.join(od, kind)):
                setattr(self, "prot" if kind == "proteomics" else "metab", m9.load_layer(os.path.join(od, kind), Pall, bios, kind, log))

    def _annotate_raw(self):
        """Covariate names, the all-people sequencing cohort for the multi-omics layer, small GEO cohorts as external,
        cognitive decline where the clinical table has a slope."""
        byshort = {x.get("short"): x for x in self.C}
        cov = {}
        for x in self.raw:
            if x["name"].startswith("AD-brain-"):
                c = byshort.get(x["name"].replace("AD-brain-", ""))
                if c is not None and c.get("covs"):
                    try:
                        _, nm = mb.design_matrix(c["P"], list(c["covs"]))
                        cov[x["name"]] = list(nm)[1:]
                    except Exception:  # noqa: BLE001
                        pass
                P = x.get("P")
                if P is not None:
                    sl = [c_ for c_ in P.columns if re.search(r"slope|decline", str(c_), re.I)]
                    sl = [c_ for c_ in sl if pd.to_numeric(P[c_], errors="coerce").notna().sum() >= 40]
                    if sl:
                        v = pd.to_numeric(P[sl[0]], errors="coerce").values
                        ref = next((s for s in x["specs"] if s[0] == "braak"), x["specs"][0])
                        rows = np.where(np.isfinite(v))[0]
                        Cf = ref[4] if isinstance(ref[4], pd.DataFrame) else pd.DataFrame(ref[4])
                        full = pd.DataFrame(np.nan, index=range(len(P)), columns=Cf.columns)
                        full.iloc[np.asarray(ref[2])] = Cf.values
                        x["specs"].append(("cognitive_decline_slope", "continuous", rows, v[rows], full.iloc[rows].reset_index(drop=True)))
                        self.log(f"  {x['name']}: cognitive decline from '{sl[0]}' ({len(rows)} people)")
        _X15["covnames"] = cov
        sa = byshort.get("ROSMAP_SEQ_all")
        if sa is not None and not any(x["name"] == "AD-brain-ROSMAP_SEQ_all" for x in self.raw):
            specs = p5.specs_for(sa["P"], sa["y"], sa.get("braak"), sa.get("covs", []))
            sp6 = [(nm, "binary" if set(np.unique(yv)) <= {0.0, 1.0} else "continuous", np.asarray(rows), yv, pd.DataFrame(Cm[:, 1:]))
                   for nm, rows, yv, Cm in specs]
            self.raw.append(dict(name="AD-brain-ROSMAP_SEQ_all", context="AD", tissue="brain", X=sa["X"], P=sa["P"], specs=sp6,
                                 indiv=sa["indiv"], mrna=None, rppa=None))
            self.role["AD-brain-ROSMAP_SEQ_all"] = "omics"
        ext = set()
        for x in self.raw:
            if x["name"].startswith("AD-brain-GSE"):
                ys = [np.asarray(s[3], float) for s in x["specs"] if s[1] == "binary"]
                small = all(min((v == 0).sum(), (v == 1).sum()) < 20 for v in ys) if ys else True
                if small and len(x["X"]) < 80:
                    ext.add(x["name"])
                    self.role[x["name"]] = "external"
        _X15["external_names"] = ext
        if ext:
            self.log(f"  external validation only (too small for 10-fold CV): {', '.join(sorted(ext))}")

    # ------------------------------------------------------------------------------------------------ sequencing correction
    def seqfix(self):
        log = self.log
        rng = np.random.default_rng(SEED)
        fam = self.qc.get("mirgenedb")
        tech_all = self.qc.get("seq_technical")
        Kall = self.qc.get("seq_counts")
        sa = next((x for x in self.raw if x["name"] == "AD-brain-ROSMAP_SEQ_all"), None)
        ns = next((x for x in self.raw if x["name"] == "AD-brain-ROSMAP_NS"), None)
        recipes = [(n_, f_, r_) for n_ in ("CPM", "TMM", "RLE") for f_ in ("none", "detection", "mirgenedb", "technical", "all")
                   for r_ in (False, True)]
        chosen, rows = None, []
        if sa is not None:
            Xi = sa["X"].copy()
            Xi.index = np.asarray(sa["indiv"]).astype(str)
            Xi = Xi[~Xi.index.duplicated()]
            K = None
            if Kall is not None:
                Kc = Kall.reindex(index=Xi.index, columns=[c for c in Xi.columns if c in Kall.columns])
                if Kc.notna().all(1).mean() > 0.9 and Kc.shape[1] >= SEQ_MIN_KEYS:
                    keep = Kc.notna().all(1)
                    Xi, K = Xi.loc[keep, Kc.columns], Kc.loc[keep].fillna(0)
            tech = tech_all.reindex(Xi.index) if tech_all is not None and len(tech_all) else None
            ns_pair = None
            if ns is not None:
                Ln = np.log2(ns["X"].copy() + 1)
                Ln.index = np.asarray(ns["indiv"]).astype(str)
                ns_pair = (Ln[~Ln.index.duplicated()], None)
            for rc in recipes:
                if K is None and (rc[0] != "CPM" or rc[1] in ("detection", "technical", "all")):
                    continue
                try:
                    Y = apply_recipe(Xi, K, tech, fam, (rc[0] if K is not None else "given",) + rc[1:])
                    cr = correction_criteria(Y, K, tech, ns_pair, rng)
                except Exception as e:  # noqa: BLE001
                    cr = dict(error=repr(e)[:120], mirna_keys=0)
                rows.append(dict(recipe=f"{rc[0]} | {rc[1]} | {'residualised' if rc[2] else 'not residualised'}", norm=rc[0], filter=rc[1],
                                 residualise=rc[2], **cr))
            tab = pd.DataFrame(rows)
            chosen, ranked = choose_recipe(tab)
            self.tsv(ranked if len(ranked) else tab, "Q1_sequencing_correction_candidates.tsv")
            log(f"sequencing correction: {len(tab)} candidate recipes scored on technical criteria; chosen: {chosen}")
        if chosen is None:
            log("sequencing correction: no candidate could be scored; sequencing cohorts are used as loaded")
            return
        norm, filt, res = [s.strip() for s in chosen.split("|")]
        recipe = (norm, filt, res == "residualised")
        self.qc["seq_recipe"] = recipe
        done = []
        for x in list(self.raw):
            nm = x["name"]
            is_ros = nm in ("AD-brain-ROSMAP_SEQ_all", "AD-brain-ROSMAP_SEQ_new")
            is_geo = nm.startswith("AD-brain-GSE")
            if not (is_ros or is_geo):
                continue
            X = x["X"]
            if is_ros:
                ids = np.asarray(x["indiv"]).astype(str)
                Xi = X.copy()
                Xi.index = ids
                K = Kall.reindex(index=ids, columns=[c for c in X.columns if c in Kall.columns]) if Kall is not None else None
                ok = K.notna().all(1).values if K is not None else np.zeros(len(ids), bool)
                tech = tech_all.reindex(ids) if tech_all is not None and len(tech_all) else None
            else:
                vals = X.values
                looks_counts = np.nanmax(vals) > 100 and np.allclose(vals[np.isfinite(vals)] % 1, 0)
                Xi, K, tech = X.copy(), (X.copy() if looks_counts else None), None
                ok = np.ones(len(X), bool) if looks_counts else np.zeros(len(X), bool)
            if K is not None and ok.mean() < 0.9:
                K, ok = None, np.zeros(len(Xi), bool)
            rc = recipe if K is not None else ("given", recipe[1] if recipe[1] == "mirgenedb" else "none", False)
            if rc == ("given", "none", False):
                done.append(dict(cohort=nm, recipe="as loaded (no counts for the chosen recipe)", mirna_keys_before=X.shape[1],
                                 mirna_keys_after=X.shape[1], people=len(X)))
                continue
            Y = apply_recipe(Xi.loc[ok] if K is not None else Xi, K.loc[ok].fillna(0) if K is not None else None,
                             tech.loc[ok] if tech is not None and K is not None else tech, fam, rc)
            Ynew = pd.DataFrame(np.nan, index=range(len(X)), columns=Y.columns)
            Ynew.iloc[np.where(ok)[0] if K is not None else np.arange(len(X))] = Y.values
            miss = Ynew.isna().any(axis=1).values
            if miss.any():
                Ynew.loc[miss] = X.loc[X.index[miss], Y.columns].values
            Ynew.index = X.index
            if nm in self._main_counterparts():
                unc = dict(x, name=nm + "|uncorrected")
                self.raw.append(unc)
                self.role[unc["name"]] = "sensitivity"
            x["X"] = Ynew.astype(float)
            done.append(dict(cohort=nm, recipe=" | ".join(map(str, rc)), mirna_keys_before=X.shape[1], mirna_keys_after=Y.shape[1],
                             people=len(X), people_without_counts=int(miss.sum())))
        self.tsv(pd.DataFrame(done), "Q1b_sequencing_correction_applied.tsv")
        log("sequencing correction applied: " + "; ".join(f"{r['cohort']} {r['mirna_keys_before']}->{r['mirna_keys_after']} miRNAs" for r in done))

    def _main_counterparts(self):
        return {x["name"] for x in self.raw if self.role.get(x["name"], "main") == "main"}


# ======================================================================================================== jobs: screen and panel
def _job_screen15(args):
    """Every gene-group collection x weight x method for one dataset and one target model (screen learners); every score
    parameter fitted in the training people of each fold."""
    dname, T = args
    fn = os.path.join(_R["dir"], "screen", _safe(f"{dname}__{T}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = m14._atask(dname)
    m14._ctx(dname)
    out = []
    if t is None:
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    f = m9.gfolds(y, kind, d["groups"][rows], t["seed"])
    algs = m14.SCREEN_ALGS[kind]
    hasc = C is not None and C.shape[1] > 0
    for coll in _R["colls"]:
        for W in _R["Ws14"]:
            if W == "DATA" and d.get("mrna") is None:
                continue
            for M in _R["methods"]:
                cfg = (T, coll, W, M)
                r = dict(dataset=dname, family=d["family"], task=t["name"], kind=kind, n=len(y), T=T, collection=coll, W=W, method=M,
                         config=ckey(cfg), group=config_group(T, W), evidence=evidence_level(T), database=database_of(T),
                         features="pathways + clinical" if hasc else "pathways")
                t0 = time.time()
                fs = FoldScores(d, t, cfg)
                if fs.fixed_failed:
                    out.append(dict(r, usable_pathways=0))
                    continue
                npw = []

                def sfn(k, tr, fs=fs, npw=npw):
                    S_ = fs(tr)
                    npw.append(0 if S_ is None else S_.shape[1])
                    return S_
                preds = m14._screen_preds(sfn, C, y, kind, f, algs, rows)
                r["usable_pathways"] = float(np.median(npw)) if npw else 0
                vals = []
                for alg, p in preds.items():
                    a, ha, hb = m14._halves(y, p, kind, f)
                    r.update({alg: a, f"{alg}_halfA": ha, f"{alg}_halfB": hb})
                    vals.append((a, ha, hb))
                v = np.array(vals, float)
                if np.isfinite(v).any():
                    r.update(crit=np.nanmean(v[:, 0]), crit_halfA=np.nanmean(v[:, 1]), crit_halfB=np.nanmean(v[:, 2]))
                r["seconds"] = round(time.time() - t0, 2)
                out.append(r)
    p8._save(fn, out)
    return "ok"


def _blocks_for_fold(d, t, rows, C, tr, te, fs, Mi):
    blk = {}
    if fs is not None:
        S = fs(tr)
        if S is None:
            return None
        tf = tfit(S[rows][tr])
        blk["pw"] = (tf(S[rows][tr]), tf(S[rows][te]))
    if Mi is not None:
        zm = zfit(Mi[tr])
        blk["mi"] = (zm(Mi[tr]), zm(Mi[te]))
    if C is not None and C.shape[1]:
        blk["cl"] = p7.zclin(C[tr], C[te])
    return blk


FAM_PARTS = {"clinical": ["cl"], "miRNAs": ["mi"], "miRNAs + clinical": ["mi", "cl"], "pathways": ["pw"], "pathways + clinical": ["pw", "cl"]}


def _job_panel15(args):
    """Every learner (15 binary / 13 continuous, run-9 defaults) on the same folds; k = 'BASE' for the configuration-free
    families (clinical, miRNAs), otherwise a configuration for the pathway families."""
    dname, k, only = (tuple(args) + (None,))[:3]
    stem = _safe(f"{dname}__{'BASE' if k == 'BASE' else m10.fkey(cparse(k))}")
    fn = os.path.join(_R["dir"], "panel_parts", f"{stem}__{only}.pkl") if only else os.path.join(_R["dir"], "panel", stem + ".pkl")
    if m9._done(fn) or (only and _whole_done(os.path.join(_R["dir"], "panel", stem + ".pkl"))):
        return "done"
    d, t = m14._atask(dname)
    m14._ctx(dname)
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    f = m9.gfolds(y, kind, g, t["seed"])
    hasc = C is not None and C.shape[1] > 0
    algs = list(m9.ALGS_BIN if kind == "binary" else m9.ALGS_CONT)
    if only:
        algs = [a for a in algs if a == only]
        if not algs:
            p8._save(fn, dict(dataset=dname, config=k, task=t["name"], kind=kind, folds=f, oof={}))
            return "none"
    if k == "BASE":
        Mi, keep = m14.miRNA_matrix(d, rows)
        Mi, fs, fams = Mi[:, keep], None, (["clinical"] if hasc else []) + ["miRNAs"] + (["miRNAs + clinical"] if hasc else [])
    else:
        Mi, fs, fams = None, FoldScores(d, t, cparse(k)), ["pathways"] + (["pathways + clinical"] if hasc else [])
    oof = {}
    for kf in range(10):
        tr, te = f != kf, f == kf
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        blk = _blocks_for_fold(d, t, rows, C if hasc else None, tr, te, fs, Mi)
        if blk is None:
            continue
        for fam in fams:
            parts = FAM_PARTS[fam]
            if any(p not in blk for p in parts):
                continue
            Xa = np.hstack([blk[p][0] for p in parts])
            Xb = np.hstack([blk[p][1] for p in parts])
            for alg in algs:
                mdl = m9.make_alg(alg, kind)
                if mdl is None:
                    continue
                try:
                    mdl.fit(Xa, y[tr])
                    oof.setdefault((alg, fam), np.full(len(y), np.nan))[te] = m9.predict(mdl, kind, Xb)
                except Exception:  # noqa: BLE001
                    continue
    p8._save(fn, dict(dataset=dname, config=k, task=t["name"], kind=kind, folds=f, oof=oof))
    return "ok"


# ======================================================================================================== nested-tuned CV (leakage-free scores)
def tuned_cv15(d, t, cfg, fams, algs, folds=None):
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    f = m9.gfolds(y, kind, g, t["seed"]) if folds is None else folds
    hasc = C is not None and C.shape[1] > 0
    Mi_all, keep = m14.miRNA_matrix(d, rows)
    Mi = Mi_all[:, keep]
    Mm = None
    if cfg is not None and any("matched" in fm for fm in fams):
        mm = m13.matched_keys(d, cfg) & keep
        Mm = Mi_all[:, mm] if mm.sum() >= 2 else None
    need_pw = any(set(m13.FAMS[fm][0]) & {"pw", "sp"} for fm in fams)
    fs = FoldScores(d, t, cfg) if need_pw else None
    if fs is not None and fs.fixed_failed:
        return None
    oof, thr, frows, params, npw = {}, {}, [], [], []
    for k in range(10):
        tr, te = f != k, f == k
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        blk = {}
        if need_pw:
            S = fs(tr)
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
                learners = [(a, functools.partial(m14.make14, a, kind, t["seed"] + k)) for a in algs]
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


m14.tuned_cv14 = tuned_cv15


def _job_cfg15(args):
    """Nested-tuned models of one configuration, one third of the families per job (merged at collect)."""
    dname, k, part = args
    fn = os.path.join(_R["dir"], "deep_parts", _safe(f"{dname}__{m10.fkey(cparse(k))}__{part}") + ".pkl")
    if m9._done(fn) or _whole_done(os.path.join(_R["dir"], "deep", _safe(f"{dname}__{m10.fkey(cparse(k))}") + ".pkl")):
        return "done"
    d, t = m14._atask(dname)
    m14._ctx(dname)
    r = tuned_cv15(d, t, cparse(k), CFG_PARTS[part], m14.DEEP_ALGS[t["kind"]])
    p8._save(fn, dict(dataset=dname, config=k, task=t["name"], part=part, status="ok" if r else "no usable pathway scores", **(r or {})))
    return "ok"


def _whole_done(path):
    """A whole-configuration file written by an earlier version of this run (one job per configuration) is complete; one that
    merge_parts wrote may still lack parts, so it never stops a part from running."""
    if not os.path.exists(path):
        return False
    try:
        return not pd.read_pickle(path).get("merged_parts", False)
    except Exception:  # noqa: BLE001
        return False


def merge_parts(J):
    """Join the per-learner panel parts and the per-family deep parts into one file per dataset and configuration."""
    groups = {}
    for f in glob.glob(os.path.join(J, "panel_parts", "*.pkl")):
        groups.setdefault(("panel", os.path.basename(f).rsplit("__", 1)[0]), []).append(f)
    for f in glob.glob(os.path.join(J, "deep_parts", "*.pkl")):
        groups.setdefault(("deep", os.path.basename(f).rsplit("__", 1)[0]), []).append(f)
    n = 0
    for (kind, stem), files in groups.items():
        out = os.path.join(J, kind, stem + ".pkl")
        parts = [pd.read_pickle(f) for f in sorted(files)]
        base = dict(parts[0])
        oof, thr, fr, params = {}, {}, [], []
        for p in parts:
            oof.update(p.get("oof") or {})
            thr.update(p.get("thr") or {})
            if isinstance(p.get("FR"), pd.DataFrame) and len(p["FR"]):
                fr.append(p["FR"])
            params += p.get("params") or []
            for key in ("n_pathways", "n_matched", "n_mirnas", "has_clinical", "n", "folds"):
                if base.get(key) is None or (isinstance(base.get(key), float) and not np.isfinite(base[key])):
                    if p.get(key) is not None:
                        base[key] = p[key]
        base.update(oof=oof, thr=thr, params=params, FR=pd.concat(fr, ignore_index=True) if fr else pd.DataFrame())
        base.pop("part", None)
        base["merged_parts"] = True
        if os.path.exists(out) and _whole_done(out):
            continue
        if any(p.get("status") == "ok" for p in parts) or kind == "panel":
            base["status"] = "ok" if oof else base.get("status")
        p8._save(out, base)
        n += 1
    return n


def _job_curve15(args):
    """Learning curve with every score parameter fitted in the training people of each split."""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "curve", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d, t = m14._atask(dname)
    m14._ctx(dname)
    cfg = cparse(k)
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows].astype(str)
    hasc = C is not None and C.shape[1] > 0
    Mi, keep = m14.miRNA_matrix(d, rows)
    Mi = Mi[:, keep]
    fs = FoldScores(d, t, cfg)
    out = []
    if fs.fixed_failed:
        p8._save(fn, out)
        return "none"
    n_people = len(set(g))
    grid = [n for n in m14.CURVE_N if n <= 0.65 * n_people]
    fams = ["clinical", "miRNAs", "pathways", "PSR"] if not hasc else ["clinical", "miRNAs + clinical", "pathways + clinical", "PSR + clinical", "miRNAs", "pathways"]
    for rep in range(m14.CURVE_REPEATS):
        rng = np.random.default_rng(SEED + zlib.crc32(f"{dname}|{rep}".encode()) % 100000)
        te_g, ug = m14._group_split(g, y, kind, 0.3, rng)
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
            S = fs(tr)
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
                learners = [("PSR", lambda idx=idx: m13.make_psr(idx["mi"], kind, rep))] if single == "psr" else \
                    [(a, functools.partial(m14.make14, a, kind, rep)) for a in m14.CURVE_ALGS[kind]]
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


m14._job_curve14 = _job_curve15


# ======================================================================================================== jobs: every outcome, survival
def _job_allout15(args):
    """One outcome of a dataset: clinical covariates alone / each / together, miRNAs, pathways, pathways + each covariate,
    tuned ridge-logistic (ridge) and shrinkage LDA; leakage-free scores; out-of-fold predictions kept for the statistics."""
    dname, task, lab, k = args
    fn = os.path.join(_R["dir"], "allout", _safe(f"{dname}__{task}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = m14._ctx(dname)
    t = m12._task(d, task)
    if t is None:
        p8._save(fn, dict(status="no such outcome"))
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    f = m9.gfolds(y, kind, g, t["seed"])
    hasc = C is not None and C.shape[1] > 0
    cn = list(t.get("clin_names") or [f"covariate {i + 1}" for i in range(C.shape[1] if hasc else 0)])
    Mi, keep = m14.miRNA_matrix(d, rows)
    Mi = Mi[:, keep]
    fs = FoldScores(d, t, cparse(k))
    algs = m14.CURVE_ALGS[kind]
    oof = {}
    fams = {"miRNAs": ["mi"], "pathways": ["pw"]}
    if hasc:
        fams.update({"clinical": ["cl"], "miRNAs + clinical": ["mi", "cl"], "pathways + clinical": ["pw", "cl"]})
        if C.shape[1] > 1:
            for j, nm in enumerate(cn):
                fams[f"clinical: {nm}"] = [f"c{j}"]
                fams[f"pathways + {nm}"] = ["pw", f"c{j}"]
    for kf in range(10):
        tr, te = f != kf, f == kf
        if not te.any() or (kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2)):
            continue
        blk = _blocks_for_fold(d, t, rows, C if hasc else None, tr, te, None if fs.fixed_failed else fs, Mi)
        if blk is None:
            blk = _blocks_for_fold(d, t, rows, C if hasc else None, tr, te, None, Mi)
        if hasc:
            for j in range(C.shape[1]):
                blk[f"c{j}"] = (blk["cl"][0][:, [j]], blk["cl"][1][:, [j]])
        for fam, parts in fams.items():
            if any(p not in blk for p in parts):
                continue
            Xa = np.hstack([blk[p][0] for p in parts])
            Xb = np.hstack([blk[p][1] for p in parts])
            for alg in algs:
                mdl = m14.make14(alg, kind, kf) if Xa.shape[1] > 1 else m9.make_alg(alg, kind)
                try:
                    mdl.fit(Xa, y[tr])
                    oof.setdefault((alg, fam), np.full(len(y), np.nan))[te] = m9.predict(mdl, kind, Xb)
                except Exception:  # noqa: BLE001
                    continue
    p8._save(fn, dict(dataset=dname, family=d["family"], task=task, kind=kind, label=lab, config=k, folds=f, oof=oof, n=len(y),
                      clin_names=cn, task_class=t["task_class"], primary=task == d["primary"]))
    return "ok"


def _job_cox15(args):
    """Ridge Cox models of overall / progression-free survival (C-index); tuned inside each training fold."""
    dname, sname, lab, k = args
    fn = os.path.join(_R["dir"], "cox", _safe(f"{dname}__{sname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = m14._ctx(dname)
    sv = next((s for s in d.get("surv", []) if s["name"] == sname), None)
    if sv is None:
        p8._save(fn, dict(status="no survival"))
        return "none"
    rows, tt, ee, C = sv["rows"], sv["t"], sv["e"], sv["C"]
    g = d["groups"][rows]
    f = m9.gfolds(ee.astype(float), "binary", g, sv["seed"])
    Mi, keep = m14.miRNA_matrix(d, rows)
    Mi = Mi[:, keep]
    task = dict(kind="continuous", tiers=[("base", rows, C, tt)])
    cfg = cparse(k)
    fs = None if cfg[2] == "DATA" else FoldScores(d, task, cfg)
    hasc = C is not None and C.shape[1] > 0
    oof, alphas = {}, []
    for kf in range(10):
        tr, te = f != kf, f == kf
        if not te.any() or ee[tr].sum() < 10:
            continue
        blk = _blocks_for_fold(d, task, rows, C if hasc else None, tr, te, None if (fs is None or fs.fixed_failed) else fs, Mi)
        if blk is None:
            continue
        for fam, parts in (("clinical", ["cl"]), ("miRNAs", ["mi"]), ("miRNAs + clinical", ["mi", "cl"]), ("pathways", ["pw"]),
                           ("pathways + clinical", ["pw", "cl"])):
            if any(p not in blk for p in parts):
                continue
            Xa = np.hstack([blk[p][0] for p in parts])
            Xb = np.hstack([blk[p][1] for p in parts])
            try:
                r, a = cox_cv_predict(Xa, tt[tr], ee[tr], Xb, sv["seed"] + kf)
            except Exception:  # noqa: BLE001
                continue
            oof.setdefault(fam, np.full(len(tt), np.nan))[te] = r
            alphas.append(dict(features=fam, fold=kf, alpha=a))
    p8._save(fn, dict(dataset=dname, family=d["family"], survival=sname, label=lab, config=k, t=tt, e=ee, groups=g, oof=oof, alphas=alphas))
    return "ok"


# ======================================================================================================== jobs: pathway associations, individuals, omics
def _disease_task(d):
    names = [t["name"] for t in d["tasks"]]
    for c in ("AD_vs_CTRL", "AD_vs_NC", "cancer_vs_noncancer", "tumour_vs_normal", "late_stage", d["primary"]):
        if c in names:
            return c
    return d["primary"]


def _partial_z(S, y, C):
    X = np.column_stack([np.ones(len(y))] + ([C] if C is not None and C.shape[1] else []))
    Q, _ = np.linalg.qr(X)
    Sm = p8.zt(S)
    Sr = Sm - Q @ (Q.T @ Sm)
    yr = y - Q @ (Q.T @ y)
    den = np.sqrt((Sr ** 2).sum(0) * (yr ** 2).sum())
    r = np.where(den > 0, (Sr.T @ yr) / np.where(den > 0, den, 1), np.nan)
    df = max(len(y) - X.shape[1] - 2, 1)
    return r, np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(df), df


def _job_assoc15(args):
    """Partial correlation of every pathway score with every outcome (covariates removed); for the disease contrast also
    the same statistic for shared random gene groups (identical in every dataset), the null of between-dataset concordance."""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "assoc", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = m14._ctx(dname)
    cfg = cparse(k)
    out = dict(dataset=dname, family=d["family"], context=d["context"], tissue=d["tissue"], label=lab, config=k, tasks=[], random=[])
    dt = _disease_task(d)
    for t in d["tasks"]:
        S, pn, _ = scores15(d, cfg, t, None)
        if S is None:
            continue
        _, rows, C, y = t["tiers"][0]
        r, z, df = _partial_z(S[rows], y, C)
        out["tasks"].append(dict(task=t["name"], task_class=t["task_class"], kind=t["kind"], n=len(y), df=df, pathways=list(pn), r=r, z=z,
                                 disease_contrast=t["name"] == dt))
        if t["name"] == dt:
            G = _R["G"]
            T, coll = cfg[0], cfg[1]
            names = G["coll_names"][coll]
            for i, Rc in enumerate(_R.get("randcoll", {}).get((T, coll), [])):
                G["coll"]["__RAND__"] = Rc
                G["coll_names"]["__RAND__"] = names
                try:
                    Sr, pr, _ = scores15(d, (T, "__RAND__") + tuple(cfg[2:]), t, None)
                    if Sr is not None:
                        rr, zz, _ = _partial_z(Sr[rows], y, C)
                        out["random"].append(dict(draw=i, pathways=list(pr), z=zz))
                finally:
                    G["coll"].pop("__RAND__", None)
                    G["coll_names"].pop("__RAND__", None)
    p8._save(fn, out)
    return "ok"


def _kmeans_best(Z, rng, kmax=6):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = (None, -1, None)
    for kk in range(2, kmax + 1):
        if len(Z) < 5 * kk:
            break
        lab = KMeans(kk, n_init=10, random_state=int(rng.integers(1e6))).fit_predict(Z)
        s = silhouette_score(Z, lab)
        if s > best[1]:
            best = (kk, s, lab)
    return best


def _job_indiv15(args):
    """Individuals: within-cohort percentile of every pathway; case enrichment in the top and bottom deciles; subgroups of
    cases from their pathway profiles (k-means, silhouette against a column-permutation null) and their outcomes."""
    dname, lab, k = args
    fn = os.path.join(_R["dir"], "indiv", _safe(f"{dname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = m14._ctx(dname)
    cfg = cparse(k)
    dt = m12._task(d, _disease_task(d))
    S, pn, _ = scores15(d, cfg, dt, None)
    res = dict(dataset=dname, family=d["family"], label=lab, config=k, enrichment=[], clusters=[], cluster_outcomes=[])
    if S is None or dt is None:
        p8._save(fn, res)
        return "none"
    _, rows, C, y = dt["tiers"][0]
    P = pd.DataFrame(S).rank(pct=True).values
    if dt["kind"] == "binary":
        for j, p in enumerate(pn):
            for side, m in (("top decile", P[rows, j] >= 0.9), ("bottom decile", P[rows, j] <= 0.1)):
                a, b = int(((y == 1) & m).sum()), int(((y == 0) & m).sum())
                c_, d_ = int(((y == 1) & ~m).sum()), int(((y == 0) & ~m).sum())
                orr, pv = stats.fisher_exact([[a, b], [c_, d_]])
                res["enrichment"].append(dict(pathway=p, side=side, cases_in=a, controls_in=b, odds_ratio=orr, p=pv))
        cases = rows[y == 1]
    else:
        cases = rows
    rng = np.random.default_rng(SEED + zlib.crc32(dname.encode()) % 1000)
    if len(cases) >= 40:
        Zc = p8.zt(S[cases])
        top = np.argsort(-Zc.var(0))[: min(30, Zc.shape[1])]
        Zc = Zc[:, top]
        kk, sil, labs = _kmeans_best(Zc, rng)
        if kk:
            null = []
            for _ in range(20):
                Zp = np.column_stack([rng.permutation(Zc[:, j]) for j in range(Zc.shape[1])])
                null.append(_kmeans_best(Zp, rng)[1])
            null = np.array(null)
            res["clusters"].append(dict(task=dt["name"], people=len(cases), k=kk, silhouette=sil, null_silhouette_mean=null.mean(),
                                        null_silhouette_sd=null.std(), p_silhouette=(1 + (null >= sil).sum()) / (1 + len(null)),
                                        sizes=";".join(str(int((labs == c).sum())) for c in range(kk))))
            lab_of = pd.Series(labs, index=cases)
            for t in d["tasks"]:
                if t["name"] == dt["name"]:
                    continue
                _, r2, _, y2 = t["tiers"][0]
                m = np.isin(r2, cases)
                if m.sum() < 20:
                    continue
                cl = lab_of.reindex(r2[m]).values
                if t["kind"] == "binary":
                    tab = pd.crosstab(cl, y2[m])
                    pv = stats.chi2_contingency(tab)[1] if tab.shape == (kk, 2) else np.nan
                else:
                    grp = [y2[m][cl == c] for c in range(kk) if (cl == c).sum() >= 3]
                    pv = stats.kruskal(*grp)[1] if len(grp) >= 2 else np.nan
                res["cluster_outcomes"].append(dict(outcome=t["name"], kind=t["kind"], people=int(m.sum()), p=pv))
            for sv in d.get("surv", []):
                m = np.isin(sv["rows"], cases)
                if m.sum() >= 30:
                    cl = lab_of.reindex(sv["rows"][m]).values
                    res["cluster_outcomes"].append(dict(outcome=sv["name"], kind="survival", people=int(m.sum()),
                                                        p=logrank_k(sv["t"][m], sv["e"][m], cl)))
            res["members"] = pd.DataFrame(dict(sample=cases, cluster=labs))
    res["percentiles"] = pd.DataFrame(P, columns=pn)
    p8._save(fn, res)
    return "ok"


def logrank_k(t, e, grp):
    """k-group log-rank test (chi-square, k - 1 df)."""
    t, e, grp = np.asarray(t, float), np.asarray(e, bool), np.asarray(grp)
    gs = [x for x in np.unique(grp) if (grp == x).sum() >= 3]
    if len(gs) < 2:
        return np.nan
    times = np.unique(t[e])
    O = np.zeros(len(gs))
    E = np.zeros(len(gs))
    V = np.zeros((len(gs), len(gs)))
    for tt_ in times:
        at = t >= tt_
        n = at.sum()
        dd = ((t == tt_) & e).sum()
        if n < 2:
            continue
        ni = np.array([(at & (grp == x)).sum() for x in gs])
        di = np.array([((t == tt_) & e & (grp == x)).sum() for x in gs])
        O += di
        E += dd * ni / n
        f = dd * (n - dd) / (n - 1) if n > 1 else 0
        V += f * (np.diag(ni / n) - np.outer(ni / n, ni / n))
    try:
        dv = (O - E)[:-1]
        chi = dv @ np.linalg.pinv(V[:-1, :-1]) @ dv
        return float(stats.chi2.sf(chi, len(gs) - 1))
    except Exception:  # noqa: BLE001
        return np.nan


def _layer_score(Lz, members, gpos_layer, Sc, i):
    genes = Sc.indices[Sc.indptr[i]:Sc.indptr[i + 1]]
    cols = [gpos_layer[g] for g in genes if g in gpos_layer]
    return Lz[:, cols].mean(1) if len(cols) >= 3 else None


def _job_omics15(args):
    """ROSMAP multi-omics in the same people: pathway score vs its own pathway's protein abundance (direction, strength,
    against degree-matched random gene groups); pathway scores vs every metabolite (hits against permuted people);
    mediation score -> own-pathway protein -> AD for the pathways most associated with AD."""
    cname, lab, k = args
    fn = os.path.join(_R["dir"], "omics", _safe(f"{cname}__{lab}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = m14._ctx(cname)
    cfg = cparse(k)
    T, coll = cfg[0], cfg[1]
    G = _R["G"]
    ids = np.asarray(d["groups"]).astype(str)
    res = dict(cohort=cname, label=lab, config=k, protein=[], protein_null=[], metab=[], mediation=[])
    S, pn, _ = scores15(d, cfg)
    if S is None:
        p8._save(fn, res)
        return "none"
    Pp = d["P"]
    covc = [c for c in ("age_death", "female", "msex", "pmi") if c in Pp]
    Cv = Pp[covc].apply(pd.to_numeric, errors="coerce") if covc else pd.DataFrame(index=Pp.index)
    Cv = Cv.fillna(Cv.median()).values if len(covc) else np.zeros((len(ids), 0))
    names = list(G["coll_names"][coll])
    where = {nm: i for i, nm in enumerate(names)}
    Sc = G["coll"][coll].tocsr()
    GI = list(G["GI"])
    dt = m12._task(d, "AD_vs_CTRL")
    for layer, Lm in (("proteomics", _R.get("prot")), ("metabolomics", _R.get("metab"))):
        if Lm is None:
            continue
        com = [i for i, x in enumerate(ids) if x in Lm.index]
        if len(com) < 40:
            continue
        L = Lm.loc[ids[com]].values.astype(float)
        Lz = (L - L.mean(0)) / np.where(L.std(0) > 0, L.std(0), 1)
        Q = np.column_stack([np.ones(len(com)), Cv[com]]) if Cv.shape[1] else np.ones((len(com), 1))
        Qo, _ = np.linalg.qr(Q)
        res_ = lambda M: M - Qo @ (Qo.T @ M)  # noqa: E731
        Sr = res_(stats.rankdata(S[com], axis=0))
        if layer == "proteomics":
            gi_of = {g: i for i, g in enumerate(GI)}
            gpos_l = {gi_of[g]: j for j, g in enumerate(Lm.columns) if g in gi_of}

            def own(Smat, pnames, collection):
                rs = []
                sc = G["coll"][collection].tocsr()
                wh = {nm: i for i, nm in enumerate(G["coll_names"][collection])}
                for j, p in enumerate(pnames):
                    i = wh.get(p)
                    if i is None:
                        continue
                    ls = _layer_score(Lz, None, gpos_l, sc, i)
                    if ls is None:
                        continue
                    a, b = res_(stats.rankdata(Smat[:, j])[:, None])[:, 0], res_(stats.rankdata(ls)[:, None])[:, 0]
                    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
                    rs.append((p, float((a * b).sum() / den) if den > 0 else np.nan))
                return rs
            obs = own(S[com], pn, coll)
            df = max(len(com) - Q.shape[1] - 2, 1)
            for p, r in obs:
                z = np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(df)
                res["protein"].append(dict(pathway=p, r=r, z=z, p=2 * stats.norm.sf(abs(z)), n=len(com)))
            for i, Rc in enumerate(_R.get("randcoll", {}).get((T, coll), [])[:20]):
                G["coll"]["__RAND__"] = Rc
                G["coll_names"]["__RAND__"] = names
                try:
                    Sx, px, _ = scores15(d, (T, "__RAND__") + tuple(cfg[2:]))
                    if Sx is not None:
                        rr = [r for _, r in own(Sx[com], px, "__RAND__")]
                        if rr:
                            res["protein_null"].append(dict(draw=i, median_r=float(np.nanmedian(rr)), share_negative=float(np.mean(np.array(rr) < 0))))
                finally:
                    G["coll"].pop("__RAND__", None)
                    G["coll_names"].pop("__RAND__", None)
            if dt is not None:
                _, rows_ad, C_ad, y_ad = dt["tiers"][0]
                z_ad = _partial_z(S[rows_ad], y_ad, C_ad)[1]
                order = np.argsort(-np.abs(np.nan_to_num(z_ad)))[:10]
                pos_in = {x: j for j, x in enumerate(ids[com])}
                for j in order:
                    i = where.get(pn[j])
                    if i is None:
                        continue
                    ls = _layer_score(Lz, None, gpos_l, Sc, i)
                    if ls is None:
                        continue
                    sel = [r_ for r_ in range(len(rows_ad)) if ids[rows_ad[r_]] in pos_in]
                    if len(sel) < 60:
                        continue
                    sel = np.array(sel)
                    Xs = p8.zt(S[rows_ad[sel], j][:, None])[:, 0]
                    Mv = ls[[pos_in[ids[rows_ad[r_]]] for r_ in sel]]
                    cc = C_ad[sel] if C_ad is not None and C_ad.shape[1] else np.zeros((len(sel), 0))
                    md = m9.mediation(Xs, (Mv - Mv.mean()) / (Mv.std() or 1), y_ad[sel], cc, "binary", B=300)
                    res["mediation"].append(dict(pathway=pn[j], **md))
        else:
            Lr = res_(stats.rankdata(L, axis=0))
            den = np.sqrt((Sr ** 2).sum(0)[:, None] * (Lr ** 2).sum(0)[None, :])
            R = (Sr.T @ Lr) / np.where(den > 0, den, 1)
            df = max(len(com) - Q.shape[1] - 2, 1)
            Z = np.arctanh(np.clip(R, -0.999, 0.999)) * np.sqrt(df)
            q = p8.bh(2 * stats.norm.sf(np.abs(Z.ravel()))).reshape(Z.shape)
            rng = np.random.default_rng(SEED)
            nullhits = []
            for _ in range(20):
                Lp = Lr[rng.permutation(len(Lr))]
                Rn = (Sr.T @ Lp) / np.where(den > 0, den, 1)
                Zn = np.arctanh(np.clip(Rn, -0.999, 0.999)) * np.sqrt(df)
                qn = p8.bh(2 * stats.norm.sf(np.abs(Zn.ravel())))
                nullhits.append(int((qn < 0.05).sum()))
            hits = int((q < 0.05).sum())
            res["metab_summary"] = dict(n=len(com), pathways=len(pn), metabolites=L.shape[1], hits_fdr05=hits,
                                        null_hits_mean=float(np.mean(nullhits)), null_hits_max=int(np.max(nullhits)),
                                        p_more_hits_than_null=(1 + sum(h >= hits for h in nullhits)) / (1 + len(nullhits)))
            ii, jj = np.where(q < 0.05)
            o = np.argsort(q[ii, jj])[:300]
            for a, b in zip(ii[o], jj[o]):
                res["metab"].append(dict(pathway=pn[a], metabolite=str(Lm.columns[b]), r=float(R[a, b]), q=float(q[a, b])))
    p8._save(fn, res)
    return "ok"


class Paper15Steps(Paper15):
    """Orchestration of every stage (kept apart from loading for readability)."""

    def pool(self, fname, jobs, label, budget_h=None):
        if fname == "_job_engage" and getattr(self, "raw", None) is not None:
            self._add_evidence_targets()
        return self._pool(functools.partial(_run, fname), jobs, label, budget_h=budget_h)

    def _add_evidence_targets(self):
        super()._add_evidence_targets()
        G = self.G
        keys_all = sorted(set().union(*[set(x["X"].columns) for x in self.raw]))
        for nm, df in getattr(self.eng, "src", {}).items():
            if nm.startswith("tier_") and len(df) and nm not in G["A"]:
                A = p6.target_matrix(df, self.canon, G["GI"], keys_all)
                if (A > 0).sum() >= 1000:
                    G["A"][nm] = A
                    self.log(f"  single lab-method target model {nm}: {int((A > 0).sum())} pairs")

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        m12.SKIP_TASKS.discard("apoe4")
        super().prepare()
        # run 13 lost DATA weights in sequencing without saying why: log the mRNA match of every dataset
        for nm, d in self.D.items():
            if d.get("mrna") is not None:
                self.log(f"  mRNA matched {nm}: {int(d['mrna_ok'].sum())} of {d['n']} samples, {len(d['mrna_gi'])} genes (DATA weights possible)")
            elif "ROSMAP" in nm or nm.startswith("TCGA"):
                self.log(f"  mRNA matched {nm}: none (DATA weights and mRNA checks skipped for this dataset)")
        for nm, d in self.D.items():
            d["role"] = self.role.get(nm, "main")
            d["surv"] = []
        for nm, specs in _R.get("surv_specs", {}).items():
            d = self.D.get(nm)
            if d is None:
                continue
            for tname, kind, rows, y2, cov in specs:
                rows = np.asarray(rows)
                y2 = np.asarray(y2, float)
                C = cov.apply(pd.to_numeric, errors="coerce") if isinstance(cov, pd.DataFrame) else pd.DataFrame(np.asarray(cov, float))
                C = C.fillna(C.median()).fillna(0.0)
                C = C.loc[:, C.std() > 0]
                ok = np.isfinite(y2).all(1) & (y2[:, 0] > 0)
                if ok.sum() < 60 or y2[ok, 1].sum() < 20:
                    continue
                d["surv"].append(dict(name=tname, rows=rows[ok], t=y2[ok, 0], e=y2[ok, 1].astype(bool), C=C.values[ok] if C.shape[1] else None,
                                      seed=zlib.crc32(f"{nm}|{tname}|cox".encode()) % (2 ** 31)))
        _R.update(D=self.D, prot=self.prot, metab=self.metab)
        roles = pd.Series({n: d["role"] for n, d in self.D.items()})
        self.log("datasets by role: " + ", ".join(f"{r} {int((roles == r).sum())}" for r in sorted(roles.unique())))
        self.tsv(pd.DataFrame([dict(dataset=n, role=d["role"], family=d["family"], context=d["context"], tissue=d["tissue"], samples=d["n"],
                                    people=len(set(d["groups"])), mirna_keys=len(d["keys"]), has_mrna=d.get("mrna") is not None,
                                    survival=", ".join(s["name"] for s in d["surv"]) or "none",
                                    outcomes="; ".join(f"{t['name']} ({t['kind']}, n={len(t['tiers'][0][3])})" for t in d["tasks"]))
                               for n, d in self.D.items()]), "A0_datasets_and_roles.tsv")

    def _names(self, *roles):
        return [n for n in self._order() if self.D[n]["role"] in roles]

    def _adataset(self):
        return [n for n in self._names("main") if n in getattr(self, "atask", {})]

    def folds(self):
        """The person-level folds of every outcome, written once (individual level: private folder)."""
        rows, summ = [], []
        for nm in self._names("main", "sensitivity"):
            d = self.D[nm]
            idx = d["P"].index.astype(str) if len(d["P"]) == d["n"] else pd.Index(np.arange(d["n"]).astype(str))
            for t in d["tasks"]:
                _, r, _, y = t["tiers"][0]
                f = m9.gfolds(y, t["kind"], d["groups"][r], t["seed"])
                rows.append(pd.DataFrame(dict(dataset=nm, outcome=t["name"], sample=idx[r], person=d["groups"][r], fold=f)))
                for k in range(10):
                    summ.append(dict(dataset=nm, outcome=t["name"], fold=k + 1, people=int(len(set(d["groups"][r][f == k]))),
                                     cases=int((y[f == k] == 1).sum()) if t["kind"] == "binary" else np.nan))
        if rows:
            pd.concat(rows).to_csv(os.path.join(self.J, "folds", "person_level_folds.csv.gz"), index=False)
        self.tsv(pd.DataFrame(summ), "A5_fold_sizes.tsv")

    def outcomes(self):
        names = self._names("main", "sensitivity")
        self.pool("_job_outcome14", names, "analysis outcome per dataset (saturation check)")
        rows, at = [], {}
        self.base_screen = {}
        for nm in names:
            p = os.path.join(self.J, "outcome", _safe(nm) + ".pkl")
            if not os.path.exists(p):
                continue
            o = pd.read_pickle(p)
            rows += o["checks"]
            if o["chosen"]:
                at[nm] = o["chosen"]
                self.base_screen[nm] = o["base"]
        for nm in names:
            if self.D[nm]["role"] == "sensitivity":
                base = nm.split("|")[0]
                if base in at and m12._task(self.D[nm], at[base]) is not None:
                    at[nm] = at[base]
        _R["atask"] = at
        self.atask = at
        C = pd.DataFrame(rows)
        if len(C):
            C["chosen"] = [at.get(d_) == t_ for d_, t_ in zip(C.dataset, C.task)]
        self.tsv(C, "C0_analysis_outcomes.tsv")
        self.log(f"analysis outcomes: {len(self._adataset())} main datasets have an outcome not solved by miRNAs + clinical data")

    # ------------------------------------------------------------------------------------------------ screen and selection
    def screen(self):
        jobs = [(nm, T) for T in self.Ts14 for nm in self._adataset()]
        self.pool("_job_screen15", jobs, "screen of every configuration", budget_h=float(self.cfg.get("paper_screen_budget_h", 40)))

    def select(self):
        m14.Pan14.select(self)
        Sx = self.Sx
        self.fam_best, self.global_best = {}, None
        if not len(Sx):
            return
        P_all = Sx.pivot_table(index="config", columns="dataset", values="rank_pct")
        grp = Sx.drop_duplicates("config").set_index("config").group
        fam = dict(zip(Sx.dataset, Sx.family))

        def choose(P, cols, h):
            if not len(cols) or h not in P:
                return None
            sub = P[cols]
            elig = (sub.notna().sum(1) >= max(1, 0.5 * len(cols))) & P[h].notna()
            if not elig.any():
                return None
            mean = sub.mean(1)[elig]
            return sorted(mean.index[mean.values == mean.max()])[0]
        for gl, gn in (("best group 1 (leave-dataset-out)", "group 1"), ("best group 2 (leave-dataset-out)", "group 2")):
            P = P_all[grp.reindex(P_all.index).values == gn]
            for nm in self._adataset():
                c = choose(P, [x for x in P.columns if x != nm], nm)
                if c:
                    self.sel.setdefault(nm, {})[gl] = c
        for f_ in set(fam.values()):
            cols = [c for c in P_all.columns if fam[c] == f_]
            m = P_all[cols].mean(1)[P_all[cols].notna().sum(1) >= 0.5 * len(cols)]
            if len(m):
                self.fam_best[f_] = sorted(m.index[m.values == m.max()])[0]
        m = P_all.mean(1)[P_all.notna().sum(1) >= 0.5 * P_all.shape[1]]
        self.global_best = sorted(m.index[m.values == m.max()])[0] if len(m) else None
        for nm in self._names("sensitivity"):
            base = self.sel.get(nm.split("|")[0], {})
            self.sel[nm] = {k: v for k, v in base.items() if k in (m14.PRESPEC[0][0], m14.SEL_LABELS[2])}
        rows = []
        for nm, s in self.sel.items():
            g = Sx[Sx.dataset == nm]
            for lab, k in s.items():
                h = g[g.config == k]
                rows.append(dict(dataset=nm, family=self.D[nm]["family"], role=self.D[nm]["role"], task=self.atask.get(nm), label=lab, config=k,
                                 group=config_group(cparse(k)[0], cparse(k)[2]), screen_crit=float(h.crit.iloc[0]) if len(h) else np.nan,
                                 screen_crit_halfA=float(h.crit_halfA.iloc[0]) if len(h) else np.nan,
                                 screen_crit_halfB=float(h.crit_halfB.iloc[0]) if len(h) else np.nan,
                                 percentile_in_dataset=float(h.rank_pct.iloc[0]) if len(h) else np.nan,
                                 dataset_best=float(g.crit.max()) if len(g) else np.nan, dataset_median=float(g.crit.median()) if len(g) else np.nan,
                                 n_configurations=len(g)))
        self.tsv(pd.DataFrame(rows), "C2_selected_configurations.tsv")
        self.tsv(pd.DataFrame([dict(scope=f_, config=c) for f_, c in self.fam_best.items()] + [dict(scope="all datasets", config=self.global_best)]),
                 "C2c_family_and_global_best_in_sample.tsv")
        with open(os.path.join(self.out, "selected_configurations.json"), "w") as fh:
            json.dump(dict(per_dataset=self.sel, family_best=self.fam_best, global_best=self.global_best), fh, indent=1)
        # run 13: the configuration chosen in NanoString was the best of 6420 in sequencing. Every ordered pair of datasets:
        # the configuration chosen in the discovery dataset, its percentile in the validation dataset, and the agreement of rankings
        main = [nm for nm in self._adataset() if nm in set(Sx.dataset)]
        piv = Sx[Sx.dataset.isin(main)].pivot_table(index="config", columns="dataset", values="crit")
        rk = Sx[Sx.dataset.isin(main)].pivot_table(index="config", columns="dataset", values="rank_pct")
        pr = []
        for a_ in main:
            if a_ not in piv or piv[a_].notna().sum() < 20:
                continue
            ka = piv[a_].idxmax()
            for b_ in main:
                if b_ == a_ or b_ not in piv:
                    continue
                both = piv[[a_, b_]].dropna()
                if len(both) < 20:
                    continue
                rho, p = stats.spearmanr(both[a_], both[b_])
                # a configuration that exists only in the discovery dataset (e.g. a ROSMAP-only weight) cannot be carried over:
                # then the discovery dataset's best among the configurations screened in both is the one carried over
                kc = ka if np.isfinite(piv.at[ka, b_]) else both[a_].idxmax()
                pr.append(dict(discovery=a_, validation=b_, family_discovery=self.D[a_]["family"], family_validation=self.D[b_]["family"],
                               config_chosen_in_discovery=ka, chosen_config_screened_in_validation=bool(kc == ka), config_carried_over=kc,
                               percentile_in_validation=float(rk.at[kc, b_]),
                               validation_crit_of_choice=float(piv.at[kc, b_]), validation_best=float(both[b_].max()),
                               validation_median=float(both[b_].median()), spearman_rankings=rho, p_spearman=p, n_common_configs=len(both)))
        if pr:
            self.tsv(pd.DataFrame(pr), "C2d_discovery_to_validation_pairs.tsv")

    def _common(self, nm):
        """Configurations shared by every dataset for descriptive analyses: pre-specified primary, global best, family best."""
        out = {}
        pre = next((ckey(k) for lab, k in self.fixed if lab == "ROSMAP primary"), None)
        if pre:
            out["pre-specified: ROSMAP primary"] = pre
        if self.global_best:
            out["global best"] = self.global_best
        fb = self.fam_best.get(self.D[nm]["family"]) if hasattr(self, "fam_best") else None
        if fb:
            out["family best"] = fb
        return out

    # ------------------------------------------------------------------------------------------------ learners, models
    def panel(self):
        """One job per dataset x configuration x learner; the slowest learners and the largest datasets start first, so no
        single long job is left running alone at the end."""
        jobs = []
        algs = sorted(set(m9.ALGS_BIN) | set(m9.ALGS_CONT), key=lambda a: (a not in HEAVY, HEAVY.index(a) if a in HEAVY else 0, a))
        for a in algs:
            for nm in self._adataset():
                jobs.append((nm, "BASE", a))
                jobs += [(nm, k, a) for k in dict.fromkeys(self.sel.get(nm, {}).values())]
        self.pool("_job_panel15", jobs, "15 learners on the frozen configuration panel (one learner per job)",
                  budget_h=float(self.cfg.get("paper_panel_budget_h", 30)))
        self.log(f"panel / deep parts merged: {merge_parts(self.J)} files")

    def deep(self):
        names = self._adataset() + [n for n in self._names("sensitivity") if n in self.atask]
        self.pool("_job_base14", names, "single-miRNA and clinical models (nested-tuned)")
        first, later = [], []
        for nm in names:
            for lab, k in self.sel.get(nm, {}).items():
                (first if lab.startswith(("pre-specified", "selected", "universal")) else later).append((nm, k))
        pairs = list(dict.fromkeys(first + later))
        jobs = [(nm, k, part) for part in ("C", "B", "A") for nm, k in pairs]
        self.pool("_job_cfg15", jobs, "selected and pre-specified configurations (nested-tuned, three family groups per configuration)",
                  budget_h=float(self.cfg.get("paper_deep_budget_h", 40)))
        self.log(f"panel / deep parts merged: {merge_parts(self.J)} files")

    def every_outcome(self):
        jobs, cox = [], []
        for nm in self._names("main"):
            labs = dict(self._common(nm))
            u = self.sel.get(nm, {}).get(m14.SEL_LABELS[2])
            if u:
                labs["universal (leave-dataset-out)"] = u
            for t in self.D[nm]["tasks"]:
                for lab, k in labs.items():
                    jobs.append((nm, t["name"], _safe(lab), k))
            for sv in self.D[nm].get("surv", []):
                for lab, k in labs.items():
                    cox.append((nm, sv["name"], _safe(lab), k))
        bud = float(self.cfg.get("paper_outcome_budget_h", 24))
        self.pool("_job_allout15", jobs, "every outcome: clinical, miRNAs, pathways", budget_h=bud)
        self.pool("_job_cox15", cox, "survival (ridge Cox)", budget_h=bud)

    # ------------------------------------------------------------------------------------------------ pathways, individuals, omics
    def pathways(self):
        G = self.G
        need = set()
        for nm in self._names("main"):
            for k in self._common(nm).values():
                need.add(cparse(k)[:2])
        rc = {}
        for T, coll in need:
            if T not in G["A"] or coll not in G["coll"]:
                continue
            bins, members = m12.degree_bins(G["A"][T])
            rng = np.random.default_rng(zlib.crc32(f"{T}|{coll}".encode()) % 100000)
            rc[(T, coll)] = [m12.random_collection(G["coll"][coll], bins, members, rng) for _ in range(N_RAND_CONC)]
        _R["randcoll"] = rc
        jobs = [(nm, _safe(lab), k) for nm in self._names("main") for lab, k in self._common(nm).items()]
        bud = float(self.cfg.get("paper_info_budget_h", 12))
        self.pool("_job_assoc15", jobs, "pathway associations with every outcome (+ shared random gene groups)", budget_h=bud)
        self.pool("_job_indiv15", jobs, "individual-level analyses", budget_h=bud)
        oj = []
        for cn in ("AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_all"):
            if cn in self.D:
                for lab, k in self._common("AD-brain-ROSMAP_NS" if "AD-brain-ROSMAP_NS" in self.D else cn).items():
                    oj.append((cn, _safe(lab), k))
        if self.prot is not None or self.metab is not None:
            self.pool("_job_omics15", oj, "ROSMAP proteomics and metabolomics in the same people", budget_h=bud)
        else:
            self.log("multi-omics: no proteomics or metabolomics table could be read; skipped")

    def information(self):
        m14.Pan14.information(self)
        ext = self._names("external")
        jobs = []
        for tr in ("AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new"):
            if tr not in self.D:
                continue
            for te in ext:
                for t in self.D[te]["tasks"]:
                    if m12._task(self.D[tr], t["name"]) is None:
                        continue
                    for lab, k in self._common(tr).items():
                        jobs.append((tr, te, t["name"], _safe(lab), k))
        if jobs:
            self.pool("_job_transfer14", jobs, "external cohorts (models trained in ROSMAP, applied unchanged)")


# ======================================================================================================== statistics helpers
def nemenyi_cd(k, n, alpha=0.05):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def friedman_table(M):
    """M: blocks x learners (higher = better). Mean ranks (1 = best), Friedman test, Nemenyi critical difference."""
    M = M.dropna(axis=0, how="any")
    if M.shape[0] < 3 or M.shape[1] < 3:
        return None, None
    R = M.rank(axis=1, ascending=False)
    chi, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
    cd = nemenyi_cd(M.shape[1], M.shape[0])
    tab = pd.DataFrame(dict(mean_rank=R.mean(), median_value=M.median(), mean_value=M.mean(), blocks=M.shape[0]))
    tab["learner_type"] = [LEARNER_TYPE.get(a, "other") for a in tab.index]
    tab = tab.sort_values("mean_rank")
    best = tab.mean_rank.iloc[0]
    tab["within_cd_of_best"] = tab.mean_rank - best <= cd
    tab.index.name = "learner"
    return tab.reset_index(), dict(friedman_chi2=chi, friedman_p=p, critical_difference=cd,
                                                                        learners=M.shape[1], blocks=M.shape[0])


def cross_fit_select(cands, f, y, kind):
    """cands: {name: oof}. Choose on folds 1-5, judge on 6-10 and the reverse; returns the combined prediction and choices."""
    ok = {k: v for k, v in cands.items() if v is not None and np.isfinite(v).mean() > 0.8}
    if not ok:
        return None, None, None
    sa = {k: metric(y, np.where(f < 5, v, np.nan), kind) for k, v in ok.items()}
    sb = {k: metric(y, np.where(f >= 5, v, np.nan), kind) for k, v in ok.items()}
    sa = {k: v for k, v in sa.items() if np.isfinite(v)}
    sb = {k: v for k, v in sb.items() if np.isfinite(v)}
    if not sa or not sb:
        return None, None, None
    ca, cb = max(sorted(sa), key=lambda k: sa[k]), max(sorted(sb), key=lambda k: sb[k])
    return np.where(f >= 5, ok[ca], ok[cb]), ca, cb


def meta_rows(h, keys):
    """Random-effects pooled difference on the rank-correlation scale (binary x2) with sign counts."""
    h = h[np.isfinite(h.difference) & np.isfinite(h.se) & (h.se > 0)]
    if not len(h):
        return None
    f = np.where(h.kind == "binary", 2.0, 1.0)
    eff, se = h.difference.values * f, h.se.values * f
    pos = int((h.difference > 0).sum())
    r = dict(keys, k=len(h), positive=pos, significant_positive=int(((h.difference > 0) & (h.p < 0.05)).sum()),
             significant_negative=int(((h.difference < 0) & (h.p < 0.05)).sum()), median_difference=h.difference.median())
    if len(h) >= 2:
        mu, z, tau2, I2, k = p8.random_effects(eff, se ** 2)
        sem = abs(mu / z) if z else np.nan
        r.update(pooled_rankcorr=mu, ci_low=mu - 1.96 * sem, ci_high=mu + 1.96 * sem, p=2 * stats.norm.sf(abs(z)), I2=I2,
                 sign_test_p=stats.binomtest(pos, len(h)).pvalue)
    else:
        r.update(pooled_rankcorr=eff[0], ci_low=eff[0] - 1.96 * se[0], ci_high=eff[0] + 1.96 * se[0], p=h.p.iloc[0])
    return r


def boot_cindex_diff(t, e, ra, rb, groups, B=500, seed=0):
    ok = np.isfinite(ra) & np.isfinite(rb)
    t, e, ra, rb, groups = t[ok], e[ok], ra[ok], rb[ok], np.asarray(groups)[ok]
    d0 = cindex(t, e, ra) - cindex(t, e, rb)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = pd.Series(np.arange(len(t))).groupby(groups).apply(list).to_dict()
    bs = []
    for _ in range(B):
        ix = np.concatenate([pos[x] for x in rng.choice(ug, len(ug))])
        bs.append(cindex(t[ix], e[ix], ra[ix]) - cindex(t[ix], e[ix], rb[ix]))
    bs = np.array(bs)
    se = float(np.nanstd(bs))
    return d0, se, float(2 * stats.norm.sf(abs(d0) / se)) if se > 0 else np.nan


class Paper15Collect(Paper15Steps):
    def collect(self):
        merge_parts(self.J)
        parts = (("screen", m14.Pan14.collect_screen), ("screen groups", Paper15Collect.collect_screen15),
                 ("deep", m14.Pan14.collect_deep), ("sequencing before / after", Paper15Collect.collect_seq),
                 ("learners", Paper15Collect.collect_learners), ("best algorithms", Paper15Collect.collect_best),
                 ("every outcome", Paper15Collect.collect_allout), ("survival", Paper15Collect.collect_cox),
                 ("pathways", Paper15Collect.collect_assoc), ("individuals", Paper15Collect.collect_indiv),
                 ("multi-omics", Paper15Collect.collect_omics), ("size", m14.Pan14.collect_size),
                 ("robustness", m14.Pan14.collect_robust), ("transfer", m14.Pan14.collect_transfer), ("biology", m14.Pan14.collect_bio))
        for nm, fn in parts:
            try:
                fn(self)
            except Exception as e:  # noqa: BLE001
                self.log(f"collect {nm} FAILED: {e}\n{traceback.format_exc()}")

    def _rd(self, n):
        p = os.path.join(self.T, n)
        return pd.read_csv(p, sep="\t") if os.path.exists(p) else None

    # ------------------------------------------------------------------------------------------------ screen: groups, evidence
    def collect_screen15(self):
        Sx = getattr(self, "Sx", None)
        if Sx is None or not len(Sx):
            return
        Sx = Sx.copy()
        Sx["T_base"] = Sx["T"].str.split("@").str[0]
        rows = []
        for c in ("group", "evidence", "database"):
            for fam, g in [("all datasets", Sx)] + list(Sx.groupby("family")):
                for lev, h in g.groupby(c):
                    rows.append(dict(component=c, level=lev, family=fam, mean_percentile=h.rank_pct.mean(), median_score=h.crit.median(),
                                     datasets=h.dataset.nunique(), n=len(h)))
        self.tsv(pd.DataFrame(rows), "C1e_screen_groups_evidence_databases.tsv")
        # paired tests: every database at all evidence vs strong evidence vs single lab methods, same collection/weight/method
        out = []
        pairs = []
        for T in Sx["T_base"].unique():
            if T.endswith("_all") and T.replace("_all", "_strong") in set(Sx.T_base):
                pairs.append((T, T.replace("_all", "_strong"), "all vs strong evidence"))
            if T == "tarbase_all":
                for o in ("tarbase_high", "tarbase_low", "tarbase_neural"):
                    if o in set(Sx.T_base):
                        pairs.append((T, o, f"TarBase all vs {o.split('_')[1]}"))
            if T.startswith("tier_"):
                ph = "mtb_phase1_all"
                if ph in set(Sx.T_base):
                    pairs.append((T, ph, f"single lab method ({T.split('_')[1]}) vs all evidence"))
            if T.endswith("_conf"):
                b = T.replace("_conf", "_all")
                if b in set(Sx.T_base):
                    pairs.append((T, b, "evidence-weighted vs all evidence"))
        for b in sorted(set(Sx.T_base)):
            if f"{b}@dil0.5" in set(Sx["T"]):
                pairs.append((f"{b}@dil0.5", b, "dilution 0.5 vs none"))
            if f"{b}@dil1" in set(Sx["T"]):
                pairs.append((f"{b}@dil1", b, "dilution 1 vs none"))
        key = ["dataset", "collection", "W", "method"]
        for a, b, lab in pairs:
            A_ = Sx[Sx["T"] == a].set_index(key).crit
            B_ = Sx[Sx["T"] == b].set_index(key).crit
            j = pd.concat([A_.rename("a"), B_.rename("b")], axis=1).dropna()
            if len(j) < 10:
                continue
            per_ds = (j.a - j.b).groupby(level=0).mean()
            fams = Sx.drop_duplicates("dataset").set_index("dataset").family
            for fam, h in [("all datasets", per_ds)] + list(per_ds.groupby(fams.reindex(per_ds.index).values)):
                out.append(dict(comparison=lab, a=a, b=b, family=fam, datasets=len(h), median_difference=h.median(),
                                datasets_a_better=int((h > 0).sum()),
                                wilcoxon_p=stats.wilcoxon(h)[1] if len(h) >= 5 and (h != 0).any() else np.nan))
        if out:
            O = pd.DataFrame(out)
            O["fdr"] = p8.bh(O.wilcoxon_p.fillna(1).values)
            self.tsv(O, "C1f_evidence_and_dilution_paired.tsv")
        # group 1 vs group 2: best in each group per dataset, and out-of-sample selection
        g = Sx.groupby(["dataset", "family", "group"]).crit.max().unstack()
        if {"group 1", "group 2"} <= set(g.columns):
            dd = (g["group 2"] - g["group 1"]).dropna()
            self.tsv(pd.DataFrame([dict(family=f_, datasets=len(h), median_gain_group2_over_group1=h.median(), datasets_group2_better=int((h > 0).sum()),
                                        wilcoxon_p=stats.wilcoxon(h)[1] if len(h) >= 5 and (h != 0).any() else np.nan)
                                   for f_, h in [("all datasets", dd)] + list(dd.groupby(level=1))]), "C1g_group2_vs_group1_in_sample.tsv")

    # ------------------------------------------------------------------------------------------------ sequencing before / after
    def collect_seq(self):
        rows = []
        for f in glob.glob(os.path.join(self.J, "deep", "*.pkl")):
            o = pd.read_pickle(f)
            if "|uncorrected" not in str(o.get("dataset")):
                continue
            base = o["dataset"].split("|")[0]
            g = os.path.join(self.J, "deep", os.path.basename(f).replace(_safe(o["dataset"]), _safe(base)))
            if not os.path.exists(g):
                continue
            c = pd.read_pickle(g)
            if not o.get("oof") or not c.get("oof"):
                continue
            y, kind, grp, seed = self._y(base)
            for key in set(o["oof"]) & set(c["oof"]):
                pa, pb = c["oof"][key], o["oof"][key]
                dd, se, pv = m13._paired(y, pa, pb, kind, grp, seed)
                rows.append(dict(dataset=base, config=o.get("config") or "none (miRNA / clinical models)", alg=key[0], features=key[1], kind=kind,
                                 corrected=metric(y, pa, kind), uncorrected=metric(y, pb, kind), difference=dd, se=se, p=pv))
        if rows:
            Q = pd.DataFrame(rows)
            Q["fdr"] = p8.bh(Q.p.fillna(1).values)
            self.tsv(Q, "Q2_sequencing_correction_performance_before_after.tsv")

    # ------------------------------------------------------------------------------------------------ learners
    def _panel(self):
        P = {}
        for f in glob.glob(os.path.join(self.J, "panel", "*.pkl")):
            o = pd.read_pickle(f)
            P[(o["dataset"], o["config"])] = o
        return P

    def collect_learners(self):
        P = self._panel()
        if not P:
            return
        lab_of = {}
        for nm, s in self.sel.items():
            for lab, k in s.items():
                lab_of.setdefault((nm, k), []).append(lab)
        rows, cmp = [], []
        for (nm, k), o in P.items():
            if nm not in self.atask:
                continue
            y, kind, g, seed = self._y(nm)
            for (alg, fam), p in o["oof"].items():
                v = metric(y, p, kind)
                rows.append(dict(dataset=nm, family=self.D[nm]["family"], kind=kind, config=k, labels="; ".join(lab_of.get((nm, k), [])) if k != "BASE" else "",
                                 alg=alg, learner_type=LEARNER_TYPE.get(alg, "other"), features=fam, value=v))
            if k != "BASE" and (nm, "BASE") in P:
                b = P[(nm, "BASE")]["oof"]
                for (alg, fam), p in o["oof"].items():
                    other = fam.replace("pathways", "miRNAs")
                    if (alg, other) in b:
                        dd, se, pv = m13._paired(y, p, b[(alg, other)], kind, g, seed)
                        cmp.append(dict(dataset=nm, family=self.D[nm]["family"], kind=kind, config=k, labels="; ".join(lab_of.get((nm, k), [])),
                                        alg=alg, learner_type=LEARNER_TYPE.get(alg, "other"), comparison=f"{fam} vs {other}",
                                        value_a=metric(y, p, kind), value_b=metric(y, b[(alg, other)], kind), difference=dd, se=se, p=pv))
        L = pd.DataFrame(rows)
        self.tsv(L, "L1_learners_all_models.tsv.gz")
        out, summ = [], []
        for fam in PANEL_FAMS:
            for kind in ("binary", "continuous"):
                for grp, h in [("all datasets", L)] + list(L.groupby("family")):
                    h = h[(h.features == fam) & (h.kind == kind)]
                    if not len(h):
                        continue
                    M = h.pivot_table(index=["dataset", "config"], columns="alg", values="value")
                    tab, st = friedman_table(M)
                    if tab is None:
                        continue
                    out.append(tab.assign(features=fam, kind=kind, family=grp))
                    summ.append(dict(features=fam, kind=kind, family=grp, **st, best=tab.learner.iloc[0],
                                     tied_with_best=", ".join(tab[tab.within_cd_of_best].learner)))
        if out:
            self.tsv(pd.concat(out), "L2_learner_mean_ranks_nemenyi.tsv")
            self.tsv(pd.DataFrame(summ), "L2b_friedman_tests.tsv")
        if len(L):
            T_ = L[L.features.isin(["pathways + clinical", "pathways"])]
            ty = T_.groupby(["family", "learner_type"]).value.median().unstack(0)
            self.tsv(ty.reset_index(), "L4_learner_type_median_by_family.tsv")
        if cmp:
            Cm = pd.DataFrame(cmp)
            Cm["fdr"] = p8.bh(Cm.p.fillna(1).values)
            self.tsv(Cm, "L3_pathways_vs_mirnas_by_learner.tsv")
            M = []
            for (alg, cp), h in Cm.groupby(["alg", "comparison"]):
                for fam, hh in [("all datasets", h)] + list(h.groupby("family")):
                    r = meta_rows(hh.drop_duplicates(["dataset", "config"]), dict(alg=alg, learner_type=LEARNER_TYPE.get(alg, "other"), comparison=cp, family=fam))
                    if r:
                        M.append(r)
            self.tsv(pd.DataFrame(M), "L3b_pathway_gain_by_learner_meta.tsv")
            try:
                import statsmodels.formula.api as smf
                h = Cm[Cm.comparison.str.contains("clinical")].copy() if Cm.comparison.str.contains("clinical").any() else Cm.copy()
                h["gain"] = np.where(h.kind == "binary", 2 * h.difference, h.difference)
                h = h.dropna(subset=["gain"])
                fit = smf.mixedlm("gain ~ C(learner_type, Treatment('penalised linear'))", h, groups=h["dataset"]).fit(method="lbfgs")
                self.tsv(pd.DataFrame(dict(term=fit.params.index, coef=fit.params.values, se=fit.bse.reindex(fit.params.index).values,
                                           p=fit.pvalues.reindex(fit.params.index).values)), "L5_mixed_model_gain_by_learner_type.tsv")
            except Exception as e:  # noqa: BLE001
                self.log(f"  mixed model of learner types not fitted: {e}")

    # ------------------------------------------------------------------------------------------------ best algorithms
    def collect_best(self):
        P = self._panel()
        if not P:
            return
        rows, choices = [], []
        L = self._rd("L1_learners_all_models.tsv.gz")
        for nm in self._adataset():
            if (nm, "BASE") not in P:
                continue
            y, kind, g, seed = self._y(nm)
            f = P[(nm, "BASE")]["folds"]
            base = P[(nm, "BASE")]["oof"]
            hasc = any(fam == "clinical" for _, fam in base)
            pwf, mif = ("pathways + clinical", "miRNAs + clinical") if hasc else ("pathways", "miRNAs")
            pw = {}
            for (nm2, k), o in P.items():
                if nm2 == nm and k != "BASE":
                    for (alg, fam), p in o["oof"].items():
                        if fam == pwf:
                            pw[f"{k} || {alg}"] = p
            mi = {alg: p for (alg, fam), p in base.items() if fam == mif}
            cl = {alg: p for (alg, fam), p in base.items() if fam == "clinical"}
            sel = {}
            for nmx, cands in (("pathways", pw), ("miRNAs", mi), ("clinical", cl)):
                pred, ca, cb = cross_fit_select(cands, f, y, kind)
                if pred is not None:
                    sel[nmx] = pred
                    choices.append(dict(dataset=nm, family=self.D[nm]["family"], model=nmx, candidates=len(cands),
                                        chosen_on_folds_1_5=ca, chosen_on_folds_6_10=cb, selection_free_value=metric(y, pred, kind)))
            for a, b in (("pathways", "miRNAs"), ("pathways", "clinical"), ("miRNAs", "clinical")):
                if a in sel and b in sel:
                    dd, se, pv = m13._paired(y, sel[a], sel[b], kind, g, seed)
                    rows.append(dict(dataset=nm, family=self.D[nm]["family"], kind=kind, n=len(y), comparison=f"best {a} vs best {b} (cross-fitted)",
                                     value_a=metric(y, sel[a], kind), value_b=metric(y, sel[b], kind), difference=dd, se=se, p=pv))
        if choices:
            self.tsv(pd.DataFrame(choices), "B1_best_algorithm_per_dataset_cross_fitted.tsv")
        if rows:
            B = pd.DataFrame(rows)
            B["fdr"] = p8.bh(B.p.fillna(1).values)
            self.tsv(B, "B2_best_algorithms_compared.tsv")
            M = []
            for cp, h in B.groupby("comparison"):
                for fam, hh in [("all datasets", h)] + list(h.groupby("family")):
                    r = meta_rows(hh, dict(comparison=cp, family=fam))
                    if r:
                        M.append(r)
            self.tsv(pd.DataFrame(M), "B3_best_algorithms_meta.tsv")
        # family and global algorithm (learner by leave-dataset-out mean percentile, configuration = universal choice)
        if L is not None and len(L):
            h = L[L.features.isin(["pathways + clinical", "pathways"]) & L.labels.fillna("").str.contains("universal")]
            h = h.assign(pct=h.groupby(["dataset", "features"]).value.rank(pct=True))
            out = []
            for nm in h.dataset.unique():
                fam = self.D[nm]["family"]
                for scope, oth in (("disease family", h[(h.dataset != nm) & (h.family == fam)]), ("all datasets", h[h.dataset != nm])):
                    if oth.dataset.nunique() < 2:
                        continue
                    m = oth.groupby("alg").pct.mean().sort_values(ascending=False)
                    mine = h[(h.dataset == nm)].set_index("alg").value
                    out.append(dict(dataset=nm, family=fam, scope=scope, learner=m.index[0], learner_type=LEARNER_TYPE.get(m.index[0], "other"),
                                    configuration=self.sel.get(nm, {}).get(m14.SEL_LABELS[2]), value=mine.get(m.index[0], np.nan),
                                    best_learner_in_dataset=mine.idxmax() if len(mine) else None, best_value_in_dataset=mine.max() if len(mine) else np.nan))
            if out:
                self.tsv(pd.DataFrame(out), "B4_family_and_global_algorithm_leave_dataset_out.tsv")

    # ------------------------------------------------------------------------------------------------ every outcome
    def collect_allout(self):
        rows, cmp, risk = [], [], []
        for f in glob.glob(os.path.join(self.J, "allout", "*.pkl")):
            o = pd.read_pickle(f)
            if not o.get("oof"):
                continue
            nm, task = o["dataset"], o["task"]
            d = self.D[nm]
            t = m12._task(d, task)
            _, r_, _, y = t["tiers"][0]
            kind, g = o["kind"], d["groups"][r_]
            tag = dict(dataset=nm, family=o["family"], task=task, task_class=o["task_class"], primary=o["primary"], kind=kind, n=o["n"],
                       label=o["label"], config=o["config"])
            for (alg, fam), p in o["oof"].items():
                rows.append(dict(tag, alg=alg, features=fam, value=metric(y, p, kind)))
            for alg in m14.CURVE_ALGS[kind]:
                pairs = [("pathways + clinical", "clinical"), ("pathways + clinical", "miRNAs + clinical"), ("pathways", "miRNAs"),
                         ("miRNAs + clinical", "clinical")]
                pairs += [(f"pathways + {c}", f"clinical: {c}") for c in o.get("clin_names", [])]
                for a, b in pairs:
                    pa, pb = o["oof"].get((alg, a)), o["oof"].get((alg, b))
                    if pa is None or pb is None:
                        continue
                    dd, se, pv = m13._paired(y, pa, pb, kind, g, zlib.crc32(f"{nm}{task}".encode()) % 1000)
                    cmp.append(dict(tag, alg=alg, comparison=f"{a} vs {b}", value_a=metric(y, pa, kind), value_b=metric(y, pb, kind),
                                    difference=dd, se=se, p=pv))
                p = o["oof"].get((alg, "pathways + clinical")) if (alg, "pathways + clinical") in o["oof"] else o["oof"].get((alg, "pathways"))
                if p is not None and kind == "binary" and alg == "LR_L2":
                    ok = np.isfinite(p)
                    qn = pd.qcut(pd.Series(p[ok]).rank(method="first"), 5, labels=False).values
                    rate = [float(y[ok][qn == q].mean()) for q in range(5)]
                    a, b = y[ok][qn == 4], y[ok][qn == 0]
                    orr, pv = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
                    risk.append(dict(tag, case_rate_by_risk_quintile=";".join(f"{v:.3f}" for v in rate), odds_ratio_top_vs_bottom=orr, p=pv))
        if rows:
            self.tsv(pd.DataFrame(rows), "O1_every_outcome_models.tsv.gz")
        if cmp:
            C = pd.DataFrame(cmp)
            C["fdr"] = p8.bh(C.p.fillna(1).values)
            self.tsv(C, "O2_every_outcome_comparisons.tsv.gz")
            M = []
            for (lab, cp, alg), h in C[~C.comparison.str.contains("vs clinical:", regex=False)].groupby(["label", "comparison", "alg"]):
                for grp, hh in [("all outcomes", h)] + list(h.groupby("task")) + list(h.groupby("family")):
                    r = meta_rows(hh, dict(label=lab, comparison=cp, alg=alg, group=grp))
                    if r:
                        M.append(r)
            self.tsv(pd.DataFrame(M), "O3_every_outcome_meta.tsv")
        if risk:
            self.tsv(pd.DataFrame(risk), "I4_risk_stratification_quintiles.tsv")

    def collect_cox(self):
        rows, cmp = [], []
        for f in glob.glob(os.path.join(self.J, "cox", "*.pkl")):
            o = pd.read_pickle(f)
            if not o.get("oof"):
                continue
            tag = dict(dataset=o["dataset"], family=o["family"], survival=o["survival"], label=o["label"], config=o["config"], n=len(o["t"]),
                       events=int(o["e"].sum()))
            for fam, r in o["oof"].items():
                rows.append(dict(tag, features=fam, c_index=cindex(o["t"], o["e"], r)))
            for a, b in (("pathways + clinical", "clinical"), ("pathways + clinical", "miRNAs + clinical"), ("pathways", "miRNAs")):
                if a in o["oof"] and b in o["oof"]:
                    dd, se, pv = boot_cindex_diff(o["t"], o["e"], o["oof"][a], o["oof"][b], o["groups"], B=300)
                    cmp.append(dict(tag, comparison=f"{a} vs {b}", difference=dd, se=se, p=pv))
            r = o["oof"].get("pathways + clinical", o["oof"].get("pathways"))
            if r is not None:
                ok = np.isfinite(r)
                q = pd.qcut(pd.Series(r[ok]).rank(method="first"), 4, labels=False).values
                rows.append(dict(tag, features="risk quartiles of the pathway model (log-rank p)", c_index=np.nan,
                                 logrank_p=logrank_k(o["t"][ok], o["e"][ok], q)))
        if rows:
            self.tsv(pd.DataFrame(rows), "S1_survival_cindex.tsv")
        if cmp:
            C = pd.DataFrame(cmp)
            C["fdr"] = p8.bh(C.p.fillna(1).values)
            self.tsv(C, "S2_survival_comparisons.tsv")

    # ------------------------------------------------------------------------------------------------ pathway concordance
    def collect_assoc(self):
        A = [pd.read_pickle(f) for f in glob.glob(os.path.join(self.J, "assoc", "*.pkl"))]
        if not A:
            return
        long = []
        for o in A:
            for t in o["tasks"]:
                long.append(pd.DataFrame(dict(dataset=o["dataset"], family=o["family"], context=o["context"], tissue=o["tissue"], label=o["label"],
                                              config=o["config"], task=t["task"], disease_contrast=t["disease_contrast"], n=t["n"], df=t["df"],
                                              pathway=t["pathways"], r=t["r"], z=t["z"])))
        Lg = pd.concat(long, ignore_index=True)
        Lg["p"] = 2 * stats.norm.sf(np.abs(Lg.z))
        Lg["fdr"] = Lg.groupby(["dataset", "label", "task"]).p.transform(lambda p: p8.bh(p.values))
        self.tsv(Lg, "P1_pathway_associations_all.tsv.gz")
        Dc = Lg[Lg.disease_contrast]
        typ = lambda fam: "cancer" if "cancer" in fam else "neurodegenerative"  # noqa: E731
        samp = lambda fam: "serum" if "serum" in fam else "tissue"  # noqa: E731
        pairs = []
        for lab, h in Dc.groupby("label"):
            W = h.pivot_table(index="pathway", columns="dataset", values="z")
            meta = h.drop_duplicates("dataset").set_index("dataset")
            ds = list(W.columns)
            rnd = {o["dataset"]: o["random"] for o in A if o["label"] == lab}
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    a, b = ds[i], ds[j]
                    v = W[[a, b]].dropna()
                    if len(v) < 20:
                        continue
                    ca, cb = set(meta.loc[a, "context"].split("+")), set(meta.loc[b, "context"].split("+"))
                    cat = "same disease" if ca & cb else "same disease type" if typ(meta.loc[a, "family"]) == typ(meta.loc[b, "family"]) else "different disease types"
                    rho = stats.spearmanr(v[a], v[b])[0]
                    agree = float((np.sign(v[a]) == np.sign(v[b])).mean())
                    nr = []
                    for ra in rnd.get(a, []):
                        rb = next((x for x in rnd.get(b, []) if x["draw"] == ra["draw"]), None)
                        if rb is None:
                            continue
                        sa, sb = pd.Series(ra["z"], index=ra["pathways"]), pd.Series(rb["z"], index=rb["pathways"])
                        c = pd.concat([sa, sb], axis=1).dropna()
                        if len(c) >= 20:
                            nr.append(stats.spearmanr(c.iloc[:, 0], c.iloc[:, 1])[0])
                    pairs.append(dict(label=lab, dataset_a=a, dataset_b=b, family_a=meta.loc[a, "family"], family_b=meta.loc[b, "family"],
                                      category=cat, same_sample_type=samp(meta.loc[a, "family"]) == samp(meta.loc[b, "family"]), pathways=len(v),
                                      spearman=rho, sign_agreement=agree, sign_test_p=stats.binomtest(int(agree * len(v)), len(v)).pvalue,
                                      random_groups_mean=np.mean(nr) if nr else np.nan, random_groups_sd=np.std(nr) if len(nr) > 1 else np.nan,
                                      z_vs_random_groups=(rho - np.mean(nr)) / np.std(nr) if len(nr) > 2 and np.std(nr) > 0 else np.nan))
        if pairs:
            Pp = pd.DataFrame(pairs)
            self.tsv(Pp, "P2_concordance_between_datasets.tsv")
            s = []
            for (lab, cat), h in Pp.groupby(["label", "category"]):
                s.append(dict(label=lab, category=cat, pairs=len(h), median_spearman=h.spearman.median(), median_random_groups=h.random_groups_mean.median(),
                              median_sign_agreement=h.sign_agreement.median(), pairs_above_random=int((h.z_vs_random_groups > 1.96).sum()),
                              wilcoxon_p_vs_random=stats.wilcoxon((h.spearman - h.random_groups_mean).dropna())[1]
                              if (h.spearman - h.random_groups_mean).dropna().shape[0] >= 5 else np.nan))
            for lab, h in Pp.groupby("label"):
                a_, b_ = h[h.category == "same disease"].spearman.dropna(), h[h.category != "same disease"].spearman.dropna()
                if len(a_) >= 3 and len(b_) >= 3:
                    s.append(dict(label=lab, category="same disease > others (Mann-Whitney)", pairs=len(a_) + len(b_),
                                  median_spearman=a_.median() - b_.median(), wilcoxon_p_vs_random=stats.mannwhitneyu(a_, b_, alternative="greater")[1]))
            self.tsv(pd.DataFrame(s), "P3_concordance_summary.tsv")
        # pathway meta-analysis per grouping: shared, disease type, sample type, disease
        Dc = Dc.assign(type=Dc.family.map(typ), sample=Dc.family.map(samp), fz=np.arctanh(np.clip(Dc.r, -0.999, 0.999)),
                       v=1.0 / np.maximum(Dc.df, 1))
        M = []
        groups = [("all diseases", Dc)] + [(f"type: {k}", h) for k, h in Dc.groupby("type")] + [(f"sample: {k}", h) for k, h in Dc.groupby("sample")] + \
                 [(f"disease: {k}", h) for k, h in Dc.groupby("context")]
        for gname, h in groups:
            for (lab, pw), q in h.groupby(["label", "pathway"]):
                if len(q) < 2:
                    if len(q) == 1:
                        M.append(dict(group=gname, label=lab, pathway=pw, k=1, pooled_r=float(np.tanh(q.fz.iloc[0])), z=float(q.z.iloc[0]),
                                      p=float(q.p.iloc[0]), I2=np.nan, same_sign_share=1.0))
                    continue
                mu, z, tau2, I2, k = p8.random_effects(q.fz.values, q.v.values)
                M.append(dict(group=gname, label=lab, pathway=pw, k=k, pooled_r=float(np.tanh(mu)), z=z, p=2 * stats.norm.sf(abs(z)), I2=I2,
                              same_sign_share=float(max((q.fz > 0).mean(), (q.fz < 0).mean()))))
        if M:
            Mt = pd.DataFrame(M)
            Mt["fdr"] = Mt.groupby(["group", "label"]).p.transform(lambda p: p8.bh(p.values))
            self.tsv(Mt, "P4_pathway_meta_by_grouping.tsv.gz")
            cls = []
            for lab, h in Mt.groupby("label"):
                W = h.pivot_table(index="pathway", columns="group", values="fdr")
                Wr = h.pivot_table(index="pathway", columns="group", values="pooled_r")
                Ws = h.pivot_table(index="pathway", columns="group", values="same_sign_share")
                for pw in W.index:
                    f_ = W.loc[pw]
                    r_ = Wr.loc[pw]
                    tags = []
                    if f_.get("all diseases", 1) < 0.05 and Ws.loc[pw].get("all diseases", 0) >= 0.8:
                        tags.append("shared by all diseases")
                    for a_, b_ in (("type: cancer", "type: neurodegenerative"), ("type: neurodegenerative", "type: cancer"),
                                   ("sample: tissue", "sample: serum"), ("sample: serum", "sample: tissue")):
                        if f_.get(a_, 1) < 0.05 and not (f_.get(b_, 1) < 0.05 and np.sign(r_.get(b_, 0)) == np.sign(r_.get(a_, 0))):
                            tags.append(f"{a_.split(': ')[1]}-specific")
                    dis = [c for c in W.columns if c.startswith("disease: ") and f_.get(c, 1) < 0.05]
                    if len(dis) == 1:
                        tags.append(f"specific to {dis[0].split(': ')[1]}")
                    if tags:
                        cls.append(dict(label=lab, pathway=pw, classes="; ".join(tags), pooled_r_all=r_.get("all diseases", np.nan),
                                        fdr_all=f_.get("all diseases", np.nan), diseases_significant=", ".join(c.split(": ")[1] for c in dis)))
            if cls:
                self.tsv(pd.DataFrame(cls), "P5_shared_type_sample_and_disease_specific_pathways.tsv")

    # ------------------------------------------------------------------------------------------------ individuals and omics
    def collect_indiv(self):
        E, Cl, Co = [], [], []
        for f in glob.glob(os.path.join(self.J, "indiv", "*.pkl")):
            o = pd.read_pickle(f)
            tag = dict(dataset=o["dataset"], family=o["family"], label=o["label"], config=o["config"])
            E += [dict(tag, **r) for r in o.get("enrichment", [])]
            Cl += [dict(tag, **r) for r in o.get("clusters", [])]
            Co += [dict(tag, **r) for r in o.get("cluster_outcomes", [])]
        if E:
            Ed = pd.DataFrame(E)
            Ed["fdr"] = Ed.groupby(["dataset", "label", "side"]).p.transform(lambda p: p8.bh(p.values))
            self.tsv(Ed[Ed.fdr < 0.25].sort_values("p"), "I1_case_enrichment_in_extreme_deciles.tsv")
            self.tsv(Ed.groupby(["dataset", "family", "label", "side"]).apply(lambda h: pd.Series(dict(pathways=len(h), fdr05=int((h.fdr < 0.05).sum()),
                                                                                                       median_or=h.odds_ratio.replace(np.inf, np.nan).median()))).reset_index(),
                     "I1b_case_enrichment_summary.tsv")
        if Cl:
            self.tsv(pd.DataFrame(Cl), "I2_case_subgroups.tsv")
        if Co:
            C = pd.DataFrame(Co)
            C["fdr"] = p8.bh(C.p.fillna(1).values)
            self.tsv(C, "I3_subgroup_outcomes.tsv")

    def collect_omics(self):
        Pr, Pn, Mt, Ms, Md = [], [], [], [], []
        for f in glob.glob(os.path.join(self.J, "omics", "*.pkl")):
            o = pd.read_pickle(f)
            tag = dict(cohort=o["cohort"], label=o["label"], config=o["config"])
            Pr += [dict(tag, **r) for r in o.get("protein", [])]
            Pn += [dict(tag, **r) for r in o.get("protein_null", [])]
            Mt += [dict(tag, **r) for r in o.get("metab", [])]
            if o.get("metab_summary"):
                Ms.append(dict(tag, **o["metab_summary"]))
            Md += [dict(tag, **r) for r in o.get("mediation", [])]
        if Pr:
            P = pd.DataFrame(Pr)
            P["fdr"] = P.groupby(["cohort", "label"]).p.transform(lambda p: p8.bh(p.values))
            self.tsv(P, "M1_pathway_score_vs_own_proteins.tsv")
            s = []
            for (c, lab), h in P.groupby(["cohort", "label"]):
                nl = pd.DataFrame(Pn)
                nl = nl[(nl.cohort == c) & (nl.label == lab)] if len(nl) else nl
                med = h.r.median()
                s.append(dict(cohort=c, label=lab, pathways=len(h), median_r=med, share_negative=float((h.r < 0).mean()),
                              fdr05_negative=int(((h.fdr < 0.05) & (h.r < 0)).sum()), fdr05_positive=int(((h.fdr < 0.05) & (h.r > 0)).sum()),
                              null_median_r=nl.median_r.mean() if len(nl) else np.nan, null_sd=nl.median_r.std() if len(nl) > 1 else np.nan,
                              z_vs_random_groups=(med - nl.median_r.mean()) / nl.median_r.std() if len(nl) > 2 and nl.median_r.std() > 0 else np.nan))
            self.tsv(pd.DataFrame(s), "M2_protein_summary_vs_random_groups.tsv")
        if Ms:
            self.tsv(pd.DataFrame(Ms), "M3_metabolite_association_summary.tsv")
        if Mt:
            self.tsv(pd.DataFrame(Mt), "M3b_metabolite_associations_fdr05.tsv")
        if Md:
            self.tsv(pd.DataFrame(Md), "M4_mediation_score_protein_AD.tsv")


# ======================================================================================================== figures
FAM_ORDER = ["AD brain (ROSMAP)", "AD brain (GEO)", "dementia serum (GSE120584)", "cancer tissue (TCGA)", "cancer serum (GSE211692)"]
FAM_COL = {"AD brain (ROSMAP)": "#C8102E", "AD brain (GEO)": "#E8768A", "dementia serum (GSE120584)": "#7B3294",
           "cancer tissue (TCGA)": "#1F4E79", "cancer serum (GSE211692)": "#E08214", "all datasets": "#000000"}
TYPE_COL = {"penalised linear": "#1F4E79", "discriminant": "#2E86C1", "linear SVM": "#5DADE2", "kernel SVM": "#9B59B6",
            "nearest neighbours": "#A6ACAF", "naive Bayes": "#7F8C8D", "bagged trees": "#E08214", "boosted trees": "#C0392B",
            "neural network": "#16A085", "ensemble": "#6E2C00"}


def _cd_diagram(ax, tab, cd, title):
    tab = tab.sort_values("mean_rank")
    k = len(tab)
    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(0, 1)
    ax.hlines(0.8, lo, hi, color="black", lw=0.8)
    for r in range(lo, hi + 1):
        ax.vlines(r, 0.78, 0.82, color="black", lw=0.6)
        ax.text(r, 0.86, str(r), ha="center", fontsize=5.5)
    half = (k + 1) // 2
    for i, (_, row) in enumerate(tab.iterrows()):
        left = i < half
        y = 0.65 - 0.085 * (i if left else i - half)
        x = row.mean_rank
        ax.plot([x, x], [0.8, y], color=TYPE_COL.get(row.learner_type, "#555555"), lw=0.7)
        xe = lo - 0.3 if left else hi + 0.3
        ax.plot([x, xe], [y, y], color=TYPE_COL.get(row.learner_type, "#555555"), lw=0.7)
        ax.text(xe + (-0.05 if left else 0.05), y, f"{row.learner} ({x:.1f})", ha="right" if left else "left", va="center", fontsize=5.5,
                color=TYPE_COL.get(row.learner_type, "#333333"))
    best = tab.mean_rank.iloc[0]
    ax.plot([best, best + cd], [0.92, 0.92], color="#C8102E", lw=2)
    ax.text(best + cd / 2, 0.96, f"CD = {cd:.2f}", ha="center", fontsize=5.5, color="#C8102E")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=7)


class Paper15Figures(Paper15Collect):
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                             "savefig.dpi": 300, "savefig.bbox": "tight"})
        os.makedirs(self.F, exist_ok=True)
        try:
            m14.Pan14.figures(self)
            for a, b in (("F1_screen_components.png", "S01_screen_components_by_database.png"), ("F2_per_dataset_models.png", "F09b_per_dataset_nested_models.png"),
                         ("F3_meta_analysis.png", "F09_meta_analysis.png"), ("F4_learning_curves.png", "F17_learning_curves.png"),
                         ("F5_complementarity.png", "F18_complementarity.png"), ("F6_robustness_transfer.png", "F19_robustness_transfer.png"),
                         ("F7_biology.png", "F20_pathway_score_vs_own_mrna.png")):
                if os.path.exists(os.path.join(self.F, a)):
                    os.replace(os.path.join(self.F, a), os.path.join(self.F, b))
        except Exception as e:  # noqa: BLE001
            self.log(f"  run-14 figures failed: {e}")
        for fn in (self.f_cohorts, self.f_sequencing, self.f_components, self.f_evidence, self.f_selection, self.f_learners_cd,
                   self.f_learner_gain, self.f_best, self.f_every_outcome, self.f_clinical_parts, self.f_survival, self.f_concordance,
                   self.f_pathway_classes, self.f_individuals, self.f_omics):
            try:
                fn(plt)
            except Exception as e:  # noqa: BLE001
                self.log(f"  figure {fn.__name__} failed: {e}\n{traceback.format_exc()[-600:]}")
            plt.close("all")

    def _save(self, fig, name):
        fig.savefig(os.path.join(self.F, name))

    def f_cohorts(self, plt):
        A = self._rd("A0_datasets_and_roles.tsv")
        C0 = self._rd("C0_analysis_outcomes.tsv")
        if A is None:
            return
        A = A.assign(o=A.family.map(lambda f: FAM_ORDER.index(f) if f in FAM_ORDER else 9)).sort_values(["o", "people"], ascending=[True, False])
        fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.12 * len(A)))
        yy = np.arange(len(A))[::-1]
        ax.barh(yy, A.people, color=[FAM_COL.get(f, "#888888") for f in A.family], hatch=None)
        for y_, r in zip(yy, A.role):
            if r != "main":
                ax.barh([y_], [A.people.iloc[list(yy).index(y_)]], color="white", alpha=0.55)
        for y_, (_, r) in zip(yy, A.iterrows()):
            chosen = C0[(C0.dataset == r.dataset) & C0.chosen].task.iloc[0] if C0 is not None and ((C0.dataset == r.dataset) & C0.chosen).any() else ""
            ax.text(r.people * 1.02, y_, f"{r.role}{' | ' + chosen if chosen else ''}", va="center", fontsize=5)
        ax.set_yticks(yy)
        ax.set_yticklabels([d.replace("AD-brain-", "") for d in A.dataset], fontsize=5)
        ax.set_xscale("log")
        ax.set_xlabel("people (log scale)")
        for f_ in FAM_ORDER:
            ax.barh([], [], color=FAM_COL[f_], label=f_)
        ax.legend(loc="lower right", fontsize=6)
        ax.set_title("Cohorts analysed together (role | analysis outcome)", loc="left")
        self._save(fig, "F01_cohorts.png")

    def f_sequencing(self, plt):
        Q = self._rd("Q1_sequencing_correction_candidates.tsv")
        Q2 = self._rd("Q2_sequencing_correction_performance_before_after.tsv")
        if Q is None and Q2 is None:
            return
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
        if Q is not None and len(Q):
            crit = [c for c in CRITERIA_DIRECTION if c in Q]
            q = Q.sort_values("mean_rank").head(15) if "mean_rank" in Q else Q.head(15)
            R = np.column_stack([(-CRITERIA_DIRECTION[c] * Q[c]).rank(pct=True).reindex(q.index).values for c in crit]) if crit else np.zeros((len(q), 0))
            im = axs[0].imshow(1 - R, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            axs[0].set_yticks(range(len(q)))
            axs[0].set_yticklabels(q.recipe, fontsize=5)
            axs[0].set_xticks(range(len(crit)))
            axs[0].set_xticklabels([c.replace("_", " ") for c in crit], rotation=35, ha="right", fontsize=5.5)
            fig.colorbar(im, ax=axs[0], fraction=0.04).set_label("rank among recipes (1 = best)", fontsize=5.5)
            axs[0].set_title("Technical criteria (no outcome used); top = chosen", loc="left", fontsize=7)
        if Q2 is not None and len(Q2):
            h = Q2[Q2.alg == "LR_L2"]
            if not len(h):
                h = Q2
            lab = [f"{d.replace('AD-brain-', '')}: {f}" for d, f in zip(h.dataset, h.features)]
            yy = np.arange(len(h))
            axs[1].hlines(yy, h.uncorrected, h.corrected, color="#BBBBBB")
            axs[1].plot(h.uncorrected, yy, "o", color="#999999", ms=3, label="as loaded")
            axs[1].plot(h.corrected, yy, "o", color="#1F4E79", ms=3, label="corrected")
            axs[1].set_yticks(yy)
            axs[1].set_yticklabels(lab, fontsize=5)
            axs[1].set_xlabel("AUC / Spearman (10-fold CV)")
            axs[1].legend(loc="lower right", fontsize=5.5)
            axs[1].set_title("Before and after correction", loc="left", fontsize=7)
        fig.tight_layout()
        self._save(fig, "F02_sequencing_correction.png")

    def f_components(self, plt):
        C = self._rd("C1c_screen_components.tsv")
        E = self._rd("C1e_screen_groups_evidence_databases.tsv")
        if C is None:
            return
        comps = [("group", "configuration group", E), ("database", "target database", E), ("evidence", "evidence level", E),
                 ("target_variant", "target dilution", C), ("collection", "gene groups", C), ("W", "gene weight", C), ("method", "scoring", C)]
        comps = [c for c in comps if c[2] is not None and (c[2].component == c[0]).any()]
        nr = 2 if len(comps) > 4 else 1
        nc = int(np.ceil(len(comps) / nr))
        fig, axs = plt.subplots(nr, nc, figsize=(7.2, 2.6 * nr))
        axs = np.atleast_1d(axs).ravel()
        for ax in axs[len(comps):]:
            ax.axis("off")
        for ax, (c, ttl, src) in zip(axs, comps):
            g = src[src.component == c]
            allg = g[g.family == "all datasets"].sort_values("mean_percentile")
            yy = np.arange(len(allg))
            ax.barh(yy, allg.mean_percentile - 0.5, left=0.5, color="#CCCCCC", height=0.7)
            for fam in FAM_ORDER:
                h = g[g.family == fam].set_index("level").reindex(allg.level)
                if h.mean_percentile.notna().any():
                    ax.plot(h.mean_percentile.values, yy, "o", ms=2.2, color=FAM_COL[fam], label=fam)
            ax.axvline(0.5, color="#666666", lw=0.6)
            ax.set_yticks(yy)
            ax.set_yticklabels([str(v).replace("_", " ")[:30] for v in allg.level], fontsize=5)
            ax.set_xlim(0.15, 0.85)
            ax.set_xticks([0.25, 0.5, 0.75])
            ax.set_title(ttl, loc="left", fontsize=6.5)
            ax.set_xlabel("mean percentile", fontsize=5.5)
        h_, l_ = axs[0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=5.5, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        self._save(fig, "F03_configuration_components.png")

    def f_evidence(self, plt):
        O = self._rd("C1f_evidence_and_dilution_paired.tsv")
        if O is None or not len(O):
            return
        h = O[O.family == "all datasets"].sort_values("median_difference")
        fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.16 * len(h)))
        yy = np.arange(len(h))
        cols = ["#1F4E79" if (p < 0.05 and d > 0) else "#C8102E" if (p < 0.05 and d < 0) else "#999999" for p, d in zip(h.fdr, h.median_difference)]
        ax.barh(yy, h.median_difference, color=cols)
        for fam in FAM_ORDER:
            q = O[O.family == fam].set_index(["comparison", "a", "b"]).reindex(pd.MultiIndex.from_frame(h[["comparison", "a", "b"]]))
            ax.plot(q.median_difference.values, yy, "o", ms=2.2, color=FAM_COL[fam], label=fam)
        ax.axvline(0, color="#666666", lw=0.6)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{a} vs {b}" for a, b in zip(h.a, h.b)], fontsize=5)
        ax.set_xlabel("median paired difference in the screen criterion (same gene groups, weight, method)")
        ax.set_title("Target database, evidence level and dilution (bar: all datasets; blue / red: FDR < 0.05)", loc="left")
        ax.legend(loc="lower right", fontsize=5.5)
        self._save(fig, "F04_evidence_level_and_dilution.png")

    def f_selection(self, plt):
        S = self._rd("C2_selected_configurations.tsv")
        if S is None or not len(S):
            return
        S = S[S.role == "main"]
        labs = [x for x in [m14.SEL_LABELS[0], m14.SEL_LABELS[1], m14.SEL_LABELS[2], m14.SEL_LABELS[3], "best group 1 (leave-dataset-out)",
                            "best group 2 (leave-dataset-out)", m14.PRESPEC[0][0], m14.PRESPEC[2][0]] if x in set(S.label)]
        fig, ax = plt.subplots(figsize=(7.2, 0.8 + 0.32 * len(labs)))
        rng = np.random.default_rng(0)
        for i, lab in enumerate(labs):
            h = S[S.label == lab]
            ax.scatter(h.percentile_in_dataset, np.full(len(h), i) + rng.uniform(-0.15, 0.15, len(h)), s=8,
                       c=[FAM_COL.get(f, "#888888") for f in h.family])
            ax.plot([h.percentile_in_dataset.median()] * 2, [i - 0.3, i + 0.3], color="black", lw=1.5)
        ax.axvline(0.5, color="#999999", lw=0.6)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs, fontsize=6)
        ax.set_xlabel("percentile of the chosen configuration among every configuration of the dataset (screen)")
        ax.set_title("How each selection rule performs in a dataset it did not see (black bar: median)", loc="left")
        self._save(fig, "F05_selection_rules.png")

    def f_learners_cd(self, plt):
        L = self._rd("L2_learner_mean_ranks_nemenyi.tsv")
        F = self._rd("L2b_friedman_tests.tsv")
        if L is None or F is None:
            return
        for fam in ("pathways + clinical", "pathways", "miRNAs + clinical"):
            g = L[(L.features == fam) & (L.kind == "binary")]
            fams = [f_ for f_ in ["all datasets"] + FAM_ORDER if (g.family == f_).any()]
            if not fams:
                continue
            fig, axs = plt.subplots(len(fams), 1, figsize=(7.2, 1.9 * len(fams)))
            for ax, f_ in zip(np.atleast_1d(axs), fams):
                st = F[(F.features == fam) & (F.kind == "binary") & (F.family == f_)].iloc[0]
                _cd_diagram(ax, g[g.family == f_], st.critical_difference,
                            f"{f_}: {fam} (Friedman p = {st.friedman_p:.2g}, {int(st.blocks)} dataset x configuration blocks)")
            self._save(fig, f"F06_learners_critical_difference__{_safe(fam)}.png")

    def f_learner_gain(self, plt):
        M = self._rd("L3b_pathway_gain_by_learner_meta.tsv")
        if M is None or not len(M):
            return
        cp = "pathways + clinical vs miRNAs + clinical" if (M.comparison == "pathways + clinical vs miRNAs + clinical").any() else M.comparison.iloc[0]
        h = M[(M.comparison == cp) & (M.family == "all datasets")].sort_values("pooled_rankcorr")
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
        yy = np.arange(len(h))
        for y_, (_, r) in zip(yy, h.iterrows()):
            axs[0].errorbar(r.pooled_rankcorr, y_, xerr=[[r.pooled_rankcorr - r.ci_low], [r.ci_high - r.pooled_rankcorr]], fmt="o", ms=3,
                            color=TYPE_COL.get(r.learner_type, "#555555"), lw=0.8)
        axs[0].axvline(0, color="#666666", lw=0.6)
        axs[0].set_yticks(yy)
        axs[0].set_yticklabels(h.alg, fontsize=6)
        axs[0].set_xlabel("pooled gain of pathway scores (rank-corr.)")
        axs[0].set_title("Every dataset", loc="left")
        W = M[(M.comparison == cp) & (M.family != "all datasets")].pivot_table(index="alg", columns="family", values="pooled_rankcorr").reindex(h.alg)
        lim = np.nanmax(np.abs(W.values)) if np.isfinite(W.values).any() else 0.1
        im = axs[1].imshow(W.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        axs[1].set_yticks(range(len(W)))
        axs[1].set_yticklabels(W.index, fontsize=6)
        axs[1].set_xticks(range(W.shape[1]))
        axs[1].set_xticklabels([c.replace(" (", "\n(") for c in W.columns], fontsize=5)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                if np.isfinite(W.values[i, j]):
                    axs[1].text(j, i, f"{W.values[i, j]:+.2f}", ha="center", va="center", fontsize=4.5)
        fig.colorbar(im, ax=axs[1], fraction=0.04).set_label("pooled gain (0 = none)", fontsize=5.5)
        axs[1].set_title("By disease family", loc="left")
        fig.suptitle(f"{cp}: which learners profit from pathway scores", x=0.01, ha="left", fontsize=7)
        fig.tight_layout()
        self._save(fig, "F07_pathway_gain_by_learner.png")

    def f_best(self, plt):
        B = self._rd("B2_best_algorithms_compared.tsv")
        if B is None or not len(B):
            return
        h = B[B.comparison.str.startswith("best pathways vs best miRNAs")]
        c = B[B.comparison.str.startswith("best pathways vs best clinical")].set_index("dataset")
        h = h.assign(o=h.family.map(lambda f: FAM_ORDER.index(f) if f in FAM_ORDER else 9)).sort_values(["o", "value_a"])
        fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.14 * len(h)))
        yy = np.arange(len(h))
        ax.hlines(yy, h.value_b, h.value_a, color="#DDDDDD")
        ax.plot(c.reindex(h.dataset).value_b.values, yy, "s", color="#999999", ms=3, label="best clinical model")
        ax.plot(h.value_b, yy, "o", color="#C27C0E", ms=3, label="best single-miRNA algorithm")
        ax.plot(h.value_a, yy, "D", color="#1F4E79", ms=3, label="best pathway algorithm")
        for y_, (_, r) in zip(yy, h.iterrows()):
            if r.p < 0.05:
                ax.text(max(r.value_a, r.value_b) + 0.01, y_, "*" if r.difference > 0 else "\u2020", va="center", fontsize=7)
        ax.set_yticks(yy)
        ax.set_yticklabels([d.replace("AD-brain-", "") for d in h.dataset], fontsize=5)
        ax.set_xlabel("selection-free AUC / Spearman (chosen on folds 1-5, judged on 6-10, and the reverse)")
        ax.set_title("Best algorithm per dataset (* pathways better, \u2020 miRNAs better, paired p < 0.05)", loc="left")
        ax.legend(loc="upper center", fontsize=5.5, ncol=3, bbox_to_anchor=(0.5, -0.18 - 0.6 / max(len(h), 1)))
        self._save(fig, "F08_best_algorithms_per_dataset.png")

    def f_every_outcome(self, plt):
        C = self._rd("O2_every_outcome_comparisons.tsv.gz")
        if C is None or not len(C):
            return
        lab = "universal__leave-dataset-out_" if (C.label == "universal__leave-dataset-out_").any() else C.label.iloc[0]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
        for ax, cp in zip(axs, ("pathways + clinical vs clinical", "pathways + clinical vs miRNAs + clinical")):
            h = C[(C.label == lab) & (C.alg == "LR_L2") & (C.comparison == cp)]
            if not len(h):
                continue
            h = h.assign(g=np.where(h.kind == "binary", 2 * h.difference, h.difference))
            W = h.pivot_table(index="dataset", columns="task", values="g")
            Pv = h.pivot_table(index="dataset", columns="task", values="fdr").reindex_like(W)
            lim = np.nanmax(np.abs(W.values)) if np.isfinite(W.values).any() else 0.1
            ax.set_facecolor("#EEEEEE")
            im = ax.imshow(W.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    if np.isfinite(Pv.values[i, j]) and Pv.values[i, j] < 0.05:
                        ax.text(j, i, "*", ha="center", va="center", fontsize=6)
            ax.set_xticks(range(W.shape[1]))
            ax.set_xticklabels(W.columns, rotation=60, ha="right", fontsize=5)
            ax.set_yticks(range(W.shape[0]))
            ax.set_yticklabels([d.replace("AD-brain-", "") for d in W.index], fontsize=5)
            ax.set_title(cp, loc="left", fontsize=6.5)
            fig.colorbar(im, ax=ax, fraction=0.04).set_label("gain (rank-corr.; * FDR < 0.05)", fontsize=5)
        fig.tight_layout()
        self._save(fig, "F10_every_outcome.png")

    def f_clinical_parts(self, plt):
        C = self._rd("O2_every_outcome_comparisons.tsv.gz")
        if C is None or not len(C):
            return
        h = C[C.comparison.str.contains("vs clinical:", regex=False) & (C.alg == "LR_L2") & C.primary]
        if not len(h):
            return
        h = h.assign(cov=h.comparison.str.split("vs clinical: ").str[1], g=np.where(h.kind == "binary", 2 * h.difference, h.difference))
        covs = list(h["cov"].value_counts().index[:6])
        fig, ax = plt.subplots(figsize=(7.2, 0.8 + 0.3 * len(covs)))
        rng = np.random.default_rng(1)
        for i, c in enumerate(covs):
            q = h[h["cov"] == c]
            ax.scatter(q.g, np.full(len(q), i) + rng.uniform(-0.15, 0.15, len(q)), s=9, c=[FAM_COL.get(f, "#888888") for f in q.family])
            ax.plot([q.g.median()] * 2, [i - 0.3, i + 0.3], color="black", lw=1.5)
        ax.axvline(0, color="#666666", lw=0.6)
        ax.set_yticks(range(len(covs)))
        ax.set_yticklabels([f"pathways + {c} vs {c}" for c in covs], fontsize=6)
        ax.set_xlabel("gain over one clinical variable alone (rank-corr.)")
        ax.set_title("What the pathway score adds to each clinical variable (primary outcome; dots: datasets)", loc="left")
        self._save(fig, "F11_added_to_each_clinical_variable.png")

    def f_survival(self, plt):
        S = self._rd("S1_survival_cindex.tsv")
        if S is None or not len(S) or "c_index" not in S:
            return
        h = S[S.c_index.notna()]
        lab = h.label.iloc[0]
        h = h[(h.label == lab) & (h.survival.str.startswith("OS"))] if h.survival.str.startswith("OS").any() else h[h.label == lab]
        W = h.pivot_table(index="dataset", columns="features", values="c_index")
        order = W.get("pathways + clinical", W.iloc[:, 0]).sort_values().index
        W = W.reindex(order)
        fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.14 * len(W)))
        yy = np.arange(len(W))
        for fam, mk, c in (("clinical", "s", "#999999"), ("miRNAs + clinical", "o", "#C27C0E"), ("pathways + clinical", "D", "#1F4E79")):
            if fam in W:
                ax.plot(W[fam], yy, mk, color=c, ms=3, label=fam)
        ax.axvline(0.5, color="#DDDDDD")
        ax.set_yticks(yy)
        ax.set_yticklabels(W.index, fontsize=5)
        ax.set_xlabel("C-index (ridge Cox, 10-fold CV)")
        ax.set_title(f"Survival ({lab})", loc="left")
        ax.legend(loc="lower right", fontsize=5.5)
        self._save(fig, "F12_survival.png")

    def f_concordance(self, plt):
        P = self._rd("P2_concordance_between_datasets.tsv")
        if P is None or not len(P):
            return
        labs = list(P.label.unique())
        fig, axs = plt.subplots(1, len(labs), figsize=(7.2, 2.8), squeeze=False)
        cats = ["same disease", "same disease type", "different disease types"]
        rng = np.random.default_rng(2)
        for ax, lab in zip(axs[0], labs):
            for i, c in enumerate(cats):
                h = P[(P.label == lab) & (P.category == c)]
                ax.scatter(np.full(len(h), i) + rng.uniform(-0.15, 0.15, len(h)), h.spearman, s=7, color="#1F4E79", alpha=0.7)
                ax.scatter(np.full(len(h), i + 0.3), h.random_groups_mean, s=5, color="#BBBBBB")
                if len(h):
                    ax.plot([i - 0.25, i + 0.25], [h.spearman.median()] * 2, color="black", lw=1.5)
            ax.axhline(0, color="#666666", lw=0.6)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats, fontsize=6)
            ax.set_ylabel("Spearman of pathway effects between two datasets")
            ax.set_title(f"{lab} (grey: shared random gene groups)", loc="left", fontsize=6.5)
        fig.tight_layout()
        self._save(fig, "F13_pathway_concordance.png")

    def f_pathway_classes(self, plt):
        M = self._rd("P4_pathway_meta_by_grouping.tsv.gz")
        K = self._rd("P5_shared_type_sample_and_disease_specific_pathways.tsv")
        if M is None or K is None or not len(K):
            return
        lab = K.label.iloc[0]
        K = K[K.label == lab]
        pick = []
        for cls in ("shared by all diseases", "cancer-specific", "neurodegenerative-specific", "tissue-specific", "serum-specific"):
            q = K[K.classes.str.contains(cls, regex=False)].sort_values("fdr_all")
            pick += list(q.pathway.head(6))
        pick = list(dict.fromkeys(pick))[:30]
        if not pick:
            return
        groups = ["all diseases", "type: cancer", "type: neurodegenerative", "sample: tissue", "sample: serum"] + \
            sorted([g for g in M.group.unique() if g.startswith("disease: ")])
        W = M[(M.label == lab) & M.pathway.isin(pick)].pivot_table(index="pathway", columns="group", values="pooled_r").reindex(index=pick)
        W = W[[g for g in groups if g in W.columns]]
        Fd = M[(M.label == lab) & M.pathway.isin(pick)].pivot_table(index="pathway", columns="group", values="fdr").reindex_like(W)
        fig, ax = plt.subplots(figsize=(7.2, 1.2 + 0.17 * len(W)))
        ax.set_facecolor("#EEEEEE")
        lim = np.nanmax(np.abs(W.values)) if np.isfinite(W.values).any() else 0.1
        im = ax.imshow(W.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                if np.isfinite(Fd.values[i, j]) and Fd.values[i, j] < 0.05:
                    ax.text(j, i, "*", ha="center", va="center", fontsize=6)
        ax.set_yticks(range(len(W)))
        ax.set_yticklabels([p[:55] for p in W.index], fontsize=5)
        ax.set_xticks(range(W.shape[1]))
        ax.set_xticklabels([g.replace("disease: ", "") for g in W.columns], rotation=60, ha="right", fontsize=5)
        fig.colorbar(im, ax=ax, fraction=0.03).set_label("pooled partial r with disease (* FDR < 0.05)", fontsize=5.5)
        ax.set_title(f"Shared, disease-type, sample-type and disease-specific pathways ({lab})", loc="left")
        self._save(fig, "F14_pathway_classes.png")

    def f_individuals(self, plt):
        R = self._rd("I4_risk_stratification_quintiles.tsv")
        G = self._rd("I2_case_subgroups.tsv")
        if R is None and G is None:
            return
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        if R is not None and len(R):
            h = R[R.primary == True] if "primary" in R else R  # noqa: E712
            h = h[h.label == h.label.iloc[0]]
            for _, r in h.iterrows():
                v = [float(x) for x in str(r.case_rate_by_risk_quintile).split(";")]
                axs[0].plot(range(1, 6), v, "-", lw=0.8, color=FAM_COL.get(r.family, "#888888"), alpha=0.8)
            axs[0].set_xticks(range(1, 6))
            axs[0].set_xlabel("quintile of the out-of-fold pathway-model risk")
            axs[0].set_ylabel("share of cases")
            axs[0].set_title("Risk stratification (each line a dataset)", loc="left")
        if G is not None and len(G):
            axs[1].errorbar(G.null_silhouette_mean, range(len(G)), xerr=1.96 * G.null_silhouette_sd, fmt="none", ecolor="#BBBBBB", lw=2)
            axs[1].plot(G.silhouette, range(len(G)), "o", ms=3, color="#C8102E")
            axs[1].set_yticks(range(len(G)))
            axs[1].set_yticklabels([f"{d.replace('AD-brain-', '')} k={k}" for d, k in zip(G.dataset, G.k)], fontsize=5)
            axs[1].set_xlabel("silhouette of case subgroups (grey: permuted profiles)")
            axs[1].set_title("Subgroups of cases by pathway profile", loc="left")
        fig.tight_layout()
        self._save(fig, "F15_individuals.png")

    def f_omics(self, plt):
        P = self._rd("M1_pathway_score_vs_own_proteins.tsv")
        S = self._rd("M2_protein_summary_vs_random_groups.tsv")
        Ms = self._rd("M3_metabolite_association_summary.tsv")
        if P is None and Ms is None:
            return
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        if P is not None and len(P):
            for i, ((c, lab), h) in enumerate(P.groupby(["cohort", "label"])):
                axs[0].hist(h.r, bins=30, histtype="step", lw=1, label=f"{c.replace('AD-brain-', '')} | {lab[:20]}")
                if S is not None:
                    s = S[(S.cohort == c) & (S.label == lab)]
                    if len(s) and np.isfinite(s.null_median_r.iloc[0]):
                        axs[0].axvline(s.null_median_r.iloc[0], ls="--", lw=0.6, color="#999999")
            axs[0].axvline(0, color="#666666", lw=0.6)
            axs[0].set_xlabel("partial Spearman: pathway score vs own-pathway protein abundance")
            axs[0].legend(fontsize=5)
            axs[0].set_title("Proteins of the same people (dashed: random gene groups)", loc="left", fontsize=6.5)
        if Ms is not None and len(Ms):
            yy = np.arange(len(Ms))
            axs[1].barh(yy, Ms.hits_fdr05, color="#1F4E79", label="observed")
            axs[1].plot(Ms.null_hits_mean, yy, "k|", ms=10, label="permuted people (mean)")
            axs[1].set_yticks(yy)
            axs[1].set_yticklabels([f"{c.replace('AD-brain-', '')} | {lab[:18]}" for c, lab in zip(Ms.cohort, Ms.label)], fontsize=5)
            axs[1].set_xlabel("pathway-metabolite pairs at FDR < 0.05")
            axs[1].legend(fontsize=5.5)
            axs[1].set_title("Metabolites of the same people", loc="left", fontsize=6.5)
        fig.tight_layout()
        self._save(fig, "F16_multiomics.png")


# ======================================================================================================== report and run
REPORT_SECTIONS = [
    ("1. Cohorts", ["A0_datasets_and_roles.tsv", "A2_nanostring_audit_summary.tsv"]),
    ("2. Sequencing correction (technical criteria; no outcome used)", ["Q1b_sequencing_correction_applied.tsv", "Q1_sequencing_correction_candidates.tsv",
                                                                       "Q2_sequencing_correction_performance_before_after.tsv"]),
    ("3. Analysis outcome per dataset", ["C0_analysis_outcomes.tsv"]),
    ("4. Screen of every configuration", ["C1b_screen_per_dataset.tsv", "C1c2_screen_component_variance_share.tsv", "C1g_group2_vs_group1_in_sample.tsv",
                                          "C1f_evidence_and_dilution_paired.tsv", "C1d_universal_ranking_top200.tsv"]),
    ("5. Selection rules judged out of sample", ["C2b_selection_rules_out_of_sample.tsv", "C2c_family_and_global_best_in_sample.tsv"]),
    ("6. Learners", ["L2b_friedman_tests.tsv", "L3b_pathway_gain_by_learner_meta.tsv", "L5_mixed_model_gain_by_learner_type.tsv"]),
    ("7. Best algorithms (selection-free)", ["B1_best_algorithm_per_dataset_cross_fitted.tsv", "B3_best_algorithms_meta.tsv",
                                            "B4_family_and_global_algorithm_leave_dataset_out.tsv"]),
    ("8. Nested-tuned models: gains over clinical data and single miRNAs", ["C5_meta_analysis.tsv", "C7_psr_mirna_weight.tsv"]),
    ("9. Every outcome and survival", ["O3_every_outcome_meta.tsv", "S2_survival_comparisons.tsv"]),
    ("10. Pathways across cohorts and diseases", ["P3_concordance_summary.tsv", "P5_shared_type_sample_and_disease_specific_pathways.tsv"]),
    ("11. Individuals", ["I1b_case_enrichment_summary.tsv", "I2_case_subgroups.tsv", "I3_subgroup_outcomes.tsv", "I4_risk_stratification_quintiles.tsv"]),
    ("12. ROSMAP multi-omics (same people)", ["M2_protein_summary_vs_random_groups.tsv", "M3_metabolite_association_summary.tsv", "M4_mediation_score_protein_AD.tsv"]),
    ("13. What the score does that single miRNAs do not", ["C6b_complementarity_summary.tsv", "C8d_learning_curve_slope_meta.tsv",
                                                           "C8c_gain_vs_dataset_size_metaregression.tsv", "C9b_dropout_summary.tsv", "C9d_stability_summary.tsv",
                                                           "C10b_transfer_summary.tsv", "C11_pathway_score_vs_own_mrna.tsv"]),
]
FIGURE_CAPTIONS = {
    "F01_cohorts.png": "Every cohort, its role and its analysis outcome.",
    "F02_sequencing_correction.png": "Sequencing correction: technical criteria of the candidate recipes and performance before / after.",
    "F03_configuration_components.png": "Mean within-dataset percentile of every level of every score component, overall and per disease family.",
    "F04_evidence_level_and_dilution.png": "Paired comparisons of target databases, evidence levels and dilution.",
    "F05_selection_rules.png": "Each selection rule judged in a dataset it did not see.",
    "F06_learners_critical_difference__pathways___clinical.png": "Learners ranked (Friedman + Nemenyi critical difference), overall and per family.",
    "F07_pathway_gain_by_learner.png": "Which learners profit from pathway scores over single miRNAs.",
    "F08_best_algorithms_per_dataset.png": "Best clinical, single-miRNA and pathway algorithm per dataset (selection-free).",
    "F09_meta_analysis.png": "Random-effects meta-analysis of the gains, nested-tuned learners, every selection rule.",
    "F10_every_outcome.png": "Gain over clinical data and over single miRNAs for every outcome of every dataset.",
    "F11_added_to_each_clinical_variable.png": "What the pathway score adds to each clinical variable.",
    "F12_survival.png": "Survival: C-index of clinical, single-miRNA and pathway Cox models.",
    "F13_pathway_concordance.png": "Concordance of pathway effects between cohorts, against shared random gene groups.",
    "F14_pathway_classes.png": "Shared, disease-type, sample-type and disease-specific pathways.",
    "F15_individuals.png": "Risk stratification and subgroups of cases.",
    "F16_multiomics.png": "ROSMAP proteins and metabolites of the same people.",
    "F17_learning_curves.png": "Learning curves inside every dataset.",
    "F18_complementarity.png": "Out-of-fold complementarity of pathway and miRNA models.",
    "F19_robustness_transfer.png": "Robustness to missing miRNAs and transfer to related datasets.",
    "F20_pathway_score_vs_own_mrna.png": "Pathway score vs its own pathway's mRNA against random gene groups.",
}


class Paper15Study(Paper15Figures):
    def report(self):
        L = [f"# miRBurden: the complete study (v{VERSION})", "", "```", json.dumps(PLAN15, indent=1), "```"]
        for title, files in REPORT_SECTIONS:
            L += ["", f"## {title}"]
            for nm in files:
                df = self._rd(nm)
                if df is None or not len(df):
                    L += ["", f"_{nm}: not produced in this run_"]
                    continue
                if "family" in df and nm in ("C5_meta_analysis.tsv", "L3b_pathway_gain_by_learner_meta.tsv", "B3_best_algorithms_meta.tsv"):
                    df = df[df.family == "all datasets"]
                L += ["", f"### {nm}", "", "```", df.head(60).round(4).to_string(index=False), "```"]
        L += ["", "## Figures", ""]
        for f in sorted(os.listdir(self.F)) if os.path.isdir(self.F) else []:
            if f.endswith(".png"):
                L.append(f"- `{f}`: {FIGURE_CAPTIONS.get(f, '')}")
        with open(os.path.join(self.out, "REPORT_paper.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_paper.json"), "w") as fh:
            json.dump(self.summary, fh, indent=1, default=str)

    def run(self):
        t0 = time.time()
        steps = (("load", self.load), ("sequencing_correction", self.seqfix), ("prepare", self.prepare), ("folds", self.folds),
                 ("outcomes", self.outcomes), ("screen", self.screen), ("select", self.select), ("panel", self.panel), ("deep", self.deep),
                 ("every_outcome", self.every_outcome), ("pathways", self.pathways), ("information", self.information),
                 ("collect", self.collect), ("figures", self.figures), ("report", self.report))
        for name, fn in steps:
            self.step(name, fn)
            if name in ("load", "prepare", "outcomes", "select") and str(self.summary["steps"].get(name, "")).startswith("FAILED"):
                break
        self.log(f"study finished in {(time.time() - t0) / 3600:.1f} h: {self.summary.get('steps')}")
        with open(os.path.join(self.out, "summary_paper.json"), "w") as fh:
            json.dump(self.summary, fh, indent=1, default=str)
        return 0 if not any(str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values()) else 1


# ======================================================================================================== self-test
def selftest15(out, log):
    import scipy.sparse as sp
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(15)
    res = {}
    # leakage: scores of training people do not depend on the test people's miRNA data
    n, nk, ng = 120, 40, 200
    A = (rng.random((nk, ng)) < 0.1) * rng.random((nk, ng))
    sets = [np.sort(rng.choice(ng, 25, replace=False)) for _ in range(12)]
    Sc = sp.csr_matrix((np.ones(sum(map(len, sets))), np.concatenate(sets), np.r_[0, np.cumsum(list(map(len, sets)))]), shape=(12, ng))
    _R.clear()
    _R["G"] = dict(A={"T": A.astype(np.float32)}, coll={"C": Sc}, coll_names={"C": [f"P{i}" for i in range(12)]}, w={"UNIFORM": np.ones(ng, np.float32)},
                   w_eng={}, GI=pd.Index([f"G{i}" for i in range(ng)]))
    X = np.exp(rng.normal(2, 1, (n, nk)))
    b = dict(Xv=X, kidx=np.arange(nk), rows=np.arange(n), keys=[f"k{i}" for i in range(nk)])
    tr = np.arange(90)
    X2 = X.copy()
    X2[90:] *= rng.uniform(0.1, 10, (30, nk))
    for M in ("SUM", "LOGSUM", "ZSUM", "ZIDF", "PLAGE"):
        s1 = block_scores_fit(b, "T", "C", "UNIFORM", M, tr)[0]
        s2 = block_scores_fit(dict(b, Xv=X2), "T", "C", "UNIFORM", M, tr)[0]
        ok = np.isfinite(s1[:90])
        res[f"training_scores_ignore_test_people_{M}"] = bool(np.allclose(s1[:90][ok], s2[:90][ok]))
    res["fold_fit_needed_except_fixed_SUM"] = needs_fold_fit(("T", "C", "UNIFORM", "ZSUM")) and not needs_fold_fit(("T", "C", "UNIFORM", "SUM")) \
        and needs_fold_fit(("T", "C", "DATA", "SUM"))
    # survival
    m = 300
    x = rng.normal(size=(m, 2))
    t_ = rng.exponential(np.exp(-(1.0 * x[:, 0])))
    c_ = rng.exponential(2.0, m)
    e_ = t_ <= c_
    tt = np.minimum(t_, c_)
    bcox = cox_fit(x, tt, e_, 0.1)
    res["cox_recovers_effect"] = bool(0.6 < bcox[0] < 1.4 and abs(bcox[1]) < 0.3)
    risk = x[:, 0]
    naive = []
    for i in np.where(e_)[0]:
        for j in range(m):
            if tt[i] < tt[j]:
                naive.append(1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0)
    res["cindex_matches_naive"] = abs(cindex(tt, e_, risk) - np.mean(naive)) < 1e-9
    grp = (x[:, 0] > 0).astype(int)
    res["logrank_detects_difference"] = logrank_k(tt, e_, grp) < 1e-4
    res["logrank_null_calibrated"] = logrank_k(tt, e_, rng.integers(0, 2, m)) > 0.01
    # normalisation factors
    base = rng.poisson(50, (20, 300)).astype(float) + 1
    scale = rng.uniform(0.5, 2, 20)
    K = base * scale[:, None]
    lib = K.sum(1)
    f_t = tmm_factors(K)
    res["tmm_factors_near_one_for_pure_depth"] = bool(np.abs(np.log(f_t)).max() < 0.1)
    sf = rle_factors(K)
    res["rle_tracks_depth"] = stats.spearmanr(sf, scale)[0] > 0.95 and stats.spearmanr(lib, scale)[0] > 0.95
    tab = pd.DataFrame(dict(recipe=["a", "b", "c"], norm=["CPM", "TMM", "CPM"], filter=["none", "none", "all"], residualise=[False, False, True],
                            mirna_keys=[100, 100, 100], library_size_dependence=[0.3, 0.1, 0.2], split_half_reproducibility=[0.5, 0.9, 0.6]))
    res["recipe_choice_by_mean_rank"] = choose_recipe(tab)[0] == "b"
    # selection
    f = np.repeat(np.arange(10), 30)
    y = (rng.random(300) < 0.5).astype(float)
    good = y + rng.normal(0, 0.8, 300)
    noise = rng.normal(size=300)
    pred, ca, cb = cross_fit_select(dict(good=good, noise=noise), f, y, "binary")
    res["cross_fit_selection_picks_signal"] = ca == "good" and cb == "good"
    res["nemenyi_cd_known_value"] = abs(nemenyi_cd(3, 30) - 2.343 * np.sqrt(3 * 4 / (6 * 30))) < 0.01
    Mx = pd.DataFrame(dict(a=rng.normal(0.8, 0.02, 40), b=rng.normal(0.7, 0.02, 40), c=rng.normal(0.6, 0.02, 40)))
    tb, st = friedman_table(Mx)
    res["friedman_orders_learners"] = list(tb.learner) == ["a", "b", "c"] and st["friedman_p"] < 1e-6
    res = {k: bool(v) for k, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_paper.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"study self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        ok = selftest15(args.out, mb.Log(os.path.join(args.out, "selftest_paper.log")))["passed"]
        ok2 = m14.selftest14(os.path.join(args.out, "run14"), mb.Log(os.path.join(args.out, "selftest_configurations.log")))["passed"]
        return 0 if ok and ok2 else 2
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_paper")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_paper.log"))
    log(f"miRBurden complete study, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_paper")
    for ov in ("config_phase2_overrides.json", "config_pan_overrides.json", "config_paper_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_paper.json"), "w") as fh:
        json.dump(dict(PLAN15, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Paper15Study(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
