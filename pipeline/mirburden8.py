#!/usr/bin/env python
"""miRBurden phase 8 - does a person-level miRNA pathway score measure what it claims, and what in it predicts disease?

One score per person per KEGG pathway, Score_iP = sum_{g in P} w_g sum_m x_im T_mg (as in phase 7), examined in
eight blocks, each answering one question a reader of the paper would ask:

  I  cohort integrity      Do the two ROSMAP cohorts share any person? (IDs, projid, clinical fingerprint, and a
                            miRNA-profile identity test calibrated on the 230 people measured on both platforms)
  V  construct validity    Does a high pathway score go with lower mRNA of that pathway's genes in the same tissue,
                            more than with other pathways' genes (ROSMAP RNA-seq, TCGA RNA-seq)? Does miRNA targeting
                            predict protein beyond mRNA (TCGA RPPA)? -> chooses the primary target model x weight
  P  measurement           Same 230 people on NanoString and on sequencing: is each score reproducible?
  D  decomposition         Every cohort's scores = a few shared axes (G) + pathway-specific shifts (R), fitted inside
                            each training fold
  M  prediction            10-fold CV, LR / RF / SVM / XGBoost, clinical vs G / R / GR, with and without clinical
                            data, in covariate tiers (base -> technical -> cell composition / tumour purity ->
                            pathology); SHAP; single pathway-specific shifts
  K  clinical overlap      What each clinical and technical variable shares with the scores, and why adding clinical
                            data adds little (commonality of cross-validated deviance, drop-one-variable models)
  R  replication           ROSMAP NanoString vs sequencing on harmonised miRNAs; random-effects meta-analysis over AD
                            brain cohorts
  X  external validation   Trained in one cohort, tested unchanged in another

Individual-level results stay in results/private_phase8 and are never put in the archive.
"""
from __future__ import annotations

import argparse
import functools
import datetime as _dt
import glob
import json
import os
import pickle
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "8.0.0"
SEED = 20261219
T_ORDER, W_ORDER, ALGS = p7.T_ORDER, p7.W_ORDER, p7.ALGS
REFERENCE = ("validated_mtb", "UNIFORM")
COG = ("AD_vs_CTRL", "MCI_vs_CTRL", "stage_trend", "mmse_lv")
BRAIN_MARKERS = {
    "neuron": ["SNAP25", "SYT1", "RBFOX3", "STMN2", "GAP43", "SYN1", "NEFL", "GRIN1", "ENO2", "VSNL1"],
    "astrocyte": ["GFAP", "AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "SOX9"],
    "microglia": ["CX3CR1", "P2RY12", "CSF1R", "C1QA", "C1QB", "TMEM119", "AIF1"],
    "oligodendrocyte": ["MBP", "MOG", "PLP1", "MOBP", "MAG", "CLDN11", "ERMN"],
    "endothelial": ["CLDN5", "FLT1", "PECAM1", "VWF", "ESAM", "CDH5"],
}
TUMOUR_MARKERS = {
    "immune": ["PTPRC", "CD3E", "CD2", "CD19", "MS4A1", "CD68", "CD14", "CD163", "LCK", "ITGAM"],
    "stromal": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRB", "FAP", "THY1", "SPARC", "COL6A3"],
}
TECH_RX = r"batch|plate|lane|flowcell|flow_cell|cartridge|run|rin\b|^rin|sequencing|library"
PLAN8 = {
    "version": VERSION, "seed": SEED,
    "score": "Score_iP = sum_{g in KEGG P} w_g sum_m x_im T_mg (phase 7)",
    "integrity": "ROSMAP NanoString vs sequencing: shared individualID, projid, identical clinical fingerprint (>= 6 "
                 "of age at death, sex, PMI, Braak, CERAD, cogdx, APOE4, education), and miRNA-profile identity "
                 "calibrated on people measured on both platforms; flagged people removed from the sequencing cohort",
    "construct_validity": "pathway mRNA index E_iP = weighted mean z-mRNA of P's targeted genes (weight w_g x mean "
                          "miRNA input to g); scores and E residualised on age, sex (+PMI) and cell composition / "
                          "tumour purity; specific parts after removing each matrix's shared axes; own-pathway "
                          "correlation and its rank among all other pathways' mRNA indices (specificity, 0.5 = none); "
                          "protein beyond mRNA: partial r(miRNA input to g, protein of g | mRNA of g, covariates)",
    "primary_choice": "target model x weight with the highest median specific-version specificity over all cohorts "
                      "with paired mRNA; ENGAGEMENT excluded (fitted on the same mRNA); weight must exist for every "
                      "cohort. Reference = validated_mtb x UNIFORM (phase-7 headline). Chosen before any outcome.",
    "decomposition": "asinh/z transform; shared axes G = top k principal components (k = smallest reaching 80% of "
                     "variance, 1-5); pathway-specific shift R = what is left; fitted on training folds only",
    "ml": "10-fold CV; LR (L2) for every target model x weight; RF, SVM, XGBoost, 5 LR repeats and SHAP for the "
          "primary and reference combinations; models clinical, G, R, GR, G+clin, R+clin, GR+clin; gain over the "
          "tier's clinical model, Nadeau-Bengio corrected t, BH",
    "tiers": "base (age, sex, PMI/stage) -> +technical (batch-like fields, log total counts) -> +cell composition "
             "(ROSMAP, from paired RNA-seq marker genes) or +tumour purity (TCGA immune/stromal markers) -> "
             "+pathology/APOE4/education (cognitive outcomes only)",
    "replication": "ROSMAP NanoString vs sequencing (no shared people), scores from the miRNAs measured on both; "
                   "replicated = FDR < 0.05 in one cohort and same sign with p < 0.05 in the other",
    "meta": "random-effects (DerSimonian-Laird) over AD brain cohorts on Fisher z of partial r",
    "external": "trained in one cohort, applied unchanged to another (within-cohort standardisation only); bootstrap "
                "95% CI of test AUC and of the gain over clinical",
}

_G8 = {}


# ======================================================================================================== helpers
def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        q[ok] = stats.false_discovery_control(p[ok])
    return q


def zt(S):
    a, _ = p7.transform(S, S)
    return a


def kfor(Z, share=0.8, kmax=5):
    Zc = Z - Z.mean(0)
    s = np.linalg.svd(Zc, compute_uv=False)
    ev = s ** 2 / max((s ** 2).sum(), 1e-300)
    k = int(np.searchsorted(np.cumsum(ev), share) + 1)
    return int(max(1, min(k, kmax, Z.shape[1] - 1))), ev


def dfit(Z, k):
    mu = Z.mean(0)
    _, _, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    V = Vt[:k].T.copy()
    sg = np.sign(V.sum(0))
    sg[sg == 0] = 1
    return mu, V * sg


def dapply(Z, mu, V):
    Zc = Z - mu
    G = Zc @ V
    return G, Zc - G @ V.T


def _sd(x):
    s = x.std(0)
    return np.where(s > 1e-12, s, 1.0)


def fold_features(Str, Ste):
    """Training-fold transform and decomposition, applied unchanged to the test fold."""
    a, b = p7.transform(Str, Ste)
    k, ev = kfor(a)
    mu, V = dfit(a, k)
    Gtr, Rtr = dapply(a, mu, V)
    Gte, Rte = dapply(b, mu, V)
    gs, rs = _sd(Gtr), _sd(Rtr)
    return dict(G=(Gtr / gs, Gte / gs), R=(Rtr / rs, Rte / rs), Z=(a, b), k=k, ev1=float(ev[0]))


def corrcols(A, B):
    A = (A - A.mean(0)) / _sd(A)
    B = (B - B.mean(0)) / _sd(B)
    return A.T @ B / len(A)


def resid(M, C):
    Q, _ = np.linalg.qr(C)
    return M - Q @ (Q.T @ M)


def prep_tier(kind, y, Cint):
    keep = np.r_[True, Cint[:, 1:].std(0) > 0] if Cint.shape[1] > 1 else np.array([True])
    C = Cint[:, keep]
    Q, _ = np.linalg.qr(C)
    sp = dict(kind=kind, Q=Q, neff=len(C) - C.shape[1] - 2, rows=np.arange(len(C)))
    if kind == "survival":
        sp["t"], sp["e"] = y[:, 0], y[:, 1]
    else:
        yr = y - Q @ (Q.T @ y)
        sp["yu"] = yr / max(np.sqrt((yr ** 2).sum()), 1e-300)
    return sp


def onehot(df):
    """Numeric design from a DataFrame: numeric columns as they are, text columns one-hot (first level dropped)."""
    parts = []
    for c in df.columns:
        v = df[c]
        num = pd.to_numeric(v, errors="coerce")
        if num.notna().sum() >= 0.8 * v.notna().sum() and v.notna().sum():
            parts.append(num.rename(c).astype(float))
        else:
            s = v.astype("object").where(v.notna(), None)
            lv = [x for x in pd.Series(s).dropna().astype(str).value_counts().index]
            for x in lv[1:]:
                col = (s.astype(str) == x).astype(float)
                col[s.isna()] = np.nan
                parts.append(col.rename(f"{c}={x}"))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


def marker_indices(M, markers):
    out = {}
    for k, gl in markers.items():
        g = [x for x in gl if x in M.columns]
        if len(g) >= 3:
            V = M[g].astype(float)
            out[k] = ((V - V.mean()) / V.std().replace(0, 1)).mean(axis=1)
    return pd.DataFrame(out, index=M.index)


def binary_ok(y, m=8):
    return len(np.unique(y)) == 2 and min((y == 0).sum(), (y == 1).sum()) >= m


def random_effects(fz, v):
    """DerSimonian-Laird; returns pooled z-scale estimate, its z statistic, tau2 and I2."""
    fz, v = np.asarray(fz, float), np.asarray(v, float)
    ok = np.isfinite(fz) & np.isfinite(v) & (v > 0)
    fz, v = fz[ok], v[ok]
    k = len(fz)
    if k < 2:
        return np.nan, np.nan, np.nan, np.nan, k
    w = 1 / v
    mu_f = (w * fz).sum() / w.sum()
    Q = (w * (fz - mu_f) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (v + tau2)
    mu = (ws * fz).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return mu, mu / se, tau2, I2, k


def _save(path, obj):
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def _safe(fn):
    def wrapped(args):
        try:
            return fn(args)
        except Exception as e:  # noqa: BLE001
            return f"ERROR {fn.__name__} {args}: {e!r} | {traceback.format_exc()[-600:]}"
    wrapped.__name__ = fn.__name__
    return wrapped


def _run_safe(name, args):
    """Module-level (picklable) runner for the worker pool: errors come back as text instead of stopping the pool."""
    try:
        return globals()[name](args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-600:]}"


def scores_of(d, T, W):
    """Pathway scores of a dataset (all rows), the usable KEGG columns and their names."""
    S, good, _ = p7._pathway_scores(d, T, W)
    if S is None or good.sum() < 5:
        return None, None, None
    return S, good, np.array(p7._G["kegg_names"])[good]


def pseudo(d, keys):
    """The same people with only the listed miRNA keys (for harmonised scores)."""
    pos = {k: i for i, k in enumerate(d["kidx_names"])}
    cols = np.array([pos[k] for k in keys if k in pos], int)
    return dict(name=d["name"], context=d["context"], Xv=d["Xv"][:, cols], kidx=np.asarray(d["kidx"])[cols],
                kidx_names=np.asarray(d["kidx_names"])[cols], engage_folds=None)


def logloss_r2(y, p, base):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    b = np.clip(base, 1e-6, 1 - 1e-6)
    ll = (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    l0 = (y * np.log(b) + (1 - y) * np.log(1 - b)).sum()
    return 1 - ll / l0


# ======================================================================================================== CV core
def model_sets(ff, cc):
    G, R = ff["G"], ff["R"]
    sets = {"G": G, "R": R, "GR": (np.hstack([G[0], R[0]]), np.hstack([G[1], R[1]]))}
    out = {}
    if cc is not None:
        out["clinical"] = cc
    for nm, (a, b) in sets.items():
        out[nm] = (a, b)
        if cc is not None:
            out[nm + "+clin"] = (np.hstack([a, cc[0]]), np.hstack([b, cc[1]]))
    return out


def cv_models(S, C, y, kind, folds, algs, shap_names=None, want_pred=False):
    """10-fold CV of the seven models for every algorithm; per-fold metrics, SHAP of XGBoost on GR, and (if asked)
    out-of-fold LR predictions of clinical, GR and GR+clin for the commonality analysis."""
    K = folds.max() + 1
    res, shp, ks = {}, [], []
    pred = {m: np.full(len(y), np.nan) for m in ("clinical", "GR", "GR+clin")} if want_pred else None
    base = np.full(len(y), np.nan)
    for k in range(K):
        tr, te = folds != k, folds == k
        if kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
            for alg in algs:
                for m in ("clinical", "G", "R", "GR", "G+clin", "R+clin", "GR+clin"):
                    res.setdefault((alg, m), []).append((np.nan, np.nan))
            continue
        ff = fold_features(S[tr], S[te])
        ks.append(ff["k"])
        cc = p7.zclin(C[tr], C[te]) if C is not None and C.shape[1] else None
        mods = model_sets(ff, cc)
        base[te] = y[tr].mean()
        for alg in algs:
            for m, (a, b) in mods.items():
                want_shap = shap_names is not None and alg == "XGB" and m == "GR" and p7.HAS_XGB
                try:
                    v1, v2, ctb = p7.fit_eval(alg, kind, a, y[tr], b, y[te], True, want_shap)
                except Exception:  # noqa: BLE001
                    v1, v2, ctb = np.nan, np.nan, None
                res.setdefault((alg, m), []).append((v1, v2))
                if ctb is not None:
                    nm = [f"AXIS{j + 1}" for j in range(ff["k"])] + list(shap_names)
                    shp.append(dict(fold=k, names=nm, mean_abs=np.abs(ctb).mean(0),
                                    direction=np.array([stats.spearmanr(b[:, j], ctb[:, j])[0] if np.std(b[:, j]) > 0
                                                        else np.nan for j in range(b.shape[1])])))
                if want_pred and alg == "LR" and m in pred:
                    mm = p7.make_model("LR", kind, True)
                    mm.fit(a, y[tr])
                    pred[m][te] = mm.predict_proba(b)[:, 1] if kind == "binary" else mm.predict(b)
    return res, shp, ks, (pred, base)


def gain_rows(res, n, nte, extra):
    rows = []
    for (alg, m), v in res.items():
        a = np.array([x[0] for x in v], float)
        b = np.array([x[1] for x in v], float)
        r = dict(extra, alg=alg, model=m, metric=np.nanmean(a), metric_sd=np.nanstd(a), metric2=np.nanmean(b),
                 n_folds=int(np.isfinite(a).sum()))
        if m != "clinical" and (alg, "clinical") in res:
            c = np.array([x[0] for x in res[(alg, "clinical")]], float)
            g, p = p6.nb_test(a - c, n - nte, nte)
            r.update(gain_vs_clinical=g, p_gain=p, clinical_metric=np.nanmean(c))
        rows.append(r)
    return rows


# ======================================================================================================== jobs
def _job_models(args):
    """All analyses of one dataset x target model x weight: association (raw / specific / global, every tier),
    CV models (every task and tier), and for the heavy combinations SHAP, commonality, clinical overlap, axes."""
    di, T, W = args
    fn = os.path.join(_G8["dir"], "models", f"{di}__{T}__{W}.pkl")
    if os.path.exists(fn):
        return "done"
    d = _G8["D"][di]
    heavy = (T, W) in _G8["heavy"]
    S, good, pn = scores_of(d, T, W)
    out = dict(dataset=d["name"], T=T, W=W, heavy=heavy, assoc_sum=[], assoc_path=[], models=[], shap=[],
               common=[], overlap=[], axes=None, none=S is None)
    if S is None:
        _save(fn, out)
        return "none"
    tag = dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], T=T, W=W)
    # --- association
    for sp in d["specs8"]:
        for tname, rows, Cint, y in sp["tiers"]:
            Z = zt(S[rows])
            k, ev = kfor(Z)
            mu, V = dfit(Z, k)
            Gs, R = dapply(Z, mu, V)
            pt = prep_tier(sp["kind"], y, Cint)
            for ver, F, names in (("raw", Z, pn), ("specific", R, pn), ("global", Gs, [f"AXIS{j + 1}" for j in range(k)])):
                z, eff = p6._assoc(F, pt)
                p = 2 * stats.norm.sf(np.abs(z))
                q = bh(p) if ver != "global" else p
                j = int(np.nanargmax(np.abs(np.nan_to_num(z)))) if np.isfinite(z).any() else 0
                out["assoc_sum"].append(dict(tag, outcome=sp["name"], kind=sp["kind"], tier=tname, version=ver,
                                             n=len(rows), k=k, n_tested=int(np.isfinite(z).sum()),
                                             n_fdr05=int(np.nansum(q < 0.05)), median_abs_z=float(np.nanmedian(np.abs(z))),
                                             top=names[j], top_z=float(z[j])))
                if heavy or (ver == "global"):
                    for nm_, zz, ee, pp, qq in zip(names, z, eff, p, q):
                        out["assoc_path"].append(dict(tag, outcome=sp["name"], tier=tname, version=ver, pathway=nm_,
                                                      z=zz, effect=ee, p=pp, fdr=qq, neff=pt["neff"]))
    # --- prediction
    algs = ALGS if heavy else ["LR"]
    cap = int(_G8["cap"])
    for t in d["tasks8"]:
        for tname, rows, C, y in t["tiers"]:
            sel = p7.subsample(y, t["kind"], cap, t["seed"])
            rr, Cs, ys = rows[sel], C[sel], y[sel]
            if t["kind"] == "binary" and not binary_ok(ys, 10):
                continue
            reps = 5 if heavy else 1
            for rep in range(reps):
                f = p7.folds_for(ys, t["kind"], t["seed"] + rep)
                ra = algs if rep == 0 else ["LR"]
                res, shp, ks, (pred, base) = cv_models(
                    S[rr], Cs, ys, t["kind"], f, ra, shap_names=pn if (heavy and rep == 0 and tname == "base") else None,
                    want_pred=heavy and rep == 0)
                nte = int(np.median(np.bincount(f)))
                out["models"] += gain_rows(res, len(ys), nte, dict(tag, task=t["name"], kind=t["kind"], tier=tname,
                                                                   n=len(ys), n_clin=C.shape[1], rep=rep,
                                                                   k_median=float(np.median(ks)) if ks else np.nan))
                for s in shp:
                    out["shap"].append(dict(tag, task=t["name"], **s))
                if heavy and rep == 0 and pred is not None:
                    ok = np.isfinite(pred["GR"]) & np.isfinite(base)
                    if t["kind"] == "binary":
                        r2 = {m: logloss_r2(ys[ok], pred[m][ok], base[ok]) if np.isfinite(pred[m][ok]).all() else np.nan
                              for m in pred}
                    else:
                        r2 = {m: (1 - ((ys[ok] - pred[m][ok]) ** 2).sum() / ((ys[ok] - ys[ok].mean()) ** 2).sum())
                              if np.isfinite(pred[m][ok]).all() else np.nan for m in pred}
                    out["common"].append(dict(tag, task=t["name"], kind=t["kind"], tier=tname, n=int(ok.sum()),
                                              r2_clinical=r2["clinical"], r2_pathways=r2["GR"], r2_both=r2["GR+clin"],
                                              unique_pathways=r2["GR+clin"] - r2["clinical"],
                                              unique_clinical=r2["GR+clin"] - r2["GR"],
                                              shared=r2["clinical"] + r2["GR"] - r2["GR+clin"],
                                              corr_pred_clin_vs_pathways=float(stats.spearmanr(pred["clinical"][ok],
                                                                                              pred["GR"][ok])[0])
                                              if np.isfinite(pred["clinical"][ok]).all() else np.nan))
    # --- heavy only: clinical overlap per variable, drop-one-variable models, shared axes
    if heavy:
        out["overlap"] = clinical_overlap(d, S, pn, tag)
        out["dropone"] = drop_one(d, S, tag)
        out["axes"] = axes_info(d, S, pn, tag)
        sc = os.path.join(_G8["priv"], "person_scores")
        os.makedirs(sc, exist_ok=True)
        pd.DataFrame(S, columns=pn, index=d["row_ids"]).to_csv(
            os.path.join(sc, f"{d['name']}__{T}__{W}.tsv.gz"), sep="\t", compression="gzip")
    _save(fn, out)
    return "ok"


def clinical_overlap(d, S, pn, tag):
    """What each clinical / technical / composition variable shares with the pathway scores."""
    rows = []
    VF = d.get("varframe")
    if VF is None:
        return rows
    Z = zt(S)
    k, _ = kfor(Z)
    mu, V = dfit(Z, k)
    Gs, R = dapply(Z, mu, V)
    for v in VF.columns:
        x = VF[v].values
        num = pd.to_numeric(pd.Series(x), errors="coerce").values
        if np.isfinite(num).sum() >= 0.8 * pd.Series(x).notna().sum() and np.isfinite(num).sum() >= 30:
            m = np.isfinite(num)
            xv = num[m]
            if np.std(xv) == 0:
                continue
            r = corrcols(Z[m], xv[:, None])[:, 0]
            n = m.sum()
            tt = r * np.sqrt((n - 2) / np.clip(1 - r ** 2, 1e-12, None))
            p = 2 * stats.t.sf(np.abs(tt), n - 2)
            q = bh(p)
            rg = corrcols(Gs[m], xv[:, None])[:, 0]
            rs = corrcols(R[m], xv[:, None])[:, 0]
            binv = set(np.unique(xv)) <= {0.0, 1.0}
            # cross-validated prediction of the variable from all pathway scores (G + R)
            kind = "binary" if binv else "continuous"
            pr = np.nan
            if (not binv) or binary_ok(xv, 15):
                f = p7.folds_for(xv, kind, 11)
                vals = []
                for kk in range(10):
                    tr, te = f != kk, f == kk
                    if kind == "binary" and (len(np.unique(xv[tr])) < 2 or len(np.unique(xv[te])) < 2):
                        continue
                    ff = fold_features(S[m][tr], S[m][te])
                    a = np.hstack([ff["G"][0], ff["R"][0]])
                    b = np.hstack([ff["G"][1], ff["R"][1]])
                    vals.append(p7.fit_eval("LR", kind, a, xv[tr], b, xv[te], False)[0])
                pr = float(np.nanmean(vals)) if vals else np.nan
            j = int(np.nanargmax(np.abs(r)))
            rows.append(dict(tag, variable=v, type="binary" if binv else "numeric", n=int(n),
                             n_pathways_fdr05=int(np.nansum(q < 0.05)), frac_pathways_fdr05=float(np.nanmean(q < 0.05)),
                             median_abs_r=float(np.nanmedian(np.abs(r))), max_abs_r=float(np.nanmax(np.abs(r))),
                             top_pathway=pn[j], top_r=float(r[j]), r_axis1=float(rg[0]),
                             max_abs_r_axes=float(np.nanmax(np.abs(rg))), median_abs_r_specific=float(np.nanmedian(np.abs(rs))),
                             cv_prediction_from_pathways=pr,
                             cv_metric="AUC" if binv else "Spearman"))
        else:
            s = pd.Series(x).astype("object")
            m = s.notna().values
            lv = s[m].astype(str)
            if lv.nunique() < 2 or m.sum() < 30:
                continue
            groups = [np.where(m)[0][(lv == g).values] for g in lv.unique()]
            groups = [g for g in groups if len(g) >= 3]
            if len(groups) < 2:
                continue
            p = np.array([stats.f_oneway(*[Z[g, j] for g in groups])[1] for j in range(Z.shape[1])])
            idx = np.concatenate(groups)
            eta = []
            for j in range(Z.shape[1]):
                tot = ((Z[idx, j] - Z[idx, j].mean()) ** 2).sum()
                bet = sum(len(g) * (Z[g, j].mean() - Z[idx, j].mean()) ** 2 for g in groups)
                eta.append(bet / tot if tot > 0 else np.nan)
            eta = np.array(eta)
            pg = [stats.f_oneway(*[Gs[g, a] for g in groups])[1] for a in range(Gs.shape[1])]
            q = bh(p)
            j = int(np.nanargmax(eta))
            rows.append(dict(tag, variable=v, type=f"categorical ({len(groups)} levels)", n=int(len(idx)),
                             n_pathways_fdr05=int(np.nansum(q < 0.05)), frac_pathways_fdr05=float(np.nanmean(q < 0.05)),
                             median_abs_r=float(np.sqrt(np.nanmedian(eta))), max_abs_r=float(np.sqrt(np.nanmax(eta))),
                             top_pathway=pn[j], top_r=float(np.sqrt(eta[j])), r_axis1=float(-np.log10(max(pg[0], 1e-300))),
                             max_abs_r_axes=np.nan, median_abs_r_specific=np.nan, cv_prediction_from_pathways=np.nan,
                             cv_metric="eta (sqrt eta2); r_axis1 = -log10 p of axis 1"))
    return rows


def drop_one(d, S, tag):
    """For each binary/continuous task (base tier): clinical model and GR+clin model with each clinical column removed."""
    rows = []
    for t in d["tasks8"]:
        tiers = [x for x in t["tiers"] if x[0] == "base"]
        if not tiers or not t.get("clin_names"):
            continue
        _, r_, C, y = tiers[0]
        sel = p7.subsample(y, t["kind"], int(_G8["cap"]), t["seed"])
        r_, C, y = r_[sel], C[sel], y[sel]
        f = p7.folds_for(y, t["kind"], t["seed"])
        names = t["clin_names"]
        for drop in [None] + list(range(C.shape[1])):
            Cd = C if drop is None else np.delete(C, drop, axis=1)
            m_c, m_b = [], []
            for kk in range(10):
                tr, te = f != kk, f == kk
                if t["kind"] == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
                    continue
                ff = fold_features(S[r_][tr], S[r_][te])
                gr = (np.hstack([ff["G"][0], ff["R"][0]]), np.hstack([ff["G"][1], ff["R"][1]]))
                if Cd.shape[1]:
                    cc = p7.zclin(Cd[tr], Cd[te])
                    m_c.append(p7.fit_eval("LR", t["kind"], cc[0], y[tr], cc[1], y[te], True)[0])
                    a, b = np.hstack([gr[0], cc[0]]), np.hstack([gr[1], cc[1]])
                else:
                    m_c.append(0.5 if t["kind"] == "binary" else 0.0)
                    a, b = gr
                m_b.append(p7.fit_eval("LR", t["kind"], a, y[tr], b, y[te], True)[0])
            rows.append(dict(tag, task=t["name"], dropped="none" if drop is None else names[drop], n=len(y),
                             clinical=float(np.nanmean(m_c)), pathways_plus_clinical=float(np.nanmean(m_b))))
    return rows


def axes_info(d, S, pn, tag):
    Z = zt(S)
    k, ev = kfor(Z)
    mu, V = dfit(Z, k)
    Gs, _ = dapply(Z, mu, V)
    info = dict(tag, n=len(Z), k=k, n_pathways=Z.shape[1], **{f"var_axis{j + 1}": float(ev[j]) for j in range(min(5, len(ev)))})
    VF = d.get("varframe")
    if VF is not None:
        for v in VF.columns:
            x = pd.to_numeric(VF[v], errors="coerce").values
            m = np.isfinite(x)
            if m.sum() >= 30 and np.std(x[m]) > 0:
                info[f"r_axis1__{v}"] = float(np.corrcoef(Gs[m, 0], x[m])[0, 1])
    lt = np.log1p(d["Xv"])
    r = corrcols(lt, Gs[:, :1])[:, 0]
    o = np.argsort(-np.abs(np.nan_to_num(r)))[:10]
    info["top_mirnas_axis1"] = "; ".join(f"{d['kidx_names'][i]} ({r[i]:+.2f})" for i in o)
    info["r_axis1__log_total_mirna"] = float(np.corrcoef(Gs[:, 0], np.log1p(d["Xv"].sum(1)))[0, 1])
    return dict(info=info, loadings=pd.Series(V[:, 0], index=pn))


def _job_single(args):
    """Each pathway-specific shift alone and with the tier's clinical data (primary combination)."""
    di, ti = args
    fn = os.path.join(_G8["dir"], "single", f"{di}__{ti}.pkl")
    if os.path.exists(fn):
        return "done"
    d = _G8["D"][di]
    T, W = _G8["primary"]
    S, good, pn = scores_of(d, T, W)
    rows = []
    if S is not None:
        t = d["tasks8"][ti]
        pick = [x for x in t["tiers"] if x[0] == "base"] + [x for x in t["tiers"] if x[0] in ("composition", "purity")][:1]
        for tname, r_, C, y in pick:
            sel = p7.subsample(y, t["kind"], int(_G8["cap_single"]), t["seed"])
            r_, C, y = r_[sel], C[sel], y[sel]
            if t["kind"] == "binary" and not binary_ok(y, 10):
                continue
            f = p7.folds_for(y, t["kind"], t["seed"])
            P = S.shape[1]
            mR, mRC, mZC, mC = (np.full((10, P), np.nan) for _ in range(4))
            mC = np.full(10, np.nan)
            for kk in range(10):
                tr, te = f != kk, f == kk
                if t["kind"] == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
                    continue
                ff = fold_features(S[r_][tr], S[r_][te])
                cc = p7.zclin(C[tr], C[te]) if C.shape[1] else None
                if cc is not None:
                    mC[kk] = p7.fit_eval("LR", t["kind"], cc[0], y[tr], cc[1], y[te], False)[0]
                for j in range(P):
                    a, b = ff["R"][0][:, [j]], ff["R"][1][:, [j]]
                    mR[kk, j] = p7.fit_eval("LR", t["kind"], a, y[tr], b, y[te], False)[0]
                    if cc is not None:
                        mRC[kk, j] = p7.fit_eval("LR", t["kind"], np.hstack([a, cc[0]]), y[tr], np.hstack([b, cc[1]]),
                                                 y[te], False)[0]
                        za, zb = ff["Z"][0][:, [j]], ff["Z"][1][:, [j]]
                        mZC[kk, j] = p7.fit_eval("LR", t["kind"], np.hstack([za, cc[0]]), y[tr], np.hstack([zb, cc[1]]),
                                                 y[te], False)[0]
            nte = int(np.median(np.bincount(f)))
            for j in range(P):
                g, pg = p6.nb_test(mRC[:, j] - mC, len(y) - nte, nte) if np.isfinite(mC).any() else (np.nan, np.nan)
                g2, pg2 = p6.nb_test(mZC[:, j] - mC, len(y) - nte, nte) if np.isfinite(mC).any() else (np.nan, np.nan)
                rows.append(dict(dataset=d["name"], T=T, W=W, task=t["name"], kind=t["kind"], tier=tname, n=len(y),
                                 pathway=pn[j], specific_alone=np.nanmean(mR[:, j]), clinical=np.nanmean(mC),
                                 specific_plus_clinical=np.nanmean(mRC[:, j]), gain_specific=g, p_gain_specific=pg,
                                 raw_plus_clinical=np.nanmean(mZC[:, j]), gain_raw=g2, p_gain_raw=pg2))
    _save(fn, rows)
    return "ok"


def _job_construct(args):
    """Does a pathway score go with lower mRNA of that pathway's targeted genes in the same people, specifically?"""
    di, T, W = args
    fn = os.path.join(_G8["dir"], "construct", f"{di}__{T}__{W}.pkl")
    if os.path.exists(fn):
        return "done"
    d = _G8["D"][di]
    cv = d["cv"]
    G = p6._G
    out = dict(summary=None, path=[])
    S, good, pn = scores_of(d, T, W)
    w = p6._weights_for(d, T, W) if S is not None else None
    if S is None or w is None:
        _save(fn, out)
        return "none"
    wref = np.asarray(w[0] if isinstance(w, tuple) else w, float)
    rows = cv["rows"]
    A = G["A"][T][d["kidx"]]
    xbar = d["Xv"][rows].mean(0)
    tg = np.asarray(A.T @ xbar).ravel()
    cw = wref * tg * cv["has"]
    Sk = G["Sall"][T][np.asarray(p7._G["kegg"])[good]]
    M = sparse.csr_matrix(Sk.multiply(cw[None, :])).T.tocsc()
    ngen = np.asarray((Sk.multiply((cw > 0).astype(float)[None, :])).sum(1)).ravel()
    colsum = np.asarray(M.sum(0)).ravel()
    keep = (ngen >= 5) & (colsum > 0)
    if keep.sum() < 10:
        _save(fn, out)
        return "few"
    E = np.asarray(M[:, keep].T @ cv["Zm"].T).T / colsum[keep]
    Zs = zt(S[rows][:, keep])
    Cint = cv["Cint"]
    Sr, Er = resid(Zs, Cint), resid(E, Cint)
    n = len(rows)
    dfree = n - Cint.shape[1] - 1
    res = {}
    for ver in ("raw", "specific"):
        if ver == "specific":
            kS, _ = kfor(Sr)
            kE, _ = kfor(Er)
            a = dapply(Sr, *dfit(Sr, kS))[1]
            b = dapply(Er, *dfit(Er, kE))[1]
        else:
            a, b, kS, kE = Sr, Er, 0, 0
        Rm = corrcols(a, b)
        own = np.diag(Rm).copy()
        P = len(own)
        frac = np.array([(np.delete(Rm[j], j) > own[j]).mean() for j in range(P)])
        df_ = max(dfree - kS, 3)
        tt = own * np.sqrt(df_ / np.clip(1 - own ** 2, 1e-12, None))
        p = 2 * stats.t.sf(np.abs(tt), df_)
        q = bh(p)
        wil = stats.wilcoxon(frac - 0.5, alternative="greater")[1] if P >= 10 else np.nan
        res[ver] = dict(median_own_r=float(np.median(own)), frac_own_negative=float((own < 0).mean()),
                        frac_negative_fdr05=float(((own < 0) & (q < 0.05)).mean()),
                        frac_positive_fdr05=float(((own > 0) & (q < 0.05)).mean()),
                        specificity=float(frac.mean()), p_specificity=float(wil),
                        median_offdiag_r=float(np.median(Rm[~np.eye(P, dtype=bool)])), k_scores=kS, k_mrna=kE)
        for j in range(P):
            out["path"].append(dict(dataset=d["name"], T=T, W=W, version=ver, pathway=pn[keep][j], own_r=own[j],
                                    own_fdr=q[j], specificity=frac[j]))
    out["summary"] = dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], T=T, W=W, n=n,
                          n_pathways=int(keep.sum()), circular=(W == "ENGAGEMENT"),
                          **{f"{ver}_{k}": v for ver, dd in res.items() for k, v in dd.items()})
    _save(fn, out)
    return "ok"


def _job_protein(args):
    """miRNA targeting of a gene and its protein level, given its own mRNA (TCGA RPPA)."""
    di, T = args
    fn = os.path.join(_G8["dir"], "protein", f"{di}__{T}.pkl")
    if os.path.exists(fn):
        return "done"
    d = _G8["D"][di]
    pr = d["prot"]
    A = p6._G["A"][T][d["kidx"]]
    rows_out = []
    for j, gi in enumerate(pr["gidx"]):
        col = np.asarray(A[:, gi]).ravel()
        if (col > 0).sum() < 2:
            continue
        p_ = pr["P"][:, j]
        m = np.isfinite(p_)
        if m.sum() < 40:
            continue
        u = np.log1p(d["Xv"][pr["rows"]][m] @ col)
        if np.std(u) == 0:
            continue
        mr = pr["M"][m, j]
        Cb = pr["Cint"][m]
        Cm = np.column_stack([Cb, mr])
        up, pp = resid(u[:, None], Cm)[:, 0], resid(p_[m][:, None], Cm)[:, 0]
        um, mm = resid(u[:, None], Cb)[:, 0], resid(mr[:, None], Cb)[:, 0]
        r_p = np.corrcoef(up, pp)[0, 1]
        r_m = np.corrcoef(um, mm)[0, 1]
        rows_out.append(dict(dataset=d["name"], T=T, gene=pr["genes"][j], n=int(m.sum()), n_targeting_keys=int((col > 0).sum()),
                             r_protein_given_mrna=r_p, r_mrna=r_m))
    _save(fn, rows_out)
    return "ok"


def _job_repro(args):
    """Same people, two platforms: reproducibility of raw scores, shared axes and pathway-specific shifts."""
    T, W = args
    fn = os.path.join(_G8["dir"], "repro", f"{T}__{W}.pkl")
    if os.path.exists(fn):
        return "done"
    rp = _G8["repro"]
    out = dict(summary=[], path=[])
    for ver, (a, b) in rp["versions"].items():
        Sa, ga, na = scores_of(a, T, W)
        Sb, gb, nb = scores_of(b, T, W)
        if Sa is None or Sb is None:
            continue
        common = sorted(set(na) & set(nb))
        if len(common) < 10:
            continue
        ia = [list(na).index(x) for x in common]
        ib = [list(nb).index(x) for x in common]
        Za, Zb = zt(Sa[:, ia]), zt(Sb[:, ib])
        rho_raw = np.array([stats.spearmanr(Za[:, j], Zb[:, j])[0] for j in range(len(common))])
        k, ev = kfor(Za)
        mu, V = dfit(Za, k)
        Ga, Ra = dapply(Za, mu, V)
        Gb, Rb = dapply(Zb, Zb.mean(0), V)
        rho_ax = [stats.spearmanr(Ga[:, j], Gb[:, j])[0] for j in range(k)]
        rho_sp = np.array([stats.spearmanr(Ra[:, j], Rb[:, j])[0] for j in range(len(common))])
        out["summary"].append(dict(T=T, W=W, keys=ver, n_people=len(Za), n_pathways=len(common), k=k,
                                   median_rho_raw=float(np.nanmedian(rho_raw)),
                                   frac_raw_rho_above_0_5=float(np.nanmean(rho_raw > 0.5)),
                                   **{f"rho_axis{j + 1}": float(rho_ax[j]) for j in range(k)},
                                   median_rho_specific=float(np.nanmedian(rho_sp)),
                                   frac_specific_rho_above_0_5=float(np.nanmean(rho_sp > 0.5))))
        for j, nm in enumerate(common):
            out["path"].append(dict(T=T, W=W, keys=ver, pathway=nm, rho_raw=rho_raw[j], rho_specific=rho_sp[j]))
    _save(fn, out)
    return "ok"


def _job_replication(args):
    """ROSMAP NanoString vs ROSMAP sequencing (different people) on the miRNAs measured on both."""
    T, W = args
    fn = os.path.join(_G8["dir"], "replication", f"{T}__{W}.pkl")
    if os.path.exists(fn):
        return "done"
    a, b = _G8["rep_pair"]
    out = dict(summary=[], path=[])
    Sa, ga, na = scores_of(a["ps"], T, W)
    Sb, gb, nb = scores_of(b["ps"], T, W)
    if Sa is not None and Sb is not None:
        common = sorted(set(na) & set(nb))
        ia = np.array([list(na).index(x) for x in common])
        ib = np.array([list(nb).index(x) for x in common])
        sa = {s["name"]: s for s in a["d"]["specs8"]}
        sb = {s["name"]: s for s in b["d"]["specs8"]}
        for oname in sorted(set(sa) & set(sb)):
            ta = {t[0]: t for t in sa[oname]["tiers"]}
            tb = {t[0]: t for t in sb[oname]["tiers"]}
            for tname in sorted(set(ta) & set(tb)):
                zz = {}
                for lab, S, idx, tr, kind in (("A", Sa, ia, ta[tname], sa[oname]["kind"]),
                                              ("B", Sb, ib, tb[tname], sb[oname]["kind"])):
                    _, rows, Cint, y = tr
                    Z = zt(S[rows][:, idx])
                    k, _ = kfor(Z)
                    R = dapply(Z, *dfit(Z, k))[1]
                    pt = prep_tier(kind, y, Cint)
                    zz[lab] = {"raw": p6._assoc(Z, pt)[0], "specific": p6._assoc(R, pt)[0]}
                for ver in ("raw", "specific"):
                    za, zb = zz["A"][ver], zz["B"][ver]
                    pa, pb = 2 * stats.norm.sf(np.abs(za)), 2 * stats.norm.sf(np.abs(zb))
                    qa, qb = bh(pa), bh(pb)
                    hitA, hitB = qa < 0.05, qb < 0.05
                    repA = hitA & (np.sign(za) == np.sign(zb)) & (pb < 0.05)
                    repB = hitB & (np.sign(za) == np.sign(zb)) & (pa < 0.05)
                    ok = np.isfinite(za) & np.isfinite(zb)
                    out["summary"].append(dict(T=T, W=W, outcome=oname, tier=tname, version=ver, n_pathways=int(ok.sum()),
                                               rho_z=float(stats.spearmanr(za[ok], zb[ok])[0]) if ok.sum() > 5 else np.nan,
                                               fdr_hits_NS=int(hitA.sum()), replicated_in_SEQ=int(repA.sum()),
                                               same_sign_of_NS_hits=float(np.mean(np.sign(za[hitA]) == np.sign(zb[hitA])))
                                               if hitA.sum() else np.nan,
                                               fdr_hits_SEQ=int(hitB.sum()), replicated_in_NS=int(repB.sum()),
                                               both_fdr_same_sign=int((hitA & hitB & (np.sign(za) == np.sign(zb))).sum())))
                    if (T, W) in _G8["heavy"]:
                        for j, nm in enumerate(common):
                            out["path"].append(dict(T=T, W=W, outcome=oname, tier=tname, version=ver, pathway=nm,
                                                    z_NS=za[j], z_SEQ=zb[j], fdr_NS=qa[j], fdr_SEQ=qb[j],
                                                    replicated=bool(repA[j] or repB[j])))
    _save(fn, out)
    return "ok"


def _job_external(args):
    """Train in one cohort, test unchanged in another, on the miRNAs both measured."""
    pi, T, W = args
    fn = os.path.join(_G8["dir"], "external", f"{pi}__{T}__{W}.pkl")
    if os.path.exists(fn):
        return "done"
    pr = _G8["pairs"][pi]
    dA, dB = _G8["D"][pr["train"]], _G8["D"][pr["test"]]
    keys = sorted(set(dA["kidx_names"]) & set(dB["kidx_names"]))
    out = []
    a, b = pseudo(dA, keys), pseudo(dB, keys)
    Sa, ga, na = scores_of(a, T, W)
    Sb, gb, nb = scores_of(b, T, W)
    if Sa is None or Sb is None:
        _save(fn, out)
        return "none"
    common = sorted(set(na) & set(nb))
    ia = np.array([list(na).index(x) for x in common])
    ib = np.array([list(nb).index(x) for x in common])
    spA, spB = pr["specA"], pr["specB"]
    ya, yb = spA["y"], spB["y"]
    Za, Zb = zt(Sa[spA["rows"]][:, ia]), zt(Sb[spB["rows"]][:, ib])
    k, _ = kfor(Za)
    mu, V = dfit(Za, k)
    Ga, Ra = dapply(Za, mu, V)
    Gb, Rb = dapply(Zb, Zb.mean(0), V)
    ga_, ra_ = _sd(Ga), _sd(Ra)
    Ga, Gb, Ra, Rb = Ga / ga_, Gb / _sd(Gb), Ra / ra_, Rb / _sd(Rb)
    cn = pr["clin"]
    feats = {"G": (Ga, Gb), "R": (Ra, Rb), "GR": (np.hstack([Ga, Ra]), np.hstack([Gb, Rb]))}
    if cn:
        Ca = p6.zcols(pr["CA"])
        Cb = p6.zcols(pr["CB"])
        feats["clinical"] = (Ca, Cb)
        feats["GR+clin"] = (np.hstack([feats["GR"][0], Ca]), np.hstack([feats["GR"][1], Cb]))
    heavy = (T, W) in _G8["heavy"]
    algs = ALGS if heavy else ["LR"]
    kind = spA["kind"]
    for alg in algs:
        preds = {}
        for m, (xa, xb) in feats.items():
            mdl = p7.make_model(alg, kind, True)
            try:
                mdl.fit(xa, ya)
                if kind == "binary":
                    s = mdl.predict_proba(xb)[:, 1] if hasattr(mdl, "predict_proba") and alg != "SVM" else mdl.decision_function(xb)
                    met = p6._auc(yb, s)
                else:
                    s = mdl.predict(xb)
                    met = stats.spearmanr(s, yb)[0]
            except Exception:  # noqa: BLE001
                s, met = None, np.nan
            preds[m] = s
            r = dict(train=dA["name"], test=dB["name"], task=pr["task"], T=T, W=W, alg=alg, model=m, n_train=len(ya),
                     n_test=len(yb), n_mirna_keys=len(keys), n_pathways=len(common), k=k, metric=met)
            out.append(r)
        if heavy and alg == "LR" and preds.get("GR") is not None:
            rng = np.random.default_rng(SEED)
            boots = {m: [] for m in preds if preds[m] is not None}
            dl = []
            for _ in range(1000):
                ix = rng.integers(0, len(yb), len(yb))
                if kind == "binary" and len(np.unique(yb[ix])) < 2:
                    continue
                f = (lambda s: p6._auc(yb[ix], s[ix])) if kind == "binary" else (lambda s: stats.spearmanr(s[ix], yb[ix])[0])
                v = {m: f(s) for m, s in preds.items() if s is not None}
                for m in v:
                    boots[m].append(v[m])
                if "clinical" in v and "GR+clin" in v:
                    dl.append(v["GR+clin"] - v["clinical"])
            for r in out:
                if r["alg"] == "LR" and r["model"] in boots and boots[r["model"]]:
                    r["ci_low"], r["ci_high"] = np.percentile(boots[r["model"]], [2.5, 97.5])
                if r["alg"] == "LR" and r["model"] == "GR+clin" and dl:
                    r["gain_vs_clinical"] = float(np.mean(dl))
                    r["gain_ci_low"], r["gain_ci_high"] = np.percentile(dl, [2.5, 97.5])
    _save(fn, out)
    return "ok"


# ======================================================================================================== phase 8
class Phase8(p7.Phase7):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs8")
        for s in ("models", "single", "construct", "protein", "repro", "replication", "external"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION
        self._L = None

    def step(self, name, fn):
        self.log(f"===== PHASE 8 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------------------------------------ load
    def load8(self):
        orig = p6.rosmap_logcpm

        def cached(cfg, log):
            if self._L is None:
                self._L = orig(cfg, log)
            return self._L
        p6.rosmap_logcpm = cached
        self.load6()

    def _cohort(self, short):
        return next((x for x in self.C if x.get("short") == short), None)

    def _dataset(self, name):
        return next((i for i, d in enumerate(self.D) if d["name"] == name), None)

    # ------------------------------------------------------------------------------------------------ I: integrity
    def integrity(self):
        ns, sa = self._cohort("ROSMAP_NS"), self._cohort("ROSMAP_SEQ_all")
        di = self._dataset("AD-brain-ROSMAP_SEQ_new")
        rows = []
        if ns is None or sa is None or di is None:
            self.log("integrity: both ROSMAP platforms are needed; skipped")
            return
        dnew = self.D[di]
        idn = pd.Index(np.asarray(ns["indiv"]).astype(str))
        ida = pd.Index(np.asarray(sa["indiv"]).astype(str))
        idq = pd.Index(np.asarray(dnew["indiv"]).astype(str))
        Pn, Pq = ns["P"], dnew["P"]
        rows.append(dict(check="people (individualID) NanoString / SEQ_all / SEQ_new", value=f"{idn.nunique()} / {ida.nunique()} / {idq.nunique()}"))
        rows.append(dict(check="duplicated individualID within NanoString", value=int(idn.duplicated().sum())))
        rows.append(dict(check="duplicated individualID within SEQ_new", value=int(idq.duplicated().sum())))
        flag = np.zeros(len(idq), bool)
        f_id = idq.isin(set(idn))
        rows.append(dict(check="SEQ_new people with a NanoString individualID", value=int(f_id.sum())))
        flag |= np.asarray(f_id)
        if "projid" in Pn and "projid" in Pq:
            pn_ = set(Pn.projid.astype(str).replace({"": np.nan, "nan": np.nan}).dropna())
            pq_ = Pq.projid.astype(str).values
            f_pj = np.array([x in pn_ for x in pq_])
            rows.append(dict(check="SEQ_new people with a NanoString projid", value=int(f_pj.sum())))
            flag |= f_pj
        fp_cols = [c for c in ("age_death", "female", "pmi", "braak", "ceradsc", "cogdx", "apoe4", "educ") if c in Pn and c in Pq]
        if len(fp_cols) >= 6:
            A_ = Pn[fp_cols].apply(pd.to_numeric, errors="coerce").round(3)
            B_ = Pq[fp_cols].apply(pd.to_numeric, errors="coerce").round(3)
            keyA = {}
            for i, r in enumerate(A_.values):
                if np.isfinite(r).sum() >= 6:
                    keyA.setdefault(tuple(np.nan_to_num(r, nan=-999)), []).append(i)
            f_fp = np.array([np.isfinite(r).sum() >= 6 and tuple(np.nan_to_num(r, nan=-999)) in keyA for r in B_.values])
            # calibration: how often two different NanoString people share a fingerprint
            dupA = sum(len(v) - 1 for v in keyA.values() if len(v) > 1)
            rows.append(dict(check=f"SEQ_new people whose clinical fingerprint ({', '.join(fp_cols)}) equals a NanoString person's",
                             value=int(f_fp.sum())))
            rows.append(dict(check="NanoString people sharing a fingerprint with another NanoString person (chance level)",
                             value=int(dupA)))
            flag |= f_fp
        # miRNA-profile identity, calibrated on the people on both platforms
        Ln, La = ns["Lx"], sa["Lx"]
        keys = sorted(set(Ln.columns) & set(La.columns))
        if len(keys) >= 30:
            zn = p6.zcols(Ln[keys].values)
            za = p6.zcols(La[keys].values)
            R = corrcols(zn.T, za.T)
            same = idn.values[:, None] == ida.values[None, :]
            if same.sum() >= 20:
                true_r = R[same]
                off = R[~same]
                auc = p6._auc(np.r_[np.ones(len(true_r)), np.zeros(len(off))], np.r_[true_r, off])
                thr = max(np.percentile(off, 99.99), np.percentile(true_r, 5))
                newcols = np.where(np.isin(ida.values, idq.values))[0]
                best_row = R.argmax(0)
                best_col = R.argmax(1)
                hits = []
                for j in newcols:
                    i = best_row[j]
                    if R[i, j] > thr and best_col[i] == j:
                        hits.append(ida.values[j])
                f_pr = np.isin(idq.values, hits)
                rows.append(dict(check="miRNA-profile identity: AUC same person vs different people (230-pair calibration)",
                                 value=round(float(auc), 4)))
                rows.append(dict(check="miRNA-profile identity: median r same person / different people",
                                 value=f"{np.median(true_r):.3f} / {np.median(off):.3f}"))
                rows.append(dict(check="SEQ_new people whose profile is a mutual best match above the threshold with a NanoString person",
                                 value=int(f_pr.sum())))
                flag |= f_pr
        rows.append(dict(check="SEQ_new people removed (any check)", value=int(flag.sum())))
        self.tsv(pd.DataFrame(rows), "I1_cohort_integrity.tsv")
        self.log("integrity: " + "; ".join(f"{r['check']}: {r['value']}" for r in rows))
        if flag.any():
            self._drop_rows(di, ~flag)
            self.log(f"integrity: {int(flag.sum())} people removed from ROSMAP_SEQ_new")
        self.summary["integrity"] = {r["check"]: r["value"] for r in rows}

    def _drop_rows(self, di, keep):
        d = self.D[di]
        newpos = np.cumsum(keep) - 1
        d["X"], d["P"] = d["X"][keep], d["P"][keep]
        d["indiv"] = np.asarray(d["indiv"])[keep]
        sp = []
        for name, kind, rows, y, cov in d["specs"]:
            rows = np.asarray(rows)
            m = keep[rows]
            sp.append((name, kind, newpos[rows[m]], np.asarray(y)[m], cov[m].reset_index(drop=True)))
        d["specs"] = sp

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare8(self):
        self.prepare()
        log = self.log
        G = p6._G
        gs = self.gs
        kegg = np.where(gs.collection.values == "KEGG")[0]
        G["kegg"], G["kegg_names"] = kegg, list(gs.name.values[kegg])
        p7._G.clear()
        p7._G.update(G)
        self.Ts = [t for t in T_ORDER if t in G["T"]]
        self.Ws = list(W_ORDER)
        L = self._L
        # ---- per-dataset covariate blocks, variable frames, tiers
        for d in self.D:
            n = len(d["X"])
            d["row_ids"] = list(d["X"].index.astype(str))
            blocks, VF = {}, pd.DataFrame(index=range(n))
            P = d["P"].reset_index(drop=True)
            if d["name"].startswith("AD-brain-ROSMAP"):
                short = d["name"].replace("AD-brain-", "")
                x = self._cohort(short) or self._cohort("ROSMAP_SEQ_all")
                tech = pd.DataFrame(index=range(n))
                for c in P.columns:
                    if not re.search(TECH_RX, c, re.I) or c in ("pmi",):
                        continue
                    num = pd.to_numeric(P[c], errors="coerce")
                    if (num.notna().mean() >= 0.8 and num.nunique() >= 2) or 2 <= P[c].nunique() <= 60:
                        tech[c] = P[c].values
                if x is not None and "A" in x:
                    tot = np.log10(np.asarray(x["A"]).sum(1) + 1)
                    ids = pd.Index(np.asarray(x["indiv"]).astype(str))
                    mp_ = dict(zip(ids, tot))
                    tech["log_total_counts"] = [mp_.get(i, np.nan) for i in np.asarray(d["indiv"]).astype(str)]
                tech = tech.loc[:, tech.nunique() > 1]
                if tech.shape[1]:
                    blocks["technical"] = onehot(tech)
                if L is not None:
                    expressed = L.columns[(L.median(axis=0) >= 1).values]
                    comp = marker_indices(L[expressed], BRAIN_MARKERS)
                    comp = comp.reindex(np.asarray(d["indiv"]).astype(str)).reset_index(drop=True)
                    if comp.notna().all(axis=1).sum() >= 60:
                        blocks["composition"] = comp
                pth = P[[c for c in ("braak", "cerad_path", "apoe4", "educ") if c in P]].apply(pd.to_numeric, errors="coerce")
                if pth.shape[1]:
                    blocks["pathology"] = pth
                for c in ("age_death", "female", "pmi", "educ", "apoe4", "braak", "cerad_path", "mmse_lv"):
                    if c in P:
                        VF[c] = pd.to_numeric(P[c], errors="coerce").values
                for c in tech.columns:
                    VF[c] = tech[c].values
                if "composition" in blocks:
                    for c in blocks["composition"].columns:
                        VF[f"cells_{c}"] = blocks["composition"][c].values
                order = []
                if "technical" in blocks:
                    order.append(("technical", ["technical"]))
                if "composition" in blocks:
                    order.append(("composition", [b for b in ("technical", "composition") if b in blocks]))
                if "pathology" in blocks:
                    order.append(("full", [b for b in ("technical", "composition", "pathology") if b in blocks]))
                d["tier_order"] = order
            elif d["name"].startswith("TCGA-") and d.get("mrna") is not None:
                pur = marker_indices(d["mrna"].reset_index(drop=True), TUMOUR_MARKERS)
                if pur.shape[1] == 2:
                    blocks["purity"] = pur
                    d["tier_order"] = [("purity", ["purity"])]
                for c in ("age", "female", "stage", "grade"):
                    if c in P:
                        VF[c] = pd.to_numeric(P[c], errors="coerce").values
                for c in pur.columns:
                    VF[f"purity_{c}"] = pur[c].values
            else:
                for c in ("age", "age_death", "female", "stage", "apoe4", "pmi"):
                    if c in P:
                        VF[c] = pd.to_numeric(P[c], errors="coerce").values
                d["tier_order"] = []
            d["blocks"], d["varframe"] = blocks, (VF if VF.shape[1] else None)
            d["specs8"] = [dict(name=sp["name"], kind=sp["kind"],
                                tiers=self._tiers(d, sp["name"], sp["kind"], sp["rows"], sp["C"], sp["y"], True))
                           for sp in d["specs"]]
            tasks = []
            for t in p7.ml_tasks(d):
                t2 = dict(t)
                t2["tiers"] = self._tiers(d, t["name"], t["kind"], t["rows"], np.column_stack([np.ones(len(t["rows"])), t["C"]]),
                                          t["y"], False)
                t2["clin_names"] = self._base_names(d, t)
                tasks.append(t2)
            d["tasks8"] = tasks
        # ---- construct-validity inputs: ROSMAP RNA-seq and TCGA RNA-seq / RPPA
        gpos = pd.Index(self.GI)
        for d in self.D:
            d["cv"], d["prot"] = None, None
            if d["name"].startswith("AD-brain-ROSMAP") and L is not None:
                ids = np.asarray(d["indiv"]).astype(str)
                rows = np.array([i for i, x in enumerate(ids) if x in L.index])
                if len(rows) >= 60:
                    expressed = L.columns[(L.median(axis=0) >= 1).values]
                    Lm = L.loc[ids[rows], expressed]
                    gi = gpos.get_indexer(Lm.columns)
                    has = np.zeros(len(gpos), bool)
                    Zm = np.zeros((len(rows), len(gpos)), np.float32)
                    ok = gi >= 0
                    Zm[:, gi[ok]] = p6.zcols(Lm.values[:, ok])
                    has[gi[ok]] = True
                    cov = d["P"].iloc[rows][[c for c in ("age_death", "female", "pmi") if c in d["P"]]].apply(pd.to_numeric, errors="coerce")
                    cov = cov.fillna(cov.median())
                    comp = d["blocks"].get("composition")
                    parts = [np.ones(len(rows)), cov.values]
                    if comp is not None:
                        cc = comp.iloc[rows].fillna(comp.median())
                        parts.append(cc.values)
                    d["cv"] = dict(rows=rows, Zm=Zm, has=has.astype(np.float32), Cint=np.column_stack(parts))
            elif d["name"].startswith("TCGA-") and d.get("mrna_z") is not None:
                rows = d["mrna_rows"]
                cov = d["P"].iloc[rows][["age", "female"]].apply(pd.to_numeric, errors="coerce")
                cov = cov.fillna(cov.median())
                parts = [np.ones(len(rows)), cov.values]
                if "purity" in d["blocks"]:
                    pu = d["blocks"]["purity"].iloc[rows]
                    parts.append(pu.fillna(pu.median()).values)
                d["cv"] = dict(rows=rows, Zm=d["mrna_z"][rows], has=d["mrna_has"].astype(np.float32), Cint=np.column_stack(parts))
                if d.get("rppa") is not None:
                    rp = d["rppa"].iloc[rows]
                    genes = [g for g in rp.columns if g in gpos and d["mrna_has"][gpos.get_loc(g)]]
                    if genes:
                        gidx = np.array([gpos.get_loc(g) for g in genes])
                        d["prot"] = dict(rows=rows, genes=genes, gidx=gidx, P=rp[genes].values.astype(float),
                                         M=d["mrna_z"][rows][:, gidx].astype(float), Cint=d["cv"]["Cint"])
        for d in self.D:
            for k in [k for k in list(d) if k in ("mrna", "rppa", "rppa_z", "rppa_has", "rppa_rows", "rppa_Q", "mrna_Q")]:
                d[k] = None
        # ---- cross-platform (same people) and harmonised replication inputs
        ns, sa = self._cohort("ROSMAP_NS"), self._cohort("ROSMAP_SEQ_all")
        kpos = {k: i for i, k in enumerate(self.keys_all)}
        rep = None
        if ns is not None and sa is not None:
            idn = list(np.asarray(ns["indiv"]).astype(str))
            ida = list(np.asarray(sa["indiv"]).astype(str))
            both = [i for i in idn if i in set(ida)]
            if len(both) >= 30:
                Xn = ns["X"].iloc[[idn.index(i) for i in both]]
                Xa = sa["X"].iloc[[ida.index(i) for i in both]]
                Xn = Xn[[k for k in Xn.columns if k in kpos]]
                Xa = Xa[[k for k in Xa.columns if k in kpos]]
                ck = sorted(set(Xn.columns) & set(Xa.columns))

                def mk(X, nm):
                    return dict(name=nm, context="AD", Xv=X.values.astype(np.float64), kidx=np.array([kpos[k] for k in X.columns]),
                                kidx_names=np.array(list(X.columns)), engage_folds=None)
                rep = dict(versions={"common_keys": (mk(Xn[ck], "NS"), mk(Xa[ck], "SEQ")),
                                     "own_keys": (mk(Xn, "NS"), mk(Xa, "SEQ"))}, n=len(both), n_common_keys=len(ck))
                log(f"cross-platform: {len(both)} people on both platforms, {len(ck)} miRNA keys measured on both")
        dn, dq = self._dataset("AD-brain-ROSMAP_NS"), self._dataset("AD-brain-ROSMAP_SEQ_new")
        rep_pair = None
        if dn is not None and dq is not None:
            keys = sorted(set(self.D[dn]["kidx_names"]) & set(self.D[dq]["kidx_names"]))
            rep_pair = (dict(d=self.D[dn], ps=pseudo(self.D[dn], keys)), dict(d=self.D[dq], ps=pseudo(self.D[dq], keys)))
            log(f"replication pair NanoString / sequencing (no shared people): {len(keys)} miRNA keys measured on both")
        # ---- external validation pairs
        pairs = []
        brain = [self._dataset(n) for n in ("AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new", "AD-brain-GSE354056",
                                            "AD-brain-GSE309036")]
        ser = self._dataset("serum-dementia-GSE120584")
        for tr in brain[:2]:
            if tr is None:
                continue
            for te in brain + [ser]:
                if te is None or te == tr:
                    continue
                for task_tr, task_te in (("AD_vs_CTRL", "AD_vs_CTRL"), ("AD_vs_CTRL", "AD_vs_NC"), ("mmse_lv", "mmse_lv")):
                    sA = next((s for s in self.D[tr]["specs"] if s["name"] == task_tr), None)
                    sB = next((s for s in self.D[te]["specs"] if s["name"] == task_te), None)
                    if sA is None or sB is None or sA["kind"] != sB["kind"]:
                        continue
                    if sA["kind"] == "binary" and not binary_ok(sB["y"], 8):
                        continue
                    cn = [c for c in ("age_death", "female", "pmi") if c in self.D[tr]["P"] and c in self.D[te]["P"]]
                    if not cn:
                        cn = [c for c in ("age", "female") if c in self.D[tr]["P"] and c in self.D[te]["P"]]
                    PA = self.D[tr]["P"].iloc[sA["rows"]][cn].apply(pd.to_numeric, errors="coerce") if cn else None
                    PB = self.D[te]["P"].iloc[sB["rows"]][cn].apply(pd.to_numeric, errors="coerce") if cn else None
                    if cn and (PA.isna().mean().max() > 0.2 or PB.isna().mean().max() > 0.2):
                        cn = []
                    pairs.append(dict(train=tr, test=te, task=f"{task_tr}->{task_te}", specA=sA, specB=sB, clin=cn,
                                      CA=PA.fillna(PA.median()).values if cn else None,
                                      CB=PB.fillna(PB.median()).values if cn else None))
        self.pairs = pairs
        log(f"external validation: {len(pairs)} train -> test pairs")
        _G8.clear()
        _G8.update(D=self.D, dir=self.J, priv=self.PRIV, heavy=set(), primary=REFERENCE, repro=rep, rep_pair=rep_pair,
                   pairs=pairs, cap=int(self.cfg.get("ml_max_n", 2000)), cap_single=int(self.cfg.get("ml_max_n_single", 800)))
        self.tsv(pd.DataFrame([dict(dataset=d["name"], n=len(d["X"]), mirna_keys=d["X"].shape[1],
                                    paired_mrna=d["cv"] is not None, protein=d["prot"] is not None,
                                    covariate_blocks=",".join(f"{k}({v.shape[1]})" for k, v in d["blocks"].items()),
                                    tiers="base," + ",".join(t for t, _ in d["tier_order"]),
                                    tasks=",".join(f"{t['name']}[{'/'.join(f'{x[0]}:{len(x[1])}' for x in t['tiers'])}]"
                                                   for t in d["tasks8"])) for d in self.D]), "C0_cohorts_tiers.tsv")
        log(f"phase 8 prepared: {len(self.D)} cohorts, {len(kegg)} KEGG pathways, {len(self.Ts)} target models x "
            f"{len(self.Ws)} weights")

    def _base_names(self, d, t):
        P = d["P"]
        for cand in (["age_death", "female", "pmi"], ["age", "female", "stage"], ["age", "female"], ["female"]):
            have = [c for c in cand if c in P]
            if len(have) == t["C"].shape[1]:
                return have
        return [f"clinical_{j + 1}" for j in range(t["C"].shape[1])]

    def _tiers(self, d, name, kind, rows, Cint, y, with_intercept):
        rows = np.asarray(rows)
        base_C = Cint if with_intercept else Cint[:, 1:]
        out = [("base", rows, base_C, y)]
        if name == "tumour_vs_normal":
            return out
        for tname, blocks in d.get("tier_order", []):
            if tname == "full" and name not in COG:
                continue
            V = np.column_stack([d["blocks"][b].values[rows] for b in blocks])
            ok = np.isfinite(V).all(1)
            if ok.sum() < 30:
                continue
            Vk = V[ok]
            Vk = Vk[:, Vk.std(0) > 0]
            yk = y[ok]
            if kind == "binary" and not binary_ok(yk, 10):
                continue
            if kind == "survival" and yk[:, 1].sum() < 20:
                continue
            out.append((tname, rows[ok], np.column_stack([base_C[ok], Vk]), yk))
        return out

    # ------------------------------------------------------------------------------------------------ pool
    def pool8(self, fn, jobs, label):
        return self._pool(functools.partial(_run_safe, fn.__name__), jobs, label)

    # ------------------------------------------------------------------------------------------------ V: construct
    def construct(self):
        jobs = [(i, T, W) for i, d in enumerate(self.D) if d["cv"] is not None for T in self.Ts for W in self.Ws]
        self.pool8(_job_construct, jobs, "construct validity")
        jobs = [(i, T) for i, d in enumerate(self.D) if d["prot"] is not None for T in self.Ts]
        self.pool8(_job_protein, jobs, "protein beyond mRNA")
        summ, path = [], []
        for f in glob.glob(os.path.join(self.J, "construct", "*.pkl")):
            o = pd.read_pickle(f)
            if o["summary"]:
                summ.append(o["summary"])
                path += o["path"]
        V = pd.DataFrame(summ)
        if len(V):
            self.tsv(V.sort_values(["dataset", "T", "W"]), "V1_construct_validity.tsv")
            self.tsv(pd.DataFrame(path), "V1b_construct_validity_per_pathway.tsv.gz")
        pr = []
        for f in glob.glob(os.path.join(self.J, "protein", "*.pkl")):
            pr += pd.read_pickle(f)
        PR = pd.DataFrame(pr)
        if len(PR):
            self.tsv(PR, "V2b_protein_beyond_mrna_per_gene.tsv.gz")
            agg = []
            for (ds, T), g in PR.groupby(["dataset", "T"]):
                r = g.r_protein_given_mrna.dropna()
                agg.append(dict(dataset=ds, T=T, n_genes=len(r), median_r_protein_given_mrna=r.median(),
                                frac_negative=(r < 0).mean(),
                                p_sign=stats.binomtest(int((r < 0).sum()), len(r), 0.5, alternative="greater").pvalue if len(r) else np.nan,
                                median_r_mrna=g.r_mrna.median()))
            A = pd.DataFrame(agg)
            pooled = []
            for T, g in PR.groupby("T"):
                r = g.r_protein_given_mrna.dropna()
                pooled.append(dict(dataset="ALL TCGA (pooled genes x cancers)", T=T, n_genes=len(r),
                                   median_r_protein_given_mrna=r.median(), frac_negative=(r < 0).mean(),
                                   p_sign=stats.binomtest(int((r < 0).sum()), len(r), 0.5, alternative="greater").pvalue,
                                   median_r_mrna=g.r_mrna.median()))
            self.tsv(pd.concat([pd.DataFrame(pooled), A]), "V2_protein_beyond_mrna.tsv")
        # primary choice
        prim, why = REFERENCE, "construct-validity table empty: reference combination used"
        if len(V):
            avail = {}
            for W in self.Ws:
                avail[W] = all(p6._weights_for(d, self.Ts[0], W) is not None for d in self.D)
            V2 = V[(V.W != "ENGAGEMENT") & V.W.map(avail)]
            rank = V2.groupby(["T", "W"]).agg(median_specificity=("specific_specificity", "median"),
                                              median_own_r=("specific_median_own_r", "median"),
                                              median_specificity_raw=("raw_specificity", "median"),
                                              n_cohorts=("dataset", "nunique")).reset_index()
            rank = rank.sort_values(["median_specificity", "median_own_r"], ascending=[False, True])
            allrank = V.groupby(["T", "W"]).agg(median_specificity=("specific_specificity", "median"),
                                                median_own_r=("specific_median_own_r", "median"),
                                                median_specificity_raw=("raw_specificity", "median"),
                                                frac_negative_fdr=("specific_frac_negative_fdr05", "median"),
                                                n_cohorts=("dataset", "nunique")).reset_index()
            allrank["eligible"] = [(W != "ENGAGEMENT") and avail.get(W, False) for W in allrank.W]
            self.tsv(allrank.sort_values("median_specificity", ascending=False), "V3_target_model_weight_ranking.tsv")
            if len(rank):
                prim = (rank["T"].iloc[0], rank["W"].iloc[0])
                why = (f"highest median specificity of the pathway-specific part ({rank.median_specificity.iloc[0]:.3f}) "
                       f"over {int(rank.n_cohorts.iloc[0])} cohorts with paired mRNA")
        self.primary = prim
        _G8["primary"] = prim
        _G8["heavy"] = {prim, REFERENCE}
        self.summary["primary"] = dict(T=prim[0], W=prim[1], reason=why, reference=list(REFERENCE))
        self.log(f"PRIMARY combination: {prim} ({why}); reference {REFERENCE}")

    # ------------------------------------------------------------------------------------------------ P, M, R, X
    def reproducibility(self):
        if _G8.get("repro") is None:
            self.log("cross-platform reproducibility skipped (no people on both platforms)")
            return
        self.pool8(_job_repro, [(T, W) for T in self.Ts for W in self.Ws], "cross-platform reproducibility")
        S, P = [], []
        for f in glob.glob(os.path.join(self.J, "repro", "*.pkl")):
            o = pd.read_pickle(f)
            S += o["summary"]
            P += o["path"]
        if S:
            self.tsv(pd.DataFrame(S).sort_values(["keys", "T", "W"]), "P1_cross_platform_reproducibility.tsv")
            self.tsv(pd.DataFrame(P), "P1b_cross_platform_per_pathway.tsv.gz")

    def models(self):
        order = sorted(range(len(self.D)), key=lambda i: -len(self.D[i]["X"]))
        heavy = [(i, T, W) for (T, W) in _G8["heavy"] for i in order]
        rest = [(i, T, W) for T in self.Ts for W in self.Ws if (T, W) not in _G8["heavy"] for i in order]
        self.pool8(_job_models, heavy + rest, "association + prediction")
        jobs = [(i, ti) for i in order for ti in range(len(self.D[i]["tasks8"]))]
        self.pool8(_job_single, jobs, "single pathway-specific shifts (primary)")

    def replication(self):
        if _G8.get("rep_pair") is None:
            self.log("ROSMAP replication skipped")
            return
        self.pool8(_job_replication, [(T, W) for T in self.Ts for W in self.Ws], "ROSMAP replication")

    def external(self):
        jobs = [(pi, T, W) for pi in range(len(self.pairs)) for T in self.Ts for W in self.Ws]
        self.pool8(_job_external, jobs, "external validation")

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        acc = {k: [] for k in ("assoc_sum", "assoc_path", "models", "shap", "common", "overlap", "dropone")}
        axes, loads = [], {}
        for f in glob.glob(os.path.join(self.J, "models", "*.pkl")):
            o = pd.read_pickle(f)
            if o.get("none"):
                continue
            for k in acc:
                acc[k] += o.get(k, []) or []
            if o.get("axes"):
                axes.append(o["axes"]["info"])
                loads[(o["dataset"], o["T"], o["W"])] = o["axes"]["loadings"]
        M = pd.DataFrame(acc["models"])
        if len(M):
            M["fdr_gain"] = np.nan
            m0 = M.rep == 0
            for _, idx in M[m0 & M.p_gain.notna()].groupby(["T", "W", "alg", "model", "tier"]).groups.items():
                M.loc[idx, "fdr_gain"] = bh(M.loc[idx, "p_gain"].values)
            self.tsv(M[M.rep == 0].drop(columns=["rep"]), "M1_within_cohort_models.tsv.gz")
            heavyM = M[M.apply(lambda r: (r["T"], r["W"]) in _G8["heavy"], axis=1) & (M.alg == "LR")]
            if len(heavyM):
                rep = heavyM.groupby(["dataset", "T", "W", "task", "tier", "model"]).agg(
                    metric_mean_over_5_repeats=("metric", "mean"), metric_min=("metric", "min"), metric_max=("metric", "max"),
                    gain_mean=("gain_vs_clinical", "mean"), gain_min=("gain_vs_clinical", "min"),
                    n_repeats=("metric", "size")).reset_index()
                self.tsv(rep, "M1b_heavy_LR_repeat_stability.tsv")
            self.M = M[M.rep == 0]
        AS = pd.DataFrame(acc["assoc_sum"])
        if len(AS):
            self.tsv(AS, "A1_association_summary.tsv.gz")
        AP = pd.DataFrame(acc["assoc_path"])
        if len(AP):
            self.tsv(AP, "A1b_association_per_pathway_heavy.tsv.gz")
            self.meta(AP)
        if acc["shap"]:
            self.shap_tables(acc["shap"])
        for k, nm in (("common", "K2_commonality_clinical_vs_pathways.tsv"), ("overlap", "K1_clinical_variables_vs_pathway_scores.tsv"),
                      ("dropone", "K3_drop_one_clinical_variable.tsv")):
            if acc[k]:
                self.tsv(pd.DataFrame(acc[k]), nm)
        if axes:
            self.tsv(pd.DataFrame(axes), "G1_shared_axes.tsv")
            sim = []
            keysl = list(loads)
            for i in range(len(keysl)):
                for j in range(i + 1, len(keysl)):
                    a, b = keysl[i], keysl[j]
                    if a[1:] != b[1:]:
                        continue
                    c = loads[a].index.intersection(loads[b].index)
                    if len(c) >= 20:
                        sim.append(dict(T=a[1], W=a[2], dataset_a=a[0], dataset_b=b[0], n_pathways=len(c),
                                        cosine=float(np.dot(loads[a][c], loads[b][c]) /
                                                     (np.linalg.norm(loads[a][c]) * np.linalg.norm(loads[b][c])))))
            if sim:
                self.tsv(pd.DataFrame(sim), "G2_axis1_similarity_between_cohorts.tsv.gz")
        SI = []
        for f in glob.glob(os.path.join(self.J, "single", "*.pkl")):
            SI += pd.read_pickle(f)
        SI = pd.DataFrame(SI)
        if len(SI):
            SI["fdr_gain_specific"] = np.nan
            for _, idx in SI[SI.p_gain_specific.notna()].groupby(["dataset", "task", "tier"]).groups.items():
                SI.loc[idx, "fdr_gain_specific"] = bh(SI.loc[idx, "p_gain_specific"].values)
            self.tsv(SI, "M2_single_pathway_specific_shift_primary.tsv.gz")
        RS, RP = [], []
        for f in glob.glob(os.path.join(self.J, "replication", "*.pkl")):
            o = pd.read_pickle(f)
            RS += o["summary"]
            RP += o["path"]
        if RS:
            self.tsv(pd.DataFrame(RS), "R1_rosmap_replication_harmonised.tsv")
            self.tsv(pd.DataFrame(RP), "R1b_rosmap_replication_per_pathway_heavy.tsv.gz")
        EX = []
        for f in glob.glob(os.path.join(self.J, "external", "*.pkl")):
            EX += pd.read_pickle(f)
        if EX:
            self.tsv(pd.DataFrame(EX), "X1_external_validation.tsv")

    def meta(self, AP):
        A = AP[AP.dataset.str.startswith("AD-brain") & (AP.tier == "base") & AP.version.isin(["raw", "specific"])]
        rows = []
        for (T, W, outc, ver, pw), g in A.groupby(["T", "W", "outcome", "version", "pathway"]):
            if g.dataset.nunique() < 2:
                continue
            r = np.tanh(g.z.values / np.sqrt(np.maximum(g.neff.values, 1)))
            fz, v = np.arctanh(np.clip(r, -0.999, 0.999)), 1 / np.maximum(g.neff.values, 1)
            mu, z, tau2, I2, k = random_effects(fz, v)
            rows.append(dict(T=T, W=W, outcome=outc, version=ver, pathway=pw, k_cohorts=k, pooled_r=np.tanh(mu), z=z,
                             p=2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan, tau2=tau2, I2=I2,
                             same_sign=int(max((r > 0).sum(), (r < 0).sum())), cohorts=",".join(g.dataset)))
        Mt = pd.DataFrame(rows)
        if len(Mt):
            Mt["fdr"] = np.nan
            for _, idx in Mt.groupby(["T", "W", "outcome", "version"]).groups.items():
                Mt.loc[idx, "fdr"] = bh(Mt.loc[idx, "p"].values)
            self.tsv(Mt, "A2_meta_AD_brain_heavy.tsv.gz")

    def shap_tables(self, shp):
        rows = []
        for s in shp:
            for nm, a, dr in zip(s["names"], s["mean_abs"], s["direction"]):
                rows.append(dict(dataset=s["dataset"], T=s["T"], W=s["W"], task=s["task"], fold=s["fold"], feature=nm,
                                 mean_abs_shap=a, direction=dr))
        R = pd.DataFrame(rows)
        agg = R.groupby(["dataset", "T", "W", "task", "feature"]).agg(mean_abs_shap=("mean_abs_shap", "mean"),
                                                                       direction=("direction", "mean"),
                                                                       folds=("fold", "nunique")).reset_index()
        agg["is_shared_axis"] = agg.feature.str.startswith("AXIS")
        agg["rank"] = agg.groupby(["dataset", "T", "W", "task"]).mean_abs_shap.rank(ascending=False)
        self.tsv(agg.sort_values(["dataset", "task", "rank"]), "SH1_shap_heavy.tsv.gz")
        share = agg.groupby(["dataset", "T", "W", "task"]).apply(
            lambda g: pd.Series(dict(shap_share_shared_axes=g.mean_abs_shap[g.is_shared_axis].sum() / g.mean_abs_shap.sum(),
                                     n_axes=int(g.is_shared_axis.sum()),
                                     top_specific=", ".join(g[~g.is_shared_axis].nsmallest(5, "rank").feature)))).reset_index()
        self.tsv(share, "SH2_shap_share_shared_axes.tsv")

    # ------------------------------------------------------------------------------------------------ figures
    def figures8(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        T = self.T
        prim = getattr(self, "primary", REFERENCE)
        # F1 reproducibility
        p = os.path.join(T, "P1b_cross_platform_per_pathway.tsv.gz")
        p1 = os.path.join(T, "P1_cross_platform_reproducibility.tsv")
        if os.path.exists(p) and os.path.exists(p1):
            P = pd.read_csv(p, sep="\t")
            S1 = pd.read_csv(p1, sep="\t")
            P = P[(P["T"] == prim[0]) & (P.W == prim[1]) & (P["keys"] == "common_keys")]
            s1 = S1[(S1["T"] == prim[0]) & (S1.W == prim[1]) & (S1["keys"] == "common_keys")]
            if len(P) and len(s1):
                fig, ax = plt.subplots(figsize=(3.5, 2.8))
                ax.boxplot([P.rho_raw.dropna(), P.rho_specific.dropna()], widths=0.5, showfliers=False)
                ax.set_xticks([1, 2])
                ax.set_xticklabels(["pathway score", "pathway-specific\nshift"])
                axv = [s1[c].iloc[0] for c in s1.columns if c.startswith("rho_axis") and np.isfinite(s1[c].iloc[0])]
                ax.scatter([3] * len(axv), axv, color="#1F3F73", zorder=3)
                ax.set_xticks([1, 2, 3])
                ax.set_xticklabels(["pathway score", "pathway-specific\nshift", "shared axes"])
                ax.set_ylabel("Spearman r, same person,\nNanoString vs sequencing")
                ax.set_title(f"Measurement reproducibility (n = {int(s1.n_people.iloc[0])})", loc="left")
                fig.savefig(os.path.join(self.F, "F1_cross_platform_reproducibility.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        # F2 construct validity heat map
        p = os.path.join(T, "V3_target_model_weight_ranking.tsv")
        if os.path.exists(p):
            V = pd.read_csv(p, sep="\t")
            H = V.pivot(index="T", columns="W", values="median_specificity").reindex(index=[t for t in T_ORDER if t in set(V["T"])])
            fig, ax = plt.subplots(figsize=(5.5, 2.6))
            im = ax.imshow(H.values, cmap="viridis", aspect="auto")
            ax.set_xticks(range(H.shape[1]))
            ax.set_xticklabels(H.columns, rotation=30, ha="right")
            ax.set_yticks(range(H.shape[0]))
            ax.set_yticklabels(H.index)
            for i in range(H.shape[0]):
                for j in range(H.shape[1]):
                    if np.isfinite(H.values[i, j]):
                        ax.text(j, i, f"{H.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
            fig.colorbar(im, ax=ax, label="specificity (0.5 = none)")
            ax.set_title("Own-pathway mRNA repression, specific part", loc="left")
            fig.savefig(os.path.join(self.F, "F2_construct_validity.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        # F3 AD prediction by tier (primary, LR) + external
        if hasattr(self, "M") and len(self.M):
            M = self.M[(self.M["T"] == prim[0]) & (self.M.W == prim[1]) & (self.M.alg == "LR")
                       & self.M.dataset.isin(["AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new"]) & (self.M.task == "AD_vs_CTRL")]
            if len(M):
                tiers = [t for t in ("base", "technical", "composition", "full") if t in set(M.tier)]
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
                mods = [("clinical", "o", "#9A9A9A"), ("G+clin", "^", "#7FA7C9"), ("R+clin", "v", "#5B8DB8"), ("GR+clin", "D", "#1F3F73")]
                for ax, ds in zip(axs, ["AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new"]):
                    for k_, (m, mk, col) in enumerate(mods):
                        v = [M[(M.dataset == ds) & (M.tier == t) & (M.model == m)].metric.mean() for t in tiers]
                        ax.plot(np.arange(len(tiers)) + (k_ - 1.5) * 0.12, v, mk, color=col, label=m, ls="none")
                    ax.set_xticks(range(len(tiers)))
                    ax.set_xticklabels(tiers)
                    ax.set_title(ds.replace("AD-brain-", ""), loc="left")
                axs[0].set_ylabel("AD vs control, CV AUC")
                axs[1].legend(frameon=False, loc="lower right")
                fig.savefig(os.path.join(self.F, "F3_AD_prediction_by_tier.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        # F4 replication raw vs specific
        p = os.path.join(T, "R1b_rosmap_replication_per_pathway_heavy.tsv.gz")
        if os.path.exists(p):
            R = pd.read_csv(p, sep="\t")
            R = R[(R["T"] == prim[0]) & (R.W == prim[1]) & (R.outcome == "AD_vs_CTRL") & (R.tier == "base")]
            if len(R):
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
                for ax, ver in zip(axs, ["raw", "specific"]):
                    g = R[R.version == ver]
                    ax.scatter(g.z_NS, g.z_SEQ, s=8, alpha=0.6, color="#5B8DB8", edgecolor="none")
                    ax.axhline(0, color="#BBBBBB", lw=0.6)
                    ax.axvline(0, color="#BBBBBB", lw=0.6)
                    rho = stats.spearmanr(g.z_NS, g.z_SEQ, nan_policy="omit")[0]
                    ax.set_title(f"{ver}: Spearman r = {rho:.2f}", loc="left")
                    ax.set_xlabel("AD association, NanoString (z)")
                axs[0].set_ylabel("AD association, sequencing (z)")
                fig.savefig(os.path.join(self.F, "F4_rosmap_replication.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)

    # ------------------------------------------------------------------------------------------------ report
    def report8(self):
        L = [f"# miRBurden phase 8 (v{VERSION})", "", "```", json.dumps(PLAN8, indent=1), "```", "", "## Steps", ""]
        L += [f"- {k}: {v}" for k, v in self.summary.get("steps", {}).items()]
        L += ["", f"Primary combination: {json.dumps(self.summary.get('primary'))}", ""]
        for nm, title, q in (("I1_cohort_integrity.tsv", "Cohort integrity", None),
                             ("V3_target_model_weight_ranking.tsv", "Construct validity ranking", None),
                             ("V2_protein_beyond_mrna.tsv", "Protein beyond mRNA (pooled first)", None),
                             ("P1_cross_platform_reproducibility.tsv", "Cross-platform reproducibility", None),
                             ("R1_rosmap_replication_harmonised.tsv", "ROSMAP replication (AD_vs_CTRL, mmse_lv)",
                              lambda d: d[d.outcome.isin(["AD_vs_CTRL", "mmse_lv"])]),
                             ("X1_external_validation.tsv", "External validation (LR)", lambda d: d[d.alg == "LR"]),
                             ("K2_commonality_clinical_vs_pathways.tsv", "Clinical vs pathway commonality (heavy)", None),
                             ("SH2_shap_share_shared_axes.tsv", "SHAP share of shared axes", None)):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                d = pd.read_csv(p, sep="\t")
                if q is not None:
                    d = q(d)
                L += ["", f"## {title}", "", "```", d.head(80).round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_phase8.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_phase8.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.load8()
        self.step("integrity", self.integrity)
        self.step("prepare", self.prepare8)
        if hasattr(self, "Ts"):
            self.step("construct_validity", self.construct)
            if not hasattr(self, "primary"):
                self.primary = REFERENCE
                _G8["heavy"] = {REFERENCE}
            self.step("cross_platform_reproducibility", self.reproducibility)
            self.step("models", self.models)
            self.step("replication", self.replication)
            self.step("external_validation", self.external)
            self.step("collect", self.collect)
            self.step("figures", self.figures8)
        self.step("report", self.report8)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# ======================================================================================================== self-test
def _toy_world(rng, n=300, nk=60, ng=400, P=40, repress=True, signal=True):
    """Synthetic miRNAs, targets, pathways and mRNA with a known structure, installed as the module's globals."""
    T = "validated_mtb"
    A = (rng.random((nk, ng)) < 0.03).astype(np.float32)
    sets = [np.sort(rng.choice(ng, rng.integers(15, 40), replace=False)) for _ in range(P)]
    Sall = sparse.csr_matrix((np.ones(sum(map(len, sets))), (np.repeat(np.arange(P), list(map(len, sets))),
                                                              np.concatenate(sets))), shape=(P, ng))
    g = rng.normal(size=n)                                    # shared axis (global miRNA level)
    L = 0.8 * g[:, None] + rng.normal(size=(n, nk))
    X = np.exp(1 + 0.5 * L)
    u = X @ A                                                 # miRNA input to each gene
    Mr = rng.normal(size=(n, ng)) + 0.5 * g[:, None]          # global confounder in mRNA
    if repress:
        Mr = Mr - 1.5 * (np.log1p(u) - np.log1p(u).mean(0)) / (np.log1p(u).std(0) + 1e-9)
    G = dict(T=[T], A={T: A}, Sall={T: Sall}, uniform=np.ones(ng, np.float32), constraint=None, expr={}, crispr={},
             prior={}, engage_own={}, engage_ctx={}, min_contrib=5)
    p6._G.clear()
    p6._G.update(G)
    p7._G.clear()
    p7._G.update(G, kegg=np.arange(P), kegg_names=[f"PW{j}" for j in range(P)])
    Sfull = X @ np.asarray((Sall @ A.T).T)
    Zs = zt(Sfull)
    k, _ = kfor(Zs)
    R = dapply(Zs, *dfit(Zs, k))[1]
    y = (R[:, 3] / R[:, 3].std() + 0.5 * rng.normal(size=n) > 0).astype(float) if signal else (rng.random(n) > 0.5).astype(float)
    age = rng.normal(70, 8, n)
    d = dict(name="AD-brain-TOY", context="AD", tissue="brain", X=pd.DataFrame(X, columns=[f"k{i}" for i in range(nk)]),
             Xv=X, kidx=np.arange(nk), kidx_names=np.array([f"k{i}" for i in range(nk)]), P=pd.DataFrame(dict(age=age)),
             row_ids=[f"s{i}" for i in range(n)], blocks={}, tier_order=[],
             varframe=pd.DataFrame(dict(age=age, batch=np.where(rng.random(n) > 0.5, "b1", "b2"))))
    C = np.column_stack([np.ones(n), age])
    d["specs8"] = [dict(name="AD_vs_CTRL", kind="binary", tiers=[("base", np.arange(n), C, y)])]
    d["tasks8"] = [dict(name="AD_vs_CTRL", kind="binary", seed=5, clin_names=["age"], tiers=[("base", np.arange(n), C[:, 1:], y)])]
    d["cv"] = dict(rows=np.arange(n), Zm=p6.zcols(Mr).astype(np.float32), has=np.ones(ng, np.float32), Cint=C)
    return d, Mr, u, y


def selftest8(out, log):
    os.makedirs(out, exist_ok=True)
    res = {f"phase7_{k}": v for k, v in p7.selftest7(out, lambda *a: None).items()}
    rng = np.random.default_rng(8)
    tmp = os.path.join(out, "jobs")
    for s in ("models", "single", "construct", "protein", "repro", "replication", "external"):
        os.makedirs(os.path.join(tmp, s), exist_ok=True)
    # decomposition: a planted shared factor goes to G, a planted single-column signal stays in R
    n, Pn = 400, 30
    g = rng.normal(size=n)
    Z = np.outer(g, rng.uniform(0.7, 1.0, Pn)) + 0.3 * rng.normal(size=(n, Pn))
    Z[:, 4] += rng.normal(size=n)
    Za = zt(np.exp(Z))
    k, _ = kfor(Za)
    Gs, R = dapply(Za, *dfit(Za, k))
    res["decomposition_axis_is_shared_factor"] = bool(abs(np.corrcoef(Gs[:, 0], g)[0, 1]) > 0.9)
    res["decomposition_specific_kept"] = bool(np.argmax(R.std(0)) == 4)
    ff = fold_features(np.exp(Z[:300]), np.exp(Z[300:]))
    res["fold_decomposition_no_test_leak"] = bool(abs(ff["G"][1].mean()) > 1e-6 and abs(ff["G"][0].mean()) < 1e-8)
    # construct validity with and without repression
    for lab, rep in (("repression", True), ("null", False)):
        d, Mr, u, y = _toy_world(np.random.default_rng(81), repress=rep)
        _G8.clear()
        _G8.update(D=[d], dir=tmp, priv=out, heavy={REFERENCE}, primary=REFERENCE, cap=2000, cap_single=800)
        for f in glob.glob(os.path.join(tmp, "construct", "*")):
            os.remove(f)
        _job_construct((0, "validated_mtb", "UNIFORM"))
        o = pd.read_pickle(os.path.join(tmp, "construct", "0__validated_mtb__UNIFORM.pkl"))["summary"]
        res[f"construct_{lab}_specificity"] = round(o["specific_specificity"], 3)
        res[f"construct_{lab}_own_r"] = round(o["specific_median_own_r"], 3)
    res["construct_detects_repression"] = bool(res["construct_repression_specificity"] > 0.65 and res["construct_repression_own_r"] < 0)
    res["construct_null_calibrated"] = bool(abs(res["construct_null_specificity"] - 0.5) < 0.08)
    # protein beyond mRNA
    d, Mr, u, y = _toy_world(np.random.default_rng(82))
    nP = 25
    gi = np.where((p6._G["A"]["validated_mtb"] > 0).sum(0) >= 2)[0][:nP]
    prot = Mr[:, gi] - 0.8 * p6.zcols(np.log1p(u[:, gi])) + 0.5 * rng.normal(size=(len(Mr), nP))
    d["prot"] = dict(rows=np.arange(len(Mr)), genes=[f"g{i}" for i in gi], gidx=gi, P=prot, M=Mr[:, gi], Cint=d["cv"]["Cint"])
    _G8["D"] = [d]
    _job_protein((0, "validated_mtb"))
    PR = pd.DataFrame(pd.read_pickle(os.path.join(tmp, "protein", "0__validated_mtb.pkl")))
    res["protein_beyond_mrna_negative"] = bool(PR.r_protein_given_mrna.median() < -0.2)
    # models: planted pathway-specific signal is found by R, and SHAP ranks it first
    d, Mr, u, y = _toy_world(np.random.default_rng(83))
    _G8.update(D=[d], heavy={REFERENCE})
    _job_models((0, "validated_mtb", "UNIFORM"))
    o = pd.read_pickle(os.path.join(tmp, "models", "0__validated_mtb__UNIFORM.pkl"))
    Mm = pd.DataFrame(o["models"])
    lr = Mm[(Mm.alg == "LR") & (Mm.rep == 0)].set_index("model").metric
    res["models_R_beats_G_on_specific_signal"] = bool(lr["R"] > lr["G"] + 0.1 and lr["R+clin"] > 0.7)
    A_ = pd.DataFrame(o["assoc_path"])
    a3 = A_[(A_.version == "specific")].set_index("pathway")
    res["association_specific_top_is_planted"] = bool(a3.z.abs().idxmax() == "PW3")
    if p7.HAS_XGB and o["shap"]:
        sh = pd.DataFrame([dict(f=f, a=a) for s in o["shap"] for f, a in zip(s["names"], s["mean_abs"])])
        res["shap_top_is_planted"] = bool(sh.groupby("f").a.mean().idxmax() == "PW3")
    res["commonality_computed"] = bool(len(o["common"]) and np.isfinite(o["common"][0]["unique_pathways"]))
    res["clinical_overlap_rows"] = bool(len(o["overlap"]) >= 2)
    # external validation: a model trained on one toy cohort transfers to an independent cohort of the same world
    dA, *_ = _toy_world(np.random.default_rng(84))
    spA = dict(name="AD_vs_CTRL", kind="binary", rows=np.arange(len(dA["Xv"])), y=dA["specs8"][0]["tiers"][0][3])
    rngB = np.random.default_rng(86)
    nB = 250
    gB = rngB.normal(size=nB)
    XB = np.exp(1 + 0.5 * (0.8 * gB[:, None] + rngB.normal(size=(nB, dA["Xv"].shape[1]))))
    Sall, A = p6._G["Sall"]["validated_mtb"], p6._G["A"]["validated_mtb"]
    SB = XB @ np.asarray((Sall @ A.T).T)
    ZB = zt(SB)
    RB = dapply(ZB, *dfit(ZB, kfor(ZB)[0]))[1]
    yB = (RB[:, 3] / RB[:, 3].std() + 0.5 * rngB.normal(size=nB) > 0).astype(float)
    dB = dict(dA, name="AD-brain-TOY-B", Xv=XB, X=pd.DataFrame(XB, columns=dA["kidx_names"]))
    spB = dict(name="AD_vs_CTRL", kind="binary", rows=np.arange(nB), y=yB)
    _G8.update(D=[dA, dB], pairs=[dict(train=0, test=1, task="AD_vs_CTRL->AD_vs_CTRL", specA=spA, specB=spB, clin=[],
                                       CA=None, CB=None)])
    _job_external((0, "validated_mtb", "UNIFORM"))
    EX = pd.DataFrame(pd.read_pickle(os.path.join(tmp, "external", "0__validated_mtb__UNIFORM.pkl")))
    lrx = EX[EX.alg == "LR"].set_index("model").metric
    res["external_transfer_works"] = bool(lrx["R"] > 0.7)
    res["external_ci_present"] = bool("ci_low" in EX.columns and EX.ci_low.notna().any())
    # meta-analysis against a hand computation
    fz, v = np.array([0.2, 0.35, 0.1]), np.array([0.01, 0.02, 0.015])
    mu, z, tau2, I2, k_ = random_effects(fz, v)
    w = 1 / v
    Q = (w * (fz - (w * fz).sum() / w.sum()) ** 2).sum()
    t2 = max(0, (Q - 2) / (w.sum() - (w ** 2).sum() / w.sum()))
    res["random_effects_matches_hand"] = bool(abs(mu - ((fz / (v + t2)).sum() / (1 / (v + t2)).sum())) < 1e-12)
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool) and k not in ("phase7_xgboost_available",))
    with open(os.path.join(out, "selftest_phase8.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    log(f"phase-8 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


# ======================================================================================================== main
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
        log = mb.Log(os.path.join(args.out, "selftest_phase8.log"))
        return 0 if selftest8(args.out, log)["passed"] else 2
    if args.cmd == "fetch":
        p6.fetch6(args.project, mb.Log())
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase8")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase8.log"))
    log(f"miRBurden phase 8 v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_phase8")
    for ov in ("config_phase2_overrides.json", "config_phase8_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    cfg["n_random_per_bin"] = 2
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_phase8.json"), "w") as fh:
        json.dump(dict(PLAN8, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Phase8(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
