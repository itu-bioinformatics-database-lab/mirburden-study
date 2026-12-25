#!/usr/bin/env python
"""
miRBurden phase 7: a miRNA-based pathway shift score for every person and every KEGG pathway, analysed inside each
cohort separately.

Score (unchanged):  Score_iP = sum_{g in KEGG pathway P} w_g * sum_m x_im * T_mg
  x  miRNA abundance (linear);  T  miRNA-target model (4);  w  gene weight (6 methods, never using outcomes)
For every cohort x target model x weight:
  1. association of each pathway score with every target factor of the cohort (partial correlation adjusted for the
     clinical covariates; Cox score test for survival); BH-FDR over the KEGG pathways
  2. 10-fold cross-validated prediction with logistic/linear regression, random forest, SVM (RBF) and XGBoost:
       clinical only | each pathway alone | each pathway + clinical | all pathways | all pathways + clinical
     survival endpoints become binary for prediction (death within 5 years, progression within 3 years)
  3. SHAP (exact TreeSHAP of the XGBoost models) in every fold; importance = mean |SHAP| over folds; stability =
     mean Spearman between the folds' importance vectors and how often a pathway is in a fold's top 10
Cohorts are never pooled; they are compared afterwards (league tables, agreement of pathway effects between cohorts
of the same disease).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import multiprocessing as mp
import os
import pickle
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

warnings.filterwarnings("ignore")
VERSION = "7.0.0"
ALGS = ["LR", "RF", "SVM", "XGB"]
T_ORDER = ["validated_mtb", "experimental_tarbase", "predicted_ts", "predicted_ts_graded"]
W_ORDER = ["UNIFORM", "CRISPR", "EXPRESSION", "CONSTRAINT", "ENGAGEMENT", "PRIOR"]
PLAN7 = {
    "version": VERSION, "seed": 20261217,
    "score": "Score_iP = sum_{g in KEGG P} w_g sum_m x_im T_mg, one score per person per KEGG pathway",
    "pathways": "KEGG (Enrichr KEGG_2026, or KEGG_2021_Human), 10-500 genes, >= 5 contributing genes",
    "target_models": T_ORDER, "weights": W_ORDER,
    "within_cohort_only": True,
    "association": "partial correlation adjusted for clinical covariates (binary/continuous); Cox score test on the "
                   "covariate-residualised score (survival); BH-FDR over KEGG pathways per cohort x outcome x T x W",
    "ml": "10-fold CV (stratified for binary), same folds for every model of a task; LR (L2, C=1), RF, SVM (RBF), "
          "XGBoost; binary -> AUC and average precision; continuous -> Spearman and R2; survival -> death within "
          "5 y / progression within 3 y (binary)",
    "ml_models": ["clinical", "pathway_alone", "pathway_plus_clinical", "all_pathways", "all_pathways_plus_clinical"],
    "feature_transform": "asinh(score / training median |score|), then z-score with training mean/sd",
    "max_n": {"multi_pathway_models": 2000, "single_pathway_models": 800},
    "gain_test": "(model - clinical) over the 10 folds, Nadeau-Bengio corrected t, BH over tasks",
    "shap": "XGBoost TreeSHAP (pred_contribs) on each test fold; mean |SHAP|; fold-to-fold Spearman; top-10 frequency",
    "single_pathway_priority": "target models validated -> experimental -> predicted -> graded, all weights each; "
                               "stops after the time budget and resumes on the next submission",
}
OS_YEARS, PFI_YEARS = 5, 3


# ======================================================================================================== models
def _xgb():
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


HAS_XGB = _xgb()


def make_model(alg, kind, big):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.svm import SVC, SVR
    nt = 300 if big else 50
    if kind == "binary":
        if alg == "LR":
            return LogisticRegression(C=1.0, max_iter=3000)
        if alg == "RF":
            return RandomForestClassifier(n_estimators=nt, min_samples_leaf=5, max_features="sqrt", n_jobs=1,
                                          random_state=0)
        if alg == "SVM":
            return SVC(C=1.0, kernel="rbf", gamma="scale")
        if HAS_XGB:
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=nt, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                 n_jobs=1, tree_method="hist", eval_metric="logloss", random_state=0, verbosity=0)
        return HistGradientBoostingClassifier(max_iter=nt, max_depth=3, learning_rate=0.05, random_state=0)
    if alg == "LR":
        return Ridge(alpha=1.0)
    if alg == "RF":
        return RandomForestRegressor(n_estimators=nt, min_samples_leaf=5, max_features="sqrt", n_jobs=1, random_state=0)
    if alg == "SVM":
        return SVR(C=1.0, kernel="rbf", gamma="scale")
    if HAS_XGB:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=nt, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            n_jobs=1, tree_method="hist", random_state=0, verbosity=0)
    return HistGradientBoostingRegressor(max_iter=nt, max_depth=3, learning_rate=0.05, random_state=0)


def transform(Str, Ste):
    """asinh with a training scale, then z-score with training mean/sd (per column)."""
    s = np.median(np.abs(Str), axis=0)
    s = np.where(s > 0, s, np.abs(Str).mean(0) + 1e-12)
    a, b = np.arcsinh(Str / s), np.arcsinh(Ste / s)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (a - mu) / sd, (b - mu) / sd


def zclin(Ctr, Cte):
    mu, sd = Ctr.mean(0), Ctr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Ctr - mu) / sd, (Cte - mu) / sd


def fit_eval(alg, kind, Xtr, ytr, Xte, yte, big, shap=False):
    m = make_model(alg, kind, big)
    m.fit(Xtr, ytr)
    if kind == "binary":
        s = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict_proba(Xte)[:, 1]
        if alg == "XGB" and HAS_XGB:
            s = m.predict_proba(Xte)[:, 1]
        m1 = p6._auc(yte, s)
        from sklearn.metrics import average_precision_score
        m2 = average_precision_score(yte, s) if len(np.unique(yte)) == 2 else np.nan
    else:
        s = m.predict(Xte)
        m1 = stats.spearmanr(s, yte)[0]
        m2 = 1 - ((yte - s) ** 2).sum() / max(((yte - yte.mean()) ** 2).sum(), 1e-12)
    contrib = None
    if shap and alg == "XGB" and HAS_XGB:
        import xgboost as xgb
        contrib = m.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]
    return float(m1), float(m2), contrib


def folds_for(y, kind, seed, k=10):
    rng = np.random.default_rng(seed)
    n = len(y)
    f = np.zeros(n, int)
    if kind == "binary":
        for v in (0, 1):
            idx = np.where(y == v)[0]
            idx = idx[rng.permutation(len(idx))]
            f[idx] = np.arange(len(idx)) % k
    else:
        idx = rng.permutation(n)
        f[idx] = np.arange(n) % k
    return f


def subsample(y, kind, cap, seed):
    n = len(y)
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if kind == "binary":
        pick = np.concatenate([rng.choice(np.where(y == v)[0], max(10, int(round(cap * (y == v).mean()))), replace=False)
                               for v in (0, 1)])
    else:
        pick = rng.choice(n, cap, replace=False)
    return np.sort(pick)


# ======================================================================================================== tasks
def ml_tasks(d):
    """Prediction tasks of a dataset, from its prepared outcome specs (survival -> fixed-horizon binary)."""
    out = []
    for sp in d["specs"]:
        rows, C = sp["rows"], sp["C"][:, 1:]
        if sp["kind"] == "survival":
            yrs = OS_YEARS if sp["name"].startswith("OS") else PFI_YEARS
            hz = 365.25 * yrs
            t, e = sp["y"][:, 0], sp["y"][:, 1]
            y = np.where((e == 1) & (t <= hz), 1.0, np.where(t > hz, 0.0, np.nan))
            ok = np.isfinite(y)
            name, kind = f"{sp['name']}_{yrs}y", "binary"
            rows, C, y = rows[ok], C[ok], y[ok]
        else:
            name, kind, y = sp["name"], sp["kind"], np.asarray(sp["y"], float)
        if kind == "binary" and min((y == 0).sum(), (y == 1).sum()) < 20:
            continue
        if kind == "continuous" and (len(y) < 40 or np.std(y) == 0):
            continue
        seed = zlib.crc32(f"{d['name']}|{name}".encode()) % (2 ** 31)
        out.append(dict(name=name, assoc=sp["name"], kind=kind, rows=rows, y=y, C=C, seed=seed))
    return out


_G = {}


def _pathway_scores(d, T, W):
    w = p6._weights_for(d, T, W)
    if w is None:
        return None, None, None
    S, ncon = p6._scores(d, T, w, _G["kegg"])
    good = (ncon >= _G["min_contrib"]) & np.isfinite(S).all(0) & (np.nan_to_num(S).std(0) > 0)
    return S, good, ncon


def _cv_block(X, y, kind, folds, big, shap, C=None, algs=ALGS):
    """10-fold CV for all algorithms on features X (pathways, transformed) and optional clinical C."""
    res, shp = {}, []
    for alg in algs:
        m1s, m2s = [], []
        for k in range(folds.max() + 1):
            tr, te = folds != k, folds == k
            if kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
                m1s.append(np.nan)
                m2s.append(np.nan)
                continue
            parts_tr, parts_te = [], []
            if X is not None:
                a, b = transform(X[tr], X[te])
                parts_tr.append(a)
                parts_te.append(b)
            if C is not None and C.shape[1]:
                a, b = zclin(C[tr], C[te])
                parts_tr.append(a)
                parts_te.append(b)
            Xtr, Xte = np.column_stack(parts_tr), np.column_stack(parts_te)
            try:
                v1, v2, ctb = fit_eval(alg, kind, Xtr, y[tr], Xte, y[te], big, shap and X is not None)
            except Exception:  # noqa: BLE001
                v1, v2, ctb = np.nan, np.nan, None
            m1s.append(v1)
            m2s.append(v2)
            if ctb is not None:
                shp.append(np.abs(ctb[:, : X.shape[1]]).mean(0))
                shp.append(np.array([stats.spearmanr(Xte[:, j], ctb[:, j])[0] if np.std(Xte[:, j]) > 0 else np.nan
                                     for j in range(X.shape[1])]))
        res[alg] = (m1s, m2s)
    return res, shp


def _safe(fn):
    def wrapped(args):
        try:
            return fn(args)
        except Exception as e:  # noqa: BLE001
            return f"ERROR {args}: {e!r}"
    wrapped.__name__ = fn.__name__
    return wrapped


def _job_A(args):
    """All pathways of one cohort x target model x weight: association + multi-pathway ML + SHAP."""
    di, T, W = args
    d = _G["datasets"][di]
    out_p = os.path.join(_G["dirA"], f"{d['name']}__{T}__{W}.pkl")
    if os.path.exists(out_p):
        return out_p
    S, good, ncon = _pathway_scores(d, T, W)
    if S is None:
        return None
    names = np.array(_G["kegg_names"])
    assoc = []
    for sp in d["specs"]:
        z, eff = p6._assoc(np.nan_to_num(S), sp)
        z[~good], eff[~good] = np.nan, np.nan
        p = 2 * stats.norm.sf(np.abs(z))
        fdr = np.full(len(p), np.nan)
        ok = np.isfinite(p)
        fdr[ok] = p5.bh(p[ok])
        assoc.append(pd.DataFrame(dict(outcome=sp["name"], kind=sp["kind"], n=len(sp["rows"]), pathway=names,
                                       n_contrib_genes=ncon, z=z,
                                       effect=eff, p=p, fdr=fdr)))
    A = pd.concat(assoc) if assoc else pd.DataFrame()
    Sg = S[:, good]
    gnames = names[good]
    if good.sum() < 3:
        res = dict(dataset=d["name"], T=T, W=W, assoc=A, ml=pd.DataFrame(), shap=pd.DataFrame(),
                   dim=dict(n_pathways=int(good.sum())))
        with open(out_p, "wb") as f:
            pickle.dump(res, f)
        return out_p
    Z = (Sg - Sg.mean(0)) / Sg.std(0)
    ev = np.linalg.svd(Z, compute_uv=False) ** 2
    cum = np.cumsum(ev) / ev.sum()
    cc = np.corrcoef(Z.T)
    dim = dict(n_pathways=int(good.sum()), pc1_share=float(cum[0]), n_pcs_80=int(np.searchsorted(cum, 0.8) + 1),
               median_abs_corr=float(np.median(np.abs(cc[np.triu_indices_from(cc, 1)]))))
    ml, shap_rows = [], []
    for t in d["ml_tasks"]:
        sub = subsample(t["y"], t["kind"], _G["capA"], t["seed"])
        rows, y, C = t["rows"][sub], t["y"][sub], t["C"][sub]
        folds = folds_for(y, t["kind"], t["seed"])
        X = Sg[rows]
        for model, Cm in (("all_pathways", None), ("all_pathways_plus_clinical", C)):
            res, shp = _cv_block(X, y, t["kind"], folds, True, True, Cm)
            for alg, (m1, m2) in res.items():
                ml.append(dict(task=t["name"], kind=t["kind"], n=len(y), model=model, algorithm=alg,
                               metric1=float(np.nanmean(m1)), metric2=float(np.nanmean(m2)), folds1=m1))
            if shp:
                imp = np.array(shp[0::2])
                dirn = np.nanmean(np.array(shp[1::2]), axis=0)
                mi = imp.mean(0)
                rk = [stats.spearmanr(imp[a], imp[b])[0] for a in range(len(imp)) for b in range(a + 1, len(imp))]
                top10 = np.zeros(imp.shape[1])
                for r_ in imp:
                    top10[np.argsort(-r_)[:10]] += 1
                order = np.argsort(-mi)
                for rank, j in enumerate(order):
                    shap_rows.append(dict(task=t["name"], model=model, pathway=gnames[j], rank=rank + 1,
                                          mean_abs_shap=float(mi[j]), direction=float(dirn[j]),
                                          top10_fold_frequency=float(top10[j] / len(imp)),
                                          fold_rank_stability=float(np.nanmean(rk))))
    res = dict(dataset=d["name"], T=T, W=W, assoc=A, ml=pd.DataFrame(ml), shap=pd.DataFrame(shap_rows), dim=dim)
    with open(out_p, "wb") as f:
        pickle.dump(res, f)
    return out_p


def _safe_A(args):
    return _safe(_job_A)(args)


def _job_C(di):
    """Clinical-only reference models of one cohort (do not depend on target model or weight)."""
    d = _G["datasets"][di]
    rows = []
    for t in d["ml_tasks"]:
        for capname, cap, big in (("A", _G["capA"], True), ("B", _G["capB"], False)):
            sub = subsample(t["y"], t["kind"], cap, t["seed"])
            y, C = t["y"][sub], t["C"][sub]
            if C.shape[1] == 0:
                continue
            folds = folds_for(y, t["kind"], t["seed"])
            res, _ = _cv_block(None, y, t["kind"], folds, big, False, C)
            for alg, (m1, m2) in res.items():
                rows.append(dict(dataset=d["name"], task=t["name"], kind=t["kind"], sample=capname, n=len(y),
                                 algorithm=alg, metric1=float(np.nanmean(m1)), metric2=float(np.nanmean(m2)), folds1=m1))
    return rows


def _safe_C(args):
    return _safe(_job_C)(args)


def _job_B(args):
    """Each pathway alone and with clinical data, all algorithms, for one cohort x T x W x task."""
    di, T, W, ti = args
    d = _G["datasets"][di]
    t = d["ml_tasks"][ti]
    out_p = os.path.join(_G["dirB"], f"{d['name']}__{T}__{W}__{t['name']}.tsv.gz")
    if os.path.exists(out_p):
        return out_p
    S, good, _ = _pathway_scores(d, T, W)
    if S is None:
        return None
    names = np.array(_G["kegg_names"])
    sub = subsample(t["y"], t["kind"], _G["capB"], t["seed"])
    rows, y, C = t["rows"][sub], t["y"][sub], t["C"][sub]
    folds = folds_for(y, t["kind"], t["seed"])
    out = []
    Sr = S[rows]
    for j in np.where(good)[0]:
        x = Sr[:, [j]]
        for model, Cm in (("pathway_alone", None), ("pathway_plus_clinical", C)):
            if model == "pathway_plus_clinical" and C.shape[1] == 0:
                continue
            res, _ = _cv_block(x, y, t["kind"], folds, False, False, Cm)
            for alg, (m1, m2) in res.items():
                out.append(dict(dataset=d["name"], target_model=T, weight=W, task=t["name"], kind=t["kind"],
                                n=len(y), pathway=names[j], model=model, algorithm=alg,
                                metric1=float(np.nanmean(m1)), metric2=float(np.nanmean(m2)),
                                folds1=json.dumps([None if not np.isfinite(v) else round(v, 5) for v in m1])))
    cols = ["dataset", "target_model", "weight", "task", "kind", "n", "pathway", "model", "algorithm", "metric1",
            "metric2", "folds1"]
    pd.DataFrame(out, columns=cols).to_csv(out_p, sep="\t", index=False, compression="gzip")
    return out_p


def _safe_B(args):
    return _safe(_job_B)(args)


# ======================================================================================================== phase 7
class Phase7(p6.Phase6):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.dirA = os.path.join(self.PRIV, "tierA")
        self.dirB = os.path.join(self.PRIV, "tierB")
        os.makedirs(self.dirA, exist_ok=True)
        os.makedirs(self.dirB, exist_ok=True)
        self.summary["version"] = VERSION

    def step(self, name, fn):
        self.log(f"===== PHASE 7 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    def prepare7(self):
        self.prepare()
        G = p6._G
        gs = self.gs
        kegg = np.where(gs.collection.values == "KEGG")[0]
        if not len(kegg):
            raise RuntimeError("no KEGG pathways among the gene groups")
        G["kegg"] = kegg
        G["kegg_names"] = list(gs.name.values[kegg])
        G["capA"] = int(self.cfg.get("ml_max_n", 2000))
        G["capB"] = int(self.cfg.get("ml_max_n_single", 800))
        G["dirA"], G["dirB"] = self.dirA, self.dirB
        G["ncon_cache"] = {}
        for d in self.D:
            for k in [k for k in list(d) if k.startswith(("mrna", "rppa"))]:
                d[k] = None
            d["ml_tasks"] = ml_tasks(d)
        _G.clear()
        _G.update(G)
        p6._G.update(G)
        Ts = [t for t in T_ORDER if t in G["T"] and t in self.cfg.get("phase7_targets", T_ORDER)]
        self.Ts = Ts
        self.Ws = [w for w in W_ORDER if w in self.cfg.get("phase7_weights", W_ORDER)]
        self.tsv(pd.DataFrame([dict(dataset=d["name"], context=d["context"], tissue=d["tissue"], n=len(d["X"]),
                                    association_outcomes=",".join(s["name"] for s in d["specs"]),
                                    ml_tasks=",".join(f"{t['name']}({t['kind']}, n={len(t['y'])}, clinical={t['C'].shape[1]})"
                                                      for t in d["ml_tasks"])) for d in self.D]), "C0_cohorts_and_tasks.tsv")
        self.log(f"phase 7: {len(self.D)} cohorts, {len(kegg)} KEGG pathways, {len(Ts)} target models x {len(self.Ws)} "
                 f"weights; XGBoost {'available' if HAS_XGB else 'NOT available: gradient boosting = sklearn HistGB, no SHAP'}")

    def _pool(self, fn, jobs, label, budget_h=None):
        """Bounded submission so that the time budget really stops new work; finished jobs are skipped by their files."""
        nw = int(self.cfg.get("workers", max(1, (os.cpu_count() or 2) - 4)))
        t0 = time.time()
        out = []
        self.log(f"{label}: {len(jobs)} jobs on {nw} processes" + (f", time budget {budget_h} h" if budget_h else ""))
        over = lambda: budget_h is not None and time.time() - t0 > budget_h * 3600  # noqa: E731
        try:
            with mp.get_context("fork").Pool(nw, maxtasksperchild=50) as pool:
                pending, it, stopped = [], iter(jobs), False
                while True:
                    while not stopped and len(pending) < 2 * nw:
                        if over():
                            stopped = True
                            break
                        j = next(it, None)
                        if j is None:
                            stopped = True
                            break
                        pending.append(pool.apply_async(fn, (j,)))
                    if not pending:
                        break
                    still = []
                    for r in pending:
                        if r.ready():
                            v = r.get()
                            out.append(v)
                            if isinstance(v, str) and v.startswith("ERROR"):
                                self.log(f"  {v[:300]}")
                            if len(out) % 100 == 0:
                                self.log(f"  {label} {len(out)}/{len(jobs)} ({(time.time() - t0) / 60:.0f} min)")
                        else:
                            still.append(r)
                    pending = still
                    if pending:
                        time.sleep(0.2)
        except Exception as e:  # noqa: BLE001
            self.log(f"  pool failed ({e}); continuing in this process")
            out = []
            for j in jobs:
                if over():
                    break
                out.append(fn(j))
        self.log(f"{label}: {len(out)} of {len(jobs)} jobs finished in {(time.time() - t0) / 60:.0f} min"
                 + (" (time budget reached; re-submit to continue)" if len(out) < len(jobs) else ""))
        return out

    def tierA(self):
        jobs = [(di, T, W) for T in self.Ts for W in self.Ws for di in range(len(self.D))]
        self._pool(_safe_A, jobs, "all-pathway analyses")
        cp = os.path.join(self.PRIV, "clinical_only.pkl")
        if os.path.exists(cp):
            self.CL = pd.read_pickle(cp)
            self.log(f"clinical-only models: loaded from the previous run ({len(self.CL)} rows)")
        else:
            rows = self._pool(_safe_C, list(range(len(self.D))), "clinical-only models")
            self.CL = pd.DataFrame([r for rr in rows if isinstance(rr, list) for r in rr])
            self.CL.to_pickle(cp)

    def tierB(self):
        jobs = [(di, T, W, ti) for T in self.Ts for W in self.Ws for di in range(len(self.D))
                for ti in range(len(self.D[di]["ml_tasks"]))]
        budget = float(self.cfg.get("single_pathway_hours", 14))
        self._pool(_safe_B, jobs, "single-pathway models", budget_h=budget)

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        As, Ms, Ss, Ds = [], [], [], []
        for f in sorted(glob.glob(os.path.join(self.dirA, "*.pkl"))):
            with open(f, "rb") as fh:
                r = pickle.load(fh)
            key = dict(dataset=r["dataset"], target_model=r["T"], weight=r["W"])
            if len(r["assoc"]):
                As.append(r["assoc"].assign(**key))
            if len(r["ml"]):
                Ms.append(r["ml"].assign(**key))
            if "pc1_share" not in r["dim"]:
                continue
            if len(r["shap"]):
                Ss.append(r["shap"].assign(**key))
            Ds.append(dict(key, **r["dim"]))
        ctx = {d["name"]: (d["context"], d["tissue"]) for d in self.D}
        A = pd.concat(As, ignore_index=True)
        A.insert(1, "context", A.dataset.map(lambda x: ctx.get(x, ("", ""))[0]))
        cols = ["dataset", "context", "outcome", "kind", "n", "target_model", "weight", "pathway", "n_contrib_genes", "z",
                "effect", "p", "fdr"]
        self.tsv(A[cols].round(6), "A1_association_all_pathways.tsv.gz")
        summ = A.groupby(["dataset", "context", "outcome", "kind", "target_model", "weight"]).apply(
            lambda d: pd.Series(dict(n_pathways=int(d.p.notna().sum()), n_fdr05=int((d.fdr < 0.05).sum()),
                                     pct_fdr05=100 * float((d.fdr < 0.05).sum()) / max(d.p.notna().sum(), 1),
                                     top_pathway=d.loc[d.p.idxmin(), "pathway"] if d.p.notna().any() else "",
                                     top_z=float(d.loc[d.p.idxmin(), "z"]) if d.p.notna().any() else np.nan,
                                     top_fdr=float(d.fdr.min())))).reset_index()
        self.tsv(summ, "A2_association_summary.tsv")
        self.A, self.A2 = A, summ
        self.tsv(pd.DataFrame(Ds), "D1_pathway_score_correlation_structure.tsv")
        # multi-pathway ML with gains over clinical-only
        M = pd.concat(Ms, ignore_index=True)
        CL = self.CL[self.CL["sample"] == "A"] if hasattr(self, "CL") and len(self.CL) else pd.DataFrame()
        rows = []
        for r in M.itertuples():
            g = dict(dataset=r.dataset, context=ctx.get(r.dataset, ("", ""))[0], tissue=ctx.get(r.dataset, ("", ""))[1],
                     task=r.task, kind=r.kind, n=r.n, target_model=r.target_model, weight=r.weight, model=r.model,
                     algorithm=r.algorithm, metric=("AUC" if r.kind == "binary" else "Spearman"), value=r.metric1,
                     metric2=("average precision" if r.kind == "binary" else "R2"), value2=r.metric2)
            if len(CL):
                c = CL[(CL.dataset == r.dataset) & (CL.task == r.task) & (CL.algorithm == r.algorithm)]
                if len(c):
                    dlt, pv = p6.nb_test(np.array(r.folds1, float) - np.array(c.folds1.iloc[0], float), 0.9 * r.n, 0.1 * r.n)
                    g.update(clinical_only=float(c.metric1.iloc[0]), gain_over_clinical=dlt, p_gain=pv)
            rows.append(g)
        M1 = pd.DataFrame(rows)
        if "p_gain" in M1:
            M1["fdr_gain"] = np.nan
            for mdl, ix in M1.groupby("model").groups.items():
                pv = M1.loc[ix, "p_gain"].values
                ok = np.isfinite(pv)
                f = np.full(len(pv), np.nan)
                f[ok] = p5.bh(pv[ok])
                M1.loc[ix, "fdr_gain"] = f
        self.tsv(M1, "M1_multi_pathway_models.tsv")
        if len(CL):
            self.tsv(self.CL.drop(columns=["folds1"]), "M0_clinical_only_models.tsv")
        self.M1 = M1
        # SHAP
        SH = pd.concat(Ss, ignore_index=True) if Ss else pd.DataFrame()
        if len(SH):
            self.tsv(SH[SH["rank"] <= 25], "SH1_shap_top_pathways.tsv.gz")
            st = SH.groupby(["dataset", "task", "model", "target_model", "weight"]).fold_rank_stability.first().reset_index()
            self.tsv(st, "SH2_shap_stability.tsv")
            self.SH = SH
        # single-pathway models
        fb = sorted(glob.glob(os.path.join(self.dirB, "*.tsv.gz")))
        parts, n_empty = [], 0
        for f in fb:
            try:
                x = pd.read_csv(f, sep="\t")
            except (pd.errors.EmptyDataError, EOFError, OSError):
                x = pd.DataFrame()
            if len(x):
                parts.append(x)
            else:
                n_empty += 1
        self.log(f"single-pathway files: {len(fb)}, with results {len(parts)}, empty {n_empty} "
                 "(cohort x combination without modellable pathways)")
        if parts:
            B = pd.concat(parts, ignore_index=True)
            CLB = self.CL[self.CL["sample"] == "B"] if len(self.CL) else pd.DataFrame()
            if len(CLB):
                cm = CLB.set_index(["dataset", "task", "algorithm"]).metric1
                B["clinical_only"] = [cm.get((a, b, c), np.nan) for a, b, c in zip(B.dataset, B.task, B.algorithm)]
                B["gain_over_clinical"] = B.metric1 - B.clinical_only
            wide = B.pivot_table(index=["dataset", "target_model", "weight", "task", "kind", "n", "pathway"],
                                 columns=["model", "algorithm"], values="metric1")
            wide.columns = [f"{a}|{b}" for a, b in wide.columns]
            wide = wide.reset_index()
            pa = [c for c in wide.columns if c.startswith("pathway_alone|")]
            pc = [c for c in wide.columns if c.startswith("pathway_plus_clinical|")]
            wide["best_alone"] = wide[pa].max(axis=1)
            if pc:
                wide["best_plus_clinical"] = wide[pc].max(axis=1)
            if len(CLB):
                bestc = CLB.groupby(["dataset", "task"]).metric1.max()
                wide["best_clinical_only"] = [bestc.get((a, b), np.nan) for a, b in zip(wide.dataset, wide.task)]
                if pc:
                    wide["best_gain_over_clinical"] = wide.best_plus_clinical - wide.best_clinical_only
            ass = self.A.set_index(["dataset", "target_model", "weight", "pathway", "outcome"])[["z", "fdr"]]
            task_to_out = {(d["name"], t["name"]): t["assoc"] for d in self.D for t in d["ml_tasks"]}
            keys = [(a, b, c, e, task_to_out.get((a, f), f)) for a, b, c, e, f in
                    zip(wide.dataset, wide.target_model, wide.weight, wide.pathway, wide.task)]
            zz = ass.reindex(keys)
            wide["assoc_z"], wide["assoc_fdr"] = zz.z.values, zz.fdr.values
            self.tsv(wide, "M2_single_pathway_models.tsv.gz")
            self.M2 = wide
            done = wide.groupby(["target_model", "weight"]).dataset.nunique().reset_index(name="cohorts_done")
            self.tsv(done, "M2_single_pathway_coverage.tsv")

    def compare_step(self):
        if not hasattr(self, "A2") or not hasattr(self, "M1"):
            raise RuntimeError("collect did not produce the association and model tables")
        self.comparisons()

    # ------------------------------------------------------------------------------------------------ comparisons
    def comparisons(self):
        A2, M1 = self.A2, self.M1
        rows = []
        for (T, W), a in A2.groupby(["target_model", "weight"]):
            r = dict(target_model=T, weight=W, n_cohort_outcomes=len(a), median_pct_pathways_fdr05=float(a.pct_fdr05.median()),
                     pct_cohort_outcomes_with_fdr_hit=float(100 * (a.n_fdr05 > 0).mean()))
            m = M1[(M1.target_model == T) & (M1.weight == W)]
            for mdl in ("all_pathways", "all_pathways_plus_clinical"):
                mm = m[m.model == mdl]
                if not len(mm):
                    continue
                best = mm.groupby(["dataset", "task"]).value.max()
                r[f"{mdl}_median_best_metric"] = float(best.median())
                if "gain_over_clinical" in mm:
                    bg = mm.loc[mm.groupby(["dataset", "task"]).value.idxmax()]
                    r[f"{mdl}_median_gain_over_clinical"] = float(bg.gain_over_clinical.median())
                    r[f"{mdl}_pct_tasks_sig_gain"] = float(100 * ((mm.groupby(["dataset", "task"]).apply(
                        lambda x: ((x.gain_over_clinical > 0) & (x.fdr_gain < 0.05)).any())).mean()))
            if hasattr(self, "M2") and "best_gain_over_clinical" in self.M2:
                b = self.M2[(self.M2.target_model == T) & (self.M2.weight == W)]
                if len(b):
                    top = b.groupby(["dataset", "task"]).best_gain_over_clinical.max()
                    r["single_pathway_median_top_gain_over_clinical"] = float(top.median())
                    r["single_pathway_median_top_alone_metric"] = float(b.groupby(["dataset", "task"]).best_alone.max().median())
            if hasattr(self, "SH"):
                s = self.SH[(self.SH.target_model == T) & (self.SH.weight == W) & (self.SH.model == "all_pathways")]
                if len(s):
                    r["shap_median_fold_stability"] = float(s.groupby(["dataset", "task"]).fold_rank_stability.first().median())
            rows.append(r)
        L1 = pd.DataFrame(rows)
        L1["T_order"] = L1.target_model.map({t: i for i, t in enumerate(T_ORDER)})
        L1["W_order"] = L1.weight.map({w: i for i, w in enumerate(W_ORDER)})
        L1 = L1.sort_values(["T_order", "W_order"]).drop(columns=["T_order", "W_order"])
        self.tsv(L1, "L1_target_model_x_weight_comparison.tsv")
        self.L1 = L1
        # per cohort: best combination and its values
        rows = []
        for (ds, task), m in M1[M1.model == "all_pathways_plus_clinical"].groupby(["dataset", "task"]):
            b = m.loc[m.value.idxmax()]
            a = M1[(M1.dataset == ds) & (M1.task == task) & (M1.model == "all_pathways")]
            rows.append(dict(dataset=ds, context=b.context, tissue=b.tissue, task=task, metric=b.metric, n=b.n,
                             clinical_only_best=float(self.CL[(self.CL.dataset == ds) & (self.CL.task == task) & (self.CL["sample"] == "A")].metric1.max())
                             if len(self.CL) else np.nan,
                             all_pathways_best=float(a.value.max()) if len(a) else np.nan,
                             all_pathways_plus_clinical_best=float(b.value), best_target_model=b.target_model,
                             best_weight=b.weight, best_algorithm=b.algorithm,
                             gain_over_clinical=float(b.get("gain_over_clinical", np.nan)),
                             fdr_gain=float(b.get("fdr_gain", np.nan))))
        self.tsv(pd.DataFrame(rows), "L2_cohort_comparison.tsv")
        alg = M1.groupby(["model", "algorithm", "metric"]).value.median().reset_index(name="median_metric")
        self.tsv(alg, "L3_algorithm_comparison.tsv")
        # agreement of pathway effects between cohorts of the same disease (each cohort analysed alone)
        A = self.A
        rows = []
        piv = A.pivot_table(index=["target_model", "weight", "pathway"], columns=["dataset", "outcome"], values="z")
        pairs = []
        ad = [c for c in piv.columns if c[0].startswith("AD-brain") and c[1] == "AD_vs_CTRL"]
        pairs += [(a, b) for i, a in enumerate(ad) for b in ad[i + 1:]]
        for d in self.D:
            if d["tissue"] == "serum" and d["context"] != "AD":
                for c in d["context"].split("+"):
                    a, b = (d["name"], "cancer_vs_noncancer"), (f"TCGA-{c}", "tumour_vs_normal")
                    if a in piv.columns and b in piv.columns:
                        pairs.append((a, b))
        a, b = ("serum-dementia-GSE120584", "AD_vs_NC"), ("AD-brain-ROSMAP_NS", "AD_vs_CTRL")
        if a in piv.columns and b in piv.columns:
            pairs.append((a, b))
        for (T, W), sub in piv.groupby(level=[0, 1]):
            for a, b in pairs:
                x = sub[[a, b]].dropna()
                if len(x) >= 20:
                    rows.append(dict(target_model=T, weight=W, cohort_a=f"{a[0]}:{a[1]}", cohort_b=f"{b[0]}:{b[1]}",
                                     n_pathways=len(x), spearman=stats.spearmanr(x[a], x[b])[0]))
        self.R1 = pd.DataFrame(rows)
        self.tsv(self.R1, "R1_cross_cohort_agreement.tsv")

    # ------------------------------------------------------------------------------------------------ figures and report
    def figures7(self):
        if not hasattr(self, "L1"):
            raise RuntimeError("no comparison table, figures skipped")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        L1 = self.L1
        for col, lab in (("all_pathways_plus_clinical_median_gain_over_clinical", "median gain over clinical-only"),
                         ("median_pct_pathways_fdr05", "median % KEGG pathways FDR<0.05"),
                         ("shap_median_fold_stability", "median SHAP fold stability")):
            if col not in L1:
                continue
            m = L1.pivot(index="target_model", columns="weight", values=col).reindex(index=self.Ts, columns=self.Ws)
            fig, ax = plt.subplots(figsize=(7.5, 3.2))
            im = ax.imshow(m.values.astype(float), cmap="viridis", aspect="auto")
            ax.set_xticks(range(m.shape[1]))
            ax.set_xticklabels(m.columns, rotation=30, fontsize=8)
            ax.set_yticks(range(m.shape[0]))
            ax.set_yticklabels(m.index, fontsize=8)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    v = m.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="w")
            fig.colorbar(im, ax=ax, label=lab)
            ax.set_title(lab, fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, f"F1_{col}.png"), dpi=150)
            plt.close(fig)
        p = os.path.join(self.T, "L2_cohort_comparison.tsv")
        if os.path.exists(p):
            L2 = pd.read_csv(p, sep="\t")
            L2 = L2.sort_values("gain_over_clinical")
            fig, ax = plt.subplots(figsize=(7, 0.16 * len(L2) + 1.5))
            col = ["C3" if (f < 0.05 and g > 0) else "0.6" for f, g in zip(L2.fdr_gain.fillna(1), L2.gain_over_clinical.fillna(0))]
            ax.barh(range(len(L2)), L2.gain_over_clinical.fillna(0), color=col)
            ax.set_yticks(range(len(L2)))
            ax.set_yticklabels([f"{a} | {b}" for a, b in zip(L2.dataset, L2.task)], fontsize=5)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_xlabel("all pathways + clinical minus clinical only (AUC or Spearman), best combination; red = FDR<0.05")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F2_gain_by_cohort_and_task.png"), dpi=150)
            plt.close(fig)
        if hasattr(self, "SH"):
            sel = self.SH[(self.SH.target_model == self.Ts[0]) & (self.SH.weight == "UNIFORM") &
                          (self.SH.model == "all_pathways_plus_clinical") & (self.SH["rank"] <= 10)]
            keys = list(dict.fromkeys(zip(sel.dataset, sel.task)))[:16]
            if keys:
                nc = 4
                nr = int(np.ceil(len(keys) / nc))
                fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.6 * nr))
                axes = np.atleast_1d(axes).ravel()
                for ax, (ds, tk) in zip(axes, keys):
                    s = sel[(sel.dataset == ds) & (sel.task == tk)].sort_values("rank")
                    ax.barh(range(len(s)), s.mean_abs_shap, color=["C3" if v > 0 else "C0" for v in s.direction.fillna(0)])
                    ax.set_yticks(range(len(s)))
                    ax.set_yticklabels([x[:32] for x in s.pathway], fontsize=5)
                    ax.invert_yaxis()
                    ax.set_title(f"{ds} | {tk}", fontsize=6)
                    ax.tick_params(axis="x", labelsize=5)
                for ax in axes[len(keys):]:
                    ax.axis("off")
                fig.suptitle(f"SHAP top 10 KEGG pathways ({self.Ts[0]}, UNIFORM; red = higher score raises prediction)",
                             fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(self.F, "F3_shap_top_pathways.png"), dpi=150)
                plt.close(fig)

    def report7(self):
        L = [f"# miRBurden phase 7 (v{VERSION})", "", "```", json.dumps(PLAN7, indent=1), "```", "", "## Steps", ""]
        L += [f"- {k}: {v}" for k, v in self.summary.get("steps", {}).items()]
        if hasattr(self, "L1"):
            L += ["", "## Target model x weight", "", "```", self.L1.round(3).to_string(index=False), "```"]
        p = os.path.join(self.T, "L2_cohort_comparison.tsv")
        if os.path.exists(p):
            L += ["", "## Cohorts and tasks (best combination of all pathways + clinical)", "", "```",
                  pd.read_csv(p, sep="\t").round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_phase7.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_phase7.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.load6()
        self.step("prepare", self.prepare7)
        if hasattr(self, "Ts"):
            self.step("all_pathway_analyses", self.tierA)
            self.step("single_pathway_models", self.tierB)
            self.step("collect", self.collect)
            self.step("comparisons", self.compare_step)
            self.step("figures", self.figures7)
        self.step("report", self.report7)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# ======================================================================================================== self-test
def selftest7(out, log):
    os.makedirs(out, exist_ok=True)
    res = {f"phase6_{k}": v for k, v in p6.selftest6(out, lambda *a: None).items()}
    rng = np.random.default_rng(7)
    n, p = 400, 30
    X = rng.lognormal(2, 1, (n, p))
    y = (np.log(X[:, 0]) + rng.normal(0, 1, n) > 2).astype(float)
    C = rng.normal(size=(n, 2))
    f = folds_for(y, "binary", 1)
    res["folds_stratified"] = bool(all(abs(y[f == k].mean() - y.mean()) < 0.06 for k in range(10)))
    r, shp = _cv_block(X, y, "binary", f, True, True, C)
    res["ml_learns_signal_all_algorithms"] = bool(all(np.nanmean(v[0]) > 0.65 for v in r.values()))
    if HAS_XGB:
        imp = np.array(shp[0::2]).mean(0)
        res["shap_finds_planted_feature"] = bool(np.argmax(imp) == 0)
        res["shap_direction_positive"] = bool(np.nanmean(np.array(shp[1::2]), axis=0)[0] > 0.5)
    yn = rng.permutation(y)
    rn, _ = _cv_block(X, yn, "binary", folds_for(yn, "binary", 2), True, False, None)
    res["ml_null_near_half"] = bool(all(abs(np.nanmean(v[0]) - 0.5) < 0.1 for v in rn.values()))
    yc = np.log(X[:, 1]) + rng.normal(0, 0.5, n)
    rc, _ = _cv_block(X, yc, "continuous", folds_for(yc, "continuous", 3), True, False, None)
    res["regression_learns_signal"] = bool(np.nanmean(rc["LR"][0]) > 0.5)
    a, b = transform(X[:300], X[300:])
    res["transform_train_standardised"] = bool(np.allclose(a.mean(0), 0, atol=1e-8) and np.allclose(a.std(0), 1, atol=1e-6))
    res["xgboost_available"] = HAS_XGB
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool) and k != "xgboost_available")
    with open(os.path.join(out, "selftest_phase7.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"phase-7 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
    b.add_argument("--single-pathway-hours", type=float, default=14.0)
    args = ap.parse_args()
    if args.cmd == "selftest":
        log = mb.Log(os.path.join(args.out, "selftest_phase7.log"))
        return 0 if selftest7(args.out, log)["passed"] else 2
    if args.cmd == "fetch":
        log = mb.Log()
        p6.fetch6(args.project, log)
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase7")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase7.log"))
    log(f"miRBurden phase 7 v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_phase7")
    for ov in ("config_phase2_overrides.json", "config_phase7_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    cfg["single_pathway_hours"] = args.single_pathway_hours
    with open(os.path.join(out_dir, "analysis_plan_phase7.json"), "w") as fh:
        json.dump(dict(PLAN7, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Phase7(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
