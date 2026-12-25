#!/usr/bin/env python
"""
miRBurden pan-disease study (v12): does the person-level miRNA pathway score that works in ROSMAP work in every disease
whose miRNA data we hold?  Runs in its own project folder; it never writes to the ROSMAP project.

Score (unchanged from the ROSMAP study):  S_iP = method( x_i , W_mP ),  W_mP = sum_{g in P} w_g T_mg
  every target database (all miRTarBase versions, DIANA-TarBase; identical files used once) x KEGG / GO BP / GO MF / GO CC /
  Recon3D / Human-GEM x six gene weights x five scoring methods (SUM, LOGSUM, ZSUM, ZIDF, PLAGE)
  gene weights are set per disease and never use an outcome:
    UNIFORM, CONSTRAINT (gnomAD LOEUF), CRISPR (dementia: CRISPRbrain neuron survival; cancer: DepMap lineage),
    EXPRESSION (mean mRNA of the disease tissue: TCGA tumours, ROSMAP RNA-seq), ENGAGEMENT (mRNA falls when the gene's
    miRNA input rises, label-free, in the disease tissue), PRIOR (curated gene lists naming the disease)

Datasets (each analysed on its own, never pooled): TCGA PanCanAtlas tumours and normals (every cancer type with >= 60
tumours), GSE211692 serum (13 cancers vs non-cancer and vs benign disease), GSE120584 serum (AD, MCI, DLB, VaD vs normal
cognition), GSE354056 serum (AD vs control), AD brain (ROSMAP NanoString and sequencing, GSE354056, GSE309036, GSE48552).

Blocks
  A  pre-specified configurations from ROSMAP, applied unchanged in every dataset and every outcome:
       ROSMAP primary (TarBase x KEGG x PRIOR x SUM, the prior of each dataset's own disease), the same with UNIFORM weights,
       and the ROSMAP reference (newest miRTarBase strong x KEGG x UNIFORM x SUM)
     -> clinical | single miRNAs | pathway scores | miRNAs + pathways, each with and without clinical covariates,
        15 learners on the primary outcome (5 on the others), grouped 10-fold CV (one person never in train and test),
        paired DeLong for every comparison and learner, 5 x 10 repeated CV with the corrected t test
  N  nulls for the primary outcome: 100 label permutations; 50 random gene groups matched to every KEGG pathway for size
     and miRNA-target degree (is it the pathway structure, or any gene grouping of the same miRNAs?)
  P  disease specificity of the PRIOR weight: own-disease prior vs every other disease's prior, per target database
  C  concordance of pathway effects between tissue and serum of the same disease vs different diseases
  S  full screen of every combination on one outcome per dataset (LR); best combination chosen on half of the people
     and evaluated on the other half (selection-free estimate), then examined with all learners
  M  random-effects meta-analysis of every gain over datasets, per disease family and overall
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
from mirburden9 import cohort_scores, cv_run, delong, summarise_cv  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "12.0.0"
SEED = 20261220
_R = m9._R
PRIMARY_ORDER = ("AD_vs_CTRL", "AD_vs_NC", "cancer_vs_noncancer", "tumour_vs_normal", "cancer_vs_benign", "late_stage",
                 "OS_5y", "PFI_3y")
SKIP_TASKS = {"age", "apoe4"}
DIAGNOSIS = re.compile(r"_vs_|tumour_vs|cancer_vs|pathAD")
PLAN12 = {
    "version": VERSION, "seed": SEED,
    "question": "does the person-level miRNA pathway score add to clinical data, and beat single miRNAs, in every disease?",
    "datasets": "TCGA PanCanAtlas (>= 60 tumours), GSE211692 serum cancers, GSE120584 serum dementias, GSE354056 serum, "
                "AD brain (ROSMAP NanoString / sequencing, GSE354056, GSE309036, GSE48552); each analysed on its own",
    "people": "grouped folds: TCGA patient (tumour and normal of one patient in one fold), donor in GEO, individualID in ROSMAP",
    "sample_cap": "outcomes with more people than the cap are subsampled by person, stratified by outcome, with a fixed seed",
    "fixed_configurations": "ROSMAP primary (TarBase x KEGG x PRIOR x SUM, own-disease prior), the same with UNIFORM, ROSMAP "
                            "reference (newest miRTarBase strong x KEGG x UNIFORM x SUM): no tuning in any dataset",
    "models": "clinical | miRNAs | pathways | miRNAs + pathways, +/- clinical; 15 learners (primary outcome), 5 (others)",
    "tests": "paired DeLong (binary) or person bootstrap (continuous) per learner; Wilcoxon over learners; 5 x 10 repeated "
             "LR CV with the Nadeau-Bengio corrected t; random-effects meta over datasets",
    "nulls": "100 label permutations; 50 random gene groups matched per pathway for size and target-degree decile",
    "prior_specificity": "own-disease PRIOR vs priors of every other disease (curated lists with Jaccard < 0.5 to the own list)",
    "concordance": "Spearman of per-pathway partial correlations between datasets of the same disease vs different diseases",
    "screen": "every combination, LR, one outcome per dataset (TCGA: late stage when available, because tumour vs normal "
              "saturates); best combination chosen on folds 1-5 and evaluated on folds 6-10 and vice versa",
    "covariates": "age and sex where recorded (ROSMAP: age at death, sex, PMI); missing values set to the median",
}


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m11, name, None) or getattr(m10, name, None) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-800:]}"


def family_of(name):
    if name.startswith("TCGA-"):
        return "cancer tissue (TCGA)"
    if name.startswith("serum-dementia"):
        return "dementia serum (GSE120584)"
    if name.startswith("serum-AD"):
        return "AD serum (GSE354056)"
    if name.startswith("serum-"):
        return "cancer serum (GSE211692)"
    if "ROSMAP" in name:
        return "AD brain (ROSMAP)"
    return "AD brain (GEO)"


def task_class(name):
    if name.startswith(("OS", "PFI")):
        return "prognosis"
    return "diagnosis" if DIAGNOSIS.search(name) else "progression"


def cap_rows(y, groups, kind, cap, seed):
    """Indices of a person-level subsample of at most ~cap samples, stratified by the outcome (binary)."""
    n = len(y)
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    g = pd.Series(np.asarray(groups).astype(str))
    frac = cap / n
    keep = set()
    if kind == "binary":
        lab = pd.Series(y).groupby(g.values).mean().round(6)
        for v in np.unique(lab.values):
            ug = lab.index[lab.values == v].values
            k = min(len(ug), max(1, int(round(frac * len(ug)))))
            keep |= set(rng.choice(ug, k, replace=False))
    else:
        ug = g.unique()
        keep = set(rng.choice(ug, max(1, int(round(frac * len(ug)))), replace=False))
    return np.where(g.isin(keep).values)[0]


def make_tasks(name, specs, groups, cap):
    out = []
    for sp in specs:
        tname, kind, rows, y, cov = sp
        if tname in SKIP_TASKS:
            continue
        rows = np.asarray(rows)
        y = np.asarray(y, float)
        if kind == "survival":
            yrs = p7.OS_YEARS if tname.startswith("OS") else p7.PFI_YEARS
            hz = 365.25 * yrs
            t, e = y[:, 0], y[:, 1]
            y = np.where((e == 1) & (t <= hz), 1.0, np.where(t > hz, 0.0, np.nan))
            tname, kind = f"{tname}_{yrs}y", "binary"
        C = cov.apply(pd.to_numeric, errors="coerce") if isinstance(cov, pd.DataFrame) else pd.DataFrame(np.asarray(cov, float))
        C = C.fillna(C.median()).fillna(0.0)
        C = C.loc[:, C.std() > 0] if len(C) else C
        ok = np.isfinite(y)
        rows, y, Cv = rows[ok], y[ok], C.values[ok].astype(float)
        if kind == "binary" and min((y == 0).sum(), (y == 1).sum()) < 20:
            continue
        if kind == "continuous" and (len(y) < 40 or np.std(y) == 0):
            continue
        seed = zlib.crc32(f"{name}|{tname}".encode()) % (2 ** 31)
        n_all = len(y)
        sub = cap_rows(y, groups[rows], kind, cap, seed)
        rows, y, Cv = rows[sub], y[sub], Cv[sub]
        out.append(dict(name=tname, kind=kind, seed=seed, tiers=[("base", rows, Cv if Cv.shape[1] else None, y)],
                        clin_names=list(map(str, C.columns)), n_before_cap=n_all, task_class=task_class(tname)))
    return out


def degree_bins(A, nb=10):
    deg = (A > 0).sum(0)
    b = np.zeros(len(deg), int)
    pos = deg > 0
    if pos.sum() >= nb:
        r = stats.rankdata(deg[pos]) / pos.sum()
        b[pos] = 1 + np.minimum((r * nb).astype(int), nb - 1)
    return b, {v: np.where(b == v)[0] for v in np.unique(b)}


def random_collection(Sc, bins, members, rng):
    """Every gene group replaced by a random group of the same size and the same target-degree deciles."""
    Sc = Sc.tocsr()
    idx = []
    for i in range(Sc.shape[0]):
        genes = Sc.indices[Sc.indptr[i]:Sc.indptr[i + 1]]
        pick = []
        for v, c in zip(*np.unique(bins[genes], return_counts=True)):
            pool = members[v]
            pick += list(rng.choice(pool, c, replace=c > len(pool)))
        idx.append(np.array(sorted(set(pick))))
    return p5.sets_matrix(idx, Sc.shape[1]).tocsr()


def _ctx(dname, extra=None):
    d = _R["D"][dname]
    G = _R["G"]
    w = dict(G["wctx"][d["context"]])
    if extra:
        w.update(extra)
    G["w"] = w
    G["w_eng"] = G["engctx"].get(d["context"], {})
    return d


def _task(d, name):
    return next((x for x in d["tasks"] if x["name"] == name), None)


def _auc_of(y, p):
    ok = np.isfinite(p)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return np.nan
    return delong(y[ok], p[ok])[0]


def _pooled(y, p, kind):
    ok = np.isfinite(p)
    if ok.sum() < 10:
        return np.nan
    return delong(y[ok], p[ok])[0] if kind == "binary" else stats.spearmanr(y[ok], p[ok])[0]


def _paired(y, pa, pb, kind, groups, seed, B=300):
    ok = np.isfinite(pa) & np.isfinite(pb)
    y, pa, pb, groups = y[ok], pa[ok], pb[ok], np.asarray(groups)[ok]
    if kind == "binary":
        d, se, p = delong(y, pa, pb)
        return d, se, p
    a, b = stats.spearmanr(y, pa)[0], stats.spearmanr(y, pb)[0]
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = pd.Series(np.arange(len(y))).groupby(groups).apply(list).to_dict()
    bs = []
    for _ in range(B):
        ix = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        bs.append(stats.spearmanr(y[ix], pa[ix])[0] - stats.spearmanr(y[ix], pb[ix])[0])
    se = float(np.nanstd(bs))
    d = a - b
    return d, se, float(2 * stats.norm.sf(abs(d) / se)) if se > 0 else np.nan


# ======================================================================================================== jobs
def _job_engage(c):
    fn = os.path.join(_R["dir"], "engage", re.sub(r"[^A-Za-z0-9_.+-]", "_", c) + ".pkl")
    if m9._done(fn):
        return "done"
    Xv, kidx, mrna, rows = _R["eng_src"][c]
    G = _R["G"]
    out = {}
    for T, A in G["A"].items():
        out[T] = p6.engagement_weights(Xv, kidx, A, mrna, G["GI"], rows)
    p8._save(fn, out)
    return "ok"


def _job_deep12(args):
    """miRNAs vs pathway scores vs both, +/- clinical, every learner, the same folds; all paired comparisons."""
    k, dname, task, mode = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "deep", f"{m10.fkey(cfg)}__{dname}__{task}.pkl")
    if m9._done(fn):
        return "done"
    d = _ctx(dname)
    t = _task(d, task)
    out = dict(rows=[], cmp=[], rep=[], status="ok")
    S, pn = cohort_scores(d, cfg) if t is not None else (None, None)
    if S is None:
        out["status"] = "no usable pathway scores" if t is not None else "no such outcome"
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    Mi = np.log2(d["blocks"][0]["Xv"][rows] + 1)
    Mi = Mi[:, Mi.std(0) > 0]
    full = m9.ALGS_BIN if kind == "binary" else m9.ALGS_CONT
    algs = list(full) if mode == "all" else [a for a in m9.CORE if a in full]
    hasc = C is not None and C.shape[1] > 0
    tag = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], dataset=dname, family=d["family"],
               context=d["context"], tissue=d["tissue"], task=task, task_class=t["task_class"], kind=kind,
               primary=task == d["primary"], n=len(y), n_cases=int((y == 1).sum()) if kind == "binary" else np.nan,
               n_before_cap=t["n_before_cap"], n_mirnas=Mi.shape[1], n_pathways=len(pn), has_clinical=hasc)
    runs = {}
    for lab, F in (("pathways", S[rows]), ("miRNAs", Mi), ("miRNAs + pathways", np.hstack([Mi, S[rows]]))):
        feats = (("clinical", "PW", "PW+clin") if lab == "pathways" else ("PW", "PW+clin")) if hasc else ("PW",)
        f, oof, thr, FR = cv_run(F, C if hasc else None, y, kind, g, t["seed"], algs, feats=feats)
        ren = {"PW": lab, "PW+clin": lab + " + clinical", "clinical": "clinical"}
        oof = {(a, ren[fs]): v for (a, fs), v in oof.items() if fs in ren}
        thr = {(a, ren[fs]): v for (a, fs), v in thr.items() if fs in ren}
        FR = FR.assign(features=FR.features.map(ren))
        out["rows"].append(summarise_cv(y, kind, oof, thr, FR, tag))
        runs.update(oof)
    pairs = [("pathways + clinical", "clinical"), ("pathways", "clinical"), ("miRNAs + clinical", "clinical"),
             ("pathways + clinical", "miRNAs + clinical"), ("pathways", "miRNAs"),
             ("miRNAs + pathways + clinical", "miRNAs + clinical"), ("miRNAs + pathways", "miRNAs")]
    for alg in algs:
        for a, b in pairs:
            if (alg, a) not in runs or (alg, b) not in runs:
                continue
            pa, pb = runs[(alg, a)], runs[(alg, b)]
            dd, se, pv = _paired(y, pa, pb, kind, g, t["seed"])
            out["cmp"].append(dict(tag, alg=alg, comparison=f"{a} vs {b}", value_a=_pooled(y, pa, kind),
                                   value_b=_pooled(y, pb, kind), difference=dd, se=se, p=pv))
    if task == d["primary"]:
        key = "auc" if kind == "binary" else "spearman"
        fs = "PW+clin" if hasc else "PW"
        for lab, (Fa, Fb) in (("pathways vs miRNAs", (S[rows], Mi)), ("pathways vs clinical", (S[rows], None))):
            if Fb is None and not hasc:
                continue
            da = []
            for rep in range(5):
                _, _, _, F1 = cv_run(Fa, C if hasc else None, y, kind, g, t["seed"] + 1000 * rep, ["LR_L2"], feats=(fs,))
                if Fb is None:
                    _, _, _, F2 = cv_run(None, C, y, kind, g, t["seed"] + 1000 * rep, ["LR_L2"], feats=("clinical",))
                else:
                    _, _, _, F2 = cv_run(Fb, C if hasc else None, y, kind, g, t["seed"] + 1000 * rep, ["LR_L2"], feats=(fs,))
                if len(F1) and len(F2):
                    da += list((F1.set_index("fold")[key] - F2.set_index("fold")[key]).dropna().values)
            if len(da) >= 10:
                gd, p = p6.nb_test(np.array(da), len(y) * 0.9, len(y) * 0.1)
                out["rep"].append(dict(tag, comparison=f"{lab} (LR, 5 x 10 folds, {'with' if hasc else 'without'} clinical)",
                                       mean_difference=gd, corrected_t_p=p, n_folds=len(da)))
    p8._save(fn, out)
    return "ok"


def _job_null12(args):
    """Label permutations and random gene groups matched for size and target degree, primary outcome, LR."""
    k, dname = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "null", f"{m10.fkey(cfg)}__{dname}.pkl")
    if m9._done(fn):
        return "done"
    d = _ctx(dname)
    t = _task(d, d["primary"])
    S, pn = cohort_scores(d, cfg) if t is not None else (None, None)
    res = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], dataset=dname, family=d["family"],
               task=d["primary"])
    if S is None:
        p8._save(fn, dict(res, status="no usable pathway scores"))
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    hasc = C is not None and C.shape[1] > 0
    fs = "PW+clin" if hasc else "PW"

    def stat(Sx, yy):
        _, o, _, _ = cv_run(Sx, C if hasc else None, yy, kind, g, t["seed"], ["LR_L2"], feats=(fs,))
        p = o.get(("LR_L2", fs))
        return np.nan if p is None else _pooled(yy, p, kind)
    obs = stat(S[rows], y)
    rng = np.random.default_rng(SEED + zlib.crc32(dname.encode()) % 1000)
    nl = [stat(S[rows], y[rng.permutation(len(y))]) for _ in range(int(_R.get("n_perm", 100)))]
    G = _R["G"]
    T, coll = cfg[0], cfg[1]
    bins, members = G["degbins"][T]
    nr, nu = [], []
    names = G["coll_names"][coll]
    for i in range(int(_R.get("n_rand", 50))):
        G["coll"]["__RAND__"] = random_collection(G["coll"][coll], bins, members, rng)
        G["coll_names"]["__RAND__"] = names
        Sr, pr = cohort_scores(d, (T, "__RAND__") + tuple(cfg[2:]))
        if Sr is not None:
            nr.append(stat(Sr[rows], y))
            nu.append(len(pr))
    G["coll"].pop("__RAND__", None)
    G["coll_names"].pop("__RAND__", None)
    nl, nr = np.array(nl, float), np.array(nr, float)
    res.update(status="ok", metric="auc" if kind == "binary" else "spearman", features=fs, n=len(y), observed=obs,
               usable_pathways=len(pn), null_label_mean=np.nanmean(nl), null_label_p95=np.nanpercentile(nl, 95),
               p_label=(1 + np.nansum(nl >= obs)) / (1 + np.isfinite(nl).sum()), n_label=int(np.isfinite(nl).sum()),
               null_random_groups_mean=np.nanmean(nr) if len(nr) else np.nan,
               null_random_groups_p95=np.nanpercentile(nr, 95) if len(nr) else np.nan,
               p_random_groups=(1 + np.nansum(nr >= obs)) / (1 + np.isfinite(nr).sum()) if len(nr) else np.nan,
               n_random_groups=int(np.isfinite(nr).sum()), random_groups_usable_median=float(np.median(nu)) if nu else np.nan,
               z_vs_random_groups=(obs - np.nanmean(nr)) / np.nanstd(nr) if len(nr) > 2 and np.nanstd(nr) > 0 else np.nan)
    p8._save(fn, res)
    return "ok"


def _job_prior12(args):
    """Own-disease PRIOR vs every other disease's prior (and UNIFORM), KEGG, primary outcome, LR."""
    dname, T, M = args
    fn = os.path.join(_R["dir"], "prior", re.sub(r"[^A-Za-z0-9_.-]", "_", f"{dname}__{T}__{M}") + ".pkl")
    if m9._done(fn):
        return "done"
    G = _R["G"]
    d0 = _R["D"][dname]
    own = G["prior_name"].get(d0["context"])
    rows_out = []
    if own is None:
        p8._save(fn, rows_out)
        return "none"
    ownv = G["priors"][own]
    owns = set(np.where(ownv > 0)[0])
    extra = {}
    for nm, v in G["priors"].items():
        s = set(np.where(v > 0)[0])
        jac = len(s & owns) / max(len(s | owns), 1)
        if nm == own or jac < 0.5:
            extra[f"PRIOR__{nm}"] = (v, jac)
    d = _ctx(dname, {a: b[0] for a, b in extra.items()})
    t = _task(d, d["primary"])
    if t is None:
        p8._save(fn, rows_out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    hasc = C is not None and C.shape[1] > 0
    A = G["A"][T][d["blocks"][0]["kidx"]]
    Ab = A > 0
    dens = dict(links_per_mirna=float(Ab.sum(1)[Ab.sum(1) > 0].mean()) if Ab.any() else np.nan,
                mirnas_per_targeted_gene=float(Ab.sum(0)[Ab.sum(0) > 0].mean()) if Ab.any() else np.nan,
                genes_targeted=int((Ab.sum(0) > 0).sum()), own_prior_genes=len(owns),
                own_prior_genes_targeted=int(Ab[:, list(owns)].any(0).sum()) if owns else 0)
    for W in ["UNIFORM"] + list(extra):
        S, pn = cohort_scores(d, (T, "KEGG", W, M))
        if S is None:
            continue
        feats = ("PW", "PW+clin") if hasc else ("PW",)
        _, oof, _, _ = cv_run(S[rows], C if hasc else None, y, kind, g, t["seed"], ["LR_L2"], feats=feats)
        Z = p8.zt(S)
        _, ev = p8.kfor(Z)
        r = dict(dataset=dname, family=d["family"], context=d["context"], task=d["primary"], T=T, method=M,
                 weight=W.replace("PRIOR__", ""), is_own=W == f"PRIOR__{own}", is_uniform=W == "UNIFORM",
                 jaccard_with_own=extra[W][1] if W in extra else np.nan, usable_pathways=len(pn), axis1_share=float(ev[0]),
                 effective_rank=float(np.exp(-(ev[ev > 0] * np.log(ev[ev > 0])).sum())),
                 auc_pathways=_pooled(y, oof.get(("LR_L2", "PW"), np.full(len(y), np.nan)), kind),
                 auc_pathways_clinical=_pooled(y, oof[("LR_L2", "PW+clin")], kind) if ("LR_L2", "PW+clin") in oof else np.nan,
                 n=len(y), **dens)
        rows_out.append(r)
    p8._save(fn, rows_out)
    return "ok"


def _job_assoc12(args):
    """Partial correlation of every pathway score with every outcome of a dataset (adjusted for its covariates)."""
    k, dname = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "assoc", f"{m10.fkey(cfg)}__{dname}.pkl")
    if m9._done(fn):
        return "done"
    d = _ctx(dname)
    S, pn = cohort_scores(d, cfg)
    out = []
    if S is not None:
        for t in d["tasks"]:
            _, rows, C, y = t["tiers"][0]
            X = np.column_stack([np.ones(len(rows))] + ([C] if C is not None and C.shape[1] else []))
            Q, _ = np.linalg.qr(X)
            Sm = p8.zt(S[rows])
            Sr = Sm - Q @ (Q.T @ Sm)
            yr = y - Q @ (Q.T @ y)
            den = np.sqrt((Sr ** 2).sum(0) * (yr ** 2).sum())
            r = np.where(den > 0, (Sr.T @ yr) / np.where(den > 0, den, 1), np.nan)
            z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(max(len(y) - X.shape[1] - 2, 1))
            out.append(dict(config=k, dataset=dname, family=d["family"], context=d["context"], task=t["name"],
                            task_class=t["task_class"], n=len(y), pathways=list(pn), r=r, z=z))
    p8._save(fn, out)
    return "ok"


def _job_screen12(args):
    """Every collection x weight x method for one dataset and one target database, screen outcome, LR."""
    dname, T = args
    fn = os.path.join(_R["dir"], "screen", re.sub(r"[^A-Za-z0-9_.-]", "_", f"{dname}__{T}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = _ctx(dname)
    t = _task(d, d["screen_task"])
    out = []
    if t is None:
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    hasc = C is not None and C.shape[1] > 0
    feats = ("PW", "PW+clin") if hasc else ("PW",)
    clin = np.nan
    if hasc:
        _, oc, _, _ = cv_run(None, C, y, kind, g, t["seed"], ["LR_L2"], feats=("clinical",))
        clin = _pooled(y, oc[("LR_L2", "clinical")], kind) if ("LR_L2", "clinical") in oc else np.nan
    for coll in _R["colls"]:
        for W in _R["Ws"]:
            for M in _R["methods"]:
                r = dict(dataset=dname, family=d["family"], context=d["context"], task=t["name"], kind=kind, n=len(y), T=T,
                         collection=coll, W=W, method=M, auc_clinical=clin)
                S, pn = cohort_scores(d, (T, coll, W, M))
                if S is None:
                    out.append(dict(r, usable_pathways=0))
                    continue
                f, oof, _, _ = cv_run(S[rows], C if hasc else None, y, kind, g, t["seed"], ["LR_L2"], feats=feats)
                Z = p8.zt(S)
                _, ev = p8.kfor(Z)
                r.update(usable_pathways=len(pn), axis1_share=float(ev[0]))
                for fs in feats:
                    p = oof.get(("LR_L2", fs))
                    if p is None:
                        continue
                    lab = "pathways" if fs == "PW" else "pathways_clinical"
                    r[f"score_{lab}"] = _pooled(y, p, kind)
                    for half, m_ in (("A", f < 5), ("B", f >= 5)):
                        pp = np.where(m_, p, np.nan)
                        r[f"score_{lab}_half{half}"] = _pooled(y, pp, kind)
                out.append(r)
    p8._save(fn, out)
    return "ok"


# ======================================================================================================== study
class Pan(m9.Rosmap):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs12")
        for s in ("engage", "deep", "null", "prior", "assoc", "screen"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION

    def step(self, name, fn):
        self.log(f"===== PAN-DISEASE STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    def pool(self, fname, jobs, label, budget_h=None):
        return self._pool(functools.partial(_run, fname), jobs, label, budget_h=budget_h)

    # ------------------------------------------------------------------------------------------------ load
    def load_raw(self):
        """Every dataset in the phase-6 format (name, context, tissue, X, P, specs, indiv, mrna)."""
        self.load8()
        raw = list(self.D)
        s = c3.serum_cohort(self.cfg, self.log)
        if s is not None:
            K = c3.to_keys(s["A"], self.canon)
            ex = c3.expressed_keys(K, "counts")
            X = (2 ** c3.logcpm(K)[ex] - 1).clip(lower=0)
            P = pd.DataFrame(index=X.index)
            raw.append(dict(name="serum-AD-GSE354056", context="AD", tissue="serum", X=X, P=P, indiv=np.asarray(s["donor"]),
                            specs=[("AD_vs_CTRL", "binary", np.arange(len(X)), np.asarray(s["y"], float), pd.DataFrame(index=X.index))],
                            mrna=None, rppa=None))
        return raw

    def load(self):
        log, cfg = self.log, self.cfg
        self.raw = self.load_raw()
        ga = {}
        if cfg.get("gene_annot") and os.path.exists(cfg["gene_annot"]):
            g = pd.read_csv(cfg["gene_annot"], sep="\t", dtype=str)
            ce = mb.find_col(g.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
            cs = mb.find_col(g.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
            if ce and cs:
                ga = dict(zip(g[ce].str.replace(r"\.\d+$", "", regex=True), g[cs].fillna("").str.upper()))
        self.summary["gem"] = m9.build_gem_gmts(cfg["project"], cfg["geneset_dir"], ga, log)
        self.gs = m9.load_collections(cfg["geneset_dir"], log)
        self.dedupe_targets()

    def dedupe_targets(self):
        import hashlib
        seen, rows, drop = {}, [], []
        for name, df in self.eng.src.items():
            if not re.match(r"^(mtb_.+_(strong|all)|tarbase_(all|high|low|neural)|consensus_mtb_tarbase)$", name) or not len(df):
                continue
            h = hashlib.sha1("\n".join(sorted(df.mkey.astype(str) + "\t" + df.gene.astype(str))).encode()).hexdigest()
            same = seen.get(h)
            rows.append(dict(target_database=name, links=len(df), mirnas=df.mkey.nunique(), genes=df.gene.nunique(),
                             identical_to=same or "", used=same is None))
            if same:
                drop.append(name)
            else:
                seen[h] = name
        for n in drop:
            self.eng.src.pop(n, None)
        if rows:
            self.tsv(pd.DataFrame(rows), "S0_target_databases.tsv")

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        log, cfg = self.log, self.cfg
        gs = self.gs
        GI = pd.Index(sorted(set().union(*map(set, gs.genes))))
        gpos = {g: i for i, g in enumerate(GI)}
        keys_all = sorted(set().union(*[set(x["X"].columns) for x in self.raw]))
        kpos = {k: i for i, k in enumerate(keys_all)}
        srcs = {k: v for k, v in self.eng.src.items()
                if re.match(r"^(mtb_.+_(strong|all)|tarbase_(all|high|low|neural)|consensus_mtb_tarbase)$", k) and len(v)}
        only = cfg.get("pan_targets")
        if only:
            srcs = {k: v for k, v in srcs.items() if k in only}
        A = {T: p6.target_matrix(s, self.canon, GI, keys_all) for T, s in srcs.items()}
        for T in list(A):
            if (A[T] > 0).sum() < 1000:
                del A[T]
        coll, coll_names = {}, {}
        for c in gs.collection.unique():
            g = gs[gs.collection == c]
            coll[c] = p5.sets_matrix([np.array(sorted(gpos[x] for x in s)) for s in g.genes], len(GI)).tocsr()
            coll_names[c] = list(g.name)
        # ---- gene weights per disease context (never from an outcome)
        contexts = sorted(set(x["context"] for x in self.raw))
        base = {"UNIFORM": np.ones(len(GI), np.float32)}
        lo = getattr(self.eng, "loeuf", None)
        if lo is None:
            lo = mb.load_loeuf(cfg.get("gnomad"), log)
        if lo is not None:
            base["CONSTRAINT"] = (1 - lo.rank(pct=True)).reindex(GI).fillna(0).values.astype(np.float32)
        crispr = {}
        try:
            Wcr, _, Wprim = p5.load_weights(cfg, lambda *a: None)
            crispr["AD"] = Wcr[Wprim]
        except Exception as e:  # noqa: BLE001
            log(f"CRISPRbrain weights not available: {e}")
        try:
            pan, lin = p6.depmap_lineage(cfg, log)
        except Exception as e:  # noqa: BLE001
            pan, lin = None, {}
            log(f"DepMap weights not available: {e}")
        expr = {}
        tc = {x["context"]: x for x in self.raw if x["name"].startswith("TCGA-") and x.get("mrna") is not None}
        eng_src = {}
        for c, x in tc.items():
            tum = ((x["P"].tumour == 1).values & x["mrna"].notna().all(axis=1).values)
            if tum.sum() >= 30:
                expr[c] = x["mrna"][tum].mean(axis=0).reindex(GI).fillna(0).clip(lower=0)
            if tum.sum() >= 60:
                Xk = x["X"][[k for k in x["X"].columns if k in kpos]]
                eng_src[c] = (Xk.values.astype(float), np.array([kpos[k] for k in Xk.columns]), x["mrna"], np.where(tum)[0])
        L = self._L
        if L is not None:
            expr["AD"] = L.mean(axis=0).reindex(GI).fillna(0).clip(lower=0)
            sq = next((x for x in getattr(self, "C", []) if x.get("short") == "ROSMAP_SEQ_all"), None)
            if sq is not None:
                ids = pd.Index(np.asarray(sq["indiv"]).astype(str))
                common = [i for i in ids if i in L.index]
                if len(common) >= 60:
                    Xs = sq["X"].iloc[[ids.get_loc(i) for i in common]]
                    Xs = Xs[[k for k in Xs.columns if k in kpos]]
                    eng_src["AD"] = (Xs.values.astype(float), np.array([kpos[k] for k in Xs.columns]), L.loc[common],
                                     np.arange(len(common)))
        plist = p6.prior_lists(cfg["geneset_dir"])

        def prior_vec(rxs):
            cnt = pd.Series(0.0, index=GI)
            for rx in rxs:
                for lib, nm, gg in plist:
                    if re.search(rx, nm, re.I):
                        cnt[cnt.index.isin(list(gg))] += 1
            return cnt.values.astype(np.float32) if (cnt > 0).sum() >= 20 else None
        priors, prior_name, seen = {}, {}, {}
        for c in contexts:
            v = prior_vec([p6.PRIOR_RX[x] for x in c.split("+") if x in p6.PRIOR_RX])
            if v is None:
                continue
            h = hash((v > 0).tobytes())
            nm = seen.get(h, c)
            seen.setdefault(h, c)
            priors.setdefault(nm, v)
            prior_name[c] = nm
        for nm, rx in m11.CONTROL_DISEASES.items():
            v = prior_vec([rx])
            if v is not None:
                h = hash((v > 0).tobytes())
                if h not in seen:
                    seen[h] = nm
                    priors[nm] = v
        wctx = {}
        for c in contexts:
            w = dict(base)
            parts = [crispr.get(x) if x == "AD" else (lin.get(x, pan) if pan is not None else None) for x in c.split("+")]
            parts = [p for p in parts if p is not None]
            if parts:
                v = pd.concat(parts, axis=1).mean(axis=1)
                w["CRISPR"] = (v / v.std()).reindex(GI).fillna(0).values.astype(np.float32)
            ep = [expr[x] for x in c.split("+") if x in expr]
            if ep:
                w["EXPRESSION"] = pd.concat(ep, axis=1).mean(axis=1).values.astype(np.float32)
            if c in prior_name:
                w["PRIOR"] = priors[prior_name[c]]
            wctx[c] = w
        G = dict(A=A, coll=coll, coll_names=coll_names, w=dict(base), w_eng={}, GI=GI, wctx=wctx, engctx={}, priors=priors,
                 prior_name=prior_name, degbins={T: degree_bins(a) for T, a in A.items()})
        self.G = G
        _R.clear()
        _R.update(G=G, dir=self.J, eng_src=eng_src, n_perm=int(cfg.get("n_perm12", 100)), n_rand=int(cfg.get("n_rand12", 50)))
        self.pool("_job_engage", sorted(eng_src), "engagement weights")
        eng = {}
        for c in eng_src:
            fn = os.path.join(self.J, "engage", re.sub(r"[^A-Za-z0-9_.+-]", "_", c) + ".pkl")
            if os.path.exists(fn):
                eng[c] = pd.read_pickle(fn)
        for c in contexts:
            parts = [eng[x] for x in c.split("+") if x in eng]
            if parts:
                G["engctx"][c] = {T: np.mean([p[T] for p in parts if T in p], axis=0).astype(np.float32)
                                  for T in A if any(T in p for p in parts)}
        _R.pop("eng_src", None)
        # ---- datasets in the ROSMAP-study format
        cap = int(cfg.get("pan_max_n", 1500))
        D = {}
        for x in self.raw:
            X = x["X"][[k for k in x["X"].columns if k in kpos]]
            if X.shape[1] < 20:
                continue
            idx = X.index.astype(str)
            if x["name"].startswith("TCGA-"):
                groups = np.asarray(idx.str[:12])
            elif x.get("indiv") is not None and len(x["indiv"]) == len(X):
                groups = np.asarray(x["indiv"]).astype(str)
            else:
                groups = np.asarray(idx)
            tasks = make_tasks(x["name"], x["specs"], groups, cap)
            if not tasks:
                continue
            names = [t["name"] for t in tasks]
            prim = next((p for p in PRIMARY_ORDER if p in names and _task(dict(tasks=tasks), p)["kind"] == "binary"), None)
            prim = prim or next((t["name"] for t in tasks if t["kind"] == "binary"), tasks[0]["name"])
            scr = prim
            if prim == "tumour_vs_normal" and "late_stage" in names:
                scr = "late_stage"
            D[x["name"]] = dict(name=x["name"], context=x["context"], tissue=x["tissue"], family=family_of(x["name"]),
                                n=len(X), P=x["P"], groups=groups, keys=list(X.columns), tasks=tasks, primary=prim, screen_task=scr,
                                blocks=[dict(rows=np.arange(len(X)), Xv=X.values.astype(np.float64),
                                             kidx=np.array([kpos[k] for k in X.columns]), keys=list(X.columns))])
        self.D = D
        self.raw = None
        self.Ts = list(A)
        self.colls = [c for c in m9.COLLS if c in coll]
        self.Ws = list(m9.WEIGHTS)
        tb = next((t for t in ("tarbase_all", "tarbase_high") if t in A), next((t for t in A if t.startswith("tarbase")), self.Ts[0]))
        ref = self.T_safe_ref() or self.Ts[0]
        fixed = [("ROSMAP primary", (tb, "KEGG", "PRIOR", "SUM")), ("ROSMAP primary, uniform weights", (tb, "KEGG", "UNIFORM", "SUM")),
                 ("ROSMAP reference", (ref, "KEGG", "UNIFORM", "SUM"))]
        for lab, k in (cfg.get("pan_extra_configs") or {}).items():
            fixed.append((lab, tuple(k)))
        self.fixed = [(lab, k) for lab, k in fixed if k[0] in A and k[1] in coll]
        _R.update(D=D, deep={m10.key(k): k for _, k in self.fixed}, colls=self.colls, Ws=self.Ws, methods=list(m9.METHODS))
        self.tsv(pd.DataFrame([dict(dataset=nm, family=d["family"], context=d["context"], tissue=d["tissue"], samples=d["n"],
                                    people=len(set(d["groups"])), mirna_keys=len(d["keys"]), primary_outcome=d["primary"],
                                    screen_outcome=d["screen_task"],
                                    outcomes="; ".join(f"{t['name']} ({t['kind']}, n={len(t['tiers'][0][3])}"
                                                       + (f" of {t['n_before_cap']}" if t["n_before_cap"] > len(t["tiers"][0][3]) else "")
                                                       + (f", cases={int((t['tiers'][0][3] == 1).sum())}" if t["kind"] == "binary" else "")
                                                       + ")" for t in d["tasks"]),
                                    clinical_covariates=", ".join(d["tasks"][0]["clin_names"]) or "none",
                                    prior_list=prior_name.get(d["context"], "none"),
                                    weights=", ".join(W for W in self.Ws if W in wctx[d["context"]] or (W == "ENGAGEMENT" and G["engctx"].get(d["context"]))))
                               for nm, d in D.items()]), "X0_datasets.tsv")
        self.tsv(pd.DataFrame([dict(label=lab, configuration=m10.key(k)) for lab, k in self.fixed]), "X0b_fixed_configurations.tsv")
        self.tsv(pd.DataFrame([dict(prior=nm, genes=int((v > 0).sum()), used_by=", ".join(c for c, n in prior_name.items() if n == nm) or "control")
                               for nm, v in priors.items()]), "X0c_prior_lists.tsv")
        log(f"prepared: {len(D)} datasets, {len(self.Ts)} target databases, {len(self.colls)} collections, {len(self.Ws)} weights, "
            f"{len(m9.METHODS)} methods; {len(priors)} distinct disease priors; engagement for {len(G['engctx'])} contexts")

    # ------------------------------------------------------------------------------------------------ analyses
    def _order(self):
        return sorted(self.D, key=lambda n: -self.D[n]["n"] * len(self.D[n]["keys"]))

    def fixed_models(self):
        jobs = []
        for _, k in self.fixed:
            for nm in self._order():
                jobs.append((m10.key(k), nm, self.D[nm]["primary"], "all"))
        for _, k in self.fixed:
            for nm in self._order():
                for t in self.D[nm]["tasks"]:
                    if t["name"] != self.D[nm]["primary"]:
                        jobs.append((m10.key(k), nm, t["name"], "core"))
        self.pool("_job_deep12", jobs, "fixed configurations, every dataset and outcome")

    def nulls(self):
        jobs = [(m10.key(k), nm) for _, k in self.fixed for nm in self._order()]
        self.pool("_job_null12", jobs, "permutation and random-gene-group nulls")
        self.pool("_job_assoc12", jobs, "pathway associations")

    def prior_specificity(self):
        jobs = [(nm, T, M) for nm in self._order() for T in self.Ts for M in self.cfg.get("pan_prior_methods", ["SUM", "ZSUM"])
                if self.G["prior_name"].get(self.D[nm]["context"])]
        self.pool("_job_prior12", jobs, "prior specificity")

    def screen(self):
        jobs = [(nm, T) for nm in self._order() for T in self.Ts]
        self.pool("_job_screen12", jobs, "screen of every combination", budget_h=float(self.cfg.get("pan_screen_budget_h", 20)))

    def winners(self):
        Sx = self._screen_table()
        if Sx is None:
            return
        best = self._selection(Sx)
        self.best = best
        jobs = []
        for _, r in best.iterrows():
            k = (r["T"], r.collection, r.W, r.method)
            _R["deep"][m10.key(k)] = k
            jobs.append((m10.key(k), r.dataset, self.D[r.dataset]["primary"], "all"))
        self.pool("_job_deep12", jobs, "screen-selected configuration per dataset")

    def _screen_table(self):
        rows = []
        for f in glob.glob(os.path.join(self.J, "screen", "*.pkl")):
            rows += pd.read_pickle(f)
        if not rows:
            return None
        return pd.DataFrame(rows)

    @staticmethod
    def _selection(Sx):
        out = []
        for nm, g in Sx.groupby("dataset"):
            col = "score_pathways_clinical" if g.get("score_pathways_clinical", pd.Series(dtype=float)).notna().any() else "score_pathways"
            g = g.dropna(subset=[col])
            if g.empty:
                continue
            a, b = col + "_halfA", col + "_halfB"
            if not (g[a].notna().any() and g[b].notna().any()):
                continue
            ia, ib = g[a].idxmax(), g[b].idxmax()
            r = g.loc[g[col].idxmax()].to_dict()
            r.update(selection_metric=col, best_score=g[col].max(), median_score=g[col].median(),
                     selected_on_A_scored_on_B=g.loc[ia, b], selected_on_B_scored_on_A=g.loc[ib, a],
                     selection_free_estimate=np.nanmean([g.loc[ia, b], g.loc[ib, a]]), n_combinations=len(g))
            out.append(r)
        return pd.DataFrame(out)

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        acc = dict(rows=[], cmp=[], rep=[])
        st = []
        for f in glob.glob(os.path.join(self.J, "deep", "*.pkl")):
            o = pd.read_pickle(f)
            for a in acc:
                acc[a] += o.get(a, [])
            if o.get("status") != "ok":
                st.append(dict(job=os.path.basename(f), status=o.get("status")))
        if st:
            self.tsv(pd.DataFrame(st), "X1b_jobs_without_scores.tsv")
        if acc["rows"]:
            R = pd.concat(acc["rows"], ignore_index=True)
            self.tsv(R, "X1_models_all_metrics.tsv.gz")
            P1 = R[(R.primary == True) & (R.alg == "LR_L2")].copy()  # noqa: E712
            if len(P1):
                nan = pd.Series(np.nan, index=P1.index)
                P1["metric"] = np.where(P1.kind == "binary", P1.get("pooled_auc", nan), P1.get("pooled_spearman", nan))
                W = P1.pivot_table(index=["config", "dataset", "family", "task", "n"], columns="features", values="metric").reset_index()
                self.tsv(W, "X2_primary_outcome_LR_wide.tsv")
        if acc["cmp"]:
            Cm = pd.DataFrame(acc["cmp"])
            Cm["fdr"] = p8.bh(Cm.p.values)
            self.tsv(Cm, "X3_paired_comparisons.tsv.gz")
            lab = {m10.key(k): l_ for l_, k in self.fixed}
            Cm["configuration"] = Cm.config.map(lab).fillna("screen-selected")
            # over learners
            w = []
            for (cf, ds, t, cp), g in Cm.groupby(["configuration", "dataset", "task", "comparison"]):
                dd = g.difference.dropna()
                if len(dd) >= 3:
                    w.append(dict(configuration=cf, dataset=ds, family=g.family.iloc[0], task=t, primary=bool(g.primary.iloc[0]),
                                  comparison=cp, n_learners=len(dd), learners_a_better=int((dd > 0).sum()),
                                  learners_a_significantly_better=int(((g.difference > 0) & (g.p < 0.05)).sum()),
                                  learners_b_significantly_better=int(((g.difference < 0) & (g.p < 0.05)).sum()),
                                  median_difference=dd.median(),
                                  wilcoxon_p=stats.wilcoxon(dd)[1] if len(dd) >= 5 and (dd != 0).any() else np.nan))
            if w:
                self.tsv(pd.DataFrame(w), "X4_comparisons_over_learners.tsv")
            # meta-analysis over datasets
            M = []
            for (cf, cp, alg), g in Cm[Cm.primary == True].groupby(["configuration", "comparison", "alg"]):  # noqa: E712
                if alg not in ("LR_L2", "Stacking", "XGBoost", "RF", "SVM_RBF"):
                    continue
                for fam, h in [("all datasets", g)] + list(g.groupby("family")):
                    h = h[np.isfinite(h.difference) & np.isfinite(h.se) & (h.se > 0) & (h.kind == "binary")]
                    if len(h) < 2:
                        if len(h) == 1:
                            r0 = h.iloc[0]
                            M.append(dict(configuration=cf, comparison=cp, alg=alg, family=fam, k=1, pooled_difference=r0.difference,
                                          ci_low=r0.difference - 1.96 * r0.se, ci_high=r0.difference + 1.96 * r0.se, p=r0.p,
                                          I2=np.nan, positive=int(r0.difference > 0), significant_positive=int(r0.difference > 0 and r0.p < 0.05),
                                          significant_negative=int(r0.difference < 0 and r0.p < 0.05), sign_test_p=np.nan))
                        continue
                    mu, z, tau2, I2, k = p8.random_effects(h.difference.values, h.se.values ** 2)
                    se = abs(mu / z) if z else np.nan
                    pos = int((h.difference > 0).sum())
                    M.append(dict(configuration=cf, comparison=cp, alg=alg, family=fam, k=k, pooled_difference=mu,
                                  ci_low=mu - 1.96 * se, ci_high=mu + 1.96 * se, p=2 * stats.norm.sf(abs(z)), I2=I2, tau2=tau2,
                                  positive=pos, significant_positive=int(((h.difference > 0) & (h.p < 0.05)).sum()),
                                  significant_negative=int(((h.difference < 0) & (h.p < 0.05)).sum()),
                                  sign_test_p=stats.binomtest(pos, len(h)).pvalue))
            if M:
                self.tsv(pd.DataFrame(M), "X5_meta_analysis_over_datasets.tsv")
        if acc["rep"]:
            Rp = pd.DataFrame(acc["rep"])
            Rp["fdr"] = p8.bh(Rp.corrected_t_p.values)
            self.tsv(Rp, "X6_repeated_cv_corrected_t.tsv")
        # nulls
        nl = [pd.read_pickle(f) for f in glob.glob(os.path.join(self.J, "null", "*.pkl"))]
        if nl:
            N = pd.DataFrame(nl)
            if "p_random_groups" in N:
                N["fdr_random_groups"] = p8.bh(N.p_random_groups.fillna(1).values)
                N["fdr_label"] = p8.bh(N.p_label.fillna(1).values)
            self.tsv(N, "X7_nulls.tsv")
        # prior specificity
        pr = []
        for f in glob.glob(os.path.join(self.J, "prior", "*.pkl")):
            pr += pd.read_pickle(f)
        if pr:
            Pr = pd.DataFrame(pr)
            self.tsv(Pr, "X8_prior_specificity_all.tsv.gz")
            s = []
            for (ds, T, M_), g in Pr.groupby(["dataset", "T", "method"]):
                for col in ("auc_pathways_clinical", "auc_pathways"):
                    if g[col].notna().sum() < 3:
                        continue
                    own = g[g.is_own][col]
                    uni = g[g.is_uniform][col]
                    oth = g[~g.is_own & ~g.is_uniform][col].dropna()
                    if own.empty or oth.empty:
                        continue
                    o = float(own.iloc[0])
                    s.append(dict(dataset=ds, family=g.family.iloc[0], T=T, method=M_, model=col.replace("auc_", ""),
                                  own_prior=o, uniform=float(uni.iloc[0]) if len(uni) else np.nan, gain_vs_uniform=o - float(uni.iloc[0]) if len(uni) else np.nan,
                                  other_priors_median=oth.median(), other_priors_max=oth.max(), n_other_priors=len(oth),
                                  own_percentile_among_priors=float((oth < o).mean() + 0.5 * (oth == o).mean()),
                                  own_rank=int((oth > o).sum()) + 1, links_per_mirna=g.links_per_mirna.iloc[0],
                                  mirnas_per_targeted_gene=g.mirnas_per_targeted_gene.iloc[0],
                                  own_prior_genes_targeted=g.own_prior_genes_targeted.iloc[0],
                                  axis1_share_uniform=float(g[g.is_uniform].axis1_share.iloc[0]) if g.is_uniform.any() else np.nan,
                                  axis1_share_own=float(g[g.is_own].axis1_share.iloc[0])))
            if s:
                Ps = pd.DataFrame(s)
                self.tsv(Ps, "X8b_prior_specificity_per_dataset.tsv")
                agg = []
                for keys, g in list(Ps.groupby(["model", "T", "method"])) + [(("all", "all", "all"), Ps)]:
                    ab = int((g.own_percentile_among_priors > 0.5).sum())
                    agg.append(dict(model=keys[0], T=keys[1], method=keys[2], datasets=len(g),
                                    mean_own_percentile=g.own_percentile_among_priors.mean(),
                                    own_above_median_of_other_priors=ab, binomial_p=stats.binomtest(ab, len(g), 0.5).pvalue if len(g) else np.nan,
                                    wilcoxon_p_percentile_vs_half=stats.wilcoxon(g.own_percentile_among_priors - 0.5)[1]
                                    if len(g) >= 5 and (g.own_percentile_among_priors != 0.5).any() else np.nan,
                                    median_gain_vs_uniform=g.gain_vs_uniform.median(),
                                    median_links_per_mirna=g.links_per_mirna.median()))
                self.tsv(pd.DataFrame(agg), "X8c_prior_specificity_summary.tsv")
                dd = []
                for (model, M_), g in Ps.groupby(["model", "method"]):
                    h = g.dropna(subset=["gain_vs_uniform", "links_per_mirna"])
                    if len(h) >= 8:
                        for x in ("links_per_mirna", "mirnas_per_targeted_gene", "axis1_share_uniform"):
                            r_, p_ = stats.spearmanr(h[x], h.gain_vs_uniform)
                            dd.append(dict(model=model, method=M_, database_property=x, spearman_with_gain=r_, p=p_, n=len(h)))
                if dd:
                    self.tsv(pd.DataFrame(dd), "X8d_prior_gain_vs_target_density.tsv")
        # concordance of pathway effects between datasets
        As = []
        for f in glob.glob(os.path.join(self.J, "assoc", "*.pkl")):
            As += pd.read_pickle(f)
        if As:
            rows = []
            prim = {nm: d["primary"] for nm, d in self.D.items()}
            for cf, grp in pd.DataFrame(As).groupby("config"):
                L_ = [r for r in grp.to_dict("records") if r["task"] == prim.get(r["dataset"]) and task_class(r["task"]) == "diagnosis"]
                for i in range(len(L_)):
                    for j in range(i + 1, len(L_)):
                        a, b = L_[i], L_[j]
                        com = sorted(set(a["pathways"]) & set(b["pathways"]))
                        if len(com) < 20:
                            continue
                        ia = pd.Index(a["pathways"]).get_indexer(com)
                        ib = pd.Index(b["pathways"]).get_indexer(com)
                        ca, cb = set(a["context"].split("+")), set(b["context"].split("+"))
                        rows.append(dict(config=cf, dataset_a=a["dataset"], dataset_b=b["dataset"], family_a=a["family"], family_b=b["family"],
                                         same_disease=bool(ca & cb), tissue_pair=f"{a['family']} | {b['family']}",
                                         pathways=len(com), spearman=stats.spearmanr(a["z"][ia], b["z"][ib])[0]))
            if rows:
                Cc = pd.DataFrame(rows)
                self.tsv(Cc, "X9_pathway_effect_concordance_pairs.tsv")
                sm = []
                for cf, g in Cc.groupby("config"):
                    s_, o_ = g[g.same_disease].spearman.dropna(), g[~g.same_disease].spearman.dropna()
                    if len(s_) and len(o_):
                        sm.append(dict(config=cf, same_disease_pairs=len(s_), same_disease_median_rho=s_.median(),
                                       different_disease_pairs=len(o_), different_disease_median_rho=o_.median(),
                                       mannwhitney_p=stats.mannwhitneyu(s_, o_, alternative="greater")[1],
                                       same_disease_mean_percentile_among_different=float(np.mean([(o_ < v).mean() for v in s_]))))
                if sm:
                    self.tsv(pd.DataFrame(sm), "X9b_concordance_same_vs_different_disease.tsv")
        # screen
        Sx = self._screen_table()
        if Sx is not None:
            self.tsv(Sx, "X10_screen_all_combinations.tsv.gz")
            best = self._selection(Sx)
            self.tsv(best, "X10b_screen_best_and_selection_free.tsv")
            col = "score_pathways_clinical"
            Sx["metric"] = Sx[col] if col in Sx else np.nan
            if "score_pathways" in Sx:
                Sx["metric"] = Sx.metric.fillna(Sx.score_pathways)
            Sx["rank_pct"] = Sx.groupby("dataset").metric.rank(pct=True)
            comp = []
            for c in ("T", "collection", "W", "method"):
                for (fam, lev), g in Sx.groupby(["family", c]):
                    comp.append(dict(component=c, level=lev, family=fam, median_score=g.metric.median(), mean_rank_pct=g.rank_pct.mean(), n=len(g)))
                for lev, g in Sx.groupby(c):
                    comp.append(dict(component=c, level=lev, family="all datasets", median_score=g.metric.median(), mean_rank_pct=g.rank_pct.mean(), n=len(g)))
            self.tsv(pd.DataFrame(comp), "X10c_screen_components.tsv")
            fx = []
            for lab, k in self.fixed:
                h = Sx[(Sx["T"] == k[0]) & (Sx.collection == k[1]) & (Sx.W == k[2]) & (Sx.method == k[3])]
                for _, r in h.iterrows():
                    fx.append(dict(configuration=lab, dataset=r.dataset, family=r.family, score=r.metric, percentile_among_all_combinations=r.rank_pct))
            if fx:
                self.tsv(pd.DataFrame(fx), "X10d_fixed_configuration_rank_in_screen.tsv")

    # ------------------------------------------------------------------------------------------------ figures
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        os.makedirs(self.F, exist_ok=True)
        p = os.path.join(self.T, "X3_paired_comparisons.tsv.gz")
        fams = ["AD brain (ROSMAP)", "AD brain (GEO)", "AD serum (GSE354056)", "dementia serum (GSE120584)", "cancer serum (GSE211692)",
                "cancer tissue (TCGA)"]
        if os.path.exists(p):
            Cm = pd.read_csv(p, sep="\t")
            for lab, k in self.fixed:
                key = m10.key(k)
                g = Cm[(Cm.config == key) & (Cm.primary == True) & (Cm.alg == "LR_L2") & (Cm.kind == "binary")]  # noqa: E712
                v = {}
                for cp in ("pathways + clinical vs clinical", "pathways + clinical vs miRNAs + clinical", "pathways vs miRNAs"):
                    v[cp] = g[g.comparison == cp].set_index("dataset")
                base = v["pathways vs miRNAs"]
                if base.empty:
                    continue
                order = sorted(base.index, key=lambda d_: (fams.index(base.loc[d_, "family"]) if base.loc[d_, "family"] in fams else 9, d_))
                fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.16 * len(order)))
                yy = np.arange(len(order))[::-1]
                ax.axvline(0.5, color="#DDDDDD", lw=0.8, zorder=0)
                for cp, nm, col, mk in (("pathways + clinical vs clinical", "clinical", "#999999", "s"),
                                        ("pathways vs miRNAs", "miRNAs", "#C27C0E", "o"),
                                        ("pathways vs miRNAs", "pathways", "#1F3F73", "D")):
                    h = v[cp].reindex(order)
                    x = h.value_b if nm in ("clinical", "miRNAs") else h.value_a
                    ax.plot(x.values, yy, mk, color=col, ms=3.5, ls="none", label={"clinical": "clinical (age, sex)",
                                                                                   "miRNAs": "single miRNAs", "pathways": "pathway scores"}[nm])
                h = v["pathways vs miRNAs"].reindex(order)
                for yv, (pv, a_, b_) in zip(yy, zip(h.p, h.value_a, h.value_b)):
                    if pv == pv and pv < 0.05:
                        ax.text(max(a_, b_) + 0.008, yv, "*" if a_ > b_ else "\u2020", va="center", fontsize=7)
                ax.set_yticks(yy)
                ax.set_yticklabels([o.replace("AD-brain-", "") for o in order], fontsize=6)
                ax.set_xlabel("AUC of the primary outcome (LR, 10-fold grouped CV)")
                ax.set_title(f"{lab}: {key.replace('|', ' x ')}", loc="left", fontsize=8)
                ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02 + 0.3 / len(order)), ncol=3)
                fig.savefig(os.path.join(self.F, f"P1_forest__{m10.fkey(k)}.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
                # learners heatmap
                h2 = Cm[(Cm.config == key) & (Cm.primary == True) & (Cm.comparison.isin(["pathways + clinical vs miRNAs + clinical", "pathways vs miRNAs"]))]  # noqa: E712
                if len(h2):
                    pref = "pathways + clinical vs miRNAs + clinical" if (h2.comparison == "pathways + clinical vs miRNAs + clinical").any() else "pathways vs miRNAs"
                    H = h2[h2.comparison == pref].pivot_table(index="dataset", columns="alg", values="difference")
                    H = H.reindex([o for o in order if o in H.index])
                    if len(H):
                        fig, ax = plt.subplots(figsize=(7.2, 1.2 + 0.16 * len(H)))
                        lim = np.nanmax(np.abs(H.values)) if np.isfinite(H.values).any() else 0.1
                        im = ax.imshow(H.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
                        ax.set_yticks(range(len(H)))
                        ax.set_yticklabels([o.replace("AD-brain-", "") for o in H.index], fontsize=6)
                        ax.set_xticks(range(H.shape[1]))
                        ax.set_xticklabels(H.columns, rotation=60, ha="right", fontsize=6)
                        cb = fig.colorbar(im, ax=ax, fraction=0.03)
                        cb.set_label("AUC difference, pathway scores minus single miRNAs (0 = equal)")
                        ax.set_title(f"{lab}: every learner", loc="left", fontsize=8)
                        fig.savefig(os.path.join(self.F, f"P2_learners__{m10.fkey(k)}.png"), dpi=300, bbox_inches="tight")
                        plt.close(fig)
        p = os.path.join(self.T, "X5_meta_analysis_over_datasets.tsv")
        if os.path.exists(p):
            M = pd.read_csv(p, sep="\t")
            M = M[M.alg == "LR_L2"]
            cps = ["pathways + clinical vs clinical", "pathways + clinical vs miRNAs + clinical", "pathways vs miRNAs"]
            confs = [lab for lab, _ in self.fixed]
            fig, axs = plt.subplots(1, 3, figsize=(7.2, 0.8 + 0.22 * len(fams) * len(confs) / 2), sharey=True)
            for ax, cp in zip(axs, cps):
                g = M[M.comparison == cp]
                yl, yy = [], 0
                for fam in ["all datasets"] + fams:
                    for j, cf in enumerate(confs):
                        h = g[(g.family == fam) & (g.configuration == cf)]
                        if len(h):
                            r = h.iloc[0]
                            col = ["#1F3F73", "#5B8DB8", "#C27C0E", "#7A7A7A"][j % 4]
                            ax.errorbar(r.pooled_difference, -yy, xerr=[[r.pooled_difference - r.ci_low], [r.ci_high - r.pooled_difference]],
                                        fmt="D" if fam == "all datasets" else "o", color=col, ms=3, lw=0.8, label=cf if fam == "all datasets" else None)
                        yy += 1
                    yl.append((-(yy - len(confs) / 2 - 0.5), f"{fam}"))
                    yy += 0.5
                ax.axvline(0, color="#999999", lw=0.8)
                ax.set_title(cp.replace(" vs ", "\nvs "), loc="left", fontsize=7)
                ax.set_xlabel("pooled AUC difference (95% CI)")
                ax.set_yticks([a for a, _ in yl])
                ax.set_yticklabels([b for _, b in yl], fontsize=6)
            h_, l_ = axs[0].get_legend_handles_labels()
            fig.legend(h_, l_, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6)
            fig.savefig(os.path.join(self.F, "P3_meta_analysis.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        p = os.path.join(self.T, "X8b_prior_specificity_per_dataset.tsv")
        if os.path.exists(p):
            Ps = pd.read_csv(p, sep="\t")
            Ps = Ps[(Ps.model == "pathways_clinical") | ~(Ps.model == "pathways_clinical").any()]
            Ps = Ps[Ps.method == Ps.method.iloc[0]] if len(Ps) else Ps
            if len(Ps):
                Ts = sorted(Ps["T"].unique())
                fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.32 * len(Ts)))
                rng = np.random.default_rng(0)
                for i, T in enumerate(Ts):
                    g = Ps[Ps["T"] == T]
                    ax.scatter(g.own_percentile_among_priors, i + rng.uniform(-0.15, 0.15, len(g)), s=9, color="#1F3F73", alpha=0.7)
                    ax.plot([g.own_percentile_among_priors.median()] * 2, [i - 0.3, i + 0.3], color="#B2182B", lw=1.5)
                ax.axvline(0.5, color="#999999", lw=0.8)
                ax.set_yticks(range(len(Ts)))
                ax.set_yticklabels(Ts)
                ax.set_xlabel("own-disease prior: percentile of its AUC among all other diseases' priors (0.5 = no specificity)")
                ax.set_title("Is the disease's own gene list better than other diseases' lists? (each dot a dataset, bar = median)", loc="left", fontsize=7)
                fig.savefig(os.path.join(self.F, "P4_prior_specificity.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "X9_pathway_effect_concordance_pairs.tsv")
        if os.path.exists(p):
            Cc = pd.read_csv(p, sep="\t")
            confs = list(Cc.config.unique())
            fig, ax = plt.subplots(figsize=(5.0, 0.9 + 0.45 * len(confs)))
            rng = np.random.default_rng(1)
            for i, cf in enumerate(confs):
                g = Cc[Cc.config == cf]
                for same, col, off in ((False, "#BBBBBB", -0.15), (True, "#B2182B", 0.15)):
                    h = g[g.same_disease == same].spearman
                    ax.scatter(h, i + off + rng.uniform(-0.07, 0.07, len(h)), s=6 if not same else 12, color=col,
                               label=("same disease" if same else "different diseases") if i == 0 else None)
            ax.axvline(0, color="#999999", lw=0.8)
            ax.set_yticks(range(len(confs)))
            ax.set_yticklabels([c.replace("|", " x ") for c in confs], fontsize=6)
            ax.set_xlabel("Spearman of per-pathway disease effects between two datasets")
            ax.legend(frameon=False, loc="lower right", fontsize=6)
            fig.savefig(os.path.join(self.F, "P5_concordance.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        p = os.path.join(self.T, "X10c_screen_components.tsv")
        if os.path.exists(p):
            Cp = pd.read_csv(p, sep="\t")
            Cp = Cp[Cp.family == "all datasets"]
            comps = ["T", "collection", "W", "method"]
            fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.8))
            for ax, c in zip(axs, comps):
                g = Cp[Cp.component == c].sort_values("mean_rank_pct")
                ax.barh(range(len(g)), g.mean_rank_pct - 0.5, left=0.5, color="#1F3F73")
                ax.axvline(0.5, color="#999999", lw=0.8)
                ax.set_yticks(range(len(g)))
                ax.set_yticklabels(g.level, fontsize=6)
                ax.set_title({"T": "target database", "collection": "gene groups", "W": "gene weight", "method": "scoring"}[c], loc="left", fontsize=7)
                ax.set_xlabel("mean percentile in each dataset", fontsize=6)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "P6_screen_components.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)

    # ------------------------------------------------------------------------------------------------ report
    def report(self):
        L = [f"# miRBurden pan-disease study (v{VERSION})", "", "```", json.dumps(PLAN12, indent=1), "```"]
        for nm in ("X0_datasets.tsv", "X0b_fixed_configurations.tsv", "X5_meta_analysis_over_datasets.tsv", "X7_nulls.tsv",
                   "X8c_prior_specificity_summary.tsv", "X8d_prior_gain_vs_target_density.tsv", "X9b_concordance_same_vs_different_disease.tsv",
                   "X10b_screen_best_and_selection_free.tsv", "X10d_fixed_configuration_rank_in_screen.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                L += ["", f"## {nm}", "", "```", pd.read_csv(p, sep="\t").head(120).round(4).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_pan_disease.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_pan_disease.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        t0 = time.time()
        for name, fn in (("load", self.load), ("prepare", self.prepare), ("fixed_models", self.fixed_models), ("nulls", self.nulls),
                         ("prior_specificity", self.prior_specificity), ("screen", self.screen), ("winners", self.winners),
                         ("collect", self.collect), ("figures", self.figures), ("report", self.report)):
            self.step(name, fn)
            if name in ("load", "prepare") and str(self.summary["steps"].get(name, "")).startswith("FAILED"):
                break
        self.log(f"pan-disease study finished in {(time.time() - t0) / 3600:.1f} h: {self.summary.get('steps')}")
        with open(os.path.join(self.out, "summary_pan_disease.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)
        return 0 if not any(str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values()) else 1


# ======================================================================================================== self-test
def toy_raw(rng, nk=60):
    """Two diseases: an AD-like brain cohort and a TCGA-like cancer with tumours, normals, mRNA and survival."""
    mk = [f"hsa-miR-{100 + i}-5p" for i in range(nk)]
    keys = [c3.stems_of(x)[0] for x in mk]
    out = []
    n = 240
    g = rng.normal(size=n)
    X = pd.DataFrame(np.exp(2 + 0.5 * (0.8 * g[:, None] + rng.normal(size=(n, nk)))), columns=keys, index=[f"B{i}" for i in range(n)])
    y = (rng.random(n) < 0.5).astype(float)
    X.iloc[:, 3] *= np.where(y == 1, 1.8, 1.0)
    P = pd.DataFrame(dict(age=rng.normal(80, 6, n), female=rng.integers(0, 2, n).astype(float)), index=X.index)
    out.append(dict(name="AD-brain-TOY", context="AD", tissue="brain", X=X, P=P, indiv=np.array([f"p{i // 2}" for i in range(n)]),
                    specs=[("AD_vs_CTRL", "binary", np.arange(n), y, P[["age", "female"]]),
                           ("age", "continuous", np.arange(n), P.age.values, P[["female"]])], mrna=None, rppa=None))
    pats = [f"TCGA-AA-{i:04d}" for i in range(200)]
    idx = [p + "-01" for p in pats] + [p + "-11" for p in pats[:60]]
    m = len(idx)
    tum = np.r_[np.ones(200), np.zeros(60)]
    Xc = pd.DataFrame(np.exp(2 + 0.5 * rng.normal(size=(m, nk))), columns=keys, index=idx)
    Xc.iloc[:, 5] *= np.where(tum == 1, 2.0, 1.0)
    Pc = pd.DataFrame(dict(age=rng.normal(60, 9, m), female=rng.integers(0, 2, m).astype(float), tumour=tum, normal=1 - tum,
                           stage=np.where(tum == 1, rng.integers(1, 5, m), np.nan)), index=idx)
    genes = [f"G{i}" for i in range(400)]
    mr = pd.DataFrame(rng.normal(5, 1, (m, len(genes))), index=idx, columns=genes)
    tt = rng.exponential(1500, m)
    ev = (rng.random(m) < 0.5).astype(float)
    sp = [("tumour_vs_normal", "binary", np.arange(m), tum, Pc[["age", "female"]]),
          ("late_stage", "binary", np.where(tum == 1)[0], np.where(Pc.stage.values[tum == 1] >= 3, 1.0, 0.0), Pc[["age", "female"]][tum == 1]),
          ("OS", "survival", np.where(tum == 1)[0], np.column_stack([tt, ev])[tum == 1], Pc[["age", "female"]][tum == 1])]
    out.append(dict(name="TCGA-BRCA", context="BRCA", tissue="tumour", X=Xc, P=Pc, specs=sp, mrna=mr, rppa=None))
    return out, mk, keys, genes


def selftest12(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(12)
    res = {}
    raw, mk, keys, genes = toy_raw(rng)
    x = raw[1]
    groups = np.asarray(x["X"].index.str[:12])
    tasks = make_tasks(x["name"], x["specs"], groups, 10 ** 6)
    names = [t["name"] for t in tasks]
    res["survival_to_binary"] = "OS_5y" in names and all(set(np.unique(t["tiers"][0][3])) <= {0.0, 1.0} for t in tasks if t["kind"] == "binary")
    t = _task(dict(tasks=tasks), "tumour_vs_normal")
    f = m9.gfolds(t["tiers"][0][3], "binary", groups[t["tiers"][0][1]], 1)
    res["tumour_and_normal_of_one_patient_in_one_fold"] = bool(pd.Series(f).groupby(groups[t["tiers"][0][1]]).nunique().max() == 1)
    sub = cap_rows(t["tiers"][0][3], groups[t["tiers"][0][1]], "binary", 100, 3)
    gs_ = groups[t["tiers"][0][1]][sub]
    full_g = pd.Series(groups[t["tiers"][0][1]]).value_counts()
    res["cap_keeps_whole_people"] = bool(all(pd.Series(gs_).value_counts()[k] == full_g[k] for k in set(gs_)) and 60 <= len(sub) <= 160)
    A = rng.random((50, 300)) * (rng.random((50, 300)) < 0.1)
    b, mem = degree_bins(A)
    Sc = p5.sets_matrix([np.sort(rng.choice(300, 25, replace=False)) for _ in range(30)], 300).tocsr()
    Rc = random_collection(Sc, b, mem, rng)
    deg = (A > 0).sum(0)
    res["random_groups_match_size_and_degree"] = bool(np.allclose(np.asarray(Sc.sum(1)).ravel(), np.asarray(Rc.sum(1)).ravel(), atol=2)
                                                      and abs(np.mean([deg[Sc.indices]]) - np.mean([deg[Rc.indices]])) < 1.0)
    # paired continuous comparison is calibrated under the null and detects a difference
    yy = rng.normal(size=300)
    gg = np.arange(300).astype(str)
    a1 = yy + rng.normal(0, 1, 300)
    a2 = yy + rng.normal(0, 1, 300)
    a3 = yy + rng.normal(0, 3, 300)
    res["bootstrap_paired_null"] = _paired(yy, a1, a2, "continuous", gg, 1, B=200)[2] > 0.01
    res["bootstrap_paired_effect"] = _paired(yy, a1, a3, "continuous", gg, 1, B=200)[2] < 0.01
    res["family_and_class"] = family_of("serum-breast_cancer") == "cancer serum (GSE211692)" and task_class("OS_5y") == "prognosis" \
        and task_class("cancer_vs_noncancer") == "diagnosis" and task_class("late_stage") == "progression"
    res = {k: bool(v) for k, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_pan.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"pan-disease self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        return 0 if selftest12(args.out, mb.Log(os.path.join(args.out, "selftest_pan.log")))["passed"] else 2
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_pan")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_pan.log"))
    log(f"miRBurden pan-disease study, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_pan")
    for ov in ("config_phase2_overrides.json", "config_pan_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_pan.json"), "w") as fh:
        json.dump(dict(PLAN12, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Pan(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
