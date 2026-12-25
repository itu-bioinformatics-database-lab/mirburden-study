#!/usr/bin/env python
"""miRBurden ROSMAP study, run 3 (v11): run 2 plus

  * every ROSMAP brain miRNA profile: the full NanoString set from Synapse (syn3387325) when it can be read and mapped,
    otherwise the processed NanoString file used so far; small RNA-seq as before
  * cohort integrity by the three ID checks (individualID, projid, clinical fingerprint) and per-miRNA platform agreement
  * why age and the pathway scores together predict so well: age-only / pathway / pathway + age models with paired
    DeLong tests, shared vs unique information, age x pathway interaction, pathway-level age effects in controls and in
    AD, and a miRNA-pathway "age clock" whose age gap is tested against AD, cognition and pathology
  * why the AD prior weight helps TarBase and not miRTarBase: every target database with uniform, AD-prior and
    other-disease-prior weights (same construction, other diseases), score collinearity, how much of each score comes from
    AD genes, and how densely each database targets AD genes
  * pathway scores against the miRNAs themselves: every learner, the same folds, paired DeLong tests per learner,
    Wilcoxon test over learners, repeated-CV corrected t test, and transfer between platforms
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
import traceback
import warnings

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
from mirburden9 import (ALGS_BIN, ALGS_CONT, binary_ok, cohort_scores, cv_run, delong, make_alg, predict,  # noqa: E402
                        restrict, summarise_cv)

warnings.filterwarnings("ignore")
VERSION = "11.0.0"
SEED = 20261219
_R = m9._R
CONTROL_DISEASES = {"Parkinson": r"parkinson", "schizophrenia": r"schizophreni", "bipolar": r"bipolar",
                    "multiple_sclerosis": r"multiple sclerosis", "ALS": r"amyotrophic", "type2_diabetes": r"type 2 diabetes|type ii diabetes",
                    "coronary": r"coronary", "rheumatoid_arthritis": r"rheumatoid", "asthma": r"asthma", "Crohn": r"crohn",
                    "lupus": r"lupus", "breast_cancer": r"breast", "prostate_cancer": r"prostat", "colorectal_cancer": r"colorectal|colon"}
PLAN11 = dict(m10.PLAN10, version=VERSION, **{
    "integrity": "three ID checks decide (individualID, projid, exact clinical fingerprint); per-miRNA cross-platform agreement",
    "nanostring": "full NanoString set from Synapse syn3387325 when it reads and maps to >= 550 people; else the processed file",
    "age": "LR / stacking / XGBoost, 10-fold grouped: age alone, sex + PMI, pathways, pathways + age, pathways + all clinical; paired "
           "DeLong; age vs out-of-fold pathway risk; age x pathway-risk interaction; partial r of every pathway with age in "
           "controls and in AD and the age x AD interaction; age clock (ridge, inner CV for the penalty) trained in controls, age "
           "gap = prediction minus its calibration on age, tested for AD, MCI, MMSE, Braak; the same clock from the miRNAs",
    "prior_mechanism": "KEGG x SUM for every target database with weights UNIFORM, PRIOR (Alzheimer lists) and PRIOR built the "
                       "same way from other diseases' lists; AUC, collinearity (axis-1 share, effective rank), share of each "
                       "score from AD genes, AD-gene targeting density",
    "mirna_vs_pathway": "same folds: miRNAs (log2 abundance), pathway scores, both, each with and without clinical; every learner; "
                        "paired DeLong per learner, Wilcoxon over learners, corrected t over 5 x 10 LR folds, platform transfer",
})


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m10, name, None) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-800:]}"


# ======================================================================================================== NanoString, full set
def _resolver(P, bios_tables):
    norm = m10._norm
    ind = {norm(i): i for i in P.individualID.astype(str)}
    pj = {norm(re.sub(r"\.0$", "", p)).lstrip("0"): i for p, i in zip(P.projid.astype(str), P.individualID.astype(str))} if "projid" in P else {}
    spec = {}
    for t in bios_tables:
        ci = next((c for c in t.columns if norm(c) in ("individualid", "individual")), None)
        cp = next((c for c in t.columns if norm(c) == "projid"), None)
        for c in t.columns:
            if c in (ci, cp) or not re.search(r"specimen|sample|id", c, re.I):
                continue
            for v, r in zip(t[c].astype(str), range(len(t))):
                who = None
                if ci:
                    who = ind.get(norm(t[ci].iloc[r]))
                if who is None and cp:
                    who = pj.get(norm(re.sub(r"\.0$", "", str(t[cp].iloc[r]))).lstrip("0"))
                if who:
                    spec.setdefault(norm(v), who)

    def resolve(s):
        n = norm(s)
        w = ind.get(n) or spec.get(n) or pj.get(n.lstrip("0"))
        if w:
            return w
        for d in re.findall(r"\d{5,}", str(s)):
            w = pj.get(d.lstrip("0"))
            if w:
                return w
        return None
    return resolve


def build_ns_full(project, cfg, log):
    """individuals x miRNAs file from the Synapse NanoString download, or None."""
    nd = os.path.join(project, "data", "rosmap_omics", "nanostring")
    files = [f for f in glob.glob(os.path.join(nd, "**", "*"), recursive=True)
             if re.search(r"\.(csv|tsv|txt|gct)(\.gz)?$", f, re.I) and os.path.getsize(f) > 0]
    if not files:
        log("  NanoString full set: no file in data/rosmap_omics/nanostring; the processed file is used")
        return None, []
    clin = pd.read_csv(cfg["clinical"], dtype=str, low_memory=False)
    clin.columns = [str(c).replace("\ufeff", "").strip() for c in clin.columns]
    bios = []
    for f in glob.glob(os.path.join(project, "data", "rosmap_omics", "biospecimen", "*")) + files:
        try:
            t = m9._read_any(f)
            if t.shape[1] >= 2 and t.shape[0] >= 20:
                bios.append(t.astype(str))
        except Exception:  # noqa: BLE001
            pass
    resolve = _resolver(clin, bios)
    diag, best = [], None
    for f in files:
        try:
            with open(f, "rb") as fh:
                head = fh.read(20)
            if head.startswith(b"#1.2"):
                t = pd.read_csv(f, sep="\t", skiprows=2, low_memory=False)
                t = t.set_index(t.columns[0]).drop(columns=[c for c in t.columns if str(c).lower() == "description"], errors="ignore")
            else:
                t = m9._read_any(f)
                t = t.set_index(t.columns[0])
        except Exception as e:  # noqa: BLE001
            diag.append(dict(file=os.path.basename(f), note=f"unreadable: {e}"))
            continue
        rm = np.mean([mb.looks_like_mirna(i) for i in t.index[:300]]) if len(t) else 0
        cm = np.mean([mb.looks_like_mirna(c) for c in t.columns[:300]]) if t.shape[1] else 0
        if cm > rm:
            t = t.T
        t = t.loc[[mb.looks_like_mirna(i) for i in t.index]]
        t = t.apply(pd.to_numeric, errors="coerce")
        t = t.loc[:, t.notna().mean() > 0.8]
        mp = {c: resolve(c) for c in t.columns}
        n = sum(v is not None for v in mp.values())
        diag.append(dict(file=os.path.basename(f), mirnas=t.shape[0], samples=t.shape[1], samples_mapped=n,
                         first_samples="; ".join(map(str, list(t.columns[:4])))))
        if t.shape[0] >= 100 and n >= 550 and (best is None or n > best[0]):
            best = (n, f, t, mp)
    if best is None:
        log("  NanoString full set: no file with >= 100 miRNAs and >= 550 mapped people; the processed file is used")
        return None, diag
    n, f, t, mp = best
    t = t[[c for c in t.columns if mp[c]]]
    t.columns = [mp[c] for c in t.columns]
    X = t.T.groupby(level=0).mean()
    out = os.path.join(nd, "ROSMAP_nanostring_full_individuals.csv")
    X.to_csv(out)
    log(f"  NanoString full set: {os.path.basename(f)} -> {X.shape[0]} people x {X.shape[1]} miRNAs ({out})")
    return out, diag


# ======================================================================================================== jobs
def _cv_preds(S, C, y, kind, g, seed, algs):
    f, oof, thr, FR = cv_run(S, C, y, kind, g, seed, algs)
    return oof


def _metric(y, p, kind):
    ok = np.isfinite(p)
    return delong(y[ok], p[ok])[0] if kind == "binary" else stats.spearmanr(y[ok], p[ok])[0]


def _job_age(args):
    """Age and the pathway scores: models, overlap, interaction, pathway-level age effects, miRNA-pathway age clock."""
    k, cname = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "age", f"{m10.fkey(cfg)}__{cname}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    out = dict(models=[], inter=[], path=[], path_sum=[], clock=[])
    S, pn = cohort_scores(d, cfg)
    if S is None or "age_death" not in d["base_names"]:
        p8._save(fn, out)
        return "none"
    tag = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname)
    ia = d["base_names"].index("age_death")
    tasks = {t["name"]: t for t in d["tasks"]}
    for task in ("AD_vs_CTRL", "pathAD_vs_pathCTRL", "mmse_lv"):
        t = tasks.get(task)
        if t is None:
            continue
        _, rows, C, y = t["tiers"][0]
        g = d["groups"][rows]
        age = C[:, [ia]]
        rest = np.delete(C, ia, axis=1)[:, : len(d["base_names"]) - 1]
        for alg in ("LR_L2", "Stacking", "XGBoost"):
            if t["kind"] != "binary" and alg not in ALGS_CONT:
                continue
            oa = _cv_preds(S[rows], age, y, t["kind"], g, t["seed"], [alg])
            orr = _cv_preds(S[rows], rest, y, t["kind"], g, t["seed"], [alg])
            oc = _cv_preds(S[rows], C[:, : len(d["base_names"])], y, t["kind"], g, t["seed"], [alg])
            P = {"age": oa.get((alg, "clinical")), "sex+PMI": orr.get((alg, "clinical")), "clinical (age, sex, PMI)": oc.get((alg, "clinical")),
                 "pathways": oa.get((alg, "PW")), "pathways + age": oa.get((alg, "PW+clin")), "pathways + sex + PMI": orr.get((alg, "PW+clin")),
                 "pathways + clinical": oc.get((alg, "PW+clin"))}
            P = {a: b for a, b in P.items() if b is not None}
            for a, p in P.items():
                out["models"].append(dict(tag, task=task, alg=alg, model=a, n=len(y), metric=_metric(y, p, t["kind"])))
            if t["kind"] == "binary":
                for a, b in (("pathways + age", "pathways"), ("pathways + age", "age"), ("pathways", "age"),
                             ("pathways + clinical", "pathways + age"), ("pathways + sex + PMI", "pathways")):
                    if a in P and b in P:
                        ok = np.isfinite(P[a]) & np.isfinite(P[b])
                        dd, se, pv = delong(y[ok], P[a][ok], P[b][ok])
                        out["models"].append(dict(tag, task=task, alg=alg, model=f"{a} vs {b}", n=int(ok.sum()), metric=dd, delong_p=pv))
            if alg == "LR_L2" and "pathways" in P:
                pw = P["pathways"]
                ok = np.isfinite(pw)
                a_ = age[:, 0]
                r_age = stats.spearmanr(a_[ok], pw[ok])[0]
                row = dict(tag, task=task, n=int(ok.sum()), spearman_age_vs_pathway_prediction=r_age)
                if t["kind"] == "binary":
                    row.update(age_mean_cases=float(a_[y == 1].mean()), age_mean_controls=float(a_[y == 0].mean()),
                               age_t_p=float(stats.ttest_ind(a_[y == 1], a_[y == 0], equal_var=False)[1]),
                               auc_age_alone_raw=float(delong(y, a_)[0]))
                    try:
                        import statsmodels.api as smx
                        lg = np.log(np.clip(pw, 1e-6, 1 - 1e-6) / (1 - np.clip(pw, 1e-6, 1 - 1e-6)))
                        za, zp = (a_ - a_.mean()) / a_.std(), (lg - lg[ok].mean()) / lg[ok].std()
                        X = np.column_stack([np.ones(ok.sum()), zp[ok], za[ok], zp[ok] * za[ok]])
                        fit = smx.Logit(y[ok], X).fit(disp=0)
                        row.update(or_pathway_per_sd=float(np.exp(fit.params[1])), or_age_per_sd=float(np.exp(fit.params[2])),
                                   or_interaction=float(np.exp(fit.params[3])), p_interaction=float(fit.pvalues[3]))
                        for lo, hi, lab in ((-np.inf, -0.43, "young"), (-0.43, 0.43, "middle"), (0.43, np.inf, "old")):
                            m = ok & (za > lo) & (za <= hi)
                            if binary_ok(y[m], 5):
                                row[f"auc_pathways_in_{lab}_third"] = float(delong(y[m], pw[m])[0])
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    row.update(spearman_age_vs_outcome=float(stats.spearmanr(a_, y)[0]))
                out["inter"].append(row)
    # pathway-level age effects in controls and in AD (raw scores and pathway-specific shifts)
    P = d["P"]
    dx = P.dx.astype(str).values if "dx" in P else np.array([""] * d["n"])
    age = pd.to_numeric(P.age_death, errors="coerce").values
    cov = d["base_cov"][:, [i for i, nm in enumerate(d["base_names"]) if nm != "age_death"]]
    Z = p8.zt(S)
    Rr = p8.dapply(Z, *p8.dfit(Z, p8.kfor(Z)[0]))[1]
    for ver, F in (("raw", Z), ("specific", Rr)):
        res = {}
        for grp in ("CTRL", "AD"):
            m = (dx == grp) & np.isfinite(age)
            if m.sum() < 30:
                continue
            Cm = np.column_stack([np.ones(m.sum()), cov[m]])
            rr = p8.corrcols(p8.resid(F[m], Cm), p8.resid(age[m][:, None], Cm))[:, 0]
            dfree = m.sum() - Cm.shape[1] - 1
            p = 2 * stats.t.sf(np.abs(rr * np.sqrt(dfree / np.clip(1 - rr ** 2, 1e-12, None))), dfree)
            res[grp] = (rr, p, p8.bh(p))
        m = np.isin(dx, ["CTRL", "AD"]) & np.isfinite(age)
        if m.sum() >= 60 and len(res) == 2:
            ad = (dx[m] == "AD").astype(float)
            a_ = (age[m] - age[m].mean()) / age[m].std()
            X = np.column_stack([np.ones(m.sum()), a_, ad, a_ * ad, cov[m]])
            B, *_ = np.linalg.lstsq(X, F[m], rcond=None)
            resid = F[m] - X @ B
            dfree = m.sum() - X.shape[1]
            s2 = (resid ** 2).sum(0) / dfree
            XtXi = np.linalg.pinv(X.T @ X)
            tt = B[3] / np.sqrt(s2 * XtXi[3, 3])
            pint = 2 * stats.t.sf(np.abs(tt), dfree)
            qint = p8.bh(pint)
            rc, pc, qc = res["CTRL"]
            ra, pa, qa = res["AD"]
            out["path_sum"].append(dict(tag, version=ver, n_pathways=len(pn), n_age_fdr05_controls=int((qc < 0.05).sum()),
                                        n_age_fdr05_AD=int((qa < 0.05).sum()), median_abs_r_age_controls=float(np.median(np.abs(rc))),
                                        median_abs_r_age_AD=float(np.median(np.abs(ra))),
                                        spearman_age_effects_controls_vs_AD=float(stats.spearmanr(rc, ra)[0]),
                                        n_age_x_AD_interaction_fdr05=int((qint < 0.05).sum())))
            for j, nm in enumerate(pn):
                out["path"].append(dict(tag, version=ver, pathway=nm, r_age_controls=rc[j], fdr_controls=qc[j], r_age_AD=ra[j],
                                        fdr_AD=qa[j], t_age_x_AD=tt[j], fdr_age_x_AD=qint[j]))
    # age clock trained in controls
    from sklearn.linear_model import RidgeCV
    ctrl = np.where((dx == "CTRL") & np.isfinite(age))[0]
    if len(ctrl) >= 60 and len(d["blocks"]) == 1:
        Lm = np.log2(d["blocks"][0]["Xv"] + 1)
        for feat, F in (("pathways", S), ("miRNAs", Lm)):
            pred = np.full(d["n"], np.nan)
            f = m9.gfolds(age[ctrl], "continuous", d["groups"][ctrl], SEED)
            for kk in range(10):
                tr, te = ctrl[f != kk], ctrl[f == kk]
                a, b = p7.transform(F[tr], F[te])
                mdl = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(a, age[tr])
                pred[te] = mdl.predict(b)
            a, b = p7.transform(F[ctrl], F)
            mdl = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(a, age[ctrl])
            others = np.setdiff1d(np.arange(d["n"]), ctrl)
            pred[others] = mdl.predict(b[others])
            ok = np.isfinite(pred) & np.isfinite(age)
            cal = np.polyfit(age[ctrl], pred[ctrl], 1)
            gap = pred - np.polyval(cal, age)
            row = dict(tag, features=feat, n_controls=len(ctrl), r_pred_age_controls=float(np.corrcoef(pred[ctrl], age[ctrl])[0, 1]),
                       mae_years_controls=float(np.abs(pred[ctrl] - age[ctrl]).mean()))
            for grp in ("AD", "MCI"):
                mg = (dx == grp) & ok
                if mg.sum() >= 20:
                    row[f"gap_{grp}_minus_CTRL"] = float(gap[mg].mean() - gap[ctrl].mean())
                    row[f"p_gap_{grp}"] = float(stats.ttest_ind(gap[mg], gap[ctrl], equal_var=False)[1])
                    yy = np.r_[np.ones(mg.sum()), np.zeros(len(ctrl))]
                    row[f"auc_gap_{grp}_vs_CTRL"] = float(delong(yy, np.r_[gap[mg], gap[ctrl]])[0])
            for c in ("mmse_lv", "braak", "cerad_path"):
                if c in P:
                    v = pd.to_numeric(P[c], errors="coerce").values
                    mm = ok & np.isfinite(v)
                    if mm.sum() >= 60:
                        r_, p_ = stats.spearmanr(gap[mm], v[mm])
                        row[f"spearman_gap_{c}"], row[f"p_gap_{c}"] = float(r_), float(p_)
            out["clock"].append(row)
    p8._save(fn, out)
    return "ok"


def _job_prior(args):
    """One target database x one weight (KEGG, SUM): prediction, collinearity, AD-gene share of the score."""
    T, W = args
    fn = os.path.join(_R["dir"], "prior", re.sub(r"[^A-Za-z0-9_.-]", "_", f"{T}__{W}") + ".pkl")
    if m9._done(fn):
        return "done"
    G = _R["G"]
    cfg = (T, "KEGG", W, "SUM")
    rows = []
    wad = G["w"].get("PRIOR")
    for cname in ("NS", "SEQ_new"):
        d = _R["D"][cname]
        S, pn = cohort_scores(d, cfg)
        if S is None:
            continue
        Z = p8.zt(S)
        _, ev = p8.kfor(Z)
        ev = ev[ev > 0]
        R = np.corrcoef(Z.T)
        row = dict(T=T, W=W, cohort=cname, usable_pathways=len(pn), axis1_share=float(ev[0]),
                   effective_rank=float(np.exp(-(ev * np.log(ev)).sum())),
                   median_abs_corr=float(np.median(np.abs(R[np.triu_indices_from(R, 1)]))))
        b = d["blocks"][0]
        A = G["A"][T][b["kidx"]]
        w = m9.weight_vec(W, T)
        tg = A.T @ b["Xv"].mean(0)
        nset = np.asarray(G["coll"]["KEGG"].sum(0)).ravel()
        mass = tg * np.abs(w) * nset
        if wad is not None:
            row["share_of_score_from_AD_genes"] = float(mass[wad > 0].sum() / max(mass.sum(), 1e-300))
        for task in ("AD_vs_CTRL", "mmse_lv"):
            t = next((x for x in d["tasks"] if x["name"] == task), None)
            if t is None:
                continue
            _, rows_, C, y = t["tiers"][0]
            f, oof, thr, FR = cv_run(S[rows_], C, y, t["kind"], d["groups"][rows_], t["seed"], ["LR_L2"])
            for fs in ("clinical", "PW", "PW+clin"):
                if ("LR_L2", fs) in oof:
                    row[f"{task}_{fs}"] = _metric(y, oof[("LR_L2", fs)], t["kind"])
        if W == "UNIFORM" and wad is not None:
            Ab = (A > 0)
            deg = Ab.sum(0)
            targ = deg > 0
            ad = wad > 0
            row.update(genes_targeted=int(targ.sum()), AD_genes=int(ad.sum()), AD_genes_targeted=int((targ & ad).sum()),
                       mean_mirnas_per_targeted_gene=float(deg[targ].mean()),
                       mean_mirnas_per_targeted_AD_gene=float(deg[targ & ad].mean()) if (targ & ad).any() else np.nan,
                       mean_mirnas_per_targeted_other_gene=float(deg[targ & ~ad].mean()) if (targ & ~ad).any() else np.nan,
                       links_per_mirna=float(Ab.sum(1).mean()))
        rows.append(row)
    p8._save(fn, rows)
    return "ok"


def _job_mirvs(args):
    """miRNAs vs pathway scores vs both, with and without clinical, every learner, the same folds."""
    k, cname, task = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "mirvs", f"{m10.fkey(cfg)}__{cname}__{task}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    out = dict(rows=[], cmp=[], rep=[])
    S, pn = cohort_scores(d, cfg)
    t = next((x for x in d["tasks"] if x["name"] == task), None)
    if S is None or t is None or len(d["blocks"]) != 1:
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    g = d["groups"][rows]
    Mi = np.log2(d["blocks"][0]["Xv"][rows] + 1)
    Mi = Mi[:, Mi.std(0) > 0]
    algs = ALGS_BIN if t["kind"] == "binary" else ALGS_CONT
    tag = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname, task=task, kind=t["kind"], n=len(y),
               n_mirnas=Mi.shape[1], n_pathways=len(pn))
    runs = {}
    for lab, F in (("pathways", S[rows]), ("miRNAs", Mi), ("miRNAs + pathways", np.hstack([Mi, S[rows]]))):
        f, oof, thr, FR = cv_run(F, C, y, t["kind"], g, t["seed"], algs)
        ren = {"PW": lab, "PW+clin": lab + " + clinical", "clinical": "clinical"}
        oof = {(a, ren[fs]): v for (a, fs), v in oof.items() if fs in ren and (lab == "pathways" or fs != "clinical")}
        thr = {(a, ren[fs]): v for (a, fs), v in thr.items() if fs in ren}
        FR = FR[FR.features.isin(ren)].assign(features=lambda x: x.features.map(ren))
        if lab != "pathways":
            FR = FR[FR.features != "clinical"]
        sm = summarise_cv(y, t["kind"], oof, thr, FR, tag)
        out["rows"].append(sm)
        runs.update(oof)
    key = "auc" if t["kind"] == "binary" else "spearman"
    for alg in algs:
        for a, b in (("pathways + clinical", "miRNAs + clinical"), ("pathways", "miRNAs"),
                     ("miRNAs + pathways + clinical", "miRNAs + clinical"), ("miRNAs + pathways + clinical", "pathways + clinical")):
            if (alg, a) not in runs or (alg, b) not in runs:
                continue
            pa, pb = runs[(alg, a)], runs[(alg, b)]
            ok = np.isfinite(pa) & np.isfinite(pb)
            r = dict(tag, alg=alg, comparison=f"{a} vs {b}", value_a=_metric(y[ok], pa[ok], t["kind"]), value_b=_metric(y[ok], pb[ok], t["kind"]))
            if t["kind"] == "binary":
                dd, se, pv = delong(y[ok], pa[ok], pb[ok])
                r.update(difference=dd, delong_p=pv)
            else:
                r.update(difference=r["value_a"] - r["value_b"])
            out["cmp"].append(r)
    # 5 x 10 LR folds: corrected t test, pathways + clinical vs miRNAs + clinical
    da = []
    for rep in range(5):
        _, _, _, F1 = cv_run(S[rows], C, y, t["kind"], g, t["seed"] + 1000 * rep, ["LR_L2"], feats=("PW+clin",))
        _, _, _, F2 = cv_run(Mi, C, y, t["kind"], g, t["seed"] + 1000 * rep, ["LR_L2"], feats=("PW+clin",))
        a = F1.set_index("fold")[key]
        b = F2.set_index("fold")[key]
        da += list((a - b).dropna().values)
    if len(da) >= 10:
        gdiff, p = p6.nb_test(np.array(da), len(y) * 0.9, len(y) * 0.1)
        out["rep"].append(dict(tag, comparison="pathways + clinical vs miRNAs + clinical (LR, 5 x 10 folds)", mean_difference=gdiff,
                               corrected_t_p=p, n_folds=len(da)))
    p8._save(fn, out)
    return "ok"


def _job_mirext(args):
    """Platform transfer: miRNA model vs pathway model, trained in one cohort, applied to the other."""
    k, tr, te, task = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "mirext", f"{m10.fkey(cfg)}__{tr}__{te}__{task}.pkl")
    if m9._done(fn):
        return "done"
    dA, dB = _R["D"][tr], _R["D"][te]
    keys = sorted(set(dA["keys"]) & set(dB["keys"]))
    a, b = restrict(dA, keys), restrict(dB, keys)
    Sa, na = cohort_scores(a, cfg)
    Sb, nb = cohort_scores(b, cfg)
    tA = next((x for x in dA["tasks"] if x["name"] == task), None)
    tB = next((x for x in dB["tasks"] if x["name"] == task), None)
    rows = []
    if Sa is not None and Sb is not None and tA and tB:
        com = sorted(set(na) & set(nb))
        ia = [list(na).index(x) for x in com]
        ib = [list(nb).index(x) for x in com]
        _, ra, Ca, ya = tA["tiers"][0]
        _, rb, Cb, yb = tB["tiers"][0]
        Ma = p6.zcols(np.log2(a["blocks"][0]["Xv"][ra] + 1))
        Mb = p6.zcols(np.log2(b["blocks"][0]["Xv"][rb] + 1))
        Za, Zb = p8.zt(Sa[ra][:, ia]), p8.zt(Sb[rb][:, ib])
        Ca, Cb = p6.zcols(Ca), p6.zcols(Cb)
        sets = {"clinical": (Ca, Cb), "miRNAs + clinical": (np.hstack([Ma, Ca]), np.hstack([Mb, Cb])),
                "pathways + clinical": (np.hstack([Za, Ca]), np.hstack([Zb, Cb])), "miRNAs": (Ma, Mb), "pathways": (Za, Zb)}
        kind = tA["kind"]
        for alg in ("LR_L2", "ElasticNet", "LDA_shrink", "Stacking"):
            if kind != "binary" and alg not in ALGS_CONT:
                continue
            preds = {}
            for fs, (xa, xb) in sets.items():
                mdl = make_alg(alg, kind)
                try:
                    mdl.fit(xa, ya)
                    preds[fs] = predict(mdl, kind, xb)
                except Exception:  # noqa: BLE001
                    continue
                rows.append(dict(config=k, train=tr, test=te, task=task, alg=alg, features=fs, n_test=len(yb), n_mirnas=len(keys),
                                 metric=_metric(yb, preds[fs], kind)))
            if kind == "binary" and "pathways + clinical" in preds and "miRNAs + clinical" in preds:
                dd, se, pv = delong(yb, preds["pathways + clinical"], preds["miRNAs + clinical"])
                rows.append(dict(config=k, train=tr, test=te, task=task, alg=alg, features="pathways + clinical vs miRNAs + clinical",
                                 n_test=len(yb), n_mirnas=len(keys), metric=dd, delong_p=pv))
    p8._save(fn, rows)
    return "ok"


# ======================================================================================================== study
class Rosmap3(m10.Rosmap2):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs11")
        for s in ("screen", "deep", "perm", "external", "assoc", "biology", "signature", "explain", "age", "prior", "mirvs", "mirext"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION
        self.make_strict = False

    def pool(self, fname, jobs, label):
        return self._pool(functools.partial(_run, fname), jobs, label)

    def load(self):
        cfg = self.cfg
        path, diag = (None, [])
        if cfg.get("ns_source", "full") == "full":
            try:
                path, diag = build_ns_full(cfg["project"], cfg, self.log)
            except Exception as e:  # noqa: BLE001
                self.log(f"  NanoString full set could not be built ({e}); the processed file is used")
        old = cfg.get("mirna_matrix")
        if path:
            cfg["mirna_matrix"] = path
        self.summary["nanostring_source"] = dict(used=cfg.get("mirna_matrix"), processed_file=old, synapse_files=diag)
        if diag:
            self.tsv(pd.DataFrame(diag), "N0_nanostring_sources.tsv")
        super().load()

    def integrity(self):
        ns, sa, sn = (next((x for x in self.C if x["short"] == s), None) for s in ("ROSMAP_NS", "ROSMAP_SEQ_all", "ROSMAP_SEQ_new"))
        if ns is None or sa is None or sn is None:
            raise RuntimeError("both ROSMAP platforms are needed")
        idn, ida, idq = (np.asarray([str(v) for v in x["indiv"]], dtype=object) for x in (ns, sa, sn))
        rows = [dict(check="NanoString: samples / people", value=f"{len(idn)} / {len(set(idn))}"),
                dict(check="small RNA-seq: samples / people", value=f"{len(ida)} / {len(set(ida))}"),
                dict(check="people on both platforms (same individualID)", value=int(len(set(idn) & set(ida))))]
        hard = np.isin(idq, idn)
        rows.append(dict(check="check 1: sequencing-only cohort people with a NanoString individualID", value=int(hard.sum())))
        Pn, Pq = ns["P"], sn["P"]
        if "projid" in Pn and "projid" in Pq:
            pj = set(Pn.projid.astype(str).str.replace(r"\.0$", "", regex=True)) - {"", "nan"}
            f = Pq.projid.astype(str).str.replace(r"\.0$", "", regex=True).isin(pj).values
            hard |= f
            rows.append(dict(check="check 2: sequencing-only cohort people with a NanoString projid", value=int(f.sum())))
        fp = [c for c in ("age_death", "female", "pmi", "braak", "ceradsc", "cogdx", "apoe4", "educ") if c in Pn and c in Pq]
        if len(fp) >= 6:
            A_ = Pn[fp].apply(pd.to_numeric, errors="coerce").round(3)
            B_ = Pq[fp].apply(pd.to_numeric, errors="coerce").round(3)
            kA = set(tuple(np.nan_to_num(r, nan=-999)) for r in A_.values if np.isfinite(r).sum() >= 6)
            f = np.array([np.isfinite(r).sum() >= 6 and tuple(np.nan_to_num(r, nan=-999)) in kA for r in B_.values])
            hard |= f
            rows.append(dict(check=f"check 3: sequencing-only cohort people with a NanoString person's exact clinical profile ({', '.join(fp)})",
                             value=int(f.sum())))
        rows.append(dict(check="people removed from the sequencing-only cohort", value=int(hard.sum())))
        keys = sorted(set(ns["Lx"].columns) & set(sa["Lx"].columns))
        both = [i for i in idn if i in set(ida)]
        if len(keys) >= 30 and len(both) >= 30:
            Ln, La = ns["Lx"][keys], sa["Lx"][keys]
            inn = [list(idn).index(i) for i in both]
            iaa = [list(ida).index(i) for i in both]
            dxn, dxq = ns["P"].dx.astype(str).values, sn["P"].dx.astype(str).values
            per = []
            for kk in keys:
                r = dict(mirna=kk, crossplatform_spearman_same_people=stats.spearmanr(Ln[kk].values[inn], La[kk].values[iaa])[0])
                for lab, L_, dx in (("NS", ns["Lx"], dxn), ("SEQ_new", sn["Lx"], dxq)):
                    a, c = L_[kk].values[dx == "AD"], L_[kk].values[dx == "CTRL"]
                    r[f"AD_t_{lab}"], r[f"AD_p_{lab}"] = stats.ttest_ind(a, c, equal_var=False)
                per.append(r)
            I3 = pd.DataFrame(per)
            I3["AD_same_direction"] = np.sign(I3.AD_t_NS) == np.sign(I3.AD_t_SEQ_new)
            self.tsv(I3, "I3_per_mirna_crossplatform.tsv")
            sig = I3[(I3.AD_p_NS < 0.05) | (I3.AD_p_SEQ_new < 0.05)]
            rows += [dict(check="miRNAs measured on both platforms", value=len(I3)),
                     dict(check="per-miRNA agreement between platforms in the shared people, Spearman median (IQR)",
                          value=f"{I3.crossplatform_spearman_same_people.median():.2f} ({I3.crossplatform_spearman_same_people.quantile(.25):.2f} to "
                                f"{I3.crossplatform_spearman_same_people.quantile(.75):.2f})"),
                     dict(check="AD effect of single miRNAs in the same direction on both platforms (p < 0.05 in either)",
                          value=f"{int(sig.AD_same_direction.sum())} of {len(sig)}, binomial p = "
                                f"{stats.binomtest(int(sig.AD_same_direction.sum()), max(len(sig), 1), 0.5, alternative='greater').pvalue:.2g}")]
        self.tsv(pd.DataFrame(rows), "I1_cohort_integrity.tsv")
        self.log("integrity: " + "; ".join(f"{r['check']}: {r['value']}" for r in rows))
        self.seq_new_keep = ~hard
        self.summary["integrity"] = {r["check"]: r["value"] for r in rows}

    def prepare(self):
        super().prepare()
        # other diseases' prior weights, built like the Alzheimer one
        GI = self.G["GI"]
        lists = p6.prior_lists(self.cfg["geneset_dir"])
        nad = int((self.G["w"].get("PRIOR", np.zeros(1)) > 0).sum())
        made = []
        for nm, rx in CONTROL_DISEASES.items():
            cnt = pd.Series(0.0, index=GI)
            for lib, name, g in lists:
                if re.search(rx, name, re.I) and not re.search(r"alzheimer", name, re.I):
                    cnt[cnt.index.isin(list(g))] += 1
            if (cnt > 0).sum() >= max(30, 0.3 * nad):
                self.G["w"][f"PRIOR_{nm}"] = cnt.values.astype(np.float32)
                made.append(f"{nm}({int((cnt > 0).sum())})")
        self.log(f"control-disease priors: {', '.join(made) or 'none'} (Alzheimer prior: {nad} genes)")
        _R.update(G=self.G, dir=self.J)

    def deep_models(self):
        super().deep_models()
        self.pool("_job_age", [(k, c) for k in self.full for c in ("NS", "SEQ_new", "SEQ_all")], "age analyses")
        Ws = [w for w in self.G["w"] if w == "UNIFORM" or w.startswith("PRIOR")]
        self.pool("_job_prior", [(T, W) for T in self.Ts for W in Ws], "prior mechanism")
        ref = m10.key(self.ref)
        zs = next((k for k in self.full if k.split("|")[3] == "ZSUM"), None)
        ks = [k for k in dict.fromkeys([self.overall, ref, zs]) if k and k in self.deep]
        self.mirvs_keys = ks
        jobs = [(k, c, t) for k in ks for c in ("NS", "SEQ_new") for t in ("AD_vs_CTRL", "pathAD_vs_pathCTRL", "mmse_lv", "stage_trend")]
        self.pool("_job_mirvs", jobs, "miRNAs vs pathway scores")
        self.pool("_job_mirext", [(k, a, b, t) for k in ks for a, b in (("NS", "SEQ_new"), ("SEQ_new", "NS")) for t in ("AD_vs_CTRL", "mmse_lv")],
                  "miRNA vs pathway transfer")

    def collect(self):
        super().collect()
        acc = {a: [] for a in ("models", "inter", "path", "path_sum", "clock")}
        for f in glob.glob(os.path.join(self.J, "age", "*.pkl")):
            o = pd.read_pickle(f)
            for a in acc:
                acc[a] += o.get(a, [])
        for a, nm in (("models", "G1_age_models.tsv"), ("inter", "G2_age_vs_pathway_risk.tsv"), ("path_sum", "G3_pathway_age_effects_summary.tsv"),
                      ("path", "G3b_pathway_age_effects.tsv.gz"), ("clock", "G4_mirna_pathway_age_clock.tsv")):
            if acc[a]:
                self.tsv(pd.DataFrame(acc[a]), nm)
        P = []
        for f in glob.glob(os.path.join(self.J, "prior", "*.pkl")):
            P += pd.read_pickle(f)
        if P:
            P = pd.DataFrame(P)
            self.tsv(P, "P1_prior_mechanism.tsv")
            rows = []
            for (T, c), g in P.groupby(["T", "cohort"]):
                g = g.set_index("W")
                if "UNIFORM" not in g.index or "PRIOR" not in g.index:
                    continue
                ctrl = g[g.index.str.startswith("PRIOR_")]
                for col in ("AD_vs_CTRL_PW+clin", "AD_vs_CTRL_PW"):
                    if col not in g:
                        continue
                    u, a = g.loc["UNIFORM", col], g.loc["PRIOR", col]
                    r = dict(T=T, cohort=c, measure=col, uniform=u, AD_prior=a, gain_AD_prior=a - u,
                             control_priors_median=ctrl[col].median() if len(ctrl) else np.nan,
                             control_priors_max=ctrl[col].max() if len(ctrl) else np.nan,
                             AD_prior_rank_among_priors=int((ctrl[col] >= a).sum()) + 1 if len(ctrl) else np.nan,
                             n_control_priors=len(ctrl), axis1_share_uniform=g.loc["UNIFORM", "axis1_share"],
                             axis1_share_AD_prior=g.loc["PRIOR", "axis1_share"],
                             effective_rank_uniform=g.loc["UNIFORM", "effective_rank"], effective_rank_AD_prior=g.loc["PRIOR", "effective_rank"],
                             share_of_score_from_AD_genes_uniform=g.loc["UNIFORM"].get("share_of_score_from_AD_genes", np.nan))
                    for c2 in ("genes_targeted", "AD_genes_targeted", "mean_mirnas_per_targeted_gene", "mean_mirnas_per_targeted_AD_gene",
                               "mean_mirnas_per_targeted_other_gene", "links_per_mirna"):
                        r[c2] = g.loc["UNIFORM"].get(c2, np.nan)
                    rows.append(r)
            if rows:
                P2 = pd.DataFrame(rows)
                self.tsv(P2, "P2_prior_effect_by_database.tsv")
                g = P2[P2.measure == "AD_vs_CTRL_PW+clin"]
                cor = []
                for x in ("mean_mirnas_per_targeted_gene", "links_per_mirna", "axis1_share_uniform", "share_of_score_from_AD_genes_uniform"):
                    for c in g.cohort.unique():
                        h = g[g.cohort == c].dropna(subset=[x, "gain_AD_prior"])
                        if len(h) >= 4:
                            r_, p_ = stats.spearmanr(h[x], h.gain_AD_prior)
                            cor.append(dict(cohort=c, database_property=x, spearman_with_prior_gain=r_, p=p_, n_databases=len(h)))
                if cor:
                    self.tsv(pd.DataFrame(cor), "P3_prior_gain_vs_database_property.tsv")
        acc = {a: [] for a in ("rows", "cmp", "rep")}
        for f in glob.glob(os.path.join(self.J, "mirvs", "*.pkl")):
            o = pd.read_pickle(f)
            for a in acc:
                acc[a] += o.get(a, [])
        if acc["rows"]:
            self.tsv(pd.concat(acc["rows"], ignore_index=True), "V1_mirna_vs_pathways_all_metrics.tsv.gz")
        if acc["cmp"]:
            Cm = pd.DataFrame(acc["cmp"])
            if "delong_p" in Cm:
                Cm["delong_fdr"] = p8.bh(Cm.delong_p.values)
            self.tsv(Cm, "V2_mirna_vs_pathways_paired.tsv")
            w = []
            for (k, c, t, cmpn), g in Cm.groupby(["config", "cohort", "task", "comparison"]):
                dd = (g.value_a - g.value_b).dropna()
                if len(dd) >= 5:
                    w.append(dict(config=k, cohort=c, task=t, comparison=cmpn, n_learners=len(dd), median_difference=dd.median(),
                                  learners_a_better=int((dd > 0).sum()), wilcoxon_p=stats.wilcoxon(dd)[1] if (dd != 0).any() else 1.0))
            if w:
                self.tsv(pd.DataFrame(w), "V3_mirna_vs_pathways_over_learners.tsv")
        if acc["rep"]:
            self.tsv(pd.DataFrame(acc["rep"]), "V4_mirna_vs_pathways_repeated_cv.tsv")
        X = []
        for f in glob.glob(os.path.join(self.J, "mirext", "*.pkl")):
            X += pd.read_pickle(f)
        if X:
            self.tsv(pd.DataFrame(X), "V5_mirna_vs_pathways_transfer.tsv")

    def figures(self):
        super().figures()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        p = os.path.join(self.T, "V2_mirna_vs_pathways_paired.tsv")
        if os.path.exists(p):
            V = pd.read_csv(p, sep="\t")
            V = V[(V.comparison == "pathways + clinical vs miRNAs + clinical") & (V.task == "AD_vs_CTRL")]
            for k, g0 in V.groupby("config"):
                g0 = g0[g0.cohort.isin(["NS", "SEQ_new"])]
                if g0.empty:
                    continue
                order = g0.groupby("alg").value_a.mean().sort_values().index.tolist()
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.9 + 0.22 * len(order)), sharex=True, sharey=True)
                fig.subplots_adjust(wspace=0.08)
                for ax, c in zip(axs, ("NS", "SEQ_new")):
                    g = g0[g0.cohort == c].set_index("alg").reindex(order)
                    yy = np.arange(len(order))
                    ax.axvline(0.5, color="#DDDDDD", lw=0.8, zorder=0)
                    ax.hlines(yy, g.value_b, g.value_a, color="#BBBBBB", lw=1)
                    ax.plot(g.value_b, yy, "o", color="#C27C0E", ms=4, label="single miRNAs + clinical")
                    ax.plot(g.value_a, yy, "D", color="#1F3F73", ms=4, label="pathway scores + clinical")
                    for yv, (pv, a_, b_) in enumerate(zip(g.delong_p, g.value_a, g.value_b)):
                        if pv == pv and pv < 0.05:
                            ax.text(max(a_, b_) + 0.006, yv, "*", va="center")
                    ax.set_yticks(yy)
                    ax.set_yticklabels(order)
                    ax.set_title(c.replace("SEQ_new", "sequencing").replace("NS", "NanoString") + f" (n={int(g.n.max()) if g.n.notna().any() else 0})", loc="left")
                    ax.set_xlabel("AD vs control AUC (10-fold CV)")
                h_, l_ = axs[0].get_legend_handles_labels()
                fig.legend(h_, l_, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
                fig.savefig(os.path.join(self.F, f"F5_mirnas_vs_pathways__{m10.fkey(tuple(k.split('|')))}.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "P1_prior_mechanism.tsv")
        if os.path.exists(p):
            P = pd.read_csv(p, sep="\t")
            col = "AD_vs_CTRL_PW+clin"
            if col in P:
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
                Ts = sorted(P["T"].unique())
                for ax, c in zip(axs, ("NS", "SEQ_new")):
                    g = P[P.cohort == c]
                    for i, T in enumerate(Ts):
                        h = g[g["T"] == T]
                        ctrl = h[h.W.str.startswith("PRIOR_")][col]
                        ax.scatter([i] * len(ctrl), ctrl, color="#BBBBBB", s=10, label="other-disease priors" if i == 0 else None)
                        for W, mk, colr, lab in (("UNIFORM", "o", "#5B8DB8", "uniform"), ("PRIOR", "D", "#B2182B", "Alzheimer prior")):
                            v = h[h.W == W][col]
                            if len(v):
                                ax.scatter([i], v, marker=mk, color=colr, s=22, zorder=3, label=lab if i == 0 else None)
                    ax.set_xticks(range(len(Ts)))
                    ax.set_xticklabels(Ts, rotation=60, ha="right")
                    ax.set_title(c.replace("SEQ_new", "sequencing").replace("NS", "NanoString"), loc="left")
                axs[0].set_ylabel("AD vs control AUC, KEGG x SUM, pathways + clinical")
                axs[0].legend(frameon=False, fontsize=7)
                fig.savefig(os.path.join(self.F, "F6_prior_mechanism.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "G1_age_models.tsv")
        if os.path.exists(p):
            G = pd.read_csv(p, sep="\t")
            G = G[(G.task == "AD_vs_CTRL") & (G.alg == "LR_L2") & (G.config == self.overall) & G.cohort.isin(["NS", "SEQ_new"])]
            mods = ["age", "clinical (age, sex, PMI)", "pathways", "pathways + sex + PMI", "pathways + age", "pathways + clinical"]
            G = G[G.model.isin(mods)]
            if len(G):
                fig, ax = plt.subplots(figsize=(5.0, 3.0))
                ax.axvline(0.5, color="#DDDDDD", lw=0.8, zorder=0)
                for j, (c, colr, mk) in enumerate((("NS", "#1F3F73", "D"), ("SEQ_new", "#C27C0E", "o"))):
                    v = [G[(G.cohort == c) & (G.model == m)].metric.mean() for m in mods]
                    ax.plot(v, np.arange(len(mods)) + (j - 0.5) * 0.2, mk, color=colr, ms=5, ls="none",
                            label=c.replace("SEQ_new", "sequencing").replace("NS", "NanoString"))
                ax.set_yticks(range(len(mods)))
                ax.set_yticklabels(mods)
                ax.set_xlabel("AD vs control AUC (LR, 10-fold CV)")
                ax.set_title(self.overall.replace("|", " x "), loc="left", fontsize=7)
                ax.margins(x=0.08)
                ax.legend(frameon=False, loc="lower right")
                fig.savefig(os.path.join(self.F, "F7_age_and_pathways.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)

    def report(self):
        super().report()
        L = ["", f"# Run 3 additions (v{VERSION})", "", "```", json.dumps({a: PLAN11[a] for a in ("nanostring", "age", "prior_mechanism", "mirna_vs_pathway")}, indent=1), "```"]
        for nm in ("N0_nanostring_sources.tsv", "G2_age_vs_pathway_risk.tsv", "G3_pathway_age_effects_summary.tsv", "G4_mirna_pathway_age_clock.tsv",
                   "P2_prior_effect_by_database.tsv", "P3_prior_gain_vs_database_property.tsv", "V3_mirna_vs_pathways_over_learners.tsv",
                   "V4_mirna_vs_pathways_repeated_cv.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                L += ["", f"## {nm}", "", "```", pd.read_csv(p, sep="\t").head(60).round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_rosmap2.md"), "a") as f:
            f.write("\n".join(L) + "\n")


# ======================================================================================================== self-test
def selftest11(out, log):
    os.makedirs(out, exist_ok=True)
    res = {f"rosmap10_{a}": v for a, v in m10.selftest10(os.path.join(out, "rosmap10"), lambda *a: None).items() if isinstance(v, bool)}
    rng = np.random.default_rng(11)
    # NanoString: a GCT with prefixed sample names mapped through projid digits and a specimen table
    nd = os.path.join(out, "proj", "data", "rosmap_omics", "nanostring")
    os.makedirs(nd, exist_ok=True)
    os.makedirs(os.path.join(out, "proj", "data", "rosmap_omics", "biospecimen"), exist_ok=True)
    n = 600
    ids = [f"R{i:07d}" for i in range(n)]
    pj = [str(10000000 + i) for i in range(n)]
    clin = pd.DataFrame(dict(individualID=ids, projid=pj))
    cp = os.path.join(out, "clin.csv")
    clin.to_csv(cp, index=False)
    samples = [f"ROS_{p}" if i % 2 else f"spec{i:04d}" for i, p in enumerate(pj)]
    pd.DataFrame(dict(specimenID=[s for i, s in enumerate(samples) if i % 2 == 0], individualID=[ids[i] for i in range(n) if i % 2 == 0])).to_csv(
        os.path.join(out, "proj", "data", "rosmap_omics", "biospecimen", "bios.csv"), index=False)
    mir = [f"hsa-miR-{100 + j}-5p" for j in range(150)]
    M = pd.DataFrame(rng.normal(8, 1, (150, n)), index=mir, columns=samples)
    with open(os.path.join(nd, "ROSMAP_arraymiRNA.gct"), "w") as fh:
        fh.write("#1.2\n150\t%d\n" % n)
        M.insert(0, "Description", "na")
        M.index.name = "Name"
        M.to_csv(fh, sep="\t")
    path, diag = build_ns_full(os.path.join(out, "proj"), dict(clinical=cp), lambda *a: None)
    X = pd.read_csv(path, index_col=0) if path else None
    res["nanostring_full_built"] = bool(X is not None and X.shape == (n, 150) and abs(X.loc["R0000003", mir[2]] - M.loc[mir[2], samples[3]]) < 1e-9
                                        and abs(X.loc["R0000004", mir[5]] - M.loc[mir[5], samples[4]]) < 1e-9)
    res = {a: bool(v) for a, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_rosmap3.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"ROSMAP run-3 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        return 0 if selftest11(args.out, mb.Log(os.path.join(args.out, "selftest_rosmap3.log")))["passed"] else 2
    if args.cmd == "fetch":
        m9.fetch9(args.project, mb.Log())
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_rosmap3")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_rosmap3.log"))
    log(f"miRBurden ROSMAP study run 3, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_rosmap3")
    for ov in ("config_phase2_overrides.json", "config_rosmap_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_rosmap3.json"), "w") as fh:
        json.dump(dict(PLAN11, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Rosmap3(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
