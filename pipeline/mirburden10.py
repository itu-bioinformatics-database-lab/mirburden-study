#!/usr/bin/env python
"""miRBurden ROSMAP study, second run (v10): builds on mirburden9 (scores, learners, metrics, folds) and adds

  * every combination compared, then the best overall, the best of each scoring method and of each gene-group
    collection examined in depth (15 learners, every metric, covariate tiers, permutations, external validation)
  * identical target-database files detected by content and used once
  * TMT proteomics and metabolomics read from csv / tsv / xlsx, samples matched to people through every ID table
    available (normalised IDs, suffix matches), with a diagnostics table of what was found
  * cohort integrity: identity test calibrated on the people measured on both platforms (sensitivity and false-match
    rate), per-miRNA cross-platform agreement, and a sensitivity cohort without any person the test flags
  * the pathway-specific AD signature: fixed from ROSMAP, tested unchanged in independent GEO brain cohorts and
    across the two ROSMAP cohorts (derived in one, tested in the other)
  * explainability: bootstrap logistic-regression coefficients (stability, agreement between cohorts), miRNA drivers
    of each signature pathway and whether the pathway signal survives adjustment for them, mediation through the
    pathway's own mRNA / protein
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
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
from mirburden9 import (ALGS_BIN, ALGS_CONT, CORE, METHODS, binary_ok, cohort_scores, construct, cv_run, delong,  # noqa: E402
                        make_alg, mediation, metrics_binary, metrics_cont, predict, restrict, summarise_cv, youden)

warnings.filterwarnings("ignore")
VERSION = "10.0.0"
SEED = 20261219
_R = m9._R
MAIN4 = ("AD_vs_CTRL", "pathAD_vs_pathCTRL", "stage_trend", "mmse_lv")
LIGHT = ["LR_L2", "LDA_shrink", "ElasticNet", "Stacking"]
GEO_BRAIN = ("GSE354056", "GSE309036", "GSE48552")
PLAN10 = dict(m9.PLAN9, version=VERSION, **{
    "comparison": "every target database x collection x weight x scoring method screened (LR, 10-fold, grouped); "
                  "in depth: best overall (NanoString discovery), best of each scoring method, best of each collection, "
                  "best by the mean of both cohorts (flagged: uses validation data), phase-7 reference",
    "depth": "full = 15 learners on the base tier of every task in NanoString and sequencing, core learners on the other "
             "tiers, LR / LDA / elastic net / stacking in the overlap cohorts, 200 label and 200 pathway-row "
             "permutations, 5 LR repeats; core = core learners on the four main tasks",
    "integrity": "IDs, projid, clinical fingerprint decide; the miRNA-profile identity test is calibrated on the people "
                 "on both platforms (sensitivity) and on people on one platform only (false-match rate); any person it "
                 "flags is removed in a sensitivity cohort (SEQ_new_strict)",
    "signature": "pathway-specific AD signature = groups FDR < 0.05 in both ROSMAP cohorts with the same sign (base tier); "
                 "score = mean of sign x standardised pathway-specific shift; tested unchanged in GEO brain cohorts, and "
                 "derived in one ROSMAP cohort, tested in the other",
    "explainability": "logistic regression on standardised features: coefficients with 300 person-level bootstraps "
                      "(95% interval, sign stability), agreement of coefficients between cohorts; drivers: each miRNA's "
                      "share of the score, correlation with the pathway-specific shift, outcome association, and the "
                      "shift's association adjusted for its strongest 1 and 3 miRNAs",
})
_DIAG = []


def key(cfg):
    return "|".join(cfg)


def fkey(cfg):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", "__".join(cfg))


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-800:]}"


# ======================================================================================================== other omics
def _norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def _tables(files):
    for f in files:
        try:
            if re.search(r"\.xlsx?$", f, re.I):
                for sh, t in pd.read_excel(f, sheet_name=None).items():
                    yield f, str(sh), t
            else:
                yield f, "", m9._read_any(f)
        except Exception as e:  # noqa: BLE001
            yield f, f"unreadable: {e}", None


def _omics_files(od, kind):
    files = [f for f in glob.glob(os.path.join(od, "**", "*"), recursive=True)
             if re.search(r"\.(csv|tsv|txt|xlsx|xls)(\.gz)?$", f, re.I) and os.path.getsize(f) > 0]
    out = []
    for f in files:
        b = os.path.basename(f).lower()
        if "mayo" in b or "tcx" in b:
            continue
        in_dir = f"{os.sep}{kind}{os.sep}" in f
        if kind == "proteomics" and (in_dir or "proteom" in b) and "metabol" not in b:
            out.append(f)
        if kind == "metabolomics" and (in_dir or "metabol" in b) and "proteom" not in b:
            out.append(f)
    return out


def load_layer2(dirpath, P, bios, kind, log):
    """Largest numeric table of the layer -> people x features; every ID table tried for the sample -> person map."""
    od = os.path.dirname(dirpath)
    files = _omics_files(od, kind)
    meta_files = [f for f in glob.glob(os.path.join(od, "**", "*"), recursive=True)
                  if re.search(r"\.(csv|tsv|txt|xlsx|xls)(\.gz)?$", f, re.I) and os.path.getsize(f) > 0]
    tabs = [(f, sh, t) for f, sh, t in _tables(sorted(set(files)))]
    for f, sh, t in tabs:
        _DIAG.append(dict(layer=kind, file=os.path.basename(f), sheet=sh, rows=None if t is None else t.shape[0],
                          columns=None if t is None else t.shape[1],
                          first_columns="" if t is None else "; ".join(map(str, list(t.columns[:6]))),
                          first_cells="" if t is None else "; ".join(map(str, t.iloc[:4, 0].tolist()))))
    cands = []
    for f, sh, t in tabs:
        if t is None or t.shape[0] < 20 or t.shape[1] < 3:
            continue
        num = t.apply(pd.to_numeric, errors="coerce").notna().mean()
        ncol = int((num > 0.8).sum())
        if ncol >= 30 or (ncol >= 3 and t.shape[0] >= 200):
            cands.append((ncol * t.shape[0] * (2 if "rosmap" in os.path.basename(f).lower() else 1), f, sh, t))
    if not cands:
        log(f"  {kind}: no numeric matrix among {len(tabs)} tables")
        return None
    # ID tables: the participant table plus every other table (bios, the layer folders' metadata)
    idtabs = [("participants", P.astype(str))]
    if bios is not None:
        idtabs.append(("biospecimen", bios.astype(str)))
    cand_keys = {(c[1], c[2]) for c in cands}
    for f, sh, t in _tables(sorted(set(meta_files))):
        if (f, sh) in cand_keys or t is None or t.shape[0] < 20 or t.shape[1] < 2:
            continue
        idtabs.append((os.path.basename(f) + (":" + sh if sh else ""), t.astype(str)))
    ind_set = {_norm(i): i for i in P.individualID.astype(str)}
    pj2ind = {_norm(re.sub(r"\.0$", "", p)): i for p, i in zip(P.projid.astype(str), P.individualID.astype(str))} if "projid" in P else {}

    def resolve(v):
        v = _norm(re.sub(r"\.0$", "", str(v)))
        return ind_set.get(v) or pj2ind.get(v) or pj2ind.get(v.lstrip("0"))

    def mapper(ids):
        ids = [str(i) for i in ids]
        best = (0, None, "")
        direct = {i: resolve(i) for i in ids}
        n = sum(v is not None for v in direct.values())
        if n > best[0]:
            best = (n, direct, "direct individualID / projid")
        nids = {_norm(i): i for i in ids}
        for name, t in idtabs:
            ci = next((c for c in t.columns if _norm(c) in ("individualid", "individual_id", "individual")), None)
            cp = next((c for c in t.columns if _norm(c) == "projid"), None)
            if ci is None and cp is None:
                continue
            for c in t.columns:
                if c in (ci, cp):
                    continue
                vals = t[c].map(_norm)
                hit = vals.isin(nids)
                if hit.sum() < 0.3 * len(ids):
                    # suffix match (e.g. "ROSMAP_b01.127C" vs "b01.127C")
                    suf = {}
                    for v, row in zip(vals, range(len(vals))):
                        for k in (v[-L:] for L in (6, 7, 8, 9, 10) if len(v) >= L):
                            if k in nids:
                                suf[row] = k
                    if len(suf) < 0.3 * len(ids):
                        continue
                    pairs = {nids[k]: t.iloc[r] for r, k in suf.items()}
                else:
                    pairs = {nids[v]: t.iloc[r] for r, v in enumerate(vals) if v in nids}
                m = {}
                for sid, row in pairs.items():
                    who = resolve(row[ci]) if ci else None
                    if who is None and cp:
                        who = resolve(row[cp])
                    m[sid] = who
                n = sum(v is not None for v in m.values())
                if n > best[0]:
                    best = (n, m, f"{name}: column {c}")
        return best
    cands.sort(key=lambda x: -x[0])
    for _, f, sh, t in cands[:5]:
        M = t.copy()
        first = M.columns[0]
        M = M.set_index(first)
        Mn = M.apply(pd.to_numeric, errors="coerce")
        Mn = Mn.loc[:, Mn.notna().mean() > 0.5]
        nc, mc, how_c = mapper(Mn.columns)
        nr, mr, how_r = mapper(Mn.index)
        _DIAG.append(dict(layer=kind, file=os.path.basename(f), sheet=sh, rows=Mn.shape[0], columns=Mn.shape[1],
                          first_columns="candidate matrix", first_cells=f"columns matched {nc} ({how_c}); rows matched {nr} ({how_r})"))
        if max(nc, nr) < 30:
            continue
        if nc >= nr:
            X = Mn.T
            X.index = [mc.get(str(i)) for i in X.index]
        else:
            X = Mn.copy()
            X.index = [mr.get(str(i)) for i in X.index]
        X = X[[i is not None for i in X.index]]
        X = X.groupby(level=0).mean()
        feat = pd.Index([str(c) for c in X.columns])
        if kind == "proteomics":
            feat = feat.str.split("|").str[0].str.upper()
        X.columns = feat
        X = X.T.groupby(level=0).mean().T
        v = X.values[np.isfinite(X.values)]
        if len(v) and v.min() >= 0 and np.nanpercentile(v, 99) / max(np.nanmedian(v), 1e-12) > 50:
            X = np.log2(X + np.nanmin(v[v > 0]) / 2)
        X = X.loc[:, X.notna().mean() >= 0.5]
        X = X.fillna(X.median())
        log(f"  {kind}: {os.path.basename(f)}{(':' + sh) if sh else ''} -> {X.shape[0]} people x {X.shape[1]} features "
            f"(samples matched via {how_c if nc >= nr else how_r})")
        return X.astype(np.float32)
    log(f"  {kind}: {len(cands)} candidate matrices, none could be matched to ROSMAP people (see L0_layer_diagnostics.tsv)")
    return None


# ======================================================================================================== jobs
def _job_deep2(args):
    """One combination x cohort x task: learners on the base tier (and optionally every tier), every metric,
    commonality and subgroup performance on the base tier."""
    k, cname, task, algs_base, algs_tiers = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "deep", f"{fkey(cfg)}__{cname}__{task}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    out = dict(rows=[], strata=[], common=[], leak=[])
    S, pn = cohort_scores(d, cfg)
    t = next((x for x in d["tasks"] if x["name"] == task), None)
    if S is None or t is None:
        p8._save(fn, out)
        return "none"
    tag = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname, task=task, kind=t["kind"])
    tiers = t["tiers"] if algs_tiers else t["tiers"][:1]
    for tname, rows, C, y in tiers:
        algs = list(algs_base) if tname == "base" else list(algs_tiers)
        if t["kind"] != "binary":
            algs = [a for a in algs if a in ALGS_CONT]
        g = d["groups"][rows]
        extra = ("G+clin", "R+clin") if tname == "base" else ()
        f, oof, thr, FR = cv_run(S[rows], C, y, t["kind"], g, t["seed"], algs, extra_feats=extra)
        for kk in range(10):
            te = f == kk
            out["leak"].append(dict(tag, tier=tname, fold=kk, n_test=int(te.sum()),
                                    people_in_train_and_test=int(len(set(g[te]) & set(g[~te])))))
        tg = dict(tag, tier=tname, n=len(y), n_people=len(set(g)), n_clinical=C.shape[1],
                  n_cases=int((y == 1).sum()) if t["kind"] == "binary" else np.nan)
        out["rows"].append(summarise_cv(y, t["kind"], oof, thr, FR, tg))
        if tname != "base" or ("LR_L2", "clinical") not in oof:
            continue
        r2 = {}
        for fs in ("clinical", "PW", "PW+clin"):
            p = oof[("LR_L2", fs)]
            ok = np.isfinite(p)
            if t["kind"] == "binary":
                bb = np.array([y[f != f[i]].mean() for i in range(len(y))])
                r2[fs] = p8.logloss_r2(y[ok], p[ok], bb[ok])
            else:
                r2[fs] = 1 - ((y[ok] - p[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
        out["common"].append(dict(tg, r2_clinical=r2["clinical"], r2_pathways=r2["PW"], r2_both=r2["PW+clin"],
                                  unique_pathways=r2["PW+clin"] - r2["clinical"], unique_clinical=r2["PW+clin"] - r2["PW"],
                                  shared=r2["clinical"] + r2["PW"] - r2["PW+clin"]))
        if t["kind"] == "binary" and ("LR_L2", "PW+clin") in oof:
            out["strata"] += strata_rows(d, rows, y, oof[("LR_L2", "PW+clin")], tg)
    p8._save(fn, out)
    return "ok"


def strata_rows(d, rows, y, p, tg):
    out = []
    P = d["P"].iloc[rows].reset_index(drop=True)
    st = {}
    if "female" in P:
        st["sex"] = np.where(P.female == 1, "female", "male")
    if "apoe4" in P:
        a = pd.to_numeric(P.apoe4, errors="coerce")
        st["APOE4"] = np.where(a > 0, "carrier", np.where(a == 0, "non-carrier", "unknown"))
    if "study" in P:
        st["study"] = P.study.fillna("unknown").astype(str).values
    if "age_death" in P:
        st["age_tertile"] = pd.qcut(P.age_death.rank(method="first"), 3, labels=["young", "middle", "old"]).astype(str).values
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    for sname, lab in st.items():
        for v in [v for v in pd.unique(lab) if v not in ("unknown", "nan")]:
            m = (lab == v) & np.isfinite(p)
            if binary_ok(y[m], 5):
                a, se, _ = delong(y[m], p[m])
                out.append(dict(tg, stratum=sname, level=v, n=int(m.sum()), auc=a, ci_low=a - 1.96 * se, ci_high=a + 1.96 * se))
        try:
            import statsmodels.api as smx
            ok = ~np.isin(lab, ["unknown", "nan"]) & np.isfinite(lg)
            dm = pd.get_dummies(pd.Series(lab[ok]), drop_first=True).astype(float)
            Xi = np.column_stack([np.ones(ok.sum()), lg[ok], dm.values, dm.values * lg[ok][:, None]])
            lr = 2 * (smx.Logit(y[ok], Xi).fit(disp=0).llf - smx.Logit(y[ok], Xi[:, : 2 + dm.shape[1]]).fit(disp=0).llf)
            out.append(dict(tg, stratum=sname, level="interaction test", n=int(ok.sum()), p_heterogeneity=stats.chi2.sf(lr, dm.shape[1])))
        except Exception:  # noqa: BLE001
            pass
    return out


def _job_perm(args):
    """200 label permutations, 200 pathway-row permutations and 4 extra LR repeats (pathways + clinical)."""
    k, cname, task = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "perm", f"{fkey(cfg)}__{cname}__{task}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    S, pn = cohort_scores(d, cfg)
    t = next((x for x in d["tasks"] if x["name"] == task), None)
    out = dict(perm=[], repeats=[])
    if S is not None and t is not None:
        _, rows, C, y = t["tiers"][0]
        g = d["groups"][rows]
        Sr = S[rows]
        tg = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname, task=task, n=len(y))

        def stat(o, yy):
            p = o.get(("LR_L2", "PW+clin"))
            ok = np.isfinite(p)
            return delong(yy[ok], p[ok])[0] if t["kind"] == "binary" else stats.spearmanr(yy[ok], p[ok])[0]
        _, o0, _, _ = cv_run(Sr, C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
        obs = stat(o0, y)
        rng = np.random.default_rng(SEED)
        nl, nr = [], []
        for _ in range(int(_R.get("n_perm", 200))):
            yp = y[rng.permutation(len(y))]
            _, o1, _, _ = cv_run(Sr, C, yp, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
            nl.append(stat(o1, yp))
            _, o2, _, _ = cv_run(Sr[rng.permutation(len(y))], C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
            nr.append(stat(o2, y))
        nl, nr = np.array(nl), np.array(nr)
        out["perm"].append(dict(tg, metric="auc" if t["kind"] == "binary" else "spearman", observed=obs,
                                null_label_mean=nl.mean(), null_label_p95=np.percentile(nl, 95), p_label=(1 + (nl >= obs).sum()) / (1 + len(nl)),
                                null_pathway_rows_mean=nr.mean(), null_pathway_rows_p95=np.percentile(nr, 95),
                                p_pathway_rows=(1 + (nr >= obs).sum()) / (1 + len(nr)), n_perm=len(nl)))
        for rep in range(1, 5):
            f2, oof2, thr2, FR2 = cv_run(Sr, C, y, t["kind"], g, t["seed"] + 1000 * rep, ["LR_L2"])
            out["repeats"].append(summarise_cv(y, t["kind"], oof2, thr2, FR2, dict(tg, repeat=rep)))
    p8._save(fn, out)
    return "ok"


def _job_external2(args):
    k, tr, te, task, algs = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "external", f"{fkey(cfg)}__{tr}__{te}__{task}.pkl")
    if m9._done(fn):
        return "done"
    dA, dB = _R["D"][tr], _R["D"][te]
    keys = sorted(set(dA["keys"]) & set(dB["keys"]))
    Sa, na = cohort_scores(restrict(dA, keys), cfg)
    Sb, nb = cohort_scores(restrict(dB, keys), cfg)
    tA = next((x for x in dA["tasks"] if x["name"] == task), None)
    tB = next((x for x in dB["tasks"] if x["name"] == task), None)
    rows = []
    if Sa is not None and Sb is not None and tA and tB:
        com = sorted(set(na) & set(nb))
        ia = [list(na).index(x) for x in com]
        ib = [list(nb).index(x) for x in com]
        _, ra, Ca, ya = tA["tiers"][0]
        _, rb, Cb, yb = tB["tiers"][0]
        Za, Zb = p8.zt(Sa[ra][:, ia]), p8.zt(Sb[rb][:, ib])
        Ca, Cb = p6.zcols(Ca), p6.zcols(Cb)
        sets = {"clinical": (Ca, Cb), "PW": (Za, Zb), "PW+clin": (np.hstack([Za, Ca]), np.hstack([Zb, Cb]))}
        kind = tA["kind"]
        preds = {}
        for alg in algs:
            if kind != "binary" and alg not in ALGS_CONT:
                continue
            for fs, (xa, xb) in sets.items():
                mdl = make_alg(alg, kind)
                try:
                    mdl.fit(xa, ya)
                    p = predict(mdl, kind, xb)
                    thr = youden(ya, predict(mdl, kind, xa)) if kind == "binary" else None
                except Exception:  # noqa: BLE001
                    continue
                preds[(alg, fs)] = p
                m = metrics_binary(yb, p, thr) if kind == "binary" else metrics_cont(yb, p)
                r = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], train=tr, test=te, task=task, alg=alg,
                         features=fs, n_train=len(ya), n_test=len(yb), n_mirna_keys=len(keys), n_pathways=len(com), **m)
                if kind == "binary":
                    au, se, _ = delong(yb, p)
                    r.update(auc_ci_low=au - 1.96 * se, auc_ci_high=au + 1.96 * se)
                rows.append(r)
            if kind == "binary" and (alg, "PW+clin") in preds and (alg, "clinical") in preds:
                dd, se, p = delong(yb, preds[(alg, "PW+clin")], preds[(alg, "clinical")])
                for r in rows:
                    if r["alg"] == alg and r["features"] == "PW+clin":
                        r.update(delong_gain_vs_clinical=dd, delong_p=p)
    p8._save(fn, rows)
    return "ok"


def _job_assoc2(args):
    k, cname = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "assoc", f"{fkey(cfg)}__{cname}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    S, pn = cohort_scores(d, cfg)
    rows = []
    if S is not None:
        for t in d["tasks"]:
            for tname, r_, C, y in t["tiers"]:
                Z = p8.zt(S[r_])
                R = p8.dapply(Z, *p8.dfit(Z, p8.kfor(Z)[0]))[1]
                pt = p8.prep_tier(t["kind"], y, np.column_stack([np.ones(len(y)), C]))
                for ver, F in (("raw", Z), ("specific", R)):
                    z, eff = p6._assoc(F, pt)
                    p = 2 * stats.norm.sf(np.abs(z))
                    q = p8.bh(p)
                    rows += [dict(config=k, cohort=cname, outcome=t["name"], tier=tname, version=ver, pathway=a, z=b, r=c, p=e,
                                  fdr=h, neff=pt["neff"], n=len(y)) for a, b, c, e, h in zip(pn, z, eff, p, q)]
    p8._save(fn, rows)
    return "ok"


def specific_matrix(d, cfg):
    S, pn = cohort_scores(d, cfg)
    if S is None:
        return None, None
    Z = p8.zt(S)
    R = p8.dapply(Z, *p8.dfit(Z, p8.kfor(Z)[0]))[1]
    return R / p8._sd(R), pn


def sig_score(R, pn, sig):
    """Mean of sign x standardised pathway-specific shift over the signature groups present."""
    pos = {p: i for i, p in enumerate(pn)}
    use = [(pos[p], s) for p, s in sig.items() if p in pos]
    if len(use) < 3:
        return None, 0
    return np.mean([s * R[:, i] for i, s in use], axis=0), len(use)


def _job_signature(args):
    """The AD signature fixed in ROSMAP, applied unchanged to GEO brain cohorts and across the ROSMAP cohorts."""
    k = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "signature", f"{fkey(cfg)}.pkl")
    if m9._done(fn):
        return "done"
    sigs = _R["sigs"].get(k, {})
    rows = []
    rng = np.random.default_rng(SEED)
    for sname, (sig, targets) in sigs.items():
        for cname in targets:
            d = _R["D"].get(cname) or _R["GEO"].get(cname)
            if d is None:
                continue
            R, pn = specific_matrix(d, cfg)
            if R is None:
                continue
            sc, nuse = sig_score(R, pn, sig)
            if sc is None:
                continue
            for outc, rows_, y, C in outcomes_for(d):
                s = sc[rows_]
                r = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], signature=sname,
                         signature_size=len(sig), groups_present=nuse, cohort=cname, outcome=outc, n=len(y))
                if set(np.unique(y)) <= {0.0, 1.0}:
                    if not binary_ok(y, 4):
                        continue
                    a, se, _ = delong(y, s)
                    null = np.array([delong(y[rng.permutation(len(y))], s)[0] for _ in range(2000)])
                    r.update(auc=a, auc_ci_low=a - 1.96 * se, auc_ci_high=a + 1.96 * se, p_one_sided=(1 + (null >= a).sum()) / 2001)
                    if C is not None and C.shape[1]:
                        try:
                            import statsmodels.api as smx
                            X = np.column_stack([np.ones(len(y)), (s - s.mean()) / s.std(), p6.zcols(C)])
                            fit = smx.Logit(y, X).fit(disp=0)
                            r.update(or_per_sd_adjusted=float(np.exp(fit.params[1])), p_adjusted=float(fit.pvalues[1]))
                        except Exception:  # noqa: BLE001
                            pass
                else:
                    rho, p = stats.spearmanr(s, y)
                    r.update(spearman=rho, p=p)
                rows.append(r)
    p8._save(fn, rows)
    return "ok"


def outcomes_for(d):
    """(name, rows, y, covariates) of a cohort: ROSMAP tasks (base tier) or a GEO cohort's AD vs control."""
    out = []
    if "tasks" in d:
        for t in d["tasks"]:
            if t["name"] in ("AD_vs_CTRL", "pathAD_vs_pathCTRL", "mmse_lv", "stage_trend"):
                _, rows, C, y = t["tiers"][0]
                out.append((t["name"], rows, y, C))
    else:
        out.append(("AD_vs_CTRL", d["rows_ad"], d["y_ad"], None))
    return out


def _job_explain(args):
    """Logistic / ridge regression on all people: coefficients with person-level bootstrap intervals."""
    k, cname, task, fs = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "explain", f"{fkey(cfg)}__{cname}__{task}__{fs}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    S, pn = cohort_scores(d, cfg)
    t = next((x for x in d["tasks"] if x["name"] == task), None)
    rows = []
    if S is not None and t is not None:
        _, r_, C, y = t["tiers"][0]
        Z = p8.zt(S[r_])
        if fs == "GR":
            kk = p8.kfor(Z)[0]
            G, R = p8.dapply(Z, *p8.dfit(Z, kk))
            F = np.hstack([G / p8._sd(G), R / p8._sd(R)])
            names = [f"AXIS{j + 1}" for j in range(kk)] + list(pn)
        else:
            F, names = Z, list(pn)
        X = np.hstack([F, p6.zcols(C)])
        names = names + list(t["clin_names"][: C.shape[1]]) + [f"clinical_{j}" for j in range(len(t["clin_names"]), C.shape[1])]

        def fit(ix):
            m = make_alg("LR_L2", t["kind"])
            m.fit(X[ix], y[ix])
            return np.ravel(m.coef_)
        b0 = fit(np.arange(len(y)))
        g = d["groups"][r_]
        ug = np.unique(g)
        idx = {u: np.where(g == u)[0] for u in ug}
        rng = np.random.default_rng(SEED)
        B = []
        for _ in range(300):
            pick = rng.choice(ug, len(ug))
            ix = np.concatenate([idx[u] for u in pick])
            if t["kind"] == "binary" and len(np.unique(y[ix])) < 2:
                continue
            B.append(fit(ix))
        B = np.array(B)
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        stab = (np.sign(B) == np.sign(b0)[None, :]).mean(0)
        order = np.argsort(-np.abs(b0))
        rank = np.empty(len(b0), int)
        rank[order] = np.arange(1, len(b0) + 1)
        for j, nm in enumerate(names):
            rows.append(dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname, task=task, features=fs,
                             feature=nm, coefficient=b0[j], ci_low=lo[j], ci_high=hi[j], sign_stability=stab[j], rank=int(rank[j]),
                             ci_excludes_zero=bool(lo[j] > 0 or hi[j] < 0), n=len(y)))
    p8._save(fn, rows)
    return "ok"


def _job_biology2(args):
    """Signature groups: miRNA drivers, whether the pathway signal survives its drivers, models with drivers,
    own-pathway mRNA / protein repression, mediation, metabolites."""
    k, cname = args
    cfg = _R["deep"][k]
    fn = os.path.join(_R["dir"], "biology", f"{fkey(cfg)}__{cname}.pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    top = _R["top"].get(k, {})
    out = dict(drivers=[], survive=[], together=[], construct=[], construct_path=[], mediation=[], metab=[])
    S, pn = cohort_scores(d, cfg)
    if S is None or not top or len(d["blocks"]) != 1:
        p8._save(fn, out)
        return "none"
    pn = list(pn)
    b = d["blocks"][0]
    Wk = m9.block_scores(b, *cfg)[1]
    names = list(_R["G"]["coll_names"][cfg[1]])
    Lx = np.log2(b["Xv"] + 1)
    sd = Lx.std(0)
    Zx = (Lx - Lx.mean(0)) / np.where(sd > 0, sd, 1)
    comp_base = b["Xv"] if cfg[3] in ("SUM", "LOGSUM") else Zx
    tasks = {t["name"]: t for t in d["tasks"]}
    tagc = dict(config=k, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname)
    for outc, plist in top.items():
        t = tasks.get(outc)
        if t is None:
            continue
        _, rows, C, y = t["tiers"][0]
        Z = p8.zt(S[rows])
        R = p8.dapply(Z, *p8.dfit(Z, p8.kfor(Z)[0]))[1]
        R = R / p8._sd(R)
        Cint = np.column_stack([np.ones(len(y)), C])
        pt = p8.prep_tier(t["kind"], y, Cint)
        g = d["groups"][rows]
        for pw in plist:
            if pw not in pn or pw not in names:
                continue
            j = pn.index(pw)
            wcol = Wk[:, names.index(pw)]
            mirs = np.where(wcol != 0)[0]
            if len(mirs) < 2:
                continue
            contrib = comp_base[rows][:, mirs] * wcol[mirs][None, :]
            tot = contrib.sum(1)
            share = np.array([np.cov(contrib[:, m], tot)[0, 1] / max(np.var(tot, ddof=1), 1e-12) for m in range(len(mirs))])
            corrR = p8.corrcols(Zx[rows][:, mirs], R[:, [j]])[:, 0]
            zmir = p6._assoc(Zx[rows][:, mirs], pt)[0]
            zR = p6._assoc(R[:, [j]], pt)[0][0]
            for m in range(len(mirs)):
                out["drivers"].append(dict(tagc, outcome=outc, pathway=pw, mirna=b["keys"][mirs[m]], weight=wcol[mirs[m]],
                                           share_of_score=share[m], corr_with_specific_shift=corrR[m], z_mirna_outcome=zmir[m],
                                           z_pathway_specific=zR))
            o = np.argsort(-np.abs(corrR))
            surv = dict(tagc, outcome=outc, pathway=pw, n_mirnas=len(mirs), z_specific=zR,
                        top_drivers=", ".join(b["keys"][mirs[i]] for i in o[:3]),
                        max_share_one_mirna=float(np.max(np.abs(share))))
            for kk in (1, 3):
                Ck = np.column_stack([Cint, Zx[rows][:, mirs[o[:kk]]]])
                surv[f"z_specific_adjusted_top{kk}_drivers"] = p6._assoc(R[:, [j]], p8.prep_tier(t["kind"], y, Ck))[0][0]
            out["survive"].append(surv)
            drv = Zx[rows][:, mirs[o[:3]]]
            res = {}
            for lab, F in (("pathway", R[:, [j]]), ("driver_mirnas", drv), ("pathway+driver_mirnas", np.column_stack([R[:, j], drv]))):
                _, _, _, FR = cv_run(F, C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
                res[lab] = FR["auc" if t["kind"] == "binary" else "spearman"].mean() if len(FR) else np.nan
            _, _, _, FRc = cv_run(None, C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("clinical",))
            out["together"].append(dict(tagc, outcome=outc, pathway=pw, drivers=surv["top_drivers"],
                                        clinical=FRc["auc" if t["kind"] == "binary" else "spearman"].mean() if len(FRc) else np.nan,
                                        **{f"{a}+clinical": v for a, v in res.items()}))
    for layer in ("mrna", "protein"):
        cv = d.get(f"cv_{layer}")
        if cv is None:
            continue
        cc = construct(d, cfg, S, np.array(pn), cv, keep_path=True)
        if not cc:
            continue
        out["construct"].append(dict(tagc, layer=layer, **{a: v for a, v in cc.items() if a not in ("path", "index")}))
        out["construct_path"] += [dict(tagc, layer=layer, **x) for x in cc["path"]]
        enames, E = cc["index"]
        Ez = p6.zcols(E)
        Es = p8.dapply(Ez, *p8.dfit(Ez, p8.kfor(Ez)[0]))[1]
        pos_cv = {r_: i for i, r_ in enumerate(cv["rows"])}
        for outc, plist in top.items():
            t = tasks.get(outc)
            if t is None:
                continue
            _, rows, C, y = t["tiers"][0]
            sel = np.array([i for i, r_ in enumerate(rows) if r_ in pos_cv])
            if len(sel) < 60:
                continue
            ridx = np.array([pos_cv[rows[i]] for i in sel])
            Z = p8.zt(S[rows[sel]])
            R = p8.dapply(Z, *p8.dfit(Z, p8.kfor(Z)[0]))[1]
            for pw in plist:
                if pw not in list(enames) or pw not in pn:
                    continue
                X = p6.zcols(R[:, [pn.index(pw)]])[:, 0]
                Mv = p6.zcols(Es[ridx][:, [list(enames).index(pw)]])[:, 0]
                out["mediation"].append(dict(tagc, layer=layer, outcome=outc, pathway=pw, **mediation(X, Mv, y[sel], C[sel], t["kind"])))
    met = d.get("metab")
    if met is not None:
        ids = d["indiv"]
        have = np.array([i in met.index for i in ids])
        if have.sum() >= 60:
            Rall, _ = specific_matrix(dict(d), cfg)
            Mm = met.reindex(ids[have]).values
            Cm = np.column_stack([np.ones(have.sum()), d["base_cov"][have]])
            Mr = p8.resid(p6.zcols(Mm), Cm)
            for outc, plist in top.items():
                for pw in plist:
                    if pw not in pn:
                        continue
                    s = p8.resid(Rall[have][:, [pn.index(pw)]], Cm)
                    r_ = p8.corrcols(Mr, s)[:, 0]
                    n = int(have.sum())
                    dfree = n - Cm.shape[1] - 1
                    p = 2 * stats.t.sf(np.abs(r_ * np.sqrt(dfree / np.clip(1 - r_ ** 2, 1e-12, None))), dfree)
                    q = p8.bh(p)
                    o = np.argsort(p)[:10]
                    out["metab"].append(dict(tagc, outcome=outc, pathway=pw, n=n, n_metabolites=Mm.shape[1], n_fdr05=int((q < 0.05).sum()),
                                             top_metabolites="; ".join(f"{met.columns[i]} ({r_[i]:+.2f}, q={q[i]:.2g})" for i in o)))
    p8._save(fn, out)
    return "ok"


# ======================================================================================================== study
class Rosmap2(m9.Rosmap):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs10")
        for s in ("screen", "deep", "perm", "external", "assoc", "biology", "signature", "explain"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION

    def pool(self, fname, jobs, label):
        return self._pool(functools.partial(_run, fname), jobs, label)

    def pool9(self, fname, jobs, label):
        return self._pool(functools.partial(m9._run, fname), jobs, label)

    # ------------------------------------------------------------------------------------------------ load
    def load(self):
        m9.load_layer = load_layer2
        super().load()
        if _DIAG:
            self.tsv(pd.DataFrame(_DIAG), "L0_layer_diagnostics.tsv")
        # identical target-database files: keep one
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
        mt = self.cfg.get("mirtarbase_files", [])
        lab = self.cfg.get("mirtarbase_labels", {})
        note = "; ".join(f"{lab.get(p, '?')} = {os.path.basename(p)}" for p in mt)
        T0 = pd.DataFrame(rows)
        T0["files"] = note
        self.tsv(T0, "S0_target_databases.tsv")
        if drop:
            self.log(f"identical target databases used once: {drop}")

    # ------------------------------------------------------------------------------------------------ integrity
    def integrity(self):
        ns, sa, sn = (next((x for x in self.C if x["short"] == s), None) for s in ("ROSMAP_NS", "ROSMAP_SEQ_all", "ROSMAP_SEQ_new"))
        if ns is None or sa is None or sn is None:
            raise RuntimeError("both ROSMAP platforms are needed")
        idn, ida, idq = (np.asarray([str(v) for v in x["indiv"]], dtype=object) for x in (ns, sa, sn))
        rows = [dict(check="samples / people, NanoString", value=f"{len(idn)} / {len(set(idn))}"),
                dict(check="samples / people, sequencing (all)", value=f"{len(ida)} / {len(set(ida))}"),
                dict(check="people on both platforms (same individualID)", value=int(len(set(idn) & set(ida))))]
        hard = np.isin(idq, idn)
        rows.append(dict(check="SEQ_new people with a NanoString individualID", value=int(hard.sum())))
        Pn, Pq = ns["P"], sn["P"]
        if "projid" in Pn and "projid" in Pq:
            pj = set(Pn.projid.astype(str).str.replace(r"\.0$", "", regex=True)) - {"", "nan"}
            f = Pq.projid.astype(str).str.replace(r"\.0$", "", regex=True).isin(pj).values
            hard |= f
            rows.append(dict(check="SEQ_new people with a NanoString projid", value=int(f.sum())))
        fp = [c for c in ("age_death", "female", "pmi", "braak", "ceradsc", "cogdx", "apoe4", "educ") if c in Pn and c in Pq]
        if len(fp) >= 6:
            A_ = Pn[fp].apply(pd.to_numeric, errors="coerce").round(3)
            B_ = Pq[fp].apply(pd.to_numeric, errors="coerce").round(3)
            kA = set(tuple(np.nan_to_num(r, nan=-999)) for r in A_.values if np.isfinite(r).sum() >= 6)
            f = np.array([np.isfinite(r).sum() >= 6 and tuple(np.nan_to_num(r, nan=-999)) in kA for r in B_.values])
            hard |= f
            rows.append(dict(check=f"SEQ_new people with a NanoString person's exact clinical fingerprint ({', '.join(fp)})", value=int(f.sum())))
        soft = np.zeros(len(idq), bool)
        keys = sorted(set(ns["Lx"].columns) & set(sa["Lx"].columns))
        per_mirna = []
        if len(keys) >= 30:
            Ln, La = ns["Lx"][keys], sa["Lx"][keys]
            R = p8.corrcols(p6.zcols(Ln.values).T, p6.zcols(La.values).T)
            same = idn[:, None] == ida[None, :]
            tr, off = R[same], R[~same]
            auc = p6._auc(np.r_[np.ones(len(tr)), np.zeros(len(off))], np.r_[tr, off])
            thr = np.percentile(off, 99.99)
            br, bc = R.argmax(0), R.argmax(1)
            mutual = np.array([R[br[j], j] > thr and bc[br[j]] == j for j in range(R.shape[1])])
            pair_cols = np.where(np.isin(ida, idn))[0]
            found = np.array([mutual[j] and idn[br[j]] == ida[j] for j in pair_cols])
            sens = float(found.mean()) if len(found) else np.nan
            newc = np.where(np.isin(ida, idq))[0]
            fpr = float(mutual[newc].mean()) if len(newc) else np.nan
            hits = [ida[j] for j in newc if mutual[j]]
            soft = np.isin(idq, hits)
            rows += [dict(check="identity test: same person vs different people, AUC (people on both platforms)", value=round(float(auc), 3)),
                     dict(check="identity test: median r, same person / different people", value=f"{np.median(tr):.3f} / {np.median(off):.3f}"),
                     dict(check="identity test: sensitivity = shared people it recognises (mutual best match above the 99.99th "
                                "percentile of different-people r)", value=round(sens, 3)),
                     dict(check="identity test: SEQ_new people it flags (people on one platform only; ID checks say none is shared)",
                          value=f"{int(soft.sum())} of {len(idq)} ({100 * soft.mean():.1f}%)"),
                     dict(check="identity test: flag rate among SEQ_new people", value=round(fpr, 4))]
            both = [i for i in idn if i in set(ida)]
            ia = [list(ida).index(i) for i in both]
            inn = [list(idn).index(i) for i in both]
            for kk in keys:
                rho = stats.spearmanr(Ln[kk].values[inn], La[kk].values[ia])[0]
                per_mirna.append(dict(mirna=kk, crossplatform_spearman_same_people=rho,
                                      mean_log_NanoString=float(Ln[kk].mean()), mean_log_sequencing=float(La[kk].mean())))
        dxn = ns["P"].dx.astype(str).values
        dxq = sn["P"].dx.astype(str).values
        for r in per_mirna:
            kk = r["mirna"]
            for lab, L_, dx in (("NS", ns["Lx"], dxn), ("SEQ_new", sn["Lx"], dxq)):
                if kk in L_:
                    a, c = L_[kk].values[dx == "AD"], L_[kk].values[dx == "CTRL"]
                    t_, p_ = stats.ttest_ind(a, c, equal_var=False)
                    r[f"AD_t_{lab}"], r[f"AD_p_{lab}"] = t_, p_
        if per_mirna:
            I3 = pd.DataFrame(per_mirna)
            I3["AD_same_direction"] = np.sign(I3.AD_t_NS) == np.sign(I3.AD_t_SEQ_new)
            self.tsv(I3, "I3_per_mirna_crossplatform.tsv")
            sig = I3[(I3.AD_p_NS < 0.05) | (I3.AD_p_SEQ_new < 0.05)]
            bothsig = I3[(I3.AD_p_NS < 0.05) & (I3.AD_p_SEQ_new < 0.05)]
            rows += [dict(check="miRNAs measured on both platforms", value=len(I3)),
                     dict(check="per-miRNA cross-platform Spearman over the shared people: median (IQR)",
                          value=f"{I3.crossplatform_spearman_same_people.median():.2f} ({I3.crossplatform_spearman_same_people.quantile(.25):.2f} to "
                                f"{I3.crossplatform_spearman_same_people.quantile(.75):.2f})"),
                     dict(check="miRNAs with cross-platform Spearman > 0.5", value=int((I3.crossplatform_spearman_same_people > 0.5).sum())),
                     dict(check="AD vs control effect of single miRNAs: same direction NS vs SEQ_new (of those p < 0.05 in either)",
                          value=f"{int(sig.AD_same_direction.sum())} of {len(sig)} (binomial p = "
                                f"{stats.binomtest(int(sig.AD_same_direction.sum()), max(len(sig), 1), 0.5, alternative='greater').pvalue:.2g})"),
                     dict(check="miRNAs AD-associated (p < 0.05) on both platforms, same direction",
                          value=int(bothsig.AD_same_direction.sum()))]
        rows.append(dict(check="SEQ_new people removed from the main cohort (ID / projid / fingerprint)", value=int(hard.sum())))
        rows.append(dict(check="SEQ_new_strict also removes every person the identity test flags", value=int((soft & ~hard).sum())))
        self.tsv(pd.DataFrame(rows), "I1_cohort_integrity.tsv")
        self.log("integrity: " + "; ".join(f"{r['check']}: {r['value']}" for r in rows))
        self.seq_new_keep = ~hard
        self.seq_new_strict_keep = ~(hard | soft)
        self.summary["integrity"] = {r["check"]: r["value"] for r in rows}

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        super().prepare()
        sn = next(x for x in self.C if x["short"] == "ROSMAP_SEQ_new")
        keep = getattr(self, "seq_new_strict_keep", None)
        kpos = {kk: int(i) for kk, i in zip(self.D["SEQ_new"]["blocks"][0]["keys"], self.D["SEQ_new"]["blocks"][0]["kidx"])}
        if keep is not None and getattr(self, "make_strict", True):
            self._make_strict(sn, keep, kpos)
        self._make_geo()

    def _make_strict(self, sn, keep, kpos):
        d = self._cohort("SEQ_new_strict", [(sn["X"][keep], sn["P"][keep], np.asarray(sn["indiv"])[keep], "sequencing")])
        X, rows = d.pop("raw_blocks")[0]
        X = X[[c for c in X.columns if c in kpos]]
        d["blocks"] = [dict(rows=np.asarray(rows), Xv=X.values.astype(np.float64), kidx=np.array([kpos[c] for c in X.columns]), keys=list(X.columns))]
        d["keys"] = list(X.columns)
        d["cv_mrna"] = self._layer_cv(d, self._L, rnaseq=True)
        d["cv_protein"] = self._layer_cv(d, self.prot, rnaseq=False)
        d["cv"] = d["cv_mrna"]
        d["metab"] = self.metab
        self.D["SEQ_new_strict"] = d

    def _make_geo(self):
        geo = {}
        for x in self.C:
            if x["short"] not in GEO_BRAIN:
                continue
            Xg = x["X"].reset_index(drop=True)
            Xg = Xg[[c for c in Xg.columns if c in self.kpos_all]]
            if x.get("y") is not None:
                yy = np.asarray(x["y"], float)
            else:
                dxg = x["P"].dx.astype(str).values if x.get("P") is not None and "dx" in x["P"] else np.array([""] * len(Xg))
                yy = np.where(dxg == "AD", 1.0, np.where(dxg == "CTRL", 0.0, np.nan))
            m = np.isfinite(yy)
            if m.sum() < 8 or len(Xg.columns) < 30:
                continue
            geo[x["short"]] = dict(name=x["short"], n=len(Xg), blocks=[dict(rows=np.arange(len(Xg)), Xv=Xg.values.astype(np.float64),
                                                                        kidx=np.array([self.kpos_all[c] for c in Xg.columns]), keys=list(Xg.columns))],
                                   rows_ad=np.where(m)[0], y_ad=yy[m])
        self.GEO = geo
        _R.update(dir=self.J, GEO=geo, D=self.D)
        geo_txt = ", ".join("%s(%d)" % (gk, gv["n"]) for gk, gv in geo.items()) or "none"
        self.log(f"GEO brain cohorts for the signature: {geo_txt}")

    # ------------------------------------------------------------------------------------------------ selection
    def screen(self):
        m9.Rosmap.screen(self)
        S = pd.read_csv(os.path.join(self.T, "S1_screen_all_combinations.tsv"), sep="\t")
        disc, val = "NS_AD_vs_CTRL_PW+clin", "SEQ_new_AD_vs_CTRL_PW+clin"
        S["mean_both"] = S[[disc, val]].mean(1)
        cols = ["T", "collection", "W", "method"]
        sel = {}

        def best(g, c):
            g = g[g[c].notna()]
            return tuple(g.loc[g[c].idxmax(), cols]) if len(g) else None
        sel["overall best (NanoString discovery)"] = best(S, disc)
        for lv, g in S.groupby("method"):
            sel[f"best scoring method {lv} (NanoString discovery)"] = best(g, disc)
        sel["reference (phase 7)"] = self.ref
        for lv, g in S.groupby("collection"):
            sel[f"best collection {lv} (NanoString discovery)"] = best(g, disc)
        sel["best by mean of both cohorts (uses validation data)"] = best(S, "mean_both")
        sel["overall best (sequencing discovery)"] = best(S, val)
        deep, why = {}, {}
        for reason, c in sel.items():
            if c is None:
                continue
            deep.setdefault(key(c), tuple(c))
            why.setdefault(key(c), []).append(reason)
        self.deep = deep
        self.full = [k for k in deep if any(w.startswith(("overall best (NanoString", "best scoring method", "reference")) for w in why[k])]
        self.overall = key(sel["overall best (NanoString discovery)"])
        out = []
        for k, c in deep.items():
            r = S[(S["T"] == c[0]) & (S.collection == c[1]) & (S.W == c[2]) & (S.method == c[3])]
            out.append(dict(config=k, T=c[0], collection=c[1], W=c[2], method=c[3], why="; ".join(why[k]), depth="full" if k in self.full else "core",
                            **({a: r[a].iloc[0] for a in r.columns if a not in cols} if len(r) else {})))
        self.tsv(pd.DataFrame(out), "S3_selected_combinations.tsv")
        # discovery -> validation: the rank of every combination, and how optimistic the discovery winner is
        S["rank_NS"] = S[disc].rank(ascending=False)
        S["rank_SEQ"] = S[val].rank(ascending=False)
        opt = []
        for fac in ("all", "method", "collection", "T", "W"):
            grp = [("all", S)] if fac == "all" else list(S.groupby(fac))
            for lv, g in grp:
                g = g.dropna(subset=[disc, val])
                if not len(g):
                    continue
                w = g.loc[g[disc].idxmax()]
                opt.append(dict(factor=fac, level=lv, n=len(g), winner=key(tuple(w[cols])), winner_NS=w[disc], winner_SEQ=w[val],
                                median_SEQ=g[val].median(), winner_SEQ_percentile=float((g[val] <= w[val]).mean()),
                                spearman_NS_vs_SEQ=stats.spearmanr(g[disc], g[val])[0] if len(g) > 3 else np.nan))
        self.tsv(pd.DataFrame(opt), "S4_discovery_to_validation.tsv")
        _R["deep"] = deep
        self.log(f"in depth: {len(deep)} combinations ({len(self.full)} full)")

    # ------------------------------------------------------------------------------------------------ models
    def deep_models(self):
        jobs = []
        for k in self.deep:
            full = k in self.full
            for cname in ("NS", "SEQ_new"):
                for t in self.D[cname]["tasks"]:
                    if full:
                        jobs.append((k, cname, t["name"], ALGS_BIN, CORE))
                    elif t["name"] in MAIN4:
                        jobs.append((k, cname, t["name"], CORE, None))
            if full:
                for cname in [c for c in ("NS_excl", "SEQ_all", "POOLED", "SEQ_new_strict") if c in self.D]:
                    for t in self.D[cname]["tasks"]:
                        if t["name"] in MAIN4:
                            jobs.append((k, cname, t["name"], LIGHT, None))
        jobs.sort(key=lambda j: (j[1] not in ("POOLED",), len(j[3]) < 10))
        self.pool("_job_deep2", jobs, "model panel")
        perm = [(k, c, t) for k in self.full for c in ("NS", "SEQ_new") for t in ("AD_vs_CTRL", "mmse_lv")]
        self.pool("_job_perm", perm, "permutations")
        ext = [(k, a, b, t, LIGHT) for k in self.deep for a, b in (("NS", "SEQ_new"), ("SEQ_new", "NS"), ("NS_excl", "SEQ_new"))
               for t in (MAIN4 if k in self.full else ("AD_vs_CTRL", "mmse_lv"))]
        self.pool("_job_external2", ext, "external validation")
        exp = [(k, c, t, fs) for k in self.full for c in ("NS", "SEQ_new") for t in ("AD_vs_CTRL", "mmse_lv") for fs in ("PW", "GR")]
        self.pool("_job_explain", exp, "coefficients")

    # ------------------------------------------------------------------------------------------------ associations, signature
    def associations(self):
        self.pool("_job_assoc2", [(k, c) for k in self.deep for c in ("NS", "SEQ_new", "NS_excl", "SEQ_all", "SEQ_new_strict") if c in self.D],
                  "associations")
        A = []
        for f in glob.glob(os.path.join(self.J, "assoc", "*.pkl")):
            A += pd.read_pickle(f)
        A = pd.DataFrame(A)
        if not len(A):
            return
        self.tsv(A, "A1_associations_per_group.tsv.gz")
        rows, summ = [], []
        for (k, outc, tier, ver), g in A[A.cohort.isin(["NS", "SEQ_new"])].groupby(["config", "outcome", "tier", "version"]):
            a = g[g.cohort == "NS"].set_index("pathway")
            b = g[g.cohort == "SEQ_new"].set_index("pathway")
            com = a.index.intersection(b.index)
            if len(com) < 5:
                continue
            a, b = a.loc[com], b.loc[com]
            ra, rb = np.tanh(a.z / np.sqrt(a.neff)), np.tanh(b.z / np.sqrt(b.neff))
            fa, fb = np.arctanh(ra.clip(-0.999, 0.999)), np.arctanh(rb.clip(-0.999, 0.999))
            va, vb = 1 / a.neff, 1 / b.neff
            fe = (fa / va + fb / vb) / (1 / va + 1 / vb)
            zfe = fe / np.sqrt(1 / (1 / va + 1 / vb))
            same = np.sign(a.z.values) == np.sign(b.z.values)
            re_ = [p8.random_effects([x, y], [u, v]) for x, y, u, v in zip(fa, fb, va, vb)]
            M = pd.DataFrame(dict(config=k, outcome=outc, tier=tier, version=ver, pathway=com, z_NS=a.z.values, z_SEQ=b.z.values,
                                  p_NS=a.p.values, p_SEQ=b.p.values, fdr_NS=a.fdr.values, fdr_SEQ=b.fdr.values, same_sign=same,
                                  pooled_r_fixed=np.tanh(fe.values), z_fixed=zfe.values, p_fixed=2 * stats.norm.sf(np.abs(zfe.values)),
                                  I2=[x[3] for x in re_], z_random=[x[1] for x in re_]))
            M["fdr_fixed"] = p8.bh(M.p_fixed.values)
            M["both_fdr_same_sign"] = (M.fdr_NS < 0.05) & (M.fdr_SEQ < 0.05) & M.same_sign
            M["replicated"] = ((M.fdr_NS < 0.05) & M.same_sign & (M.p_SEQ < 0.05)) | ((M.fdr_SEQ < 0.05) & M.same_sign & (M.p_NS < 0.05))
            rows.append(M)
            hit = M.fdr_NS < 0.05
            n = int(hit.sum())
            ks = int((hit & M.same_sign).sum())
            exp = n * 0.5 * (M.p_SEQ < 0.05).mean()
            obs = int((hit & M.same_sign & (M.p_SEQ < 0.05)).sum())
            hitB = M.fdr_SEQ < 0.05
            expB = int(hitB.sum()) * 0.5 * (M.p_NS < 0.05).mean()
            obsB = int((hitB & M.same_sign & (M.p_NS < 0.05)).sum())
            summ.append(dict(config=k, outcome=outc, tier=tier, version=ver, n_groups=len(M), rho_z=stats.spearmanr(M.z_NS, M.z_SEQ)[0],
                             fdr_hits_NS=n, same_sign_of_NS_hits=ks,
                             p_sign_NS_hits=stats.binomtest(ks, n, 0.5, alternative="greater").pvalue if n else np.nan,
                             NS_hits_replicated=obs, expected_by_chance=exp,
                             p_replication=stats.binomtest(obs, n, min(max(exp / n, 1e-9), 1), alternative="greater").pvalue if n else np.nan,
                             fdr_hits_SEQ=int(hitB.sum()), SEQ_hits_replicated=obsB, expected_by_chance_SEQ=expB,
                             both_fdr_same_sign=int(M.both_fdr_same_sign.sum()), meta_fdr_hits=int((M.fdr_fixed < 0.05).sum())))
        M = pd.concat(rows)
        self.tsv(M, "A2_replication_and_meta.tsv.gz")
        self.tsv(pd.DataFrame(summ), "A3_replication_summary.tsv")
        # signatures and the groups for the biology step
        sigs, top = {}, {}
        for k in self.deep:
            g = M[(M.config == k) & (M.version == "specific") & (M.tier == "base")]
            s = {}
            for outc in ("AD_vs_CTRL", "mmse_lv", "stage_trend", "pathAD_vs_pathCTRL"):
                h = g[(g.outcome == outc)]
                pick = h[h.both_fdr_same_sign]
                if len(pick) < 5:
                    pick = h[h.replicated]
                top.setdefault(k, {})[outc] = list(pick.sort_values("p_fixed").pathway)[:25]
                if outc == "AD_vs_CTRL":
                    full = {p: float(np.sign(z)) for p, z in zip(pick.pathway, pick.z_NS)}
                    a = h[h.fdr_NS < 0.05]
                    b = h[h.fdr_SEQ < 0.05]
                    s["ROSMAP both cohorts"] = (full, list(self.GEO))
                    s["NanoString only"] = ({p: float(np.sign(z)) for p, z in zip(a.pathway, a.z_NS)}, ["SEQ_new", "SEQ_new_strict"] + list(self.GEO))
                    s["sequencing only"] = ({p: float(np.sign(z)) for p, z in zip(b.pathway, b.z_SEQ)}, ["NS", "NS_excl"] + list(self.GEO))
            sigs[k] = s
        self.sig_tables = sigs
        _R["sigs"] = sigs
        _R["top"] = top
        lst = []
        for k, s in sigs.items():
            for nm, (sig, _) in s.items():
                lst += [dict(config=k, signature=nm, pathway=p, sign=v) for p, v in sig.items()]
        if lst:
            self.tsv(pd.DataFrame(lst), "X0_signatures.tsv")
        self.pool("_job_signature", list(self.deep), "signature tests")

    def biology(self):
        ks = [k for k in self.full]
        self.pool("_job_biology2", [(k, c) for k in ks for c in ("NS", "SEQ_new")], "biology")

    def reliability(self):
        cfg = self.deep[self.overall]
        rows, drop = [], []
        for cname in ("NS", "SEQ_new"):
            d = self.D[cname]
            S, pn = cohort_scores(d, cfg)
            if S is None:
                continue
            tag = dict(config=self.overall, cohort=cname)
            d2 = dict(d, tasks8=[dict(t, tiers=[t["tiers"][0]]) for t in d["tasks"] if t["name"] in ("AD_vs_CTRL", "mmse_lv")])
            p8._G8["cap"] = 5000
            rows += p8.clinical_overlap(d2, S, pn, tag)
            drop += p8.drop_one(d2, S, tag)
        if rows:
            self.tsv(pd.DataFrame(rows), "K1_clinical_and_technical_variables_vs_scores.tsv")
        if drop:
            self.tsv(pd.DataFrame(drop), "K3_drop_one_clinical_variable.tsv")

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        acc = {a: [] for a in ("rows", "strata", "common", "leak", "perm", "repeats")}
        for sub in ("deep", "perm"):
            for f in glob.glob(os.path.join(self.J, sub, "*.pkl")):
                o = pd.read_pickle(f)
                for a in acc:
                    acc[a] += o.get(a, [])
        if acc["rows"]:
            M = pd.concat(acc["rows"], ignore_index=True)
            self.tsv(M, "M1_models_all_metrics.tsv.gz")
            self.M = M
            self.tsv(M[(M.alg == "LR_L2") & (M.tier == "base")], "M4_overlap_versions_LR.tsv")
            b = M[(M.tier == "base") & (M.features == "PW+clin") & M.cohort.isin(["NS", "SEQ_new"])]
            keyc = "pooled_auc"
            best = []
            for (k, c, t), g in b.groupby(["config", "cohort", "task"]):
                col = keyc if g.kind.iloc[0] == "binary" else "pooled_spearman"
                g = g[g[col].notna()]
                if len(g):
                    w = g.loc[g[col].idxmax()]
                    best.append(dict(config=k, cohort=c, task=t, best_algorithm=w.alg, best_value=w[col],
                                     LR_value=g[g.alg == "LR_L2"][col].iloc[0] if (g.alg == "LR_L2").any() else np.nan))
            self.tsv(pd.DataFrame(best), "M2_best_algorithm_per_task.tsv")
        if acc["repeats"]:
            self.tsv(pd.concat(acc["repeats"], ignore_index=True), "M1b_repeated_cv.tsv.gz")
        for a, nm in (("perm", "M3_permutation_tests.tsv"), ("strata", "M6_strata.tsv"), ("common", "M5_commonality.tsv"),
                      ("leak", "I2_fold_leak_check.tsv")):
            if acc[a]:
                self.tsv(pd.DataFrame(acc[a]), nm)
        if acc["leak"]:
            self.summary["people_in_train_and_test_max"] = int(pd.DataFrame(acc["leak"]).people_in_train_and_test.max())
        for sub, nm in (("external", "M7_external_validation.tsv"), ("signature", "X1_signature_tests.tsv"),
                        ("explain", "E1_coefficients_bootstrap.tsv.gz")):
            rows = []
            for f in glob.glob(os.path.join(self.J, sub, "*.pkl")):
                rows += pd.read_pickle(f)
            if rows:
                self.tsv(pd.DataFrame(rows), nm)
                if sub == "explain":
                    E = pd.DataFrame(rows)
                    ag = []
                    for (k, t, fs), g in E.groupby(["config", "task", "features"]):
                        a = g[g.cohort == "NS"].set_index("feature").coefficient
                        b_ = g[g.cohort == "SEQ_new"].set_index("feature").coefficient
                        com = [x for x in a.index.intersection(b_.index) if not x.startswith(("AXIS", "age", "female", "pmi", "clinical", "braak", "cerad"))]
                        if len(com) > 5:
                            r, p = stats.spearmanr(a[com], b_[com])
                            stab = g[g.ci_excludes_zero & ~g.feature.str.startswith(("age", "female", "pmi", "clinical"))]
                            ag.append(dict(config=k, task=t, features=fs, n_groups=len(com), spearman_coef_NS_vs_SEQ=r, p=p,
                                           groups_ci_excludes_zero_both=int(len(set(stab[stab.cohort == "NS"].feature) & set(stab[stab.cohort == "SEQ_new"].feature)))))
                    if ag:
                        self.tsv(pd.DataFrame(ag), "E2_coefficient_agreement.tsv")
        B = {a: [] for a in ("drivers", "survive", "together", "construct", "construct_path", "mediation", "metab")}
        for f in glob.glob(os.path.join(self.J, "biology", "*.pkl")):
            o = pd.read_pickle(f)
            for a in B:
                B[a] += o.get(a, [])
        for a, nm in (("drivers", "B1_mirna_drivers.tsv.gz"), ("survive", "B1b_pathway_signal_beyond_drivers.tsv"),
                      ("together", "B2_pathway_plus_driver_models.tsv"), ("construct", "B3_own_pathway_repression_mrna_protein.tsv"),
                      ("construct_path", "B3b_own_pathway_repression_per_group.tsv.gz"), ("mediation", "B4_mediation.tsv"),
                      ("metab", "B5_metabolites.tsv")):
            if B[a]:
                D = pd.DataFrame(B[a])
                if a == "mediation" and "p_indirect" in D:
                    D["fdr_indirect"] = p8.bh(D.p_indirect.values)
                self.tsv(D, nm)

    # ------------------------------------------------------------------------------------------------ figures, report
    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        T = self.T
        p = os.path.join(T, "S1_screen_all_combinations.tsv")
        if os.path.exists(p):
            S = pd.read_csv(p, sep="\t")
            a, b = "NS_AD_vs_CTRL_PW+clin", "SEQ_new_AD_vs_CTRL_PW+clin"
            fig, ax = plt.subplots(figsize=(3.6, 3.3))
            for m, mk in zip(METHODS, "osD^v"):
                g = S[S.method == m]
                ax.scatter(g[a], g[b], s=5, marker=mk, alpha=0.5, label=m)
            ax.set_xlabel("AD vs control AUC, NanoString (discovery)")
            ax.set_ylabel("AD vs control AUC, sequencing (validation)")
            ax.set_title(f"{len(S)} combinations, Spearman r = {stats.spearmanr(S[a], S[b], nan_policy='omit')[0]:.2f}", loc="left")
            ax.legend(frameon=False, markerscale=2)
            fig.savefig(os.path.join(self.F, "F1_discovery_vs_validation.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        if hasattr(self, "M"):
            M = self.M[(self.M.task == "AD_vs_CTRL") & (self.M.tier == "base") & (self.M.features == "PW+clin") & (self.M.alg == "LR_L2")
                       & self.M.cohort.isin(["NS", "SEQ_new"])]
            if len(M):
                ks = list(dict.fromkeys(M.config))
                fig, ax = plt.subplots(figsize=(7.2, 0.35 * len(ks) + 1.2))
                for off, c, col in ((-0.15, "NS", "#1F3F73"), (0.15, "SEQ_new", "#C27C0E")):
                    g = M[M.cohort == c].set_index("config").reindex(ks)
                    ax.errorbar(g.pooled_auc, np.arange(len(ks)) + off, xerr=[g.pooled_auc - g.auc_ci_low, g.auc_ci_high - g.pooled_auc],
                                fmt="o", ms=3, color=col, lw=0.8, label=c)
                ax.set_yticks(range(len(ks)))
                ax.set_yticklabels([k.replace("|", " | ") for k in ks])
                ax.set_xlabel("AD vs control AUC, pathways + clinical, LR (95% CI)")
                ax.legend(frameon=False, loc="lower right")
                fig.savefig(os.path.join(self.F, "F2_selected_combinations.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(T, "A2_replication_and_meta.tsv.gz")
        if os.path.exists(p):
            A = pd.read_csv(p, sep="\t")
            A = A[(A.config == self.overall) & (A.outcome == "AD_vs_CTRL") & (A.tier == "base")]
            if len(A):
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
                for ax, ver in zip(axs, ("raw", "specific")):
                    g = A[A.version == ver]
                    ax.scatter(g.z_NS, g.z_SEQ, s=6, alpha=0.6, c=np.where(g.both_fdr_same_sign, "#B2182B", "#5B8DB8"), edgecolor="none")
                    ax.axhline(0, color="#BBBBBB", lw=0.6)
                    ax.axvline(0, color="#BBBBBB", lw=0.6)
                    ax.set_title(f"{'pathway score' if ver == 'raw' else 'pathway-specific shift'}: r = {stats.spearmanr(g.z_NS, g.z_SEQ)[0]:.2f}, "
                                 f"both FDR < 0.05 = {int(g.both_fdr_same_sign.sum())}", loc="left")
                    ax.set_xlabel("AD association, NanoString (z)")
                axs[0].set_ylabel("AD association, sequencing (z)")
                fig.savefig(os.path.join(self.F, "F3_replication.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(T, "X1_signature_tests.tsv")
        if os.path.exists(p):
            X = pd.read_csv(p, sep="\t")
            X = X[(X.config == self.overall) & (X.outcome == "AD_vs_CTRL") & X.auc.notna()]
            if len(X):
                X = X.assign(lab=X.signature + " -> " + X.cohort)
                fig, ax = plt.subplots(figsize=(5.5, 0.35 * len(X) + 1))
                ax.errorbar(X.auc, range(len(X)), xerr=[X.auc - X.auc_ci_low, X.auc_ci_high - X.auc], fmt="o", ms=3, color="#1F3F73", lw=0.8)
                ax.axvline(0.5, color="#9A9A9A", ls="--", lw=0.8)
                ax.set_yticks(range(len(X)))
                ax.set_yticklabels([f"{a} (n={n})" for a, n in zip(X.lab, X.n)])
                ax.set_xlabel("AD vs control AUC of the fixed signature (95% CI)")
                fig.savefig(os.path.join(self.F, "F4_signature_tests.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)

    def report(self):
        L = [f"# miRBurden ROSMAP study, run 2 (v{VERSION})", "", "```", json.dumps(PLAN10, indent=1), "```", "", "## Steps", ""]
        L += [f"- {a}: {v}" for a, v in self.summary.get("steps", {}).items()]
        L += ["", "```", json.dumps({a: v for a, v in self.summary.items() if a != "steps"}, indent=1, default=str), "```"]
        for nm in ("I1_cohort_integrity.tsv", "S0_target_databases.tsv", "L0_layer_diagnostics.tsv", "C0_cohorts.tsv",
                   "S3_selected_combinations.tsv", "S4_discovery_to_validation.tsv", "M3_permutation_tests.tsv",
                   "A3_replication_summary.tsv", "X1_signature_tests.tsv", "E2_coefficient_agreement.tsv",
                   "B1b_pathway_signal_beyond_drivers.tsv", "B3_own_pathway_repression_mrna_protein.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                L += ["", f"## {nm}", "", "```", pd.read_csv(p, sep="\t").head(60).round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_rosmap2.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_rosmap2.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.step("load", self.load)
        self.step("integrity", self.integrity)
        self.step("prepare", self.prepare)
        if hasattr(self, "configs"):
            self.step("screen", self.screen)
            if hasattr(self, "deep"):
                self.step("model_panel", self.deep_models)
                self.step("associations_and_signature", self.associations)
                self.step("biology", self.biology)
                self.step("reliability", self.reliability)
            self.step("collect", self.collect)
            self.step("figures", self.figures)
        self.step("report", self.report)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# keys_all positions are needed for the GEO cohorts; record them in m9's prepare
_orig_prepare = m9.Rosmap.prepare


def _prepare_with_kpos(self):
    _orig_prepare(self)
    kp = {}
    for d in self.D.values():
        for b in d["blocks"]:
            kp.update({kk: int(i) for kk, i in zip(b["keys"], b["kidx"])})
    self.kpos_all = kp


m9.Rosmap.prepare = _prepare_with_kpos


# ======================================================================================================== self-test
def selftest10(out, log):
    os.makedirs(out, exist_ok=True)
    res = {f"rosmap9_{a}": v for a, v in m9.selftest9(os.path.join(out, "rosmap9"), lambda *a: None).items() if isinstance(v, bool)}
    rng = np.random.default_rng(10)
    # sample matching: suffixes, projid with ".0", an ID table in another file
    od = os.path.join(out, "omics")
    os.makedirs(os.path.join(od, "proteomics"), exist_ok=True)
    P = pd.DataFrame(dict(individualID=[f"R{i:07d}" for i in range(80)], projid=[str(1000 + i) for i in range(80)]))
    samples = [f"b{i // 10:02d}.{126 + i % 10}N" for i in range(80)]
    M = pd.DataFrame(rng.normal(size=(60, 80)), columns=samples)
    M.insert(0, "protein", [f"GENE{j}|P{j:05d}" for j in range(60)])
    M.to_csv(os.path.join(od, "proteomics", "C2.matrix.csv"), index=False)
    pd.DataFrame(dict(SampleID=[f"ROSMAP_{s}" for s in samples], projid=[f"{1000 + i}.0" for i in range(80)])).to_csv(
        os.path.join(od, "proteomics", "traits.csv"), index=False)
    _DIAG.clear()
    X = load_layer2(os.path.join(od, "proteomics"), P, None, "proteomics", lambda *a: None)
    res["omics_matching_suffix_and_projid"] = bool(X is not None and X.shape == (80, 60) and X.index[5] == "R0000005"
                                                   and abs(X.loc["R0000005", "GENE3"] - M.iloc[3, 6]) < 1e-5)
    # identical target databases detected by content (order of rows does not matter)
    a = pd.DataFrame(dict(mkey=["m1", "m2", "m3"], gene=["A", "B", "C"]))
    h = lambda df: hashlib.sha1("\n".join(sorted(df.mkey.astype(str) + "\t" + df.gene.astype(str))).encode()).hexdigest()  # noqa: E731
    res["identical_sources_detected"] = bool(h(a) == h(a.iloc[::-1]) and h(a) != h(a.iloc[:2]))
    # signature score: planted direction recovered
    R = rng.normal(size=(200, 10))
    y = (R[:, 0] - R[:, 1] + rng.normal(0, 1, 200) > 0).astype(float)
    sc, n = sig_score(R, [f"P{i}" for i in range(10)], {"P0": 1.0, "P1": -1.0, "P2": 1.0})
    res["signature_score"] = bool(n == 3 and delong(y, sc)[0] > 0.7)
    res = {a: bool(v) for a, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_rosmap2.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"ROSMAP run-2 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        return 0 if selftest10(args.out, mb.Log(os.path.join(args.out, "selftest_rosmap2.log")))["passed"] else 2
    if args.cmd == "fetch":
        m9.fetch9(args.project, mb.Log())
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_rosmap2")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_rosmap2.log"))
    log(f"miRBurden ROSMAP study run 2, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_rosmap2")
    for ov in ("config_phase2_overrides.json", "config_rosmap_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_rosmap2.json"), "w") as fh:
        json.dump(dict(PLAN10, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Rosmap2(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
