#!/usr/bin/env python
"""miRBurden ROSMAP study (phase 9): person-level miRNA pathway scores in the ROSMAP brain cohorts.

One score per person per gene group, built from the person's miRNA profile, the miRNA-target links of a database and a
gene weight. Everything below is compared, inside ROSMAP only:

  target databases   every miRTarBase version present (strong evidence / all evidence) and DIANA-TarBase (all, high
                     and low throughput, neural), plus the miRTarBase x TarBase consensus
  gene groups        KEGG, GO biological process / molecular function / cellular component, Recon3D and Human-GEM
                     metabolic subsystems
  gene weights       uniform, brain expression, LOEUF constraint, CRISPRi neuron survival, AD prior genes, engagement
  scoring methods    SUM (phase 1-8), LOGSUM (saturating repression per gene), ZSUM (miRNAs on a common scale, weighted
                     by the share of the group they target), ZIDF (ZSUM weighted by how specifically each miRNA targets
                     the group), PLAGE (first principal component of the group's targeting miRNAs)
  cohorts            NanoString (all; without the people also sequenced), small RNA-seq (all; without the NanoString
                     people), and both platforms pooled with every person's samples kept in one fold

Design: the screen ranks every combination by 10-fold cross-validation in the NanoString cohort (discovery). The chosen
combination is then evaluated unchanged in the sequencing cohort of different people (validation), and in a model
trained on one cohort and applied to the other. Every fold split keeps all samples of a person in the same fold and is
checked. Individual-level results stay in results/private_phase9 and never enter the archive.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import glob
import io
import json
import os
import re
import sys
import time
import traceback
import warnings
import zipfile
import zlib

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402
import mirburden8 as p8  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "9.0.0"
SEED = 20261219
COLLS = ["KEGG", "GOBP", "GOMF", "GOCC", "RECON3D", "HUMANGEM"]
WEIGHTS = ["UNIFORM", "EXPRESSION", "CONSTRAINT", "CRISPR", "PRIOR", "ENGAGEMENT"]
METHODS = ["SUM", "LOGSUM", "ZSUM", "ZIDF", "PLAGE"]
EXTRA_LIBS = {"GOMF": [("enrichr", "GO_Molecular_Function_2025"), ("enrichr", "GO_Molecular_Function_2023"), ("msigdb", "c5.go.mf")],
              "GOCC": [("enrichr", "GO_Cellular_Component_2025"), ("enrichr", "GO_Cellular_Component_2023"), ("msigdb", "c5.go.cc")]}
COG = ("AD_vs_CTRL", "MCI_vs_CTRL", "AD_vs_MCI", "stage_trend", "mmse_lv")
SCREEN_TASKS = ("AD_vs_CTRL", "mmse_lv")
MAIN_TASKS = ("AD_vs_CTRL", "MCI_vs_CTRL", "AD_vs_MCI", "stage_trend", "pathAD_vs_pathCTRL", "mmse_lv", "braak",
              "cerad_path", "resilience_mmse_given_pathology")
SYN = {"proteomics": "syn21266454", "metabolomics": "syn26401311", "biospecimen": "syn21323366"}
PLAN9 = {
    "version": VERSION, "seed": SEED,
    "score_methods": {
        "SUM": "S_iP = sum_m x_im W_mP, W_mP = sum_{g in P} w_g T_mg (linear miRNA abundance; phases 1-8)",
        "LOGSUM": "S_iP = sum_{g in P} w_g log(1 + u_ig / median_i u_ig), u_ig = sum_m x_im T_mg (repression saturates per gene)",
        "ZSUM": "S_iP = sum_m z_im c_mP, z = per-miRNA standardised log2 abundance (label-free), c_mP = weighted share of P "
                "targeted by m (removes the dominance of the most abundant miRNAs)",
        "ZIDF": "as ZSUM with c_mP x log2(1 + enrichment of P among m's targets) (miRNAs that target P specifically count more)",
        "PLAGE": "first principal component of the z-scored miRNAs targeting P, each scaled by sqrt(c_mP); sign set to agree with ZSUM"},
    "usable_group": ">= 5 targeted genes with non-zero weight and >= 2 targeting miRNAs",
    "folds": "10-fold; stratified by outcome; all samples of a person in one fold (StratifiedGroupKFold / grouped "
             "outcome-sorted blocks); every split checked for shared people",
    "feature_handling": "asinh(score / training median |score|), z-score with training mean and sd; shared axes / "
                        "pathway-specific parts fitted on training folds only; no outcome-based feature selection",
    "screen": "every target database x gene-group collection x weight x scoring method; LR (L2, C = 1); discovery = "
              "NanoString cohort, AD vs control AUC of pathway scores + clinical (age at death, sex, PMI)",
    "selection": "primary = highest discovery AUC; evaluated unchanged in the sequencing cohort of different people; "
                 "also the reverse selection, the best by construct validity (own-pathway mRNA repression, label-free), "
                 "the best of each collection and of each scoring method, and the phase-7 reference",
    "algorithms": "LR-L2, LR-L1, elastic net, shrinkage LDA, linear SVM, RBF SVM, kNN, Gaussian NB, random forest, "
                  "extra trees, XGBoost, histogram gradient boosting, MLP, stacking (LR over LR/RF/XGB/SVM), soft voting; "
                  "fixed hyper-parameters (no tuning on test data)",
    "metrics": "binary: AUC (DeLong 95% CI), PR-AUC, accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV, F1, "
               "MCC, Brier, log loss, calibration slope/intercept (threshold = Youden on the training fold); continuous: "
               "Spearman, Pearson, Kendall, R2, MAE, RMSE, concordance correlation",
    "inference": "DeLong test pathways+clinical vs clinical; label permutation and pathway-row permutation (200 each); "
                 "Nadeau-Bengio corrected t over folds; BH within each family",
    "association": "partial correlation adjusted for tier covariates; raw and pathway-specific versions; NanoString and "
                   "sequencing separately; fixed and random-effects meta; replicated = FDR < 0.05 in one cohort and "
                   "same sign with p < 0.05 in the other",
    "biology": "miRNA drivers of each top pathway (contribution, variance share, leave-one-miRNA-out), pathway + driver "
               "models; paired RNA-seq and TMT proteomics: own-pathway repression and mediation (bootstrap 500); "
               "metabolomics associations",
}
_R = {}


# ======================================================================================================== metabolic models
def _sym(x):
    x = str(x).strip().upper()
    return x if re.fullmatch(r"[A-Z0-9][A-Z0-9\-\.]{0,19}", x) and not x.startswith("ENSG") else None


def _rule_ids(rule):
    return [t for t in re.findall(r"[A-Za-z0-9_.\-]+", str(rule)) if t.lower() not in ("and", "or")]


def gem_from_bigg_json(path):
    j = json.load(open(path))
    gname = {g["id"]: g.get("name", "") for g in j.get("genes", [])}
    sets = {}
    for r in j.get("reactions", []):
        sub = str(r.get("subsystem", "") or "").strip()
        if not sub:
            continue
        for gid in _rule_ids(r.get("gene_reaction_rule", "")):
            s = _sym(gname.get(gid, ""))
            if s:
                sets.setdefault(sub, set()).add(s)
    return sets


def gem_from_sbml(text, idmap):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text)
    loc = lambda t: t.rsplit("}", 1)[-1]  # noqa: E731
    gp, rx, groups = {}, {}, {}
    for el in root.iter():
        tag = loc(el.tag)
        if tag == "geneProduct":
            a = {loc(k): v for k, v in el.attrib.items()}
            gp[a.get("id", "")] = (a.get("name") or a.get("label") or "", a.get("label") or "")
        elif tag == "reaction":
            rid = el.attrib.get("id")
            refs = [v for e in el.iter() if loc(e.tag) == "geneProductRef" for k, v in e.attrib.items() if loc(k) == "geneProduct"]
            rx[rid] = refs
        elif tag == "group":
            a = {loc(k): v for k, v in el.attrib.items()}
            mem = [v for e in el.iter() if loc(e.tag) == "member" for k, v in e.attrib.items() if loc(k) == "idRef"]
            groups[a.get("name") or a.get("id")] = mem
    sets = {}
    for g, mem in groups.items():
        for rid in mem:
            for gid in rx.get(rid, []):
                name, label = gp.get(gid, ("", ""))
                s = _sym(name) or _sym(idmap.get(label, "")) or _sym(idmap.get(gid.replace("G_", ""), "")) or \
                    _sym(idmap.get(re.sub(r"^G_|_AT\d+$", "", gid), ""))
                if s:
                    sets.setdefault(g, set()).add(s)
    return sets


def gem_from_humangem_yml(text, idmap):
    sets, cur, in_sub, in_rx = {}, {}, False, False

    def flush():
        if cur.get("subs") and cur.get("rule"):
            for gid in _rule_ids(cur["rule"]):
                s = _sym(idmap.get(gid, ""))
                if s:
                    for sub in cur["subs"]:
                        sets.setdefault(sub, set()).add(s)
    for ln in text.splitlines():
        st = ln.strip()
        if re.match(r"^- (reactions|genes|metabolites|compartments|metaData):", st):
            if in_rx:
                flush()
                cur = {}
            in_rx = st.startswith("- reactions")
            continue
        if not in_rx:
            continue
        m = re.match(r'^- id:\s*"?([^"]+)"?', st)
        if m:
            flush()
            cur, in_sub = {"id": m.group(1)}, False
            continue
        m = re.match(r'^- gene_reaction_rule:\s*"?([^"]*)"?', st)
        if m:
            cur["rule"], in_sub = m.group(1), False
            continue
        m = re.match(r'^- subsystem:\s*(.*)$', st)
        if m:
            v = m.group(1).strip().strip('"')
            cur["subs"] = [v] if v and v not in ("[]",) else []
            in_sub = not v
            continue
        if in_sub:
            m = re.match(r'^- "?([^"]+)"?$', st)
            if m and ":" not in m.group(1)[:25]:
                cur.setdefault("subs", []).append(m.group(1).strip())
                continue
            in_sub = False
    if in_rx:
        flush()
    return sets


def build_gem_gmts(project, gdir, ens2sym, log):
    """Recon3D (BiGG JSON or SBML) and Human-GEM (release zip, YAML or SBML) -> RECON3D.gmt, HUMANGEM.gmt."""
    gem = os.path.join(project, "data", "gem")
    out = {}
    files = sorted(glob.glob(os.path.join(gem, "*")))
    rec = [f for f in files if re.search(r"recon3d", os.path.basename(f), re.I)]
    hg = [f for f in files if re.search(r"human-?gem", os.path.basename(f), re.I)]
    for coll, cands in (("RECON3D", rec), ("HUMANGEM", hg)):
        dest = os.path.join(gdir, f"{coll}.gmt")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            out[coll] = "present"
            continue
        sets = {}
        for f in cands:
            try:
                idmap = dict(ens2sym)
                if f.endswith(".zip"):
                    z = zipfile.ZipFile(f)
                    names = z.namelist()
                    gt = next((n for n in names if n.endswith("model/genes.tsv")), None)
                    if gt:
                        g = pd.read_csv(io.BytesIO(z.read(gt)), sep="\t", dtype=str)
                        sc = next((c for c in g.columns if c.lower() in ("genesymbols", "geneshortnames", "genenames")), None)
                        if sc:
                            idmap.update(dict(zip(g[g.columns[0]], g[sc].fillna(""))))
                    y = next((n for n in names if n.endswith("model/Human-GEM.yml")), None)
                    x = next((n for n in names if n.endswith("model/Human-GEM.xml")), None)
                    if y:
                        sets = gem_from_humangem_yml(z.read(y).decode("utf-8", "replace"), idmap)
                    if not sets and x:
                        sets = gem_from_sbml(z.read(x), idmap)
                elif f.endswith(".json"):
                    sets = gem_from_bigg_json(f)
                elif f.endswith((".xml", ".sbml")):
                    sets = gem_from_sbml(open(f, "rb").read(), idmap)
                elif f.endswith(".yml"):
                    sets = gem_from_humangem_yml(open(f, encoding="utf-8", errors="replace").read(), idmap)
            except Exception as e:  # noqa: BLE001
                log(f"  {coll}: {os.path.basename(f)} could not be read ({e})")
            if sets:
                log(f"  {coll}: {len(sets)} subsystems from {os.path.basename(f)}")
                break
        if sets:
            with open(dest, "w") as fh:
                for name, g in sorted(sets.items()):
                    fh.write("\t".join([name, coll] + sorted(g)) + "\n")
            out[coll] = f"{len(sets)} subsystems"
        else:
            out[coll] = "missing (copy the model file into data/gem/)"
            log(f"  {coll}: no usable file in {gem}")
    return out


def fetch9(project, log):
    gdir = os.path.join(project, "data", "genesets")
    os.makedirs(os.path.join(gdir, "raw"), exist_ok=True)
    p5.fetch_genesets(gdir, log)
    for coll, srcs in EXTRA_LIBS.items():
        out = os.path.join(gdir, f"{coll}.gmt")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            log(f"  {coll}.gmt present")
            continue
        for kind, lib in srcs:
            url = p5.ENRICHR.format(lib) if kind == "enrichr" else p5.MSIGDB.format(lib)
            raw = os.path.join(gdir, "raw", f"{lib}.txt")
            if p5._save(url, raw, log) and len(p5.read_gmt(raw)) >= 10:
                with open(raw) as f, open(out, "w") as g:
                    g.write(f.read())
                log(f"  {coll}: {lib}")
                break
    build_gem_gmts(project, gdir, {}, log)


def load_collections(gdir, log):
    rows = []
    for coll in COLLS:
        p = os.path.join(gdir, f"{coll}.gmt")
        if not os.path.exists(p):
            log(f"  gene groups {coll}: file missing")
            continue
        lo = 8 if coll in ("RECON3D", "HUMANGEM") else 10
        seen, n0 = set(), 0
        for name, genes in p5.read_gmt(p).items():
            n0 += 1
            g = frozenset(x.upper() for x in genes)
            if lo <= len(g) <= 500 and g not in seen:
                seen.add(g)
                rows.append(dict(collection=coll, name=f"{coll}: {name}", size=len(g), genes=tuple(sorted(g))))
        log(f"  gene groups {coll}: {sum(r['collection'] == coll for r in rows)} kept of {n0}")
    return pd.DataFrame(rows)


# ======================================================================================================== other omics
def _read_any(p, nrows=None):
    sep = "\t" if re.search(r"\.(tsv|txt)(\.gz)?$", p, re.I) else ","
    return pd.read_csv(p, sep=sep, nrows=nrows, low_memory=False)


def load_layer(dirpath, P, bios, kind, log):
    """Largest numeric table in a Synapse download -> individuals x features (mean over a person's samples)."""
    files = [f for f in glob.glob(os.path.join(dirpath, "**", "*"), recursive=True)
             if re.search(r"\.(csv|tsv|txt)(\.gz)?$", f, re.I) and os.path.getsize(f) > 0]
    best, score = None, 0
    for f in files:
        try:
            h = _read_any(f, nrows=20)
        except Exception:  # noqa: BLE001
            continue
        num = h.apply(pd.to_numeric, errors="coerce").notna().mean()
        nnum = int((num > 0.8).sum())
        if nnum >= 50 and nnum * os.path.getsize(f) > score:
            best, score = f, nnum * os.path.getsize(f)
    if best is None:
        log(f"  {kind}: no numeric matrix found in {dirpath}")
        return None
    M = _read_any(best)
    first = M.columns[0]
    M = M.set_index(first)
    M = M.apply(pd.to_numeric, errors="coerce")
    M = M.loc[:, M.notna().mean() > 0.5]
    ids_ind = set(P.individualID.astype(str))
    ids_pj = set(P.projid.astype(str).str.replace(r"\.0$", "", regex=True)) if "projid" in P else set()
    pj2ind = dict(zip(P.projid.astype(str).str.replace(r"\.0$", "", regex=True), P.individualID.astype(str))) if "projid" in P else {}

    def mapper(samples):
        s = pd.Index([str(x) for x in samples])
        if s.isin(ids_ind).mean() > 0.5:
            return dict(zip(s, s))
        s2 = s.str.replace(r"\.0$", "", regex=True)
        if s2.isin(ids_pj).mean() > 0.5:
            return {a: pj2ind.get(b) for a, b in zip(s, s2)}
        tabs = [t for t in [bios] if t is not None]
        for f in files:
            if f == best:
                continue
            try:
                tabs.append(_read_any(f))
            except Exception:  # noqa: BLE001
                pass
        for t in tabs:
            t = t.astype(str)
            for c in t.columns:
                if t[c].isin(set(s)).sum() >= 0.5 * len(s):
                    ci = next((x for x in t.columns if x.lower() in ("individualid", "individual_id")), None)
                    cp = next((x for x in t.columns if x.lower() == "projid"), None)
                    if ci:
                        return dict(zip(t[c], t[ci]))
                    if cp:
                        return {a: pj2ind.get(re.sub(r"\.0$", "", b)) for a, b in zip(t[c], t[cp])}
        return None
    mp_ = mapper(M.columns)
    if mp_ is None:
        mp_ = mapper(M.index)
        M = M.T if mp_ is not None else M
    else:
        M = M.T
    if mp_ is None:
        log(f"  {kind}: {os.path.basename(best)} found but its samples could not be matched to ROSMAP people; not used")
        return None
    M.index = [mp_.get(str(i)) for i in M.index]
    M = M[[i is not None and i in ids_ind for i in M.index]]
    M = M.groupby(level=0).mean()
    feat = pd.Index([str(c) for c in M.columns])
    if kind == "proteomics":
        feat = feat.str.split("|").str[0].str.upper()
    M.columns = feat
    M = M.T.groupby(level=0).mean().T
    v = M.values[np.isfinite(M.values)]
    if len(v) and v.min() >= 0 and np.nanpercentile(v, 99) / max(np.nanmedian(v), 1e-12) > 50:
        M = np.log2(M + np.nanmin(v[v > 0]) / 2)
    M = M.loc[:, M.notna().mean() >= 0.5]
    M = M.fillna(M.median())
    log(f"  {kind}: {os.path.basename(best)} -> {M.shape[0]} people x {M.shape[1]} features")
    return M.astype(np.float32)


# ======================================================================================================== statistics
def delong(y, s1, s2=None):
    """AUC, its DeLong SE and (with s2) the paired DeLong test of AUC(s1) - AUC(s2)."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)

    def comp(s):
        s = np.asarray(s, float)
        X, Y = s[pos], s[neg]
        V10 = np.array([((x > Y).sum() + 0.5 * (x == Y).sum()) / n for x in X])
        V01 = np.array([((X > yv).sum() + 0.5 * (X == yv).sum()) / m for yv in Y])
        return V10.mean(), V10, V01
    a1, v10, v01 = comp(s1)
    if s2 is None:
        se = np.sqrt(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n)
        return a1, se, np.nan
    a2, w10, w01 = comp(s2)
    S10, S01 = np.cov(np.vstack([v10, w10])), np.cov(np.vstack([v01, w01]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    z = (a1 - a2) / np.sqrt(var) if var > 0 else np.nan
    return a1 - a2, np.sqrt(var), 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan


def metrics_binary(y, p, thr):
    from sklearn import metrics as sm
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    yh = (p >= thr).astype(int)
    tp, tn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
    fp, fn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    lg = np.log(p / (1 - p))
    try:
        from sklearn.linear_model import LogisticRegression
        cal = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y)
        slope, icpt = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    except Exception:  # noqa: BLE001
        slope = icpt = np.nan
    return dict(auc=sm.roc_auc_score(y, p), pr_auc=sm.average_precision_score(y, p), accuracy=(tp + tn) / len(y),
                balanced_accuracy=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)), sensitivity=tp / max(tp + fn, 1),
                specificity=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1),
                f1=sm.f1_score(y, yh, zero_division=0), mcc=sm.matthews_corrcoef(y, yh), brier=sm.brier_score_loss(y, p),
                log_loss=sm.log_loss(y, p, labels=[0, 1]), calibration_slope=slope, calibration_intercept=icpt)


def metrics_cont(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    sy, sh = y.std(), yh.std()
    ccc = 2 * np.cov(y, yh)[0, 1] / (sy ** 2 + sh ** 2 + (y.mean() - yh.mean()) ** 2) if sy > 0 else np.nan
    return dict(spearman=stats.spearmanr(y, yh)[0], pearson=stats.pearsonr(y, yh)[0] if sh > 0 else np.nan,
                kendall=stats.kendalltau(y, yh)[0], r2=1 - ((y - yh) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12),
                mae=np.abs(y - yh).mean(), rmse=np.sqrt(((y - yh) ** 2).mean()), ccc=ccc)


def youden(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = int(np.argmax(tpr - fpr))
    return float(min(max(thr[j], 1e-6), 1 - 1e-6))


def gfolds(y, kind, groups, seed, k=10):
    """10 folds, stratified by outcome, every sample of a person in one fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    groups = np.asarray(groups).astype(str)
    f = np.full(len(y), -1)
    if kind == "binary":
        sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=int(seed % (2 ** 31)))
        for i, (_, te) in enumerate(sg.split(np.zeros(len(y)), y.astype(int), groups)):
            f[te] = i
    else:
        rng = np.random.default_rng(seed)
        gm = pd.Series(np.asarray(y, float)).groupby(groups).mean()
        order = gm.index[np.argsort(gm.values + rng.normal(0, 1e-9, len(gm)), kind="mergesort")]
        lab = np.concatenate([rng.permutation(k) for _ in range(int(np.ceil(len(order) / k)))])[: len(order)]
        mp_ = dict(zip(order, lab))
        f = np.array([mp_[g] for g in groups])
    chk = pd.Series(f).groupby(groups).nunique()
    if (chk > 1).any() or (f < 0).any():
        raise RuntimeError("fold split puts one person in two folds")
    return f


def make_alg(name, kind):
    from sklearn import ensemble as E, linear_model as L, neighbors as N, svm as S
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    xgb = p7.HAS_XGB
    if xgb:
        from xgboost import XGBClassifier, XGBRegressor
    if kind == "binary":
        base = {
            "LR_L2": lambda: L.LogisticRegression(C=1.0, max_iter=5000),
            "LR_L1": lambda: L.LogisticRegression(penalty="l1", C=0.5, solver="liblinear", max_iter=5000),
            "ElasticNet": lambda: L.LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=0.5, solver="saga", max_iter=5000),
            "LDA_shrink": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            "SVM_linear": lambda: CalibratedClassifierCV(S.LinearSVC(C=0.05, max_iter=20000), cv=3),
            "SVM_RBF": lambda: S.SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=0),
            "kNN": lambda: N.KNeighborsClassifier(n_neighbors=15, weights="distance"),
            "NaiveBayes": lambda: GaussianNB(),
            "RF": lambda: E.RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", n_jobs=1, random_state=0),
            "ExtraTrees": lambda: E.ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", n_jobs=1, random_state=0),
            "XGBoost": (lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                              n_jobs=1, tree_method="hist", eval_metric="logloss", random_state=0, verbosity=0))
            if xgb else (lambda: E.HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=0)),
            "HistGB": lambda: E.HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05, random_state=0),
            "MLP": lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=3000, random_state=0),
        }
        if name in base:
            return base[name]()
        est = [("lr", base["LR_L2"]()), ("rf", E.RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=1, random_state=0)),
               ("gb", base["XGBoost"]()), ("svm", base["SVM_RBF"]())]
        if name == "Stacking":
            return E.StackingClassifier(est, final_estimator=L.LogisticRegression(C=1.0, max_iter=2000), cv=5, stack_method="predict_proba")
        if name == "SoftVoting":
            return E.VotingClassifier(est, voting="soft")
    else:
        base = {
            "LR_L2": lambda: L.Ridge(alpha=1.0),
            "LR_L1": lambda: L.Lasso(alpha=0.05, max_iter=20000),
            "ElasticNet": lambda: L.ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000),
            "SVM_linear": lambda: S.LinearSVR(C=0.05, max_iter=20000),
            "SVM_RBF": lambda: S.SVR(C=1.0, gamma="scale"),
            "kNN": lambda: N.KNeighborsRegressor(n_neighbors=15, weights="distance"),
            "RF": lambda: E.RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features="sqrt", n_jobs=1, random_state=0),
            "ExtraTrees": lambda: E.ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features="sqrt", n_jobs=1, random_state=0),
            "XGBoost": (lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                             n_jobs=1, tree_method="hist", random_state=0, verbosity=0))
            if xgb else (lambda: E.HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, random_state=0)),
            "HistGB": lambda: E.HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05, random_state=0),
            "MLP": lambda: MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, max_iter=3000, random_state=0),
        }
        if name in base:
            return base[name]()
        est = [("lr", base["LR_L2"]()), ("rf", E.RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=0)),
               ("gb", base["XGBoost"]()), ("svm", base["SVM_RBF"]())]
        if name == "Stacking":
            return E.StackingRegressor(est, final_estimator=L.Ridge(alpha=1.0), cv=5)
        if name == "SoftVoting":
            return E.VotingRegressor(est)
    return None


ALGS_BIN = ["LR_L2", "LR_L1", "ElasticNet", "LDA_shrink", "SVM_linear", "SVM_RBF", "kNN", "NaiveBayes", "RF", "ExtraTrees",
            "XGBoost", "HistGB", "MLP", "Stacking", "SoftVoting"]
ALGS_CONT = ["LR_L2", "LR_L1", "ElasticNet", "SVM_linear", "SVM_RBF", "kNN", "RF", "ExtraTrees", "XGBoost", "HistGB", "MLP",
             "Stacking", "SoftVoting"]
CORE = ["LR_L2", "RF", "XGBoost", "SVM_RBF", "Stacking"]
REPEAT_ALGS = ["LR_L2", "Stacking"]


def predict(model, kind, X):
    if kind == "binary":
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        return 1 / (1 + np.exp(-model.decision_function(X)))
    return model.predict(X)


# ======================================================================================================== scores
def weight_vec(W, T):
    G = _R["G"]
    return G["w_eng"].get(T) if W == "ENGAGEMENT" else G["w"].get(W)


def block_scores(b, T, coll, W, M):
    """Scores of one platform block (n_b x groups of the collection), NaN for unusable groups."""
    G = _R["G"]
    w = weight_vec(W, T)
    if w is None:
        return None
    A = G["A"][T][b["kidx"]]
    Sc = G["coll"][coll]
    Ab = (A > 0).astype(np.float32)
    gok = ((Ab.sum(0) > 0) & (w != 0)).astype(np.float32)
    ncon = np.asarray(Sc @ gok).ravel()
    Aw = A * w[None, :]
    Wk = np.asarray((Sc @ Aw.T).T)                       # keys x groups
    nmir = (np.asarray((Sc @ (Ab * (w != 0)[None, :]).T).T) > 0).sum(0)
    valid = (ncon >= 5) & (nmir >= 2)
    X = b["Xv"]
    if M == "SUM":
        S = X @ Wk
    elif M == "LOGSUM":
        U = X @ A
        U = np.where(U > 0, U, 0)
        med = np.nanmedian(np.where(U > 0, U, np.nan), axis=0)
        med = np.where(np.isfinite(med) & (med > 0), med, 1.0)
        S = np.asarray((Sc @ (np.log1p(U / med[None, :]) * w[None, :]).T).T)
    else:
        Lx = np.log2(X + 1)
        sd = Lx.std(0)
        Zx = (Lx - Lx.mean(0)) / np.where(sd > 0, sd, 1)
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
                Z = Z - Z.mean(0)
                v = np.ones(len(idx)) / np.sqrt(len(idx))
                for _ in range(50):
                    v2 = Z.T @ (Z @ v)
                    nv = np.linalg.norm(v2)
                    if nv == 0:
                        break
                    v = v2 / nv
                s = Z @ v
                if np.corrcoef(s, ref[:, p])[0, 1] < 0:
                    s = -s
                S[:, p] = s
    S = np.asarray(S, float)
    S[:, ~valid] = np.nan
    return S, Wk


def cohort_scores(d, cfg):
    T, coll, W, M = cfg
    names = np.array(_R["G"]["coll_names"][coll])
    S = np.full((d["n"], len(names)), np.nan)
    for b in d["blocks"]:
        r = block_scores(b, T, coll, W, M)
        if r is None:
            return None, None
        Sb = r[0]
        if len(d["blocks"]) > 1:
            ok = np.isfinite(Sb).all(0) & (np.nan_to_num(Sb).std(0) > 0)
            Z = np.full_like(Sb, np.nan)
            if ok.any():
                Z[:, ok] = p8.zt(Sb[:, ok])
            Sb = Z
        S[b["rows"]] = Sb
    good = np.isfinite(S).all(0) & (np.nan_to_num(S).std(0) > 0)
    if good.sum() < 5:
        return None, None
    return S[:, good], names[good]


# ======================================================================================================== CV
def cv_run(S, C, y, kind, groups, seed, algs, feats=("clinical", "PW", "PW+clin"), extra_feats=()):
    """10-fold grouped CV; returns out-of-fold predictions per (alg, feature set) and per-fold metrics."""
    f = gfolds(y, kind, groups, seed)
    oof, fold_rows, thr = {}, [], {}
    for k in range(10):
        tr, te = f != k, f == k
        if kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
            continue
        ff = p8.fold_features(S[tr], S[te]) if S is not None else None
        cc = p7.zclin(C[tr], C[te]) if C is not None and C.shape[1] else None
        sets = {}
        if cc is not None and "clinical" in feats:
            sets["clinical"] = cc
        if ff is not None:
            Z = ff["Z"]
            if "PW" in feats:
                sets["PW"] = Z
            if "PW+clin" in feats and cc is not None:
                sets["PW+clin"] = (np.hstack([Z[0], cc[0]]), np.hstack([Z[1], cc[1]]))
            for e in extra_feats:
                if algs[0] != "LR_L2":
                    break
                part = ff["G"] if e.startswith("G") else ff["R"]
                sets[e] = (np.hstack([part[0], cc[0]]), np.hstack([part[1], cc[1]])) if cc is not None else part
        for alg in algs:
            for fs, (a, b) in sets.items():
                if fs in extra_feats and alg != "LR_L2":
                    continue
                mdl = make_alg(alg, kind)
                if mdl is None:
                    continue
                try:
                    mdl.fit(a, y[tr])
                    pte = predict(mdl, kind, b)
                    ptr = predict(mdl, kind, a)
                except Exception:  # noqa: BLE001
                    continue
                key = (alg, fs)
                oof.setdefault(key, np.full(len(y), np.nan))[te] = pte
                if kind == "binary":
                    t = youden(y[tr], ptr)
                    thr.setdefault(key, np.full(len(y), np.nan))[te] = t
                    m = metrics_binary(y[te], pte, t)
                else:
                    m = metrics_cont(y[te], pte)
                fold_rows.append(dict(alg=alg, features=fs, fold=k, n_test=int(te.sum()), **m))
    return f, oof, thr, pd.DataFrame(fold_rows)


def summarise_cv(y, kind, oof, thr, FR, tag):
    rows = []
    for (alg, fs), p in oof.items():
        ok = np.isfinite(p)
        r = dict(tag, alg=alg, features=fs, n=int(ok.sum()))
        if kind == "binary":
            m = metrics_binary(y[ok], p[ok], 0.5)
            mt = metrics_binary(y[ok], p[ok], np.nanmedian(thr[(alg, fs)][ok])) if (alg, fs) in thr else {}
            a, se, _ = delong(y[ok], p[ok])
            r.update({f"pooled_{k}": v for k, v in m.items()})
            r.update({f"pooled_{k}_at_training_youden": mt[k] for k in ("accuracy", "balanced_accuracy", "sensitivity",
                                                                          "specificity", "f1", "mcc")} if mt else {})
            r.update(auc_ci_low=a - 1.96 * se, auc_ci_high=a + 1.96 * se)
        else:
            r.update({f"pooled_{k}": v for k, v in metrics_cont(y[ok], p[ok]).items()})
        g = FR[(FR.alg == alg) & (FR.features == fs)]
        for c in g.columns:
            if c not in ("alg", "features", "fold", "n_test"):
                r[f"foldmean_{c}"] = g[c].mean()
                r[f"foldsd_{c}"] = g[c].std()
        rows.append(r)
    out = pd.DataFrame(rows)
    if kind == "binary" and len(out):
        for alg in out.alg.unique():
            for fa, fb, col in (("PW+clin", "clinical", "delong"), ("PW", "clinical", "delong_PW_vs_clinical"),
                                ("PW+clin", "PW", "delong_PWclin_vs_PW")):
                if (alg, fa) in oof and (alg, fb) in oof:
                    a, b = oof[(alg, fa)], oof[(alg, fb)]
                    ok = np.isfinite(a) & np.isfinite(b)
                    dd, se, p = delong(y[ok], a[ok], b[ok])
                    names = ["delong_gain_vs_clinical", "delong_p"] if col == "delong" else [f"{col}_gain", f"{col}_p"]
                    out.loc[(out.alg == alg) & (out.features == fa), names] = [dd, p]
    key = "auc" if kind == "binary" else "spearman"
    for alg in out.alg.unique() if len(out) else []:
        a = FR[(FR.alg == alg) & (FR.features == "PW+clin")].set_index("fold")[key]
        b = FR[(FR.alg == alg) & (FR.features == "clinical")].set_index("fold")[key]
        dlt = (a - b).dropna()
        if len(dlt) >= 3:
            n = int(out.n.max())
            g, p = p6.nb_test(dlt.values, n * 0.9, n * 0.1)
            out.loc[(out.alg == alg) & (out.features == "PW+clin"), ["nb_gain_vs_clinical", "nb_p"]] = [g, p]
    return out


# ======================================================================================================== jobs
def _run(name, args):
    try:
        return globals()[name](args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-800:]}"


def _done(path):
    return os.path.exists(path)


def _job_screen(cfg):
    T, coll, W, M = cfg
    fn = os.path.join(_R["dir"], "screen", "__".join(cfg).replace("/", "_") + ".pkl")
    if _done(fn):
        return "done"
    row = dict(T=T, collection=coll, W=W, method=M)
    D = _R["D"]
    for cname in ("NS", "SEQ_new"):
        d = D.get(cname)
        if d is None:
            continue
        S, pn = cohort_scores(d, cfg)
        if S is None:
            row[f"{cname}_usable"] = 0
            continue
        row[f"{cname}_usable"] = len(pn)
        Z = p8.zt(S)
        k, ev = p8.kfor(Z)
        row[f"{cname}_axis1_share"] = float(ev[0])
        row[f"{cname}_k80"] = k
        for t in d["tasks"]:
            if t["name"] not in SCREEN_TASKS:
                continue
            _, rows, C, y = t["tiers"][0]
            f, oof, thr, FR = cv_run(S[rows], C, y, t["kind"], d["groups"][rows], t["seed"], ["LR_L2"])
            key = "auc" if t["kind"] == "binary" else "spearman"
            for fs in ("clinical", "PW", "PW+clin"):
                g = FR[FR.features == fs][key]
                row[f"{cname}_{t['name']}_{fs}"] = g.mean() if len(g) else np.nan
            if t["kind"] == "binary" and ("LR_L2", "PW+clin") in oof:
                p = oof[("LR_L2", "PW+clin")]
                ok = np.isfinite(p)
                row[f"{cname}_{t['name']}_pooled_auc"] = delong(y[ok], p[ok])[0]
        if cname == "NS" and d.get("cv") is not None:
            row.update({f"NS_construct_{k}": v for k, v in construct(d, cfg, S, pn, d["cv"]).items() if not isinstance(v, list)})
    rp = _R.get("pairs230")
    if rp is not None:
        Sa, na = cohort_scores(rp[0], cfg)
        Sb, nb = cohort_scores(rp[1], cfg)
        if Sa is not None and Sb is not None:
            com = sorted(set(na) & set(nb))
            ia = [list(na).index(x) for x in com]
            ib = [list(nb).index(x) for x in com]
            rho = [stats.spearmanr(Sa[:, i], Sb[:, j])[0] for i, j in zip(ia, ib)]
            row["crossplatform_median_rho"] = float(np.nanmedian(rho))
            row["crossplatform_frac_rho_gt_0_5"] = float(np.nanmean(np.array(rho) > 0.5))
    p8._save(fn, row)
    return "ok"


def construct(d, cfg, S, pn, cv, keep_path=False):
    """Own-pathway repression in a paired layer (mRNA or protein): partial r and specificity (0.5 = none)."""
    T, coll, W, M = cfg
    G = _R["G"]
    w = weight_vec(W, T)
    rows = cv["rows"]
    A = np.concatenate([G["A"][T][b["kidx"]] for b in d["blocks"]][:1])
    xb = d["blocks"][0]["Xv"].mean(0)
    tg = A.T @ xb
    cw = np.abs(w) * tg * cv["has"]
    Sc = G["coll"][coll][[G["coll_names"][coll].index(x) for x in pn]]
    Mt = sparse.csr_matrix(Sc.multiply(cw[None, :])).T.tocsc()
    ngen = np.asarray(Sc.multiply((cw > 0).astype(float)[None, :]).sum(1)).ravel()
    colsum = np.asarray(Mt.sum(0)).ravel()
    keep = (ngen >= 5) & (colsum > 0)
    if keep.sum() < 10:
        return {}
    E = np.asarray(Mt[:, keep].T @ cv["Z"].T).T / colsum[keep]
    Zs = p8.zt(S[rows][:, keep])
    Cint = cv["Cint"]
    Sr, Er = p8.resid(Zs, Cint), p8.resid(E, Cint)
    out = {}
    path = []
    for ver in ("raw", "specific"):
        if ver == "specific":
            a = p8.dapply(Sr, *p8.dfit(Sr, p8.kfor(Sr)[0]))[1]
            b = p8.dapply(Er, *p8.dfit(Er, p8.kfor(Er)[0]))[1]
        else:
            a, b = Sr, Er
        Rm = p8.corrcols(a, b)
        own = np.diag(Rm).copy()
        P = len(own)
        frac = np.array([(np.delete(Rm[j], j) > own[j]).mean() for j in range(P)])
        dfree = max(len(rows) - Cint.shape[1] - 1, 3)
        p = 2 * stats.t.sf(np.abs(own * np.sqrt(dfree / np.clip(1 - own ** 2, 1e-12, None))), dfree)
        q = p8.bh(p)
        out.update({f"{ver}_median_own_r": float(np.median(own)), f"{ver}_specificity": float(frac.mean()),
                    f"{ver}_frac_negative_fdr05": float(((own < 0) & (q < 0.05)).mean()),
                    f"{ver}_frac_positive_fdr05": float(((own > 0) & (q < 0.05)).mean()),
                    f"{ver}_p_specificity": float(stats.wilcoxon(frac - 0.5, alternative="greater")[1]) if P >= 10 else np.nan})
        if keep_path:
            path += [dict(version=ver, pathway=pn[keep][j], own_r=own[j], own_fdr=q[j], specificity=frac[j]) for j in range(P)]
    out["n_pathways"] = int(keep.sum())
    out["n_people"] = len(rows)
    if keep_path:
        out["path"] = path
        out["index"] = (pn[keep], E)
    return out


def _job_deep(args):
    """Full algorithm panel for one combination x cohort x task, every metric; LR repeats, permutations, strata."""
    ci, cname, task, full = args
    cfg = _R["deep"][ci]
    fn = os.path.join(_R["dir"], "deep", f"{ci}__{cname}__{task}.pkl")
    if _done(fn):
        return "done"
    d = _R["D"][cname]
    out = dict(rows=[], perm=[], strata=[], common=[], leak=[], repeats=[])
    S, pn = cohort_scores(d, cfg)
    t = next((x for x in d["tasks"] if x["name"] == task), None)
    if S is None or t is None:
        p8._save(fn, out)
        return "none"
    tag = dict(config=ci, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname, task=task, kind=t["kind"])
    allalgs = (ALGS_BIN if t["kind"] == "binary" else ALGS_CONT) if full else CORE
    extra_tests = full and cname in ("NS", "SEQ_new") and task in SCREEN_TASKS
    for tname, rows, C, y in t["tiers"] if full else t["tiers"][:1]:
        algs = allalgs if tname == "base" else CORE
        g = d["groups"][rows]
        extra = ("G+clin", "R+clin") if tname == "base" else ()
        f, oof, thr, FR = cv_run(S[rows], C, y, t["kind"], g, t["seed"], algs, extra_feats=extra)
        for k in range(10):
            te = f == k
            out["leak"].append(dict(tag, tier=tname, fold=k, n_test=int(te.sum()),
                                    people_in_train_and_test=int(len(set(g[te]) & set(g[~te])))))
        tg = dict(tag, tier=tname, n=len(y), n_people=len(set(g)), n_clinical=C.shape[1],
                  n_cases=int((y == 1).sum()) if t["kind"] == "binary" else np.nan)
        out["rows"].append(summarise_cv(y, t["kind"], oof, thr, FR, tg))
        if tname != "base":
            continue
        # commonality of clinical and pathway information (LR, out-of-fold)
        if ("LR_L2", "clinical") in oof:
            base = np.full(len(y), y.mean())
            r2 = {}
            for fs in ("clinical", "PW", "PW+clin"):
                p = oof[("LR_L2", fs)]
                ok = np.isfinite(p)
                if t["kind"] == "binary":
                    bb = np.array([y[f != f[i]].mean() for i in range(len(y))]) if len(y) < 3000 else base
                    r2[fs] = p8.logloss_r2(y[ok], p[ok], bb[ok])
                else:
                    r2[fs] = 1 - ((y[ok] - p[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
            out["common"].append(dict(tg, r2_clinical=r2["clinical"], r2_pathways=r2["PW"], r2_both=r2["PW+clin"],
                                      unique_pathways=r2["PW+clin"] - r2["clinical"], unique_clinical=r2["PW+clin"] - r2["PW"],
                                      shared=r2["clinical"] + r2["PW"] - r2["PW+clin"],
                                      corr_clinical_vs_pathway_predictions=stats.spearmanr(oof[("LR_L2", "clinical")],
                                                                                           oof[("LR_L2", "PW")], nan_policy="omit")[0]))
        if not extra_tests:
            continue
        # five repeats of the 10-fold split (LR and stacking)
        for rep in range(1, 5):
            f2, oof2, thr2, FR2 = cv_run(S[rows], C, y, t["kind"], g, t["seed"] + 1000 * rep, REPEAT_ALGS)
            sm = summarise_cv(y, t["kind"], oof2, thr2, FR2, dict(tg, repeat=rep))
            out["repeats"].append(sm)
        # permutation tests (LR, pathways + clinical): labels; pathway rows (does the pathway part add?)
        if t["kind"] == "binary" and ("LR_L2", "PW+clin") in oof:
            key, obs = "auc", delong(y, oof[("LR_L2", "PW+clin")])[0]
        else:
            key, obs = "spearman", stats.spearmanr(y, oof[("LR_L2", "PW+clin")], nan_policy="omit")[0]
        rng = np.random.default_rng(SEED)
        nul_lab, nul_row = [], []
        Sr = S[rows]
        for b in range(int(_R.get("n_perm", 200))):
            yp = y.copy()
            for gg in [rng.permutation(len(y))]:
                yp = y[gg]
            _, o1, _, _ = cv_run(Sr, C, yp, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
            _, o2, _, _ = cv_run(Sr[rng.permutation(len(y))], C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
            for o, lst, yy in ((o1, nul_lab, yp), (o2, nul_row, y)):
                p = o.get(("LR_L2", "PW+clin"))
                if p is None:
                    continue
                ok = np.isfinite(p)
                lst.append(delong(yy[ok], p[ok])[0] if t["kind"] == "binary" else stats.spearmanr(yy[ok], p[ok])[0])
        out["perm"].append(dict(tg, metric=key, observed=obs, null_label_mean=np.mean(nul_lab), null_label_p95=np.percentile(nul_lab, 95),
                                p_label=(1 + np.sum(np.array(nul_lab) >= obs)) / (1 + len(nul_lab)),
                                null_pathway_rows_mean=np.mean(nul_row), null_pathway_rows_p95=np.percentile(nul_row, 95),
                                p_pathway_rows=(1 + np.sum(np.array(nul_row) >= obs)) / (1 + len(nul_row)), n_perm=len(nul_lab)))
        # strata (AD vs control): performance of the out-of-fold LR prediction inside subgroups, and interaction
        if t["kind"] == "binary" and ("LR_L2", "PW+clin") in oof:
            p = oof[("LR_L2", "PW+clin")]
            P = d["P"].iloc[rows].reset_index(drop=True)
            strata = {}
            if "female" in P:
                strata["sex"] = np.where(P.female == 1, "female", "male")
            if "apoe4" in P:
                strata["APOE4"] = np.where(P.apoe4 > 0, "carrier", np.where(P.apoe4 == 0, "non-carrier", "unknown"))
            if "study" in P:
                strata["study"] = P.study.fillna("unknown").astype(str).values
            if "age_death" in P:
                strata["age_tertile"] = pd.qcut(P.age_death.rank(method="first"), 3, labels=["young", "middle", "old"]).astype(str).values
            if "platform" in P:
                strata["platform"] = P.platform.astype(str).values
            for sname, lab in strata.items():
                lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
                levels = [v for v in pd.unique(lab) if v != "unknown"]
                for v in levels:
                    m = (lab == v) & np.isfinite(p)
                    if binary_ok(y[m], 5):
                        a, se, _ = delong(y[m], p[m])
                        out["strata"].append(dict(tg, stratum=sname, level=v, n=int(m.sum()), auc=a, ci_low=a - 1.96 * se,
                                                  ci_high=a + 1.96 * se))
                try:
                    import statsmodels.api as smx
                    ok = (lab != "unknown") & np.isfinite(lg)
                    dm = pd.get_dummies(pd.Series(lab[ok]), drop_first=True).astype(float)
                    Xi = np.column_stack([np.ones(ok.sum()), lg[ok], dm.values, dm.values * lg[ok][:, None]])
                    r_full = smx.Logit(y[ok], Xi).fit(disp=0)
                    r_red = smx.Logit(y[ok], Xi[:, : 2 + dm.shape[1]]).fit(disp=0)
                    lr = 2 * (r_full.llf - r_red.llf)
                    out["strata"].append(dict(tg, stratum=sname, level="interaction test", n=int(ok.sum()),
                                              p_heterogeneity=stats.chi2.sf(lr, dm.shape[1])))
                except Exception:  # noqa: BLE001
                    pass
    p8._save(fn, out)
    return "ok"


def binary_ok(y, m):
    return len(np.unique(y)) == 2 and min((y == 0).sum(), (y == 1).sum()) >= m


def _job_external(args):
    """Trained on one cohort, applied unchanged to another (common miRNAs; standardised within each cohort)."""
    ci, tr, te, task = args
    fn = os.path.join(_R["dir"], "external", f"{ci}__{tr}__{te}__{task}.pkl")
    if _done(fn):
        return "done"
    cfg = _R["deep"][ci]
    dA, dB = _R["D"][tr], _R["D"][te]
    keys = sorted(set(dA["keys"]) & set(dB["keys"]))
    a, b = restrict(dA, keys), restrict(dB, keys)
    Sa, na = cohort_scores(a, cfg)
    Sb, nb = cohort_scores(b, cfg)
    rows = []
    tA = next((x for x in dA["tasks"] if x["name"] == task), None)
    tB = next((x for x in dB["tasks"] if x["name"] == task), None)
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
        for alg in (ALGS_BIN if kind == "binary" else ALGS_CONT):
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
                r = dict(config=ci, T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], train=tr, test=te, task=task, alg=alg,
                         features=fs, n_train=len(ya), n_test=len(yb), n_mirna_keys=len(keys), n_pathways=len(com), **m)
                if kind == "binary":
                    au, se, _ = delong(yb, p)
                    r.update(auc_ci_low=au - 1.96 * se, auc_ci_high=au + 1.96 * se)
                rows.append(r)
        if kind == "binary":
            for alg in ALGS_BIN:
                if (alg, "PW+clin") in preds and (alg, "clinical") in preds:
                    dd, se, p = delong(yb, preds[(alg, "PW+clin")], preds[(alg, "clinical")])
                    for r in rows:
                        if r["alg"] == alg and r["features"] == "PW+clin":
                            r.update(delong_gain_vs_clinical=dd, delong_p=p)
    p8._save(fn, rows)
    return "ok"


def restrict(d, keys):
    out = dict(d)
    bl = []
    for b in d["blocks"]:
        pos = {k: i for i, k in enumerate(b["keys"])}
        cols = np.array([pos[k] for k in keys if k in pos], int)
        bl.append(dict(b, Xv=b["Xv"][:, cols], kidx=np.asarray(b["kidx"])[cols], keys=[b["keys"][i] for i in cols]))
    out["blocks"] = bl
    return out


def _job_assoc(args):
    """Every usable group x outcome x tier, raw and pathway-specific, in one cohort."""
    ci, cname = args
    fn = os.path.join(_R["dir"], "assoc", f"{ci}__{cname}.pkl")
    if _done(fn):
        return "done"
    cfg = _R["deep"][ci]
    d = _R["D"][cname]
    S, pn = cohort_scores(d, cfg)
    rows = []
    if S is not None:
        for t in d["tasks"]:
            if t["kind"] == "survival":
                continue
            for tname, r_, C, y in t["tiers"]:
                Z = p8.zt(S[r_])
                k, _ = p8.kfor(Z)
                R = p8.dapply(Z, *p8.dfit(Z, k))[1]
                pt = p8.prep_tier(t["kind"], y, np.column_stack([np.ones(len(y)), C]))
                for ver, F in (("raw", Z), ("specific", R)):
                    z, eff = p6._assoc(F, pt)
                    p = 2 * stats.norm.sf(np.abs(z))
                    q = p8.bh(p)
                    rows += [dict(config=ci, cohort=cname, outcome=t["name"], tier=tname, version=ver, pathway=n_, z=a_, r=b_,
                                  p=c_, fdr=e_, neff=pt["neff"], n=len(y)) for n_, a_, b_, c_, e_ in zip(pn, z, eff, p, q)]
    p8._save(fn, rows)
    return "ok"


def _job_biology(args):
    """Top groups of a combination: miRNA drivers, group + driver models, paired mRNA / protein / metabolites, mediation."""
    ci, cname = args
    fn = os.path.join(_R["dir"], "biology", f"{ci}__{cname}.pkl")
    if _done(fn):
        return "done"
    cfg = _R["deep"][ci]
    d = _R["D"][cname]
    top = _R["top"].get(ci, {})
    out = dict(drivers=[], together=[], construct=[], construct_path=[], mediation=[], metab=[])
    S, pn = cohort_scores(d, cfg)
    if S is None or not top or len(d["blocks"]) != 1:
        p8._save(fn, out)
        return "none"
    b = d["blocks"][0]
    r = block_scores(b, *cfg)
    Wk = r[1]
    names = list(_R["G"]["coll_names"][cfg[1]])
    Lx = np.log2(b["Xv"] + 1)
    sd = Lx.std(0)
    Zx = (Lx - Lx.mean(0)) / np.where(sd > 0, sd, 1)
    comp_base = b["Xv"] if cfg[3] in ("SUM", "LOGSUM") else Zx
    tasks = {t["name"]: t for t in d["tasks"]}
    for outc, plist in top.items():
        t = tasks.get(outc)
        if t is None:
            continue
        _, rows, C, y = t["tiers"][0]
        Cint = np.column_stack([np.ones(len(y)), C])
        pt = p8.prep_tier(t["kind"], y, Cint)
        for pw in plist:
            if pw not in names or pw not in list(pn):
                continue
            j = names.index(pw)
            sc = S[rows][:, list(pn).index(pw)]
            wcol = Wk[:, j]
            mirs = np.where(wcol != 0)[0]
            contrib = comp_base[rows][:, mirs] * wcol[mirs][None, :]
            tot = contrib.sum(1)
            z_all = p6._assoc(p8.zt(sc[:, None]) if cfg[3] in ("SUM", "LOGSUM") else sc[:, None], pt)[0][0]
            zc = p6._assoc(contrib, pt)[0]
            zmir = p6._assoc(Zx[rows][:, mirs], pt)[0]
            share = np.array([np.cov(contrib[:, m], tot)[0, 1] / max(np.var(tot, ddof=1), 1e-12) for m in range(len(mirs))])
            loo = []
            for m in range(len(mirs)):
                rest = tot - contrib[:, m]
                loo.append(p6._assoc(rest[:, None], pt)[0][0] if np.std(rest) > 0 else np.nan)
            for m in range(len(mirs)):
                out["drivers"].append(dict(config=ci, cohort=cname, outcome=outc, pathway=pw, mirna=b["keys"][mirs[m]],
                                           weight=wcol[mirs[m]], variance_share=share[m], z_contribution=zc[m], z_mirna=zmir[m],
                                           z_pathway=z_all, z_without_mirna=loo[m], dz_without_mirna=loo[m] - z_all))
            # group alone, its 3 strongest drivers alone, both (all with clinical), 10-fold LR
            o = np.argsort(-np.abs(share))[:3]
            drv = Zx[rows][:, mirs[o]]
            g = d["groups"][rows]
            res = {}
            for lab, F in (("pathway", sc[:, None]), ("driver_mirnas", drv), ("pathway+driver_mirnas", np.column_stack([sc, drv]))):
                _, oof, _, FR = cv_run(F, C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("PW+clin",))
                key = "auc" if t["kind"] == "binary" else "spearman"
                res[lab] = FR[key].mean() if len(FR) else np.nan
            _, oofc, _, FRc = cv_run(None, C, y, t["kind"], g, t["seed"], ["LR_L2"], feats=("clinical",))
            out["together"].append(dict(config=ci, cohort=cname, outcome=outc, pathway=pw,
                                        drivers=", ".join(b["keys"][i] for i in mirs[o]),
                                        clinical=FRc[("auc" if t["kind"] == "binary" else "spearman")].mean() if len(FRc) else np.nan,
                                        **{f"{k}+clinical": v for k, v in res.items()}))
    # paired layers: own-pathway repression (all groups) and mediation (top groups)
    for layer in ("mrna", "protein"):
        cv = d.get(f"cv_{layer}")
        if cv is None:
            continue
        cc = construct(d, cfg, S, pn, cv, keep_path=True)
        if not cc:
            continue
        out["construct"].append(dict(config=ci, cohort=cname, layer=layer, **{k: v for k, v in cc.items() if k not in ("path", "index")}))
        out["construct_path"] += [dict(config=ci, cohort=cname, layer=layer, **x) for x in cc["path"]]
        enames, E = cc["index"]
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
            for pw in plist:
                if pw not in list(enames) or pw not in list(pn):
                    continue
                X = p8.zt(S[rows[sel]][:, [list(pn).index(pw)]])[:, 0]
                Mv = p6.zcols(E[ridx][:, [list(enames).index(pw)]])[:, 0]
                out["mediation"].append(dict(config=ci, cohort=cname, layer=layer, outcome=outc, pathway=pw,
                                             **mediation(X, Mv, y[sel], C[sel], t["kind"])))
    met = d.get("metab")
    if met is not None:
        for outc, plist in top.items():
            t = tasks.get(outc)
            if t is None:
                continue
            ids = d["indiv"]
            have = np.array([i in met.index for i in ids])
            if have.sum() < 60:
                continue
            Mm = met.reindex(ids[have]).values
            Cm = np.column_stack([np.ones(have.sum()), d["base_cov"][have]])
            Mr = p8.resid(p6.zcols(Mm), Cm)
            for pw in plist:
                if pw not in list(pn):
                    continue
                s = p8.resid(p8.zt(S[have][:, [list(pn).index(pw)]]), Cm)
                r_ = p8.corrcols(Mr, s)[:, 0]
                n = have.sum()
                p = 2 * stats.t.sf(np.abs(r_ * np.sqrt((n - Cm.shape[1] - 1) / np.clip(1 - r_ ** 2, 1e-12, None))), n - Cm.shape[1] - 1)
                q = p8.bh(p)
                o = np.argsort(p)[:10]
                out["metab"].append(dict(config=ci, cohort=cname, outcome=outc, pathway=pw, n=int(n), n_metabolites=Mm.shape[1],
                                         n_fdr05=int((q < 0.05).sum()),
                                         top_metabolites="; ".join(f"{met.columns[i]} ({r_[i]:+.2f}, q={q[i]:.2g})" for i in o)))
    p8._save(fn, out)
    return "ok"


def mediation(X, Mv, y, C, kind, B=500):
    """Score X -> layer index M -> outcome y (product of coefficients; percentile bootstrap)."""
    import statsmodels.api as smx

    def est(ix):
        Ci = np.column_stack([np.ones(len(ix)), C[ix]])
        a = np.linalg.lstsq(np.column_stack([Ci, X[ix]]), Mv[ix], rcond=None)[0][-1]
        D = np.column_stack([Ci, X[ix], Mv[ix]])
        if kind == "binary":
            fit = smx.Logit(y[ix], D).fit(disp=0, maxiter=200)
            cp, bb = fit.params[-2], fit.params[-1]
            tot = smx.Logit(y[ix], np.column_stack([Ci, X[ix]])).fit(disp=0, maxiter=200).params[-1]
        else:
            co = np.linalg.lstsq(D, y[ix], rcond=None)[0]
            cp, bb = co[-2], co[-1]
            tot = np.linalg.lstsq(np.column_stack([Ci, X[ix]]), y[ix], rcond=None)[0][-1]
        return a, bb, cp, tot
    try:
        a, bb, cp, tot = est(np.arange(len(y)))
    except Exception:  # noqa: BLE001
        return dict(n=len(y))
    rng = np.random.default_rng(SEED)
    ab = []
    for _ in range(B):
        ix = rng.integers(0, len(y), len(y))
        if kind == "binary" and len(np.unique(y[ix])) < 2:
            continue
        try:
            e = est(ix)
            ab.append(e[0] * e[1])
        except Exception:  # noqa: BLE001
            continue
    ab = np.array(ab)
    lo, hi = (np.percentile(ab, [2.5, 97.5]) if len(ab) > 50 else (np.nan, np.nan))
    p = 2 * min((ab <= 0).mean(), (ab >= 0).mean()) if len(ab) > 50 else np.nan
    return dict(n=len(y), a_score_to_layer=a, b_layer_to_outcome=bb, direct=cp, total=tot, indirect=a * bb, indirect_ci_low=lo,
                indirect_ci_high=hi, p_indirect=max(p, 1 / max(len(ab), 1)) if np.isfinite(p) else np.nan,
                proportion_mediated=(a * bb) / (a * bb + cp) if (a * bb + cp) != 0 else np.nan)


# ======================================================================================================== study
class Rosmap(p8.Phase8):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs9")
        for s in ("screen", "deep", "external", "assoc", "biology"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        self.summary["version"] = VERSION

    def step(self, name, fn):
        self.log(f"===== ROSMAP STUDY STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    def pool(self, fname, jobs, label):
        return self._pool(functools.partial(_run, fname), jobs, label)

    # ------------------------------------------------------------------------------------------------ load
    def load(self):
        log, cfg = self.log, self.cfg
        p6.p4.Phase4.load(self)
        self._L = p6.rosmap_logcpm(cfg, log)
        ga = {}
        if cfg.get("gene_annot") and os.path.exists(cfg["gene_annot"]):
            g = pd.read_csv(cfg["gene_annot"], sep="\t", dtype=str)
            ce = mb.find_col(g.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
            cs = mb.find_col(g.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
            if ce and cs:
                ga = dict(zip(g[ce].str.replace(r"\.\d+$", "", regex=True), g[cs].fillna("").str.upper()))
        self.summary["gem"] = build_gem_gmts(cfg["project"], cfg["geneset_dir"], ga, log)
        self.gs = load_collections(cfg["geneset_dir"], log)
        # extra clinical fields
        self.study = {}
        if cfg.get("clinical") and os.path.exists(cfg["clinical"]):
            cl = pd.read_csv(cfg["clinical"], dtype=str)
            ci = mb.find_col(cl.columns, exact=("individualID",))
            cs = next((c for c in cl.columns if c.lower() == "study"), None)
            if ci and cs:
                self.study = dict(zip(cl[ci].map(mb.clean_id), cl[cs]))
        # other omics
        od = os.path.join(cfg["project"], "data", "rosmap_omics")
        bios = None
        for f in glob.glob(os.path.join(od, "biospecimen", "*")) + glob.glob(os.path.join(os.path.dirname(cfg.get("clinical") or "/x"), "*biospecimen*")):
            try:
                bios = _read_any(f)
                break
            except Exception:  # noqa: BLE001
                pass
        Pall = pd.concat([x["P"].assign(individualID=np.asarray(x["indiv"]).astype(str)) for x in self.C if x["short"].startswith("ROSMAP")])
        Pall = Pall.drop_duplicates("individualID")
        self.prot = load_layer(os.path.join(od, "proteomics"), Pall, bios, "proteomics", log) if os.path.isdir(os.path.join(od, "proteomics")) else None
        self.metab = load_layer(os.path.join(od, "metabolomics"), Pall, bios, "metabolomics", log) if os.path.isdir(os.path.join(od, "metabolomics")) else None
        self.summary["layers"] = dict(rnaseq=None if self._L is None else list(self._L.shape),
                                      proteomics=None if self.prot is None else list(self.prot.shape),
                                      metabolomics=None if self.metab is None else list(self.metab.shape))

    # ------------------------------------------------------------------------------------------------ integrity
    def integrity(self):
        ns, sa, sn = (next((x for x in self.C if x["short"] == s), None) for s in ("ROSMAP_NS", "ROSMAP_SEQ_all", "ROSMAP_SEQ_new"))
        rows, flag = [], np.zeros(0, bool)
        if ns is None or sa is None or sn is None:
            raise RuntimeError("both ROSMAP platforms are needed (NanoString and small RNA-seq)")
        idn, ida, idq = (np.asarray([str(v) for v in x["indiv"]], dtype=object) for x in (ns, sa, sn))
        flag = np.zeros(len(idq), bool)
        rows += [dict(check="samples / people NanoString", value=f"{len(idn)} / {len(set(idn))}"),
                 dict(check="samples / people sequencing (all)", value=f"{len(ida)} / {len(set(ida))}"),
                 dict(check="people on both platforms (same individualID)", value=int(len(set(idn) & set(ida))))]
        f_id = np.isin(idq, idn)
        flag |= f_id
        rows.append(dict(check="sequencing-only cohort: people with a NanoString individualID", value=int(f_id.sum())))
        Pn, Pq = ns["P"], sn["P"]
        if "projid" in Pn and "projid" in Pq:
            pj = set(Pn.projid.astype(str).str.replace(r"\.0$", "", regex=True)) - {"", "nan"}
            f_pj = Pq.projid.astype(str).str.replace(r"\.0$", "", regex=True).isin(pj).values
            flag |= f_pj
            rows.append(dict(check="sequencing-only cohort: people with a NanoString projid", value=int(f_pj.sum())))
        fp = [c for c in ("age_death", "female", "pmi", "braak", "ceradsc", "cogdx", "apoe4", "educ") if c in Pn and c in Pq]
        if len(fp) >= 6:
            A_ = Pn[fp].apply(pd.to_numeric, errors="coerce").round(3)
            B_ = Pq[fp].apply(pd.to_numeric, errors="coerce").round(3)
            keyA = set(tuple(np.nan_to_num(r, nan=-999)) for r in A_.values if np.isfinite(r).sum() >= 6)
            f_fp = np.array([np.isfinite(r).sum() >= 6 and tuple(np.nan_to_num(r, nan=-999)) in keyA for r in B_.values])
            flag |= f_fp
            rows.append(dict(check=f"sequencing-only cohort: identical clinical fingerprint ({', '.join(fp)})", value=int(f_fp.sum())))
        keys = sorted(set(ns["Lx"].columns) & set(sa["Lx"].columns))
        if len(keys) >= 30:
            R = p8.corrcols(p6.zcols(ns["Lx"][keys].values).T, p6.zcols(sa["Lx"][keys].values).T)
            same = idn[:, None] == ida[None, :]
            if same.sum() >= 20:
                tr, off = R[same], R[~same]
                auc = p6._auc(np.r_[np.ones(len(tr)), np.zeros(len(off))], np.r_[tr, off])
                thr = max(np.percentile(off, 99.99), np.percentile(tr, 5))
                br, bc = R.argmax(0), R.argmax(1)
                newc = np.where(np.isin(ida, idq))[0]
                hits = [ida[j] for j in newc if R[br[j], j] > thr and bc[br[j]] == j]
                f_pr = np.isin(idq, hits)
                if auc >= 0.95:
                    flag |= f_pr
                else:
                    rows.append(dict(check="miRNA-profile identity test not informative here (AUC < 0.95): its matches are reported, not removed",
                                     value=int(f_pr.sum())))
                rows += [dict(check="miRNA-profile identity test: AUC same person vs different people (calibrated on shared people)", value=round(float(auc), 4)),
                         dict(check="miRNA-profile identity test: median r same / different", value=f"{np.median(tr):.3f} / {np.median(off):.3f}"),
                         dict(check="sequencing-only cohort: hidden duplicates by miRNA profile", value=int(f_pr.sum()))]
        rows.append(dict(check="sequencing-only cohort: people removed", value=int(flag.sum())))
        self.tsv(pd.DataFrame(rows), "I1_cohort_integrity.tsv")
        self.log("integrity: " + "; ".join(f"{r['check']}: {r['value']}" for r in rows))
        self.seq_new_keep = ~flag

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        log, cfg = self.log, self.cfg
        gs = self.gs
        GI = pd.Index(sorted(set().union(*map(set, gs.genes))))
        gpos = {g: i for i, g in enumerate(GI)}
        ns, sa, sn = (next(x for x in self.C if x["short"] == s) for s in ("ROSMAP_NS", "ROSMAP_SEQ_all", "ROSMAP_SEQ_new"))
        keys_all = sorted(set(ns["X"].columns) | set(sa["X"].columns))
        kpos = {k: i for i, k in enumerate(keys_all)}
        srcs = {k: v for k, v in self.eng.src.items()
                if re.match(r"^(mtb_.+_(strong|all)|tarbase_(all|high|low|neural)|consensus_mtb_tarbase)$", k) and len(v)}
        only = self.cfg.get("rosmap_targets")
        if only:
            srcs = {k: v for k, v in srcs.items() if k in only}
        A = {T: p6.target_matrix(s, self.canon, GI, keys_all) for T, s in srcs.items()}
        for T, a in list(A.items()):
            if (a > 0).sum() < 1000:
                del A[T]
                continue
            log(f"target model {T}: {int((a > 0).sum())} links, {int((a.sum(0) > 0).sum())} genes, {int((a.sum(1) > 0).sum())} miRNA keys")
        coll, coll_names = {}, {}
        for c in gs.collection.unique():
            g = gs[gs.collection == c]
            idx = [np.array(sorted(gpos[x] for x in s)) for s in g.genes]
            coll[c] = p5.sets_matrix(idx, len(GI)).tocsr()
            coll_names[c] = list(g.name)
        # gene weights
        w = {"UNIFORM": np.ones(len(GI), np.float32)}
        lo = getattr(self.eng, "loeuf", None)
        if lo is None:
            lo = mb.load_loeuf(cfg.get("gnomad"), log)
        if lo is not None:
            w["CONSTRAINT"] = (1 - lo.rank(pct=True)).reindex(GI).fillna(0).values.astype(np.float32)
        try:
            Wcr, _, Wprim = p5.load_weights(cfg, lambda *a: None)
            v = Wcr[Wprim]
            w["CRISPR"] = (v / v.std()).reindex(GI).fillna(0).values.astype(np.float32)
        except Exception as e:  # noqa: BLE001
            log(f"CRISPR weights not available: {e}")
        cnt = pd.Series(0.0, index=GI)
        for lib, nm, g in p6.prior_lists(cfg["geneset_dir"]):
            if re.search(p6.PRIOR_RX["AD"], nm, re.I):
                cnt[cnt.index.isin(list(g))] += 1
        if (cnt > 0).sum() >= 20:
            w["PRIOR"] = cnt.values.astype(np.float32)
        L = self._L
        w_eng = {}
        if L is not None:
            w["EXPRESSION"] = L.mean(axis=0).reindex(GI).fillna(0).clip(lower=0).values.astype(np.float32)
            ids = pd.Index(np.asarray(sa["indiv"]).astype(str))
            common = [i for i in ids if i in L.index]
            if len(common) >= 60:
                Xs = sa["X"].iloc[[ids.get_loc(i) for i in common]]
                ki = np.array([kpos[k] for k in Xs.columns])
                for T in A:
                    w_eng[T] = p6.engagement_weights(Xs.values.astype(float), ki, A[T], L.loc[common], GI, np.arange(len(common)))
        self.G = dict(A=A, coll=coll, coll_names=coll_names, w=w, w_eng=w_eng, GI=GI)
        # cohorts
        def block(X, rows):
            X = X[[k for k in X.columns if k in kpos]]
            return dict(rows=np.asarray(rows), Xv=X.values.astype(np.float64), kidx=np.array([kpos[k] for k in X.columns]),
                        keys=list(X.columns))
        idn = list(np.asarray(ns["indiv"]).astype(str))
        ida = list(np.asarray(sa["indiv"]).astype(str))
        on_seq = np.isin(idn, ida)
        keep_new = getattr(self, "seq_new_keep", np.ones(len(sn["indiv"]), bool))
        D = {}
        D["NS"] = self._cohort("NS", [(ns["X"], ns["P"], ns["indiv"], "NanoString")])
        D["NS_excl"] = self._cohort("NS_excl", [(ns["X"][~on_seq], ns["P"][~on_seq], np.asarray(ns["indiv"])[~on_seq], "NanoString")])
        D["SEQ_all"] = self._cohort("SEQ_all", [(sa["X"], sa["P"], sa["indiv"], "sequencing")])
        D["SEQ_new"] = self._cohort("SEQ_new", [(sn["X"][keep_new], sn["P"][keep_new], np.asarray(sn["indiv"])[keep_new], "sequencing")])
        ck = sorted(set(ns["X"].columns) & set(sa["X"].columns))
        D["POOLED"] = self._cohort("POOLED", [(ns["X"][ck], ns["P"], ns["indiv"], "NanoString"), (sa["X"][ck], sa["P"], sa["indiv"], "sequencing")])
        for nm, d in D.items():
            n0 = 0
            bl = []
            for X, rows in d.pop("raw_blocks"):
                bl.append(block(X, rows))
                n0 += len(rows)
            d["blocks"] = bl
            d["keys"] = sorted(set().union(*[set(b["keys"]) for b in bl]))
        self.D = D
        # 230 people on both platforms (same order) for cross-platform reproducibility
        both = [i for i in idn if i in set(ida)]
        self.pairs230 = None
        if len(both) >= 30:
            Xa = ns["X"].iloc[[idn.index(i) for i in both]][ck]
            Xb = sa["X"].iloc[[ida.index(i) for i in both]][ck]
            self.pairs230 = (dict(n=len(both), blocks=[block(Xa, np.arange(len(both)))]),
                             dict(n=len(both), blocks=[block(Xb, np.arange(len(both)))]))
        # paired layers
        for nm, d in D.items():
            d["cv_mrna"] = self._layer_cv(d, L, rnaseq=True)
            d["cv_protein"] = self._layer_cv(d, self.prot, rnaseq=False)
            d["cv"] = d["cv_mrna"]
            d["metab"] = self.metab
        self.tsv(pd.DataFrame([dict(cohort=nm, samples=d["n"], people=len(set(d["groups"])),
                                    duplicated_people=int(pd.Series(d["groups"]).duplicated().sum()),
                                    mirna_keys=len(d["keys"]), platforms=",".join(pd.unique(d["P"].platform)),
                                    rnaseq_people=0 if d["cv_mrna"] is None else len(d["cv_mrna"]["rows"]),
                                    proteomics_people=0 if d["cv_protein"] is None else len(d["cv_protein"]["rows"]),
                                    tasks=", ".join(f"{t['name']}[{'/'.join(f'{x[0]}:{len(x[3])}' for x in t['tiers'])}]" for t in d["tasks"]))
                               for nm, d in D.items()]), "C0_cohorts.tsv")
        self.Ts = list(A)
        self.colls = [c for c in COLLS if c in coll]
        self.Ws = [x for x in WEIGHTS if x in w or (x == "ENGAGEMENT" and w_eng)]
        self.configs = [(T, c, W, M) for T in self.Ts for c in self.colls for W in self.Ws for M in METHODS]
        self.ref = (self.T_safe_ref(), "KEGG", "UNIFORM", "SUM")
        _R.clear()
        _R.update(G=self.G, D=D, dir=self.J, pairs230=self.pairs230, n_perm=int(cfg.get("n_permutations", 200)))
        log(f"prepared: {len(D)} cohorts, {len(self.Ts)} target databases, {len(self.colls)} collections "
            f"({', '.join(f'{c}:{len(coll_names[c])}' for c in self.colls)}), {len(self.Ws)} weights, {len(METHODS)} scoring methods "
            f"-> {len(self.configs)} combinations")

    def T_safe_ref(self):
        newest = getattr(self.eng, "newest_mtb", None)
        for k in [f"mtb_{newest}_strong"] + [t for t in self.Ts if t.endswith("_strong")]:
            if k in self.Ts:
                return k
        return self.Ts[0]

    def _cohort(self, name, parts):
        Ps, blocks, start = [], [], 0
        for X, P, ind, pf in parts:
            P = P.reset_index(drop=True).copy()
            P["platform"] = pf
            P["individualID"] = np.asarray(ind).astype(str)
            P["study"] = P.individualID.map(self.study) if self.study else np.nan
            Ps.append(P)
            blocks.append((X.reset_index(drop=True), np.arange(start, start + len(P))))
            start += len(P)
        P = pd.concat(Ps, ignore_index=True)
        n = len(P)
        d = dict(name=name, n=n, P=P, indiv=P.individualID.values, groups=P.individualID.values, raw_blocks=blocks)
        for c in ("age_death", "female", "pmi"):
            P[c] = pd.to_numeric(P.get(c), errors="coerce")
        base = P[["age_death", "female", "pmi"]].copy()
        base = base.fillna(base.median())
        if P.platform.nunique() > 1:
            base["platform_seq"] = (P.platform == "sequencing").astype(float)
        d["base_cov"] = base.values.astype(float)
        d["base_names"] = list(base.columns)
        # covariate blocks for tiers
        tech = pd.DataFrame(index=P.index)
        for c in P.columns:
            if re.search(p8.TECH_RX, c, re.I) and c != "pmi":
                num = pd.to_numeric(P[c], errors="coerce")
                if (num.notna().mean() >= 0.8 and num.nunique() >= 2) or 2 <= P[c].nunique() <= 60:
                    tech[c] = P[c].values
        tot = []
        for X, rows in blocks:
            tot.append(pd.Series(np.log10(np.asarray(X).sum(1) + 1), index=rows))
        tech["log_total_mirna"] = pd.concat(tot).sort_index().values
        blocks_cov = {"technical": p8.onehot(tech.loc[:, tech.nunique() > 1])}
        if self._L is not None:
            Lx = self._L
            expressed = Lx.columns[(Lx.median(axis=0) >= 1).values]
            comp = p8.marker_indices(Lx[expressed], p8.BRAIN_MARKERS).reindex(P.individualID).reset_index(drop=True)
            if comp.notna().all(axis=1).sum() >= 60:
                blocks_cov["composition"] = comp
        blocks_cov["pathology"] = P[[c for c in ("braak", "cerad_path", "apoe4", "educ") if c in P]].apply(pd.to_numeric, errors="coerce")
        d["cov_blocks"] = blocks_cov
        order = [("technical", ["technical"])]
        if "composition" in blocks_cov:
            order.append(("composition", ["technical", "composition"]))
        order.append(("full", ["technical"] + (["composition"] if "composition" in blocks_cov else []) + ["pathology"]))
        # outcomes
        dx = P.dx.astype(str).values if "dx" in P else np.array([""] * n)
        num = lambda c: pd.to_numeric(P[c], errors="coerce").values.astype(float) if c in P else np.full(n, np.nan)  # noqa: E731
        outs = [("AD_vs_CTRL", "binary", np.where(dx == "AD", 1.0, np.where(dx == "CTRL", 0.0, np.nan))),
                ("MCI_vs_CTRL", "binary", np.where(dx == "MCI", 1.0, np.where(dx == "CTRL", 0.0, np.nan))),
                ("AD_vs_MCI", "binary", np.where(dx == "AD", 1.0, np.where(dx == "MCI", 0.0, np.nan))),
                ("stage_trend", "continuous", pd.Series(dx).map({"CTRL": 0.0, "MCI": 1.0, "AD": 2.0}).values.astype(float)),
                ("pathAD_vs_pathCTRL", "binary", num("pathAD")), ("mmse_lv", "continuous", num("mmse_lv")),
                ("braak", "continuous", num("braak")), ("cerad_path", "continuous", num("cerad_path")),
                ("resilience_mmse_given_pathology", "continuous", num("mmse_lv"))]
        tasks = []
        for nm, kind, y in outs:
            m = np.isfinite(y)
            C = d["base_cov"]
            if nm == "resilience_mmse_given_pathology":
                pa = np.column_stack([num("braak"), num("cerad_path")])
                m &= np.isfinite(pa).all(1)
                C = np.column_stack([C, np.nan_to_num(pa)])
            if kind == "binary" and not binary_ok(y[m], 20):
                continue
            if kind == "continuous" and m.sum() < 60:
                continue
            rows = np.where(m)[0]
            tiers = [("base", rows, C[rows], y[rows])]
            for tname, bl in order:
                if tname == "full" and nm not in COG:
                    continue
                V = np.column_stack([blocks_cov[b].values[rows] for b in bl if blocks_cov[b].shape[1]])
                ok = np.isfinite(V).all(1)
                if ok.sum() < 60 or (kind == "binary" and not binary_ok(y[rows][ok], 15)):
                    continue
                Vk = V[ok][:, V[ok].std(0) > 0]
                tiers.append((tname, rows[ok], np.column_stack([C[rows][ok], Vk]), y[rows][ok]))
            tasks.append(dict(name=nm, kind=kind, seed=zlib.crc32(f"{name}|{nm}".encode()) % (2 ** 31), tiers=tiers,
                              clin_names=d["base_names"] + (["braak", "cerad_path"] if nm.startswith("resilience") else [])))
        d["tasks"] = tasks
        vf = pd.DataFrame({c: num(c) for c in ("age_death", "female", "pmi", "educ", "apoe4", "braak", "cerad_path", "mmse_lv")})
        for c in tech.columns:
            vf[c] = tech[c].values
        if "composition" in blocks_cov:
            for c in blocks_cov["composition"].columns:
                vf[f"cells_{c}"] = blocks_cov["composition"][c].values
        if P.study.notna().any():
            vf["study_ROS"] = (P.study.astype(str).str.upper() == "ROS").astype(float).where(P.study.notna())
        d["varframe"] = vf
        return d

    def _layer_cv(self, d, M, rnaseq):
        if M is None:
            return None
        ids = d["indiv"]
        rows = np.array([i for i, x in enumerate(ids) if x in M.index])
        if len(rows) < 60 or len(d["blocks"]) != 1:
            return None
        cols = M.columns[(M.median(axis=0) >= 1).values] if rnaseq else M.columns
        Lm = M.loc[ids[rows], cols]
        gi = self.G["GI"].get_indexer(Lm.columns)
        ok = gi >= 0
        Z = np.zeros((len(rows), len(self.G["GI"])), np.float32)
        Z[:, gi[ok]] = p6.zcols(Lm.values[:, ok])
        has = np.zeros(len(self.G["GI"]), np.float32)
        has[gi[ok]] = 1
        parts = [np.ones(len(rows)), d["base_cov"][rows]]
        comp = d["cov_blocks"].get("composition")
        if comp is not None:
            cc = comp.iloc[rows]
            parts.append(cc.fillna(cc.median()).values)
        return dict(rows=rows, Z=Z, has=has, Cint=np.column_stack(parts))

    # ------------------------------------------------------------------------------------------------ steps
    def screen(self):
        order = sorted(self.configs, key=lambda c: (c[3] != "PLAGE", c[1] not in ("GOBP",)))
        self.pool("_job_screen", order, "screen")
        rows = [pd.read_pickle(f) for f in glob.glob(os.path.join(self.J, "screen", "*.pkl"))]
        S = pd.DataFrame(rows)
        self.tsv(S, "S1_screen_all_combinations.tsv")
        disc, val = "NS_AD_vs_CTRL_PW+clin", "SEQ_new_AD_vs_CTRL_PW+clin"
        marg = []
        for fac in ("T", "collection", "W", "method"):
            for lv, g in S.groupby(fac):
                r = dict(factor=fac, level=lv, n_combinations=len(g))
                for c in (disc, val, "NS_mmse_lv_PW+clin", "SEQ_new_mmse_lv_PW+clin", "crossplatform_median_rho",
                          "NS_construct_specific_specificity", "NS_usable"):
                    if c in g:
                        r[f"median_{c}"] = g[c].median()
                        r[f"best_{c}"] = g[c].max()
                marg.append(r)
        self.tsv(pd.DataFrame(marg), "S2_screen_by_factor.tsv")
        sel = {}
        if disc in S and S[disc].notna().any():
            b = S.loc[S[disc].idxmax()]
            sel["primary (best in discovery NanoString)"] = tuple(b[["T", "collection", "W", "method"]])
        if val in S and S[val].notna().any():
            b = S.loc[S[val].idxmax()]
            sel["reverse (best in sequencing)"] = tuple(b[["T", "collection", "W", "method"]])
        cc = "NS_construct_specific_specificity"
        if cc in S and S[cc].notna().any():
            b = S[S.W != "ENGAGEMENT"].sort_values(cc, ascending=False).iloc[0]
            sel["construct (own-pathway repression, label-free)"] = tuple(b[["T", "collection", "W", "method"]])
        sel["reference (phase 7)"] = self.ref
        for fac in ("collection", "method"):
            for lv, g in S.groupby(fac):
                if disc in g and g[disc].notna().any():
                    b = g.loc[g[disc].idxmax()]
                    sel[f"best {fac} = {lv}"] = tuple(b[["T", "collection", "W", "method"]])
        deep, why = [], {}
        for k, v in sel.items():
            if v not in deep:
                deep.append(v)
            why.setdefault(v, []).append(k)
        self.deep = deep
        self.full = {deep.index(sel[k]) for k in sel if k.startswith(("primary", "reference"))}
        out = []
        for i, c in enumerate(deep):
            r = S[(S["T"] == c[0]) & (S.collection == c[1]) & (S.W == c[2]) & (S.method == c[3])]
            out.append(dict(config=i, T=c[0], collection=c[1], W=c[2], method=c[3], why="; ".join(why[c]), full_panel=i in self.full,
                            **({k: r[k].iloc[0] for k in r.columns if k not in ("T", "collection", "W", "method")} if len(r) else {})))
        self.tsv(pd.DataFrame(out), "S3_selected_combinations.tsv")
        _R["deep"] = deep
        self.log(f"selected {len(deep)} combinations; full panel for {sorted(self.full)}: {[deep[i] for i in sorted(self.full)]}")

    def deep_models(self):
        jobs = []
        for ci in range(len(self.deep)):
            full = ci in self.full
            for cname in (("NS", "SEQ_new", "NS_excl", "SEQ_all", "POOLED") if full else ("NS", "SEQ_new")):
                for t in self.D[cname]["tasks"]:
                    if full or t["name"] in SCREEN_TASKS:
                        jobs.append((ci, cname, t["name"], full))
        jobs.sort(key=lambda j: (not j[3], j[1] != "POOLED"))
        self.pool("_job_deep", jobs, "model panel")
        ext = [(ci, a, b, t) for ci in range(len(self.deep)) for a, b in (("NS", "SEQ_new"), ("SEQ_new", "NS"), ("NS_excl", "SEQ_new"))
               for t in ("AD_vs_CTRL", "mmse_lv", "MCI_vs_CTRL", "stage_trend") if ci in self.full or t in SCREEN_TASKS]
        self.pool("_job_external", ext, "external validation")

    def associations(self):
        jobs = [(ci, c) for ci in self.full for c in ("NS", "SEQ_new", "NS_excl", "SEQ_all")]
        self.pool("_job_assoc", jobs, "associations")
        A = []
        for f in glob.glob(os.path.join(self.J, "assoc", "*.pkl")):
            A += pd.read_pickle(f)
        A = pd.DataFrame(A)
        if not len(A):
            return
        self.tsv(A, "A1_associations_per_group.tsv.gz")
        rows = []
        for (ci, outc, tier, ver), g in A[A.cohort.isin(["NS", "SEQ_new"])].groupby(["config", "outcome", "tier", "version"]):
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
            pfe = 2 * stats.norm.sf(np.abs(zfe))
            re_ = [p8.random_effects([x, y], [u, v]) for x, y, u, v in zip(fa, fb, va, vb)]
            rep = ((a.fdr < 0.05) & (np.sign(a.z) == np.sign(b.z)) & (b.p < 0.05)) | ((b.fdr < 0.05) & (np.sign(a.z) == np.sign(b.z)) & (a.p < 0.05))
            M = pd.DataFrame(dict(config=ci, outcome=outc, tier=tier, version=ver, pathway=com, z_NS=a.z.values, z_SEQ=b.z.values,
                                  fdr_NS=a.fdr.values, fdr_SEQ=b.fdr.values, pooled_r_fixed=np.tanh(fe.values), z_fixed=zfe.values,
                                  p_fixed=pfe, I2=[x[3] for x in re_], z_random=[x[1] for x in re_], replicated=rep.values))
            M["fdr_fixed"] = p8.bh(M.p_fixed.values)
            rows.append(M)
        if not rows:
            return
        M = pd.concat(rows)
        self.tsv(M, "A2_replication_and_meta.tsv.gz")
        summ = M.groupby(["config", "outcome", "tier", "version"]).apply(lambda g: pd.Series(dict(
            n_groups=len(g), rho_z_NS_vs_SEQ=stats.spearmanr(g.z_NS, g.z_SEQ)[0], fdr_hits_NS=int((g.fdr_NS < 0.05).sum()),
            fdr_hits_SEQ=int((g.fdr_SEQ < 0.05).sum()), replicated=int(g.replicated.sum()),
            meta_fdr_hits=int((g.fdr_fixed < 0.05).sum()),
            meta_fdr_hits_consistent=int(((g.fdr_fixed < 0.05) & (np.sign(g.z_NS) == np.sign(g.z_SEQ))).sum())))).reset_index()
        self.tsv(summ, "A3_replication_summary.tsv")
        top = {}
        base = M[(M.tier == "base") & (M.version == "raw")]
        for (ci, outc), g in base.groupby(["config", "outcome"]):
            g = g[np.sign(g.z_NS) == np.sign(g.z_SEQ)].sort_values("p_fixed")
            pick = list(g[g.replicated].pathway) + [p for p in g.pathway if p not in set(g[g.replicated].pathway)]
            if outc in ("AD_vs_CTRL", "mmse_lv", "braak", "resilience_mmse_given_pathology"):
                top.setdefault(ci, {})[outc] = pick[:20]
        _R["top"] = top

    def biology(self):
        jobs = [(ci, c) for ci in self.full for c in ("NS", "SEQ_new")]
        self.pool("_job_biology", jobs, "biology")

    def reliability(self):
        """Clinical / technical overlap with the scores, drop-one-variable models (primary combination)."""
        prim = min(self.full) if self.full else 0
        cfg = self.deep[prim]
        rows, drop = [], []
        for cname in ("NS", "SEQ_new"):
            d = self.D[cname]
            S, pn = cohort_scores(d, cfg)
            if S is None:
                continue
            tag = dict(config=prim, cohort=cname)
            d2 = dict(d, tasks8=[dict(t, tiers=[t["tiers"][0]]) for t in d["tasks"] if t["name"] in SCREEN_TASKS])
            p8._G8["cap"] = 5000
            rows += p8.clinical_overlap(d2, S, pn, tag)
            drop += p8.drop_one(d2, S, tag)
        if rows:
            self.tsv(pd.DataFrame(rows), "K1_clinical_and_technical_variables_vs_scores.tsv")
        if drop:
            self.tsv(pd.DataFrame(drop), "K3_drop_one_clinical_variable.tsv")

    def collect(self):
        acc = {k: [] for k in ("rows", "perm", "strata", "common", "leak", "repeats")}
        for f in glob.glob(os.path.join(self.J, "deep", "*.pkl")):
            o = pd.read_pickle(f)
            for k in acc:
                acc[k] += o.get(k, [])
        if acc["rows"]:
            M = pd.concat(acc["rows"], ignore_index=True)
            self.tsv(M, "M1_models_all_metrics.tsv.gz")
            self.M = M
            ov = M[(M.alg == "LR_L2") & (M.tier == "base") & (M.features.isin(["clinical", "PW", "PW+clin"]))]
            self.tsv(ov, "M4_overlap_versions_LR.tsv")
        if acc["repeats"]:
            self.tsv(pd.concat(acc["repeats"], ignore_index=True), "M1b_repeated_cv.tsv.gz")
        for k, nm in (("perm", "M3_permutation_tests.tsv"), ("strata", "M6_strata.tsv"), ("common", "M5_commonality.tsv"),
                      ("leak", "I2_fold_leak_check.tsv")):
            if acc[k]:
                self.tsv(pd.DataFrame(acc[k]), nm)
        if acc["leak"]:
            lk = pd.DataFrame(acc["leak"])
            self.summary["people_in_train_and_test_max"] = int(lk.people_in_train_and_test.max())
        X = []
        for f in glob.glob(os.path.join(self.J, "external", "*.pkl")):
            X += pd.read_pickle(f)
        if X:
            self.tsv(pd.DataFrame(X), "M7_external_validation.tsv")
        B = {k: [] for k in ("drivers", "together", "construct", "construct_path", "mediation", "metab")}
        for f in glob.glob(os.path.join(self.J, "biology", "*.pkl")):
            o = pd.read_pickle(f)
            for k in B:
                B[k] += o.get(k, [])
        for k, nm in (("drivers", "B1_mirna_drivers.tsv.gz"), ("together", "B2_pathway_plus_driver_models.tsv"),
                      ("construct", "B3_own_pathway_repression_mrna_protein.tsv"), ("construct_path", "B3b_own_pathway_repression_per_group.tsv.gz"),
                      ("mediation", "B4_mediation.tsv"), ("metab", "B5_metabolites.tsv")):
            if B[k]:
                D = pd.DataFrame(B[k])
                if k == "mediation" and "p_indirect" in D:
                    D["fdr_indirect"] = p8.bh(D.p_indirect.values)
                self.tsv(D, nm)

    def figures(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        p = os.path.join(self.T, "S1_screen_all_combinations.tsv")
        if os.path.exists(p):
            S = pd.read_csv(p, sep="\t")
            a, b = "NS_AD_vs_CTRL_PW+clin", "SEQ_new_AD_vs_CTRL_PW+clin"
            if a in S and b in S:
                fig, ax = plt.subplots(figsize=(3.5, 3.2))
                for m, mk in zip(METHODS, "osD^v"):
                    g = S[S.method == m]
                    ax.scatter(g[a], g[b], s=6, marker=mk, alpha=0.5, label=m)
                lo = np.nanmin([S[a].min(), S[b].min()])
                ax.plot([lo, 1], [lo, 1], color="#BBBBBB", lw=0.6)
                ax.set_xlabel("discovery AUC (NanoString CV)")
                ax.set_ylabel("validation AUC (sequencing CV)")
                ax.set_title(f"{len(S)} combinations, rho = {stats.spearmanr(S[a], S[b], nan_policy='omit')[0]:.2f}", loc="left")
                ax.legend(frameon=False, fontsize=7, markerscale=2)
                fig.savefig(os.path.join(self.F, "F1_discovery_vs_validation.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
                H = S.groupby(["collection", "method"])[a].max().unstack()
                fig, ax = plt.subplots(figsize=(4.5, 2.8))
                im = ax.imshow(H.values, cmap="viridis", aspect="auto")
                ax.set_xticks(range(H.shape[1]))
                ax.set_xticklabels(H.columns)
                ax.set_yticks(range(H.shape[0]))
                ax.set_yticklabels(H.index)
                for i in range(H.shape[0]):
                    for j in range(H.shape[1]):
                        if np.isfinite(H.values[i, j]):
                            ax.text(j, i, f"{H.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
                fig.colorbar(im, ax=ax, label="best discovery AUC")
                fig.savefig(os.path.join(self.F, "F2_collection_by_method.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        if hasattr(self, "M"):
            prim = min(self.full) if self.full else 0
            M = self.M[(self.M.config == prim) & (self.M.task == "AD_vs_CTRL") & (self.M.tier == "base") & (self.M.features == "PW+clin")]
            if len(M):
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True)
                for ax, c in zip(axs, ("NS", "SEQ_new")):
                    g = M[M.cohort == c].sort_values("pooled_auc")
                    ax.errorbar(g.pooled_auc, range(len(g)), xerr=[g.pooled_auc - g.auc_ci_low, g.auc_ci_high - g.pooled_auc],
                                fmt="o", color="#1F3F73", ms=3, lw=0.8)
                    cl = self.M[(self.M.config == prim) & (self.M.task == "AD_vs_CTRL") & (self.M.tier == "base") &
                                (self.M.features == "clinical") & (self.M.cohort == c) & (self.M.alg == "LR_L2")]
                    if len(cl):
                        ax.axvline(cl.pooled_auc.iloc[0], color="#9A9A9A", ls="--", lw=0.8)
                    ax.set_yticks(range(len(g)))
                    ax.set_yticklabels(g.alg)
                    ax.set_title(c, loc="left")
                    ax.set_xlabel("AD vs control AUC (95% CI)")
                fig.savefig(os.path.join(self.F, "F3_algorithms_primary.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "A2_replication_and_meta.tsv.gz")
        if os.path.exists(p) and self.full:
            A = pd.read_csv(p, sep="\t")
            A = A[(A.config == min(self.full)) & (A.outcome == "AD_vs_CTRL") & (A.tier == "base")]
            if len(A):
                fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
                for ax, ver in zip(axs, ("raw", "specific")):
                    g = A[A.version == ver]
                    ax.scatter(g.z_NS, g.z_SEQ, s=5, alpha=0.5, color=np.where(g.replicated, "#C44E52", "#5B8DB8"))
                    ax.axhline(0, color="#BBBBBB", lw=0.6)
                    ax.axvline(0, color="#BBBBBB", lw=0.6)
                    ax.set_title(f"{ver}: rho = {stats.spearmanr(g.z_NS, g.z_SEQ)[0]:.2f}, replicated = {int(g.replicated.sum())}", loc="left")
                    ax.set_xlabel("AD association, NanoString (z)")
                axs[0].set_ylabel("AD association, sequencing (z)")
                fig.savefig(os.path.join(self.F, "F4_replication.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)

    def report(self):
        L = [f"# miRBurden ROSMAP study (v{VERSION})", "", "```", json.dumps(PLAN9, indent=1), "```", "", "## Steps", ""]
        L += [f"- {k}: {v}" for k, v in self.summary.get("steps", {}).items()]
        L += ["", "```", json.dumps({k: v for k, v in self.summary.items() if k != "steps"}, indent=1, default=str), "```"]
        for nm in ("I1_cohort_integrity.tsv", "C0_cohorts.tsv", "S3_selected_combinations.tsv", "S2_screen_by_factor.tsv",
                   "M3_permutation_tests.tsv", "A3_replication_summary.tsv", "B3_own_pathway_repression_mrna_protein.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                L += ["", f"## {nm}", "", "```", pd.read_csv(p, sep="\t").head(60).round(3).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_rosmap.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_rosmap.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.step("load", self.load)
        self.step("integrity", self.integrity)
        self.step("prepare", self.prepare)
        if hasattr(self, "configs"):
            self.step("screen", self.screen)
            if hasattr(self, "deep"):
                self.step("model_panel", self.deep_models)
                self.step("associations", self.associations)
                self.step("biology", self.biology)
                self.step("reliability", self.reliability)
            self.step("collect", self.collect)
            self.step("figures", self.figures)
        self.step("report", self.report)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# ======================================================================================================== self-test
def selftest9(out, log):
    os.makedirs(out, exist_ok=True)
    res = {f"phase8_{k}": v for k, v in p8.selftest8(os.path.join(out, "phase8"), lambda *a: None).items()}
    rng = np.random.default_rng(9)
    # grouped folds never split a person; stratification holds
    y = (rng.random(300) > 0.5).astype(float)
    g = np.repeat(np.arange(150), 2)
    f = gfolds(y, "binary", g, 1)
    res["grouped_folds_keep_people_together"] = bool(pd.Series(f).groupby(g).nunique().max() == 1)
    yc = rng.normal(size=300)
    fc = gfolds(yc, "continuous", g, 2)
    res["grouped_folds_continuous"] = bool(pd.Series(fc).groupby(g).nunique().max() == 1 and np.bincount(fc).min() >= 20)
    # DeLong against the Mann-Whitney AUC and a known paired comparison
    s1 = y + rng.normal(0, 1, 300)
    s2 = rng.normal(size=300)
    a, se, _ = delong(y, s1)
    from sklearn.metrics import roc_auc_score
    res["delong_auc_matches_sklearn"] = bool(abs(a - roc_auc_score(y, s1)) < 1e-9 and 0 < se < 0.05)
    dd, se2, p = delong(y, s1, s2)
    res["delong_paired_detects_difference"] = bool(p < 1e-4)
    # metrics
    m = metrics_binary(y, 1 / (1 + np.exp(-2 * s1)), 0.5)
    res["metrics_binary_sane"] = bool(0.7 < m["auc"] < 0.95 and -1 <= m["mcc"] <= 1 and 0 < m["brier"] < 0.25)
    mc = metrics_cont(yc, yc + rng.normal(0, 0.5, 300))
    res["metrics_continuous_sane"] = bool(mc["spearman"] > 0.8 and mc["rmse"] < 0.7)
    # every algorithm fits and predicts
    Xs = rng.normal(size=(300, 20))
    yy = (Xs[:, 0] + rng.normal(0, 0.7, 300) > 0).astype(float)
    ok = {}
    for alg in ALGS_BIN:
        mdl = make_alg(alg, "binary")
        mdl.fit(Xs[:200], yy[:200])
        ok[alg] = roc_auc_score(yy[200:], predict(mdl, "binary", Xs[200:]))
    res["all_classifiers_learn"] = bool(min(ok.values()) > 0.6)
    res["classifier_aucs"] = {k: round(v, 3) for k, v in ok.items()}
    yr = Xs[:, 0] + rng.normal(0, 0.7, 300)
    okr = {}
    for alg in ALGS_CONT:
        mdl = make_alg(alg, "continuous")
        mdl.fit(Xs[:200], yr[:200])
        okr[alg] = stats.spearmanr(yr[200:], mdl.predict(Xs[200:]))[0]
    res["all_regressors_learn"] = bool(min(okr.values()) > 0.4)
    # scoring methods on a toy world: every method returns usable scores and ZSUM is not dominated by one abundant miRNA
    nk, ng, P = 40, 300, 25
    A = (rng.random((nk, ng)) < 0.05).astype(np.float32)
    sets = [np.sort(rng.choice(ng, 25, replace=False)) for _ in range(P)]
    Sc = p5.sets_matrix(sets, ng).tocsr()
    X = np.exp(rng.normal(3, 1, (200, nk)))
    X[:, 0] *= 200                                       # one dominant miRNA
    _R.clear()
    _R.update(G=dict(A={"T": A}, coll={"C": Sc}, coll_names={"C": [f"P{j}" for j in range(P)]},
                     w={"UNIFORM": np.ones(ng, np.float32)}, w_eng={}, GI=pd.Index([f"g{i}" for i in range(ng)])))
    b = dict(rows=np.arange(200), Xv=X, kidx=np.arange(nk), keys=[f"m{i}" for i in range(nk)])
    d = dict(n=200, blocks=[b])
    dom = {}
    for M in METHODS:
        S, pn = cohort_scores(d, ("T", "C", "UNIFORM", M))
        res[f"method_{M}_usable"] = bool(S is not None and S.shape[1] >= 10)
        if S is not None:
            tgt = [j for j in range(len(pn)) if A[0, sets[int(pn[j][1:])]].sum() > 0]
            dom[M] = float(np.nanmedian([abs(np.corrcoef(S[:, j], np.log(X[:, 0]))[0, 1]) for j in tgt])) if tgt else np.nan
    res["dominance_by_one_mirna"] = {k: round(v, 3) for k, v in dom.items()}
    res["zsum_reduces_dominance"] = bool(dom.get("ZSUM", 1) < dom.get("SUM", 0))
    # mediation recovers a planted indirect effect
    n = 600
    xx = rng.normal(size=n)
    mm = 0.6 * xx + rng.normal(size=n)
    yb = (0.8 * mm + rng.normal(size=n) > 0).astype(float)
    md = mediation(xx, mm, yb, rng.normal(size=(n, 2)), "binary", B=200)
    res["mediation_detects_indirect"] = bool(md["indirect_ci_low"] > 0 and md["proportion_mediated"] > 0.5)
    # metabolic model parsers
    js = os.path.join(out, "toy_recon.json")
    json.dump(dict(genes=[dict(id="1_AT1", name="HK1"), dict(id="2_AT1", name="PFKM")],
                   reactions=[dict(id="R1", subsystem="Glycolysis", gene_reaction_rule="1_AT1 or 2_AT1")]), open(js, "w"))
    res["parser_bigg_json"] = bool(gem_from_bigg_json(js) == {"Glycolysis": {"HK1", "PFKM"}})
    yml = '- reactions:\n    - !!omap\n      - id: "MAR1"\n      - gene_reaction_rule: "ENSG1 or ENSG2"\n      - subsystem:\n        - "Glycolysis"\n      - confidence_score: 0\n'
    res["parser_humangem_yml"] = bool(gem_from_humangem_yml(yml, {"ENSG1": "HK1", "ENSG2": "PFKM"}) == {"Glycolysis": {"HK1", "PFKM"}})
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool) and k != "phase8_phase7_xgboost_available")
    with open(os.path.join(out, "selftest_rosmap.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    log(f"ROSMAP-study self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        log = mb.Log(os.path.join(args.out, "selftest_rosmap.log"))
        return 0 if selftest9(args.out, log)["passed"] else 2
    if args.cmd == "fetch":
        fetch9(args.project, mb.Log())
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_rosmap")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_rosmap.log"))
    log(f"miRBurden ROSMAP study v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_rosmap")
    for ov in ("config_phase2_overrides.json", "config_rosmap_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_rosmap.json"), "w") as fh:
        json.dump(dict(PLAN9, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Rosmap(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
