#!/usr/bin/env python
"""
miRBurden phase 3 - core: one miRNA unit shared by every platform, normalization-invariant scores, cohort loaders,
statistics. Imported by mirburden3.py.

Why AD miRNA findings disagree between studies, and what this module does about it
  1. Every platform reports relative abundance. A per-sample scale factor (library size, housekeeping, global
     shift of the miRNome) and a per-miRNA platform bias (probe / ligation efficiency) both enter log abundance
     additively:  log x_im = log t_im + a_i + b_m.
  2. A score that is a ZERO-SUM LOG-CONTRAST,  s_i = sum_m v_m log x_im  with  sum_m v_m = 0, is exactly invariant to
     a_i (it cancels) and to b_m (it becomes a constant that no association test sees). Per-miRNA tests and the usual
     z-score signatures are not.
  3. Within a cohort, AD effects of single miRNAs mostly follow that cohort's dominant axis (neuronal composition in
     one cohort, something technical in another), so the lists differ between cohorts. Weights defined WITHOUT AD
     labels (cell-composition axes, CRISPR target dependency) and aggregated over many miRNAs are the remedy.
"""
from __future__ import annotations

import gzip
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden2 as m2  # noqa: E402

NORMALIZATIONS = ["CPM_total", "upper_quartile", "median_ratio", "CPM_without_top5", "quantile"]


# --------------------------------------------------------------------------------------------------
# 1. the shared unit: miRNA stem (number + letter); arms and paralogous precursors summed on the linear scale
# --------------------------------------------------------------------------------------------------
_STEM = re.compile(r"^(mir|let)-?(\d+[a-z]?)(?=$|[-._])")


def stems_of(name):
    out = []
    for p in re.split(r"[_/;,+|]|\s+", str(name)):
        p = p.strip().lower()
        if not p:
            continue
        p = re.sub(r"^(hsa|mmu|rno)-", "", p)
        m = _STEM.match(p)
        if m:
            out.append(f"{m.group(1)}-{m.group(2)}")
    return sorted(set(out))


def build_canon(feature_lists):
    """Union-find over stems so that a probe measuring two stems (e.g. 'hsa-miR-20a_hsa-miR-20b') defines one key
    that every cohort builds the same way."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for feats in feature_lists:
        for f in feats:
            st = stems_of(f)
            for s in st:
                find(s)
            for s in st[1:]:
                parent[find(s)] = find(st[0])
    groups = defaultdict(list)
    for s in list(parent):
        groups[find(s)].append(s)
    canon = {}
    for mem in groups.values():
        key = "+".join(sorted(mem))
        for s in mem:
            canon[s] = key
    return canon


def key_of(name, canon):
    st = stems_of(name)
    if not st:
        return None
    return canon.get(st[0], st[0])


def to_keys(A, canon):
    """A: samples x features on the LINEAR scale -> samples x keys (sum)."""
    cols = defaultdict(list)
    for f in A.columns:
        k = key_of(f, canon)
        if k:
            cols[k].append(f)
    return pd.DataFrame({k: A[v].sum(axis=1, min_count=1) for k, v in cols.items()}, index=A.index)


# --------------------------------------------------------------------------------------------------
# 2. log abundance, filters, normalizations, log-contrasts
# --------------------------------------------------------------------------------------------------
def fill_missing(K):
    K = K.copy()
    for c in K.columns:
        v = K[c]
        if v.isna().any():
            pos = v[v > 0]
            K[c] = v.fillna(0.5 * pos.min() if len(pos) else 0.0)
    return K


def logcpm(K):
    K = fill_missing(K)
    lib = K.sum(axis=1).replace(0, np.nan)
    return np.log2(K.div(lib, axis=0) * 1e6 + 1.0)


def expressed_keys(K, kind):
    det = (K > 0).mean()
    nonmiss = K.notna().mean()
    L = logcpm(K)
    med = (2 ** L - 1).median()
    if kind == "counts":
        ok = (nonmiss >= 0.8) & (det >= 0.8) & (med >= 5)
    else:
        ok = (nonmiss >= 0.8) & (med >= med[nonmiss >= 0.8].quantile(0.2))
    return list(K.columns[ok.values])


def normalize(K, method):
    """Alternative normalizations of a key-level linear matrix (samples x keys); returns log2 values."""
    K = fill_missing(K)
    if method == "CPM_total":
        return logcpm(K)
    if method == "upper_quartile":
        uq = K.quantile(0.75, axis=1).replace(0, np.nan)
        return np.log2(K.div(uq, axis=0) * 1e3 + 1)
    if method == "median_ratio":
        lg = np.log(K.where(K > 0))
        ref = lg.mean(axis=0)
        ok = np.isfinite(ref)
        sf = np.exp((lg.loc[:, ok] - ref[ok]).median(axis=1))
        return np.log2(K.div(sf, axis=0) + 1)
    if method == "CPM_without_top5":
        top = K.sum().nlargest(5).index
        lib = K.drop(columns=top).sum(axis=1).replace(0, np.nan)
        return np.log2(K.div(lib, axis=0) * 1e6 + 1)
    if method == "quantile":
        L = logcpm(K)
        ref = np.sort(L.values, axis=1).mean(axis=0)
        r = L.rank(axis=1, method="average").values - 1
        out = np.interp(r, np.arange(len(ref)), ref)
        return pd.DataFrame(out, index=L.index, columns=L.columns)
    raise ValueError(method)


def log_contrast(L, v, min_mass=0.3):
    """Zero-sum log-contrast of L (samples x keys, log2) with weights v (Series over keys). The weights are re-centred
    on the keys present, so sum v = 0 exactly; returns (score, fraction of |v| mass present)."""
    v = v.dropna()
    v = v[v != 0] if (v != 0).sum() >= 2 else v
    keys = [k for k in v.index if k in L.columns]
    if len(keys) < 3:
        return None, 0.0
    mass = float(np.abs(v[keys]).sum() / np.abs(v).sum()) if np.abs(v).sum() > 0 else 0.0
    if mass < min_mass:
        return None, mass
    w = v[keys].values - v[keys].values.mean()
    if np.allclose(w, 0):
        return None, mass
    w = w / np.abs(w).sum() * 2
    s = L[keys].values @ w
    return pd.Series(s, index=L.index), mass


# --------------------------------------------------------------------------------------------------
# 3. statistics
# --------------------------------------------------------------------------------------------------
def gse(x, y):
    """Hedges g (cases y==1 minus controls y==0), its SE, Welch p, AUC."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x[ok & (y == 1)], x[ok & (y == 0)]
    if len(a) < 3 or len(b) < 3 or (np.std(a) == 0 and np.std(b) == 0):
        return dict(g=np.nan, se=np.nan, p=np.nan, auc=np.nan, n1=len(a), n0=len(b))
    g, se = m2.hedges_g(a, b)
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    auc = stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))
    return dict(g=g, se=se, p=float(p), auc=float(auc), n1=len(a), n0=len(b))


def g_cols(X, y):
    """Hedges g and SE for every column of X."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    g = m2.hedges_g_cols(X, y)
    se = np.sqrt((n1 + n0) / (n1 * n0) + g ** 2 / (2 * (n1 + n0)))
    return g, se


def re_meta(g, se):
    """DerSimonian-Laird random-effects meta-analysis."""
    g, se = np.asarray(g, float), np.asarray(se, float)
    ok = np.isfinite(g) & np.isfinite(se) & (se > 0)
    g, se = g[ok], se[ok]
    k = len(g)
    if k == 0:
        return dict(k=0, g=np.nan, se=np.nan, z=np.nan, p=np.nan, tau2=np.nan, I2=np.nan, Q=np.nan, p_Q=np.nan,
                    n_pos=0, n_neg=0)
    w = 1 / se ** 2
    gf = np.sum(w * g) / np.sum(w)
    Q = float(np.sum(w * (g - gf) ** 2))
    df = k - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C) if (k > 1 and C > 0) else 0.0
    ws = 1 / (se ** 2 + tau2)
    gr = float(np.sum(ws * g) / np.sum(ws))
    ser = float(np.sqrt(1 / np.sum(ws)))
    z = gr / ser
    I2 = max(0.0, (Q - df) / Q) if (k > 1 and Q > 0) else 0.0
    return dict(k=k, g=gr, se=ser, z=z, p=float(2 * stats.norm.sf(abs(z))), tau2=tau2, I2=I2, Q=Q,
                p_Q=float(stats.chi2.sf(Q, df)) if k > 1 else np.nan, n_pos=int((g > 0).sum()), n_neg=int((g < 0).sum()))


def adjusted_g(L, y, cov):
    """Standardised AD effect of every column of L adjusting for covariate column(s) cov (n x q)."""
    y = np.asarray(y, float)
    ok = np.isfinite(y) & np.all(np.isfinite(np.atleast_2d(cov.T).T), axis=1)
    X = L[ok]
    yy = y[ok]
    C = np.atleast_2d(cov.T).T[ok]
    D = np.column_stack([np.ones(len(yy)), C, yy])
    B, *_ = np.linalg.lstsq(D, X, rcond=None)
    R = X - D @ B
    s = R.std(0, ddof=D.shape[1])
    n1, n0 = int((yy == 1).sum()), int((yy == 0).sum())
    J = 1 - 3 / (4 * (n1 + n0) - 9)
    g = B[-1] / np.where(s > 0, s, np.nan) * J
    se = np.sqrt((n1 + n0) / (n1 * n0) + g ** 2 / (2 * (n1 + n0)))
    return g, se


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan, np.nan
    r = stats.spearmanr(a[ok], b[ok])
    return float(r[0]), float(r[1])


def logit_prop(v):
    v = np.asarray(v, float)
    return np.where((v > 0) & (v < 1), np.log(v / (1 - v)), np.nan)


def num(v):
    return pd.to_numeric(pd.Series(v).astype(str).str.replace("+", "", regex=False).str.strip(), errors="coerce").values


# --------------------------------------------------------------------------------------------------
# 4. cohorts
# --------------------------------------------------------------------------------------------------
def cohort(name, short, platform, region, kind, A, y, P=None, covs=(), braak=None, indiv=None, design=""):
    y = np.asarray(y, float)
    return dict(name=name, short=short, platform=platform, region=region, kind=kind, A=A, y=y, P=P,
                covs=list(covs), braak=None if braak is None else np.asarray(braak, float),
                indiv=np.asarray(indiv if indiv is not None else A.index.astype(str)), design=design)


def load_rosmap_nanostring(eng, log):
    """Uses the phase-2 engine's raw NanoString matrix and phenotypes (identical to phases 1 and 2)."""
    raw = eng.raw
    lin = np.power(2.0, raw.astype(float))
    P = eng.P
    y = np.where(P.dx == "AD", 1.0, np.where(P.dx == "CTRL", 0.0, np.nan))
    indiv = P.individualID.astype(str).values if "individualID" in P else raw.index.astype(str)
    log(f"  ROSMAP NanoString: {lin.shape[0]} individuals x {lin.shape[1]} features; AD {int(np.nansum(y))}, "
        f"CTRL {int((y == 0).sum())}")
    return cohort("ROSMAP DLPFC NanoString", "ROSMAP_NS", "NanoString nCounter", "DLPFC", "normalized", lin, y, P=P,
                  covs=eng.covs, braak=P.braak.values if "braak" in P else None, indiv=indiv,
                  design="clinical AD (cogdx 4) vs no cognitive impairment (cogdx 1)")


def _read_table(path):
    sep = "\t" if re.search(r"\.(tsv|txt)(\.gz)?$", path.lower()) else ","
    return pd.read_csv(path, sep=sep, index_col=0, low_memory=False)


def load_rosmap_smallrna(cfg, log):
    """ROSMAP DLPFC small RNA-seq (Synapse syn51247298): raw precursor counts + sample mapping."""
    d = cfg.get("smallrna_dir")
    if not d or not os.path.isdir(d):
        log("  ROSMAP small RNA-seq: folder not found; skipped")
        return None
    files = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs]
    pref = [r"raw_counts.*mirbase", r"raw_counts.*mirgenedb", r"count"]
    cnt_path = None
    for rx in pref:
        c = [f for f in files if re.search(rx, os.path.basename(f), re.I) and not re.search(r"qtl|fastq|bam", f, re.I)
             and re.search(r"\.(csv|tsv|txt)(\.gz)?$", f, re.I)]
        if c:
            cnt_path = sorted(c, key=os.path.getsize, reverse=True)[0]
            break
    if cnt_path is None:
        log("  ROSMAP small RNA-seq: no count matrix found; skipped")
        return None
    df = _read_table(cnt_path)
    rm = np.mean([mb.looks_like_mirna(i) for i in df.index[:300]])
    cm = np.mean([mb.looks_like_mirna(c) for c in df.columns[:300]])
    if cm > rm:
        df = df.T
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[[mb.looks_like_mirna(i) for i in df.index]]
    A = df.T  # samples x features
    A.index = [mb.clean_id(i) for i in A.index]
    clin = pd.read_csv(cfg["clinical"], dtype=str, low_memory=False)
    clin.columns = [str(c).replace("﻿", "").strip() for c in clin.columns]
    ind = dict(zip(clin["individualID"].map(mb.clean_id), clin["individualID"].map(mb.clean_id))) if "individualID" in clin else {}
    pj = dict(zip(clin["projid"].map(mb.clean_id), clin["individualID"].map(mb.clean_id))) if {"projid", "individualID"} <= set(clin) else {}
    bridge = {}
    for s in A.index:
        if s in ind:
            bridge[s] = ind[s]
        elif s in pj:
            bridge[s] = pj[s]
    if len(bridge) < 0.5 * len(A):
        # mapping file(s) in the same folder
        for f in files:
            if f == cnt_path or not re.search(r"\.(csv|tsv|txt)$", f, re.I) or os.path.getsize(f) > 50e6 \
                    or re.search(r"qtl|count", os.path.basename(f), re.I):
                continue
            try:
                md = pd.read_csv(f, sep=None, engine="python", dtype=str)
            except Exception:  # noqa: BLE001
                continue
            sid = next((c for c in md.columns if md[c].map(mb.clean_id).isin(set(A.index)).mean() > 0.3), None)
            tgt = next((c for c in md.columns if c.lower() in ("individualid", "projid")), None)
            if sid and tgt:
                for a, b in zip(md[sid].map(mb.clean_id), md[tgt].map(mb.clean_id)):
                    b2 = ind.get(b) or pj.get(b)
                    if b2:
                        bridge[a] = b2
                log(f"  small RNA-seq sample bridge via {os.path.basename(f)} ({sid} -> {tgt})")
                break
    if len(bridge) < 0.5 * len(A):
        for s in A.index:  # sample names such as 10002167_S73 start with the projid
            m = re.match(r"^(\d{6,9})", s)
            if s not in bridge and m and m.group(1) in pj:
                bridge[s] = pj[m.group(1)]
    if len(bridge) < 20:
        log(f"  ROSMAP small RNA-seq: only {len(bridge)} samples bridged to individuals; skipped")
        return None
    A = A.loc[[s for s in A.index if s in bridge]]
    A["_ind"] = [bridge[s] for s in A.index]
    A["_lib"] = A.drop(columns="_ind").sum(axis=1)
    A = A.sort_values("_lib", ascending=False).drop_duplicates("_ind").set_index("_ind").drop(columns="_lib")
    A.index.name = None
    P, _ = mb.load_phenotypes(list(A.index), None, cfg["clinical"], lambda *a: None)
    y = np.where(P.dx == "AD", 1.0, np.where(P.dx == "CTRL", 0.0, np.nan))
    log(f"  ROSMAP small RNA-seq ({os.path.basename(cnt_path)}): {A.shape[0]} individuals x {A.shape[1]} features; "
        f"AD {int(np.nansum(y))}, CTRL {int((y == 0).sum())}")
    covs = [k for k in ("age_death", "female", "pmi") if k in P]
    return cohort("ROSMAP DLPFC small RNA-seq", "ROSMAP_SEQ", "small RNA-seq (precursor counts)", "DLPFC", "counts",
                  A.astype(float), y, P=P, covs=covs, braak=P.braak.values if "braak" in P else None,
                  indiv=A.index.astype(str).values, design="clinical AD vs no cognitive impairment")


GEO3 = {
    "GSE354056": dict(file="GSE354056_TC_smallRNA_raw_counts.txt.gz", region="temporal cortex",
                      platform="small RNA-seq"),
    "GSE309036": dict(file="GSE309036_counts_all_mature.tsv.gz", region="superior temporal cortex",
                      platform="small RNA-seq"),
    "GSE48552": dict(file="GSE48552_raw_counts.txt.gz", region="prefrontal cortex", platform="small RNA-seq"),
}


def load_geo(cfg, log, extra=None):
    out = []
    spec = dict(GEO3)
    for e in (extra or []):
        spec[e["gse"]] = dict(file=e["file"], region=e.get("region", "brain"), platform=e.get("platform", "small RNA-seq"))
    gdir = cfg["geo_dir"]
    for gse, s in spec.items():
        mpath = os.path.join(gdir, gse, f"{gse}_series_matrix.txt.gz")
        cpath = os.path.join(gdir, gse, s["file"])
        if not (m2.fetch(m2.geo_url(gse, "matrix"), mpath, log) and m2.fetch(m2.geo_url(gse, "suppl", s["file"]), cpath, log)):
            log(f"  {gse}: files unavailable; skipped")
            continue
        try:
            sm = m2.parse_series_matrix(mpath)
            cnt = m2.read_counts(cpath)
            mp = m2.map_columns(cnt.columns, sm)
            if len(mp) < 0.7 * cnt.shape[1]:
                log(f"  {gse}: sample columns could not be mapped; skipped")
                continue
            cnt = cnt[list(mp)]
            meta = sm.loc[[mp[c] for c in cnt.columns]].reset_index(drop=True)
            dxcol = next((c for c in meta.columns if re.search(r"disease|group|stage", c)), None)
            dx = meta[dxcol].astype(str).str.lower() if dxcol else pd.Series("", index=meta.index)
            y = np.where(dx.str.contains(r"alzheimer|late stage|^ad"), 1.0,
                         np.where(dx.str.contains(r"control|early stage|^ct"), 0.0, np.nan))
            design = "late vs early Braak stage" if dx.str.contains("stage").any() else "AD vs control"
            bcol = next((c for c in meta.columns if "braak nft" in c), None)
            A = cnt.T.astype(float)
            A.index = [f"{gse}:{i}" for i in A.index]
            P = pd.DataFrame(index=A.index)
            for c, nm in (("sex", "female"), ("tc rin", "rin"), ("post-mortem interval_(h)", "pmi")):
                if c in meta:
                    v = meta[c].astype(str).str.lower()
                    P[nm] = (v.str.startswith("f").astype(float).values if nm == "female" else num(meta[c]))
            out.append(cohort(f"{gse} ({s['region']})", gse, s["platform"], s["region"], "counts", A, y, P=P,
                              braak=num(meta[bcol]) if bcol else None, design=design))
            log(f"  {gse}: {A.shape[0]} samples ({int(np.nansum(y))} cases, {int((y == 0).sum())} controls; {design}), "
                f"{A.shape[1]} features")
        except Exception as e:  # noqa: BLE001
            log(f"  {gse}: not used ({e})")
    return out


def serum_cohort(cfg, log):
    """GSE354056 serum (same donors as the temporal cortex) for the brain-serum bridge."""
    gdir = os.path.join(cfg["geo_dir"], "GSE354056")
    f = os.path.join(gdir, "GSE354056_Serum_smallRNA_raw_counts.txt.gz")
    mpath = os.path.join(gdir, "GSE354056_series_matrix.txt.gz")
    if not (os.path.exists(f) or m2.fetch(m2.geo_url("GSE354056", "suppl", os.path.basename(f)), f, log)):
        return None
    try:
        sm = m2.parse_series_matrix(mpath)
        cnt = m2.read_counts(f)
        mp = m2.map_columns(cnt.columns, sm)
        cnt = cnt[list(mp)]
        meta = sm.loc[[mp[c] for c in cnt.columns]].reset_index(drop=True)
        dx = meta["disease state"].astype(str).str.lower()
        y = np.where(dx.str.contains("alzheimer"), 1.0, 0.0)
        A = cnt.T.astype(float)
        A.index = [f"GSE354056:{i}" for i in A.index]
        donor = meta["donor id"].astype(str).values
        return dict(A=A, y=y, donor=donor)
    except Exception as e:  # noqa: BLE001
        log(f"  serum: not used ({e})")
        return None


def geo_donors(cfg):
    sm = m2.parse_series_matrix(os.path.join(cfg["geo_dir"], "GSE354056", "GSE354056_series_matrix.txt.gz"))
    cnt = m2.read_counts(os.path.join(cfg["geo_dir"], "GSE354056", GEO3["GSE354056"]["file"]))
    mp = m2.map_columns(cnt.columns, sm)
    meta = sm.loc[[mp[c] for c in cnt.columns if c in mp]].reset_index(drop=True)
    return meta["donor id"].astype(str).values


# --------------------------------------------------------------------------------------------------
# 5. CRISPR weights at the stem level (no AD labels)
# --------------------------------------------------------------------------------------------------
def stem_target_matrix(src, canon, vec):
    """Keys x genes target matrix for one target source (mkey, gene) restricted to genes with a vector value."""
    genes = pd.Index(sorted(set(src.gene) & set(vec.index)))
    gpos = {g: i for i, g in enumerate(genes)}
    rows = defaultdict(set)
    for mk, g in zip(src.mkey.values, src.gene.values):
        if g in gpos:
            st = stems_of(mk)
            if st:
                rows[canon.get(st[0], st[0])].add(gpos[g])
    keys = sorted(rows)
    A = np.zeros((len(keys), len(genes)), dtype=np.float32)
    for i, k in enumerate(keys):
        A[i, list(rows[k])] = 1
    return pd.Index(keys), genes, A


def stem_weights(A, s, k0=5.0, min_targets=3):
    """Shrunk mean centred dependency of each key's targets; s may be G or G x B."""
    s = np.asarray(s, float)
    sc = s - s.mean(axis=0, keepdims=True) if s.ndim == 2 else s - s.mean()
    nn = A.sum(1)
    den = nn + k0
    W = (A @ sc) / (den[:, None] if s.ndim == 2 else den)
    bad = nn < min_targets
    if s.ndim == 2:
        W[bad] = np.nan
    else:
        W = np.where(bad, np.nan, W)
    return W


# --------------------------------------------------------------------------------------------------
# 6. supervised comparators for the reproducibility contest
# --------------------------------------------------------------------------------------------------
def ktsp_train(Ls, ys, k=7, max_keys=250):
    """Top-scoring pairs averaged over training cohorts (each cohort weighted equally)."""
    keys = list(Ls[0].columns)
    if len(keys) > max_keys:
        var = np.mean([L[keys].var().values for L in Ls], axis=0)
        keys = [keys[i] for i in np.argsort(-var)[:max_keys]]
    D = np.zeros((len(keys), len(keys)))
    Gm = np.zeros((len(keys), len(keys)))
    for L, y in zip(Ls, ys):
        X = L[keys].values
        ok = np.isfinite(y)
        a, b = X[ok & (y == 1)], X[ok & (y == 0)]
        Pa = (a[:, :, None] > a[:, None, :]).mean(0)
        Pb = (b[:, :, None] > b[:, None, :]).mean(0)
        D += (Pa - Pb) / len(Ls)
        R = stats.rankdata(X[ok], axis=1)  # within-sample ranks: the secondary (tie-breaking) score of Tan et al.
        ra, rb = R[(y[ok] == 1)].mean(0), R[(y[ok] == 0)].mean(0)
        dr = ra - rb
        Gm += (dr[:, None] - dr[None, :]) / len(Ls)
    iu = np.triu_indices(len(keys), 1)
    order = np.lexsort((-np.abs(Gm[iu]), -np.round(np.abs(D[iu]), 1)))
    used, pairs = set(), []
    for o in order:
        i, j = iu[0][o], iu[1][o]
        if i in used or j in used:
            continue
        pairs.append((keys[i], keys[j], float(np.sign(D[i, j]))))
        used |= {i, j}
        if len(pairs) == k:
            break
    return pairs


def ktsp_score(L, pairs):
    s = np.zeros(len(L))
    for a, b, sg in pairs:
        if a in L and b in L:
            s += sg * (L[a].values > L[b].values) + 1e-3 * sg * (L[a].values - L[b].values)
    return pd.Series(s, index=L.index)


def enet_fit(X, y, seed):
    from sklearn.linear_model import LogisticRegressionCV
    m = LogisticRegressionCV(Cs=10, cv=5, penalty="elasticnet", solver="saga", l1_ratios=[0.5], scoring="roc_auc",
                             class_weight="balanced", max_iter=4000, random_state=seed, n_jobs=1)
    m.fit(X, y.astype(int))
    return m.coef_.ravel()


def clr_centered(L, keys):
    X = L[keys].values
    X = X - X.mean(axis=1, keepdims=True)
    return X - X.mean(axis=0, keepdims=True)


def zscore_cols(L, keys):
    X = L[keys].values
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)
