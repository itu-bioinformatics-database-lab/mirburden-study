#!/usr/bin/env python
"""
miRBurden: a disease- and cell-type-anchored polygenic miRNA burden score.

Idea (PRS analogy)
  PRS:      score_i = sum_j  beta_j      * dosage_ij      (beta_j from an EXTERNAL GWAS)
  miRBurden score_i = sum_m  w_m         * z(miRNA_im)    (w_m from EXTERNAL biology)

  w_m = how strongly miRNA m represses genes that the disease-relevant cell type needs to survive.
        s_g  : survival dependency of gene g in human iPSC-derived glutamatergic neurons (CRISPRbrain,
               CRISPRi survival screens; knockdown kills neurons -> s_g > 0), rank-normalised.
        T_m  : validated targets of m (miRTarBase, strong evidence; TargetScan as an independent source).
        w_m  = sum_{g in T_m} (s_g - mean_U s) / (|T_m| + k0)
               (shrunk mean, centred on the average validated target so that well-studied genes do not
               inflate every weight; k0 = 5 pseudo-targets shrinks weights of miRNAs with few targets).
  No AD label, no ROSMAP outcome and no ROSMAP expression-outcome relation is used to build w, so every
  test in ROSMAP is out-of-sample by construction, as for a PRS built from an external GWAS.

Sub-commands
  selftest   synthetic positive / negative / confounded-null worlds run through the same code
  run        the full analysis (config.json written by the setup script)

All parameters and hypotheses are frozen in analysis_plan.json BEFORE any outcome is read.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

VERSION = "1.0.0"
MIN_TARGETS = 3   # a miRNA needs >= 3 targets in the gene universe to receive a weight

# --------------------------------------------------------------------------------------------------
# pre-specified analysis plan (frozen; written to analysis_plan.json before outcomes are read)
# --------------------------------------------------------------------------------------------------
PLAN = {
    "version": VERSION,
    "hypothesis": ("Individuals whose brain miRNA profile represses genes required for neuronal survival "
                   "more strongly (higher miRBurden score) are more likely to have Alzheimer's disease "
                   "and more neuropathology / worse cognition / fewer neurons."),
    "expected_direction": {"AD_vs_CTRL": "+", "MCI_vs_CTRL": "+", "stage_trend": "+", "pathAD_vs_pathCTRL": "+",
                           "braak": "+", "cerad_path": "+", "mmse_lv": "-", "exc_neuron_prop": "-",
                           "inh_neuron_prop": "-"},
    "primary_outcome": "AD_vs_CTRL (clinical diagnosis at death: cogdx 4 vs cogdx 1)",
    "primary_weights": "CRISPRi survival composite (all genome-wide glutamatergic-neuron survival screens), "
                       "miRTarBase strong-evidence targets, shrunk mean (k0 = 5), centred on the target universe",
    "primary_expression": "per-miRNA z-score across all individuals (label-free)",
    "covariates": ["age_death", "female", "pmi", "batch (if recorded)"],
    "k0_pseudo_targets": 5,
    "min_targets_per_mirna": 3,
    "mirna_filters": {"min_nonmissing_fraction": 0.8, "drop_lowest_abundance_fraction": 0.2},
    "nulls": {
        "G_gene_label_permutation": "survival scores permuted across genes within deciles of target degree "
                                    "(how many miRNAs target the gene); tests whether neuronal-survival biology, "
                                    "not the shape of the target network, carries the signal",
        "M_mirna_weight_permutation": "weights permuted across measured miRNAs within abundance terciles; "
                                      "tests whether the specific miRNA-weight pairing matters, not just a "
                                      "weighted average of miRNAs",
    },
    "comparators": ["LOEUF-weighted score (generic human constraint)", "target-count score",
                    "unweighted global miRNA level", "neuron-specific score (survival residualised on LOEUF)"],
    "criteria": {
        "C1_association": "primary logistic model p < 0.05 with OR > 1",
        "C2_beyond_network": "G-permutation two-sided empirical p < 0.05",
        "C3_mirna_specific": "M-permutation two-sided empirical p < 0.05",
        "C4_neuron_specific": "score p < 0.05 in a joint model with the LOEUF-weighted score",
        "C5_utility": "cross-validated AUC gain over covariates: bootstrap 95% CI lower bound > 0",
        "C6_robust": "same sign as primary in >= 80% of pre-specified variants",
        "verdict": "VALID = C1 & C2 & C3; SPECIFIC = VALID & C4; USEFUL = VALID & C5",
    },
    "multiple_testing": "single primary test; BH-FDR across secondary outcomes",
    "n_perm": 10000,
    "cv": {"folds": 5, "repeats": 20, "bootstrap": 2000},
    "seed": 20261214,
}


# --------------------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------------------
class Log:
    def __init__(self, path=None):
        self.path = path
        self.t0 = time.time()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()

    def __call__(self, msg):
        line = f"[{_dt.datetime.now():%H:%M:%S} +{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(line + "\n")


def int_transform(x):
    """Rank-based inverse normal transform; NaN stays NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    n = ok.sum()
    if n == 0:
        return out
    r = stats.rankdata(x[ok])
    out[ok] = stats.norm.ppf((r - 0.5) / n)
    return out


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    q = p[ok]
    o = np.argsort(q)
    r = q[o] * len(q) / np.arange(1, len(q) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    res = np.empty_like(q)
    res[o] = np.minimum(r, 1)
    out[ok] = res
    return out


def norm_col(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def find_col(cols, exact=(), contains_all=(), exclude=()):
    nc = {c: norm_col(c) for c in cols}
    for e in exact:
        for c, n in nc.items():
            if n == norm_col(e):
                return c
    if contains_all:
        for c, n in nc.items():
            if all(k in n for k in contains_all) and not any(x in n for x in exclude):
                return c
    return None


def clean_id(x):
    s = str(x).strip()
    if s.lower() in ("", "nan", "none", "na"):
        return ""
    s = re.sub(r"\.0$", "", s)
    if re.fullmatch(r"\d+", s):
        s = str(int(s))
    return s


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_tsv(df, path, index=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, sep="\t", index=index)


# --------------------------------------------------------------------------------------------------
# miRNA names
# --------------------------------------------------------------------------------------------------
def mkey(name):
    """Canonical key of a miRNA name: lower case, no species prefix, 'mir-'/'let-' normalised."""
    s = re.sub(r"\s+", "", str(name)).strip().lower()
    s = re.sub(r"^(hsa|has)[-_.]", "", s)
    s = s.replace("_", "-")
    s = re.sub(r"^microrna-?", "mir-", s)
    s = re.sub(r"^mir(?=\d)", "mir-", s)
    s = re.sub(r"^let(?=\d)", "let-", s)
    s = re.sub(r"\.\d+$", "", s)  # pandas duplicate-column suffix
    return s


def split_feature(name):
    """A probe name may combine miRNAs ('hsa-miR-302a+hsa-miR-302b', 'miR-17/20a')."""
    parts = [p for p in re.split(r"[+;,]|/(?=(?:hsa-|mir|let|\d))", str(name)) if p.strip()]
    out, prefix = [], None
    for p in parts:
        k = mkey(p)
        if re.match(r"^\d", k) and prefix:
            k = prefix + k
        m = re.match(r"^((?:mir|let)-)", k)
        if m:
            prefix = m.group(1)
        out.append(k)
    return out


def match_feature(feature, rkeys):
    """Measured feature -> list of (resource key, rule). rkeys: dict key -> number of targets."""
    hits = []
    for k in split_feature(feature):
        star = k.endswith("*")
        k = k.rstrip("*")
        base = re.sub(r"-(5p|3p)$", "", k)
        if k in rkeys:
            hits.append((k, "exact" if not star else "star_exact"))
        elif k != base and base in rkeys:
            hits.append((base, "arm_dropped"))
        elif k == base:
            c = [base + a for a in ("-5p", "-3p") if base + a in rkeys]
            if len(c) == 1:
                hits.append((c[0], "arm_added"))
            elif len(c) == 2:
                if star:
                    hits.append((min(c, key=lambda x: rkeys[x]), "arm_ambiguous_star_minor"))
                else:
                    hits.append((max(c, key=lambda x: rkeys[x]), "arm_ambiguous_major"))
    return hits


# --------------------------------------------------------------------------------------------------
# external resources
# --------------------------------------------------------------------------------------------------
STRONG_EXP = re.compile(r"luciferase|reporter|western|qpcr|qrt-pcr|rt-pcr|elisa|immunoblot|northern", re.I)


def load_mirtarbase(paths, log):
    """-> DataFrame mkey, gene, strong (bool); human miRNA and human target only."""
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        log(f"miRTarBase: reading {p}")
        try:
            if p.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(p, dtype=str)
            else:
                with open(p, "rb") as fh:
                    head = fh.read(4096).decode("utf-8", "replace")
                sep = "\t" if head.count("\t") > head.count(",") else ","
                df = pd.read_csv(p, sep=sep, dtype=str, low_memory=False, encoding_errors="replace")
        except Exception as e:  # noqa: BLE001
            log(f"  could not read ({e}); trying next candidate")
            continue
        df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
        cm = find_col(df.columns, exact=("miRNA", "mirna_name", "mature_mirna", "mir"),
                      contains_all=("mirna",), exclude=("species", "id", "family"))
        cg = find_col(df.columns, exact=("Target Gene", "target_gene", "target", "gene", "target_symbol", "gene_symbol"),
                      contains_all=("target", "gene"), exclude=("entrez", "species", "id"))
        if cm is None or cg is None:
            log(f"  columns not recognised: {list(df.columns)[:12]}")
            continue
        csm = find_col(df.columns, contains_all=("species", "mirna"))
        cst = find_col(df.columns, contains_all=("species", "target"))
        csup = find_col(df.columns, contains_all=("support",))
        cexp = find_col(df.columns, contains_all=("experiment",))
        keep = pd.Series(True, index=df.index)
        if csm:
            keep &= df[csm].astype(str).str.contains("sapiens|hsa|human", case=False, na=False)
        else:
            keep &= df[cm].astype(str).str.lower().str.startswith("hsa")
        if cst:
            keep &= df[cst].astype(str).str.contains("sapiens|hsa|human", case=False, na=False)
        df = df[keep]
        sup = df[csup].astype(str) if csup else pd.Series("", index=df.index)
        exp = df[cexp].astype(str) if cexp else pd.Series("", index=df.index)
        nonfun = sup.str.contains("non-functional", case=False, na=False)
        df, sup, exp = df[~nonfun], sup[~nonfun], exp[~nonfun]
        if csup:
            strong = sup.str.contains("functional mti", case=False, na=False) & ~sup.str.contains("weak", case=False, na=False)
        else:
            strong = pd.Series(False, index=df.index)
        if cexp:
            strong |= exp.str.contains(STRONG_EXP, na=False)
        if not csup and not cexp:
            strong = pd.Series(True, index=df.index)
            log("  WARNING: no support-type / experiment column: every pair treated as strong evidence")
        out = pd.DataFrame({"mkey": df[cm].map(mkey).values,
                            "gene": df[cg].astype(str).str.strip().str.upper().values,
                            "strong": strong.values})
        out = out[(out.gene != "") & (out.gene != "NAN") & (out.mkey != "")]
        out = out.groupby(["mkey", "gene"], as_index=False)["strong"].max()
        log(f"  {out.mkey.nunique()} miRNAs, {len(out)} pairs ({int(out.strong.sum())} strong-evidence)")
        return out, p
    raise FileNotFoundError("no readable miRTarBase file among: " + ", ".join(map(str, paths)))


def _read_zip_table(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if not n.endswith("/")][0]
            return pd.read_csv(io.BytesIO(z.read(name)), sep="\t", dtype=str, low_memory=False)
    return pd.read_csv(path, sep="\t", dtype=str, low_memory=False)


def load_targetscan(summary_path, family_path, log):
    """-> DataFrame mkey, gene, a (= -cumulative weighted context++ score, > 0) or None."""
    if not summary_path or not os.path.exists(summary_path):
        log("TargetScan: not available (sensitivity analyses using it are skipped)")
        return None
    try:
        S = _read_zip_table(summary_path)
        cg = find_col(S.columns, exact=("Gene Symbol",))
        cf = find_col(S.columns, exact=("miRNA family", "miR family"))
        csp = find_col(S.columns, exact=("Species ID",))
        cw = find_col(S.columns, exact=("Cumulative weighted context++ score",), contains_all=("cumulative", "context"))
        crep = find_col(S.columns, exact=("Representative miRNA",))
        if csp:
            S = S[S[csp].astype(str) == "9606"]
        S = S.assign(w=pd.to_numeric(S[cw], errors="coerce"))
        S = S[S.w < 0]
        fam2keys = {}
        if family_path and os.path.exists(family_path):
            F = _read_zip_table(family_path)
            ff = find_col(F.columns, exact=("miR family",))
            fs = find_col(F.columns, exact=("Species ID",))
            fm = find_col(F.columns, exact=("MiRBase ID",))
            F = F[F[fs].astype(str) == "9606"]
            for fam, mid in zip(F[ff], F[fm]):
                fam2keys.setdefault(str(fam), set()).add(mkey(mid))
        rows = []
        if cf:
            g = S.groupby([cf, cg], as_index=False)["w"].min()
            for fam, sub in g.groupby(cf):
                keys = set(fam2keys.get(str(fam), set()))
                if not keys:
                    keys = {mkey("hsa-" + x if not str(x).lower().startswith(("mir", "let")) else x)
                            for x in str(fam).split("/")[:1]}
                for k in keys:
                    rows.append(pd.DataFrame({"mkey": k, "gene": sub[cg].str.upper().values, "a": -sub["w"].values}))
        if crep:
            g = S.groupby([crep, cg], as_index=False)["w"].min()
            rows.append(pd.DataFrame({"mkey": g[crep].map(mkey).values, "gene": g[cg].str.upper().values, "a": -g["w"].values}))
        T = pd.concat(rows, ignore_index=True).groupby(["mkey", "gene"], as_index=False)["a"].max()
        log(f"TargetScan: {T.mkey.nunique()} miRNA names, {len(T)} pairs")
        return T
    except Exception as e:  # noqa: BLE001
        log(f"TargetScan: could not be parsed ({e}); skipped")
        return None


def parse_gene_cell(x):
    s = str(x).strip()
    m = re.match(r"^\[([^\]]+)\]", s)
    return (m.group(1) if m else s).strip().upper()


def screen_name(path):
    b = os.path.basename(path)
    b = re.sub(r"\.csv$", "", b, flags=re.I)
    b = re.sub(r"^Glutamatergic[ _]Neuron-", "", b, flags=re.I)
    b = re.sub(r"-CRISPRi$", "", b, flags=re.I)
    b = re.sub(r"-Survival$", "", b, flags=re.I)
    return b if b else "Survival"


def load_screens(files, log):
    """-> dict name -> DataFrame(gene, score, phenotype, p, hit)."""
    out = {}
    for f in files:
        try:
            d = pd.read_csv(f, dtype=str, low_memory=False)
        except Exception as e:  # noqa: BLE001
            log(f"CRISPR screen {f}: unreadable ({e})")
            continue
        cg = find_col(d.columns, exact=("Gene",))
        cs = find_col(d.columns, exact=("Gene Score", "GeneScore"))
        cp = find_col(d.columns, exact=("Phenotype",))
        cpv = find_col(d.columns, exact=("P Value", "PValue", "p"))
        ch = find_col(d.columns, exact=("Hit Class", "HitClass"))
        if cg is None or (cs is None and cp is None):
            log(f"CRISPR screen {f}: columns not recognised {list(d.columns)}")
            continue
        g = d[cg].map(parse_gene_cell)
        ph = pd.to_numeric(d[cp], errors="coerce") if cp else np.nan
        pv = pd.to_numeric(d[cpv], errors="coerce") if cpv else np.nan
        sc = pd.to_numeric(d[cs], errors="coerce") if cs else ph * -np.log10(pv)
        hit = d[ch].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True) if ch else ""
        t = pd.DataFrame({"gene": g, "score": sc, "phenotype": ph, "p": pv, "hit": hit})
        t = t[np.isfinite(t.score) & (t.gene != "")]
        t = t.assign(absscore=t.score.abs()).sort_values("absscore", ascending=False).drop_duplicates("gene")
        name = screen_name(f)
        out[name] = t.drop(columns="absscore").set_index("gene")
        log(f"CRISPR screen '{name}': {len(t)} genes, {int(t.hit.str.contains('negative').sum())} negative hits, "
            f"{int(t.hit.str.contains('positive').sum())} positive hits")
    if not out:
        raise FileNotFoundError("no CRISPRbrain screen could be read")
    return out


def load_loeuf(path, log):
    if not path or not os.path.exists(path):
        log("gnomAD constraint: not available (LOEUF comparator skipped)")
        return None
    head = pd.read_csv(path, sep="\t", nrows=2)
    cl = find_col(head.columns, exact=("lof.oe_ci.upper", "oe_lof_upper", "lof_hc_lc.oe_ci.upper"),
                  contains_all=("lof", "oe", "upper"), exclude=("rank", "bin", "mis", "syn"))
    cg = find_col(head.columns, exact=("gene",))
    cmane = find_col(head.columns, exact=("mane_select",))
    ccan = find_col(head.columns, exact=("canonical",))
    use = [c for c in (cg, cl, cmane, ccan) if c]
    d = pd.read_csv(path, sep="\t", usecols=use, dtype=str)
    d["loeuf"] = pd.to_numeric(d[cl], errors="coerce")
    d = d[np.isfinite(d.loeuf)]
    if cmane and (d[cmane].astype(str).str.lower() == "true").any():
        m = d[d[cmane].astype(str).str.lower() == "true"]
        rest = d[~d[cg].isin(m[cg])]
        if ccan:
            rest = rest[rest[ccan].astype(str).str.lower() == "true"]
        d = pd.concat([m, rest])
    s = d.groupby(d[cg].str.upper())["loeuf"].min()
    log(f"gnomAD LOEUF ({cl}): {len(s)} genes")
    return s


# --------------------------------------------------------------------------------------------------
# gene-level survival-dependency vectors
# --------------------------------------------------------------------------------------------------
def classify_screens(screens):
    gw = {k: v for k, v in screens.items() if len(v) >= 10000}
    day = {k: v for k, v in screens.items() if re.search(r"day", k, re.I) and len(v) < 10000}
    return gw, day


def gene_vectors(screens, loeuf, log):
    """Dict of named gene-level vectors (pd.Series, gene -> value); larger = more needed for survival."""
    gw, day = classify_screens(screens)
    vec = {}
    if not gw:
        log("WARNING: no genome-wide screen (>= 10,000 genes); the largest screen is used as 'composite'")
        big = max(screens, key=lambda k: len(screens[k]))
        gw = {big: screens[big]}
    ints = {}
    for k, v in screens.items():
        ints[k] = pd.Series(int_transform(-v.score.values), index=v.index)
        vec[f"screen:{k}"] = ints[k]
    M = pd.concat({k: ints[k] for k in gw}, axis=1)
    need = 2 if M.shape[1] >= 2 else 1
    comp = M.mean(axis=1)[M.notna().sum(axis=1) >= need]
    vec["composite"] = pd.Series(int_transform(comp.values), index=comp.index)
    H = pd.concat({k: gw[k].hit.map(lambda h: 1.0 if "negative" in h else (-1.0 if "positive" in h else 0.0))
                   for k in gw}, axis=1)
    vec["hits"] = H.mean(axis=1)[H.notna().sum(axis=1) >= need]
    if day:
        D = pd.concat({k: ints[k] for k in day}, axis=1).mean(axis=1)
        vec["dayseries"] = pd.Series(int_transform(D.values), index=D.index)
    basal = next((k for k in gw if k.lower() == "survival"), None)
    noax = next((k for k in gw if re.fullmatch(r"no[ _-]?antioxidants?", k, re.I)), None)
    if basal and noax:
        j = ints[noax].index.intersection(ints[basal].index)
        d = ints[noax][j] - ints[basal][j]
        vec["oxidative_specific"] = pd.Series(int_transform(d.values), index=j)
    if loeuf is not None:
        vec["loeuf"] = pd.Series(int_transform(-loeuf.values), index=loeuf.index)
        j = vec["composite"].index.intersection(vec["loeuf"].index)
        x, y = vec["loeuf"][j].values, vec["composite"][j].values
        b = np.polyfit(x, y, 1)
        r = y - np.polyval(b, x)
        vec["neuron_specific"] = pd.Series(int_transform(r), index=j)
        log(f"composite survival vs -LOEUF: Spearman rho = {stats.spearmanr(x, y)[0]:.3f} over {len(j)} genes")
    log("gene vectors: " + ", ".join(f"{k} ({len(v)})" for k, v in vec.items()))
    return vec


# --------------------------------------------------------------------------------------------------
# target matrix and weights
# --------------------------------------------------------------------------------------------------
class TargetMap:
    """Rows: measured miRNA features; columns: genes of the universe (targets of any resource miRNA that
    also have a value in the gene vector). A[f, g] = target weight (1 for validated targets)."""

    def __init__(self, features, table, wcol=None, log=print, label=""):
        self.label = label
        t = table.copy()
        t["a"] = 1.0 if wcol is None else t[wcol].astype(float)
        self.ntarg = t.groupby("mkey").size().to_dict()
        self.degree_full = t.groupby("gene").mkey.nunique()
        rows, report = {}, []
        for f in features:
            h = match_feature(f, self.ntarg)
            rows[f] = h
            report.append({"feature": f, "matched": ";".join(k for k, _ in h),
                           "rule": ";".join(r for _, r in h), "n_targets": sum(self.ntarg.get(k, 0) for k, _ in h)})
        self.report = pd.DataFrame(report)
        self.rows = rows
        self.table = t
        n_m = int((self.report.matched != "").sum())
        log(f"[{label}] measured miRNAs matched to targets: {n_m}/{len(features)} "
            f"(rules: {self.report.rule.str.split(';').explode().value_counts().to_dict()})")

    def matrix(self, genes, exclude_ambiguous=False):
        genes = pd.Index(genes)
        gpos = {g: i for i, g in enumerate(genes)}
        feats = list(self.rows)
        A = np.zeros((len(feats), len(genes)))
        bykey = {k: g for k, g in self.table.groupby("mkey")}
        for i, f in enumerate(feats):
            hits = self.rows[f]
            if exclude_ambiguous:
                hits = [(k, r) for k, r in hits if "ambiguous" not in r]
            if not hits:
                continue
            acc = np.zeros(len(genes))
            for k, _ in hits:
                sub = bykey[k]
                idx = [gpos[g] for g in sub.gene if g in gpos]
                vals = sub.a.values[[g in gpos for g in sub.gene]]
                acc[idx] = np.maximum(acc[idx], vals)
            A[i] = acc
        return A


def compute_weights(A, s, agg="shrunk", k0=5.0, center=True, a_scale=1.0):
    """A: F x G; s: G or G x B. Returns F (x B) weights."""
    s = np.asarray(s, dtype=float)
    if center:
        s = s - s.mean(axis=0, keepdims=True) if s.ndim == 2 else s - s.mean()
    num = A @ s
    rs = A.sum(axis=1)
    if s.ndim == 2:
        rs = rs[:, None]
    if agg == "shrunk":
        w = num / (rs + k0 * a_scale)
    elif agg == "sum":
        w = num
    elif agg == "stouffer":
        q = np.sqrt((A ** 2).sum(axis=1))
        q = q[:, None] if s.ndim == 2 else q
        w = np.where(q > 0, num / np.where(q > 0, q, 1), 0)
    else:
        raise ValueError(agg)
    nnz = (A > 0).sum(axis=1)
    keep = (nnz >= MIN_TARGETS)
    if s.ndim == 2:
        keep = keep[:, None]
    return np.where(keep, w, 0.0)


def strata_perm(strata, B, rng):
    """Index matrix G x B: permutation of positions within strata."""
    strata = np.asarray(strata)
    G = len(strata)
    P = np.empty((G, B), dtype=np.int64)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        r = rng.random((len(idx), B)).argsort(axis=0)
        P[idx] = idx[r]
    return P


# --------------------------------------------------------------------------------------------------
# expression and phenotypes
# --------------------------------------------------------------------------------------------------
def looks_like_mirna(name):
    return bool(re.search(r"(mir|let)[-_]?\d|microrna", str(name), re.I))


def load_mirna_matrix(path, log):
    df = pd.read_csv(path, index_col=0, low_memory=False)
    cols_m = np.mean([looks_like_mirna(c) for c in df.columns])
    rows_m = np.mean([looks_like_mirna(c) for c in df.index])
    if rows_m > cols_m:
        df = df.T
        log("miRNA matrix: miRNAs were rows; transposed to individuals x miRNAs")
    df.index = [clean_id(i) for i in df.index]
    df = df.loc[[i != "" for i in df.index]]
    nonmir = [c for c in df.columns if not looks_like_mirna(c)]
    if nonmir:
        log(f"miRNA matrix: {len(nonmir)} non-miRNA columns dropped (e.g. {nonmir[:5]})")
        df = df[[c for c in df.columns if looks_like_mirna(c)]]
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.index.duplicated().any():
        log(f"miRNA matrix: {int(df.index.duplicated().sum())} duplicated individuals averaged")
        df = df.groupby(level=0).mean()
    v = df.values[np.isfinite(df.values)]
    scale = "log (as provided)"
    if v.size and np.nanmin(v) >= 0 and np.nanpercentile(v, 99) > 100:
        df = np.log2(df + 1)
        scale = "linear -> log2(x+1)"
    log(f"miRNA matrix: {df.shape[0]} individuals x {df.shape[1]} features; scale: {scale}")
    return df, scale


def prepare_expression(raw, log, min_nonmiss=0.8, drop_low=0.2):
    keep = raw.notna().mean() >= min_nonmiss
    X = raw.loc[:, keep]
    X = X.loc[:, X.std() > 0]
    med = X.median()
    cut = med.quantile(drop_low)
    X = X.loc[:, med > cut] if drop_low > 0 else X
    X = X.fillna(X.median())
    abund = X.mean()
    Z = (X - X.mean()) / X.std(ddof=0)
    log(f"expression: {Z.shape[1]} miRNAs kept (>= {min_nonmiss:.0%} non-missing; lowest {drop_low:.0%} by median "
        f"abundance removed) of {raw.shape[1]}")
    return Z, abund


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace("+", "", regex=False).str.strip(), errors="coerce").values


def norm_dx(v):
    s = str(v).strip().lower()
    if s in ("", "nan", "none", "na"):
        return np.nan
    if re.search(r"mci|mild", s):
        return "MCI"
    if re.search(r"^ad$|alzheimer|^ad[^a-z]|dementia", s):
        return "AD"
    if re.search(r"ctrl|control|^ct$|nci|no cognitive|normal|^cn$", s):
        return "CTRL"
    return "OTHER"


def load_phenotypes(ids, meta_path, clin_path, log):
    """-> DataFrame indexed by miRNA sample id."""
    P = pd.DataFrame(index=pd.Index(ids, name="sample"))
    info = {}
    meta = None
    if meta_path and os.path.exists(meta_path):
        meta = pd.read_csv(meta_path, dtype=str, low_memory=False)
        meta.columns = [str(c).replace("﻿", "").strip() for c in meta.columns]
        idc = None
        for c in meta.columns:
            if meta[c].map(clean_id).isin(set(ids)).mean() > 0.5:
                idc = c
                break
        if idc is None:
            log("metadata: no column matches the miRNA sample IDs; metadata not used")
            meta = None
        else:
            meta = meta.assign(_id=meta[idc].map(clean_id)).drop_duplicates("_id").set_index("_id").reindex(ids)
            info["metadata_id_column"] = idc
    clin = None
    if clin_path and os.path.exists(clin_path):
        clin = pd.read_csv(clin_path, dtype=str, low_memory=False)
        clin.columns = [str(c).replace("﻿", "").strip() for c in clin.columns]
    # --- bridge sample -> clinical row
    if clin is not None:
        cind = find_col(clin.columns, exact=("individualID",))
        cpj = find_col(clin.columns, exact=("projid",))
        idx = None
        if cind is not None and pd.Series(ids).isin(set(clin[cind].map(clean_id))).mean() > 0.5:
            key = clin[cind].map(clean_id)
            idx = pd.Series(ids, index=ids)
            info["clinical_bridge"] = "sample id = individualID"
        elif cpj is not None and pd.Series(ids).isin(set(clin[cpj].map(clean_id))).mean() > 0.5:
            key = clin[cpj].map(clean_id)
            idx = pd.Series(ids, index=ids)
            info["clinical_bridge"] = "sample id = projid"
        elif meta is not None:
            for c, kc in ((find_col(meta.columns, exact=("individualID",)), cind), (find_col(meta.columns, exact=("projid",)), cpj)):
                if c and kc:
                    idx = meta[c].map(clean_id)
                    key = clin[kc].map(clean_id)
                    info["clinical_bridge"] = f"metadata {c} -> clinical {kc}"
                    break
        if idx is not None:
            C = clin.assign(_k=key).drop_duplicates("_k").set_index("_k")
            C = C.reindex(idx.values)
            C.index = ids
            clin = C
            info["clinical_matched"] = int(C.notna().any(axis=1).sum())
        else:
            log("clinical file: no ID bridge to the miRNA samples; clinical file not used")
            clin = None

    def pick(colnames_clin, colnames_meta):
        if clin is not None:
            c = find_col(clin.columns, exact=colnames_clin)
            if c:
                return clin[c], f"clinical:{c}"
        if meta is not None:
            c = find_col(meta.columns, exact=colnames_meta)
            if c:
                return meta[c], f"metadata:{c}"
        return None, None

    src = {}
    v, s = pick(("individualID",), ("individualID",))
    P["individualID"] = v.map(clean_id).values if v is not None else P.index
    v, s = pick(("projid",), ("projid",))
    P["projid"] = v.map(clean_id).values if v is not None else ""
    v, s = pick(("cogdx",), ("cogdx",))
    if v is not None:
        cg = _num(v)
        P["cogdx"] = cg
        P["dx"] = pd.Series(cg).map({1: "CTRL", 2: "MCI", 3: "MCI", 4: "AD", 5: "AD_mixed", 6: "OTHER"}).values
        src["dx"] = s
    if meta is not None:
        cdx = find_col(meta.columns, exact=("diagnosis", "dx", "Diagnosis"))
        if cdx:
            P["dx_metadata"] = meta[cdx].map(norm_dx).values
            if "dx" not in P:
                P["dx"] = P["dx_metadata"]
                src["dx"] = f"metadata:{cdx}"
    if "dx" not in P:
        raise RuntimeError("no diagnosis found (neither cogdx in the clinical file nor a diagnosis column in metadata)")
    for name, cc, mc in (("age_death", ("age_death",), ("age", "age_death", "ageDeath")),
                         ("pmi", ("pmi",), ("pmi",)),
                         ("braak", ("braaksc",), ("braak", "braaksc", "Braak")),
                         ("ceradsc", ("ceradsc",), ("ceradsc", "cerad")),
                         ("mmse_lv", ("cts_mmse30_lv",), ("mmse", "cts_mmse30_lv")),
                         ("educ", ("educ",), ("educ",))):
        v, s = pick(cc, mc)
        if v is not None:
            P[name] = _num(v)
            src[name] = s
    v, s = pick(("msex",), ("msex", "sex"))
    if v is not None:
        vs = v.astype(str).str.strip().str.lower()
        P["female"] = np.where(vs.isin(["0", "0.0", "f", "female"]), 1.0,
                               np.where(vs.isin(["1", "1.0", "m", "male"]), 0.0, np.nan))
        src["female"] = s
    v, s = pick(("apoe_genotype",), ("apoe_genotype", "apoe", "apoeGenotype"))
    if v is not None:
        P["apoe4"] = v.astype(str).map(lambda x: float(str(x).count("4")) if re.fullmatch(r"\d{2}(\.0)?", str(x).strip()) else np.nan).values
        src["apoe4"] = s
    if "ceradsc" in P:
        P["cerad_path"] = 5 - P["ceradsc"]
    if {"cogdx", "braak", "ceradsc"} <= set(P.columns):
        ad = (P.braak >= 4) & (P.ceradsc <= 2) & (P.cogdx == 4)
        ct = (P.braak <= 3) & (P.ceradsc >= 3) & (P.cogdx == 1)
        P["pathAD"] = np.where(ad, 1.0, np.where(ct, 0.0, np.nan))
    batch_cols = []
    if meta is not None:
        for c in meta.columns:
            if re.search(r"batch|plate|run|cartridge|lane", c, re.I):
                nun = meta[c].nunique()
                if 2 <= nun <= 40 and meta[c].notna().mean() >= 0.8:
                    batch_cols.append(c)
        if batch_cols:
            P["batch"] = meta[batch_cols[0]].astype(str).values
            src["batch"] = f"metadata:{batch_cols[0]}"
    if "dx_metadata" in P and "cogdx" in P:
        both = P[["dx", "dx_metadata"]].dropna()
        both = both[both.dx.isin(["CTRL", "MCI", "AD"])]
        info["dx_concordance_cogdx_vs_metadata"] = float((both.dx == both.dx_metadata).mean()) if len(both) else None
    info["sources"] = src
    log("phenotypes: " + ", ".join(f"{k}<-{v}" for k, v in src.items()))
    log("diagnosis counts: " + str(P.dx.value_counts(dropna=False).to_dict()))
    return P, info


def load_snrna_props(path, P, log):
    if not path or not os.path.exists(path):
        log("snRNA proportions: not available")
        return None
    d = pd.read_csv(path, sep=None, engine="python", dtype=str)
    idc = d.columns[0]
    keys = d[idc].map(clean_id)
    hit_ind = keys.isin(set(P.individualID)).sum()
    hit_pj = keys.isin(set(P.projid)).sum()
    bridge = "individualID" if hit_ind >= hit_pj else "projid"
    d.index = keys
    out = pd.DataFrame(index=P.index)
    for name, rx in (("exc_neuron_prop", r"exc"), ("inh_neuron_prop", r"inh"), ("ast_prop", r"^ast"),
                     ("mic_prop", r"^mic"), ("oli_prop", r"^oli")):
        c = next((c for c in d.columns[1:] if re.search(rx, norm_col(c))), None)
        if c is None:
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        v = v.groupby(level=0).mean()
        out[name] = v.reindex(P[bridge].values).values
    n = int(out.notna().any(axis=1).sum())
    log(f"snRNA proportions: {n} miRNA individuals matched via {bridge}; columns {list(out.columns)}")
    return out if n else None


# --------------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------------
def design_matrix(df, covs):
    cols = [np.ones(len(df))]
    names = ["intercept"]
    for c in covs:
        if c not in df:
            continue
        v = df[c]
        if c == "batch":
            d = pd.get_dummies(v.astype(str), drop_first=True, dtype=float)
            d = d.loc[:, d.sum() >= 3]
            for k in d.columns:
                cols.append(d[k].values)
                names.append(f"batch[{k}]")
            continue
        x = pd.to_numeric(v, errors="coerce").values.astype(float)
        if np.isfinite(x).mean() < 0.5 or np.nanstd(x) == 0:
            continue
        x = np.where(np.isfinite(x), x, np.nanmedian(x))
        cols.append((x - x.mean()) / x.std())
        names.append(c)
    return np.column_stack(cols), names


def _null_logit(y, C, iters=50):
    beta = np.zeros(C.shape[1])
    for _ in range(iters):
        eta = np.clip(C @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = C.T @ (C * W[:, None]) + 1e-8 * np.eye(C.shape[1])
        step = np.linalg.solve(H, C.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = np.clip(C @ beta, -30, 30)
    return 1 / (1 + np.exp(-eta))


def score_test_binary(y, C, X):
    """Vectorised logistic score test of each column of X (n x B) adjusting for C. Returns z (B,)."""
    p = _null_logit(y, C)
    V = p * (1 - p)
    X = np.atleast_2d(X.T).T
    H = C.T @ (C * V[:, None])
    Xr = X - C @ np.linalg.solve(H, C.T @ (V[:, None] * X))
    U = Xr.T @ (y - p)
    var = (V[:, None] * Xr ** 2).sum(axis=0)
    return U / np.sqrt(np.where(var > 0, var, np.nan))


def score_test_linear(y, C, X):
    """Vectorised partial-correlation t (approx. z) of each column of X with y adjusting for C."""
    X = np.atleast_2d(X.T).T
    Q, _ = np.linalg.qr(C)
    yr = y - Q @ (Q.T @ y)
    Xr = X - Q @ (Q.T @ X)
    r = (Xr * yr[:, None]).sum(0) / np.sqrt((Xr ** 2).sum(0) * (yr ** 2).sum())
    df = len(y) - C.shape[1] - 1
    return r * np.sqrt(df / np.clip(1 - r ** 2, 1e-12, None))


def fit_effect(kind, y, C, x, extra=None):
    """Point estimate per SD of x (and optional extra columns). Returns dict."""
    import statsmodels.api as sm
    xs = (x - x.mean()) / x.std()
    cols = [C, xs[:, None]]
    if extra is not None:
        e = np.atleast_2d(extra.T).T
        e = (e - e.mean(0)) / e.std(0)
        cols.append(e)
    D = np.column_stack(cols)
    j = C.shape[1]
    try:
        if kind == "binary":
            m = sm.Logit(y, D).fit(disp=0, maxiter=200)
            b, se, p = m.params[j], m.bse[j], m.pvalues[j]
            res = dict(effect=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                       z=float(b / se), p=float(p), scale="OR per SD")
        else:
            m = sm.OLS(y, D).fit(cov_type="HC3")
            b, se, p = m.params[j], m.bse[j], m.pvalues[j]
            sdy = np.std(y)
            res = dict(effect=float(b / sdy), lo=float((b - 1.96 * se) / sdy), hi=float((b + 1.96 * se) / sdy),
                       z=float(b / se), p=float(p), scale="SD of outcome per SD")
        if extra is not None:
            res["extra_z"] = [float(m.params[k] / m.bse[k]) for k in range(j + 1, D.shape[1])]
            res["extra_p"] = [float(m.pvalues[k]) for k in range(j + 1, D.shape[1])]
        return res
    except Exception as e:  # noqa: BLE001
        return dict(effect=np.nan, lo=np.nan, hi=np.nan, z=np.nan, p=np.nan, scale=str(e)[:60])


def build_outcomes(P, props, covs):
    """List of outcome dicts with row mask, y, kind."""
    O = []
    dx = P.dx.astype(str)

    def add(name, kind, mask, y, label):
        mask = np.asarray(mask) & np.isfinite(y)
        if kind == "binary":
            n1, n0 = int((y[mask] == 1).sum()), int((y[mask] == 0).sum())
            if n1 < 15 or n0 < 15:
                return
        elif mask.sum() < 40:
            return
        O.append(dict(name=name, kind=kind, mask=mask, y=y.astype(float), label=label))

    add("AD_vs_CTRL", "binary", dx.isin(["AD", "CTRL"]).values, np.where(dx == "AD", 1.0, np.where(dx == "CTRL", 0.0, np.nan)),
        "clinical AD vs no cognitive impairment")
    add("MCI_vs_CTRL", "binary", dx.isin(["MCI", "CTRL"]).values, np.where(dx == "MCI", 1.0, np.where(dx == "CTRL", 0.0, np.nan)),
        "MCI vs no cognitive impairment")
    add("stage_trend", "continuous", dx.isin(["CTRL", "MCI", "AD"]).values,
        dx.map({"CTRL": 0.0, "MCI": 1.0, "AD": 2.0}).astype(float).values, "CTRL=0 < MCI=1 < AD=2 (linear trend)")
    if "pathAD" in P:
        add("pathAD_vs_pathCTRL", "binary", np.isfinite(P.pathAD.values), P.pathAD.values,
            "clinicopathological AD vs control (AMP-AD definition)")
    for c, lab in (("braak", "Braak stage (tangles)"), ("cerad_path", "CERAD (higher = more plaques)"),
                   ("mmse_lv", "MMSE at last visit")):
        if c in P:
            v = P[c].values.astype(float)
            add(c, "continuous", np.isfinite(v), v, lab)
    if props is not None:
        for c in props.columns:
            v = props[c].values.astype(float)
            v = np.where((v > 0) & (v < 1), np.log(v / (1 - v)), np.where(v >= 1, np.nan, v))
            add(c, "continuous", np.isfinite(v), v, f"snRNA {c} (logit)")
    for o in O:
        o["C"], o["Cnames"] = design_matrix(P.loc[o["mask"]], covs)
    return O


def test_outcome(o, X):
    """z for each column of X (n_all x B) on outcome o."""
    m = o["mask"]
    y = o["y"][m]
    Xm = X[m]
    if o["kind"] == "binary":
        return score_test_binary(y, o["C"], Xm)
    return score_test_linear(y, o["C"], Xm)


def emp_p(obs, null):
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) == 0:
        return np.nan
    return float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))


# --------------------------------------------------------------------------------------------------
# cross-validated utility
# --------------------------------------------------------------------------------------------------
def _cv_one_repeat(rep, Xcov, Xapoe, score, score_loeuf, Zmir, y, folds, seed, do_enet):
    warnings.filterwarnings("ignore")
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + rep)
    models = {"covariates": Xcov, "covariates+score": np.column_stack([Xcov, score])}
    if Xapoe is not None:
        models["covariates+APOE"] = np.column_stack([Xcov, Xapoe])
        models["covariates+APOE+score"] = np.column_stack([Xcov, Xapoe, score])
    if score_loeuf is not None:
        models["covariates+LOEUF_score"] = np.column_stack([Xcov, score_loeuf])
    pred = {k: np.full(len(y), np.nan) for k in models}
    if do_enet:
        pred["covariates+elastic_net_all_miRNAs"] = np.full(len(y), np.nan)
    for tr, te in skf.split(np.zeros(len(y)), y):
        for k, X in models.items():
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1e6, max_iter=5000))
            m.fit(X[tr], y[tr])
            pred[k][te] = m.predict_proba(X[te])[:, 1]
        if do_enet:
            X = np.column_stack([Xcov, Zmir])
            best, bestauc = None, -1
            from sklearn.metrics import roc_auc_score
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 1000 + rep)
            for C_ in (0.01, 0.03, 0.1, 0.3, 1.0):
                for l1 in (0.2, 0.5, 0.9):
                    aucs = []
                    for itr, ite in inner.split(np.zeros(len(tr)), y[tr]):
                        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          _enet(C_, l1))
                        m.fit(X[tr][itr], y[tr][itr])
                        aucs.append(roc_auc_score(y[tr][ite], m.predict_proba(X[tr][ite])[:, 1]))
                    if np.mean(aucs) > bestauc:
                        bestauc, best = np.mean(aucs), (C_, l1)
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), _enet(*best))
            m.fit(X[tr], y[tr])
            pred["covariates+elastic_net_all_miRNAs"][te] = m.predict_proba(X[te])[:, 1]
    return pred


def _enet(C_, l1):
    from sklearn.linear_model import LogisticRegression
    try:
        return LogisticRegression(penalty="elasticnet", solver="saga", C=C_, l1_ratio=l1, max_iter=3000, tol=1e-3)
    except TypeError:
        return LogisticRegression(solver="saga", C=C_, l1_ratio=l1, max_iter=3000, tol=1e-3)


def cv_utility(df, score, score_loeuf, Zmir, covs, folds, repeats, nboot, seed, n_jobs, log, do_enet=True):
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score
    y = df["y"].values.astype(int)
    num = [pd.to_numeric(df[c], errors="coerce").values for c in covs if c in df and c != "batch"]
    Xcov = np.column_stack(num) if num else np.zeros((len(df), 1))
    if "batch" in covs and "batch" in df:
        Xcov = np.column_stack([Xcov, pd.get_dummies(df.batch.astype(str), drop_first=True, dtype=float).values])
    Xapoe = df["apoe4"].values[:, None] if "apoe4" in df and np.isfinite(df.apoe4).mean() > 0.8 else None
    sl = score_loeuf[:, None] if score_loeuf is not None else None
    preds = Parallel(n_jobs=n_jobs)(delayed(_cv_one_repeat)(r, Xcov, Xapoe, score[:, None], sl, Zmir, y, folds, seed,
                                                            do_enet) for r in range(repeats))
    rows = []
    aucs = {k: np.array([roc_auc_score(y, p[k]) for p in preds]) for k in preds[0]}
    for k, a in aucs.items():
        rows.append(dict(model=k, auc_mean=a.mean(), auc_p2_5=np.percentile(a, 2.5), auc_p97_5=np.percentile(a, 97.5),
                         repeats=len(a)))
    tab = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    # paired bootstrap of the repeat-averaged out-of-fold predictions
    avg = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
    comps = [("covariates+score", "covariates")]
    if "covariates+APOE" in avg:
        comps.append(("covariates+APOE+score", "covariates+APOE"))
    comps.append(("covariates+elastic_net_all_miRNAs", "covariates")) if do_enet else None
    comps.append(("covariates+score", "covariates+elastic_net_all_miRNAs")) if do_enet else None
    if "covariates+LOEUF_score" in avg:
        comps.append(("covariates+score", "covariates+LOEUF_score"))
    drows = []
    for a, b in comps:
        d_obs = roc_auc_score(y, avg[a]) - roc_auc_score(y, avg[b])
        bs = []
        for _ in range(nboot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            bs.append(roc_auc_score(y[i], avg[a][i]) - roc_auc_score(y[i], avg[b][i]))
        bs = np.array(bs)
        per_rep = aucs[a] - aucs[b]
        drows.append(dict(comparison=f"{a} minus {b}", delta_auc=d_obs, boot_lo=np.percentile(bs, 2.5),
                          boot_hi=np.percentile(bs, 97.5), frac_repeats_positive=float((per_rep > 0).mean())))
    log(f"CV utility: {len(y)} individuals, {repeats} x {folds}-fold")
    return tab, pd.DataFrame(drows), aucs


# --------------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def fig_forest(df, title, path, xlabel, ref=1.0, log_x=True):
    plt = _plt()
    d = df.dropna(subset=["effect"]).reset_index(drop=True)
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(d) + 1.1))
    yy = np.arange(len(d))[::-1]
    col = ["#b2182b" if (str(x).startswith("PRIMARY")) else "#2166ac" for x in d.label]
    ax.errorbar(d.effect, yy, xerr=[d.effect - d.lo, d.hi - d.effect], fmt="none", ecolor="#666", lw=0.8)
    ax.scatter(d.effect, yy, c=col, s=16, zorder=3)
    ax.axvline(ref, color="#999", ls="--", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(d.label)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
# the analysis
# --------------------------------------------------------------------------------------------------
class Analysis:
    def __init__(self, cfg, log):
        self.cfg = cfg
        self.log = log
        self.out = cfg["out_dir"]
        self.T = os.path.join(self.out, "tables")
        self.F = os.path.join(self.out, "figures")
        os.makedirs(self.T, exist_ok=True)
        os.makedirs(self.F, exist_ok=True)
        self.rng = np.random.default_rng(cfg.get("seed", PLAN["seed"]))
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}
        self.n_perm = int(cfg.get("n_perm", PLAN["n_perm"]))
        self.k0 = float(PLAN["k0_pseudo_targets"])

    # ---------------------------------------------------------------------------------------- inputs
    def load_inputs(self):
        c, log = self.cfg, self.log
        prov = []
        for k in ("mirna_matrix", "mirna_meta", "clinical", "gnomad", "targetscan_summary", "targetscan_family",
                  "snrna_props", "bulk_counts", "bulk_samples", "gene_annot"):
            p = c.get(k)
            if p and os.path.exists(p):
                prov.append(dict(input=k, path=p, bytes=os.path.getsize(p),
                                 sha256=sha256(p) if os.path.getsize(p) < 2e9 else "skipped (>2 GB)"))
        for p in c.get("crispr_files", []):
            prov.append(dict(input="crispr_screen", path=p, bytes=os.path.getsize(p), sha256=sha256(p)))
        self.screens = load_screens(c["crispr_files"], log)
        self.loeuf = load_loeuf(c.get("gnomad"), log)
        self.vec = gene_vectors(self.screens, self.loeuf, log)
        self.mtb, mtb_path = load_mirtarbase(c["mirtarbase_candidates"], log)
        prov.append(dict(input="mirtarbase", path=mtb_path, bytes=os.path.getsize(mtb_path), sha256=sha256(mtb_path)))
        self.ts = load_targetscan(c.get("targetscan_summary"), c.get("targetscan_family"), log)
        write_tsv(pd.DataFrame(prov), os.path.join(self.T, "S00_input_provenance.tsv"))
        raw, scale = load_mirna_matrix(c["mirna_matrix"], log)
        self.raw = raw
        self.Z, self.abund = prepare_expression(raw, log, PLAN["mirna_filters"]["min_nonmissing_fraction"],
                                                PLAN["mirna_filters"]["drop_lowest_abundance_fraction"])
        self.summary["mirna_scale"] = scale
        self.summary["n_individuals_mirna"] = int(self.Z.shape[0])
        self.summary["n_mirna_features_raw"] = int(raw.shape[1])
        self.summary["n_mirna_features_kept"] = int(self.Z.shape[1])

    # ---------------------------------------------------------------------------------------- weights
    def build_weights(self):
        log = self.log
        feats = list(self.Z.columns)
        strong = self.mtb[self.mtb.strong][["mkey", "gene"]]
        allf = self.mtb[["mkey", "gene"]]
        self.tmaps = {"mtb_strong": TargetMap(feats, strong, None, log, "miRTarBase strong"),
                      "mtb_all": TargetMap(feats, allf, None, log, "miRTarBase all functional")}
        if self.ts is not None:
            self.tmaps["targetscan"] = TargetMap(feats, self.ts, "a", log, "TargetScan 8")
        write_tsv(self.tmaps["mtb_strong"].report, os.path.join(self.T, "S01_mirna_name_matching_mtb_strong.tsv"))
        for k, tm in self.tmaps.items():
            if k != "mtb_strong":
                write_tsv(tm.report, os.path.join(self.T, f"S01_mirna_name_matching_{k}.tsv"))
        self.cache = {}

        # primary
        A, genes, s = self.weight_inputs("mtb_strong", "composite")
        self.A, self.genes, self.s = A, genes, s
        self.w = compute_weights(A, s, "shrunk", self.k0)
        deg = self.tmaps["mtb_strong"].degree_full.reindex(genes).fillna(0).values
        self.strata = pd.qcut(stats.rankdata(deg, method="average"), 10, labels=False, duplicates="drop")
        self.matched = (A > 0).sum(axis=1) >= MIN_TARGETS
        n_m = int(self.matched.sum())
        if n_m < 20:
            raise RuntimeError(f"only {n_m} measured miRNAs have strong-evidence targets in the universe; "
                               "check S01_mirna_name_matching_mtb_strong.tsv")
        self.summary.update(n_mirna_with_targets=n_m, n_genes_universe=int(len(genes)),
                            n_target_pairs_used=int((A > 0).sum()))
        # weight table with diagnostics
        nt = A.sum(axis=1)
        sc = s - s.mean()
        mean_t = np.where(nt > 0, (A @ sc) / np.where(nt > 0, nt, 1), np.nan)
        sd_t = np.array([np.std(sc[A[i] > 0]) if nt[i] > 1 else np.nan for i in range(len(nt))])
        top_genes = []
        for i in range(len(nt)):
            idx = np.where(A[i] > 0)[0]
            o = idx[np.argsort(-sc[idx])][:5]
            top_genes.append(";".join(genes[o]))
        W = pd.DataFrame({"mirna": self.Z.columns, "n_targets_universe": nt.astype(int), "weight": self.w,
                          "mean_centred_survival_of_targets": mean_t,
                          "z_targets_vs_universe": mean_t / (sd_t / np.sqrt(np.maximum(nt, 1))),
                          "top_survival_targets": top_genes,
                          "mean_abundance": self.abund.values})
        self.Wtab = W
        # agreement of weight definitions (validity of weights)
        agree = {}
        for tk in self.tmaps:
            for vk in ("composite", "hits", "loeuf", "dayseries", "oxidative_specific"):
                if vk not in self.vec:
                    continue
                w2 = self.weights_for(tk, vk)
                ok = self.matched & (np.abs(w2) > 0)
                if ok.sum() > 10:
                    agree[f"{tk}|{vk}"] = float(stats.spearmanr(self.w[ok], w2[ok])[0])
        self.summary["weight_agreement_spearman_vs_primary"] = agree
        for k, v in agree.items():
            log(f"  weight agreement with primary: {k:35s} rho = {v:+.3f}")
        W["weight_targetscan_composite"] = self.weights_for("targetscan", "composite") if "targetscan" in self.tmaps else np.nan
        W["weight_mtb_strong_loeuf"] = self.weights_for("mtb_strong", "loeuf") if "loeuf" in self.vec else np.nan
        write_tsv(W.sort_values("weight", ascending=False), os.path.join(self.T, "T1_mirna_weights.tsv"))
        log(f"weights: {n_m} miRNAs; universe {len(genes)} genes; weight range {self.w[self.matched].min():+.3f} .. "
            f"{self.w[self.matched].max():+.3f}; positive {int((self.w > 0).sum())}, negative {int((self.w < 0).sum())}")

    def weight_inputs(self, tkey, vkey, exclude_ambiguous=False):
        key = (tkey, vkey, exclude_ambiguous)
        if key in self.cache:
            return self.cache[key]
        tm = self.tmaps[tkey]
        v = self.vec[vkey]
        genes = pd.Index(sorted(set(tm.table.gene) & set(v.index)))
        A = tm.matrix(genes, exclude_ambiguous)
        s = v.reindex(genes).values.astype(float)
        self.cache[key] = (A, genes, s)
        return self.cache[key]

    def weights_for(self, tkey, vkey, agg="shrunk", exclude_ambiguous=False):
        A, genes, s = self.weight_inputs(tkey, vkey, exclude_ambiguous)
        a_scale = float(np.median(A[A > 0])) if (A > 0).any() else 1.0
        return compute_weights(A, s, agg, self.k0, center=True, a_scale=a_scale)

    def score_from_w(self, w, Z=None):
        Z = self.Z.values if Z is None else Z
        s = Z @ w
        return s

    # ---------------------------------------------------------------------------------------- phenotypes
    def load_pheno(self):
        c = self.cfg
        P, info = load_phenotypes(list(self.Z.index), c.get("mirna_meta"), c.get("clinical"), self.log)
        self.P = P
        self.props = load_snrna_props(c.get("snrna_props"), P, self.log)
        self.covs = [k for k in ("age_death", "female", "pmi", "batch") if k in P]
        self.summary["phenotype_info"] = info
        self.summary["covariates"] = self.covs
        ctrl = (P.dx == "CTRL").values
        self.ctrl = ctrl if ctrl.sum() >= 20 else np.ones(len(P), bool)

    def standardise(self, s):
        return (s - s[self.ctrl].mean()) / s[self.ctrl].std()

    # ---------------------------------------------------------------------------------------- main tests
    def primary_and_secondary(self):
        log = self.log
        self.S = self.standardise(self.score_from_w(self.w))
        self.O = build_outcomes(self.P, self.props, self.covs)
        self.Oname = {o["name"]: o for o in self.O}
        if "AD_vs_CTRL" not in self.Oname:
            raise RuntimeError("primary outcome AD_vs_CTRL has fewer than 15 cases or controls")
        comps = {"score_LOEUF": ("mtb_strong", "loeuf"), "score_neuron_specific": ("mtb_strong", "neuron_specific")}
        self.comp_scores = {}
        for k, (tk, vk) in comps.items():
            if vk in self.vec:
                self.comp_scores[k] = self.standardise(self.score_from_w(self.weights_for(tk, vk)))
        A = self.A
        self.comp_scores["score_target_count"] = self.standardise(self.score_from_w(
            np.where(self.matched, A.sum(1) / (A.sum(1) + self.k0), 0)))
        self.comp_scores["global_mirna_level"] = self.standardise(self.Z.values.mean(axis=1))
        rows = []
        for o in self.O:
            m = o["mask"]
            r = fit_effect(o["kind"], o["y"][m], o["C"], self.S[m])
            r.update(outcome=o["name"], label=o["label"], kind=o["kind"], n=int(m.sum()),
                     n_cases=int(o["y"][m].sum()) if o["kind"] == "binary" else np.nan,
                     expected=PLAN["expected_direction"].get(o["name"], ""))
            rows.append(r)
        R = pd.DataFrame(rows)
        sec = R.outcome != "AD_vs_CTRL"
        R["q_BH_secondary"] = np.nan
        R.loc[sec, "q_BH_secondary"] = bh(R.loc[sec, "p"].values)
        R["direction_as_expected"] = [(np.sign(z) > 0) == (e == "+") if e else np.nan for z, e in zip(R.z, R.expected)]
        self.R = R
        prim = R[R.outcome == "AD_vs_CTRL"].iloc[0]
        log(f"PRIMARY AD vs CTRL: OR per SD = {prim.effect:.3f} [{prim.lo:.3f}, {prim.hi:.3f}], p = {prim.p:.3g}, "
            f"n = {prim.n} ({int(prim.n_cases)} AD)")
        # comparators: each alone, and jointly with the primary score
        o = self.Oname["AD_vs_CTRL"]
        m = o["mask"]
        crow = []
        crow.append(dict(model="miRBurden (primary)", **{k: v for k, v in fit_effect("binary", o["y"][m], o["C"], self.S[m]).items()}))
        for k, sc in self.comp_scores.items():
            alone = fit_effect("binary", o["y"][m], o["C"], sc[m])
            joint = fit_effect("binary", o["y"][m], o["C"], self.S[m], extra=sc[m])
            crow.append(dict(model=f"{k} alone", **alone))
            crow.append(dict(model=f"miRBurden adjusted for {k}", **{kk: vv for kk, vv in joint.items() if not kk.startswith("extra")},
                             other_z=joint.get("extra_z", [np.nan])[0], other_p=joint.get("extra_p", [np.nan])[0]))
            crow[-1]["corr_with_primary"] = float(np.corrcoef(self.S, sc)[0, 1])
        self.Ctab = pd.DataFrame(crow)
        write_tsv(self.Ctab, os.path.join(self.T, "T3_comparator_scores_AD_vs_CTRL.tsv"))
        # APOE and neuron-proportion adjusted sensitivity
        extra = []
        if "apoe4" in self.P and np.isfinite(self.P.apoe4).mean() > 0.8:
            a4 = self.P.apoe4.values.astype(float)
            mm = m & np.isfinite(a4)
            r = fit_effect("binary", o["y"][mm], design_matrix(self.P.loc[mm], self.covs)[0], self.S[mm], extra=a4[mm])
            extra.append(dict(model="adjusted for APOE e4 dose", **{k: v for k, v in r.items() if not k.startswith("extra")}, n=int(mm.sum())))
        if self.props is not None:
            neur = self.props.get("exc_neuron_prop")
            if neur is not None:
                nv = neur.values.astype(float)
                if "inh_neuron_prop" in self.props:
                    nv = nv + self.props["inh_neuron_prop"].values.astype(float)
                mm = m & np.isfinite(nv)
                if (o["y"][mm] == 1).sum() >= 15 and (o["y"][mm] == 0).sum() >= 15:
                    C2 = design_matrix(self.P.loc[mm], self.covs)[0]
                    r0 = fit_effect("binary", o["y"][mm], C2, self.S[mm])
                    r1 = fit_effect("binary", o["y"][mm], C2, self.S[mm], extra=nv[mm])
                    extra.append(dict(model="snRNA subset, unadjusted", **r0, n=int(mm.sum())))
                    extra.append(dict(model="snRNA subset, adjusted for neuron proportion",
                                      **{k: v for k, v in r1.items() if not k.startswith("extra")}, n=int(mm.sum())))
        gl = self.comp_scores["global_mirna_level"]
        r = fit_effect("binary", o["y"][m], o["C"], self.S[m], extra=gl[m])
        extra.append(dict(model="adjusted for global miRNA level", **{k: v for k, v in r.items() if not k.startswith("extra")}, n=int(m.sum())))
        self.Etab = pd.DataFrame(extra)
        write_tsv(self.Etab, os.path.join(self.T, "T3b_confounder_sensitivity_AD_vs_CTRL.tsv"))

    # ---------------------------------------------------------------------------------------- permutation nulls
    def permutation_nulls(self):
        log, B = self.log, self.n_perm
        Zv = self.Z.values
        obs = {o["name"]: float(test_outcome(o, self.S[:, None])[0]) for o in self.O}
        chunk = 250
        nullG = {o["name"]: [] for o in self.O}
        nullM = {o["name"]: [] for o in self.O}
        t0 = time.time()
        sc = self.s - self.s.mean()
        for b0 in range(0, B, chunk):
            b = min(chunk, B - b0)
            Pidx = strata_perm(self.strata, b, self.rng)
            Wp = compute_weights(self.A, sc[Pidx], "shrunk", self.k0, center=False)
            Sp = Zv @ Wp
            for o in self.O:
                nullG[o["name"]].append(test_outcome(o, Sp))
        log(f"G-permutation null: {B} permutations in {time.time() - t0:.0f}s")
        t0 = time.time()
        mi = np.where(self.matched)[0]
        ab = self.abund.values[mi]
        terc = pd.qcut(stats.rankdata(ab), 3, labels=False)
        for b0 in range(0, B, chunk):
            b = min(chunk, B - b0)
            Wp = np.zeros((len(self.w), b))
            Pidx = strata_perm(terc, b, self.rng)
            Wp[mi] = self.w[mi][Pidx]
            Sp = Zv @ Wp
            for o in self.O:
                nullM[o["name"]].append(test_outcome(o, Sp))
        log(f"M-permutation null: {B} permutations in {time.time() - t0:.0f}s")
        rows = []
        self.nulls = {}
        for o in self.O:
            g = np.concatenate(nullG[o["name"]])
            mm = np.concatenate(nullM[o["name"]])
            self.nulls[o["name"]] = (g, mm)
            z = obs[o["name"]]
            rows.append(dict(outcome=o["name"], z_obs=z,
                             p_G=emp_p(z, g), null_G_mean=np.nanmean(g), null_G_sd=np.nanstd(g),
                             z_vs_G=(z - np.nanmean(g)) / np.nanstd(g),
                             p_M=emp_p(z, mm), null_M_mean=np.nanmean(mm), null_M_sd=np.nanstd(mm),
                             z_vs_M=(z - np.nanmean(mm)) / np.nanstd(mm), n_perm=B))
        self.Ntab = pd.DataFrame(rows)
        write_tsv(self.Ntab, os.path.join(self.T, "T2_permutation_nulls.tsv"))
        p = self.Ntab[self.Ntab.outcome == "AD_vs_CTRL"].iloc[0]
        log(f"PRIMARY nulls: z_obs = {p.z_obs:+.2f}; G-perm p = {p.p_G:.4f} (null mean {p.null_G_mean:+.2f}); "
            f"M-perm p = {p.p_M:.4f} (null mean {p.null_M_mean:+.2f})")

    # ---------------------------------------------------------------------------------------- robustness
    def robustness(self):
        o = self.Oname["AD_vs_CTRL"]
        m = o["mask"]
        rows = []

        def add(label, w=None, S=None, note=""):
            if S is None:
                if w is None or not np.any(w != 0):
                    return
                S = self.standardise(self.score_from_w(w))
            r = fit_effect("binary", o["y"][m], o["C"], S[m])
            r.update(label=label, note=note, corr_with_primary=float(np.corrcoef(S, self.S)[0, 1]))
            rows.append(r)

        add("PRIMARY: composite x miRTarBase strong, shrunk mean", w=self.w)
        for vk in self.vec:
            if vk in ("composite", "loeuf", "neuron_specific"):
                continue
            add(f"gene vector: {vk}", w=self.weights_for("mtb_strong", vk))
        add("targets: miRTarBase all functional", w=self.weights_for("mtb_all", "composite"))
        if "targetscan" in self.tmaps:
            wt = self.weights_for("targetscan", "composite")
            add("targets: TargetScan 8 (context++ weighted)", w=wt)
            ws = self.w / (np.std(self.w[self.matched]) or 1)
            wt2 = wt / (np.std(wt[wt != 0]) or 1)
            both = (self.w != 0) & (wt != 0)
            add("targets: consensus (mean of miRTarBase and TargetScan weights)", w=np.where(both, (ws + wt2) / 2, 0))
        add("aggregation: sum over targets", w=self.weights_for("mtb_strong", "composite", "sum"))
        add("aggregation: Stouffer (sum / sqrt n)", w=self.weights_for("mtb_strong", "composite", "stouffer"))
        add("names: arm-ambiguous matches excluded", w=self.weights_for("mtb_strong", "composite", exclude_ambiguous=True))
        ab = self.abund.values
        aw = 2 ** (ab - ab.max())
        aw = aw / aw[self.matched].mean()
        add("expression: abundance-weighted", w=self.w * aw)
        Xc = self.raw.reindex(columns=self.Z.columns)
        Xc = (Xc.fillna(Xc.median()) - Xc.fillna(Xc.median()).mean()).values
        add("expression: centred log, not scaled", S=self.standardise(Xc @ self.w))
        Zr = self.Z.values.copy()
        Zr = (Zr - Zr.mean(1, keepdims=True))
        add("expression: per-individual centring (removes global miRNA level)", S=self.standardise(Zr @ self.w))
        posw = np.where(self.w > 0, self.w, 0)
        add("weights: positive (harmful) part only", w=posw)
        self.Rob = pd.DataFrame(rows)
        prim_sign = np.sign(self.Rob.z.iloc[0])
        self.Rob["same_sign_as_primary"] = np.sign(self.Rob.z) == prim_sign
        write_tsv(self.Rob, os.path.join(self.T, "T5_robustness_variants_AD_vs_CTRL.tsv"))
        fig_forest(self.Rob.rename(columns={"label": "label"}), "AD vs control: robustness of the miRBurden score",
                   os.path.join(self.F, "Fig4_robustness_forest.png"), "odds ratio per SD (95% CI)")

    # ---------------------------------------------------------------------------------------- utility
    def utility(self):
        o = self.Oname["AD_vs_CTRL"]
        m = o["mask"]
        df = self.P.loc[m].copy()
        df["y"] = o["y"][m]
        sl = self.comp_scores.get("score_LOEUF")
        cv = PLAN["cv"]
        reps = int(self.cfg.get("cv_repeats", cv["repeats"]))
        tab, dtab, aucs = cv_utility(df, self.S[m], sl[m] if sl is not None else None, self.Z.values[m],
                                     self.covs, cv["folds"], reps, int(self.cfg.get("n_boot", cv["bootstrap"])),
                                     PLAN["seed"], int(self.cfg.get("threads", 4)), self.log,
                                     do_enet=bool(self.cfg.get("elastic_net", True)))
        self.Utab, self.Dtab, self.aucs = tab, dtab, aucs
        write_tsv(tab, os.path.join(self.T, "T6_cv_auc_by_model.tsv"))
        write_tsv(dtab, os.path.join(self.T, "T6b_cv_auc_differences.tsv"))
        # quintiles
        S = self.S[m]
        y = o["y"][m]
        q = pd.qcut(S, 5, labels=False)
        rows = []
        import statsmodels.api as sm
        D = np.column_stack([o["C"], pd.get_dummies(q, drop_first=True, dtype=float).values])
        try:
            fit = sm.Logit(y, D).fit(disp=0)
            k = o["C"].shape[1]
            ors = [1.0] + list(np.exp(fit.params[k:]))
            los = [np.nan] + list(np.exp(fit.params[k:] - 1.96 * fit.bse[k:]))
            his = [np.nan] + list(np.exp(fit.params[k:] + 1.96 * fit.bse[k:]))
        except Exception:  # noqa: BLE001
            ors, los, his = [np.nan] * 5, [np.nan] * 5, [np.nan] * 5
        for i in range(5):
            rows.append(dict(quintile=i + 1, n=int((q == i).sum()), AD_fraction=float(y[q == i].mean()),
                             OR_vs_Q1=ors[i], lo=los[i], hi=his[i]))
        self.Qtab = pd.DataFrame(rows)
        write_tsv(self.Qtab, os.path.join(self.T, "T6c_score_quintiles_AD_vs_CTRL.tsv"))

    # ---------------------------------------------------------------------------------------- per-miRNA
    def per_mirna(self):
        o = self.Oname["AD_vs_CTRL"]
        m = o["mask"]
        Zv = self.Z.values
        zf = test_outcome(o, Zv)
        mi = np.where(self.matched)[0]
        Sraw = Zv @ self.w
        loo = Sraw[:, None] - Zv[:, mi] * self.w[mi][None, :]
        zloo = test_outcome(o, loo)
        T = self.Wtab.copy()
        T["z_assoc_AD"] = zf
        T["contribution"] = T.weight * T.z_assoc_AD
        T["z_primary_without_this_miRNA"] = np.nan
        T.loc[T.index[mi], "z_primary_without_this_miRNA"] = zloo
        T = T.sort_values("contribution", ascending=False)
        self.LOO = T
        write_tsv(T, os.path.join(self.T, "T7_per_mirna_contribution_and_leave_one_out.tsv"))
        self.summary["leave_one_out_min_z"] = float(np.nanmin(zloo))
        self.summary["leave_one_out_max_z"] = float(np.nanmax(zloo))

    # ---------------------------------------------------------------------------------------- mechanistic check
    def mechanistic(self):
        c, log = self.cfg, self.log
        if not (c.get("bulk_counts") and os.path.exists(c["bulk_counts"]) and c.get("bulk_samples")
                and os.path.exists(c["bulk_samples"])):
            log("mechanistic check: bulk RNA-seq not available; skipped")
            self.Mtab = None
            return
        try:
            smp = pd.read_csv(c["bulk_samples"], sep="\t", dtype=str)
            sid = find_col(smp.columns, exact=("specimenID", "sample", "sample_id"))
            ind = find_col(smp.columns, exact=("individualID",))
            pj = find_col(smp.columns, exact=("projid",))
            cnt = pd.read_csv(c["bulk_counts"], sep="\t", index_col=0)
            cnt = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
            smp = smp[smp[sid].isin(cnt.columns)].drop_duplicates(sid)
            key = smp[ind].map(clean_id) if ind else smp[pj].map(clean_id)
            P = self.P
            target_key = P.individualID if ind else P.projid
            m2 = dict(zip(target_key, P.index))
            smp = smp.assign(_s=key.map(m2)).dropna(subset=["_s"]).drop_duplicates("_s")
            if len(smp) < 60:
                log(f"mechanistic check: only {len(smp)} individuals with miRNA and RNA-seq; skipped")
                self.Mtab = None
                return
            cnt = cnt[smp[sid].values]
            cnt.columns = smp._s.values
            ann = None
            if c.get("gene_annot") and os.path.exists(c["gene_annot"]):
                ann = pd.read_csv(c["gene_annot"], sep="\t", dtype=str)
            ids = cnt.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
            if ann is not None and ids.str.startswith("ENSG").mean() > 0.5:
                ce = find_col(ann.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
                cs = find_col(ann.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
                mp = dict(zip(ann[ce].str.replace(r"\.\d+$", "", regex=True), ann[cs].str.upper()))
                sym = ids.map(mp)
            else:
                sym = ids.str.upper()
            cnt.index = sym
            cnt = cnt[cnt.index.notna() & (cnt.index != "")]
            cnt = cnt.groupby(level=0).sum()
            cpm = cnt / cnt.sum() * 1e6
            keep = (cpm >= 1).mean(axis=1) >= 0.2
            L = np.log2(cpm[keep] + 1)
            Ez = L.sub(L.mean(axis=1), axis=0).div(L.std(axis=1), axis=0).T  # individuals x genes
            inds = Ez.index
            s_full = self.vec["composite"]
            targeted = set(self.genes[(self.A[self.matched] > 0).any(axis=0)])
            ess = [g for g in Ez.columns if g in targeted and s_full.get(g, -9) > 1.645]
            neur_markers = [g for g in ("SNAP25", "SYT1", "RBFOX3", "STMN2", "GAP43", "SYN1", "NEFL", "GRIN1", "ENO2", "VSNL1")
                            if g in Ez.columns and g not in ess]
            if len(ess) < 10:
                log(f"mechanistic check: only {len(ess)} essential targeted genes expressed; skipped")
                self.Mtab = None
                return
            Pm = self.P.loc[inds]
            neur = Ez[neur_markers].mean(axis=1).values if neur_markers else None
            Cdf = Pm.copy()
            if neur is not None:
                Cdf["neuronal_content"] = neur
            Cdf["dx_AD"] = (Pm.dx == "AD").astype(float).values
            Cdf["dx_MCI"] = (Pm.dx == "MCI").astype(float).values
            C, _ = design_matrix(Cdf, self.covs + ["neuronal_content", "dx_AD", "dx_MCI"])
            S = self.S[[self.P.index.get_loc(i) for i in inds]]
            N_obs = Ez[ess].mean(axis=1).values
            z_obs = float(score_test_linear(N_obs, C, S[:, None])[0])
            # null gene sets: same size, targeted non-essential genes, matched on mean expression decile
            pool = [g for g in Ez.columns if g in targeted and g in s_full.index and s_full[g] < 0.5]
            mexp = L.mean(axis=1)
            dec = pd.qcut(mexp.rank(method="first"), 10, labels=False)
            need = dec[ess].value_counts()
            pool_by = {d: [g for g in pool if dec[g] == d] for d in need.index}
            zs = []
            for _ in range(1000):
                gs = []
                for d, k in need.items():
                    pb = pool_by[d]
                    if len(pb) >= k:
                        gs += list(self.rng.choice(pb, k, replace=False))
                if len(gs) < 0.8 * len(ess):
                    continue
                zs.append(score_test_linear(Ez[gs].mean(axis=1).values, C, S[:, None])[0])
            zs = np.array(zs)
            p_one = float((1 + np.sum(zs <= z_obs)) / (1 + len(zs)))
            self.Mtab = pd.DataFrame([dict(n_individuals=len(inds), n_essential_targeted_genes=len(ess),
                                           neuronal_markers_used=";".join(neur_markers), z_score_vs_essential_target_expression=z_obs,
                                           null_mean=np.mean(zs), null_sd=np.std(zs), n_null_sets=len(zs),
                                           p_one_sided_lower_than_matched_genes=p_one)])
            write_tsv(self.Mtab, os.path.join(self.T, "T8_mechanistic_essential_target_expression.tsv"))
            log(f"mechanistic check: n = {len(inds)}, {len(ess)} essential targeted genes; z = {z_obs:+.2f} "
                f"(matched-gene null mean {np.mean(zs):+.2f}); one-sided p = {p_one:.3f}")
        except Exception as e:  # noqa: BLE001
            log(f"mechanistic check failed ({e}); skipped")
            log(traceback.format_exc())
            self.Mtab = None

    # ---------------------------------------------------------------------------------------- figures
    def figures(self):
        plt = _plt()
        W = self.Wtab[self.matched]
        # Fig 1 weights
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].hist(W.weight, bins=40, color="#4d4d4d")
        ax[0].axvline(0, color="#b2182b", lw=0.8)
        ax[0].set_xlabel("miRNA weight w (centred survival dependency of targets)")
        ax[0].set_ylabel("miRNAs")
        ax[0].set_title(f"{len(W)} measured miRNAs with validated targets")
        t = pd.concat([W.nlargest(12, "weight"), W.nsmallest(8, "weight")])
        ax[1].barh(range(len(t))[::-1], t.weight, color=["#b2182b" if x > 0 else "#2166ac" for x in t.weight])
        ax[1].set_yticks(range(len(t))[::-1])
        ax[1].set_yticklabels([f"{a} (n={b})" for a, b in zip(t.mirna, t.n_targets_universe)], fontsize=6)
        ax[1].set_xlabel("weight")
        ax[1].set_title("largest positive (harmful) and negative weights")
        fig.tight_layout()
        fig.savefig(os.path.join(self.F, "Fig1_mirna_weights.png"))
        plt.close(fig)
        # Fig 2 score by group + quintiles
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
        groups = [g for g in ("CTRL", "MCI", "AD") if (self.P.dx == g).sum() > 0]
        data = [self.S[(self.P.dx == g).values] for g in groups]
        ax[0].boxplot(data, showfliers=False)
        ax[0].set_xticks(range(1, len(groups) + 1))
        ax[0].set_xticklabels(groups)
        for i, d in enumerate(data):
            ax[0].scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(d)), d, s=3, alpha=0.4, color="#333")
        ax[0].set_ylabel("miRBurden score (SD units, controls = 0)")
        ax[0].set_title("score by clinical diagnosis")
        if hasattr(self, "Qtab"):
            ax[1].bar(self.Qtab.quintile, self.Qtab.AD_fraction, color="#777")
            ax[1].set_xlabel("score quintile (AD + controls)")
            ax[1].set_ylabel("fraction with AD")
            ax[1].set_title("AD fraction by score quintile")
        fig.tight_layout()
        fig.savefig(os.path.join(self.F, "Fig2_score_by_group_and_quintile.png"))
        plt.close(fig)
        # Fig 3 nulls
        if hasattr(self, "nulls"):
            g, mm = self.nulls["AD_vs_CTRL"]
            z = self.Ntab.set_index("outcome").loc["AD_vs_CTRL", "z_obs"]
            fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
            for a, d, tl in ((ax[0], g, "G: survival scores permuted across genes\n(within target-degree deciles)"),
                             (ax[1], mm, "M: weights permuted across miRNAs\n(within abundance terciles)")):
                a.hist(d, bins=60, color="#bbbbbb")
                a.axvline(z, color="#b2182b", lw=1.2, label=f"observed z = {z:+.2f}")
                a.set_xlabel("score-test z, AD vs control")
                a.set_title(tl)
                a.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig3_permutation_nulls_primary.png"))
            plt.close(fig)
        # Fig 5 outcomes
        R = self.R.copy()
        R["label"] = [f"{a} (n={b})" for a, b in zip(R.outcome, R.n)]
        R["effect"], R["lo"], R["hi"] = R.z, R.z - 1.96, R.z + 1.96
        fig_forest(R, "miRBurden score vs outcomes (Wald z, adjusted)", os.path.join(self.F, "Fig5_outcomes_z.png"),
                   "z (positive = higher score with more disease / higher value)", ref=0.0, log_x=False)
        # Fig 6 AUC
        if hasattr(self, "aucs"):
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ks = list(self.aucs)
            try:
                ax.boxplot([self.aucs[k] for k in ks], orientation="horizontal", showfliers=False)
            except TypeError:
                ax.boxplot([self.aucs[k] for k in ks], vert=False, showfliers=False)
            ax.set_yticks(range(1, len(ks) + 1))
            ax.set_yticklabels(ks)
            ax.set_xlabel("cross-validated AUC (AD vs control), across repeats")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig6_cv_auc.png"))
            plt.close(fig)
        # Fig 7 LOO
        if hasattr(self, "LOO"):
            d = self.LOO.dropna(subset=["z_primary_without_this_miRNA"]).sort_values("z_primary_without_this_miRNA")
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(np.arange(len(d)), d.z_primary_without_this_miRNA, ".", ms=3, color="#333")
            z = self.Ntab.set_index("outcome").loc["AD_vs_CTRL", "z_obs"] if hasattr(self, "Ntab") else np.nan
            ax.axhline(z, color="#b2182b", lw=0.8, label="all miRNAs")
            ax.axhline(1.96, color="#999", ls="--", lw=0.6)
            ax.axhline(-1.96, color="#999", ls="--", lw=0.6)
            ax.set_xlabel("miRNA left out (sorted)")
            ax.set_ylabel("primary z without it")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig7_leave_one_mirna_out.png"))
            plt.close(fig)

    # ---------------------------------------------------------------------------------------- verdict & report
    def verdict(self):
        prim = self.R[self.R.outcome == "AD_vs_CTRL"].iloc[0]
        nt = self.Ntab.set_index("outcome").loc["AD_vs_CTRL"]
        crit = {}
        crit["C1_association"] = bool(prim.p < 0.05 and prim.effect > 1)
        crit["C2_beyond_network"] = bool(nt.p_G < 0.05 and np.sign(nt.z_obs - nt.null_G_mean) == np.sign(nt.z_obs))
        crit["C3_mirna_specific"] = bool(nt.p_M < 0.05 and np.sign(nt.z_obs - nt.null_M_mean) == np.sign(nt.z_obs))
        j = self.Ctab[self.Ctab.model == "miRBurden adjusted for score_LOEUF"]
        crit["C4_neuron_specific"] = bool(len(j) and j.p.iloc[0] < 0.05 and j.z.iloc[0] > 0) if len(j) else None
        d = self.Dtab[self.Dtab.comparison == "covariates+score minus covariates"] if hasattr(self, "Dtab") else pd.DataFrame()
        crit["C5_utility"] = bool(len(d) and d.boot_lo.iloc[0] > 0) if len(d) else None
        crit["C6_robust"] = bool(self.Rob.same_sign_as_primary.mean() >= 0.8) if hasattr(self, "Rob") else None
        valid = crit["C1_association"] and crit["C2_beyond_network"] and crit["C3_mirna_specific"]
        crit["VALID"] = bool(valid)
        crit["SPECIFIC"] = bool(valid and crit["C4_neuron_specific"])
        crit["USEFUL"] = bool(valid and crit["C5_utility"])
        if prim.p < 0.05 and prim.effect < 1:
            crit["note"] = "significant association OPPOSITE to the pre-specified direction"
        self.crit = crit
        self.summary["criteria"] = crit
        self.log("CRITERIA: " + json.dumps(crit))

    def report(self):
        S = self.summary
        prim = self.R[self.R.outcome == "AD_vs_CTRL"].iloc[0]
        nt = self.Ntab.set_index("outcome").loc["AD_vs_CTRL"]
        L = []
        L.append(f"# miRBurden results (v{VERSION})\n")
        L.append(f"Run: {S['started']} - {S.get('finished', '')}\n")
        L.append("## Verdict on the pre-registered criteria\n")
        for k, v in self.crit.items():
            L.append(f"- **{k}**: {v}  {PLAN['criteria'].get(k, '')}")
        L.append("\n## Data\n")
        L.append(f"- individuals with brain miRNA: {S['n_individuals_mirna']}; miRNA features {S['n_mirna_features_raw']} -> "
                 f"{S['n_mirna_features_kept']} after QC; {S['n_mirna_with_targets']} with strong-evidence targets")
        L.append(f"- gene universe: {S['n_genes_universe']} genes; target pairs used {S['n_target_pairs_used']}")
        L.append(f"- covariates: {', '.join(S['covariates'])}; miRNA scale: {S['mirna_scale']}")
        L.append(f"- diagnosis counts: {self.P.dx.value_counts().to_dict()}")
        L.append(f"- phenotype sources: {S['phenotype_info'].get('sources')}")
        L.append("\n## Primary result: AD vs control\n")
        L.append(f"OR per SD = {prim.effect:.3f} (95% CI {prim.lo:.3f}-{prim.hi:.3f}), p = {prim.p:.3g}, n = {prim.n} "
                 f"({int(prim.n_cases)} AD).")
        L.append(f"Permutation nulls ({int(nt.n_perm)} each): observed z = {nt.z_obs:+.2f}; "
                 f"G (gene labels) p = {nt.p_G:.4f}, null mean z {nt.null_G_mean:+.2f}; "
                 f"M (miRNA weights) p = {nt.p_M:.4f}, null mean z {nt.null_M_mean:+.2f}.")
        L.append("\n## All outcomes\n")
        L.append(self.R[["outcome", "n", "effect", "lo", "hi", "scale", "z", "p", "q_BH_secondary", "expected",
                         "direction_as_expected"]].round(4).to_markdown(index=False) if _has_tabulate() else
                 self.R.round(4).to_string(index=False))
        L.append("\n## Permutation nulls, all outcomes\n")
        L.append(_md(self.Ntab.round(4)))
        L.append("\n## Comparator scores (AD vs control)\n")
        L.append(_md(self.Ctab.round(4)))
        L.append("\n## Confounder sensitivity\n")
        L.append(_md(self.Etab.round(4)))
        if hasattr(self, "Rob"):
            L.append("\n## Robustness variants\n")
            L.append(_md(self.Rob[["label", "effect", "lo", "hi", "p", "corr_with_primary", "same_sign_as_primary"]].round(4)))
        if hasattr(self, "Utab"):
            L.append("\n## Cross-validated utility\n")
            L.append(_md(self.Utab.round(4)))
            L.append("")
            L.append(_md(self.Dtab.round(4)))
            L.append("")
            L.append(_md(self.Qtab.round(4)))
        if getattr(self, "Mtab", None) is not None:
            L.append("\n## Mechanistic check (essential target expression)\n")
            L.append(_md(self.Mtab.round(4)))
        L.append("\n## Weight agreement (Spearman with primary weights)\n")
        for k, v in S.get("weight_agreement_spearman_vs_primary", {}).items():
            L.append(f"- {k}: {v:+.3f}")
        L.append("\n## Top contributing miRNAs (weight x own AD association)\n")
        L.append(_md(self.LOO.head(15)[["mirna", "weight", "n_targets_universe", "z_assoc_AD", "contribution",
                                        "z_primary_without_this_miRNA", "top_survival_targets"]].round(4)))
        with open(os.path.join(self.out, "REPORT.md"), "w") as f:
            f.write("\n".join(L) + "\n")

    def run(self):
        steps = [("inputs", self.load_inputs), ("weights", self.build_weights), ("phenotypes", self.load_pheno),
                 ("primary_and_secondary", self.primary_and_secondary), ("permutation_nulls", self.permutation_nulls),
                 ("robustness", self.robustness), ("per_mirna", self.per_mirna), ("utility", self.utility),
                 ("mechanistic", self.mechanistic), ("figures", self.figures)]
        status = {}
        for name, fn in steps:
            self.log(f"===== STEP {name} =====")
            t0 = time.time()
            try:
                fn()
                status[name] = f"ok ({time.time() - t0:.0f}s)"
            except Exception as e:  # noqa: BLE001
                status[name] = f"FAILED: {e}"
                self.log(f"STEP {name} FAILED: {e}")
                self.log(traceback.format_exc())
                if name in ("inputs", "weights", "phenotypes", "primary_and_secondary"):
                    break
        self.summary["steps"] = status
        try:
            if hasattr(self, "Ntab"):
                self.verdict()
        except Exception as e:  # noqa: BLE001
            self.log(f"verdict failed: {e}")
        self.summary["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        try:
            if hasattr(self, "crit"):
                self.report()
        except Exception as e:  # noqa: BLE001
            self.log(f"report failed: {e}\n{traceback.format_exc()}")
        # individual-level scores stay on the cluster (controlled-access data), outside the archive
        try:
            if hasattr(self, "S"):
                ind = pd.DataFrame({"sample": self.P.index, "dx": self.P.dx.values, "miRBurden": self.S})
                for k, v in self.comp_scores.items():
                    ind[k] = v
                ind.to_csv(os.path.join(self.cfg["private_dir"], "individual_scores.tsv"), sep="\t", index=False)
        except Exception as e:  # noqa: BLE001
            self.log(f"individual scores not written: {e}")
        with open(os.path.join(self.out, "summary.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        ok = all(not str(v).startswith("FAILED") for v in status.values())
        return 0 if ok else 1


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _md(df):
    if _has_tabulate():
        return df.to_markdown(index=False)
    return "```\n" + df.to_string(index=False) + "\n```"


# --------------------------------------------------------------------------------------------------
# self-test: the real code on synthetic worlds with known truth
# --------------------------------------------------------------------------------------------------
def selftest(out_dir, log, n_null=200, n_perm=500, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    res = {"unit": {}, "worlds": {}}

    # ---- unit checks
    u = res["unit"]
    u["gene_cell_markdown"] = parse_gene_cell("[HMGCR](/gene/?gene=HMGCR)") == "HMGCR"
    u["hit_class_variants"] = all(re.sub(r"[^a-z]", "", h.lower()) == "negativehit" for h in ("NegativeHit", "Negative Hit", "negative_hit"))
    rk = {"mir-21-5p": 10, "mir-132-3p": 5, "mir-132-5p": 2, "let-7a-5p": 7, "mir-320a": 4}
    u["name_exact"] = match_feature("hsa-miR-21-5p", rk) == [("mir-21-5p", "exact")]
    u["name_arm_added"] = match_feature("hsa-miR-21", rk) == [("mir-21-5p", "arm_added")]
    u["name_arm_ambiguous_major"] = match_feature("hsa-miR-132", rk) == [("mir-132-3p", "arm_ambiguous_major")]
    u["name_arm_dropped"] = match_feature("hsa-miR-320a-3p", rk) == [("mir-320a", "arm_dropped")]
    u["name_let7"] = match_feature("hsa-let-7a-5p", rk) == [("let-7a-5p", "exact")]
    u["name_combined_probe"] = [k for k, _ in match_feature("hsa-miR-21+hsa-let-7a", rk)] == ["mir-21-5p", "let-7a-5p"]
    x = rng.normal(size=1000)
    u["int_monotone"] = bool(np.all(np.diff(int_transform(x)[np.argsort(x)]) > 0))
    yb = rng.integers(0, 2, 300).astype(float)
    C = np.column_stack([np.ones(300), rng.normal(size=300)])
    Xb = rng.normal(size=(300, 2))
    import statsmodels.api as sm
    zs = score_test_binary(yb, C, Xb)
    zw = [sm.Logit(yb, np.column_stack([C, Xb[:, k]])).fit(disp=0).tvalues[-1] for k in range(2)]
    u["score_test_matches_wald"] = bool(np.allclose(zs, zw, atol=0.15))
    u.update({k: bool(v) for k, v in u.items()})
    log(f"self-test unit checks: {sum(u.values())}/{len(u)} passed")

    # ---- synthetic world generator using the real weight / score / test code
    def world(beta, conf=0.0, n=360, G=3000, M=150):
        r = np.random.default_rng(rng.integers(1 << 31))
        s = int_transform(r.normal(size=G))
        deg_p = r.pareto(1.5, G) + 1
        deg_p /= deg_p.sum()
        A = np.zeros((M, G))
        for i in range(M):
            k = int(np.clip(r.lognormal(3.0, 0.9), 3, 400))
            A[i, r.choice(G, k, replace=False, p=deg_p)] = 1
        w = compute_weights(A, s, "shrunk", 5.0)
        F = r.normal(size=(n, 3))
        Lf = r.normal(scale=0.5, size=(3, M))
        Z = F @ Lf + r.normal(size=(n, M))
        Z = (Z - Z.mean(0)) / Z.std(0)
        Strue = Z @ w
        Strue = (Strue - Strue.mean()) / Strue.std()
        glob_ = Z.mean(axis=1)
        glob_ = (glob_ - glob_.mean()) / glob_.std()
        age = r.normal(size=n)
        eta = -0.2 + beta * Strue + conf * glob_ + 0.3 * age
        y = (r.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        deg = (A > 0).sum(0)
        strata = pd.qcut(stats.rankdata(deg), 10, labels=False, duplicates="drop")
        return dict(A=A, s=s, w=w, Z=Z, y=y, C=np.column_stack([np.ones(n), age]), strata=strata)

    def analyse(wd, B):
        A, s, Z, y, C = wd["A"], wd["s"], wd["Z"], wd["y"], wd["C"]
        w = compute_weights(A, s, "shrunk", 5.0)
        S = Z @ w
        z = score_test_binary(y, C, S[:, None])[0]
        sc = s - s.mean()
        Pidx = strata_perm(wd["strata"], B, rng)
        zg = score_test_binary(y, C, Z @ compute_weights(A, sc[Pidx], "shrunk", 5.0, center=False))
        mi = np.where((A > 0).sum(1) >= MIN_TARGETS)[0]
        Wp = np.zeros((len(w), B))
        Wp[mi] = w[mi][rng.random((len(mi), B)).argsort(0)]
        zm = score_test_binary(y, C, Z @ Wp)
        return z, 2 * stats.norm.sf(abs(z)), emp_p(z, zg), emp_p(z, zm)

    W = res["worlds"]
    # positive control
    pos = [analyse(world(0.5), n_perm) for _ in range(20)]
    W["positive_beta0.5_power_logistic"] = float(np.mean([p[1] < 0.05 for p in pos]))
    W["positive_beta0.5_power_G"] = float(np.mean([p[2] < 0.05 for p in pos]))
    W["positive_beta0.5_power_M"] = float(np.mean([p[3] < 0.05 for p in pos]))
    # pure null
    nul = [analyse(world(0.0), 200) for _ in range(n_null)]
    pl = np.array([p[1] for p in nul])
    W["null_typeI_logistic"] = float(np.mean(pl < 0.05))
    W["null_typeI_G"] = float(np.mean([p[2] < 0.05 for p in nul]))
    W["null_typeI_M"] = float(np.mean([p[3] < 0.05 for p in nul]))
    # confounded null: outcome depends on global miRNA level, not on the weights
    cn = [analyse(world(0.0, conf=0.8), 200) for _ in range(60)]
    W["confounded_null_FPR_logistic"] = float(np.mean([p[1] < 0.05 for p in cn]))
    W["confounded_null_FPR_G"] = float(np.mean([p[2] < 0.05 for p in cn]))
    W["confounded_null_FPR_M"] = float(np.mean([p[3] < 0.05 for p in cn]))
    se = np.sqrt(0.05 * 0.95 / n_null)
    checks = {
        "unit_checks_all_pass": all(u.values()),
        "power_logistic>=0.8": W["positive_beta0.5_power_logistic"] >= 0.8,
        "power_G>=0.7": W["positive_beta0.5_power_G"] >= 0.7,
        "power_M>=0.7": W["positive_beta0.5_power_M"] >= 0.7,
        "typeI_logistic_calibrated": abs(W["null_typeI_logistic"] - 0.05) <= 3 * se + 0.01,
        "typeI_G_calibrated": W["null_typeI_G"] <= 0.05 + 3 * se + 0.01,
        "typeI_M_calibrated": W["null_typeI_M"] <= 0.05 + 3 * se + 0.01,
        "confounded_null_controlled_by_G_and_M_jointly": float(np.mean([(p[2] < 0.05) and (p[3] < 0.05) for p in cn])) <= 0.15,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    res["checks"] = checks
    res["passed"] = bool(all(checks.values()))
    res["interpretation"] = ("Positive worlds: the outcome depends on the true burden score. Null worlds: no relation. "
                             "Confounded worlds: the outcome depends on the global miRNA level only; the plain logistic "
                             "test is expected to be fooled sometimes, which is why criteria C2 and C3 require both "
                             "permutation nulls.")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    q = np.sort(pl)
    e = (np.arange(1, len(q) + 1) - 0.5) / len(q)
    ax[0].plot(-np.log10(e), -np.log10(q), ".", ms=3, color="#333")
    lim = max(-np.log10(e).max(), -np.log10(q).max())
    ax[0].plot([0, lim], [0, lim], color="#b2182b", lw=0.8)
    ax[0].set_xlabel("expected -log10 p")
    ax[0].set_ylabel("observed -log10 p")
    ax[0].set_title(f"null worlds (n={n_null}): logistic p")
    lab = ["logistic", "G-perm", "M-perm"]
    ax[1].bar(np.arange(3) - 0.2, [W["positive_beta0.5_power_logistic"], W["positive_beta0.5_power_G"], W["positive_beta0.5_power_M"]], 0.4, label="power (signal)")
    ax[1].bar(np.arange(3) + 0.2, [W["confounded_null_FPR_logistic"], W["confounded_null_FPR_G"], W["confounded_null_FPR_M"]], 0.4, label="false pos. (confounded null)")
    ax[1].axhline(0.05, color="#999", ls="--", lw=0.6)
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(lab)
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "selftest_calibration.png"))
    plt.close(fig)
    with open(os.path.join(out_dir, "selftest_report.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("self-test worlds: " + json.dumps(W))
    log(f"self-test {'PASSED' if res['passed'] else 'FAILED'}: " + json.dumps(checks))
    return res


# --------------------------------------------------------------------------------------------------
# packaging
# --------------------------------------------------------------------------------------------------
def package(results_dir, zip_path, extra_files, log):
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(results_dir):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join("miRBurden_results", os.path.relpath(p, results_dir)))
                n += 1
        for p, arc in extra_files:
            if p and os.path.exists(p):
                if os.path.isdir(p):
                    for root, _, files in os.walk(p):
                        for f in files:
                            fp = os.path.join(root, f)
                            z.write(fp, os.path.join("miRBurden_results", arc, os.path.relpath(fp, p)))
                            n += 1
                else:
                    z.write(p, os.path.join("miRBurden_results", arc))
                    n += 1
    log(f"archive: {zip_path} ({n} files, {os.path.getsize(zip_path) / 1e6:.1f} MB)")


# --------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    a.add_argument("--n-null", type=int, default=200)
    a.add_argument("--n-perm", type=int, default=500)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    c = sub.add_parser("package")
    c.add_argument("--results", required=True)
    c.add_argument("--zip", required=True)
    c.add_argument("--extra", nargs="*", default=[], help="path=arcname")
    args = ap.parse_args()
    if args.cmd == "selftest":
        log = Log(os.path.join(args.out, "selftest.log"))
        r = selftest(args.out, log, args.n_null, args.n_perm)
        return 0 if r["passed"] else 2
    if args.cmd == "package":
        log = Log()
        package(args.results, args.zip, [tuple(e.split("=", 1)) for e in args.extra], log)
        return 0
    cfg = json.load(open(args.config))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    os.makedirs(cfg["private_dir"], exist_ok=True)
    log = Log(os.path.join(cfg["out_dir"], "analysis.log"))
    plan = dict(PLAN, n_perm=int(cfg.get("n_perm", PLAN["n_perm"])),
                frozen_at=_dt.datetime.now().isoformat(timespec="seconds"))
    with open(os.path.join(cfg["out_dir"], "analysis_plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    log(f"miRBurden {VERSION} | python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}")
    log("analysis plan frozen before outcomes are read: analysis_plan.json")
    return Analysis(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
