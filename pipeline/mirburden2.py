#!/usr/bin/env python
"""
miRBurden phase 2: the multiverse of miRNA burden scores, tested every way we can.

Everything phase 1 did, for EVERY combination of
  target source   miRTarBase v9 / v10 / v11 / the phase-1 file (strong, all functional), evidence tiers of the newest
                  miRTarBase (reporter, western, qPCR, CLIP, expression-only), TarBase v9 (low-yield, high-yield,
                  neural context, all), miRTarBase x TarBase consensus, TargetScan 8
  gene vector     every CRISPRbrain screen found, composite, hit calls, day series, mechanism vectors
                  (oxidative-specific, lysosomal-specific, lysosomal x oxidative, time slope), DepMap, BioGRID ORCS,
                  gnomAD LOEUF, neuron-specific residuals (vs LOEUF, DepMap, iPSC survival if present)
  formula         F0 linear z (phase 1) | F1 seed-family collapsed | F2 shared target credit |
                  F3 linear abundance | F4 saturating occupancy | F5 cooperative (convex)
Then:
  * all outcomes (AD, MCI, stage, pathological AD, Braak, CERAD, MMSE, cognitive resilience, cell proportions)
  * G-permutation for every combination, M-permutation for the top combinations, 10,000 for the reference
  * Westfall-Young max-T over the whole grid (selection-aware p-values)
  * nested cross-validation of "pick the best combination" (honest performance of the search itself)
  * formula calibration on mRNA (does the formula predict lower target mRNA? AD label not used)
  * evidence-tier and database-version trends; cell-type / generic-essentiality head-to-head
  * mechanism decomposition (basal vs oxidative vs lysosomal vs time)
  * clinical integration (APOE / sex interaction, resilience, mediation through neuron loss, combined CV AUC)
  * ROSMAP small RNA-seq (Synapse syn51247298) as a second platform, if downloadable
  * GEO replication: GSE354056 (temporal cortex + paired serum), GSE309036, GSE48552, with meta-analysis
All parameters are frozen in analysis_plan_phase2.json before any outcome is read.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import io
import json
import os
import re
import sys
import tarfile
import time
import traceback
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "2.0.0"

PLAN2 = {
    "version": VERSION,
    "reference_primary": "F0 x composite x miRTarBase strong (the phase-1 file), identical to phase 1",
    "grid": "all target sources x all gene vectors x formulas F0-F5 that could be built from the files present",
    "selection_rule": "highest score-test z for AD vs CTRL in the pre-specified direction (+); used in nested CV and "
                      "for the replicated 'selected' score",
    "multiplicity": "Westfall-Young single-step max-T over the whole grid (outcome labels permuted within sex x "
                    "age-tertile strata)",
    "formula_calibration": "mean partial correlation between predicted miRNA pressure and target mRNA "
                           "(covariates, diagnosis and neuronal content removed) vs a gene-shuffled null; "
                           "AD label not used",
    "n_perm_reference": 10000, "n_perm_grid": 1000, "n_perm_M_top": 500, "top_for_M": 30,
    "n_perm_maxT": 1000, "nested_cv": {"folds": 5, "repeats": 10},
    "k0": 5, "min_targets": 3, "seed": 20261215,
    "evidence_tier_order": ["reporter", "western", "qpcr", "clip", "expression"],
}

FORMULAS = ["F0_linear_z", "F1_family", "F2_shared_credit", "F3_linear_abundance", "F4_saturating", "F5_cooperative"]
NEURAL_RX = re.compile(r"neur|brain|cortex|cortical|hippocamp|cerebell|SH-?SY5Y|SK-?N-|neural|NPC|ipsc.*neur|"
                       r"astro|microgl|dopamin|motor neuron", re.I)
LOW_YIELD_RX = re.compile(r"reporter|luciferase|western|qpcr|qrt-?pcr|rt-?pcr|northern|elisa|immuno|in situ", re.I)
HIGH_YIELD_RX = re.compile(r"clip|clash|chimer|ago|hits|par-?clip|eclip|iclip", re.I)
TIER_RX = {"reporter": re.compile(r"reporter|luciferase", re.I),
           "western": re.compile(r"western|immunoblot", re.I),
           "qpcr": re.compile(r"qpcr|qrt-?pcr|rt-?pcr|northern", re.I),
           "clip": re.compile(r"clip|clash|chimer|par-?clip|degradome", re.I),
           "expression": re.compile(r"microarray|sequencing|seq\b|rna-?seq|ngs|proteom|psilac|mass spec|"
                                    r"expression profil", re.I)}


# --------------------------------------------------------------------------------------------------
# readers for the new resources
# --------------------------------------------------------------------------------------------------
def open_any(path):
    if path.lower().endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def sniff_header(path):
    with open_any(path) as fh:
        head = fh.read(65536).decode("utf-8", "replace")
    first = head.splitlines()[0] if head else ""
    sep = "\t" if first.count("\t") >= first.count(",") else ","
    cols = [c.strip().strip('"').replace("﻿", "") for c in first.split(sep)]
    return sep, cols


def explode_mirna_names(names):
    """'hsa-miR-1237-5p/4488/4697-5p' -> each part, prefixed; '.1' isoform suffixes dropped by mkey."""
    out = []
    for n in names:
        out.append(mb.split_feature(n))
    return out


def tidy_pairs(mir, gene, extra=None):
    d = pd.DataFrame({"mirna_raw": mir, "gene": gene.astype(str).str.strip().str.upper()})
    if extra is not None:
        for k, v in extra.items():
            d[k] = v
    d = d[(d.gene != "") & (d.gene != "NAN") & d.mirna_raw.notna()]
    uniq = pd.unique(d.mirna_raw.astype(str))
    lut = dict(zip(uniq, explode_mirna_names(uniq)))
    d["mkey"] = d.mirna_raw.astype(str).map(lut)
    d = d.explode("mkey")
    d = d[d.mkey.notna() & (d.mkey != "")]
    return d.drop(columns="mirna_raw")


def load_mirtarbase_tiers(path, log):
    """-> DataFrame mkey, gene, strong, + one bool column per evidence tier."""
    sep, cols = sniff_header(path)
    cm = mb.find_col(cols, exact=("miRNA", "mirna_name", "mature_mirna"), contains_all=("mirna",),
                     exclude=("species", "id", "family", "accession"))
    cg = mb.find_col(cols, exact=("Target Gene", "target_gene", "target", "gene", "target_symbol", "gene_symbol"),
                     contains_all=("target", "gene"), exclude=("entrez", "species", "id"))
    csm = mb.find_col(cols, contains_all=("species", "mirna"))
    cst = mb.find_col(cols, contains_all=("species", "target"))
    csup = mb.find_col(cols, contains_all=("support",))
    cexp = mb.find_col(cols, contains_all=("experiment",)) or mb.find_col(cols, contains_all=("method",), exclude=("id",))
    if cm is None or cg is None:
        raise ValueError(f"{path}: miRNA / target columns not recognised in {cols[:15]}")
    use = [c for c in (cm, cg, csm, cst, csup, cexp) if c]
    log(f"  reading {os.path.basename(path)} columns {use}")
    df = pd.read_csv(path, sep=sep, usecols=use, dtype=str, low_memory=False, encoding_errors="replace")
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
    strong = exp.str.contains(mb.STRONG_EXP, na=False)
    if csup:
        strong |= sup.str.contains("functional mti", case=False, na=False) & ~sup.str.contains("weak", case=False, na=False)
    extra = {"strong": strong.values}
    for t, rx in TIER_RX.items():
        extra[t] = exp.str.contains(rx, na=False).values
    d = tidy_pairs(df[cm].values, df[cg], extra)
    agg = {c: "max" for c in ["strong"] + list(TIER_RX)}
    d = d.groupby(["mkey", "gene"], as_index=False).agg(agg)
    log(f"  {d.mkey.nunique()} miRNAs, {len(d)} pairs; strong {int(d.strong.sum())}; tiers "
        + ", ".join(f"{t} {int(d[t].sum())}" for t in TIER_RX))
    return d


def load_tarbase(path, ens2sym, log):
    """-> DataFrame mkey, gene, low, high, neural."""
    sep, cols = sniff_header(path)
    cm = mb.find_col(cols, exact=("mirna_name", "miRNA", "mirna"), contains_all=("mirna", "name"))
    cg = mb.find_col(cols, exact=("gene_name", "gene_symbol", "geneName", "gene"), contains_all=("gene", "name"))
    cgid = mb.find_col(cols, exact=("gene_id", "ensembl_gene_id", "geneId"))
    csp = mb.find_col(cols, exact=("species",), contains_all=("species",))
    cmeth = mb.find_col(cols, exact=("experimental_method", "method"), contains_all=("method",))
    ctx = [c for c in cols if re.search(r"tissue|cell_type|cell_line|celltype|cellline|cell type|cell line", c, re.I)]
    cconf = mb.find_col(cols, exact=("confidence",))
    if cm is None or (cg is None and cgid is None):
        raise ValueError(f"{path}: TarBase columns not recognised: {cols[:25]}")
    use = [c for c in dict.fromkeys([cm, cg, cgid, csp, cmeth, cconf] + ctx) if c]
    log(f"  reading {os.path.basename(path)} columns {use}")
    chunks = []
    for ch in pd.read_csv(path, sep=sep, usecols=use, dtype=str, chunksize=2_000_000, low_memory=False,
                          encoding_errors="replace"):
        if csp:
            ch = ch[ch[csp].astype(str).str.contains("sapiens|hsa|human|9606", case=False, na=False)]
        else:
            ch = ch[ch[cm].astype(str).str.lower().str.startswith("hsa")]
        if cconf:
            cf = pd.to_numeric(ch[cconf], errors="coerce")
            ch = ch[~(cf < 0.5).fillna(False)] if cf.notna().any() and cf.max() <= 1.0 else ch
        gene = ch[cg] if cg else pd.Series(np.nan, index=ch.index)
        if cgid is not None and ens2sym:
            gid = ch[cgid].astype(str).str.replace(r"\.\d+$", "", regex=True).map(ens2sym)
            gene = gene.where(gene.notna() & (gene.astype(str) != ""), gid)
        meth = ch[cmeth].astype(str) if cmeth else pd.Series("", index=ch.index)
        context = pd.Series("", index=ch.index)
        for cc in ctx:
            context = context + " " + ch[cc].fillna("").astype(str)
        extra = {"low": meth.str.contains(LOW_YIELD_RX, na=False).values,
                 "high": meth.str.contains(HIGH_YIELD_RX, na=False).values,
                 "neural": context.str.contains(NEURAL_RX, na=False).values}
        chunks.append(tidy_pairs(ch[cm].values, gene.fillna(""), extra))
    d = pd.concat(chunks, ignore_index=True)
    d = d.groupby(["mkey", "gene"], as_index=False).agg({"low": "max", "high": "max", "neural": "max"})
    log(f"  TarBase: {d.mkey.nunique()} miRNAs, {len(d)} pairs; low-yield {int(d.low.sum())}, "
        f"high-yield {int(d.high.sum())}, neural context {int(d.neural.sum())}")
    return d


def load_depmap(path, log):
    head = pd.read_csv(path, nrows=2)
    genecols = [c for c in head.columns if re.match(r"^\S+ \(\d+\)$", str(c))]
    if not genecols:
        raise ValueError("DepMap: no 'SYMBOL (Entrez)' columns")
    df = pd.read_csv(path, usecols=genecols, dtype=np.float32)
    m = df.mean(axis=0, skipna=True)
    m.index = [re.sub(r" \(\d+\)$", "", c).upper() for c in m.index]
    m = m.groupby(level=0).mean()
    log(f"DepMap CRISPRGeneEffect: {df.shape[0]} cell lines x {len(m)} genes")
    return pd.Series(mb.int_transform(-m.values), index=m.index)


def load_orcs(path, log):
    """Stream a BioGRID ORCS archive. Returns dict of gene vectors (hit fraction across screens)."""
    tot, hit = {}, {}
    ntot, nhit = {}, {}
    meta = None
    n_screens = 0
    neural_ids = set()
    with tarfile.open(path, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        for m in members:
            if re.search(r"index", m.name, re.I):
                f = tf.extractfile(m)
                txt = f.read().decode("utf-8", "replace")
                lines = [ln for ln in txt.splitlines() if ln.strip()]
                if lines and lines[0].startswith("#"):
                    lines[0] = lines[0][1:]
                meta = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str)
        if meta is not None:
            idc = mb.find_col(meta.columns, exact=("SCREEN_ID",))
            txtcols = [c for c in meta.columns if re.search(r"cell|phenotype|notes|condition|type|line", c, re.I)]
            if idc:
                blob = pd.Series("", index=meta.index)
                for cc in txtcols:
                    blob = blob + " " + meta[cc].fillna("").astype(str)
                neural_ids = set(meta.loc[blob.str.contains(NEURAL_RX, na=False), idc].astype(str))
            log(f"ORCS index: {len(meta)} screens described; {len(neural_ids)} neural-lineage")
        for m in members:
            if re.search(r"index", m.name, re.I) or not re.search(r"\.(txt|tab|tsv)$", m.name, re.I):
                continue
            f = tf.extractfile(m)
            raw = f.read().decode("utf-8", "replace")
            lines = raw.splitlines()
            if not lines:
                continue
            if lines[0].startswith("#"):
                lines[0] = lines[0][1:]
            try:
                d = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str,
                                usecols=lambda c: c.upper() in ("SCREEN_ID", "OFFICIAL_SYMBOL", "HIT"))
            except Exception:  # noqa: BLE001
                continue
            if "OFFICIAL_SYMBOL" not in [c.upper() for c in d.columns]:
                continue
            d.columns = [c.upper() for c in d.columns]
            if "HIT" not in d:
                continue
            n_screens += d.SCREEN_ID.nunique() if "SCREEN_ID" in d else 1
            d["is_hit"] = d.HIT.astype(str).str.upper().eq("YES")
            g = d.groupby(d.OFFICIAL_SYMBOL.str.upper()).is_hit.agg(["size", "sum"])
            for gene, (sz, sm) in g.iterrows():
                tot[gene] = tot.get(gene, 0) + 1
                hit[gene] = hit.get(gene, 0) + int(sm > 0)
            if "SCREEN_ID" in d and neural_ids:
                dn = d[d.SCREEN_ID.astype(str).isin(neural_ids)]
                if len(dn):
                    gn = dn.groupby(dn.OFFICIAL_SYMBOL.str.upper()).is_hit.agg(["sum"])
                    for gene, (sm,) in gn.iterrows():
                        ntot[gene] = ntot.get(gene, 0) + 1
                        nhit[gene] = nhit.get(gene, 0) + int(sm > 0)
    out = {}
    if tot:
        s = pd.Series({g: hit[g] / tot[g] for g in tot if tot[g] >= 5})
        out["orcs_generic"] = pd.Series(mb.int_transform(s.values), index=s.index)
    if ntot:
        s = pd.Series({g: nhit[g] / ntot[g] for g in ntot if ntot[g] >= 2})
        if len(s) > 1000:
            out["orcs_neural"] = pd.Series(mb.int_transform(s.values), index=s.index)
    log(f"ORCS: {n_screens} screens read; vectors {[(k, len(v)) for k, v in out.items()]}")
    return out


def screen_label(path):
    b = os.path.basename(path)
    return re.sub(r"\.csv(\.gz)?$", "", b, flags=re.I)


def load_screens_any(files, log, key=screen_label):
    """CRISPRbrain gene-level tables from the website or the API (column names differ between them)."""
    out = {}
    for f in files:
        k = key(f)
        if k in out:
            continue
        try:
            d = pd.read_csv(f, dtype=str, low_memory=False)
        except Exception as e:  # noqa: BLE001
            log(f"screen {f}: unreadable ({e})")
            continue
        cg = mb.find_col(d.columns, exact=("Gene", "Gene Symbol", "gene", "symbol"), contains_all=("gene",),
                         exclude=("score", "id", "class"))
        cs = mb.find_col(d.columns, exact=("Gene Score", "GeneScore", "gene_score"))
        cp = mb.find_col(d.columns, exact=("Phenotype", "phenotype", "epsilon", "Phenotype Score"))
        cpv = mb.find_col(d.columns, exact=("P Value", "PValue", "p", "pvalue", "p_value"))
        ch = mb.find_col(d.columns, exact=("Hit Class", "HitClass", "hit_class", "Hit"), contains_all=("hit",))
        if cg is None or (cs is None and (cp is None or cpv is None)):
            log(f"screen {os.path.basename(f)}: columns not recognised {list(d.columns)[:10]}")
            continue
        g = d[cg].map(mb.parse_gene_cell)
        ph = pd.to_numeric(d[cp], errors="coerce") if cp else np.nan
        pv = pd.to_numeric(d[cpv], errors="coerce") if cpv else np.nan
        sc = pd.to_numeric(d[cs], errors="coerce") if cs else ph * -np.log10(pv.clip(lower=1e-300))
        hit = d[ch].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True) if ch else pd.Series("", index=d.index)
        t = pd.DataFrame({"gene": g, "score": sc, "phenotype": ph, "p": pv, "hit": hit})
        t = t[np.isfinite(t.score) & (t.gene != "")]
        if len(t) < 500:
            log(f"screen {os.path.basename(f)}: only {len(t)} genes; not used")
            continue
        t = t.assign(a=t.score.abs()).sort_values("a", ascending=False).drop_duplicates("gene").drop(columns="a")
        out[k] = t.set_index("gene")
        log(f"screen '{k}': {len(t)} genes")
    return out


def load_family_map(path, log):
    """TargetScan miR_Family_Info -> {mkey: family}."""
    if not path or not os.path.exists(path):
        return {}
    F = mb._read_zip_table(path)
    ff = mb.find_col(F.columns, exact=("miR family",))
    fs = mb.find_col(F.columns, exact=("Species ID",))
    fm = mb.find_col(F.columns, exact=("MiRBase ID",))
    F = F[F[fs].astype(str) == "9606"]
    fam = {mb.mkey(m): str(f) for f, m in zip(F[ff], F[fm])}
    log(f"seed families: {len(set(fam.values()))} families for {len(fam)} human miRNAs")
    return fam


# --------------------------------------------------------------------------------------------------
# gene vectors (phase 1 + mechanism + generic)
# --------------------------------------------------------------------------------------------------
def extra_vectors(screens, vec, log):
    ints = {k: pd.Series(mb.int_transform(-v.score.values), index=v.index) for k, v in screens.items()}

    def diff(a, b, name):
        ka = next((k for k in ints if re.fullmatch(a, k, re.I)), None)
        kb = next((k for k in ints if re.fullmatch(b, k, re.I)), None)
        if ka and kb:
            j = ints[ka].index.intersection(ints[kb].index)
            vec[name] = pd.Series(mb.int_transform((ints[ka][j] - ints[kb][j]).values), index=j)
            log(f"  mechanism vector {name} = {ka} minus {kb} ({len(j)} genes)")

    diff(r"PSAP KO", r"Survival", "lysosomal_specific")
    diff(r"PSAP KO-No Antioxidants", r"Survival", "lysosomal_oxidative")
    diff(r"PSAP KO-No Antioxidants", r"PSAP KO", "oxidative_in_lysosomal_failure")
    days = sorted([k for k in ints if re.fullmatch(r"Day-\d+", k)], key=lambda k: int(k.split("-")[1]))
    if len(days) >= 3:
        D = pd.concat({k: ints[k] for k in days}, axis=1).dropna()
        t = np.array([int(k.split("-")[1]) for k in days], float)
        t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
        slope = D.values @ t
        vec["time_slope"] = pd.Series(mb.int_transform(slope), index=D.index)
        log(f"  mechanism vector time_slope over {days} ({len(D)} genes)")
    return vec


def residual_vector(vec, base, other, name):
    if base in vec and other in vec:
        j = vec[base].index.intersection(vec[other].index)
        if len(j) > 1000:
            x, y = vec[other][j].values, vec[base][j].values
            r = y - np.polyval(np.polyfit(x, y, 1), x)
            vec[name] = pd.Series(mb.int_transform(r), index=j)


# --------------------------------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.out = cfg["out_dir2"]
        self.T = os.path.join(self.out, "tables")
        self.F = os.path.join(self.out, "figures")
        os.makedirs(self.T, exist_ok=True)
        os.makedirs(self.F, exist_ok=True)
        self.rng = np.random.default_rng(PLAN2["seed"])
        self.k0 = PLAN2["k0"]
        self.B_ref = int(cfg.get("n_perm_reference", PLAN2["n_perm_reference"]))
        self.B_grid = int(cfg.get("n_perm_grid", PLAN2["n_perm_grid"]))
        self.B_M = int(cfg.get("n_perm_M_top", PLAN2["n_perm_M_top"]))
        self.B_maxT = int(cfg.get("n_perm_maxT", PLAN2["n_perm_maxT"]))
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}

    def tsv(self, df, name):
        mb.write_tsv(df, os.path.join(self.T, name))

    # ------------------------------------------------------------------ inputs
    def load(self):
        c, log = self.cfg, self.log
        raw, scale = mb.load_mirna_matrix(c["mirna_matrix"], log)
        self.raw = raw
        self.Z, self.abund = mb.prepare_expression(raw, log)
        self.X = raw.reindex(columns=self.Z.columns)
        self.X = self.X.fillna(self.X.median())
        self.P, info = mb.load_phenotypes(list(self.Z.index), c.get("mirna_meta"), c.get("clinical"), log)
        self.props = mb.load_snrna_props(c.get("snrna_props"), self.P, log)
        self.covs = [k for k in ("age_death", "female", "pmi", "batch") if k in self.P]
        ctrl = (self.P.dx == "CTRL").values
        self.ctrl = ctrl if ctrl.sum() >= 20 else np.ones(len(self.P), bool)
        # screens: phase-1 files + any CRISPRbrain-format csv in data/screens
        files, seen = [], set()
        for f in list(c["crispr_files"]) + sorted(c.get("extra_screen_files", [])):
            if screen_label(f) not in seen:
                seen.add(screen_label(f))
                files.append(f)
        neuron_files = [f for f in files if re.match(r"glutamatergic neuron-.*survival-crispri$", screen_label(f), re.I)]
        other_files = [f for f in files if f not in neuron_files]
        self.screens = load_screens_any(neuron_files, log, key=mb.screen_name)
        self.loeuf = mb.load_loeuf(c.get("gnomad"), log)
        vec = mb.gene_vectors(self.screens, self.loeuf, log)
        vec = extra_vectors(self.screens, vec, log)
        self.extra_vecs = set()
        if other_files:
            others = load_screens_any(other_files, log)
            for lab, v in others.items():
                vec[f"screen:{lab}"] = pd.Series(mb.int_transform(-v.score.values), index=v.index)
                self.extra_vecs.add(f"screen:{lab}")
            ips = next((k for k in vec if re.search(r"^screen:ipsc", k, re.I)), None)
            if ips:
                residual_vector(vec, "composite", ips, "neuron_specific_vs_iPSC")
        if c.get("depmap") and os.path.exists(c["depmap"]):
            try:
                vec["depmap"] = load_depmap(c["depmap"], log)
                residual_vector(vec, "composite", "depmap", "neuron_specific_vs_DepMap")
            except Exception as e:  # noqa: BLE001
                log(f"DepMap not used: {e}")
        if c.get("orcs") and os.path.exists(c["orcs"]):
            try:
                vec.update(load_orcs(c["orcs"], log))
                residual_vector(vec, "composite", "orcs_generic", "neuron_specific_vs_ORCS")
            except Exception as e:  # noqa: BLE001
                log(f"ORCS not used: {e}\n{traceback.format_exc()}")
        self.vec = vec
        self.tsv(pd.DataFrame([(k, len(v)) for k, v in vec.items()], columns=["gene_vector", "n_genes"]),
                 "S10_gene_vectors.tsv")
        log("gene vectors: " + ", ".join(vec))
        # target sources
        ens2sym = {}
        if c.get("gene_annot") and os.path.exists(c["gene_annot"]):
            ga = pd.read_csv(c["gene_annot"], sep="\t", dtype=str)
            ce = mb.find_col(ga.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
            cs = mb.find_col(ga.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
            if ce and cs:
                ens2sym = dict(zip(ga[ce].str.replace(r"\.\d+$", "", regex=True), ga[cs].str.upper()))
        src = {}
        mtb = {}
        for p in c.get("mirtarbase_files", []):
            lab = c["mirtarbase_labels"][p]
            try:
                log(f"miRTarBase {lab}:")
                mtb[lab] = load_mirtarbase_tiers(p, log)
            except Exception as e:  # noqa: BLE001
                log(f"  {lab} not used: {e}")
        for lab, d in mtb.items():
            src[f"mtb_{lab}_strong"] = d[d.strong][["mkey", "gene"]]
            src[f"mtb_{lab}_all"] = d[["mkey", "gene"]]
        if mtb:
            newest = max(mtb, key=lambda k: (len(mtb[k]), k))
            self.newest_mtb = newest
            for t in TIER_RX:
                sub = mtb[newest][mtb[newest][t]][["mkey", "gene"]]
                if len(sub) > 500:
                    src[f"tier_{t}_{newest}"] = sub
        tb = None
        if c.get("tarbase") and os.path.exists(c["tarbase"]):
            try:
                log("TarBase v9:")
                tb = load_tarbase(c["tarbase"], ens2sym, log)
                src["tarbase_all"] = tb[["mkey", "gene"]]
                for k in ("low", "high", "neural"):
                    sub = tb[tb[k]][["mkey", "gene"]]
                    if len(sub) > 500:
                        src[f"tarbase_{k}"] = sub
            except Exception as e:  # noqa: BLE001
                log(f"TarBase not used: {e}\n{traceback.format_exc()}")
        if mtb and tb is not None:
            a = mtb[self.newest_mtb][["mkey", "gene"]]
            src["consensus_mtb_tarbase"] = a.merge(tb[["mkey", "gene"]], on=["mkey", "gene"])
        ts = mb.load_targetscan(c.get("targetscan_summary"), c.get("targetscan_family"), log)
        if ts is not None:
            src["targetscan"] = ts
        self.src = {k: v for k, v in src.items() if len(v) > 0}
        self.ref_src = c["reference_source"]
        if self.ref_src not in self.src:
            raise RuntimeError(f"reference source {self.ref_src} not built; sources: {list(self.src)}")
        self.tsv(pd.DataFrame([(k, v.mkey.nunique(), len(v)) for k, v in self.src.items()],
                              columns=["target_source", "n_mirna", "n_pairs"]), "S11_target_sources.tsv")
        self.family = load_family_map(c.get("targetscan_family"), log)
        self.summary.update(n_individuals=int(self.Z.shape[0]), n_mirna=int(self.Z.shape[1]),
                            target_sources=list(self.src), gene_vectors=list(self.vec))

    # ------------------------------------------------------------------ per-source structures
    def build_sources(self):
        log = self.log
        feats = list(self.Z.columns)
        allg = set().union(*[set(v.index) for v in self.vec.values()])
        self.tm, self.Afull, self.Gfull = {}, {}, {}
        rows = []
        for k, t in self.src.items():
            wcol = "a" if "a" in t.columns else None
            tm = mb.TargetMap(feats, t, wcol, log, k)
            genes = pd.Index(sorted(set(t.gene) & allg))
            A = tm.matrix(genes)
            self.tm[k], self.Afull[k], self.Gfull[k] = tm, A, genes
            rep = tm.report
            rows.append(dict(source=k, n_matched=int((rep.matched != "").sum()),
                             n_ambiguous=int(rep.rule.str.contains("ambiguous").sum()),
                             n_with_3_targets=int(((A > 0).sum(1) >= mb.MIN_TARGETS).sum()), n_genes=len(genes)))
        self.tsv(pd.DataFrame(rows), "S12_name_matching_by_source.tsv")
        self.tm[self.ref_src].report.to_csv(os.path.join(self.T, "S01_name_matching_reference.tsv"), sep="\t", index=False)
        # expression transforms used by formulas
        Xv = self.X.values
        L = np.power(2.0, Xv - Xv.mean())
        self.Pabund = L / L.mean()
        # seed families
        self.famlab = family_labels(feats, self.family)
        log(f"seed-family collapse: {len(feats)} features -> {len(set(self.famlab))} families")

    def M_for(self, sk, vk, formula, A_override=None):
        """n x G matrix M and centred s such that score = M @ s."""
        A0 = self.Afull[sk] if A_override is None else A_override
        return build_M(self.Z.values, self.Pabund, self.famlab, A0, self.Gfull[sk], self.vec[vk], formula, self.k0,
                       self.tm[sk].degree_full)

    def std(self, s):
        return (s - s[self.ctrl].mean()) / (s[self.ctrl].std() or 1)

    # ------------------------------------------------------------------ outcomes
    def outcomes(self):
        P = self.P
        O = mb.build_outcomes(P, self.props, self.covs)
        if {"mmse_lv", "braak", "cerad_path"} <= set(P.columns):
            v = P.mmse_lv.values.astype(float)
            m = np.isfinite(v) & np.isfinite(P.braak.values) & np.isfinite(P.cerad_path.values)
            if m.sum() > 60:
                C, names = mb.design_matrix(P.loc[m], self.covs + ["braak", "cerad_path"])
                O.append(dict(name="resilience_mmse_given_pathology", kind="continuous", mask=m, y=v, C=C, Cnames=names,
                              label="MMSE adjusted for Braak and CERAD (cognitive resilience)"))
            dx = P.dx.astype(str)
            yb = np.where(dx.isin(["AD", "AD_mixed"]), 1.0, np.where(dx == "CTRL", 0.0, np.nan))
            m2 = np.isfinite(yb) & np.isfinite(P.braak.values) & np.isfinite(P.cerad_path.values)
            if m2.sum() > 60:
                C, names = mb.design_matrix(P.loc[m2], self.covs + ["braak", "cerad_path"])
                O.append(dict(name="resilience_dementia_given_pathology", kind="binary", mask=m2, y=yb, C=C, Cnames=names,
                              label="dementia vs NCI adjusted for Braak and CERAD"))
        self.O = O
        self.On = {o["name"]: o for o in O}
        self.prim = self.On["AD_vs_CTRL"]
        self.log("outcomes: " + ", ".join(f"{o['name']} (n={int(o['mask'].sum())})" for o in O))

    # ------------------------------------------------------------------ the grid
    def grid(self):
        log = self.log
        combos, scores = [], []
        self.Mcache = {}
        t0 = time.time()
        for sk in self.src:
            for vk in self.vec:
                for fm in FORMULAS:
                    if vk in getattr(self, "extra_vecs", set()) and fm != "F0_linear_z":
                        continue
                    r = self.M_for(sk, vk, fm)
                    if r is None:
                        continue
                    M, sc, strata = r
                    s = self.std(M @ sc)
                    if not np.isfinite(s).all() or np.std(s) == 0:
                        continue
                    combos.append(dict(combo=f"{sk}|{vk}|{fm}", source=sk, vector=vk, formula=fm,
                                       n_genes=len(sc)))
                    scores.append(s)
        self.C = pd.DataFrame(combos)
        self.S = np.column_stack(scores)
        log(f"grid: {len(self.C)} combinations built in {time.time() - t0:.0f}s "
            f"({self.C.source.nunique()} sources x {self.C.vector.nunique()} vectors x {self.C.formula.nunique()} formulas)")
        ref = f"{self.ref_src}|composite|F0_linear_z"
        if ref not in set(self.C.combo):
            raise RuntimeError(f"reference combination {ref} could not be built")
        self.ref_idx = int(np.where(self.C.combo == ref)[0][0])
        for o in self.O:
            self.C[f"z_{o['name']}"] = mb.test_outcome(o, self.S)
        # OR per SD for AD vs CTRL (all combos)
        m = self.prim["mask"]
        eff = [mb.fit_effect("binary", self.prim["y"][m], self.prim["C"], self.S[m, k]) for k in range(self.S.shape[1])]
        self.C["OR_AD"] = [e["effect"] for e in eff]
        self.C["OR_lo"] = [e["lo"] for e in eff]
        self.C["OR_hi"] = [e["hi"] for e in eff]
        self.C["p_AD"] = [e["p"] for e in eff]
        self.C["corr_with_reference"] = [np.corrcoef(self.S[:, k], self.S[:, self.ref_idx])[0, 1] for k in range(len(self.C))]

    def grid_perm(self):
        """G-permutation for every combination (AD vs CTRL), more permutations for the reference."""
        log = self.log
        o = self.prim
        n = len(self.C)
        pG, nullmean, nullsd = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        t0 = time.time()
        last_key, cache = None, None
        for k, row in self.C.iterrows():
            M, sc, strata = self.M_for(row.source, row.vector, row.formula)
            key = (row.source, row.vector)
            if key != last_key:
                cache = mb.strata_perm(strata, self.B_grid, self.rng)
                last_key = key
            zs = []
            for b0 in range(0, self.B_grid, 500):
                zs.append(mb.test_outcome(o, M @ sc[cache[:, b0:b0 + 500]]))
            if k == self.ref_idx and self.B_ref > self.B_grid:
                for b0 in range(self.B_grid, self.B_ref, 500):
                    Pi = mb.strata_perm(strata, min(500, self.B_ref - b0), self.rng)
                    zs.append(mb.test_outcome(o, M @ sc[Pi]))
            z = np.concatenate(zs)
            zobs = self.C.loc[k, "z_AD_vs_CTRL"]
            pG[k] = mb.emp_p(zobs, z)
            nullmean[k], nullsd[k] = np.nanmean(z), np.nanstd(z)
            if k == self.ref_idx:
                self.ref_nullG = z
            if k and k % 500 == 0:
                log(f"  G-permutation: {k}/{n} combinations ({time.time() - t0:.0f}s)")
        self.C["p_G"] = pG
        self.C["nullG_mean"] = nullmean
        self.C["nullG_sd"] = nullsd
        self.C["z_vs_nullG"] = (self.C.z_AD_vs_CTRL - nullmean) / nullsd
        log(f"G-permutation over the grid in {time.time() - t0:.0f}s")

    def m_perm(self, idx_list, B):
        """Permute miRNA labels of target rows (within abundance terciles) for selected combinations."""
        o = self.prim
        res = {}
        ab = self.abund.values
        for k in idx_list:
            row = self.C.loc[k]
            sk, vk, fm = row.source, row.vector, row.formula
            A0, G0 = self.Afull[sk], self.Gfull[sk]
            v = self.vec[vk]
            mask = G0.isin(v.index)
            A = A0[:, mask]
            valid = (A > 0).sum(1) >= mb.MIN_TARGETS
            vi = np.where(valid)[0]
            terc = pd.qcut(stats.rankdata(ab[vi]), 3, labels=False)
            zs = []
            for b in range(B):
                perm = np.arange(A0.shape[0])
                pi = mb.strata_perm(terc, 1, self.rng)[:, 0]
                perm[vi] = vi[pi]
                rr = self.M_for(sk, vk, fm, A_override=A0[perm])
                if rr is None:
                    continue
                M, sc, _ = rr
                zs.append(mb.test_outcome(o, (M @ sc)[:, None])[0])
            z = np.array(zs)
            res[k] = (mb.emp_p(row.z_AD_vs_CTRL, z), np.nanmean(z), np.nanstd(z), len(z))
        return res

    def max_t(self):
        """Westfall-Young single-step max-T over the whole grid; outcome permuted within sex x age strata."""
        o = self.prim
        m = o["mask"]
        y = o["y"][m]
        X = self.S[m]
        Pm = self.P.loc[m]
        sex = Pm.female.fillna(-1).values if "female" in Pm else np.zeros(m.sum())
        age = Pm.age_death.values if "age_death" in Pm else np.zeros(m.sum())
        at = pd.qcut(pd.Series(age).rank(method="first"), 3, labels=False).values if np.isfinite(age).all() else np.zeros(len(age))
        strata = (sex * 10 + at).astype(int)
        zobs = mb.score_test_binary(y, o["C"], X)
        mx = np.empty(self.B_maxT)
        mx_pos = np.empty(self.B_maxT)
        for b in range(self.B_maxT):
            yp = y.copy()
            for s in np.unique(strata):
                idx = np.where(strata == s)[0]
                yp[idx] = y[self.rng.permutation(idx)]
            z = mb.score_test_binary(yp, o["C"], X)
            mx[b] = np.nanmax(np.abs(z))
            mx_pos[b] = np.nanmax(z)
        self.C["p_maxT_two_sided"] = [(1 + np.sum(mx >= abs(z))) / (1 + len(mx)) for z in zobs]
        self.C["p_maxT_positive"] = [(1 + np.sum(mx_pos >= z)) / (1 + len(mx_pos)) for z in zobs]
        self.maxT_null = mx
        self.log(f"max-T: 95th percentile of max|z| under the null = {np.percentile(mx, 95):.2f} "
                 f"(the grid's own significance threshold); best observed z = {np.nanmax(zobs):+.2f}")

    def nested_cv(self):
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        import statsmodels.api as sm
        o = self.prim
        m = o["mask"]
        y = o["y"][m].astype(int)
        X = self.S[m]
        C = o["C"]
        reps = int(self.cfg.get("nested_cv_repeats", PLAN2["nested_cv"]["repeats"]))
        folds = PLAN2["nested_cv"]["folds"]
        rows, picks = [], []
        for r in range(reps):
            skf = StratifiedKFold(folds, shuffle=True, random_state=PLAN2["seed"] + r)
            p_sel = np.full(len(y), np.nan)
            p_cov = np.full(len(y), np.nan)
            p_ref = np.full(len(y), np.nan)
            for tr, te in skf.split(np.zeros(len(y)), y):
                z = mb.score_test_binary(y[tr].astype(float), C[tr], X[tr])
                k = int(np.nanargmax(z))
                picks.append(self.C.combo.iloc[k])
                for kk, store in ((k, p_sel), (self.ref_idx, p_ref), (None, p_cov)):
                    D = C if kk is None else np.column_stack([C, X[:, kk]])
                    try:
                        fit = sm.Logit(y[tr], D[tr]).fit(disp=0, maxiter=200)
                        store[te] = fit.predict(D[te])
                    except Exception:  # noqa: BLE001
                        store[te] = y[tr].mean()
            rows.append(dict(repeat=r, auc_covariates=roc_auc_score(y, p_cov), auc_reference=roc_auc_score(y, p_ref),
                             auc_selected_in_training=roc_auc_score(y, p_sel)))
        R = pd.DataFrame(rows)
        R["gain_selected"] = R.auc_selected_in_training - R.auc_covariates
        R["gain_reference"] = R.auc_reference - R.auc_covariates
        self.tsv(R, "T4_nested_cv_selection.tsv")
        pk = pd.Series(picks).value_counts().rename_axis("combo").reset_index(name="times_selected")
        self.tsv(pk, "T4b_nested_cv_selected_combinations.tsv")
        self.modal = pk.combo.iloc[0]
        self.Rcv = R
        self.log(f"nested CV: AUC covariates {R.auc_covariates.mean():.3f}; reference {R.auc_reference.mean():.3f}; "
                 f"'select the best in training' {R.auc_selected_in_training.mean():.3f}; modal pick {self.modal} "
                 f"({pk.times_selected.iloc[0]}/{len(picks)} folds)")

    # ------------------------------------------------------------------ formula calibration on mRNA
    def calibration(self):
        c, log = self.cfg, self.log
        try:
            Ez, neur = load_bulk(c, self.P, log)
        except Exception as e:  # noqa: BLE001
            log(f"calibration: bulk RNA-seq not usable ({e}); skipped")
            self.Cal = None
            return
        if Ez is None:
            self.Cal = None
            return
        inds = Ez.index
        pos = np.array([self.P.index.get_loc(i) for i in inds])
        Pm = self.P.loc[inds].copy()
        Pm["neuronal_content"] = neur
        Pm["dx_AD"] = (Pm.dx == "AD").astype(float)
        Pm["dx_MCI"] = (Pm.dx == "MCI").astype(float)
        C, _ = mb.design_matrix(Pm, self.covs + ["neuronal_content", "dx_AD", "dx_MCI"])
        Q, _ = np.linalg.qr(C)

        def resid(Mx):
            return Mx - Q @ (Q.T @ Mx)

        rows = []
        srcs = [s for s in dict.fromkeys([self.ref_src, f"mtb_{getattr(self, 'newest_mtb', '')}_strong",
                                          f"mtb_{getattr(self, 'newest_mtb', '')}_all", "tarbase_all",
                                          "tarbase_neural", "targetscan"]) if s in self.src]
        for sk in srcs:
            A0, G0 = self.Afull[sk], self.Gfull[sk]
            valid = (A0 > 0).sum(1) >= mb.MIN_TARGETS
            A = A0 * valid[:, None]
            gi = [g for g in G0 if g in Ez.columns]
            if len(gi) < 200:
                continue
            gpos = G0.get_indexer(gi)
            A = A[:, gpos]
            keep = (A > 0).any(0)
            A = A[:, keep]
            gi = list(np.array(gi)[keep])
            E = resid(Ez[gi].values)
            Zv = self.Z.values[pos]
            Pa = self.Pabund[pos]
            U = Pa @ A
            med = np.median(U[U > 0])
            labs = self.famlab[valid]
            Zs = self.Z.values[pos][:, valid]
            u = pd.unique(labs)
            Zf = np.column_stack([Zs[:, labs == l].mean(1) for l in u])
            Af = np.vstack([A[valid][labs == l].max(0) for l in u])
            press = {"F0_linear_z": Zv @ A, "F1_family": Zf @ Af, "F3_linear_abundance": U,
                     "F4_saturating": 1 - np.exp(-np.log(2) * U / med), "F5_cooperative": (U / med) ** 2}
            deg = (A > 0).sum(0)
            mexp = Ez[gi].mean().values
            strata = pd.qcut(stats.rankdata(deg * 1000 + stats.rankdata(mexp) / len(mexp)), 10, labels=False,
                             duplicates="drop")
            for fm, Pr in press.items():
                R = resid(Pr)
                r = (R * E).sum(0) / np.sqrt((R ** 2).sum(0) * (E ** 2).sum(0))
                obs = np.nanmean(r)
                null = []
                for b in range(200):
                    pi = mb.strata_perm(strata, 1, self.rng)[:, 0]
                    rr = (R[:, pi] * E).sum(0) / np.sqrt((R[:, pi] ** 2).sum(0) * (E ** 2).sum(0))
                    null.append(np.nanmean(rr))
                null = np.array(null)
                rows.append(dict(source=sk, formula=fm, n_individuals=len(inds), n_genes=len(gi), mean_partial_r=obs,
                                 null_mean=null.mean(), null_sd=null.std(),
                                 calibration_z=(obs - null.mean()) / null.std(),
                                 p_lower=float((1 + np.sum(null <= obs)) / (1 + len(null)))))
        self.Cal = pd.DataFrame(rows)
        self.Cal.loc[self.Cal.formula == "F0_linear_z", "note"] = "F2 has identical per-gene pressure to F0"
        self.tsv(self.Cal, "T3_formula_calibration_on_mRNA.tsv")
        if len(self.Cal):
            best = self.Cal.sort_values("calibration_z").iloc[0]
            log(f"calibration: strongest repression signal {best.source} / {best.formula} (z = {best.calibration_z:+.2f}); "
                f"reference F0 z = {self.Cal[(self.Cal.source == self.ref_src) & (self.Cal.formula == 'F0_linear_z')].calibration_z.values}")

    # ------------------------------------------------------------------ focused analyses
    def focused(self):
        log = self.log
        C = self.C
        ref = self.ref_src
        z = "z_AD_vs_CTRL"
        # evidence tiers / versions / sources (F0, composite)
        sub = C[(C.vector == "composite") & (C.formula == "F0_linear_z")].copy()
        order = {f"tier_{t}_{getattr(self, 'newest_mtb', '')}": i for i, t in enumerate(PLAN2["evidence_tier_order"])}
        sub["tier_rank"] = sub.source.map(order)
        self.tsv(sub.sort_values(z, ascending=False), "T5_target_sources_evidence_tiers_versions.tsv")
        tiers = sub.dropna(subset=["tier_rank"])
        if len(tiers) >= 3:
            rho = stats.spearmanr(tiers.tier_rank, tiers[z])
            self.summary["evidence_tier_trend_spearman"] = [float(rho[0]), float(rho[1])]
            log(f"evidence tiers (reporter -> expression): Spearman of z with tier rank = {rho[0]:+.2f}")
        # gene vectors (reference source, F0): cell type, generic essentiality, mechanisms
        gv = C[(C.source == ref) & (C.formula == "F0_linear_z")].sort_values(z, ascending=False).copy()
        mdp = os.path.join(self.cfg.get("crisprbrain_dir", ""), "screens_metadata.tsv")
        if os.path.exists(mdp):
            md = pd.read_csv(mdp, sep="\t", dtype=str)
            self.tsv(md, "S13_crisprbrain_screens_metadata.tsv")
            cols = [c for c in md.columns if re.search(r"cell type|crispr mode|phenotype|screen method|reference", c, re.I)]
            lut = {f"screen:{row['screen_name']}": "; ".join(str(row[c]) for c in cols) for _, row in md.iterrows()}
            gv["screen_metadata"] = gv.vector.map(lut)
        self.tsv(gv, "T6_gene_vectors_reference_source.tsv")
        # formulas (reference source, composite)
        fm = C[(C.source == ref) & (C.vector == "composite")]
        self.tsv(fm, "T7_formulas_reference.tsv")
        # head-to-head and mechanism decomposition (joint logistic models)
        o = self.prim
        m = o["mask"]

        def S_of(src, vk, f="F0_linear_z"):
            k = np.where(C.combo == f"{src}|{vk}|{f}")[0]
            return self.S[:, k[0]] if len(k) else None

        rows = []
        base = S_of(ref, "composite")
        for other in ["loeuf", "depmap", "orcs_generic", "orcs_neural", "hits"] + [k for k in self.vec if re.search(r"^screen:ipsc", k, re.I)]:
            so = S_of(ref, other)
            if so is None:
                continue
            r = mb.fit_effect("binary", o["y"][m], o["C"], base[m], extra=so[m])
            rows.append(dict(model=f"composite + {other}", composite_z=r["z"], composite_p=r["p"],
                             other_z=r.get("extra_z", [np.nan])[0], other_p=r.get("extra_p", [np.nan])[0],
                             corr=float(np.corrcoef(base, so)[0, 1])))
        for vk in self.vec:
            if vk in getattr(self, "extra_vecs", set()):
                so = S_of(ref, vk)
                if so is not None:
                    r = mb.fit_effect("binary", o["y"][m], o["C"], base[m], extra=so[m])
                    rows.append(dict(model=f"composite + {vk}", composite_z=r["z"], composite_p=r["p"],
                                     other_z=r.get("extra_z", [np.nan])[0], other_p=r.get("extra_p", [np.nan])[0],
                                     corr=float(np.corrcoef(base, so)[0, 1])))
        self.H2H = pd.DataFrame(rows)
        self.tsv(self.H2H, "T8_head_to_head_neuron_vs_generic_and_other_cell_types.tsv")
        comps = [k for k in ("screen:Survival", "oxidative_specific", "lysosomal_specific", "lysosomal_oxidative",
                             "time_slope") if S_of(ref, k) is not None]
        mrows = []
        if len(comps) >= 2:
            Xj = np.column_stack([S_of(ref, k)[m] for k in comps])
            import statsmodels.api as sm
            D = np.column_stack([o["C"], (Xj - Xj.mean(0)) / Xj.std(0)])
            try:
                fit = sm.Logit(o["y"][m], D).fit(disp=0)
                j0 = o["C"].shape[1]
                for i, k in enumerate(comps):
                    b, se = fit.params[j0 + i], fit.bse[j0 + i]
                    alone = C[C.combo == f"{ref}|{k}|F0_linear_z"].iloc[0]
                    mrows.append(dict(component=k, joint_OR=np.exp(b), joint_lo=np.exp(b - 1.96 * se),
                                      joint_hi=np.exp(b + 1.96 * se), joint_p=fit.pvalues[j0 + i],
                                      alone_OR=alone.OR_AD, alone_p=alone.p_AD, alone_p_G=alone.p_G))
            except Exception as e:  # noqa: BLE001
                log(f"mechanism decomposition failed: {e}")
        self.Mech = pd.DataFrame(mrows)
        self.tsv(self.Mech, "T9_mechanism_decomposition.tsv")
        if len(self.Mech):
            log("mechanism decomposition: " + "; ".join(f"{r.component} OR {r.joint_OR:.2f} p {r.joint_p:.3g}"
                                                       for r in self.Mech.itertuples()))

    # ------------------------------------------------------------------ clinical integration
    def clinical(self, idx, tag):
        import statsmodels.api as sm
        S = self.S[:, idx]
        P = self.P
        rows = []
        o = self.prim
        m = o["mask"]
        y = o["y"][m]
        for mod in ("apoe4", "female"):
            if mod in P and np.isfinite(P[mod].values[m]).mean() > 0.8:
                v = P[mod].values[m].astype(float)
                mm = np.isfinite(v)
                s = (S[m] - S[m].mean()) / S[m].std()
                vc = (v - np.nanmean(v)) / np.nanstd(v)
                D = np.column_stack([o["C"][mm], s[mm], vc[mm], s[mm] * vc[mm]])
                try:
                    f = sm.Logit(y[mm], D).fit(disp=0)
                    rows.append(dict(analysis=f"interaction score x {mod} (AD vs CTRL)", estimate=float(np.exp(f.params[-1])),
                                     scale="OR ratio per SD", z=float(f.tvalues[-1]), p=float(f.pvalues[-1]), n=int(mm.sum())))
                except Exception:  # noqa: BLE001
                    pass
        for name in ("resilience_mmse_given_pathology", "resilience_dementia_given_pathology"):
            if name in self.On:
                oo = self.On[name]
                mm = oo["mask"]
                r = mb.fit_effect(oo["kind"], oo["y"][mm], oo["C"], S[mm])
                rows.append(dict(analysis=oo["label"], estimate=r["effect"], scale=r["scale"], z=r["z"], p=r["p"], n=int(mm.sum())))
        if self.props is not None and "exc_neuron_prop" in self.props and "mmse_lv" in P:
            nv = self.props.exc_neuron_prop.values.astype(float)
            mmse = P.mmse_lv.values.astype(float)
            mm = np.isfinite(nv) & np.isfinite(mmse)
            if mm.sum() > 60:
                Cm, _ = mb.design_matrix(P.loc[mm], self.covs)
                s = S[mm]
                lv = np.log(nv[mm] / (1 - nv[mm]))

                def ab(ix):
                    a = sm.OLS(lv[ix], np.column_stack([Cm[ix], s[ix]])).fit().params[-1]
                    b = sm.OLS(mmse[mm][ix], np.column_stack([Cm[ix], s[ix], lv[ix]])).fit().params[-1]
                    return a * b
                est = ab(np.arange(mm.sum()))
                bs = [ab(self.rng.integers(0, mm.sum(), mm.sum())) for _ in range(2000)]
                rows.append(dict(analysis="mediation: score -> excitatory neuron proportion -> MMSE (indirect effect)",
                                 estimate=float(est), scale="MMSE points per SD (product of coefficients)",
                                 z=np.nan, p=float(2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0))),
                                 n=int(mm.sum()), ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
        df = P.loc[m].copy()
        df["y"] = y
        covs = [c for c in self.covs + ["educ"] if c in df]
        try:
            tab, dtab, _ = mb.cv_utility(df, S[m], None, self.Z.values[m], covs, 5,
                                         int(self.cfg.get("cv_repeats", 20)), 1000, PLAN2["seed"],
                                         int(self.cfg.get("threads", 4)), self.log, do_enet=False)
            for r in dtab.itertuples():
                rows.append(dict(analysis=f"CV AUC: {r.comparison}", estimate=r.delta_auc, scale="delta AUC",
                                 z=np.nan, p=np.nan, n=int(m.sum()), ci_lo=r.boot_lo, ci_hi=r.boot_hi))
            for r in tab.itertuples():
                rows.append(dict(analysis=f"CV AUC: {r.model}", estimate=r.auc_mean, scale="AUC", z=np.nan, p=np.nan,
                                 n=int(m.sum()), ci_lo=r.auc_p2_5, ci_hi=r.auc_p97_5))
        except Exception as e:  # noqa: BLE001
            self.log(f"clinical CV failed: {e}")
        T = pd.DataFrame(rows)
        T.insert(0, "score", tag)
        return T

    # ------------------------------------------------------------------ replication
    def replicate(self, idx_list):
        log = self.log
        rows, bridge = [], []
        cohorts = []
        self.rep_null = {}
        try:
            cohorts += load_geo_cohorts(self.cfg, log)
        except Exception as e:  # noqa: BLE001
            log(f"GEO replication failed: {e}\n{traceback.format_exc()}")
        try:
            sm2 = load_smallrna(self.cfg, self.P, log)
            if sm2 is not None:
                cohorts.append(sm2)
        except Exception as e:  # noqa: BLE001
            log(f"ROSMAP small RNA-seq not used: {e}\n{traceback.format_exc()}")
        for coh in cohorts:
            Zc = coh["Z"]
            for k in idx_list:
                row = self.C.loc[k]
                try:
                    parts = score_in_cohort(self, row, Zc, coh.get("X"), return_parts=True)
                except Exception as e:  # noqa: BLE001
                    log(f"  {coh['name']} {row.combo}: {e}")
                    continue
                if parts is None:
                    continue
                Mc, scc, strc = parts
                s = Mc @ scc
                y = coh["y"]
                ok = np.isfinite(y)
                s = (s - s[ok & (y == 0)].mean()) / (s[ok & (y == 0)].std() or 1)
                g, se = hedges_g(s[ok & (y == 1)], s[ok & (y == 0)])
                t = stats.ttest_ind(s[ok & (y == 1)], s[ok & (y == 0)])
                Bn = int(self.cfg.get("n_perm_replication", 1000))
                gnull = hedges_g_cols((Mc @ scc[mb.strata_perm(strc, Bn, np.random.default_rng(PLAN2["seed"] + k))])[ok], y[ok])
                self.rep_null[(coh["name"], row.combo)] = gnull
                r = dict(cohort=coh["name"], combo=row.combo, n_case=int((y == 1).sum()), n_ctrl=int((y == 0).sum()),
                         hedges_g=g, se=se, p_ttest=float(t.pvalue), p_G=float((1 + np.sum(np.abs(gnull) >= abs(g))) / (1 + len(gnull))),
                         null_g_mean=float(np.nanmean(gnull)), n_mirna_scored=int(coh.get("n_used", 0)))
                if "braak" in coh and np.isfinite(coh["braak"]).sum() > 10:
                    rr = stats.spearmanr(s, coh["braak"], nan_policy="omit")
                    r["spearman_braak"], r["p_braak"] = float(rr[0]), float(rr[1])
                rows.append(r)
                if "serum" in coh:
                    ss = score_in_cohort(self, row, coh["serum"]["Z"], None)
                    if ss is not None:
                        common = coh["serum"]["donor_pos"]
                        rr = stats.spearmanr(s[common[0]], ss[common[1]])
                        ys = coh["serum"]["y"]
                        gs, ses = hedges_g(ss[ys == 1], ss[ys == 0])
                        bridge.append(dict(combo=row.combo, n_pairs=len(common[0]), spearman_brain_serum=float(rr[0]),
                                           p=float(rr[1]), serum_hedges_g_AD=gs, serum_se=ses))
        R = pd.DataFrame(rows)
        # ROSMAP discovery effect in the same units, and meta-analysis of replication cohorts
        o = self.prim
        m = o["mask"]
        meta = []
        for k in idx_list:
            row = self.C.loc[k]
            s = self.S[m, k]
            y = o["y"][m]
            g, se = hedges_g(s[y == 1], s[y == 0])
            rep = R[(R.combo == row.combo) & ~R.cohort.str.contains("ROSMAP")] if len(R) else pd.DataFrame()
            if len(rep):
                w = 1 / rep.se ** 2
                gm = float((w * rep.hedges_g).sum() / w.sum())
                sem = float(1 / np.sqrt(w.sum()))
                Q = float((w * (rep.hedges_g - gm) ** 2).sum())
                nulls = [self.rep_null[(c, row.combo)] for c in rep.cohort]
                L = min(len(x) for x in nulls)
                gm_null = sum(wi * x[:L] for wi, x in zip(w.values, nulls)) / w.sum()
                meta.append(dict(combo=row.combo, discovery_g=g, discovery_se=se, replication_g=gm, replication_se=sem,
                                 replication_p=float(2 * stats.norm.sf(abs(gm / sem))),
                                 replication_p_G=float((1 + np.sum(np.abs(gm_null) >= abs(gm))) / (1 + L)),
                                 n_cohorts=len(rep), heterogeneity_Q=Q, same_direction=bool(np.sign(gm) == np.sign(g))))
        self.Rep, self.RepMeta, self.Bridge = R, pd.DataFrame(meta), pd.DataFrame(bridge)
        self.tsv(R, "T10_replication_by_cohort.tsv")
        self.tsv(self.RepMeta, "T10b_replication_meta_analysis.tsv")
        self.tsv(self.Bridge, "T10c_serum_brain_bridge_GSE354056.tsv")
        if len(self.RepMeta):
            for r in self.RepMeta.itertuples():
                log(f"replication {r.combo}: discovery g {r.discovery_g:+.2f}; replication g {r.replication_g:+.2f} "
                    f"(p {r.replication_p:.3g}; gene-label null p {r.replication_p_G:.3g}; {r.n_cohorts} cohorts)")

    # ------------------------------------------------------------------ figures
    def figures(self):
        plt = mb._plt()
        C = self.C.copy().sort_values("z_AD_vs_CTRL").reset_index(drop=True)
        # specification curve
        fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.6, 0.8]})
        x = np.arange(len(C))
        col = np.where(C.p_G < 0.05, "#b2182b", "#999999")
        ax[0].scatter(x, C.z_AD_vs_CTRL, s=3, c=col)
        if hasattr(self, "maxT_null"):
            thr = np.percentile(self.maxT_null, 95)
            ax[0].axhline(thr, color="#2166ac", ls="--", lw=0.8, label=f"max-T 5% threshold (|z|={thr:.2f})")
            ax[0].axhline(-thr, color="#2166ac", ls="--", lw=0.8)
        ax[0].axhline(0, color="#333", lw=0.5)
        k = np.where(C.combo == self.C.combo.iloc[self.ref_idx])[0][0]
        ax[0].scatter([k], [C.z_AD_vs_CTRL[k]], s=40, facecolors="none", edgecolors="k", label="phase-1 reference")
        ax[0].set_ylabel("z, AD vs control")
        ax[0].legend(frameon=False, fontsize=7)
        ax[0].set_title(f"Specification curve: {len(C)} miRBurden scores (red = beats its gene-label null, p_G < 0.05)")
        for a, col_, ttl in ((ax[1], "formula", "formula"), (ax[2], "source", "target source"), (ax[3], "vector", "gene vector")):
            if col_ == "vector":
                cats = ["composite"] + [v for v in C[col_].unique() if v != "composite"][:0]
                a.scatter(x, np.where(C[col_] == "composite", 0, np.nan), s=2, c="k")
                a.set_yticks([0])
                a.set_yticklabels(["composite vector"], fontsize=6)
            else:
                cats = sorted(C[col_].unique())
                pos = {c: i for i, c in enumerate(cats)}
                a.scatter(x, C[col_].map(pos), s=1.5, c="k")
                a.set_yticks(range(len(cats)))
                a.set_yticklabels(cats, fontsize=5)
            a.set_ylabel(ttl, fontsize=7)
        ax[3].set_xlabel("score rank")
        fig.tight_layout()
        fig.savefig(os.path.join(self.F, "Fig1_specification_curve.png"))
        plt.close(fig)
        # heatmap source x vector (F0)
        H = self.C[self.C.formula == "F0_linear_z"].pivot_table(index="source", columns="vector", values="z_AD_vs_CTRL")
        fig, ax = plt.subplots(figsize=(max(6, 0.35 * H.shape[1] + 3), max(4, 0.3 * H.shape[0] + 2)))
        lim = np.nanmax(np.abs(H.values))
        im = ax.imshow(H.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(H.shape[1]))
        ax.set_xticklabels(H.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(H.shape[0]))
        ax.set_yticklabels(H.index, fontsize=6)
        fig.colorbar(im, ax=ax, label="z, AD vs control")
        ax.set_title("F0 scores: target source x gene vector")
        fig.tight_layout()
        fig.savefig(os.path.join(self.F, "Fig2_heatmap_source_by_vector.png"))
        plt.close(fig)
        # formula calibration
        if getattr(self, "Cal", None) is not None and len(self.Cal):
            fig, ax = plt.subplots(figsize=(7, 3.4))
            for i, (sk, g) in enumerate(self.Cal.groupby("source")):
                ax.plot(g.formula, g.calibration_z, "o-", label=sk, ms=4)
            ax.axhline(0, color="#999", lw=0.6)
            ax.axhline(-1.96, color="#999", ls="--", lw=0.6)
            ax.set_ylabel("calibration z (negative = predicts lower target mRNA)")
            ax.tick_params(axis="x", rotation=30, labelsize=7)
            ax.legend(frameon=False, fontsize=6)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig3_formula_calibration_mRNA.png"))
            plt.close(fig)
        # mechanism decomposition
        if getattr(self, "Mech", None) is not None and len(self.Mech):
            d = self.Mech.rename(columns={"joint_OR": "effect", "joint_lo": "lo", "joint_hi": "hi", "component": "label"})
            mb.fig_forest(d, "AD vs control: neuron-survival mechanisms in one model", os.path.join(self.F, "Fig4_mechanisms.png"),
                          "odds ratio per SD (joint model)")
        # replication
        if getattr(self, "Rep", None) is not None and len(self.Rep):
            d = self.Rep.copy()
            d["label"] = d.cohort + " | " + d.combo.str.replace("|", " ", regex=False)
            d["effect"], d["lo"], d["hi"] = d.hedges_g, d.hedges_g - 1.96 * d.se, d.hedges_g + 1.96 * d.se
            mb.fig_forest(d, "Replication (Hedges g, AD vs control)", os.path.join(self.F, "Fig5_replication.png"),
                          "Hedges g", ref=0.0, log_x=False)
        # max-T null
        if hasattr(self, "maxT_null"):
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(self.maxT_null, bins=40, color="#bbb")
            ax.axvline(np.nanmax(np.abs(self.C.z_AD_vs_CTRL)), color="#b2182b", label="best observed |z|")
            ax.set_xlabel("max |z| over the grid under permuted labels")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig6_maxT_null.png"))
            plt.close(fig)
        # nested CV
        if hasattr(self, "Rcv"):
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.boxplot([self.Rcv.auc_covariates, self.Rcv.auc_reference, self.Rcv.auc_selected_in_training])
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["covariates", "+ reference score", "+ best-in-training"], fontsize=7)
            ax.set_ylabel("AUC (held-out folds)")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig7_nested_cv.png"))
            plt.close(fig)

    # ------------------------------------------------------------------ report
    def report(self):
        C = self.C
        L = [f"# miRBurden phase 2 (v{VERSION})\n", f"Run {self.summary['started']} - {self.summary.get('finished', '')}\n"]
        L.append("## Grid\n")
        L.append(f"- {len(C)} scores: {C.source.nunique()} target sources x {C.vector.nunique()} gene vectors x "
                 f"{C.formula.nunique()} formulas")
        L.append(f"- target sources: {', '.join(sorted(C.source.unique()))}")
        L.append(f"- gene vectors: {', '.join(sorted(C.vector.unique()))}")
        ref = C.iloc[self.ref_idx]
        L.append("\n## Reference score (identical definition to phase 1)\n")
        L.append(f"OR per SD {ref.OR_AD:.3f} ({ref.OR_lo:.3f}-{ref.OR_hi:.3f}), p {ref.p_AD:.3g}; "
                 f"G-perm p {ref.p_G:.4f} ({self.B_ref} perms); max-T p {ref.get('p_maxT_two_sided', np.nan):.3f}")
        L.append("\n## Multiplicity across the grid\n")
        if hasattr(self, "maxT_null"):
            thr = np.percentile(self.maxT_null, 95)
            n_sig = int((C.p_maxT_two_sided < 0.05).sum())
            L.append(f"- max-T 5% threshold |z| = {thr:.2f}; scores passing it: {n_sig} of {len(C)}")
            L.append(f"- scores with nominal p < 0.05: {int((C.p_AD < 0.05).sum())}; with p_G < 0.05: {int((C.p_G < 0.05).sum())}")
        top = C.sort_values("z_AD_vs_CTRL", ascending=False).head(25)
        cols = [c for c in ["combo", "OR_AD", "OR_lo", "OR_hi", "p_AD", "p_G", "p_M", "p_maxT_two_sided",
                            "z_braak", "z_mmse_lv", "z_resilience_mmse_given_pathology", "corr_with_reference"] if c in top]
        L.append("\n### Top 25 scores (AD vs control)\n")
        L.append(mb._md(top[cols].round(4)))
        if hasattr(self, "Rcv"):
            R = self.Rcv
            L.append("\n## Nested cross-validation of the search\n")
            L.append(f"AUC covariates {R.auc_covariates.mean():.3f}; + reference {R.auc_reference.mean():.3f}; "
                     f"+ best-in-training {R.auc_selected_in_training.mean():.3f} "
                     f"(gain {R.gain_selected.mean():+.3f}, positive in {(R.gain_selected > 0).mean():.0%} of repeats). "
                     f"Most often selected: {self.modal}")
        for name, attr in (("Formula calibration on mRNA", "Cal"), ("Head-to-head", "H2H"),
                           ("Mechanism decomposition", "Mech"), ("Clinical integration", "Clin"),
                           ("Replication by cohort", "Rep"), ("Replication meta-analysis", "RepMeta"),
                           ("Serum-brain bridge (GSE354056)", "Bridge")):
            d = getattr(self, attr, None)
            if d is not None and len(d):
                L.append(f"\n## {name}\n")
                L.append(mb._md(d.round(4)))
        for f, lab in (("T5_target_sources_evidence_tiers_versions.tsv", "Target sources, evidence tiers, versions (F0, composite)"),
                       ("T6_gene_vectors_reference_source.tsv", "Gene vectors (reference source, F0)"),
                       ("T7_formulas_reference.tsv", "Formulas (reference source, composite)")):
            p = os.path.join(self.T, f)
            if os.path.exists(p):
                d = pd.read_csv(p, sep="\t")
                L.append(f"\n## {lab}\n")
                keep = [c for c in ["combo", "OR_AD", "p_AD", "p_G", "z_AD_vs_CTRL", "z_braak", "z_mmse_lv",
                                    "z_exc_neuron_prop", "z_resilience_mmse_given_pathology", "n_genes"] if c in d]
                L.append(mb._md(d[keep].round(4)))
        with open(os.path.join(self.out, "REPORT_PHASE2.md"), "w") as f:
            f.write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ run
    def run(self):
        steps = [("load", self.load), ("sources", self.build_sources), ("outcomes", self.outcomes),
                 ("grid", self.grid), ("grid_G_permutation", self.grid_perm), ("max_T", self.max_t),
                 ("nested_cv", self.nested_cv), ("formula_calibration", self.calibration),
                 ("focused", self.focused), ("M_permutation_top", self._mtop), ("clinical", self._clin),
                 ("replication", self._rep), ("figures", self.figures)]
        status = {}
        for name, fn in steps:
            self.log(f"===== PHASE 2 STEP {name} =====")
            t0 = time.time()
            try:
                fn()
                status[name] = f"ok ({time.time() - t0:.0f}s)"
            except Exception as e:  # noqa: BLE001
                status[name] = f"FAILED: {e}"
                self.log(f"STEP {name} FAILED: {e}\n{traceback.format_exc()}")
                if name in ("load", "sources", "outcomes", "grid"):
                    break
            if hasattr(self, "C") and name not in ("load", "sources", "outcomes"):
                self.tsv(self.C.sort_values("z_AD_vs_CTRL", ascending=False), "T1_all_scores_grid.tsv")
        self.summary["steps"] = status
        self.summary["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        try:
            if hasattr(self, "C"):
                self.report()
        except Exception as e:  # noqa: BLE001
            self.log(f"report failed: {e}\n{traceback.format_exc()}")
        with open(os.path.join(self.out, "summary_phase2.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return 0 if all(not str(v).startswith("FAILED") for v in status.values()) else 1

    def _top_idx(self, n):
        order = self.C.sort_values("z_AD_vs_CTRL", ascending=False).index[:n]
        return list(dict.fromkeys([self.ref_idx] + list(order)))

    def _mtop(self):
        idx = self._top_idx(int(self.cfg.get("top_for_M", PLAN2["top_for_M"])))
        t0 = time.time()
        res = self.m_perm(idx, self.B_M)
        self.C["p_M"] = np.nan
        self.C["nullM_mean"] = np.nan
        for k, (p, mu, sd, n) in res.items():
            self.C.loc[k, "p_M"] = p
            self.C.loc[k, "nullM_mean"] = mu
        self.log(f"M-permutation for {len(idx)} top combinations x {self.B_M} in {time.time() - t0:.0f}s")

    def _clin(self):
        parts = [self.clinical(self.ref_idx, "reference")]
        if hasattr(self, "modal"):
            k = int(np.where(self.C.combo == self.modal)[0][0])
            if k != self.ref_idx:
                parts.append(self.clinical(k, f"nested-CV modal: {self.modal}"))
        self.Clin = pd.concat(parts, ignore_index=True)
        self.tsv(self.Clin, "T11_clinical_integration.tsv")

    def _rep(self):
        idx = [self.ref_idx]
        if hasattr(self, "modal"):
            idx.append(int(np.where(self.C.combo == self.modal)[0][0]))
        idx += list(self.C.sort_values("p_maxT_two_sided").index[:3]) if "p_maxT_two_sided" in self.C else []
        self.replicate(list(dict.fromkeys(idx)))


def build_M(Zv, Pab, famlab, A0, G0, v, formula, k0, degree_full):
    """Shared by the discovery grid and the replication cohorts (weights are never refitted)."""
    mask = G0.isin(v.index)
    A = A0[:, mask]
    genes = G0[mask]
    s = v.reindex(genes).values.astype(float)
    if len(s) < 200:
        return None
    sc = s - s.mean()
    nnz = (A > 0).sum(axis=1)
    valid = nnz >= mb.MIN_TARGETS
    if valid.sum() < 10:
        return None
    A = A * valid[:, None]
    a_scale = float(np.median(A[A > 0])) if (A > 0).any() else 1.0
    if formula == "F0_linear_z":
        den = A.sum(1) + k0 * a_scale
        M = Zv @ (A / den[:, None])
    elif formula == "F2_shared_credit":
        d = (A > 0).sum(0)
        A2 = A / np.maximum(d, 1)[None, :]
        den = A.sum(1) + k0 * a_scale
        M = Zv @ (A2 / den[:, None])
    elif formula == "F1_family":
        labs = famlab[valid]
        Zs, As = Zv[:, valid], A[valid]
        u = pd.unique(labs)
        Zf = np.column_stack([Zs[:, labs == lab].mean(1) for lab in u])
        Af = np.vstack([As[labs == lab].max(0) for lab in u])
        den = Af.sum(1) + k0 * a_scale
        M = Zf @ (Af / den[:, None])
    else:
        U = Pab @ A
        med = np.median(U[U > 0]) if (U > 0).any() else 1.0
        if formula == "F3_linear_abundance":
            M = U / med
        elif formula == "F4_saturating":
            M = 1 - np.exp(-np.log(2) * U / med)
        elif formula == "F5_cooperative":
            M = (U / med) ** 2
        else:
            raise ValueError(formula)
        targeted = (A > 0).any(0)
        M = M * targeted[None, :] / max(targeted.sum(), 1)
    deg = degree_full.reindex(genes).fillna(0).values
    strata = pd.qcut(stats.rankdata(deg), 10, labels=False, duplicates="drop")
    return M, sc, strata


def family_labels(feats, family):
    fam = []
    for f in feats:
        ks = [k for k, _ in mb.match_feature(f, {k: 1 for k in family})] if family else []
        fam.append(family.get(ks[0]) if ks else f"__{f}")
    return np.array(fam)


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    g = d * J
    se = np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    return float(g), float(se)


# --------------------------------------------------------------------------------------------------
# bulk RNA-seq (calibration)
# --------------------------------------------------------------------------------------------------
def load_bulk(c, P, log):
    if not (c.get("bulk_counts") and os.path.exists(c["bulk_counts"]) and c.get("bulk_samples")):
        return None, None
    smp = pd.read_csv(c["bulk_samples"], sep="\t", dtype=str)
    sid = mb.find_col(smp.columns, exact=("specimenID", "sample", "sample_id"))
    ind = mb.find_col(smp.columns, exact=("individualID",))
    cnt = pd.read_csv(c["bulk_counts"], sep="\t", index_col=0)
    cnt = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
    smp = smp[smp[sid].isin(cnt.columns)].drop_duplicates(sid)
    m2 = dict(zip(P.individualID, P.index))
    smp = smp.assign(_s=smp[ind].map(mb.clean_id).map(m2)).dropna(subset=["_s"]).drop_duplicates("_s")
    cnt = cnt[smp[sid].values]
    cnt.columns = smp._s.values
    ids = cnt.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
    if c.get("gene_annot") and os.path.exists(c["gene_annot"]) and ids.str.startswith("ENSG").mean() > 0.5:
        ga = pd.read_csv(c["gene_annot"], sep="\t", dtype=str)
        ce = mb.find_col(ga.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
        cs = mb.find_col(ga.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
        mp = dict(zip(ga[ce].str.replace(r"\.\d+$", "", regex=True), ga[cs].str.upper()))
        cnt.index = ids.map(mp)
    else:
        cnt.index = ids.str.upper()
    cnt = cnt[cnt.index.notna()].groupby(level=0).sum()
    cpm = cnt / cnt.sum() * 1e6
    L = np.log2(cpm[(cpm >= 1).mean(axis=1) >= 0.2] + 1)
    Ez = L.sub(L.mean(axis=1), axis=0).div(L.std(axis=1), axis=0).T
    nm = [g for g in ("SNAP25", "SYT1", "RBFOX3", "STMN2", "GAP43", "SYN1", "NEFL", "GRIN1", "ENO2", "VSNL1") if g in Ez]
    neur = Ez[nm].mean(axis=1).values if nm else np.zeros(len(Ez))
    log(f"bulk RNA-seq for calibration: {Ez.shape[0]} individuals x {Ez.shape[1]} genes")
    return Ez, neur


# --------------------------------------------------------------------------------------------------
# replication cohorts
# --------------------------------------------------------------------------------------------------
GEO = {
    "GSE354056": {"files": ["GSE354056_TC_smallRNA_raw_counts.txt.gz", "GSE354056_Serum_smallRNA_raw_counts.txt.gz"]},
    "GSE309036": {"files": ["GSE309036_counts_all_mature.tsv.gz"]},
    "GSE48552": {"files": ["GSE48552_raw_counts.txt.gz"]},
}


def geo_url(gse, kind, fname=None):
    stub = gse[:-3] + "nnn"
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}/{gse}/"
    return base + (f"matrix/{gse}_series_matrix.txt.gz" if kind == "matrix" else f"suppl/{fname}")


def fetch(url, dest, log):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "miRBurden/2.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
            f.write(r.read())
        os.replace(dest + ".part", dest)
        time.sleep(1.0)
        return True
    except Exception as e:  # noqa: BLE001
        log(f"  could not fetch {url}: {e}")
        return False


def parse_series_matrix(path):
    rows = {}
    chars = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("!Sample_"):
                continue
            p = line.rstrip("\n").split("\t")
            key = p[0]
            vals = [v.strip('"') for v in p[1:]]
            if key == "!Sample_characteristics_ch1":
                chars.append(vals)
            else:
                rows.setdefault(key, []).append(vals)
    df = pd.DataFrame({"gsm": rows["!Sample_geo_accession"][0], "title": rows["!Sample_title"][0]})
    desc = rows.get("!Sample_description", [])
    df["library"] = ""
    for d in desc:
        lib = [re.sub(r"^Library name:\s*", "", x) if x.lower().startswith("library name") else "" for x in d]
        df["library"] = [a or b for a, b in zip(df.library, lib)]
    for vals in chars:
        for i, v in enumerate(vals):
            if ": " in v:
                k, val = v.split(": ", 1)
                df.loc[i, k.strip().lower()] = val.strip()
    return df


def read_counts(path):
    d = pd.read_csv(path, sep="\t", index_col=0)
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d[[mb.looks_like_mirna(i) for i in d.index]]
    return d.groupby(level=0).sum()


def counts_to_Z(cnt, min_cpm=5):
    cpm = cnt / cnt.sum() * 1e6
    keep = (cpm >= min_cpm).mean(axis=1) >= 0.8
    L = np.log2(cpm[keep] + 1).T
    Z = (L - L.mean()) / L.std(ddof=0)
    return Z.loc[:, Z.std() > 0], L


def map_columns(cols, sm):
    keys = {}
    for i, r in sm.iterrows():
        for k in (r.gsm, r.title, r.library, re.sub(r"^(miRNA|smallRNA|lib)[-_]", "", str(r.library), flags=re.I)):
            if k:
                keys[re.sub(r"[^a-z0-9]", "", str(k).lower())] = i
    out = {}
    for c in cols:
        k = re.sub(r"[^a-z0-9]", "", str(c).lower())
        if k in keys:
            out[c] = keys[k]
    return out


def load_geo_cohorts(cfg, log):
    gdir = cfg["geo_dir"]
    out = []
    for gse, spec in GEO.items():
        mpath = os.path.join(gdir, gse, f"{gse}_series_matrix.txt.gz")
        if not fetch(geo_url(gse, "matrix"), mpath, log):
            continue
        ok = all(fetch(geo_url(gse, "suppl", f), os.path.join(gdir, gse, f), log) for f in spec["files"])
        if not ok:
            continue
        sm = parse_series_matrix(mpath)
        cnt = read_counts(os.path.join(gdir, gse, spec["files"][0]))
        mp = map_columns(cnt.columns, sm)
        if len(mp) < 0.7 * cnt.shape[1]:
            log(f"  {gse}: only {len(mp)}/{cnt.shape[1]} count columns mapped to GEO samples; skipped")
            continue
        cnt = cnt[list(mp)]
        meta = sm.loc[[mp[c] for c in cnt.columns]].reset_index(drop=True)
        dxcol = next((c for c in meta.columns if re.search(r"disease|group|stage", c)), None)
        dx = meta[dxcol].astype(str).str.lower() if dxcol else pd.Series("", index=meta.index)
        y = np.where(dx.str.contains(r"alzheimer|late stage|^ad"), 1.0,
                     np.where(dx.str.contains(r"control|early stage|^ct"), 0.0, np.nan))
        Z, L = counts_to_Z(cnt)
        coh = dict(name=f"{gse} ({'temporal cortex' if gse == 'GSE354056' else 'brain'})", Z=Z, X=L, y=y,
                   n_used=Z.shape[1])
        bcol = next((c for c in meta.columns if "braak nft" in c), None)
        if bcol:
            coh["braak"] = pd.to_numeric(meta[bcol], errors="coerce").values
        if gse == "GSE354056" and len(spec["files"]) > 1:
            scnt = read_counts(os.path.join(gdir, gse, spec["files"][1]))
            smp_s = map_columns(scnt.columns, sm)
            if len(smp_s) >= 0.7 * scnt.shape[1]:
                scnt = scnt[list(smp_s)]
                smeta = sm.loc[[smp_s[c] for c in scnt.columns]].reset_index(drop=True)
                Zs, Ls = counts_to_Z(scnt, min_cpm=10)
                dd = smeta["donor id"].values
                db = meta["donor id"].values
                common = [(int(np.where(db == d)[0][0]), j) for j, d in enumerate(dd) if d in set(db)]
                ys = np.where(smeta[dxcol].str.lower().str.contains("alzheimer"), 1.0, 0.0)
                coh["serum"] = dict(Z=Zs, y=ys, donor_pos=(np.array([a for a, _ in common]), np.array([b for _, b in common])))
        log(f"  {coh['name']}: {Z.shape[0]} samples ({int(np.nansum(y))} AD), {Z.shape[1]} miRNAs")
        out.append(coh)
    return out


def load_smallrna(cfg, P, log):
    """ROSMAP DLPFC small RNA-seq (Synapse syn51247298), downloaded by the job if a token exists."""
    d = cfg.get("smallrna_dir")
    if not d or not os.path.isdir(d):
        return None
    cands = []
    for root, _, files in os.walk(d):
        for f in files:
            fl = f.lower()
            if re.search(r"\.(csv|tsv|txt)(\.gz)?$", fl) and not re.search(r"fastq|bam|readme", fl):
                cands.append(os.path.join(root, f))
    best = None
    for p in sorted(cands, key=os.path.getsize, reverse=True):
        try:
            sep = "\t" if re.search(r"\.(tsv|txt)", p.lower()) else ","
            df = pd.read_csv(p, sep=sep, index_col=0, low_memory=False)
        except Exception:  # noqa: BLE001
            continue
        rm = np.mean([mb.looks_like_mirna(i) for i in df.index[:200]])
        cm = np.mean([mb.looks_like_mirna(c) for c in df.columns[:200]])
        if max(rm, cm) < 0.5:
            continue
        if rm > cm:
            df = df.T
        df = df.apply(pd.to_numeric, errors="coerce")
        df.index = [mb.clean_id(i) for i in df.index]
        for key in ("individualID", "projid"):
            ref = set(P[key].astype(str))
            if pd.Series(df.index).isin(ref).mean() > 0.3:
                m2 = dict(zip(P[key].astype(str), P.index))
                df = df[df.index.isin(m2)]
                df.index = [m2[i] for i in df.index]
                best = df
                break
        if best is None:
            # metadata file with a bridge
            for q in cands:
                try:
                    md = pd.read_csv(q, sep=None, engine="python", dtype=str, nrows=5000)
                except Exception:  # noqa: BLE001
                    continue
                idc = next((c for c in md.columns if md[c].map(mb.clean_id).isin(set(df.index)).mean() > 0.5), None)
                tg = next((c for c in md.columns if c in ("individualID", "projid")), None)
                if idc and tg:
                    mp = dict(zip(md[idc].map(mb.clean_id), md[tg].map(mb.clean_id)))
                    ref = dict(zip(P[tg].astype(str), P.index))
                    df = df[df.index.map(lambda i: mp.get(i) in ref)]
                    df.index = [ref[mp[i]] for i in df.index]
                    best = df
                    break
        if best is not None:
            log(f"  small RNA-seq matrix {os.path.basename(p)}: {best.shape}")
            break
    if best is None:
        log("  small RNA-seq: no expression matrix with a usable ID bridge found")
        return None
    best = best.groupby(level=0).mean()
    v = best.values[np.isfinite(best.values)]
    if v.size and np.nanmin(v) >= 0 and np.nanpercentile(v, 99) > 100:
        cpm = best.div(best.sum(axis=1), axis=0) * 1e6
        best = np.log2(cpm + 1)
    keep = best.notna().mean() >= 0.8
    best = best.loc[:, keep]
    best = best.fillna(best.median())
    best = best.loc[:, best.std() > 0]
    Z = (best - best.mean()) / best.std(ddof=0)
    dx = P.loc[Z.index].dx.astype(str)
    y = np.where(dx == "AD", 1.0, np.where(dx == "CTRL", 0.0, np.nan))
    return dict(name="ROSMAP small RNA-seq (2nd platform)", Z=Z, X=best, y=y, n_used=Z.shape[1])


def score_in_cohort(eng, row, Zc, Xc, return_parts=False):
    """Rebuild one combination on a new cohort's miRNA features with the same formula (weights never refitted)."""
    sk, vk, fm = row.source, row.vector, row.formula
    feats = list(Zc.columns)
    t = eng.src[sk]
    key = (tuple(feats), sk)
    cache = eng.__dict__.setdefault("_cohort_tm", {})
    if key not in cache:
        tm = mb.TargetMap(feats, t, "a" if "a" in t.columns else None, lambda *_: None, sk)
        allg = pd.Index(sorted(set(t.gene)))
        cache[key] = (tm, allg, tm.matrix(allg))
    tm, allg, Aall = cache[key]
    v = eng.vec[vk]
    sel = allg.isin(v.index)
    genes = allg[sel]
    A0 = Aall[:, sel]
    X = (Xc.reindex(columns=Zc.columns).values if Xc is not None else Zc.values).astype(float)
    X = np.where(np.isfinite(X), X, np.nanmean(X))
    Lm = np.power(2.0, X - X.mean())
    Pab = Lm / Lm.mean()
    r = build_M(Zc.values, Pab, family_labels(feats, eng.family), A0, genes, v, fm, eng.k0, tm.degree_full)
    if r is None:
        return None
    M, sc, strata = r
    if return_parts:
        return M, sc, strata
    return M @ sc


def hedges_g_cols(S, y):
    """Hedges g for every column of S (cases y==1 vs controls y==0)."""
    a, b = S[y == 1], S[y == 0]
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(0, ddof=1) + (n2 - 1) * b.var(0, ddof=1)) / (n1 + n2 - 2))
    return (a.mean(0) - b.mean(0)) / sp * (1 - 3 / (4 * (n1 + n2) - 9))


# --------------------------------------------------------------------------------------------------
# input discovery
# --------------------------------------------------------------------------------------------------
def locate2(project, data_root, cfg1, log):
    c = dict(cfg1)
    tdir = os.path.join(project, "data", "targets")
    mtb, labels = [], {}
    for p in sorted(glob_any(tdir, ("*miRTarBase*", "*mirtarbase*", "*hsa_MTI*"))):
        m = re.search(r"v(\d+)", os.path.basename(p), re.I)
        lab = f"v{m.group(1)}" if m else os.path.splitext(os.path.basename(p))[0]
        if lab in labels.values():
            continue
        mtb.append(p)
        labels[p] = lab
    # the phase-1 file is always included, as the reference
    p1 = next((p for p in cfg1.get("mirtarbase_candidates", []) if os.path.exists(p)), None)
    if p1:
        mtb.insert(0, p1)
        labels[p1] = "phase1"
    c["mirtarbase_files"] = mtb
    c["mirtarbase_labels"] = labels
    c["reference_source"] = "mtb_phase1_strong" if p1 else f"mtb_{labels[mtb[0]]}_strong"
    tb = sorted(glob_any(tdir, ("*TarBase*", "*tarbase*")))
    c["tarbase"] = tb[0] if tb else ""
    sdir = os.path.join(project, "data", "screens")
    orcs = sorted(glob_any(sdir, ("*ORCS*",)))
    c["orcs"] = orcs[0] if orcs else ""
    cbdir = os.path.join(project, "data", "crisprbrain")
    c["crisprbrain_dir"] = cbdir
    c["extra_screen_files"] = [p for p in glob_any(sdir, ("*.csv", "*.csv.gz")) if "ORCS" not in p] + \
        [p for p in glob_any(cbdir, ("*.csv.gz", "*.csv")) if ".cache" not in p]
    dm = sorted(glob_any(os.path.join(project, "data", "essentiality"), ("*GeneEffect*.csv", "*CRISPRGeneEffect*")))
    c["depmap"] = dm[0] if dm else ""
    c["geo_dir"] = os.path.join(project, "data", "geo")
    c["smallrna_dir"] = os.path.join(project, "data", "synapse_smallrna")
    c["out_dir2"] = os.path.join(project, "results", "miRBurden_phase2")
    for k in ("mirtarbase_files", "tarbase", "orcs", "extra_screen_files", "depmap", "reference_source"):
        log(f"  {k}: {c[k]}")
    return c


def glob_any(d, pats):
    import glob
    out = []
    for p in pats:
        out += glob.glob(os.path.join(d, "**", p), recursive=True)
    return sorted(set(o for o in out if os.path.isfile(o)))


# --------------------------------------------------------------------------------------------------
# self-test (phase 2): parsers and max-T calibration
# --------------------------------------------------------------------------------------------------
def selftest2(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(3)
    res = {}
    # 1. TarBase-like parser
    p = os.path.join(out, "tb.tsv.gz")
    with gzip.open(p, "wt") as f:
        f.write("species\tmirna_name\tmirna_id\tgene_name\tgene_id\texperimental_method\ttissue\tcell_line\tcell_type\n")
        f.write("Homo sapiens\thsa-miR-21-5p\tMIMAT1\tPTEN\tENSG1\tLuciferase Reporter Assay\tBrain\tSH-SY5Y\tneuron\n")
        f.write("Homo sapiens\thsa-miR-21-5p\tMIMAT1\tPDCD4\tENSG2\tHITS-CLIP\tKidney\tHEK293\tNA\n")
        f.write("Mus musculus\tmmu-miR-21a-5p\tMIMAT2\tPten\tENSG3\tqPCR\tBrain\tNA\tNA\n")
    tb = load_tarbase(p, {}, log)
    res["tarbase_parser"] = bool(len(tb) == 2 and tb.set_index("gene").loc["PTEN", "low"] and tb.set_index("gene").loc["PTEN", "neural"]
                                 and tb.set_index("gene").loc["PDCD4", "high"])
    # 2. miRTarBase tiers + slash-combined names
    p = os.path.join(out, "mtb.csv")
    pd.DataFrame({"miRTarBase ID": ["M1", "M2", "M3"], "miRNA": ["hsa-miR-1237-5p/4488", "hsa-miR-21-5p", "hsa-miR-140-3p.1"],
                  "Species (miRNA)": ["Homo sapiens"] * 3, "Target Gene": ["FOXRED2", "PTEN", "SGSH"],
                  "Species (Target Gene)": ["Homo sapiens"] * 3,
                  "Experiments": ["CLIP-seq", "Luciferase reporter assay//Western blot", "HITS-CLIP"],
                  "Support Type": ["Functional MTI (Weak)", "Functional MTI", "Functional MTI (Weak)"]}).to_csv(p, index=False)
    mt = load_mirtarbase_tiers(p, log)
    res["mirtarbase_tiers"] = bool(set(mt.mkey) >= {"mir-1237-5p", "mir-4488", "mir-21-5p", "mir-140-3p"}
                                   and mt.set_index("gene").loc["PTEN", "reporter"] and mt.set_index("gene").loc["PTEN", "strong"]
                                   and not mt.set_index("gene").loc["SGSH", "strong"])
    # 3. DepMap reader
    p = os.path.join(out, "dm.csv")
    pd.DataFrame({"ModelID": ["A", "B"], "PTEN (5728)": [-0.1, -0.2], "RPL3 (6122)": [-2.0, -1.8]}).to_csv(p, index=False)
    dm = load_depmap(p, log)
    res["depmap_reader"] = bool(dm["RPL3"] > dm["PTEN"])
    # 4. ORCS archive
    p = os.path.join(out, "orcs.tar.gz")
    with tarfile.open(p, "w:gz") as tf:
        for sid in range(6):
            rows = ["#SCREEN_ID\tIDENTIFIER_ID\tIDENTIFIER_TYPE\tOFFICIAL_SYMBOL\tSCORE.1\tHIT"]
            for i in range(1200):
                hitv = "YES" if (i < 50) else "NO"
                rows.append(f"{sid}\t{i}\tENTREZ\tG{i}\t{-i}\t{hitv}")
            b = ("\n".join(rows) + "\n").encode()
            ti = tarfile.TarInfo(f"BIOGRID-ORCS-SCREEN_{sid}-1.screen.tab.txt")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        idx = "#SCREEN_ID\tCELL_LINE\tCELL_TYPE\tPHENOTYPE\n" + "\n".join(
            f"{s}\t{'iPSC-derived neuron' if s < 3 else 'HeLa'}\t{'Neuron' if s < 3 else 'Cervical'}\tviability" for s in range(6)) + "\n"
        b = idx.encode()
        ti = tarfile.TarInfo("BIOGRID-ORCS-ALL-homo_sapiens.index.tab.txt")
        ti.size = len(b)
        tf.addfile(ti, io.BytesIO(b))
    ov = load_orcs(p, log)
    res["orcs_reader"] = bool("orcs_generic" in ov and "orcs_neural" in ov and ov["orcs_generic"]["G1"] > ov["orcs_generic"]["G900"])
    # 5. GEO helpers
    sm = pd.DataFrame({"gsm": ["GSM1", "GSM2"], "title": ["Control 1", "AD 1"], "library": ["miRNA-SN01", "miRNA-SN03"]})
    res["geo_column_mapping"] = map_columns(["SN01", "SN03"], sm) == {"SN01": 0, "SN03": 1}
    # 6. max-T calibration in null worlds with correlated scores
    fw = []
    for w in range(60):
        n, K = 300, 150
        F = rng.normal(size=(n, 5))
        S = F @ rng.normal(size=(5, K)) + rng.normal(size=(n, K))
        y = (rng.random(n) < 0.5).astype(float)
        C = np.column_stack([np.ones(n), rng.normal(size=n)])
        z = mb.score_test_binary(y, C, S)
        mx = np.array([np.nanmax(np.abs(mb.score_test_binary(rng.permutation(y), C, S))) for _ in range(200)])
        padj = (1 + np.sum(mx[:, None] >= np.abs(z)[None, :], axis=0)) / 201
        fw.append(bool((padj < 0.05).any()))
    res["maxT_familywise_error"] = float(np.mean(fw))
    res["maxT_calibrated"] = bool(np.mean(fw) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 60) + 0.01)
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool))
    with open(os.path.join(out, "selftest_phase2.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"phase-2 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True, help="phase-1 config.json")
    b.add_argument("--project", required=True)
    args = ap.parse_args()
    if args.cmd == "selftest":
        log = mb.Log(os.path.join(args.out, "selftest_phase2.log"))
        r = selftest2(args.out, log)
        return 0 if r["passed"] else 2
    cfg1 = json.load(open(args.config))
    ov = os.path.join(args.project, "config_phase2_overrides.json")
    out_dir = os.path.join(args.project, "results", "miRBurden_phase2")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase2.log"))
    log(f"miRBurden phase 2 v{VERSION}")
    cfg = locate2(args.project, os.path.dirname(args.project), cfg1, log)
    if os.path.exists(ov):
        cfg.update(json.load(open(ov)))
        log(f"overrides: {ov}")
    with open(os.path.join(out_dir, "analysis_plan_phase2.json"), "w") as f:
        json.dump(dict(PLAN2, inputs={k: cfg[k] for k in ("mirtarbase_files", "tarbase", "orcs", "depmap",
                                                          "extra_screen_files", "reference_source")},
                       frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), f, indent=1)
    log("phase-2 plan frozen before outcomes are read: analysis_plan_phase2.json")
    return Engine(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
