#!/usr/bin/env python
"""
miRBurden phase 5: gene-group miRNA risk scores per individual (the user's design), in bulk tissue, in
deconvolved neuron-specific miRNA data, and in serum; every CRISPR weight file and every miRNA-target database.

The score, for individual i:
  1. x_im      = abundance of miRNA m in individual i (linear CPM; the deconvolved neuron level for neuron data)
  2. E_ig      = sum of x_im over the miRNAs m that target gene g          (target database T)
  3. R_ig      = w_g * E_ig                                                 (w_g = CRISPR survival weight from file W)
  4. Score_iS  = sum of R_ig over the genes g of gene group S               (gene groups from trusted databases)
Equivalently Score_iS = sum_m x_im * (sum over genes of S targeted by m of w_g): one matrix product per (T, W).

Weights: w_g = -(CRISPRbrain Gene Score), divided by its SD over genes (positive = knockdown kills cells = gene needed
for survival; negative = knockdown protects; ~0 = no effect; genes not in the screen contribute 0). DepMap: -mean
gene effect / SD. Gene groups: MSigDB Hallmark, KEGG, Reactome, GO Biological Process, Alzheimer gene lists
(DisGeNET, GWAS Catalog). Tests: partial correlation of the score with each outcome adjusting for fixed covariates
(age, sex, PMI; batch for NanoString), Fisher-z random-effects meta-analysis over independent cohorts, and a
competitive null (random gene groups of the same size and target degree: is THIS group special?).
Individual-level scores are written to results/private_phase5 (never zipped).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import io
import json
import multiprocessing as mp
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
from scipy import sparse, stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden2 as m2  # noqa: E402
import mirburden3 as p3  # noqa: E402
import mirburden3_core as c3  # noqa: E402
import mirburden4 as p4  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "5.0.0"
CT = ["neuron", "astrocyte", "microglia", "oligodendrocyte"]
COLLECTIONS = ["HALLMARK", "KEGG", "REACTOME", "GOBP", "ADGENES"]
STAT = ["r", "z", "p", "I2", "k", "n_pos", "z_comp", "p_comp"]
PLAN5 = {
    "version": VERSION, "seed": 20261215,
    "score": "Score_iS = sum_{g in S} w_g * sum_m x_im * T_mg  (x linear CPM; T binary target indicator; w CRISPR weight)",
    "x_scale": "linear abundance (CPM over expressed stem-level keys); neuron data: deconvolved neuron-level abundance",
    "weight": "w_g = -GeneScore / SD (CRISPRbrain), -mean gene effect / SD (DepMap); signed; missing genes = 0",
    "group_size": "sum (not mean): within a cohort the two differ by a constant, so every test is identical",
    "min_contributing_genes": 5,
    "gene_groups": "Hallmark (MSigDB 2020), KEGG, Reactome, GO-BP (10-500 genes), Alzheimer gene lists "
                   "(DisGeNET and GWAS Catalog Alzheimer terms, plus their union); identical groups removed",
    "data_types": {"bulk": "tissue miRNA as measured",
                   "neuron_TCA_snRNA": "TCA posterior neuron level, cell proportions measured by snRNA-seq (ROSMAP)",
                   "neuron_TCA_atlas": "TCA posterior neuron level, proportions estimated from the miRNA atlas (NNLS)",
                   "neuron_share_snRNA": "bulk amount split by expected cell shares (atlas profiles), snRNA proportions",
                   "neuron_share_atlas": "bulk amount split by expected cell shares, atlas-NNLS proportions",
                   "serum": "serum miRNA as measured"},
    "primary_neuron_data_type": "neuron_TCA_snRNA (measured proportions, no cross-platform reference); the others "
                                "are compared with it",
    "test": "partial correlation of the score with the outcome given covariates (ANCOVA for binary outcomes)",
    "covariates": {"ROSMAP NanoString": "age at death, sex, PMI, batch", "ROSMAP small RNA-seq": "age, sex, PMI",
                   "GEO brain": "none (small n)", "GSE120584 serum": "age, sex"},
    "meta": "DerSimonian-Laird on Fisher z over independent cohorts: ROSMAP_NS, ROSMAP_SEQ_new, GSE354056, "
            "GSE309036, GSE48552 (brain); GSE354056_serum, GSE120584 (serum). ROSMAP_SEQ_all reported only per cohort",
    "competitive_null": "per target database, random groups built from real groups by replacing each gene with a "
                        "random gene of the same target-degree decile; 400 per size bin; p_comp from |z_meta|",
    "primary_hypothesis": "target DB in {miRTarBase strong (newest), TarBase all} x neuron basal survival CRISPRi x "
                          "Hallmark+KEGG x AD vs control, data types bulk and neuron_TCA_snRNA; BH within each",
    "multiplicity_secondary": "BH within (target DB, weight, data type, outcome, collection)",
}
ENRICHR = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={}"
MSIGDB = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/{}.v2024.1.Hs.symbols.gmt"
LIBS = {
    "HALLMARK": [("enrichr", "MSigDB_Hallmark_2020"), ("msigdb", "h.all")],
    "KEGG": [("enrichr", "KEGG_2026"), ("enrichr", "KEGG_2021_Human"), ("msigdb", "c2.cp.kegg_legacy")],
    "REACTOME": [("enrichr", "Reactome_Pathways_2024"), ("enrichr", "Reactome_2022"), ("msigdb", "c2.cp.reactome")],
    "GOBP": [("enrichr", "GO_Biological_Process_2025"), ("enrichr", "GO_Biological_Process_2023"), ("msigdb", "c5.go.bp")],
}
AD_LIBS = ["DisGeNET", "GWAS_Catalog_2025", "GWAS_Catalog_2023"]
ATLAS = "GSE314790"
SERUM_BIG = "GSE120584"
UA = {"User-Agent": "miRBurden/5.0 (academic research)"}


# ======================================================================================================== downloads
def _get(url, timeout=300):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _save(url, dest, log, limit=3e9):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=600) as r:
            size = int(r.headers.get("Content-Length") or 0)
            if size > limit:
                log(f"  {os.path.basename(dest)}: {size / 1e9:.1f} GB, above the {limit / 1e9:.0f} GB limit; skipped")
                return False
            with open(dest + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
        os.replace(dest + ".part", dest)
        log(f"  downloaded {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"  could not download {url}: {e}")
        return False


def fetch_genesets(gdir, log):
    os.makedirs(os.path.join(gdir, "raw"), exist_ok=True)
    prov = []
    for coll, srcs in LIBS.items():
        out = os.path.join(gdir, f"{coll}.gmt")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            log(f"  {coll}.gmt present")
            continue
        for kind, lib in srcs:
            url = ENRICHR.format(lib) if kind == "enrichr" else MSIGDB.format(lib)
            raw = os.path.join(gdir, "raw", f"{lib}.txt")
            if _save(url, raw, log) and len(read_gmt(raw)) >= 10:
                with open(raw) as f, open(out, "w") as g:
                    g.write(f.read())
                prov.append(dict(collection=coll, library=lib, source=kind, url=url,
                                 n_sets=len(read_gmt(out)), date=_dt.date.today().isoformat()))
                break
            if os.path.exists(raw) and len(read_gmt(raw)) < 10:
                os.remove(raw)
        if not os.path.exists(out):
            log(f"  {coll}: no source reachable")
    out = os.path.join(gdir, "ADGENES.gmt")
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        lines, union = [], set()
        for lib in AD_LIBS:
            if lib.startswith("GWAS") and any(ln.startswith("GWAS_Catalog") for ln in lines):
                continue
            raw = os.path.join(gdir, "raw", f"{lib}.txt")
            if not _save(ENRICHR.format(lib), raw, log):
                continue
            for name, genes in read_gmt(raw).items():
                if re.search(r"alzheimer", name, re.I) and len(genes) >= 5:
                    lines.append(f"{lib}: {name}\t\t" + "\t".join(sorted(genes)))
                    union |= set(genes)
            prov.append(dict(collection="ADGENES", library=lib, source="enrichr", url=ENRICHR.format(lib),
                             n_sets=sum(ln.startswith(lib) for ln in lines), date=_dt.date.today().isoformat()))
        if lines:
            lines.append("Alzheimer genes, union of the lists above\t\t" + "\t".join(sorted(union)))
            with open(out, "w") as f:
                f.write("\n".join(lines) + "\n")
    if prov:
        p = os.path.join(gdir, "provenance.tsv")
        old = pd.read_csv(p, sep="\t") if os.path.exists(p) else pd.DataFrame()
        pd.concat([old, pd.DataFrame(prov)]).to_csv(p, sep="\t", index=False)


def _suppl_listing(gse, log):
    url = m2.geo_url(gse, "suppl", "")
    try:
        html = _get(url, 120).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        log(f"  {gse}: supplementary listing unavailable ({e})")
        return []
    return sorted(set(f for f in re.findall(r'href="([^"?/][^"]*)"', html) if not f.startswith("http")))


def fetch_geo_extra(geo_dir, log):
    for gse, rx, limit in ((ATLAS, r"\.(txt|tsv|csv)(\.gz)?$|\.xlsx$|_RAW\.tar$", 3e9),
                           (SERUM_BIG, r"\.(txt|tsv|csv)(\.gz)?$", 1e9)):
        d = os.path.join(geo_dir, gse)
        m2.fetch(m2.geo_url(gse, "matrix"), os.path.join(d, f"{gse}_series_matrix.txt.gz"), log)
        for f in _suppl_listing(gse, log):
            if re.search(rx, f, re.I) and not re.search(r"fastq|\.bam|\.bed|\.bw|\.wig|filelist", f, re.I):
                _save(m2.geo_url(gse, "suppl", f), os.path.join(d, f), log, limit)
    # platform table of the serum series if the series matrix does not carry miRNA names
    d = os.path.join(geo_dir, SERUM_BIG)
    mp_ = os.path.join(d, f"{SERUM_BIG}_series_matrix.txt.gz")
    if os.path.exists(mp_):
        gpl, ids = _series_platform_and_ids(mp_)
        if gpl and ids and np.mean([mb.looks_like_mirna(i) for i in ids[:200]]) < 0.5:
            stub = gpl[:-3] + "nnn"
            ok = _save(f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{stub}/{gpl}/annot/{gpl}.annot.gz",
                       os.path.join(d, f"{gpl}.annot.gz"), log)
            if not ok:
                _save(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=data",
                      os.path.join(d, f"{gpl}_platform.txt"), log)


def _series_platform_and_ids(path):
    gpl, ids, intab = None, [], False
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Series_platform_id"):
                gpl = line.rstrip().split("\t")[1].strip('"')
            elif line.startswith("!series_matrix_table_begin"):
                intab = True
                next(f)
            elif line.startswith("!series_matrix_table_end"):
                break
            elif intab:
                ids.append(line.split("\t", 1)[0].strip('"'))
                if len(ids) >= 400:
                    break
    return gpl, ids


# ======================================================================================================== gene sets
def read_gmt(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[0].strip():
                continue
            genes = {re.sub(r",.*$", "", g).strip().upper() for g in p[2:]}
            genes.discard("")
            if genes:
                out[p[0].strip()] = genes
    return out


def load_gene_sets(gdir, log):
    rows = []
    for coll in COLLECTIONS:
        p = os.path.join(gdir, f"{coll}.gmt")
        if not os.path.exists(p):
            log(f"  gene groups {coll}: file missing")
            continue
        lo, hi = (5, 3000) if coll == "ADGENES" else (10, 500)
        seen, n0 = set(), 0
        for name, genes in read_gmt(p).items():
            n0 += 1
            key = frozenset(genes)
            if not (lo <= len(genes) <= hi) or key in seen:
                continue
            seen.add(key)
            rows.append(dict(collection=coll, name=name, size=len(genes), genes=tuple(sorted(genes))))
        log(f"  gene groups {coll}: {sum(r['collection'] == coll for r in rows)} kept of {n0}")
    if not rows:
        raise RuntimeError(f"no gene-group files in {gdir}: download them (see the setup log) or copy the GMT files there")
    return pd.DataFrame(rows)


# ======================================================================================================== weights
def _norm_label(s):
    return re.sub(r"[\s_]+", "-", s.strip().lower())


def screen_meta(label):
    lo = label.lower()
    fam = "survival" if re.search(r"surviv|day-?\s?\d", lo) or lo == "depmap" else (
        "fitness" if re.search(r"hspc|t cell|cfse", lo) else "phenotype")
    mod = "CRISPRa" if "crispra" in lo else ("CRISPRn" if "crisprn" in lo or lo == "depmap" else "CRISPRi")
    cell = ("neuron" if re.search(r"neuron", lo) else "iPSC" if lo.startswith("ipsc") else
            "astrocyte" if "astrocyte" in lo else "microglia" if "microglia" in lo else
            "cancer cell lines" if lo == "depmap" else "other")
    return fam, mod, cell


def load_weights(cfg, log):
    files, seen = [], set()
    for f in list(cfg.get("crispr_files", [])) + sorted(cfg.get("extra_screen_files", [])):
        k = _norm_label(m2.screen_label(f))
        if k not in seen and os.path.exists(f):
            seen.add(k)
            files.append(f)
    scr = m2.load_screens_any(files, log)
    W, rows = {}, []
    for lab, t in scr.items():
        s = -t.score.astype(float)
        s.index = s.index.astype(str).str.upper()
        s = s.groupby(level=0).mean()
        sd = s.std()
        if not np.isfinite(sd) or sd == 0:
            continue
        W[lab] = s / sd
    if cfg.get("depmap") and os.path.exists(cfg["depmap"]):
        try:
            head = pd.read_csv(cfg["depmap"], nrows=2)
            gc = [c for c in head.columns if re.match(r"^\S+ \(\d+\)$", str(c))]
            d = pd.read_csv(cfg["depmap"], usecols=gc, dtype=np.float32)
            m = d.mean(axis=0, skipna=True)
            m.index = [re.sub(r" \(\d+\)$", "", c).upper() for c in m.index]
            m = -m.groupby(level=0).mean()
            W["DepMap"] = m / m.std()
        except Exception as e:  # noqa: BLE001
            log(f"DepMap not used: {e}")
    for lab, s in W.items():
        fam, mod, cell = screen_meta(lab)
        rows.append(dict(weight=lab, family=fam, modality=mod, cell=cell, n_genes=len(s),
                         n_abs_gt2=int((s.abs() > 2).sum()), top_needed=",".join(s.sort_values().index[-5:][::-1])))
    meta = pd.DataFrame(rows)
    prim = [k for k in W if re.fullmatch(r"glutamatergic[ _-]neuron-survival-crispri", k.strip().lower())]
    if not prim:
        cand = meta[(meta.family == "survival") & (meta.cell == "neuron") & (meta.modality == "CRISPRi")]
        prim = list(cand.sort_values("n_genes", ascending=False).weight[:1])
    if not prim:
        prim = list(meta.sort_values("n_genes", ascending=False).weight[:1])
    meta["primary"] = meta.weight == prim[0]
    log(f"CRISPR weights: {len(W)} files; primary = {prim[0]}")
    return W, meta, prim[0]


# ======================================================================================================== atlas
def _cell_class(s):
    s = str(s).lower()
    if re.search(r"olig2|oligodendro", s):
        return "oligodendrocyte"
    if re.search(r"gfap|astro", s):
        return "astrocyte"
    if re.search(r"iba1|aif1|microgli", s):
        return "microglia"
    if re.search(r"neun|neuron", s) and not re.search(r"neun\s*(-|neg|negative)|non-?neuron", s):
        return "neuron"
    return None


def _read_any(path):
    if re.search(r"\.xlsx$", path, re.I):
        return pd.read_excel(path, index_col=0)
    sep = "," if re.search(r"\.csv(\.gz)?$", path, re.I) else "\t"
    return pd.read_csv(path, sep=sep, index_col=0, low_memory=False)


def _orient_mirna_rows(d):
    ri = np.mean([mb.looks_like_mirna(i) for i in d.index[:300]]) if len(d.index) else 0
    ci = np.mean([mb.looks_like_mirna(c) for c in d.columns[:300]]) if len(d.columns) else 0
    if ci > ri:
        d = d.T
    d = d.loc[[mb.looks_like_mirna(i) for i in d.index]]
    return d.apply(pd.to_numeric, errors="coerce")


def load_atlas(geo_dir, log):
    """GSE314790: sorted human brain neurons / astrocytes / microglia / oligodendrocytes, small RNA-seq.
    Returns samples x miRNA (linear) and the cell class of every sample, or None."""
    d = os.path.join(geo_dir, ATLAS)
    mpath = os.path.join(d, f"{ATLAS}_series_matrix.txt.gz")
    if not os.path.exists(mpath):
        log("  atlas: series matrix missing")
        return None
    sm = m2.parse_series_matrix(mpath)
    txt = sm.astype(str).agg(" | ".join, axis=1)
    sm["cell_class"] = [next((c for c in (_cell_class(v) for v in r) if c), None) for r in sm.astype(str).values]
    log(f"  atlas: {len(sm)} samples; classes {sm.cell_class.value_counts(dropna=False).to_dict()}")
    best = None
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if f.endswith("_series_matrix.txt.gz") or not re.search(r"\.(txt|tsv|csv)(\.gz)?$|\.xlsx$", f, re.I):
            continue
        try:
            t = _orient_mirna_rows(_read_any(p))
        except Exception as e:  # noqa: BLE001
            log(f"  atlas: {f} unreadable ({e})")
            continue
        mp_ = m2.map_columns(t.columns, sm)
        score = (len(mp_), "count" in f.lower() or "raw" in f.lower(), not re.search(r"trf|norm|rpm|cpm", f, re.I))
        log(f"  atlas table {f}: {t.shape[0]} miRNA rows, {len(mp_)} of {t.shape[1]} columns matched to samples")
        if len(mp_) >= 8 and t.shape[0] >= 50 and (best is None or score > best[0]):
            best = (score, t[list(mp_)], mp_, f)
    if best is None:
        for f in sorted(os.listdir(d)):
            if not f.endswith("_RAW.tar"):
                continue
            cols = {}
            with tarfile.open(os.path.join(d, f)) as tf:
                for m in tf.getmembers():
                    gm = re.match(r"(GSM\d+)", os.path.basename(m.name))
                    if not (gm and m.isfile() and re.search(r"\.(txt|tsv|csv)(\.gz)?$", m.name, re.I)):
                        continue
                    raw = tf.extractfile(m).read()
                    if m.name.endswith(".gz"):
                        raw = gzip.decompress(raw)
                    sep = "," if re.search(r"\.csv", m.name) else "\t"
                    t = pd.read_csv(io.BytesIO(raw), sep=sep, index_col=0, low_memory=False)
                    t = t.loc[[mb.looks_like_mirna(i) for i in t.index]].apply(pd.to_numeric, errors="coerce")
                    if t.shape[1] == 0:
                        continue
                    cols[gm.group(1)] = t[t.sum().idxmax()].groupby(level=0).sum()
            if cols:
                t = pd.DataFrame(cols).fillna(0)
                mp_ = m2.map_columns(t.columns, sm)
                best = ((len(mp_), True, True), t[list(mp_)], mp_, f)
                log(f"  atlas: assembled {t.shape[1]} per-sample files from {f}")
    if best is None:
        log("  atlas: no usable miRNA table")
        return None
    _, t, mp_, f = best
    cls = pd.Series({c: sm.loc[mp_[c], "cell_class"] for c in t.columns})
    keep = cls.notna()
    A = t.loc[:, keep].T.fillna(0).astype(float)
    ct = cls[keep]
    ok = [c for c in CT if (ct == c).sum() >= 2]
    if "neuron" not in ok:
        log("  atlas: fewer than 2 neuron samples recognised; not used")
        return None
    log(f"  atlas used: {f}; {A.shape[0]} samples x {A.shape[1]} miRNAs; " + str(ct.value_counts().to_dict()))
    return dict(A=A, ct=ct.values, classes=ok, file=f, text=txt)


def atlas_reference(atl, canon):
    K = c3.to_keys(atl["A"], canon).fillna(0)
    cpm = K.div(K.sum(axis=1).replace(0, np.nan), axis=0) * 1e6
    ref = pd.DataFrame({c: cpm[atl["ct"] == c].mean() for c in atl["classes"]}).T
    return ref


def markers(ref, keys, n=25, min_cpm=10.0):
    R = ref[[k for k in keys if k in ref.columns]]
    out = []
    for c in R.index:
        oth = R.drop(index=c).mean()
        spec = np.log2((R.loc[c] + 1) / (oth + 1))
        spec = spec[R.loc[c] >= min_cpm].sort_values(ascending=False)
        out += list(spec.index[:n])
    return list(dict.fromkeys(out))


def nnls_props(X, ref, mk):
    sc = ref[mk].mean(axis=0).values
    sc = np.where(sc > 0, sc, 1.0)
    A = (ref[mk].values / sc).T
    B = X[mk].values / sc
    P = np.zeros((len(X), ref.shape[0]))
    for i in range(len(X)):
        p, _ = nnls(A, np.nan_to_num(B[i]))
        P[i] = p / p.sum() if p.sum() > 0 else np.nan
    return pd.DataFrame(P, index=X.index, columns=ref.index)


def tca_level(X, W, h):
    """TCA (Rahmani 2019) moment estimator: cell-type means mu (n.n.l.s. of X on W), cell-type variances sigma2 and
    residual variance tau2 (n.n.l.s. of squared residuals on W^2 and 1), then the posterior mean of the cell-type-h
    level of every individual and feature: mu_h + W_h sigma2_h / (sum_k W_k^2 sigma2_k + tau2) * residual."""
    X = np.asarray(X, float)
    W = np.asarray(W, float)
    n, m = X.shape
    k = W.shape[1]
    mu = np.zeros((k, m))
    s2 = np.zeros((k, m))
    t2 = np.zeros(m)
    D = np.column_stack([W ** 2, np.ones(n)])
    for j in range(m):
        mu[:, j] = nnls(W, X[:, j])[0]
    R = X - W @ mu
    for j in range(m):
        v = nnls(D, R[:, j] ** 2)[0]
        s2[:, j], t2[j] = v[:k], v[k]
    t2 = np.maximum(t2, 1e-6 * X.var(0) + 1e-12)
    den = (W ** 2) @ s2 + t2
    Z = mu[h] + W[:, [h]] * s2[h] / den * R
    return np.clip(Z, 0, None), mu, s2, t2


def share_level(X, W, ref, h):
    """Bulk amount of each miRNA split by the expected cell shares; returned per neuron (level, not amount):
    x_ij * ref_hj / sum_k p_ik ref_kj."""
    den = np.asarray(W) @ np.asarray(ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.asarray(X) * np.asarray(ref)[h] / den
    return np.nan_to_num(L, nan=0.0, posinf=0.0)


def sn_props4(props):
    if props is None:
        return None
    p = props.copy()
    out = pd.DataFrame(index=p.index)
    neu = [c for c in ("exc_neuron_prop", "inh_neuron_prop") if c in p]
    if not neu:
        return None
    out["neuron"] = p[neu].sum(axis=1, min_count=len(neu))
    for c, col in (("astrocyte", "ast_prop"), ("microglia", "mic_prop"), ("oligodendrocyte", "oli_prop")):
        out[c] = p[col] if col in p else 0.0
    s = out.sum(axis=1)
    out = out.div(s.where(s > 0), axis=0)
    return out[out.notna().all(axis=1)]


# ======================================================================================================== serum
def load_serum_big(geo_dir, canon, log):
    d = os.path.join(geo_dir, SERUM_BIG)
    mpath = os.path.join(d, f"{SERUM_BIG}_series_matrix.txt.gz")
    if not os.path.exists(mpath):
        log(f"  {SERUM_BIG}: series matrix missing")
        return None
    sm = m2.parse_series_matrix(mpath)
    rows, intab, header = [], False, None
    with gzip.open(mpath, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                intab = True
                header = [h.strip('"') for h in next(f).rstrip("\n").split("\t")]
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if intab:
                rows.append([v.strip('"') for v in line.rstrip("\n").split("\t")])
    T = pd.DataFrame(rows, columns=header).set_index(header[0]).apply(pd.to_numeric, errors="coerce")
    if T.shape[1] < 50:
        for f in sorted(os.listdir(d)):
            if f.endswith("_series_matrix.txt.gz") or not re.search(r"\.(txt|tsv|csv)(\.gz)?$", f):
                continue
            try:
                t = _orient_mirna_rows(_read_any(os.path.join(d, f)))
                if t.shape[1] > T.shape[1]:
                    T = t
                    log(f"  {SERUM_BIG}: values from {f}")
            except Exception:  # noqa: BLE001
                continue
    ids = list(T.index.astype(str))
    if np.mean([mb.looks_like_mirna(i) for i in ids[:300]]) < 0.5:
        names = {}
        for f in sorted(os.listdir(d)):
            if not re.search(r"GPL\d+(\.annot\.gz|_platform\.txt)$", f):
                continue
            opener = gzip.open if f.endswith(".gz") else open
            with opener(os.path.join(d, f), "rt", errors="replace") as fh:
                lines = fh.read().splitlines()
            b = next((i for i, ln in enumerate(lines) if ln.lower().startswith(("!platform_table_begin", "id\t"))), None)
            if b is None:
                continue
            if lines[b].startswith("!"):
                b += 1
            e = next((i for i in range(b, len(lines)) if lines[i].lower().startswith(("!platform_table_end",))), len(lines))
            tab = pd.read_csv(io.StringIO("\n".join(lines[b:e])), sep="\t", dtype=str)
            col = max(tab.columns[1:], key=lambda c: tab[c].astype(str).map(mb.looks_like_mirna).mean())
            names = dict(zip(tab[tab.columns[0]].astype(str), tab[col].astype(str)))
            log(f"  {SERUM_BIG}: probe names from {f} ({col})")
            break
        if not names:
            log(f"  {SERUM_BIG}: probe IDs are not miRNA names and no platform table was found; not used")
            return None
        T.index = [names.get(i, i) for i in ids]
        T = T.loc[[mb.looks_like_mirna(i) for i in T.index]].groupby(level=0).mean()
    v = T.values[np.isfinite(T.values)]
    lin = (2.0 ** T) if np.nanpercentile(v, 99) < 40 else T.clip(lower=0)
    smi = sm.set_index("gsm")
    cols = [c for c in lin.columns if c in smi.index]
    A = lin[cols].T
    meta = smi.loc[cols]
    dxcol = max(meta.columns, key=lambda c: meta[c].astype(str).str.contains(
        r"^(ad|nc|mci|dlb|vad|nph)\b|alzheimer|normal|control|lewy|vascular", case=False, regex=True).mean())
    raw = meta[dxcol].astype(str).str.lower()
    dx = np.select([raw.str.contains(r"\bmci\b|mild cognitive"), raw.str.contains(r"\bdlb\b|lewy"),
                    raw.str.contains(r"\bvad\b|vascular"), raw.str.contains(r"\bnph\b|hydroceph"),
                    raw.str.contains(r"\bad\b|alzheimer"), raw.str.contains(r"\bnc\b|normal|control")],
                   ["MCI", "DLB", "VaD", "NPH", "AD", "NC"], default="other")
    P = pd.DataFrame(index=A.index)
    P["dx5"] = dx
    for c in meta.columns:
        lc = c.lower()
        if lc.startswith("age"):
            P["age"] = c3.num(meta[c])
        elif lc in ("sex", "gender"):
            P["female"] = meta[c].astype(str).str.lower().str.startswith("f").astype(float).values
        elif "apoe" in lc:
            P["apoe4"] = meta[c].astype(str).map(
                lambda x: float(x.count("4")) if re.search(r"[/-]|e\d", x.lower()) else c3.num([x])[0]).values
    A.index = [f"{SERUM_BIG}:{i}" for i in A.index]
    P.index = A.index
    log(f"  {SERUM_BIG}: {A.shape[0]} serum samples x {A.shape[1]} miRNAs; diagnosis column '{dxcol}': "
        f"{pd.Series(dx).value_counts().to_dict()}")
    return dict(A=A, P=P)


# ======================================================================================================== statistics
def specs_for(P, y, braak, covs, extra=None):
    """Outcome list: (name, rows, y, C). Binary outcomes need >= 5 per class, continuous >= 10 individuals."""
    out = []
    n = len(y)

    def add(name, v, cov=()):
        v = np.asarray(v, float)
        m = np.isfinite(v)
        if P is not None:
            for c in cov:
                m &= np.isfinite(pd.to_numeric(P[c], errors="coerce").values.astype(float))
        u = np.unique(v[m])
        if len(u) < 2:
            return
        if set(u) <= {0.0, 1.0}:
            if min((v[m] == 0).sum(), (v[m] == 1).sum()) < 5:
                return
        elif m.sum() < 10:
            return
        if P is not None:
            C, _ = mb.design_matrix(P.loc[m], list(covs) + list(cov))
        else:
            C = np.ones((int(m.sum()), 1))
        if m.sum() - C.shape[1] - 2 < 3:
            return
        out.append((name, np.where(m)[0], v[m], C))

    if P is not None and "cogdx" in P:
        dx = P.dx.astype(str)
        add("AD_vs_CTRL", np.where(dx == "AD", 1.0, np.where(dx == "CTRL", 0.0, np.nan)))
        add("MCI_vs_CTRL", np.where(dx == "MCI", 1.0, np.where(dx == "CTRL", 0.0, np.nan)))
        add("stage_trend", dx.map({"CTRL": 0.0, "MCI": 1.0, "AD": 2.0}).astype(float).values)
        if "pathAD" in P:
            add("pathAD_vs_pathCTRL", P.pathAD.values)
        for c in ("braak", "cerad_path", "mmse_lv", "apoe4"):
            if c in P:
                add(c, P[c].values)
        if {"mmse_lv", "braak", "cerad_path"} <= set(P.columns):
            add("resilience_mmse_given_pathology", P.mmse_lv.values, cov=("braak", "cerad_path"))
    else:
        add("AD_vs_CTRL", y)
        if braak is not None:
            add("braak", braak)
    for name, v in (extra or {}).items():
        add(name, v)
    assert all(len(s[1]) <= n for s in out)
    return out


def prep_specs(specs):
    out = []
    for name, rows, y, C in specs:
        Q, _ = np.linalg.qr(C)
        yr = y - Q @ (Q.T @ y)
        ny = np.sqrt((yr ** 2).sum())
        if ny == 0:
            continue
        out.append(dict(name=name, rows=rows, Q=Q, yu=yr / ny, neff=len(rows) - (C.shape[1] - 1) - 3))
    return out


def partial_r(S, sp):
    Sm = S[sp["rows"]]
    Sr = Sm - sp["Q"] @ (sp["Q"].T @ Sm)
    den = np.sqrt((Sr ** 2).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (Sr.T @ sp["yu"]) / den
    return np.where(den > 1e-12 * (np.abs(Sm).max(0) + 1e-300), r, np.nan)


def meta_fisher(R, N):
    """R: k x K partial correlations, N: k effective n (n - q - 3). DerSimonian-Laird on Fisher z."""
    R = np.atleast_2d(np.asarray(R, float))
    N = np.asarray(N, float)
    Zf = np.arctanh(np.clip(R, -0.999999, 0.999999))
    v = (1.0 / np.maximum(N, 1.0))[:, None] * np.ones_like(Zf)
    ok = np.isfinite(Zf)
    w = np.where(ok, 1 / v, 0.0)
    Zf0 = np.where(ok, Zf, 0.0)
    k = ok.sum(0)
    sw = w.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fe = (w * Zf0).sum(0) / sw
        Q = (w * (Zf0 - fe) ** 2).sum(0)
        C = sw - (w ** 2).sum(0) / sw
        tau2 = np.where((k > 1) & (C > 0), np.maximum(0, (Q - (k - 1)) / C), 0.0)
        ws = np.where(ok, 1 / (v + tau2), 0.0)
        mu = (ws * Zf0).sum(0) / ws.sum(0)
        se = 1 / np.sqrt(ws.sum(0))
        z = mu / se
        I2 = np.where((k > 1) & (Q > 0), np.maximum(0, (Q - (k - 1)) / Q), 0.0)
    z = np.where(k > 0, z, np.nan)
    p = 2 * stats.norm.sf(np.abs(z))
    npos = np.where(ok, R > 0, False).sum(0)
    return dict(r=np.tanh(mu), z=z, p=p, I2=I2, k=k.astype(float), n_pos=npos.astype(float))


def random_sets(set_idx, degree, R, rng, bins=(5, 15, 25, 40, 65, 100, 160, 250, 10 ** 6)):
    """Random gene groups matched to real groups: a template group is drawn from the size bin and every gene is
    replaced by a random gene of the same target-degree decile (genes with >= 1 targeting miRNA only)."""
    U = np.where(degree > 0)[0]
    dec = np.zeros(len(degree), int) - 1
    q = np.quantile(degree[U], np.linspace(0, 1, 11)[1:-1])
    dec[U] = np.searchsorted(q, degree[U], side="right")
    pools = {d: U[dec[U] == d] for d in range(10)}
    real = [np.array([g for g in s if degree[g] > 0]) for s in set_idx]
    size = np.array([len(s) for s in real])
    rb = np.digitize(size, bins) - 1
    rand, rbin = [], []
    for b in range(len(bins) - 1):
        members = np.where(rb == b)[0]
        if len(members) == 0:
            continue
        for _ in range(R):
            t = real[rng.choice(members)]
            new = set()
            for g in t:
                pool = pools[dec[g]]
                for _try in range(5):
                    c = int(pool[rng.integers(len(pool))])
                    if c not in new:
                        new.add(c)
                        break
            rand.append(np.array(sorted(new)))
            rbin.append(b)
    return rand, np.array(rbin), rb


def sets_matrix(set_lists, G):
    rows, cols = [], []
    for i, s in enumerate(set_lists):
        rows += [i] * len(s)
        cols += list(s)
    return sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(set_lists), G))


def bh(p):
    return mb.bh(np.asarray(p, float))


# ======================================================================================================== grid worker
_G = {}


def _grid_job(args):
    ti, wi = args
    G = _G
    T, W = G["T"][ti], G["W"][wi]
    A = G["A"][T]
    w = G["w"][W]
    Aw = A * w[None, :]
    Sall = G["Sall"][T]
    M = np.asarray((Sall @ Aw.T).T, dtype=np.float64)
    gok = ((A.sum(0) > 0) & (w != 0)).astype(np.float32)
    ncon = np.asarray(Sall @ gok).ravel()
    K = G["K"]
    good = ncon >= G["min_contrib"]
    O = G["outcomes"]
    nC, nO = len(G["cv"]), len(O)
    Rcv = np.full((nC, nO, Sall.shape[0]), np.nan, np.float32)
    Ncv = np.full((nC, nO), np.nan)
    for ci, cv in enumerate(G["cv"]):
        S = cv["X"] @ M[cv["kidx"]]
        S[:, ~good] = np.nan
        for sp in cv["specs"]:
            oi = O.index(sp["name"])
            Rcv[ci, oi] = partial_r(np.nan_to_num(S), sp)
            Rcv[ci, oi, ~good] = np.nan
            Ncv[ci, oi] = sp["neff"]
    groups = G["groups"]
    meta = np.full((len(groups), nO, K, len(STAT)), np.nan, np.float32)
    rows = []
    rb_real, rb_rand = G["rb_real"][T], G["rb_rand"][T]
    for gi, (gname, members) in enumerate(groups.items()):
        for oi, on in enumerate(O):
            mem = [c for c in members if np.isfinite(Ncv[c, oi])]
            if not mem:
                continue
            mt = meta_fisher(Rcv[mem, oi], Ncv[mem, oi])
            zr, zx = mt["z"][:K], mt["z"][K:]
            zc, pc = np.full(K, np.nan), np.full(K, np.nan)
            for b in np.unique(rb_real):
                rz = zx[(rb_rand == b) & np.isfinite(zx)]
                ix = np.where(rb_real == b)[0]
                if len(rz) < 50:
                    continue
                zc[ix] = (zr[ix] - rz.mean()) / rz.std()
                pc[ix] = (1 + (np.abs(rz)[None, :] >= np.abs(zr[ix])[:, None]).sum(1)) / (1 + len(rz))
            for si, s in enumerate(STAT[:6]):
                meta[gi, oi, :, si] = mt[s][:K]
            meta[gi, oi, :, 6] = zc
            meta[gi, oi, :, 7] = np.where(np.isfinite(zr), pc, np.nan)
            # reproducibility between the two large independent ROSMAP cohorts (AD only)
            rep = rep_c = np.nan
            pair = G["pairs"].get(gname)
            if pair and on == "AD_vs_CTRL" and all(np.isfinite(Ncv[c, oi]) for c in pair):
                a, b_ = Rcv[pair[0], oi, :K], Rcv[pair[1], oi, :K]
                rep = c3.spearman(a, b_)[0]
                ac, bc = a.astype(float).copy(), b_.astype(float).copy()
                for b in np.unique(rb_real):
                    msk = rb_rand == b
                    ix = rb_real == b
                    ac[ix] -= np.nanmean(Rcv[pair[0], oi, K:][msk])
                    bc[ix] -= np.nanmean(Rcv[pair[1], oi, K:][msk])
                rep_c = c3.spearman(ac, bc)[0]
            for coll in G["colls"]:
                ix = G["coll_idx"][coll]
                p = meta[gi, oi, ix, 2].astype(float)
                pcmp = meta[gi, oi, ix, 7].astype(float)
                ok = np.isfinite(p)
                if not ok.any():
                    continue
                f1, f2 = bh(p), bh(pcmp)
                zz = meta[gi, oi, ix, 1].astype(float)
                j = int(np.nanargmin(np.where(ok, p, np.inf)))
                rows.append(dict(target_db=T, weight=W, data_type=gname, outcome=on, collection=coll,
                                 n_cohorts=len(mem), n_groups_tested=int(ok.sum()),
                                 n_fdr05=int(np.nansum(f1 < 0.05)), n_comp_fdr05=int(np.nansum(f2 < 0.05)),
                                 n_both=int(np.nansum((f1 < 0.05) & (f2 < 0.05))),
                                 lambda_gc=float(np.nanmedian(zz[ok] ** 2) / 0.4549),
                                 frac_positive=float(np.nanmean(zz[ok] > 0)),
                                 top_group=G["names"][ix[j]], top_r=float(meta[gi, oi, ix[j], 0]),
                                 top_z=float(zz[j]), top_p=float(p[j]), top_p_comp=float(pcmp[j]),
                                 rep_NS_vs_SEQnew=rep, rep_NS_vs_SEQnew_competitive=rep_c))
    out = dict(rows=rows, ncon=ncon[:K])
    np.savez_compressed(os.path.join(G["full_dir"], f"meta__{ti:02d}_{wi:02d}.npz"), meta=meta, ncon=ncon[:K])
    if (T, W) in G["keep"]:
        out.update(meta=meta, Rcv=Rcv[:, :, :K], Ncv=Ncv)
    return ti, wi, out


# ======================================================================================================== phase 5
class Phase5(p4.Phase4):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.rng = np.random.default_rng(PLAN5["seed"])
        self.FULL = os.path.join(self.PRIV, "full_meta")
        os.makedirs(self.FULL, exist_ok=True)
        self.summary["version"] = VERSION

    def step(self, name, fn):
        self.log(f"===== PHASE 5 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # ------------------------------------------------------------------------------------------------ inputs
    def load5(self):
        log, cfg = self.log, self.cfg
        super().load()
        for f in (os.path.join(self.T, "S1_gene_weights.tsv"),):
            if os.path.exists(f):
                os.remove(f)  # phase-4 vectors; phase 5 uses W0_crispr_weights.tsv
        if os.path.isdir(self.G) and not os.listdir(self.G):
            os.rmdir(self.G)
        self.W, self.Wmeta, self.Wprim = load_weights(cfg, log)
        self.tsv(self.Wmeta, "W0_crispr_weights.tsv")
        gs = load_gene_sets(cfg["geneset_dir"], log)
        self.gs = gs
        eng = self.eng
        newest = getattr(eng, "newest_mtb", None)
        strong = f"mtb_{newest}_strong" if newest and f"mtb_{newest}_strong" in self.sources else None
        if strong is None:
            strong = next((s for s in self.sources if s.endswith("_strong")), self.sources[0])
        self.T_safe = strong
        self.T_all = "tarbase_all" if "tarbase_all" in self.sources else next(
            (s for s in self.sources if s.endswith("_all")), self.sources[-1])
        self.T_main = list(dict.fromkeys([self.T_safe, self.T_all] + (["targetscan"] if "targetscan" in self.sources else [])))
        surv = list(self.Wmeta[self.Wmeta.family == "survival"].weight)
        self.W_main = list(dict.fromkeys([self.Wprim] + surv))
        self.primary = [(self.T_safe, self.Wprim), (self.T_all, self.Wprim)]
        log(f"target databases: {self.sources}; 'validated' = {self.T_safe}, 'all' = {self.T_all}")
        self.tsv(pd.DataFrame([dict(target_db=k, n_mirna=eng.src[k].mkey.nunique(), n_pairs=len(eng.src[k]),
                                    n_genes=eng.src[k].gene.nunique(), role=("validated (primary)" if k == self.T_safe else
                                    "all experimental (primary)" if k == self.T_all else ""))
                               for k in self.sources]), "T1_target_databases.tsv")
        # serum cohorts
        self.serum = []
        s1 = c3.serum_cohort(cfg, log)
        if s1 is not None:
            self.serum.append(dict(short="GSE354056_serum", A=s1["A"], P=None, y=s1["y"], donor=s1["donor"], extra={}))
        s2 = load_serum_big(cfg["geo_dir"], self.canon, log)
        if s2 is not None:
            P = s2["P"]
            d5 = P.dx5.values
            extra = {"MCI_vs_CTRL": np.where(d5 == "MCI", 1.0, np.where(d5 == "NC", 0.0, np.nan)),
                     "DLB_vs_CTRL": np.where(d5 == "DLB", 1.0, np.where(d5 == "NC", 0.0, np.nan)),
                     "VaD_vs_CTRL": np.where(d5 == "VaD", 1.0, np.where(d5 == "NC", 0.0, np.nan)),
                     "AD_vs_other_dementia": np.where(d5 == "AD", 1.0, np.where(np.isin(d5, ["DLB", "VaD"]), 0.0, np.nan))}
            if "apoe4" in P:
                extra["apoe4"] = P.apoe4.values
            y = np.where(d5 == "AD", 1.0, np.where(d5 == "NC", 0.0, np.nan))
            self.serum.append(dict(short=SERUM_BIG, A=s2["A"], P=P, y=y, donor=None, extra=extra,
                                   covs=[c for c in ("age", "female") if c in P]))
        for s in self.serum:
            K = c3.to_keys(s["A"], self.canon)
            kind = "counts" if s["short"].endswith("_serum") else "normalized"
            ex = c3.expressed_keys(K, kind)
            L = c3.logcpm(K)[ex]
            s["X"] = (2 ** L - 1).clip(lower=0)
        self.atlas = load_atlas(cfg["geo_dir"], log)

    # ------------------------------------------------------------------------------------------------ deconvolution
    def deconvolve(self):
        log = self.log
        self.cv = []
        dec = {}
        ref = atlas_reference(self.atlas, self.canon) if self.atlas else None
        self.ref = ref
        drows, prow = [], []
        for x in self.C:
            X = x["X"]
            base = dict(cohort=x["short"], P=x["P"], y=x["y"], braak=x.get("braak"), covs=x.get("covs", []),
                        indep=x["short"] in p4.PLAN4["independent_meta_set"], tissue="brain", indiv=x["indiv"])
            self.cv.append(dict(base, group="bulk", X=X))
            if x["short"] == "ROSMAP_SEQ_new":
                src = dec.get("ROSMAP_SEQ_all", {})
                for g, Xn in src.items():
                    rows = [i for i in X.index if i in Xn.index]
                    if len(rows) >= 30:
                        pos = [X.index.get_loc(i) for i in rows]
                        self.cv.append(self._subset(base, g, Xn.loc[rows], pos))
                continue
            out = {}
            props = None
            if x["short"].startswith("ROSMAP") and x["P"] is not None:
                props = sn_props4(mb.load_snrna_props(self.cfg.get("snrna_props"), x["P"], log))
            pref = None
            if ref is not None:
                mk = markers(ref, list(X.columns))
                if len(mk) >= 12:
                    pref = nnls_props(X, ref, mk)
                    prow.append(dict(cohort=x["short"], n_markers=len(mk),
                                     **{f"mean_{c}": float(pref[c].mean()) for c in pref.columns}))
                    if props is not None:
                        both = props.index.intersection(pref.index)
                        for c in props.columns:
                            if c in pref and len(both) >= 10:
                                rho = c3.spearman(pref.loc[both, c], props.loc[both, c])[0]
                                drows.append(dict(cohort=x["short"], check="atlas-NNLS vs snRNA proportion", cell=c,
                                                  n=len(both), spearman=rho))
            h = 0
            if props is not None:
                rows = [i for i in X.index if i in props.index]
                if len(rows) >= 40:
                    Wm = props.loc[rows, CT].values
                    Z, mu, s2, t2 = tca_level(X.loc[rows].values, Wm, h)
                    out["neuron_TCA_snRNA"] = pd.DataFrame(Z, index=rows, columns=X.columns)
                    if ref is not None:
                        self._tca_vs_atlas(drows, x["short"], "TCA (snRNA proportions)", mu, X.columns, ref)
                        cols = [k for k in X.columns if k in ref.columns]
                        R4 = ref.reindex(CT).fillna(0)[cols].values
                        out["neuron_share_snRNA"] = pd.DataFrame(share_level(X.loc[rows, cols].values, Wm, R4, h),
                                                                 index=rows, columns=cols)
            if pref is not None:
                Wm = pref.reindex(columns=CT).fillna(0).values
                ok = np.isfinite(Wm).all(1) & (Wm.sum(1) > 0)
                rows = list(X.index[ok])
                cols = [k for k in X.columns if k in ref.columns]
                R4 = ref.reindex(CT).fillna(0)[cols].values
                out["neuron_share_atlas"] = pd.DataFrame(share_level(X.loc[rows, cols].values, Wm[ok], R4, h),
                                                         index=rows, columns=cols)
                if len(rows) >= 40:
                    Z, mu, s2, t2 = tca_level(X.loc[rows].values, Wm[ok], h)
                    out["neuron_TCA_atlas"] = pd.DataFrame(Z, index=rows, columns=X.columns)
                    self._tca_vs_atlas(drows, x["short"], "TCA (atlas proportions)", mu, X.columns, ref)
            dec[x["short"]] = out
            for g, Xn in out.items():
                pos = [X.index.get_loc(i) for i in Xn.index]
                self.cv.append(self._subset(base, g, Xn, pos))
                drows.append(dict(cohort=x["short"], check="neuron data built", cell=g, n=len(Xn),
                                  spearman=np.nan, n_keys=Xn.shape[1]))
        for s in self.serum:
            P = s["P"]
            self.cv.append(dict(cohort=s["short"], group="serum", X=s["X"], P=P, y=s["y"], braak=None,
                                covs=s.get("covs", []), indep=True, tissue="serum", extra=s["extra"],
                                indiv=np.asarray(s["donor"]) if s["donor"] is not None else s["X"].index.values))
        self._cross_platform(drows)
        self.tsv(pd.DataFrame(drows), "D1_deconvolution_checks.tsv")
        self.tsv(pd.DataFrame(prow), "D2_atlas_proportions_by_cohort.tsv")
        self.dec = dec
        # outcome specs
        for cv in self.cv:
            cv["specs"] = prep_specs(specs_for(cv["P"], cv["y"], cv["braak"], cv["covs"], cv.get("extra")))
        rows = [dict(data_type=cv["group"], cohort=cv["cohort"], n=len(cv["X"]), n_mirna_keys=cv["X"].shape[1],
                     independent=cv["indep"], outcomes=",".join(s["name"] for s in cv["specs"])) for cv in self.cv]
        self.tsv(pd.DataFrame(rows), "C0_cohort_data_types.tsv")
        log(f"{len(self.cv)} cohort x data-type combinations")

    def _subset(self, base, g, Xn, pos):
        b = dict(base)
        P = base["P"]
        b.update(group=g, X=Xn, P=P.iloc[pos] if P is not None else None, y=np.asarray(base["y"])[pos],
                 braak=None if base["braak"] is None else np.asarray(base["braak"])[pos],
                 indiv=np.asarray(base["indiv"])[pos])
        return b

    def _tca_vs_atlas(self, drows, cohort, label, mu, keys, ref):
        cols = [k for k in keys if k in ref.columns]
        if len(cols) < 20:
            return
        ix = [list(keys).index(k) for k in cols]
        est = np.log2((mu[0, ix] + 1) / (mu[1:, ix].mean(0) + 1))
        atl = np.log2((ref.loc["neuron", cols].values + 1) / (ref.drop(index="neuron")[cols].mean().values + 1))
        drows.append(dict(cohort=cohort, check=f"{label}: neuron enrichment of miRNAs vs atlas", cell="neuron",
                          n=len(cols), spearman=c3.spearman(est, atl)[0]))

    def _cross_platform(self, drows):
        """Same individuals measured by NanoString and sequencing: per-miRNA agreement across individuals."""
        by = {(cv["cohort"], cv["group"]): cv for cv in self.cv}
        for g in ("bulk", "neuron_TCA_snRNA", "neuron_share_snRNA", "neuron_TCA_atlas", "neuron_share_atlas"):
            a, b = by.get(("ROSMAP_NS", g)), by.get(("ROSMAP_SEQ_all", g))
            if a is None or b is None:
                continue
            ia = pd.Series(range(len(a["X"])), index=np.asarray(a["indiv"]).astype(str))
            ib = pd.Series(range(len(b["X"])), index=np.asarray(b["indiv"]).astype(str))
            common = ia.index.intersection(ib.index)
            keys = [k for k in a["X"].columns if k in b["X"].columns]
            if len(common) < 20 or len(keys) < 10:
                continue
            XA = np.log2(a["X"].iloc[ia[common].values][keys].values + 1)
            XB = np.log2(b["X"].iloc[ib[common].values][keys].values + 1)
            rho = [c3.spearman(XA[:, j], XB[:, j])[0] for j in range(len(keys))]
            drows.append(dict(cohort="ROSMAP_NS vs ROSMAP_SEQ (same individuals)", check="per-miRNA agreement",
                              cell=g, n=len(common), n_keys=len(keys), spearman=float(np.nanmedian(rho))))

    # ------------------------------------------------------------------------------------------------ grid
    def prepare_grid(self):
        gs = self.gs
        GI = pd.Index(sorted(set().union(*map(set, gs.genes))))
        gpos = {g: i for i, g in enumerate(GI)}
        set_idx = [np.array(sorted(gpos[g] for g in s)) for s in gs.genes]
        keys_all = sorted(set().union(*[set(cv["X"].columns) for cv in self.cv]))
        kpos = {k: i for i, k in enumerate(keys_all)}
        G = dict(T=list(self.sources), W=list(self.W), K=len(gs), names=list(gs.name), colls=list(gs.collection.unique()),
                 coll_idx={c: np.where(gs.collection.values == c)[0] for c in gs.collection.unique()},
                 min_contrib=PLAN5["min_contributing_genes"], full_dir=self.FULL, A={}, Sall={}, rb_real={}, rb_rand={},
                 w={}, keep=set((t, w) for t in self.T_main for w in self.W_main))
        for W, s in self.W.items():
            G["w"][W] = s.reindex(GI).fillna(0).values.astype(np.float32)
        Sreal = sets_matrix(set_idx, len(GI))
        rows = []
        for T in self.sources:
            keys, genes, A = c3.stem_target_matrix(self.eng.src[T], self.canon, pd.Series(1.0, index=GI))
            full = np.zeros((len(keys_all), len(GI)), np.float32)
            gi = GI.get_indexer(genes)
            for r, k in enumerate(keys):
                if k in kpos:
                    full[kpos[k], gi] = A[r]
            G["A"][T] = full
            deg = full.sum(0)
            rand, rbin, rb = random_sets(set_idx, deg, int(self.cfg.get("n_random_per_bin", 400)), self.rng)
            G["Sall"][T] = sparse.vstack([Sreal, sets_matrix(rand, len(GI))]).tocsr()
            G["rb_real"][T], G["rb_rand"][T] = rb, rbin
            rows.append(dict(target_db=T, n_target_genes_in_groups=int((deg > 0).sum()), n_random_groups=len(rand)))
        self.tsv(pd.DataFrame(rows), "N0_random_groups.tsv")
        G["cv"] = [dict(X=cv["X"].values.astype(np.float64), kidx=np.array([kpos[k] for k in cv["X"].columns]),
                        specs=cv["specs"]) for cv in self.cv]
        O = []
        for cv in self.cv:
            for sp in cv["specs"]:
                if sp["name"] not in O:
                    O.append(sp["name"])
        G["outcomes"] = O
        groups = {}
        for i, cv in enumerate(self.cv):
            if cv["indep"]:
                groups.setdefault(cv["group"], []).append(i)
        G["groups"] = groups
        G["pairs"] = {}
        for g in groups:
            a = [i for i, cv in enumerate(self.cv) if cv["group"] == g and cv["cohort"] == "ROSMAP_NS"]
            b = [i for i, cv in enumerate(self.cv) if cv["group"] == g and cv["cohort"] == "ROSMAP_SEQ_new"]
            if a and b:
                G["pairs"][g] = (a[0], b[0])
        self.GI, self.keys_all, self.kpos, self.set_idx = GI, keys_all, kpos, set_idx
        _G.clear()
        _G.update(G)
        sz = pd.DataFrame(dict(collection=gs.collection, n_genes=gs["size"],
                               n_genes_targeted=[int((G["A"][self.T_all].sum(0)[s] > 0).sum()) for s in set_idx]))
        self.tsv(sz.groupby("collection").agg(n_groups=("n_genes", "size"), median_genes=("n_genes", "median"),
                                              median_targeted=("n_genes_targeted", "median")).reset_index(),
                 "G0_gene_groups.tsv")
        self.log(f"grid: {len(self.sources)} target DBs x {len(self.W)} weights x {len(gs)} gene groups x "
                 f"{len(self.cv)} cohort-data types x {len(O)} outcomes")

    def grid(self):
        self.prepare_grid()
        G = _G
        jobs = [(ti, wi) for ti in range(len(G["T"])) for wi in range(len(G["W"]))]
        nw = int(self.cfg.get("workers", max(1, min(32, (os.cpu_count() or 2) // 4))))
        rows, self.keep, done = [], {}, set()
        t0 = time.time()
        self.log(f"grid: {len(jobs)} target-DB x weight combinations on {nw} worker processes")
        if nw > 1:
            try:
                ctx = mp.get_context("fork")
                with ctx.Pool(nw) as pool:
                    for n, (ti, wi, out) in enumerate(pool.imap_unordered(_grid_job, jobs, chunksize=1)):
                        self._collect(ti, wi, out, rows)
                        done.add((ti, wi))
                        if n % 25 == 0:
                            self.log(f"  grid {n + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
            except Exception as e:  # noqa: BLE001
                self.log(f"  worker pool failed ({e}); the remaining combinations run in this process")
        for n, j in enumerate([j for j in jobs if j not in done]):
            ti, wi, out = _grid_job(j)
            self._collect(ti, wi, out, rows)
            if n % 25 == 0:
                self.log(f"  grid (serial) {n + 1} ({time.time() - t0:.0f}s)")
        Q1 = pd.DataFrame(rows)
        Q1 = Q1.merge(self.Wmeta[["weight", "family", "modality", "cell"]], on="weight", how="left")
        self.Q1 = Q1
        self.tsv(Q1, "Q1_all_combinations_summary.tsv.gz")
        self.ncon = getattr(self, "ncon", {})

    def _collect(self, ti, wi, out, rows):
        rows += out["rows"]
        T, W = _G["T"][ti], _G["W"][wi]
        self.ncon = getattr(self, "ncon", {})
        self.ncon[(T, W)] = out["ncon"]
        if "meta" in out:
            self.keep[(T, W)] = out

    # ------------------------------------------------------------------------------------------------ tables
    def tables(self):
        gs = self.gs
        groups = list(_G["groups"])
        O = _G["outcomes"]
        top, prim = [], []
        for (T, W), out in self.keep.items():
            meta = out["meta"]
            for gi, g in enumerate(groups):
                for oi, on in enumerate(O):
                    m = meta[gi, oi]
                    if not np.isfinite(m[:, 2]).any():
                        continue
                    d = pd.DataFrame(m, columns=STAT)
                    d.insert(0, "group_name", gs.name.values)
                    d.insert(0, "collection", gs.collection.values)
                    d["n_genes"] = gs["size"].values
                    d["n_contributing_genes"] = self.ncon[(T, W)]
                    d["fdr"] = np.nan
                    d["fdr_comp"] = np.nan
                    for c in d.collection.unique():
                        ix = d.collection == c
                        d.loc[ix, "fdr"] = bh(d.loc[ix, "p"].values)
                        d.loc[ix, "fdr_comp"] = bh(d.loc[ix, "p_comp"].values)
                    d.insert(0, "outcome", on)
                    d.insert(0, "data_type", g)
                    d.insert(0, "weight", W)
                    d.insert(0, "target_db", T)
                    d = d[np.isfinite(d.p)]
                    sel = (d.fdr_comp < 0.1) | ((d.fdr < 0.05) & (d.p_comp < 0.05)) | d.p.rank(method="first").le(25)
                    top.append(d[sel])
                    if (T, W) in self.primary:
                        prim.append(d)
        TOP = pd.concat(top) if top else pd.DataFrame()
        PR = pd.concat(prim) if prim else pd.DataFrame()
        self.tsv(TOP, "Q2_top_groups_main_combinations.tsv.gz")
        self.tsv(PR, "Q3_primary_combinations_all_groups.tsv.gz")
        self.PR = PR
        # confirmatory family
        rows = []
        for (T, W) in self.primary:
            for g in ("bulk", "neuron_TCA_snRNA"):
                d = PR[(PR.target_db == T) & (PR.weight == W) & (PR.data_type == g) & (PR.outcome == "AD_vs_CTRL")
                       & PR.collection.isin(["HALLMARK", "KEGG"])].copy()
                if not len(d):
                    continue
                d["fdr_family"] = bh(d.p.values)
                d["fdr_comp_family"] = bh(d.p_comp.values)
                rows.append(d.sort_values("p"))
        P1 = pd.concat(rows) if rows else pd.DataFrame()
        self.tsv(P1, "P1_primary_hypothesis_hallmark_kegg_AD.tsv")
        self.P1 = P1
        # per cohort, primary combinations
        rows = []
        for (T, W) in self.primary:
            out = self.keep.get((T, W))
            if out is None:
                continue
            for ci, cv in enumerate(self.cv):
                for oi, on in enumerate(O):
                    if on not in ("AD_vs_CTRL", "braak") or not np.isfinite(out["Ncv"][ci, oi]):
                        continue
                    r = out["Rcv"][ci, oi]
                    rows.append(pd.DataFrame(dict(target_db=T, weight=W, data_type=cv["group"], cohort=cv["cohort"],
                                                  independent=cv["indep"], outcome=on, collection=gs.collection.values,
                                                  group_name=gs.name.values, n_eff=out["Ncv"][ci, oi], r=r)))
        Q4 = pd.concat(rows) if rows else pd.DataFrame()
        Q4 = Q4[np.isfinite(Q4.r)] if len(Q4) else Q4
        self.tsv(Q4, "Q4_primary_per_cohort.tsv.gz")
        self.Q4 = Q4
        # which databases and screens work (AD, brain)
        q = self.Q1[(self.Q1.outcome == "AD_vs_CTRL")]
        agg = q.groupby(["data_type", "target_db", "weight", "family", "cell", "modality"]).agg(
            n_groups=("n_groups_tested", "sum"), n_fdr05=("n_fdr05", "sum"), n_comp_fdr05=("n_comp_fdr05", "sum"),
            n_both=("n_both", "sum"), lambda_gc=("lambda_gc", "median"),
            rep_NS_vs_SEQnew=("rep_NS_vs_SEQnew", "median"),
            rep_competitive=("rep_NS_vs_SEQnew_competitive", "median")).reset_index()
        self.tsv(agg.sort_values(["data_type", "n_both"], ascending=[True, False]), "Q5_database_and_screen_comparison_AD.tsv")
        self.Q5 = agg

    # ------------------------------------------------------------------------------------------------ baseline
    def mirna_baseline(self):
        """Per-miRNA AD effects (the classic analysis) and their reproducibility, for comparison with group scores."""
        rows, eff = [], []
        for cv in self.cv:
            sp = next((s for s in cv["specs"] if s["name"] == "AD_vs_CTRL"), None)
            if sp is None:
                continue
            L = np.log2(cv["X"].values + 1)
            r = partial_r(L, sp)
            eff.append(pd.DataFrame(dict(data_type=cv["group"], cohort=cv["cohort"], key=cv["X"].columns, r=r,
                                         n_eff=sp["neff"])))
        E = pd.concat(eff)
        self.tsv(E, "B1_per_mirna_AD_effects.tsv.gz")
        for g, d in E.groupby("data_type"):
            a = d[d.cohort == "ROSMAP_NS"].set_index("key").r
            b = d[d.cohort == "ROSMAP_SEQ_new"].set_index("key").r
            k = a.index.intersection(b.index)
            if len(k) >= 10:
                rows.append(dict(data_type=g, level="single miRNA", n_units=len(k),
                                 rep_NS_vs_SEQnew=c3.spearman(a[k], b[k])[0]))
        if hasattr(self, "Q5"):
            for (g, T, W), d in self.Q5.groupby(["data_type", "target_db", "weight"]):
                if (T, W) in self.primary:
                    rows.append(dict(data_type=g, level=f"gene-group score ({T} x {W})", n_units=int(d.n_groups.iloc[0]),
                                     rep_NS_vs_SEQnew=float(d.rep_NS_vs_SEQnew.iloc[0]),
                                     rep_competitive=float(d.rep_competitive.iloc[0])))
        self.tsv(pd.DataFrame(rows), "B2_reproducibility_single_mirna_vs_group_scores.tsv")
        self.B2 = pd.DataFrame(rows)

    # ------------------------------------------------------------------------------------------------ M for one combination
    def M_for(self, T, W, with_random=False):
        A = _G["A"][T]
        S = _G["Sall"][T] if with_random else _G["Sall"][T][: len(self.gs)]
        return np.asarray((S @ (A * _G["w"][W][None, :]).T).T, dtype=np.float64)

    def scores(self, cv, M):
        return cv["X"].values @ M[[self.kpos[k] for k in cv["X"].columns]]

    # ------------------------------------------------------------------------------------------------ drivers
    def drivers(self):
        rows = []
        if not len(getattr(self, "PR", [])):
            return
        for (T, W) in self.primary:
            M = self.M_for(T, W)
            for g in ("bulk", "neuron_TCA_snRNA", "serum"):
                d = self.PR[(self.PR.target_db == T) & (self.PR.weight == W) & (self.PR.data_type == g)
                            & (self.PR.outcome == "AD_vs_CTRL")].sort_values("p").head(25)
                for _, s in d.iterrows():
                    j = int(np.where((self.gs.name.values == s.group_name) & (self.gs.collection.values == s.collection))[0][0])
                    contrib = []
                    for cv in self.cv:
                        if cv["group"] != g or not cv["indep"]:
                            continue
                        y = np.asarray(cv["y"], float)
                        X = cv["X"]
                        m = M[[self.kpos[k] for k in X.columns], j]
                        sc = X.values @ m
                        if np.nanstd(sc) == 0 or min((y == 1).sum(), (y == 0).sum()) < 3:
                            continue
                        diff = (X.values[y == 1].mean(0) - X.values[y == 0].mean(0)) * m / np.std(sc)
                        contrib.append(pd.Series(diff, index=X.columns))
                    if not contrib:
                        continue
                    C = pd.concat(contrib, axis=1)
                    mean = C.mean(axis=1)
                    cons = (np.sign(C).eq(np.sign(mean), axis=0)).mean(axis=1)
                    tot = mean.sum()
                    for k in mean.abs().sort_values(ascending=False).index[:8]:
                        rows.append(dict(target_db=T, weight=W, data_type=g, collection=s.collection,
                                         group_name=s.group_name, group_z=s.z, mirna_key=k,
                                         contribution_sd_units=float(mean[k]),
                                         share_of_total=float(mean[k] / tot) if tot else np.nan,
                                         same_sign_fraction_of_cohorts=float(cons[k]), n_cohorts=C.shape[1]))
        self.tsv(pd.DataFrame(rows), "X1_driver_mirnas_top_groups.tsv")

    # ------------------------------------------------------------------------------------------------ mRNA
    def mrna(self):
        """Does a higher miRNA score of a gene group go with lower mRNA of the same genes in the same people?"""
        log = self.log
        rows, srows = [], []
        for cvi, cv in enumerate(self.cv):
            if cv["cohort"] not in ("ROSMAP_NS", "ROSMAP_SEQ_all") or cv["group"] not in ("bulk", "neuron_TCA_snRNA"):
                continue
            P = cv["P"]
            try:
                Ez, neur = m2.load_bulk(self.cfg, P.assign(individualID=P.individualID if "individualID" in P else P.index), log)
            except Exception as e:  # noqa: BLE001
                log(f"mRNA: bulk RNA-seq not usable for {cv['cohort']} ({e})")
                continue
            if Ez is None or len(Ez) < 40:
                continue
            pos = np.array([P.index.get_loc(i) for i in Ez.index])
            Pm = P.iloc[pos].copy()
            Pm["neuronal_content"] = neur
            Cm, _ = mb.design_matrix(Pm, [k for k in ("age_death", "female", "pmi") if k in Pm] + ["neuronal_content"])
            Q, _ = np.linalg.qr(Cm)
            gcol = pd.Index(Ez.columns)
            for (T, W) in self.primary:
                M = self.M_for(T, W, with_random=True)
                S = self.scores(cv, M)[pos]
                A = _G["A"][T]
                w = _G["w"][W]
                okg = (A.sum(0) > 0) & (w != 0)
                Sall = _G["Sall"][T]
                ei = gcol.get_indexer(self.GI)
                has = (ei >= 0) & okg
                E = np.zeros((len(pos), len(self.GI)))
                E[:, has] = Ez.values[:, ei[has]]
                cnt = np.asarray(Sall @ has.astype(np.float32)).ravel()
                Em = np.asarray((Sall @ E.T).T) / np.where(cnt > 0, cnt, np.nan)
                Sr = S - Q @ (Q.T @ S)
                Er = np.nan_to_num(Em) - Q @ (Q.T @ np.nan_to_num(Em))
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = (Sr * Er).sum(0) / np.sqrt((Sr ** 2).sum(0) * (Er ** 2).sum(0))
                r[cnt < 5] = np.nan
                K = len(self.gs)
                rr, rx = r[:K], r[K:]
                rb, rbx = _G["rb_real"][T], _G["rb_rand"][T]
                zc = np.full(K, np.nan)
                for b in np.unique(rb):
                    z = rx[(rbx == b) & np.isfinite(rx)]
                    if len(z) >= 30:
                        zc[rb == b] = (rr[rb == b] - z.mean()) / z.std()
                df = len(pos) - Cm.shape[1] - 1
                tt = rr * np.sqrt(df / np.clip(1 - rr ** 2, 1e-9, None))
                d = pd.DataFrame(dict(target_db=T, weight=W, data_type=cv["group"], cohort=cv["cohort"],
                                      collection=self.gs.collection.values, group_name=self.gs.name.values,
                                      n_individuals=len(pos), r_score_vs_mRNA=rr, p=2 * stats.t.sf(np.abs(tt), df),
                                      z_vs_random_groups=zc))
                rows.append(d[np.isfinite(d.r_score_vs_mRNA)])
                for c, dd in d.groupby("collection"):
                    srows.append(dict(target_db=T, weight=W, data_type=cv["group"], cohort=cv["cohort"], collection=c,
                                      n_groups=int(np.isfinite(dd.r_score_vs_mRNA).sum()),
                                      mean_r=float(np.nanmean(dd.r_score_vs_mRNA)),
                                      mean_r_random=float(np.nanmean(rx)),
                                      frac_negative=float(np.nanmean(dd.r_score_vs_mRNA < 0)),
                                      n_negative_p05=int(((dd.r_score_vs_mRNA < 0) & (dd.p < 0.05)).sum())))
        if rows:
            self.tsv(pd.concat(rows), "E1_score_vs_mRNA_per_group.tsv.gz")
        self.tsv(pd.DataFrame(srows), "E2_score_vs_mRNA_summary.tsv")

    # ------------------------------------------------------------------------------------------------ serum bridge
    def serum_bridge(self):
        b = next((cv for cv in self.cv if cv["cohort"] == "GSE354056" and cv["group"] == "bulk"), None)
        s = next((cv for cv in self.cv if cv["cohort"] == "GSE354056_serum"), None)
        if b is None or s is None:
            return
        try:
            donors_b = c3.geo_donors(self.cfg)
        except Exception as e:  # noqa: BLE001
            self.log(f"serum bridge: donors not available ({e})")
            return
        if len(donors_b) != len(b["X"]):
            self.log("serum bridge: donor list does not match the brain samples")
            return
        ib = pd.Series(range(len(donors_b)), index=donors_b)
        is_ = pd.Series(range(len(s["X"])), index=np.asarray(s["indiv"]).astype(str))
        common = ib.index.intersection(is_.index)
        if len(common) < 10:
            return
        rows = []
        for (T, W) in self.primary:
            M = self.M_for(T, W, with_random=True)
            SB = self.scores(b, M)[ib[common].values]
            SS = self.scores(s, M)[is_[common].values]
            rho = np.array([c3.spearman(SB[:, j], SS[:, j])[0] for j in range(SB.shape[1])])
            K = len(self.gs)
            rows.append(pd.DataFrame(dict(target_db=T, weight=W, collection=self.gs.collection.values,
                                          group_name=self.gs.name.values, n_donors=len(common),
                                          rho_brain_vs_serum=rho[:K],
                                          mean_rho_random_groups=float(np.nanmean(rho[K:])))))
        self.tsv(pd.concat(rows), "S1_brain_serum_same_donors.tsv.gz")

    # ------------------------------------------------------------------------------------------------ dimensionality
    def dimensionality(self):
        rows = []
        for (T, W) in self.primary:
            M = self.M_for(T, W)
            for cv in self.cv:
                S = self.scores(cv, M)
                sd = S.std(0)
                S = S[:, np.isfinite(S).all(0) & (sd > 1e-9 * (np.abs(S).mean(0) + 1e-300))]
                if S.shape[1] < 5:
                    continue
                Z = np.nan_to_num((S - S.mean(0)) / S.std(0))
                try:
                    ev = np.linalg.svd(Z, compute_uv=False) ** 2
                except np.linalg.LinAlgError:
                    ev = np.clip(np.linalg.eigvalsh(Z @ Z.T), 0, None)[::-1]
                cum = np.cumsum(ev) / ev.sum()
                rows.append(dict(target_db=T, weight=W, data_type=cv["group"], cohort=cv["cohort"], n_groups=S.shape[1],
                                 pc1_share=float(cum[0]), n_pcs_80=int(np.searchsorted(cum, 0.8) + 1),
                                 n_pcs_95=int(np.searchsorted(cum, 0.95) + 1)))
                if (T, W) == self.primary[0] and cv["group"] in ("bulk", "neuron_TCA_snRNA", "serum"):
                    pd.DataFrame(S, index=cv["X"].index).to_csv(
                        os.path.join(self.PRIV, f"scores__{cv['group']}__{cv['cohort']}.tsv.gz"), sep="\t",
                        compression="gzip")
        self.tsv(pd.DataFrame(rows), "Q6_score_dimensionality.tsv")

    # ------------------------------------------------------------------------------------------------ figures
    def figures5(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        q = self.Q1[(self.Q1.outcome == "AD_vs_CTRL") & self.Q1.collection.isin(["HALLMARK", "KEGG"])]
        for g in [x for x in ("bulk", "neuron_TCA_snRNA", "serum") if x in set(q.data_type)]:
            d = q[q.data_type == g].groupby(["target_db", "weight"]).n_both.sum().unstack()
            if d.empty:
                continue
            fig, ax = plt.subplots(figsize=(max(6, 0.28 * d.shape[1] + 3), 0.35 * d.shape[0] + 2))
            im = ax.imshow(d.values, aspect="auto", cmap="viridis")
            ax.set_xticks(range(d.shape[1]))
            ax.set_xticklabels(d.columns, rotation=90, fontsize=6)
            ax.set_yticks(range(d.shape[0]))
            ax.set_yticklabels(d.index, fontsize=7)
            ax.set_title(f"{g}: Hallmark+KEGG groups significant for AD (FDR<0.05 and competitive FDR<0.05)", fontsize=8)
            fig.colorbar(im, ax=ax, label="number of gene groups")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, f"F1_combinations_{g}.png"), dpi=150)
            plt.close(fig)
        if len(getattr(self, "Q4", [])):
            for (T, W) in self.primary[:1]:
                for g in ("bulk", "neuron_TCA_snRNA"):
                    d = self.PR[(self.PR.target_db == T) & (self.PR.weight == W) & (self.PR.data_type == g)
                                & (self.PR.outcome == "AD_vs_CTRL")].sort_values("p").head(15)
                    if not len(d):
                        continue
                    pc = self.Q4[(self.Q4.target_db == T) & (self.Q4.weight == W) & (self.Q4.data_type == g)
                                 & (self.Q4.outcome == "AD_vs_CTRL") & self.Q4.independent]
                    fig, ax = plt.subplots(figsize=(7, 0.42 * len(d) + 1.5))
                    cohorts = sorted(pc.cohort.unique())
                    for yi, (_, s) in enumerate(d.iterrows()):
                        for ci, c in enumerate(cohorts):
                            v = pc[(pc.cohort == c) & (pc.group_name == s.group_name) & (pc.collection == s.collection)].r
                            if len(v):
                                ax.plot(v.iloc[0], yi + 0.1 * (ci - len(cohorts) / 2), "o", ms=3, color=f"C{ci}",
                                        label=c if yi == 0 else None)
                        ax.plot(s.r, yi, "D", color="k", ms=5, label="meta" if yi == 0 else None)
                    ax.axvline(0, color="grey", lw=0.5)
                    ax.set_yticks(range(len(d)))
                    ax.set_yticklabels([f"{s.collection}: {s.group_name[:45]}" for _, s in d.iterrows()], fontsize=6)
                    ax.invert_yaxis()
                    ax.set_xlabel("partial correlation of the group score with AD")
                    ax.set_title(f"{g}, {T} x {W}", fontsize=8)
                    ax.legend(fontsize=6, loc="lower right")
                    fig.tight_layout()
                    fig.savefig(os.path.join(self.F, f"F2_top_groups_{g}.png"), dpi=150)
                    plt.close(fig)
        if hasattr(self, "B2") and len(self.B2):
            d = self.B2.dropna(subset=["rep_NS_vs_SEQnew"])
            fig, ax = plt.subplots(figsize=(7, 0.35 * len(d) + 1.5))
            lab = [f"{a} | {b}" for a, b in zip(d.data_type, d.level)]
            ax.barh(range(len(d)), d.rep_NS_vs_SEQnew, color="C0")
            ax.set_yticks(range(len(d)))
            ax.set_yticklabels([s[:70] for s in lab], fontsize=6)
            ax.set_xlabel("Spearman of AD effects, ROSMAP NanoString vs ROSMAP sequencing (different people)")
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "F3_reproducibility.png"), dpi=150)
            plt.close(fig)

    # ------------------------------------------------------------------------------------------------ report
    def report5(self):
        L = [f"# miRBurden phase 5 (v{VERSION})", "", "## Plan", "```", json.dumps(PLAN5, indent=1), "```", "",
             "## Steps", ""]
        L += [f"- {k}: {v}" for k, v in self.summary.get("steps", {}).items()]
        L += ["", f"Target databases: {', '.join(self.sources)}; validated = {self.T_safe}; all = {self.T_all}",
              f"Primary CRISPR weight: {self.Wprim}", ""]
        if len(getattr(self, "P1", [])):
            L += ["## Primary hypothesis (Hallmark + KEGG, AD vs control)", ""]
            for (T, W, g), d in self.P1.groupby(["target_db", "weight", "data_type"]):
                n1 = int((d.fdr_family < 0.05).sum())
                n2 = int(((d.fdr_family < 0.05) & (d.fdr_comp_family < 0.05)).sum())
                L.append(f"- {g}, {T} x {W}: {len(d)} groups; {n1} FDR<0.05; {n2} also beat random groups")
                for _, s in d.head(5).iterrows():
                    L.append(f"    - {s.collection} {s.group_name}: r {s.r:+.3f}, z {s.z:+.2f}, p {s.p:.2g}, "
                             f"p_comp {s.p_comp:.2g}, cohorts {int(s.k)} ({int(s.n_pos)} positive)")
        p = os.path.join(self.T, "D1_deconvolution_checks.tsv")
        if os.path.exists(p):
            d = pd.read_csv(p, sep="\t")
            L += ["", "## Deconvolution checks (no AD labels used)", ""]
            L += [f"- {r.cohort} | {r.check} | {r.cell}: n {r.n}, Spearman {r.spearman:+.2f}" for r in d.itertuples()
                  if np.isfinite(r.spearman)]
        if hasattr(self, "Q5"):
            L += ["", "## Which target database x CRISPR file gives AD signal that beats random groups (all collections)", ""]
            for g, d in self.Q5.groupby("data_type"):
                L.append(f"- {g}:")
                for r in d.sort_values("n_both", ascending=False).head(8).itertuples():
                    L.append(f"    - {r.target_db} x {r.weight}: {r.n_both} groups (FDR<0.05 and competitive FDR<0.05) "
                             f"of {r.n_groups}; median lambda {r.lambda_gc:.2f}")
        if len(getattr(self, "PR", [])):
            s = self.PR[(self.PR.data_type == "serum") & self.PR.outcome.isin(["AD_vs_CTRL", "DLB_vs_CTRL", "VaD_vs_CTRL"])]
            if len(s):
                L += ["", "## Serum (primary combinations)", ""]
                for (T, W, o), d in s.groupby(["target_db", "weight", "outcome"]):
                    d = d.sort_values("p")
                    L.append(f"- {o}, {T} x {W}: {int((d.fdr < 0.05).sum())} groups FDR<0.05, "
                             f"{int(((d.fdr < 0.05) & (d.fdr_comp < 0.05)).sum())} also beat random groups; top "
                             f"{d.collection.iloc[0]} {d.group_name.iloc[0]} (r {d.r.iloc[0]:+.3f}, p {d.p.iloc[0]:.2g})")
        p = os.path.join(self.T, "E2_score_vs_mRNA_summary.tsv")
        if os.path.exists(p) and os.path.getsize(p) > 5:
            d = pd.read_csv(p, sep="\t")
            L += ["", "## Do higher group scores go with lower mRNA of the same genes? (ROSMAP)", ""]
            L += [f"- {r.cohort} {r.data_type} {r.target_db} {r.collection}: mean r {r.mean_r:+.3f} (random groups "
                  f"{r.mean_r_random:+.3f}), {100 * r.frac_negative:.0f}% negative" for r in d.itertuples()]
        if hasattr(self, "B2"):
            L += ["", "## Reproducibility (NanoString vs sequencing, different people)", ""]
            L += [f"- {r.data_type} | {r.level}: {r.rep_NS_vs_SEQnew:+.2f}" for r in self.B2.itertuples()
                  if np.isfinite(r.rep_NS_vs_SEQnew)]
        with open(os.path.join(self.out, "REPORT_phase5.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        with open(os.path.join(self.out, "summary_phase5.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.load5()
        self.step("deconvolution", self.deconvolve)
        self.step("grid", self.grid)
        if hasattr(self, "Q1"):
            self.step("tables", self.tables)
            self.step("mirna_baseline", self.mirna_baseline)
            self.step("drivers", self.drivers)
            self.step("mrna", self.mrna)
            self.step("serum_bridge", self.serum_bridge)
            self.step("dimensionality", self.dimensionality)
            self.step("figures", self.figures5)
        self.step("report", self.report5)
        ok = all(not str(v).startswith("FAILED") for v in self.summary.get("steps", {}).values())
        return 0 if ok else 3


# ======================================================================================================== self-test
def selftest5(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(5)
    res = {}
    # 1. score = explicit four-step formula
    n, m, G = 30, 12, 60
    X = rng.lognormal(3, 1, (n, m))
    T = (rng.random((m, G)) < 0.2).astype(float)
    w = rng.normal(size=G)
    sets = [rng.choice(G, 8, replace=False) for _ in range(5)]
    explicit = np.zeros((n, 5))
    for i in range(n):
        for si, s in enumerate(sets):
            for g in s:
                explicit[i, si] += w[g] * sum(X[i, mm] * T[mm, g] for mm in range(m))
    S = sets_matrix([np.sort(s) for s in sets], G)
    M = np.asarray((S @ (T * w[None, :]).T).T)
    res["score_equals_formula"] = bool(np.allclose(X @ M, explicit))
    # 2. partial correlation test = OLS t of the outcome in score ~ outcome + covariates
    y = (rng.random(80) < 0.4).astype(float)
    C = np.column_stack([np.ones(80), rng.normal(size=(80, 2))])
    s = rng.normal(size=80) + 0.5 * y
    sp = prep_specs([("t", np.arange(80), y, C)])[0]
    r = partial_r(s[:, None], sp)[0]
    D = np.column_stack([C, y])
    b, rs, *_ = np.linalg.lstsq(D, s, rcond=None)
    sig2 = ((s - D @ b) ** 2).sum() / (80 - D.shape[1])
    tt = b[-1] / np.sqrt(sig2 * np.linalg.inv(D.T @ D)[-1, -1])
    res["partial_r_equals_ols_t"] = bool(abs(r * np.sqrt((80 - 4) / (1 - r ** 2)) - tt) < 1e-8)
    # 3. vectorised meta = reference implementation
    R = np.array([[0.2, 0.1], [0.05, -0.1], [0.3, np.nan]])
    N = np.array([100, 60, 30])
    mt = meta_fisher(R, N)
    ref = c3.re_meta(np.arctanh(R[:, 0]), 1 / np.sqrt(N))
    res["meta_matches_reference"] = bool(abs(mt["z"][0] - ref["z"]) < 1e-8 and mt["k"][1] == 2)
    # 4. composition confounding: AD lowers neuron proportion only -> bulk sees an effect, neuron levels do not
    n, m, k = 400, 60, 4
    ad = (rng.random(n) < 0.5).astype(float)
    pn = np.clip(0.45 - 0.12 * ad + rng.normal(0, 0.05, n), 0.1, 0.8)
    Wp = np.column_stack([pn, *(rng.dirichlet([2, 2, 2], n).T * (1 - pn))])
    mu = rng.lognormal(4, 1, (k, m))
    mu[0] *= rng.lognormal(0.8, 0.5, m)
    Zc = np.stack([mu[h] * rng.lognormal(0, 0.25, (n, m)) for h in range(k)])
    Zc[0][:, :10] *= np.exp(-0.5 * ad)[:, None]
    Xb = np.einsum("nk,knm->nm", Wp, Zc) * rng.lognormal(0, 0.05, (n, m))
    sp = prep_specs([("ad", np.arange(n), ad, np.ones((n, 1)))])[0]
    zb = partial_r(np.log2(Xb + 1), sp)
    Zt, *_ = tca_level(Xb, Wp, 0)
    zt = partial_r(np.log2(Zt + 1), sp)
    zs = partial_r(np.log2(share_level(Xb, Wp, mu, 0) + 1), sp)
    res["bulk_confounded_fraction_null_mirnas"] = float(np.mean(np.abs(zb[10:]) > 0.15))
    res["tca_confounded_fraction_null_mirnas"] = float(np.mean(np.abs(zt[10:]) > 0.15))
    res["share_confounded_fraction_null_mirnas"] = float(np.mean(np.abs(zs[10:]) > 0.15))
    res["tca_true_neuron_effect_mean_r"] = float(np.mean(zt[:10]))
    with np.errstate(invalid="ignore", divide="ignore"):
        truth = np.nanmedian([np.corrcoef(Zt[:, j], Zc[0][:, j])[0, 1] for j in range(m)])
        bulkc = np.nanmedian([np.corrcoef(Xb[:, j], Zc[0][:, j])[0, 1] for j in range(m)])
    res["median_corr_with_true_neuron_level_tca"] = float(truth)
    res["median_corr_with_true_neuron_level_bulk"] = float(bulkc)
    res["tca_tracks_true_neuron_level_better_than_bulk"] = bool(truth > bulkc)
    res["deconvolution_removes_composition"] = bool(res["tca_confounded_fraction_null_mirnas"] < 0.5 * res["bulk_confounded_fraction_null_mirnas"]
                                                    and res["share_confounded_fraction_null_mirnas"] < 0.5 * res["bulk_confounded_fraction_null_mirnas"]
                                                    and res["tca_true_neuron_effect_mean_r"] < -0.1)
    # 5. competitive null: one miRNA changes with AD, gene groups are random -> competitive p is roughly uniform
    n, m, G = 300, 40, 2000
    y = (rng.random(n) < 0.5).astype(float)
    X = rng.lognormal(3, 0.6, (n, m))
    X[:, 0] *= np.exp(0.6 * y)
    T = (rng.random((m, G)) < 0.08).astype(np.float32)
    T[0, :400] = 1
    w = rng.normal(size=G).astype(np.float32)
    deg = T.sum(0)
    real = [np.sort(rng.choice(G, int(sz), replace=False)) for sz in rng.integers(15, 80, 300)]
    rand, rbin, rb = random_sets(real, deg, 300, rng)
    Sall = sparse.vstack([sets_matrix(real, G), sets_matrix(rand, G)]).tocsr()
    M = np.asarray((Sall @ (T * w[None, :]).T).T)
    sp = prep_specs([("ad", np.arange(n), y, np.ones((n, 1)))])[0]
    r = partial_r(X @ M, sp)
    z = meta_fisher(r[None, :], np.array([sp["neff"]]))["z"]
    zr, zx = z[:300], z[300:]
    pc = np.full(300, np.nan)
    for b in np.unique(rb):
        rz = zx[rbin == b]
        ix = np.where(rb == b)[0]
        pc[ix] = (1 + (np.abs(rz)[None, :] >= np.abs(zr[ix])[:, None]).sum(1)) / (1 + len(rz))
    res["self_contained_fraction_p05"] = float(np.mean(2 * stats.norm.sf(np.abs(zr)) < 0.05))
    res["competitive_fraction_p05"] = float(np.nanmean(pc < 0.05))
    res["competitive_null_calibrated"] = bool(res["competitive_fraction_p05"] <= 0.10)
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool))
    with open(os.path.join(out, "selftest_phase5.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"phase-5 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


# ======================================================================================================== main
def locate5(project, cfg1, log):
    cfg = p3.locate3(project, cfg1, log)
    cfg["geneset_dir"] = os.path.join(project, "data", "genesets")
    return cfg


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
        log = mb.Log(os.path.join(args.out, "selftest_phase5.log"))
        return 0 if selftest5(args.out, log)["passed"] else 2
    if args.cmd == "fetch":
        log = mb.Log()
        log("gene groups:")
        fetch_genesets(os.path.join(args.project, "data", "genesets"), log)
        log("GEO atlas and serum series:")
        fetch_geo_extra(os.path.join(args.project, "data", "geo"), log)
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase5")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase5.log"))
    log(f"miRBurden phase 5 v{VERSION}")
    cfg = locate5(args.project, cfg1, log)
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_phase5")
    for ov in ("config_phase2_overrides.json", "config_phase5_overrides.json"):
        p = os.path.join(args.project, ov)
        if os.path.exists(p):
            cfg.update(json.load(open(p)))
            log(f"overrides: {p}")
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_phase5.json"), "w") as fh:
        json.dump(dict(PLAN5, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    log("phase-5 plan frozen before outcomes are read: analysis_plan_phase5.json")
    return Phase5(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
