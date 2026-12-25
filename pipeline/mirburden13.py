#!/usr/bin/env python
"""
miRBurden ROSMAP study, run 4 (v13): a data audit, fair (nested-tuned) comparisons and new scoring methods.

DATA
  NanoString: all 702 arrays of Synapse syn3387327 (ROSMAP_arraymiRNA.gct), mapped to people through the ROSMAP ID key
    (and biospecimen tables). Pre-specified nCounter QC on the array's own control probes: positive-control scaling factor
    in [0.3, 3]; positive-control linearity R^2 >= 0.95; content (top-100 miRNA) factor in [0.1, 10]; detected fraction and
    mean correlation with the other arrays not below median - 4 MAD; per-sample detection = above mean + 2 SD of the
    negative controls. Two arrays of one person: the one with the highest detected fraction is kept. The mapping is
    accepted only if the per-person Spearman with the earlier processed file (people in both) has a median >= 0.8 and
    >= 550 people are mapped; otherwise the processed file stays the main NanoString data. The processed file (525)
    is always analysed as a sensitivity cohort (NS_proc). Cartridge (sample-name suffix) is recorded as batch.
  Small RNA-seq: pre-specified miRNA sets, applied to the pathway scores and the single-miRNA models alike
    S0 all expressed miRNAs | S2 MirGeneDB families (the dataset's own MirGeneDB annotation) | S3 >= 10 reads in >= 90 %
    of people and median >= 10 CPM | S4 |Spearman| < 0.5 with library size (and RIN when recorded) + technical
    covariates | S5 positive cross-platform agreement (FDR < 0.10) in the people on both platforms (none of them is in the
    sequencing-only cohort) | S6 = S2 & S3 & S4 | S7 = S6 & S5. NanoString: S0, S2, S3 (detected in >= 50 % of people),
    S4 (cartridge as covariate), S5, S6 = S2 & S3.
  External cohorts: every GEO AD brain cohort (GSE354056, GSE309036, GSE48552), whatever its size. How the gain of the
    method depends on the number of people is analysed directly: learning curves (20 random splits; 20 to 300 training
    people; the same test people for every model) and the external cohorts' gains against their size.

SCORING (new)
  target dilution: T_mg / (targets of m)^alpha, alpha in {0.5, 1}, for every target database
  evidence-weighted targets: T_mg = log2(1 + records supporting the pair) x (1 + strong / low-throughput evidence)
  DATA weights: |t| of AD vs control mRNA differences among the TRAINING people of each fold (FDR < 0.05, else the 500
    largest), so no test person informs a weight; DATA_NS: the same from all NanoString people, used only in people
    who are not on NanoString (sequencing-only cohort, GEO)

MODELS (nested CV: every hyperparameter tuned in an inner 3-fold CV of each training fold)
  clinical | miRNAs | miRNAs restricted to those that enter the pathway scores (matched) | pathway scores |
  pathway-specific scores (shared axes removed) | miRNAs + pathways | late fusion (stacked miRNA, pathway, clinical
  models) | pathway-structured ridge (PSR: pathway scores with the miRNAs down-weighted by a tuned factor r; r = 0 is
  pathways only), each with and without clinical covariates; 15 learners (13 for continuous outcomes)
  paired DeLong (binary) / person bootstrap (continuous) for every comparison and learner; Wilcoxon over learners;
  5 x 10 repeated CV with the Nadeau-Bengio corrected t

SELECTION
  every combination (now with dilution and evidence-weighted targets) screened in NanoString only; the configurations
  examined in depth are frozen by a written rule before any sequencing-only or GEO result is computed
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
import time
import traceback
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden2 as m2  # noqa: E402
import mirburden3_core as c3  # noqa: E402
import mirburden5 as p5  # noqa: E402
import mirburden6 as p6  # noqa: E402
import mirburden7 as p7  # noqa: E402
import mirburden8 as p8  # noqa: E402
import mirburden9 as m9  # noqa: E402
import mirburden10 as m10  # noqa: E402
import mirburden11 as m11  # noqa: E402
from mirburden9 import cohort_scores, delong, summarise_cv  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "13.0.0"
SEED = 20261221
_R = m9._R
CURVE_N = (20, 40, 60, 80, 120, 160, 200, 250, 300)
CURVE_REPEATS = 20
CURVE_FAMS = ["clinical", "pathways + clinical", "miRNAs + clinical", "miRNAs (matched) + clinical", "PSR + clinical", "pathways", "miRNAs"]
MIN_KEYS = 30
TUNED_TASKS = ("AD_vs_CTRL", "pathAD_vs_pathCTRL", "mmse_lv")
CORE13 = ["LR_L2", "ElasticNet", "LDA_shrink", "SVM_linear", "RF", "XGBoost", "Stacking"]
FAMS = {
    "clinical": (["cl"], None),
    "miRNAs": (["mi"], None), "miRNAs + clinical": (["mi", "cl"], None),
    "miRNAs (matched)": (["mm"], None), "miRNAs (matched) + clinical": (["mm", "cl"], None),
    "pathways": (["pw"], None), "pathways + clinical": (["pw", "cl"], None),
    "specific pathways": (["sp"], None), "specific pathways + clinical": (["sp", "cl"], None),
    "miRNAs + pathways": (["mi", "pw"], None), "miRNAs + pathways + clinical": (["mi", "pw", "cl"], None),
    "Fusion": (["mi", "pw"], "fusion"), "Fusion + clinical": (["mi", "pw", "cl"], "fusion"),
    "PSR": (["pw", "mi"], "psr"), "PSR + clinical": (["pw", "mi", "cl"], "psr"),
}
BLOCKS = {"clinical": ["clinical"], "miRNAs": ["miRNAs", "miRNAs + clinical"],
          "miRNAs (matched)": ["miRNAs (matched)", "miRNAs (matched) + clinical"],
          "pathways": ["pathways", "pathways + clinical"], "specific pathways": ["specific pathways", "specific pathways + clinical"],
          "miRNAs + pathways": ["miRNAs + pathways", "miRNAs + pathways + clinical"],
          "integrated": ["Fusion", "Fusion + clinical", "PSR", "PSR + clinical"]}
PAIRS = [("pathways + clinical", "clinical"), ("miRNAs + clinical", "clinical"),
         ("pathways + clinical", "miRNAs + clinical"), ("pathways", "miRNAs"),
         ("pathways + clinical", "miRNAs (matched) + clinical"), ("pathways", "miRNAs (matched)"),
         ("specific pathways + clinical", "miRNAs + clinical"), ("specific pathways + clinical", "pathways + clinical"),
         ("miRNAs + pathways + clinical", "miRNAs + clinical"), ("miRNAs + pathways", "miRNAs")]
SINGLE_PAIRS = [("Fusion + clinical", "miRNAs + clinical"), ("Fusion + clinical", "pathways + clinical"),
                ("PSR + clinical", "miRNAs + clinical"), ("PSR + clinical", "pathways + clinical"),
                ("Fusion", "miRNAs"), ("PSR", "miRNAs"), ("Fusion", "pathways"), ("PSR", "pathways")]
PLAN13 = {
    "version": VERSION, "seed": SEED,
    "nanostring": "all 702 arrays mapped through the ROSMAP ID key; nCounter QC (positive scaling 0.3-3, linearity R2 >= 0.95, "
                  "content factor 0.1-10, detected fraction and correlation >= median - 4 MAD); duplicate arrays: highest "
                  "detected fraction; accepted if per-person Spearman with the processed file has median >= 0.8 and >= 550 "
                  "people map; processed file (525) analysed as sensitivity cohort NS_proc",
    "sequencing_versions": "S0 all; S2 MirGeneDB; S3 >= 10 reads in >= 90 % and median >= 10 CPM; S4 |rho| < 0.5 with library "
                           "size / RIN + technical covariates; S5 cross-platform rho > 0 FDR < 0.10 (overlap people only); "
                           "S6 = S2 & S3 & S4; S7 = S6 & S5; versions with < 30 miRNAs are not analysed",
    "external_cohorts": "every GEO AD brain cohort, whatever its size; models trained on ROSMAP and applied unchanged",
    "sample_size": "learning curves: 20 random person-level splits (30 % test, fixed per split), training sets of 20-300 people drawn from "
                   "the rest, stratified; tuned ridge-logistic and elastic net; the gain of pathways over single miRNAs and over clinical "
                   "data modelled against log2(training size) with a bootstrap over splits; external cohorts: gain against test size",
    "new_scoring": "target dilution alpha 0.5 / 1; evidence-weighted targets; DATA weights from training-fold mRNA only; "
                   "DATA_NS from NanoString people, used only in people not on NanoString",
    "models": "nested-tuned learners (inner 3-fold); families clinical, miRNAs, matched miRNAs, pathways, specific pathways, "
              "miRNAs + pathways, late fusion, pathway-structured ridge; +/- clinical",
    "frozen_selection": "pre-specified: ROSMAP primary, ROSMAP reference, newest miRTarBase (all evidence) x KEGG x UNIFORM x SUM; "
                        "NanoString-only screen: best overall, best with target dilution, best with evidence-weighted targets, "
                        "best without a disease gene list; DATA and DATA_NS weights on the best overall (T, collection, method)",
    "tests": "paired DeLong / bootstrap per learner, Wilcoxon over learners, 5 x 10 corrected t, label permutations",
}


def _run(name, args):
    try:
        fn = globals().get(name) or getattr(m11, name, None) or getattr(m10, name, None) or getattr(m9, name)
        return fn(args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR {name} {args}: {e!r} | {traceback.format_exc()[-900:]}"


def _job_any13(args):
    fname, a = args
    return _run(fname, a)


def _q(*a, **k):
    return None


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.@+-]", "_", str(s))


# ======================================================================================================== NanoString audit
POS_CONC = {"A": 128.0, "B": 32.0, "C": 8.0, "D": 2.0, "E": 0.5, "F": 0.125}


def read_gct(path):
    t = pd.read_csv(path, sep="\t", skiprows=2, low_memory=False)
    t = t.set_index(t.columns[0])
    t = t.drop(columns=[c for c in t.columns if str(c).lower() == "description"], errors="ignore")
    t.index = t.index.astype(str)
    return t.apply(pd.to_numeric, errors="coerce")


def _robust_z(v):
    v = np.asarray(v, float)
    med = np.nanmedian(v)
    mad = 1.4826 * np.nanmedian(np.abs(v - med))
    return (v - med) / (mad if mad > 0 else (np.nanstd(v) or 1.0))


def ns_qc(t):
    """t: probes x arrays. -> (normalized miRNA x arrays, detected bool frame, per-array QC table, notes)."""
    isn = np.array([mb.looks_like_mirna(i) for i in t.index])
    mir, ctrl = t.loc[isn], t.loc[~isn]
    posr = [i for i in ctrl.index if re.search(r"pos", i, re.I) and not re.search(r"neg", i, re.I)]
    negr = [i for i in ctrl.index if re.search(r"neg", i, re.I)]
    v = mir.values[np.isfinite(mir.values)]
    raw = bool(len(v)) and float(np.mean(np.abs(v - np.round(v)) < 1e-6)) > 0.95 and float(np.nanmin(v)) >= 0
    Q = pd.DataFrame(index=t.columns)
    notes = dict(probes=len(t), mirna_probes=int(isn.sum()), positive_controls=len(posr), negative_controls=len(negr),
                 raw_counts=raw)
    pf = pd.Series(1.0, index=t.columns)
    if raw and len(posr) >= 3:
        P = ctrl.loc[posr].clip(lower=1)
        gm = np.exp(np.log(P).mean(0))
        pf = gm.mean() / gm
        Q["pos_factor"] = pf
        conc = {}
        for r in posr:
            m = re.search(r"pos[^a-z]*([a-f])(?![a-z])", r, re.I) or re.search(r"\(([\d.]+)\)", r)
            if m and m.group(1).upper() in POS_CONC:
                conc[r] = POS_CONC[m.group(1).upper()]
            elif m:
                try:
                    conc[r] = float(m.group(1))
                except ValueError:
                    pass
        if len(conc) >= 4:
            x = np.log(np.array(list(conc.values())))
            Y = np.log(ctrl.loc[list(conc)].clip(lower=1).values)
            Q["linearity_r2"] = [stats.pearsonr(x, Y[:, j])[0] ** 2 if np.std(Y[:, j]) > 0 else np.nan for j in range(Y.shape[1])]
    norm = mir * pf
    if raw and len(negr) >= 2:
        N = ctrl.loc[negr] * pf
        thr = N.mean(0) + 2 * N.std(0)
        Q["negative_threshold"] = thr
        det = norm.gt(thr, axis=1)
        e = [r for r in posr if re.search(r"pos[^a-z]*e(?![a-z])", r, re.I)]
        if e:
            Q["lod_ok"] = (ctrl.loc[e[0]] * pf > thr).values
    else:
        det = norm > np.nanpercentile(norm.values, 5)
    Q["detected_fraction"] = det.mean(0)
    if raw:
        top = norm.mean(1).sort_values().index[-min(100, len(norm)):]
        gm2 = np.exp(np.log(norm.loc[top].clip(lower=1)).mean(0))
        cf = gm2.mean() / gm2
        Q["content_factor"] = cf
        final = norm * cf
    else:
        final = norm
    L = np.log2(final.clip(lower=0) + 1) if raw else final
    R = L.rank(axis=0)
    Cm = np.corrcoef(R.T.values)
    mc = (np.nansum(Cm, 1) - 1) / max(Cm.shape[0] - 1, 1)
    Q["mean_correlation"] = mc
    Q["correlation_z"] = _robust_z(mc)
    Q["detected_z"] = _robust_z(Q.detected_fraction.values)
    why = pd.Series("", index=t.columns)
    if "pos_factor" in Q:
        why[(Q.pos_factor < 0.3) | (Q.pos_factor > 3)] += "positive scaling; "
    if "linearity_r2" in Q:
        why[Q.linearity_r2 < 0.95] += "positive linearity; "
    if "content_factor" in Q:
        why[(Q.content_factor < 0.1) | (Q.content_factor > 10)] += "content factor; "
    why[Q.detected_z < -4] += "detected fraction; "
    why[Q.correlation_z < -4] += "correlation outlier; "
    Q["qc_fail_reason"] = why.str.rstrip("; ")
    Q["qc_pass"] = Q.qc_fail_reason == ""
    return final, det, Q, notes


def idkey_tables(project, cfg):
    cands = list(cfg.get("rosmap_idkey_files") or [])
    cands += glob.glob(os.path.join(project, "data", "rosmap_omics", "idkey", "*"))
    home = os.path.expanduser("~")
    cands += [os.path.join(home, "mithra_ad", "data", "raw", "synapse", "ROSMAP_IDkey.csv"),
              os.path.join(home, "admeta", "data", "raw", "synapse", "rosmap_idkey.csv")]
    cands += glob.glob(os.path.join(project, "data", "rosmap_omics", "biospecimen", "*"))
    out, used = [], []
    for f in dict.fromkeys(cands):
        if not os.path.isfile(f):
            continue
        try:
            t = m9._read_any(f)
            if t.shape[1] >= 2 and t.shape[0] >= 20:
                out.append(t.astype(str))
                used.append(f)
        except Exception:  # noqa: BLE001
            pass
    return out, used


def make_resolver(clin, tables):
    """Sample name -> individualID through individualID, projid and any sample/specimen column of the ID tables; a second
    pass matches names without the cartridge suffix when that is unique."""
    base = m11._resolver(clin, tables)
    norm = m10._norm
    ind = {norm(i): i for i in clin.individualID.astype(str)}
    pj = {norm(re.sub(r"\.0$", "", p)).lstrip("0"): i for p, i in zip(clin.projid.astype(str), clin.individualID.astype(str))} \
        if "projid" in clin else {}
    strip = {}
    for t in tables:
        ci = next((c for c in t.columns if norm(c) in ("individualid", "individual")), None)
        cp = next((c for c in t.columns if norm(c) == "projid"), None)
        for c in t.columns:
            if c in (ci, cp) or not re.search(r"mirna|specimen|sample|array|id", c, re.I):
                continue
            for r, v in enumerate(t[c].astype(str)):
                who = (ind.get(norm(t[ci].iloc[r])) if ci else None) or \
                      (pj.get(norm(re.sub(r"\.0$", "", str(t[cp].iloc[r]))).lstrip("0")) if cp else None)
                if who:
                    s = norm(re.sub(r"_\d+[a-z]$", "", v, flags=re.I))
                    strip.setdefault(s, set()).add(who)

    def resolve(s):
        w = base(s)
        if w:
            return w
        h = strip.get(norm(re.sub(r"_\d+[a-z]$", "", str(s), flags=re.I)))
        return next(iter(h)) if h and len(h) == 1 else None
    return resolve


def _mir_norm(n):
    return re.sub(r"^(hsa|mmu|rno)-", "", str(n).strip().lower())


def ns_audit(project, cfg, log, out_tables=None):
    """Full NanoString set: QC, normalization, mapping, verification against the processed file. -> info dict."""
    nd = os.path.join(project, "data", "rosmap_omics", "nanostring")
    gcts = sorted(glob.glob(os.path.join(nd, "**", "*.gct"), recursive=True))
    info = dict(use_full=False, reason="", matrix=None, meta=None, tables={})
    if not gcts:
        info["reason"] = "no GCT file in data/rosmap_omics/nanostring"
        log(f"  NanoString audit: {info['reason']}")
        return info
    t = read_gct(gcts[0])
    final, det, Q, notes = ns_qc(t)
    clin = pd.read_csv(cfg["clinical"], dtype=str, low_memory=False)
    clin.columns = [str(c).replace("\ufeff", "").strip() for c in clin.columns]
    tabs, used = idkey_tables(project, cfg)
    resolve = make_resolver(clin, tabs)
    Q["individualID"] = [resolve(c) for c in Q.index]
    Q["cartridge"] = [(re.search(r"_(\d+[A-Za-z])$", c).group(1) if re.search(r"_(\d+[A-Za-z])$", c) else "") for c in Q.index]
    Q["mapped"] = Q.individualID.notna()
    ok = Q[Q.mapped & Q.qc_pass].copy()
    ok["rank"] = ok.groupby("individualID").detected_fraction.rank(ascending=False, method="first")
    Q["duplicate_array"] = Q.individualID.notna() & Q.individualID.duplicated(keep=False)
    Q["kept"] = False
    Q.loc[ok.index[ok["rank"] == 1], "kept"] = True
    kept = Q[Q.kept]
    X = final[kept.index].T
    X.index = kept.individualID.values
    D = det[kept.index].T
    D.index = kept.individualID.values
    # processed file comparison
    proc_path, proc_meta = cfg.get("mirna_matrix"), cfg.get("mirna_meta")
    cmp_rows, ver = [], dict(shared_people=0, median_person_spearman=np.nan, median_mirna_spearman=np.nan)
    proc_ids = set()
    if proc_path and os.path.exists(proc_path):
        try:
            praw, _ = mb.load_mirna_matrix(proc_path, _q)
            P0, _ = mb.load_phenotypes(list(praw.index), proc_meta, cfg["clinical"], _q)
            pid = P0.individualID.astype(str).values if "individualID" in P0 else np.array([resolve(i) for i in praw.index])
            praw.index = pid
            praw = praw[~praw.index.duplicated()]
            proc_ids = set(praw.index)
            a = np.log2(X.clip(lower=0) + 1) if notes["raw_counts"] else X
            am = {_mir_norm(c): c for c in a.columns}
            bm = {_mir_norm(c): c for c in praw.columns}
            com_m = sorted(set(am) & set(bm))
            com_p = sorted(set(a.index) & set(praw.index))
            if len(com_m) >= 20 and len(com_p) >= 20:
                A = a.loc[com_p, [am[m] for m in com_m]].values
                B = praw.loc[com_p, [bm[m] for m in com_m]].values
                for i, p in enumerate(com_p):
                    cmp_rows.append(dict(individualID=p, spearman_across_mirnas=stats.spearmanr(A[i], B[i])[0]))
                per_m = [stats.spearmanr(A[:, j], B[:, j])[0] for j in range(A.shape[1]) if np.std(A[:, j]) > 0 and np.std(B[:, j]) > 0]
                ver = dict(shared_people=len(com_p), shared_mirnas=len(com_m),
                           median_person_spearman=float(np.nanmedian([r["spearman_across_mirnas"] for r in cmp_rows])),
                           median_mirna_spearman=float(np.nanmedian(per_m)) if per_m else np.nan)
        except Exception as e:  # noqa: BLE001
            log(f"  NanoString audit: processed-file comparison failed: {e}")
    Q["in_processed_file"] = Q.individualID.isin(proc_ids)
    have_clin = set(clin.individualID.astype(str))
    summ = dict(gct=os.path.basename(gcts[0]), id_tables="; ".join(os.path.basename(u) for u in used), **notes,
                arrays=len(Q), arrays_mapped=int(Q.mapped.sum()), arrays_qc_fail=int((~Q.qc_pass).sum()),
                arrays_mapped_and_pass=int((Q.mapped & Q.qc_pass).sum()), people=int(Q.kept.sum()),
                people_with_duplicate_arrays=int(Q[Q.duplicate_array].individualID.nunique()),
                people_with_clinical=int(kept.individualID.isin(have_clin).sum()),
                processed_file_people=len(proc_ids), people_in_both=int(kept.individualID.isin(proc_ids).sum()),
                people_only_full=int((~kept.individualID.isin(proc_ids)).sum()),
                people_only_processed=len(proc_ids - set(kept.individualID)), **ver)
    use = summ["people"] >= 550 and np.isfinite(ver["median_person_spearman"]) and ver["median_person_spearman"] >= 0.8
    reason = "accepted" if use else (f"not accepted: {summ['people']} people mapped and passing QC"
                                      if summ["people"] < 550 else
                                      f"not accepted: median per-person Spearman with the processed file {ver['median_person_spearman']}")
    summ["decision"] = reason
    info.update(use_full=use, reason=reason)
    miss = sorted(proc_ids - set(kept.individualID))
    why_missing = []
    for p in miss:
        arr = Q[Q.individualID == p]
        why_missing.append(dict(individualID=p, arrays=len(arr),
                                status="no array maps to this person" if not len(arr) else ("all arrays failed QC: " + "; ".join(arr.qc_fail_reason))))
    info["tables"] = dict(N1=Q.reset_index().rename(columns={"index": "array"}), N2=pd.DataFrame([summ]),
                          N3=pd.DataFrame(cmp_rows), N4=pd.DataFrame(why_missing))
    if use:
        out = os.path.join(nd, "ROSMAP_nanostring_all_arrays_qc_individuals.csv")
        X.to_csv(out)
        meta = os.path.join(nd, "ROSMAP_nanostring_all_arrays_qc_metadata.csv")
        kept.assign(batch=kept.cartridge).reset_index().rename(columns={"index": "nanostring_array"})[
            ["individualID", "nanostring_array", "batch", "detected_fraction", "mean_correlation"]
            + [c for c in ("pos_factor", "content_factor", "linearity_r2") if c in kept]].to_csv(meta, index=False)
        dpath = os.path.join(nd, "ROSMAP_nanostring_all_arrays_detected.csv")
        D.astype(int).to_csv(dpath)
        info.update(matrix=out, meta=meta, detected=dpath)
    log(f"  NanoString audit: {summ['arrays']} arrays, {summ['arrays_mapped']} mapped, {summ['arrays_qc_fail']} failed QC, "
        f"{summ['people']} people kept; processed-file people {summ['processed_file_people']}, in both {summ['people_in_both']}; "
        f"median per-person Spearman {ver['median_person_spearman']}; {reason}")
    return info


# ======================================================================================================== sequencing QC
def family_tokens(name):
    out = set()
    for p in re.split(r"[+_/;,|]|\s+", str(name).lower()):
        p = re.sub(r"^(hsa|mmu|rno)-", "", p.strip())
        if not p:
            continue
        if re.match(r"^let-?7", p):
            out.add("let7")
            continue
        m = re.match(r"^mi[rn]a?-?(\d+)", p)
        if m:
            out.add(m.group(1))
    return out


def mirgenedb_families(sdir):
    if not sdir or not os.path.isdir(sdir):
        return None, None
    fs = [os.path.join(r, f) for r, _, ff in os.walk(sdir) for f in ff
          if re.search(r"mirgenedb", f, re.I) and re.search(r"\.(csv|tsv|txt)(\.gz)?$", f, re.I) and not re.search(r"qtl", f, re.I)]
    for f in sorted(fs, key=os.path.getsize, reverse=True):
        try:
            sep = "\t" if re.search(r"\.(tsv|txt)(\.gz)?$", f.lower()) else ","
            t = pd.read_csv(f, sep=sep, index_col=0, nrows=5, low_memory=False)
            idx = pd.read_csv(f, sep=sep, usecols=[0], low_memory=False).iloc[:, 0].astype(str)
        except Exception:  # noqa: BLE001
            continue
        rows = [s for s in idx if re.search(r"mir|let", s, re.I)]
        cols = [s for s in t.columns.astype(str) if re.search(r"mir|let", s, re.I)]
        names = rows if len(rows) >= len(cols) else cols
        fam = set()
        for n in names:
            fam |= family_tokens(n)
        if len(fam) >= 50:
            return fam, os.path.basename(f)
    return None, None


def seq_technical(sdir, clin):
    """Technical variables of the small RNA-seq libraries, by individualID."""
    if not sdir or not os.path.isdir(sdir):
        return pd.DataFrame()
    pj = dict(zip(clin.projid.map(mb.clean_id), clin.individualID.astype(str))) if "projid" in clin else {}
    inds = set(clin.individualID.astype(str))
    out = []
    for r, _, ff in os.walk(sdir):
        for f in ff:
            p = os.path.join(r, f)
            if not re.search(r"\.(csv|tsv|txt)$", f, re.I) or re.search(r"count|qtl", f, re.I) or os.path.getsize(p) > 50e6:
                continue
            try:
                t = pd.read_csv(p, sep=None, engine="python", dtype=str)
            except Exception:  # noqa: BLE001
                continue
            who = None
            for c in t.columns:
                v = t[c].astype(str)
                if v.isin(inds).mean() > 0.5:
                    who = v
                    break
                pv = v.map(mb.clean_id).map(pj)
                if pv.notna().mean() > 0.5:
                    who = pv
                    break
                pv = v.str.extract(r"^(\d{6,9})")[0].map(pj)
                if pv.notna().mean() > 0.5:
                    who = pv
                    break
            if who is None:
                continue
            cols = {}
            for c in t.columns:
                lc = c.lower()
                num = pd.to_numeric(t[c], errors="coerce")
                if re.search(r"\brin\b|^rin|rqs|dv200", lc) and num.notna().mean() > 0.5:
                    cols["rin"] = num
                elif re.search(r"batch|plate|lane|flowcell|flow_cell|run|pool", lc) and 2 <= t[c].nunique() <= 60:
                    cols[f"batch_{re.sub(r'[^a-z0-9]+', '_', lc)}"] = t[c]
                elif re.search(r"mapped|total.?reads|depth|library", lc) and num.notna().mean() > 0.5:
                    cols[f"library_{re.sub(r'[^a-z0-9]+', '_', lc)}"] = num
            if cols:
                d = pd.DataFrame(cols)
                d["individualID"] = who.values
                out.append(d.dropna(subset=["individualID"]).drop_duplicates("individualID").set_index("individualID"))
    if not out:
        return pd.DataFrame()
    T = pd.concat(out, axis=1)
    return T.loc[:, ~T.columns.duplicated()]


# ======================================================================================================== evidence-weighted targets
def _ens2sym(cfg):
    if cfg.get("gene_annot") and os.path.exists(cfg["gene_annot"]):
        ga = pd.read_csv(cfg["gene_annot"], sep="\t", dtype=str)
        ce = mb.find_col(ga.columns, exact=("ensembl_gene_id", "ensembl", "gene_id"))
        cs = mb.find_col(ga.columns, exact=("hgnc_symbol", "symbol", "gene_name"))
        if ce and cs:
            return dict(zip(ga[ce].str.replace(r"\.\d+$", "", regex=True), ga[cs].str.upper()))
    return {}


def mtb_evidence(path):
    sep, cols = m2.sniff_header(path)
    cm = mb.find_col(cols, exact=("miRNA", "mirna_name", "mature_mirna"), contains_all=("mirna",), exclude=("species", "id", "family", "accession"))
    cg = mb.find_col(cols, exact=("Target Gene", "target_gene", "target", "gene", "target_symbol", "gene_symbol"),
                     contains_all=("target", "gene"), exclude=("entrez", "species", "id"))
    csm = mb.find_col(cols, contains_all=("species", "mirna"))
    cst = mb.find_col(cols, contains_all=("species", "target"))
    csup = mb.find_col(cols, contains_all=("support",))
    cexp = mb.find_col(cols, contains_all=("experiment",)) or mb.find_col(cols, contains_all=("method",), exclude=("id",))
    use = [c for c in (cm, cg, csm, cst, csup, cexp) if c]
    df = pd.read_csv(path, sep=sep, usecols=use, dtype=str, low_memory=False, encoding_errors="replace")
    keep = df[csm].astype(str).str.contains("sapiens|hsa|human", case=False, na=False) if csm else df[cm].astype(str).str.lower().str.startswith("hsa")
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
    d = m2.tidy_pairs(df[cm].values, df[cg], {"strong": strong.values})
    g = d.groupby(["mkey", "gene"])
    out = pd.DataFrame({"n": g.size(), "strong": g.strong.max()}).reset_index()
    out["w"] = (np.log2(1 + out.n) * (1 + out.strong.astype(float))).astype(np.float32)
    return out[["mkey", "gene", "w", "n", "strong"]]


def tarbase_evidence(path, ens2sym):
    sep, cols = m2.sniff_header(path)
    cm = mb.find_col(cols, exact=("mirna_name", "miRNA", "mirna"), contains_all=("mirna", "name"))
    cg = mb.find_col(cols, exact=("gene_name", "gene_symbol", "geneName", "gene"), contains_all=("gene", "name"))
    cgid = mb.find_col(cols, exact=("gene_id", "ensembl_gene_id", "geneId"))
    csp = mb.find_col(cols, exact=("species",), contains_all=("species",))
    cmeth = mb.find_col(cols, exact=("experimental_method", "method"), contains_all=("method",))
    cconf = mb.find_col(cols, exact=("confidence",))
    use = [c for c in dict.fromkeys([cm, cg, cgid, csp, cmeth, cconf]) if c]
    parts = []
    for ch in pd.read_csv(path, sep=sep, usecols=use, dtype=str, chunksize=2_000_000, low_memory=False, encoding_errors="replace"):
        ch = ch[ch[csp].astype(str).str.contains("sapiens|hsa|human|9606", case=False, na=False)] if csp else \
            ch[ch[cm].astype(str).str.lower().str.startswith("hsa")]
        if cconf:
            cf = pd.to_numeric(ch[cconf], errors="coerce")
            ch = ch[~(cf < 0.5).fillna(False)] if cf.notna().any() and cf.max() <= 1.0 else ch
        gene = ch[cg] if cg else pd.Series(np.nan, index=ch.index)
        if cgid is not None and ens2sym:
            gid = ch[cgid].astype(str).str.replace(r"\.\d+$", "", regex=True).map(ens2sym)
            gene = gene.where(gene.notna() & (gene.astype(str) != ""), gid)
        meth = ch[cmeth].astype(str) if cmeth else pd.Series("", index=ch.index)
        parts.append(m2.tidy_pairs(ch[cm].values, gene.fillna(""), {"low": meth.str.contains(m2.LOW_YIELD_RX, na=False).values}))
    d = pd.concat(parts, ignore_index=True)
    g = d.groupby(["mkey", "gene"])
    out = pd.DataFrame({"n": g.size(), "strong": g.low.max()}).reset_index()
    out["w"] = (np.log2(1 + out.n) * (1 + out.strong.astype(float))).astype(np.float32)
    return out[["mkey", "gene", "w", "n", "strong"]]


# ======================================================================================================== learners
class BlockScale(BaseEstimator, TransformerMixin):
    """Multiplies the columns `idx` by r (r = 0 removes them): the miRNA block of the pathway-structured ridge."""

    def __init__(self, idx=None, r=1.0):
        self.idx = idx
        self.r = r

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        if self.idx is not None and len(self.idx):
            X[:, np.asarray(self.idx)] *= self.r
        return X


class ColumnSelect(BaseEstimator, TransformerMixin):
    def __init__(self, idx=None):
        self.idx = idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, np.asarray(self.idx)]


def _spearman_score(y, p):
    r = stats.spearmanr(y, p)[0]
    return 0.0 if not np.isfinite(r) else r


def _inner(kind, seed):
    from sklearn.model_selection import KFold, StratifiedKFold
    return StratifiedKFold(3, shuffle=True, random_state=seed) if kind == "binary" else KFold(3, shuffle=True, random_state=seed)


def _grid(est, grid, kind, seed):
    from sklearn.metrics import make_scorer
    from sklearn.model_selection import GridSearchCV
    if not grid:
        return est
    sc = "roc_auc" if kind == "binary" else make_scorer(_spearman_score)
    return GridSearchCV(est, grid, cv=_inner(kind, seed), scoring=sc, n_jobs=1, refit=True, error_score=np.nan)


def make_tuned(alg, kind, seed=0):
    """Learner with its hyperparameters tuned in an inner 3-fold CV of the training data."""
    from sklearn import ensemble as E, linear_model as L, neighbors as N, svm as S
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    xgb = p7.HAS_XGB
    if xgb:
        from xgboost import XGBClassifier, XGBRegressor
    if kind == "binary":
        spec = {
            "LR_L2": (L.LogisticRegression(max_iter=5000), {"C": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]}),
            "LR_L1": (L.LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000), {"C": [0.01, 0.03, 0.1, 0.3, 1.0]}),
            "ElasticNet": (L.LogisticRegression(penalty="elasticnet", solver="saga", max_iter=3000, tol=1e-3),
                           {"C": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}),
            "LDA_shrink": (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), None),
            "SVM_linear": (CalibratedClassifierCV(S.LinearSVC(max_iter=20000), cv=3), {"estimator__C": [1e-3, 1e-2, 0.1]}),
            "SVM_RBF": (S.SVC(kernel="rbf"), {"C": [0.3, 1.0, 3.0], "gamma": ["scale", 1e-3, 1e-2]}),
            "kNN": (N.KNeighborsClassifier(weights="distance"), {"n_neighbors": [5, 15, 31]}),
            "NaiveBayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-6, 1e-3]}),
            "RF": (E.RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=0), {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]}),
            "ExtraTrees": (E.ExtraTreesClassifier(n_estimators=300, n_jobs=1, random_state=0), {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]}),
            "XGBoost": ((XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.5, n_jobs=1, tree_method="hist", eval_metric="logloss",
                                       random_state=0, verbosity=0), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]}) if xgb else
                        (E.HistGradientBoostingClassifier(random_state=0), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]})),
            "HistGB": (E.HistGradientBoostingClassifier(max_iter=200, random_state=0), {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15]}),
            "MLP": (MLPClassifier(max_iter=3000, random_state=0), {"alpha": [0.1, 1.0, 10.0], "hidden_layer_sizes": [(16,), (32,)]}),
        }
        if alg in spec:
            est, grid = spec[alg]
            return _grid(est, grid, kind, seed)
        base = [("lr", make_tuned("LR_L2", kind, seed)), ("en", make_tuned("ElasticNet", kind, seed)),
                ("rf", E.RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=0)),
                ("svm", S.SVC(kernel="rbf", probability=True, random_state=0))]
        if alg == "Stacking":
            return E.StackingClassifier(base, final_estimator=L.LogisticRegression(C=1.0, max_iter=2000), cv=_inner(kind, seed),
                                        stack_method="predict_proba")
        if alg == "SoftVoting":
            return E.VotingClassifier(base, voting="soft")
        return None
    spec = {
        "LR_L2": (L.Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]}),
        "LR_L1": (L.Lasso(max_iter=20000), {"alpha": [0.003, 0.01, 0.03, 0.1, 0.3]}),
        "ElasticNet": (L.ElasticNet(max_iter=20000), {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}),
        "SVM_linear": (S.LinearSVR(max_iter=20000), {"C": [1e-3, 1e-2, 0.1]}),
        "SVM_RBF": (S.SVR(), {"C": [0.3, 1.0, 3.0], "gamma": ["scale", 1e-3, 1e-2]}),
        "kNN": (N.KNeighborsRegressor(weights="distance"), {"n_neighbors": [5, 15, 31]}),
        "RF": (E.RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=0), {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]}),
        "ExtraTrees": (E.ExtraTreesRegressor(n_estimators=300, n_jobs=1, random_state=0), {"min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]}),
        "XGBoost": ((XGBRegressor(n_estimators=200, subsample=0.8, colsample_bytree=0.5, n_jobs=1, tree_method="hist", random_state=0, verbosity=0),
                     {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]}) if xgb else
                    (E.HistGradientBoostingRegressor(random_state=0), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]})),
        "HistGB": (E.HistGradientBoostingRegressor(max_iter=200, random_state=0), {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15]}),
        "MLP": (MLPRegressor(max_iter=3000, random_state=0), {"alpha": [0.1, 1.0, 10.0], "hidden_layer_sizes": [(16,), (32,)]}),
    }
    if alg in spec:
        est, grid = spec[alg]
        return _grid(est, grid, kind, seed)
    base = [("lr", make_tuned("LR_L2", kind, seed)), ("en", make_tuned("ElasticNet", kind, seed)),
            ("rf", E.RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=0)), ("svm", S.SVR())]
    if alg == "Stacking":
        return E.StackingRegressor(base, final_estimator=L.Ridge(alpha=1.0), cv=_inner(kind, seed))
    if alg == "SoftVoting":
        return E.VotingRegressor(base)
    return None


def make_psr(mi_idx, kind, seed):
    """Pathway-structured ridge: pathway scores (and clinical covariates) at full weight, single miRNAs multiplied by a
    tuned r in {0, 0.1, 0.3, 1}; r = 0 is the pathway model, r = 1 the plain concatenation."""
    from sklearn import linear_model as L
    from sklearn.pipeline import Pipeline
    if kind == "binary":
        est = Pipeline([("s", BlockScale(idx=np.asarray(mi_idx))), ("m", L.LogisticRegression(max_iter=5000))])
        grid = {"s__r": [0.0, 0.1, 0.3, 1.0], "m__C": [1e-3, 1e-2, 0.1, 1.0]}
    else:
        est = Pipeline([("s", BlockScale(idx=np.asarray(mi_idx))), ("m", L.Ridge())])
        grid = {"s__r": [0.0, 0.1, 0.3, 1.0], "m__alpha": [1.0, 10.0, 100.0, 1000.0]}
    return _grid(est, grid, kind, seed)


def make_fusion(blocks, kind, seed):
    """Late fusion: one tuned model per block (miRNAs: elastic net; pathways and clinical: ridge-logistic), combined by a
    logistic (ridge) model on their inner cross-validated predictions."""
    from sklearn import ensemble as E, linear_model as L
    from sklearn.pipeline import Pipeline
    ests = []
    for nm, idx in blocks.items():
        inner = make_tuned("ElasticNet" if nm == "mi" else "LR_L2", kind, seed)
        ests.append((nm, Pipeline([("sel", ColumnSelect(idx=np.asarray(idx))), ("m", inner)])))
    if kind == "binary":
        return E.StackingClassifier(ests, final_estimator=L.LogisticRegression(C=1.0, max_iter=2000), cv=_inner(kind, seed),
                                    stack_method="predict_proba")
    return E.StackingRegressor(ests, final_estimator=L.Ridge(alpha=1.0), cv=_inner(kind, seed))


# ======================================================================================================== weights from data
def data_weights(L, ids, y, kind, GI, min_people=50):
    """|t| of mRNA differences with the outcome among the given (training) people; FDR < 0.05 genes, else the top 500."""
    if L is None:
        return None
    ids = np.asarray(ids).astype(str)
    ok = np.isfinite(y) & pd.Index(ids).isin(L.index)
    if ok.sum() < min_people:
        return None
    X = L.loc[ids[ok]].values.astype(float)
    yy = np.asarray(y, float)[ok]
    if kind == "binary":
        a, b = X[yy == 1], X[yy == 0]
        if min(len(a), len(b)) < 15:
            return None
        va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
        t = (a.mean(0) - b.mean(0)) / np.sqrt(np.where(va + vb > 0, va + vb, np.nan))
        df = len(yy) - 2
    else:
        Xc = X - X.mean(0)
        yc = yy - yy.mean()
        r = (Xc.T @ yc) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
        df = len(yy) - 2
        t = r * np.sqrt(df / np.clip(1 - r ** 2, 1e-12, None))
    t = np.nan_to_num(t)
    p = 2 * stats.t.sf(np.abs(t), df)
    q = p8.bh(p)
    w = np.where(q < 0.05, np.abs(t), 0.0)
    if (w > 0).sum() < 200:
        top = np.argsort(-np.abs(t))[:500]
        w = np.zeros_like(t)
        w[top] = np.abs(t[top])
    return pd.Series(w, index=L.columns).groupby(level=0).max().reindex(GI).fillna(0).values.astype(np.float32)


def _scores_for(d, cfg, train_rows=None, task=None):
    """Pathway scores of cohort d; W = DATA uses only the training rows' outcome (and mRNA)."""
    T, coll, W, M = cfg
    if W != "DATA":
        return cohort_scores(d, cfg)
    _, rows, _, y = task["tiers"][0]
    tr = rows[train_rows]
    w = data_weights(_R.get("L"), d["groups"][tr], y[train_rows], task["kind"], _R["G"]["GI"])
    if w is None:
        return None, None
    _R["G"]["w"]["DATA"] = w
    try:
        return cohort_scores(d, cfg)
    finally:
        _R["G"]["w"].pop("DATA", None)


def matched_keys(d, cfg):
    T, coll, W, M = cfg
    b = d["blocks"][0]
    Wu = "UNIFORM" if W.startswith("DATA") or m9.weight_vec(W, T) is None else W
    r = m9.block_scores(b, T, coll, Wu, "SUM")
    if r is None:
        return np.ones(len(b["keys"]), bool)
    Wk = r[1]
    return np.abs(Wk).sum(1) > 0 if Wk.size else np.ones(len(b["keys"]), bool)


# ======================================================================================================== tuned CV
def tuned_cv(d, t, cfg, fams, algs_multi, seed_shift=0):
    """Outer 10-fold grouped CV (same folds as every other analysis of this outcome); inner tuning in each training fold."""
    _, rows, C, y = t["tiers"][0]
    kind = t["kind"]
    g = d["groups"][rows]
    seed = t["seed"] + seed_shift
    f = m9.gfolds(y, kind, g, t["seed"] if seed_shift == 0 else seed)
    hasc = C is not None and C.shape[1] > 0
    b = d["blocks"][0]
    Lx = np.log2(b["Xv"] + 1)
    pos = np.full(d["n"], -1)
    pos[b["rows"]] = np.arange(len(b["rows"]))
    Mi = Lx[pos[rows]]
    keep = Mi.std(0) > 0
    mm = matched_keys(d, cfg) & keep
    Mi, Mm = Mi[:, keep], Lx[pos[rows]][:, mm]
    need_pw = any(set(FAMS[fm][0]) & {"pw", "sp"} for fm in fams)
    S_static = None
    if need_pw and cfg[2] != "DATA":
        S_static, _ = cohort_scores(d, cfg)
        if S_static is None:
            return None
    oof, thr, frows, params = {}, {}, [], []
    for k in range(10):
        tr, te = f != k, f == k
        if kind == "binary" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2):
            continue
        blk = {}
        if need_pw:
            S = S_static if S_static is not None else _scores_for(d, cfg, np.where(tr)[0], t)[0]
            if S is None:
                continue
            ff = p8.fold_features(S[rows][tr], S[rows][te])
            blk["pw"] = ff["Z"]
            blk["sp"] = ff["R"]
        for nm, M_ in (("mi", Mi), ("mm", Mm)):
            mu, sd = M_[tr].mean(0), M_[tr].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            blk[nm] = ((M_[tr] - mu) / sd, (M_[te] - mu) / sd)
        if hasc:
            blk["cl"] = p7.zclin(C[tr], C[te])
        for fam in fams:
            parts, single = FAMS[fam]
            if any(p not in blk for p in parts):
                continue
            Xa = np.hstack([blk[p][0] for p in parts])
            Xb = np.hstack([blk[p][1] for p in parts])
            widths = [blk[p][0].shape[1] for p in parts]
            starts = np.cumsum([0] + widths[:-1])
            idx = {p: np.arange(s, s + w) for p, s, w in zip(parts, starts, widths)}
            if single == "fusion":
                learners = [("Fusion", lambda: make_fusion(idx, kind, seed + k))]
            elif single == "psr":
                learners = [("PSR", lambda: make_psr(idx["mi"], kind, seed + k))]
            else:
                learners = [(a, functools.partial(make_tuned, a, kind, seed + k)) for a in algs_multi]
            for alg, mk in learners:
                mdl = mk()
                if mdl is None:
                    continue
                try:
                    mdl.fit(Xa, y[tr])
                    pte = m9.predict(mdl, kind, Xb)
                    ptr = m9.predict(mdl, kind, Xa)
                except Exception:  # noqa: BLE001
                    continue
                key = (alg, fam)
                oof.setdefault(key, np.full(len(y), np.nan))[te] = pte
                if kind == "binary":
                    th = m9.youden(y[tr], ptr)
                    thr.setdefault(key, np.full(len(y), np.nan))[te] = th
                    mt = m9.metrics_binary(y[te], pte, th)
                else:
                    mt = m9.metrics_cont(y[te], pte)
                frows.append(dict(alg=alg, features=fam, fold=k, n_test=int(te.sum()), **mt))
                bp = getattr(mdl, "best_params_", None)
                if bp:
                    params.append(dict(alg=alg, features=fam, fold=k, **{a: str(v) for a, v in bp.items()}))
    return dict(f=f, oof=oof, thr=thr, FR=pd.DataFrame(frows), params=params, y=y, kind=kind, n_mirnas=int(keep.sum()),
                n_matched=int(mm.sum()), n_pathways=None if S_static is None else S_static.shape[1], has_clinical=hasc)


def _paired(y, pa, pb, kind, groups, seed, B=300):
    ok = np.isfinite(pa) & np.isfinite(pb)
    y, pa, pb, groups = y[ok], pa[ok], pb[ok], np.asarray(groups)[ok]
    if len(y) < 10:
        return np.nan, np.nan, np.nan
    if kind == "binary":
        return delong(y, pa, pb)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = pd.Series(np.arange(len(y))).groupby(groups).apply(list).to_dict()
    a, b = stats.spearmanr(y, pa)[0], stats.spearmanr(y, pb)[0]
    bs = []
    for _ in range(B):
        ix = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        bs.append(stats.spearmanr(y[ix], pa[ix])[0] - stats.spearmanr(y[ix], pb[ix])[0])
    se = float(np.nanstd(bs))
    return a - b, se, float(2 * stats.norm.sf(abs(a - b) / se)) if se > 0 else np.nan


def _pooled(y, p, kind):
    ok = np.isfinite(p)
    if ok.sum() < 10:
        return np.nan
    return delong(y[ok], p[ok])[0] if kind == "binary" else stats.spearmanr(y[ok], p[ok])[0]


def _tag(k, cname, task, d, t):
    cfg = _R["deep13"][k]
    _, rows, _, y = t["tiers"][0]
    return dict(config=k, label=_R["labels13"].get(k, ""), T=cfg[0], collection=cfg[1], W=cfg[2], method=cfg[3], cohort=cname,
                version=cname.split("|")[1] if "|" in cname else "S0", base_cohort=cname.split("|")[0], task=task, kind=t["kind"],
                n=len(y), n_cases=int((y == 1).sum()) if t["kind"] == "binary" else np.nan)


# ======================================================================================================== jobs
def _job_tuned13(args):
    k, cname, task, block = args
    fn = os.path.join(_R["dir"], "tuned", _safe(f"{m10.fkey(_R['deep13'][k])}__{cname}__{task}__{block}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"].get(cname)
    t = None if d is None else next((x for x in d["tasks"] if x["name"] == task), None)
    cfg = _R["deep13"][k]
    if t is None or (cfg[2] == "DATA_NS" and cname.startswith("NS")):
        p8._save(fn, dict(status="not applicable"))
        return "none"
    full = (m9.ALGS_BIN if t["kind"] == "binary" else m9.ALGS_CONT)
    algs = list(full) if (cname in ("NS", "SEQ_new") or _R.get("all_learners_everywhere")) else [a for a in CORE13 if a in full]
    r = tuned_cv(d, t, cfg, BLOCKS[block], algs)
    if r is None:
        p8._save(fn, dict(status="no usable pathway scores"))
        return "none"
    r.update(status="ok", tag=_tag(k, cname, task, d, t), groups=d["groups"][t["tiers"][0][1]])
    p8._save(fn, r)
    return "ok"


def _job_compare13(args):
    k, cname, task = args
    fn = os.path.join(_R["dir"], "compare", _safe(f"{m10.fkey(_R['deep13'][k])}__{cname}__{task}") + ".pkl")
    if m9._done(fn):
        return "done"
    parts = []
    for blk in BLOCKS:
        p = os.path.join(_R["dir"], "tuned", _safe(f"{m10.fkey(_R['deep13'][k])}__{cname}__{task}__{blk}") + ".pkl")
        if os.path.exists(p):
            o = pd.read_pickle(p)
            if o.get("status") == "ok":
                parts.append(o)
    out = dict(rows=[], cmp=[], over=[], params=[], status="ok")
    if not parts:
        out["status"] = "no results"
        p8._save(fn, out)
        return "none"
    y, kind, g = parts[0]["y"], parts[0]["kind"], parts[0]["groups"]
    oof, thr = {}, {}
    FR = []
    for o in parts:
        oof.update(o["oof"])
        thr.update(o["thr"])
        FR.append(o["FR"])
        out["params"] += [dict(o["tag"], **p) for p in o["params"]]
    tag = dict(parts[0]["tag"], n_mirnas=parts[0]["n_mirnas"], n_matched=parts[0]["n_matched"],
               n_pathways=next((o["n_pathways"] for o in parts if o["n_pathways"] is not None), np.nan))
    out["rows"].append(summarise_cv(y, kind, oof, thr, pd.concat(FR, ignore_index=True), tag))
    seed = zlib.crc32(f"{k}{cname}{task}".encode()) % 100000
    algs = sorted({a for a, _ in oof if a not in ("Fusion", "PSR")})
    for alg in algs:
        for a, b in PAIRS:
            if (alg, a) in oof and (alg, b) in oof:
                dd, se, p = _paired(y, oof[(alg, a)], oof[(alg, b)], kind, g, seed)
                out["cmp"].append(dict(tag, alg=alg, comparator_alg=alg, comparison=f"{a} vs {b}", value_a=_pooled(y, oof[(alg, a)], kind),
                                       value_b=_pooled(y, oof[(alg, b)], kind), difference=dd, se=se, p=p))
    best = {}
    for fam in FAMS:
        c = [(a, _pooled(y, v, kind)) for (a, fm), v in oof.items() if fm == fam]
        c = [x for x in c if np.isfinite(x[1])]
        if c:
            best[fam] = max(c, key=lambda x: x[1])[0]
    for a, b in SINGLE_PAIRS + [(x, y_) for x, y_ in PAIRS]:
        sa = a.split(" + ")[0] if a.startswith(("Fusion", "PSR")) else None
        la = sa if sa else best.get(a)
        if la is None or (la, a) not in oof:
            continue
        comps = ["best", "LR_L2", "ElasticNet", "Stacking"] if sa else ["best"]
        for ca in comps:
            lb = best.get(b) if ca == "best" else ca
            if lb is None or (lb, b) not in oof:
                continue
            dd, se, p = _paired(y, oof[(la, a)], oof[(lb, b)], kind, g, seed)
            out["cmp"].append(dict(tag, alg=la if sa else f"best ({la})", comparator_alg=f"best ({lb})" if ca == "best" else lb,
                                   comparison=f"{a} vs {b}", value_a=_pooled(y, oof[(la, a)], kind), value_b=_pooled(y, oof[(lb, b)], kind),
                                   difference=dd, se=se, p=p))
    C_ = pd.DataFrame(out["cmp"])
    if len(C_):
        same = C_[C_.alg == C_.comparator_alg]
        for cp, h in same.groupby("comparison"):
            dd = h.difference.dropna()
            if len(dd) >= 3:
                out["over"].append(dict(tag, comparison=cp, n_learners=len(dd), learners_a_better=int((dd > 0).sum()),
                                        learners_a_significantly_better=int(((h.difference > 0) & (h.p < 0.05)).sum()),
                                        learners_b_significantly_better=int(((h.difference < 0) & (h.p < 0.05)).sum()),
                                        median_difference=dd.median(),
                                        wilcoxon_p=stats.wilcoxon(dd)[1] if len(dd) >= 5 and (dd != 0).any() else np.nan))
    p8._save(fn, out)
    return "ok"


def _job_rep13(args):
    """5 x 10 repeated CV, tuned ridge-logistic (and PSR): fold-level differences, Nadeau-Bengio corrected t."""
    k, cname, task = args
    fn = os.path.join(_R["dir"], "rep", _safe(f"{m10.fkey(_R['deep13'][k])}__{cname}__{task}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"].get(cname)
    t = None if d is None else next((x for x in d["tasks"] if x["name"] == task), None)
    cfg = _R["deep13"][k]
    rows_out = []
    if t is None or (cfg[2] == "DATA_NS" and cname.startswith("NS")):
        p8._save(fn, rows_out)
        return "none"
    hasc = t["tiers"][0][2] is not None and t["tiers"][0][2].shape[1] > 0
    sfx = " + clinical" if hasc else ""
    fams = (["clinical"] if hasc else []) + [f"pathways{sfx}", f"miRNAs{sfx}", f"miRNAs (matched){sfx}", f"PSR{sfx}"]
    key = "auc" if t["kind"] == "binary" else "spearman"
    per = {}
    for rep in range(5):
        r = tuned_cv(d, t, cfg, fams, ["LR_L2"], seed_shift=1000 * (rep + 1))
        if r is None or not len(r["FR"]):
            continue
        for fam, h in r["FR"].groupby("features"):
            per.setdefault(fam, []).append(h.set_index("fold")[key].rename(rep))
    if not per:
        p8._save(fn, rows_out)
        return "none"
    F = {fam: pd.concat(v, axis=1) for fam, v in per.items()}
    n = len(t["tiers"][0][3])
    for a, b in [(f"pathways{sfx}", f"miRNAs{sfx}"), (f"pathways{sfx}", f"miRNAs (matched){sfx}"), (f"PSR{sfx}", f"miRNAs{sfx}"),
                 (f"PSR{sfx}", f"pathways{sfx}")] + ([(f"pathways{sfx}", "clinical")] if hasc else []):
        if a in F and b in F:
            dd = (F[a] - F[b]).values.ravel()
            dd = dd[np.isfinite(dd)]
            if len(dd) >= 10:
                gd, p = p6.nb_test(dd, n * 0.9, n * 0.1)
                rows_out.append(dict(_tag(k, cname, task, d, t), comparison=f"{a} vs {b}", learner="LR_L2 (tuned)", mean_difference=gd,
                                     corrected_t_p=p, n_folds=len(dd)))
    p8._save(fn, rows_out)
    return "ok"


def _job_evidence13(args):
    """Target models compared on the same people and folds: tuned ridge-logistic on pathways (+ clinical), DeLong."""
    cname, coll = args
    fn = os.path.join(_R["dir"], "evidence", _safe(f"{cname}__{coll}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"][cname]
    t = next((x for x in d["tasks"] if x["name"] == "AD_vs_CTRL"), None)
    out = []
    if t is None:
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    hasc = C is not None and C.shape[1] > 0
    fam = "pathways + clinical" if hasc else "pathways"
    g = d["groups"][rows]
    pairs = _R["evidence_pairs"]
    Ts = sorted({x for p in pairs for x in p[:2]})
    for W in _R["Ws"]:
        for M in m9.METHODS:
            pred = {}
            for T in Ts:
                if T not in _R["G"]["A"]:
                    continue
                r = tuned_cv(d, t, (T, coll, W, M), [fam], ["LR_L2"])
                if r is not None and ("LR_L2", fam) in r["oof"]:
                    pred[T] = r["oof"][("LR_L2", fam)]
            for a, b, lab in pairs:
                if a in pred and b in pred:
                    dd, se, p = _paired(y, pred[a], pred[b], "binary", g, 0)
                    out.append(dict(cohort=cname, collection=coll, W=W, method=M, comparison=lab, T_a=a, T_b=b,
                                    auc_a=_pooled(y, pred[a], "binary"), auc_b=_pooled(y, pred[b], "binary"), difference=dd, se=se, p=p))
    p8._save(fn, out)
    return "ok"


def _job_geo13(args):
    """Models trained on a ROSMAP cohort, applied unchanged to each GEO cohort that meets the size rule."""
    k, trn = args
    cfg = _R["deep13"][k]
    fn = os.path.join(_R["dir"], "geo13all", _safe(f"{m10.fkey(cfg)}__{trn}") + ".pkl")
    if m9._done(fn):
        return "done"
    out = []
    d = _R["D"].get(trn)
    t = None if d is None else next((x for x in d["tasks"] if x["name"] == "AD_vs_CTRL"), None)
    if t is None or not _R.get("GEO"):
        p8._save(fn, out)
        return "none"
    _, rows, _, y = t["tiers"][0]
    G = _R["G"]
    if cfg[2] == "DATA":
        w = data_weights(_R.get("L"), d["groups"][rows], y, "binary", G["GI"])
        if w is None:
            p8._save(fn, out)
            return "none"
        G["w"]["DATA"] = w
    try:
        Sa, na = cohort_scores(d, cfg)
        for gname, x in _R["GEO"].items():
            Sb, nb = cohort_scores(x, cfg)
            if Sa is None or Sb is None:
                continue
            com = sorted(set(na) & set(nb))
            ia, ib = pd.Index(na).get_indexer(com), pd.Index(nb).get_indexer(com)
            PWa, PWb = p8.zt(Sa[rows][:, ia]), p8.zt(Sb[x["rows_ad"]][:, ib])
            ka, kb = d["blocks"][0]["keys"], x["blocks"][0]["keys"]
            ck = sorted(set(ka) & set(kb))
            mm = matched_keys(d, cfg)
            mk = [kk for kk, m_ in zip(ka, mm) if m_ and kk in set(ck)]
            def mat(dd, keys, rr):
                b = dd["blocks"][0]
                L = np.log2(b["Xv"][:, [b["keys"].index(kk) for kk in keys]] + 1)
                pos = np.full(dd["n"], -1)
                pos[b["rows"]] = np.arange(len(b["rows"]))
                return p8.zt(L[pos[rr]])
            fams = {"pathways": (PWa, PWb), "miRNAs": (mat(d, ck, rows), mat(x, ck, x["rows_ad"])),
                    "miRNAs (matched)": (mat(d, mk, rows), mat(x, mk, x["rows_ad"])) if len(mk) >= 10 else None}
            preds = {}
            for fam, ab in fams.items():
                if ab is None:
                    continue
                a_, b_ = np.nan_to_num(ab[0]), np.nan_to_num(ab[1])
                for alg in ("LR_L2", "ElasticNet", "Stacking"):
                    mdl = make_tuned(alg, "binary", 0)
                    try:
                        mdl.fit(a_, y)
                        preds[(alg, fam)] = m9.predict(mdl, "binary", b_)
                    except Exception:  # noqa: BLE001
                        continue
            yt = x["y_ad"]
            for (alg, fam), p in preds.items():
                auc, se, _ = delong(yt, p)
                out.append(dict(config=k, label=_R["labels13"].get(k, ""), train=trn, test=gname, n_test=len(yt), alg=alg, features=fam,
                                n_features=fams[fam][0].shape[1], auc=auc, auc_ci_low=auc - 1.96 * se, auc_ci_high=auc + 1.96 * se))
            for alg in ("LR_L2", "ElasticNet", "Stacking"):
                for a, b in (("pathways", "miRNAs"), ("pathways", "miRNAs (matched)")):
                    if (alg, a) in preds and (alg, b) in preds:
                        dd, se, p = delong(yt, preds[(alg, a)], preds[(alg, b)])
                        out.append(dict(config=k, label=_R["labels13"].get(k, ""), train=trn, test=gname, n_test=len(yt), alg=alg,
                                        features=f"{a} vs {b}", auc=dd, delong_p=p))
    finally:
        G["w"].pop("DATA", None)
    p8._save(fn, out)
    return "ok"


def _job_curve13(args):
    """Learning curves: the same test people for every model and training size; training sets drawn from the rest."""
    k, cname, task = args
    cfg = _R["deep13"][k]
    fn = os.path.join(_R["dir"], "curve", _safe(f"{m10.fkey(cfg)}__{cname}__{task}") + ".pkl")
    if m9._done(fn):
        return "done"
    d = _R["D"].get(cname)
    t = None if d is None else next((x for x in d["tasks"] if x["name"] == task), None)
    out = []
    if t is None or t["kind"] != "binary" or cfg[2] == "DATA" or (cfg[2] == "DATA_NS" and cname.startswith("NS")):
        p8._save(fn, out)
        return "none"
    _, rows, C, y = t["tiers"][0]
    S, _ = cohort_scores(d, cfg)
    if S is None:
        p8._save(fn, out)
        return "none"
    S = S[rows]
    b = d["blocks"][0]
    pos = np.full(d["n"], -1)
    pos[b["rows"]] = np.arange(len(b["rows"]))
    Lx = np.log2(b["Xv"] + 1)[pos[rows]]
    keep = Lx.std(0) > 0
    mm = matched_keys(d, cfg) & keep
    Mi, Mm = Lx[:, keep], Lx[:, mm]
    hasc = C is not None and C.shape[1] > 0
    g = np.asarray(d["groups"][rows]).astype(str)
    ug = np.unique(g)
    lab = pd.Series(y).groupby(g).max().reindex(ug).values
    rng = np.random.default_rng(zlib.crc32(f"{k}{cname}".encode()) % 100000)
    for r in range(_R.get("curve_repeats", CURVE_REPEATS)):
        te_g, pool_g = [], []
        for v in (0.0, 1.0):
            gv = rng.permutation(ug[lab == v])
            nt = int(round(0.3 * len(gv)))
            te_g += list(gv[:nt])
            pool_g += list(gv[nt:])
        te = np.isin(g, te_g)
        pool = np.array(pool_g)
        plab = pd.Series(lab, index=ug).reindex(pool).values
        for N in CURVE_N:
            if N > len(pool):
                continue
            n1 = int(round(N * plab.mean()))
            n1 = min(max(n1, 6), (plab == 1).sum())
            n0 = min(N - n1, (plab == 0).sum())
            if n0 < 6:
                continue
            sel = list(rng.choice(pool[plab == 1], n1, replace=False)) + list(rng.choice(pool[plab == 0], n0, replace=False))
            tr = np.isin(g, sel)
            ff = p8.fold_features(S[tr], S[te])
            blk = {"pw": ff["Z"]}
            for nm, M_ in (("mi", Mi), ("mm", Mm)):
                mu, sd = M_[tr].mean(0), M_[tr].std(0)
                sd = np.where(sd > 0, sd, 1.0)
                blk[nm] = ((M_[tr] - mu) / sd, (M_[te] - mu) / sd)
            if hasc:
                blk["cl"] = p7.zclin(C[tr], C[te])
            for fam in CURVE_FAMS:
                parts, single = FAMS[fam]
                if any(p not in blk for p in parts):
                    continue
                Xa = np.hstack([blk[p][0] for p in parts])
                Xb = np.hstack([blk[p][1] for p in parts])
                widths = [blk[p][0].shape[1] for p in parts]
                starts = np.cumsum([0] + widths[:-1])
                idx = {p: np.arange(s0, s0 + w) for p, s0, w in zip(parts, starts, widths)}
                learners = [("PSR", lambda: make_psr(idx["mi"], "binary", r))] if single == "psr" else \
                    [(a, functools.partial(make_tuned, a, "binary", r)) for a in ("LR_L2", "ElasticNet")]
                for alg, mk in learners:
                    try:
                        mdl = mk()
                        mdl.fit(Xa, y[tr])
                        p = m9.predict(mdl, "binary", Xb)
                    except Exception:  # noqa: BLE001
                        continue
                    out.append(dict(config=k, label=_R["labels13"].get(k, ""), cohort=cname, task=task, repeat=r, n_train=int(tr.sum()),
                                    n_test=int(te.sum()), features=fam, alg=alg, auc=delong(y[te], p)[0]))
    p8._save(fn, out)
    return "ok"


def curve_summaries(Cv, B=500, seed=0):
    """Mean AUC per training size; paired gains with bootstrap-over-splits CIs; trend of each gain in log2(training size)."""
    s1 = Cv.groupby(["config", "label", "cohort", "features", "alg", "n_train"]).auc.agg(["mean", "std", "count"]).reset_index()
    comps = [("pathways + clinical", "miRNAs + clinical"), ("pathways + clinical", "miRNAs (matched) + clinical"), ("pathways", "miRNAs"),
             ("pathways + clinical", "clinical"), ("miRNAs + clinical", "clinical"), ("PSR + clinical", "miRNAs + clinical")]
    rng = np.random.default_rng(seed)
    gains, trends = [], []
    for (k, lab, c), h in Cv.groupby(["config", "label", "cohort"]):
        W = h.pivot_table(index=["repeat", "n_train", "alg"], columns="features", values="auc").reset_index()
        for a, b in comps:
            for alg in ("LR_L2", "ElasticNet", "best of the two"):
                if a not in W or b not in W:
                    continue
                if alg == "best of the two":
                    Wa = W.groupby(["repeat", "n_train"])[[a, b]].max().reset_index()
                    if "PSR" in a:
                        Wa[a] = W[W.alg == "PSR"].set_index(["repeat", "n_train"])[a].reindex(pd.MultiIndex.from_frame(Wa[["repeat", "n_train"]])).values
                else:
                    Wa = W[W.alg == alg][["repeat", "n_train", a, b]].copy()
                    if "PSR" in a:
                        Wa[a] = W[W.alg == "PSR"].set_index(["repeat", "n_train"])[a].reindex(pd.MultiIndex.from_frame(Wa[["repeat", "n_train"]])).values
                Wa = Wa.dropna(subset=[a, b])
                if Wa.empty:
                    continue
                Wa["gain"] = Wa[a] - Wa[b]
                reps = Wa.repeat.unique()
                for N, hh in Wa.groupby("n_train"):
                    gv = hh.gain.values
                    bs = gv[rng.integers(0, len(gv), (B, len(gv)))].mean(1)
                    gains.append(dict(config=k, label=lab, cohort=c, comparison=f"{a} vs {b}", alg=alg, n_train=N, mean_gain=hh.gain.mean(),
                                      ci_low=np.nanpercentile(bs, 2.5), ci_high=np.nanpercentile(bs, 97.5), splits_a_better=float((hh.gain > 0).mean()),
                                      splits=len(hh)))
                x = np.log2(Wa.n_train.values.astype(float))
                if len(np.unique(x)) >= 3:
                    sl = np.polyfit(x, Wa.gain.values, 1)[0]
                    per = {r_: (np.log2(q.n_train.values.astype(float)), q.gain.values) for r_, q in Wa.groupby("repeat")}
                    bsl = []
                    for _ in range(B):
                        rr = rng.choice(reps, len(reps))
                        xx = np.concatenate([per[r_][0] for r_ in rr])
                        yy = np.concatenate([per[r_][1] for r_ in rr])
                        if len(np.unique(xx)) >= 3:
                            bsl.append(np.polyfit(xx, yy, 1)[0])
                    G_ = pd.DataFrame([g for g in gains if g["config"] == k and g["cohort"] == c and g["comparison"] == f"{a} vs {b}" and g["alg"] == alg])
                    sig = G_[(G_.ci_low > 0)]
                    neg = G_[(G_.ci_high < 0)]
                    trends.append(dict(config=k, label=lab, cohort=c, comparison=f"{a} vs {b}", alg=alg,
                                       slope_per_doubling=sl, slope_ci_low=np.nanpercentile(bsl, 2.5) if bsl else np.nan,
                                       slope_ci_high=np.nanpercentile(bsl, 97.5) if bsl else np.nan,
                                       slope_p=(2 * min(np.mean(np.array(bsl) <= 0), np.mean(np.array(bsl) >= 0))) if bsl else np.nan,
                                       smallest_n_a_significantly_better=int(sig.n_train.min()) if len(sig) else np.nan,
                                       smallest_n_b_significantly_better=int(neg.n_train.min()) if len(neg) else np.nan,
                                       gain_at_smallest_n=G_.sort_values("n_train").mean_gain.iloc[0],
                                       gain_at_largest_n=G_.sort_values("n_train").mean_gain.iloc[-1]))
    return s1, pd.DataFrame(gains), pd.DataFrame(trends)


def _job_engage13(T):
    fn = os.path.join(_R["dir"], "engage13", _safe(T) + ".pkl")
    if m9._done(fn):
        return "done"
    Xs, ki, L, rows = _R["eng_src13"]
    w = p6.engagement_weights(Xs, ki, _R["G"]["A"][T], L, _R["G"]["GI"], rows)
    p8._save(fn, w)
    return "ok"


# ======================================================================================================== study
class Rosmap4(m11.Rosmap3):
    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.J = os.path.join(self.PRIV, "jobs13")
        for s in ("screen", "deep", "perm", "external", "assoc", "biology", "signature", "explain", "age", "prior", "mirvs", "mirext",
                  "tuned", "compare", "rep", "evidence", "geo13all", "engage13", "curve"):
            os.makedirs(os.path.join(self.J, s), exist_ok=True)
        mk = os.path.join(self.J, ".external_cohorts")
        if not os.path.exists(mk) or open(mk).read().strip() != "all":
            for f in glob.glob(os.path.join(self.J, "signature", "*.pkl")):
                os.remove(f)
            with open(mk, "w") as fh:
                fh.write("all\n")
        self.summary["version"] = VERSION
        self.make_strict = False
        self.ns_info = None
        self.qc13 = {}

    def step(self, name, fn):
        self.log(f"===== ROSMAP RUN-4 STEP {name} =====")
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
    def load(self):
        cfg = self.cfg
        if cfg.get("ns_source", "audit") == "audit":
            try:
                self.ns_info = ns_audit(cfg["project"], cfg, self.log)
            except Exception as e:  # noqa: BLE001
                self.log(f"  NanoString audit failed: {e}\n{traceback.format_exc()}")
                self.ns_info = None
            if self.ns_info and self.ns_info["use_full"]:
                cfg["mirna_matrix_processed"] = cfg.get("mirna_matrix")
                cfg["mirna_meta_processed"] = cfg.get("mirna_meta")
                cfg["mirna_matrix"] = self.ns_info["matrix"]
                cfg["mirna_meta"] = self.ns_info["meta"]
        cfg["ns_source"] = "given"
        super().load()
        self.load_extras()

    def load_extras(self):
        cfg, log = self.cfg, self.log
        clin = pd.read_csv(cfg["clinical"], dtype=str, low_memory=False) if cfg.get("clinical") and os.path.exists(cfg["clinical"]) else None
        if clin is not None:
            clin.columns = [str(c).replace("\ufeff", "").strip() for c in clin.columns]
        try:
            sq = c3.load_rosmap_smallrna(cfg, _q) if cfg.get("smallrna_dir") else None
            if sq is not None:
                self.qc13["seq_counts"] = c3.to_keys(sq["A"], self.canon)
        except Exception as e:  # noqa: BLE001
            log(f"  small RNA-seq raw counts not re-read: {e}")
        fam, src = mirgenedb_families(cfg.get("smallrna_dir"))
        self.qc13["mirgenedb"] = fam
        self.qc13["mirgenedb_file"] = src
        log(f"  MirGeneDB families: {len(fam) if fam else 0} ({src or 'no MirGeneDB-annotated file'})")
        if clin is not None:
            tech = seq_technical(cfg.get("smallrna_dir"), clin)
            self.qc13["seq_technical"] = tech
            if len(tech):
                for x in self.C:
                    if x.get("short") in ("ROSMAP_SEQ_all", "ROSMAP_SEQ_new") and x.get("P") is not None:
                        ti = tech.reindex(np.asarray(x["indiv"]).astype(str))
                        for c in tech.columns:
                            x["P"][c] = ti[c].values
                log(f"  small RNA-seq technical variables: {', '.join(tech.columns)} for {len(tech)} people")
        if self.ns_info and self.ns_info.get("detected") and os.path.exists(self.ns_info["detected"]):
            Dn = pd.read_csv(self.ns_info["detected"], index_col=0)
            km = {}
            for c in Dn.columns:
                kk = c3.key_of(c, self.canon)
                if kk:
                    km.setdefault(kk, []).append(c)
            self.qc13["ns_detected"] = pd.Series({kk: float(Dn[v].max(axis=1).mean()) for kk, v in km.items()})
        self.conf_src = {}
        e2s = _ens2sym(cfg)
        for p in cfg.get("mirtarbase_files", []):
            lab = cfg.get("mirtarbase_labels", {}).get(p, os.path.basename(p))
            try:
                self.conf_src[f"mtb_{lab}_conf"] = mtb_evidence(p)
            except Exception as e:  # noqa: BLE001
                log(f"  evidence weights for miRTarBase {lab} not built: {e}")
        if cfg.get("tarbase") and os.path.exists(cfg["tarbase"]):
            try:
                self.conf_src["tarbase_conf"] = tarbase_evidence(cfg["tarbase"], e2s)
            except Exception as e:  # noqa: BLE001
                log(f"  evidence weights for TarBase not built: {e}")
        seen, drop = {}, []
        for nm, df in self.conf_src.items():
            h = hashlib.sha1(pd.util.hash_pandas_object(df[["mkey", "gene", "w"]].sort_values(["mkey", "gene"]), index=False).values.tobytes()).hexdigest()
            if h in seen:
                drop.append(nm)
            seen.setdefault(h, nm)
        for nm in drop:
            self.conf_src.pop(nm)
        log(f"  evidence-weighted target models: {', '.join(f'{k} ({len(v)} pairs)' for k, v in self.conf_src.items()) or 'none'}")

    def integrity(self):
        super().integrity()
        if self.ns_info:
            for nm, tb in self.ns_info["tables"].items():
                fname = {"N1": "N1_nanostring_arrays_qc.tsv", "N2": "N2_nanostring_audit_summary.tsv", "N3": "N3_full_vs_processed_per_person.tsv",
                         "N4": "N4_processed_people_not_in_full.tsv"}[nm]
                if len(tb):
                    self.tsv(tb, fname)

    # ------------------------------------------------------------------------------------------------ prepare
    def prepare(self):
        super().prepare()
        cfg, log = self.cfg, self.log
        G = self.G
        GI = G["GI"]
        nrow = next(iter(G["A"].values())).shape[0]
        keys_all = [None] * nrow
        for kk, i in self.kpos_all.items():
            if i < nrow:
                keys_all[i] = kk
        # external cohorts: size rule fixed in the plan
        geo = getattr(self, "GEO", {}) or {}
        self.GEO = dict(geo)
        _R["GEO"] = self.GEO
        log("external cohorts (all used): " + (", ".join(f"{g} (n={len(x['y_ad'])})" for g, x in geo.items()) or "none"))
        # target variants
        base = list(G["A"])
        for T in base:
            a = G["A"][T]
            deg = (a > 0).sum(1).astype(np.float32)
            den = np.where(deg > 0, deg, 1.0)
            for al in (0.5, 1.0):
                nm = f"{T}@dil{al:g}"
                G["A"][nm] = (a / den[:, None] ** al).astype(np.float32)
                if T in G["w_eng"]:
                    G["w_eng"][nm] = G["w_eng"][T]
        for nm, src in getattr(self, "conf_src", {}).items():
            A = p6.target_matrix(src[["mkey", "gene", "w"]], self.canon, GI, keys_all)
            if (A > 0).sum() < 1000:
                continue
            G["A"][nm] = A
            deg = (A > 0).sum(1).astype(np.float32)
            den = np.where(deg > 0, deg, 1.0)
            for al in (0.5, 1.0):
                G["A"][f"{nm}@dil{al:g}"] = (A / den[:, None] ** al).astype(np.float32)
        L = self._L
        sa = next((x for x in self.C if x["short"] == "ROSMAP_SEQ_all"), None)
        new_conf = [T for T in G["A"] if T.split("@")[0].endswith("_conf") and T not in G["w_eng"]]
        if L is not None and sa is not None and new_conf:
            ids = pd.Index(np.asarray(sa["indiv"]).astype(str))
            common = [i for i in ids if i in L.index]
            if len(common) >= 60:
                Xs = sa["X"].iloc[[ids.get_loc(i) for i in common]]
                Xs = Xs[[c for c in Xs.columns if c in self.kpos_all]]
                _R["eng_src13"] = (Xs.values.astype(float), np.array([self.kpos_all[c] for c in Xs.columns]), L.loc[common], np.arange(len(common)))
                bases = [T for T in new_conf if "@" not in T]
                self.pool("_job_engage13", bases, "engagement weights of evidence-weighted targets")
                for T in bases:
                    p = os.path.join(self.J, "engage13", _safe(T) + ".pkl")
                    if os.path.exists(p):
                        w = pd.read_pickle(p)
                        for nm in (T, f"{T}@dil0.5", f"{T}@dil1"):
                            if nm in G["A"]:
                                G["w_eng"][nm] = w
                _R.pop("eng_src13", None)
        self.Ts = list(G["A"])
        self.configs = [(T, c, W, M) for T in self.Ts for c in self.colls for W in self.Ws for M in m9.METHODS]
        # NanoString processed file as a sensitivity cohort
        pp = cfg.get("mirna_matrix_processed")
        if pp and os.path.exists(pp):
            try:
                raw, _ = mb.load_mirna_matrix(pp, _q)
                P0, _ = mb.load_phenotypes(list(raw.index), cfg.get("mirna_meta_processed"), cfg["clinical"], _q)
                ind = P0.individualID.astype(str).values
                K = c3.to_keys(np.power(2.0, raw.astype(float)), self.canon)
                K = K[[c for c in self.D["NS"]["keys"] if c in K.columns]]
                d = self._cohort("NS_proc", [(K, P0, ind, "NanoString")])
                X, rows = d.pop("raw_blocks")[0]
                X = X[[c for c in X.columns if c in self.kpos_all]]
                d["blocks"] = [dict(rows=np.asarray(rows), Xv=X.values.astype(np.float64), kidx=np.array([self.kpos_all[c] for c in X.columns]),
                                    keys=list(X.columns))]
                d["keys"] = list(X.columns)
                self.D["NS_proc"] = d
                log(f"NanoString processed file kept as sensitivity cohort NS_proc: {d['n']} people, {len(d['keys'])} miRNA keys")
            except Exception as e:  # noqa: BLE001
                log(f"NS_proc not built: {e}")
        # DATA_NS: mRNA differences among NanoString people (used only where nobody is on NanoString)
        if L is not None and "NS" in self.D:
            t = next((x for x in self.D["NS"]["tasks"] if x["name"] == "AD_vs_CTRL"), None)
            if t is not None:
                _, rows, _, y = t["tiers"][0]
                w = data_weights(L, self.D["NS"]["groups"][rows], y, "binary", GI)
                if w is not None:
                    G["w"]["DATA_NS"] = w
                    log(f"DATA_NS weights: {int((w > 0).sum())} genes")
        self.make_versions()
        _R.update(D=self.D, L=L, G=G, Ws=list(self.Ws))
        log(f"run-4 prepare: {len(self.Ts)} target models (with dilution and evidence-weighted variants) -> {len(self.configs)} combinations; "
            f"cohorts {', '.join(self.D)}")

    def make_versions(self):
        """Pre-specified miRNA sets of each cohort; the same set feeds the pathway scores and the single-miRNA models."""
        rows = []
        fam = self.qc13.get("mirgenedb")
        K = self.qc13.get("seq_counts")
        tech = self.qc13.get("seq_technical")
        rel = {}
        pr = getattr(self, "pairs230", None)
        if pr is not None:
            a, b = pr[0]["blocks"][0], pr[1]["blocks"][0]
            ka, kb = list(a["keys"]), list(b["keys"])
            for kk in sorted(set(ka) & set(kb)):
                xa, xb = np.log2(a["Xv"][:, ka.index(kk)] + 1), np.log2(b["Xv"][:, kb.index(kk)] + 1)
                if np.std(xa) > 0 and np.std(xb) > 0:
                    rel[kk] = stats.spearmanr(xa, xb)
            if rel:
                ks = list(rel)
                q = p8.bh(np.array([rel[kk][1] for kk in ks]))
                rel = {kk: (rel[kk][0], qq) for kk, qq in zip(ks, q)}
        for base in ("NS", "SEQ_new"):
            d = self.D.get(base)
            if d is None or len(d["blocks"]) != 1:
                continue
            keys = list(d["blocks"][0]["keys"])
            tab = pd.DataFrame(index=keys)
            tab["cohort"] = base
            tab["mirgenedb"] = [bool(fam) and bool(family_tokens(kk)) and family_tokens(kk) <= fam for kk in keys] if fam else np.nan
            if base == "SEQ_new" and K is not None:
                Kk = K.reindex(columns=keys)
                lib = K.sum(1).replace(0, np.nan)
                cpm = Kk.div(lib, axis=0) * 1e6
                tab["frac_people_10_reads"] = (Kk >= 10).mean().values
                tab["median_cpm"] = cpm.median().values
                tab["detected"] = (tab.frac_people_10_reads >= 0.9) & (tab.median_cpm >= 10)
                lc = np.log2(cpm + 1)
                ll = np.log(lib)
                tab["rho_library_size"] = [stats.spearmanr(lc[c], ll, nan_policy="omit")[0] if lc[c].std() > 0 else np.nan for c in keys]
                tech_ok = tab.rho_library_size.abs() < 0.5
                if tech is not None and len(tech) and "rin" in tech:
                    rin = tech.rin.reindex(lc.index)
                    tab["rho_rin"] = [stats.spearmanr(lc[c], rin, nan_policy="omit")[0] if lc[c].std() > 0 else np.nan for c in keys]
                    tech_ok &= ~(tab.rho_rin.abs() >= 0.5)
                tab["technical_ok"] = tech_ok
            elif base == "NS" and self.qc13.get("ns_detected") is not None:
                tab["frac_people_detected"] = self.qc13["ns_detected"].reindex(keys).values
                tab["detected"] = tab.frac_people_detected >= 0.5
            tab["crossplatform_rho"] = [rel.get(kk, (np.nan, np.nan))[0] for kk in keys]
            tab["crossplatform_fdr"] = [rel.get(kk, (np.nan, np.nan))[1] for kk in keys]
            tab["crossplatform_ok"] = (tab.crossplatform_rho > 0) & (tab.crossplatform_fdr < 0.10)
            sets = {}
            if fam:
                sets["S2_MirGeneDB"] = (tab.mirgenedb == True, False)  # noqa: E712
            if "detected" in tab:
                sets["S3_detection"] = (tab.detected == True, False)  # noqa: E712
            if base == "SEQ_new" and "technical_ok" in tab:
                sets["S4_technical"] = (tab.technical_ok == True, True)  # noqa: E712
            elif base == "NS":
                sets["S4_technical"] = (pd.Series(True, index=keys), True)
            if rel:
                sets["S5_crossplatform"] = (tab.crossplatform_ok, False)
            if base == "SEQ_new":
                parts = [sets[s][0] for s in ("S2_MirGeneDB", "S3_detection", "S4_technical") if s in sets]
                if parts:
                    s6 = np.logical_and.reduce(parts)
                    sets["S6_all"] = (pd.Series(s6, index=keys), "S4_technical" in sets)
                    if "S5_crossplatform" in sets:
                        sets["S7_all_and_crossplatform"] = (pd.Series(s6, index=keys) & tab.crossplatform_ok, "S4_technical" in sets)
            else:
                parts = [sets[s][0] for s in ("S2_MirGeneDB", "S3_detection") if s in sets]
                if parts:
                    sets["S6_all"] = (pd.Series(np.logical_and.reduce(parts), index=keys), False)
            for v, (mask, tech_first) in sets.items():
                m = np.asarray(mask, bool)
                tab[v] = m
                nd = self._version(d, f"{base}|{v}", m, tech_first)
                rows.append(dict(cohort=base, version=v, mirna_keys=int(m.sum()), of=len(keys), analysed=nd is not None,
                                 technical_covariates=tech_first))
                if nd is not None:
                    self.D[f"{base}|{v}"] = nd
            self.qc13[f"table_{base}"] = tab.reset_index().rename(columns={"index": "mirna_key"})
        self.qc13["versions"] = pd.DataFrame(rows)
        self.log("miRNA sets: " + "; ".join(f"{r['cohort']}|{r['version']} {r['mirna_keys']}/{r['of']}" for r in rows))

    def _version(self, d, name, mask, tech_first):
        if mask.sum() < MIN_KEYS:
            return None
        b = d["blocks"][0]
        nb = dict(b, Xv=b["Xv"][:, mask], kidx=b["kidx"][mask], keys=[kk for kk, m in zip(b["keys"], mask) if m])
        nd = dict(d, name=name, blocks=[nb], keys=nb["keys"])
        if tech_first:
            tasks = []
            for t in d["tasks"]:
                tech = [x for x in t["tiers"] if x[0] == "technical"]
                tasks.append(dict(t, tiers=tech + [x for x in t["tiers"] if x[0] != "technical"]) if tech else t)
            nd["tasks"] = tasks
        return nd

    # ------------------------------------------------------------------------------------------------ screen and freeze
    def screen(self):
        super().screen()
        S = pd.read_csv(os.path.join(self.T, "S1_screen_all_combinations.tsv"), sep="\t")
        disc = "NS_AD_vs_CTRL_PW+clin"
        cols = ["T", "collection", "W", "method"]

        def best(g):
            g = g[g[disc].notna()]
            return tuple(g.loc[g[disc].idxmax(), cols]) if len(g) else None
        newest = getattr(self.eng, "newest_mtb", None)
        isbase = ~S["T"].str.contains("@") & ~S["T"].str.endswith("_conf")
        fz = [("ROSMAP primary (pre-specified)", ("tarbase_all", "KEGG", "PRIOR", "SUM")),
              ("ROSMAP reference (pre-specified)", tuple(self.ref)),
              ("miRTarBase all evidence (pre-specified)", (f"mtb_{newest}_all", "KEGG", "UNIFORM", "SUM")),
              ("best overall (NanoString screen)", best(S)),
              ("best with target dilution (NanoString screen)", best(S[S["T"].str.contains("@dil")])),
              ("best with evidence-weighted targets (NanoString screen)", best(S[S["T"].str.split("@").str[0].str.endswith("_conf")])),
              ("best without a disease gene list (NanoString screen)", best(S[isbase & (S.W != "PRIOR")]))]
        bo = dict(fz)["best overall (NanoString screen)"]
        if bo is not None and self._L is not None:
            fz.append(("DATA weights, training folds (on best overall)", (bo[0], bo[1], "DATA", bo[3])))
            if "DATA_NS" in self.G["w"]:
                fz.append(("DATA_NS weights, NanoString people (on best overall; not used in NanoString)", (bo[0], bo[1], "DATA_NS", bo[3])))
        frozen, labels = {}, {}
        for lab, c in fz:
            if c is None or c[0] not in self.G["A"] or c[1] not in self.G["coll"]:
                continue
            k = m10.key(c)
            if k not in frozen:
                frozen[k] = tuple(c)
                labels[k] = lab
            else:
                labels[k] += "; " + lab
        h = hashlib.sha256(open(os.path.join(self.T, "S1_screen_all_combinations.tsv"), "rb").read()).hexdigest()
        rows = []
        for k, c in frozen.items():
            r = S[(S["T"] == c[0]) & (S.collection == c[1]) & (S.W == c[2]) & (S.method == c[3])]
            rows.append(dict(config=k, label=labels[k], T=c[0], collection=c[1], W=c[2], method=c[3],
                             NS_screen_auc=r[disc].iloc[0] if len(r) else np.nan,
                             frozen_at=_dt.datetime.now().isoformat(timespec="seconds"), screen_table_sha256=h))
        self.tsv(pd.DataFrame(rows), "X0_frozen_configurations.tsv")
        with open(os.path.join(self.out, "frozen_configurations.json"), "w") as fh:
            json.dump(dict(rule=PLAN13["frozen_selection"], screen_table_sha256=h, configurations=rows), fh, indent=1, default=str)
        self.frozen13, self.labels13 = frozen, labels
        static = {k: c for k, c in frozen.items() if c[2] not in ("DATA", "DATA_NS")}
        self.deep = static
        self.full = list(static)
        self.overall = m10.key(bo) if bo is not None else next(iter(static))
        _R.update(deep=static, deep13=frozen, labels13=labels)
        newest_all = f"mtb_{newest}_all"
        pairs = []
        labs = sorted({T.rsplit("_", 1)[0] for T in self.G["A"] if re.match(r"^mtb_.+_(strong|all)$", T)})
        for lb in labs:
            if f"{lb}_all" in self.G["A"] and f"{lb}_strong" in self.G["A"]:
                pairs.append((f"{lb}_all", f"{lb}_strong", f"{lb}: all evidence vs strong evidence"))
            if f"{lb}_conf" in self.G["A"] and f"{lb}_all" in self.G["A"]:
                pairs.append((f"{lb}_conf", f"{lb}_all", f"{lb}: evidence-weighted vs all"))
        for a, b in (("tarbase_all", newest_all), ("tarbase_all", f"mtb_{newest}_strong"), ("tarbase_conf", "tarbase_all")):
            if a in self.G["A"] and b in self.G["A"]:
                pairs.append((a, b, f"{a} vs {b}"))
        for T in ("tarbase_all", newest_all):
            for al in ("0.5", "1"):
                if f"{T}@dil{al}" in self.G["A"]:
                    pairs.append((f"{T}@dil{al}", T, f"{T}: dilution {al} vs none"))
        _R["evidence_pairs"] = pairs
        self.log(f"frozen before any validation result: {len(frozen)} configurations -> " + "; ".join(f"{labels[k]}: {k}" for k in frozen))

    # ------------------------------------------------------------------------------------------------ models
    def eval_list(self):
        main = [(c, t) for c in ("NS", "SEQ_new") for t in TUNED_TASKS]
        ver = [(c, "AD_vs_CTRL") for c in self.D if "|" in c] + ([("NS_proc", "AD_vs_CTRL")] if "NS_proc" in self.D else [])
        return main, ver

    def deep_models(self):
        main, ver = self.eval_list()
        key_cfgs = [k for k, lab in self.labels13.items() if re.match(r"(ROSMAP primary|ROSMAP reference|best overall)", lab)]
        jobs = []
        for k in [k for k in self.frozen13 if k in self.deep][:2] + ([self.overall] if self.overall in self.deep else []):
            for c in ("NS", "SEQ_new"):
                jobs.append(("_job_age", (k, c)))
        jobs = list(dict.fromkeys(jobs))
        for k in self.frozen13:
            for c, t in main:
                for blk in sorted(BLOCKS, key=lambda b: b not in ("integrated", "miRNAs + pathways")):
                    jobs.append(("_job_tuned13", (k, c, t, blk)))
        for k in key_cfgs:
            for c, t in ver:
                for blk in BLOCKS:
                    jobs.append(("_job_tuned13", (k, c, t, blk)))
        for c in ("NS", "SEQ_new"):
            for coll in self.colls:
                jobs.append(("_job_evidence13", (c, coll)))
        for k in self.frozen13:
            for trn in ("SEQ_all", "NS"):
                jobs.append(("_job_geo13", (k, trn)))
        for k in self.deep:
            for c in ("NS", "SEQ_new"):
                jobs.append(("_job_curve13", (k, c, "AD_vs_CTRL")))
        for k in self.deep:
            for c in ("NS", "SEQ_new"):
                for t in ("AD_vs_CTRL", "mmse_lv"):
                    jobs.append(("_job_perm", (k, c, t)))
                    jobs.append(("_job_external2", (k, c, "SEQ_new" if c == "NS" else "NS", t, tuple(m10.LIGHT))))
        for k in list(self.deep)[:2] + [self.overall]:
            for c in ("NS", "SEQ_new"):
                for t in ("AD_vs_CTRL", "mmse_lv"):
                    for fs in ("PW", "GR"):
                        jobs.append(("_job_explain", (k, c, t, fs)))
        Wp = [w for w in self.G["w"] if w == "UNIFORM" or w.startswith("PRIOR")]
        for T in [T for T in self.Ts if "@" not in T]:
            for W in Wp:
                jobs.append(("_job_prior", (T, W)))
        jobs = list(dict.fromkeys(jobs))
        self.pool("_job_any13", jobs, "run-4 models (tuned comparisons, nulls, transfer, GEO, target models, age, prior)")
        cj = [("_job_compare13", (k, c, t)) for k in self.frozen13 for c, t in main] + \
             [("_job_compare13", (k, c, t)) for k in key_cfgs for c, t in ver] + \
             [("_job_rep13", (k, c, t)) for k in self.frozen13 for c in ("NS", "SEQ_new") for t in ("AD_vs_CTRL", "mmse_lv")]
        self.pool("_job_any13", cj, "paired comparisons and repeated CV")

    # ------------------------------------------------------------------------------------------------ collect
    def collect(self):
        try:
            super().collect()
        except Exception as e:  # noqa: BLE001
            self.log(f"earlier collect steps: {e}\n{traceback.format_exc()}")
        self.collect13()

    def collect13(self):
        for base in ("NS", "SEQ_new"):
            tb = self.qc13.get(f"table_{base}")
            if tb is not None:
                self.tsv(tb, f"Q1_{base}_mirna_qc.tsv")
        if self.qc13.get("versions") is not None:
            v = self.qc13["versions"].copy()
            v["mirgenedb_file"] = self.qc13.get("mirgenedb_file")
            self.tsv(v, "Q2_mirna_set_versions.tsv")
        tc = self.qc13.get("seq_technical")
        if tc is not None and len(tc):
            self.tsv(pd.DataFrame(dict(variable=tc.columns, people=[int(tc[c].notna().sum()) for c in tc.columns])), "Q3_sequencing_technical_variables.tsv")
        if getattr(self, "GEO", None):
            self.tsv(pd.DataFrame([dict(cohort=g, people=len(x["y_ad"]), AD=int((x["y_ad"] == 1).sum()), controls=int((x["y_ad"] == 0).sum()),
                                        mirna_keys=len(x["blocks"][0]["keys"])) for g, x in self.GEO.items()]), "X0b_external_cohorts.tsv")
        acc = dict(rows=[], cmp=[], over=[], params=[])
        for f in glob.glob(os.path.join(self.J, "compare", "*.pkl")):
            o = pd.read_pickle(f)
            for a in acc:
                acc[a] += o.get(a, [])
        if acc["rows"]:
            R = pd.concat(acc["rows"], ignore_index=True)
            self.tsv(R, "T1_tuned_models_all_metrics.tsv.gz")
            R["metric"] = np.where(R.kind == "binary", R.get("pooled_auc", np.nan), R.get("pooled_spearman", np.nan))
            best = []
            for keys, g in R.groupby(["config", "cohort", "task", "features"]):
                g = g.dropna(subset=["metric"])
                if not len(g):
                    continue
                r = g.loc[g.metric.idxmax()]
                lr = g[g.alg == "LR_L2"].metric
                st = g[g.alg == "Stacking"].metric
                best.append(dict(config=keys[0], label=r.get("label"), cohort=keys[1], version=r.get("version"), task=keys[2], features=keys[3],
                                 best_learner=r.alg, best=r.metric, auc_ci_low=r.get("auc_ci_low"), auc_ci_high=r.get("auc_ci_high"),
                                 LR_L2=lr.iloc[0] if len(lr) else np.nan, Stacking=st.iloc[0] if len(st) else np.nan,
                                 median_over_learners=g.metric.median(), n=r.n))
            self.tsv(pd.DataFrame(best), "T4_tuned_best_per_family.tsv")
        if acc["cmp"]:
            Cm = pd.DataFrame(acc["cmp"])
            Cm["fdr"] = p8.bh(Cm.p.fillna(1).values)
            self.tsv(Cm, "T2_tuned_paired_comparisons.tsv.gz")
        if acc["over"]:
            self.tsv(pd.DataFrame(acc["over"]), "T3_tuned_comparisons_over_learners.tsv")
        if acc["params"]:
            Pm = pd.DataFrame(acc["params"])
            self.tsv(Pm, "T6_tuned_hyperparameters.tsv.gz")
            if "s__r" in Pm:
                ps = Pm[Pm.alg == "PSR"].groupby(["config", "cohort", "task", "features"]).s__r.value_counts().rename("folds").reset_index()
                self.tsv(ps, "T6b_psr_mirna_weight_chosen.tsv")
        rp = []
        for f in glob.glob(os.path.join(self.J, "rep", "*.pkl")):
            rp += pd.read_pickle(f)
        if rp:
            Rp = pd.DataFrame(rp)
            Rp["fdr"] = p8.bh(Rp.corrected_t_p.fillna(1).values)
            self.tsv(Rp, "T5_tuned_repeated_cv.tsv")
        gg = []
        for f in glob.glob(os.path.join(self.J, "geo13all", "*.pkl")):
            gg += pd.read_pickle(f)
        if gg:
            self.tsv(pd.DataFrame(gg), "T7_external_geo_transfer.tsv")
        cv = []
        for f in glob.glob(os.path.join(self.J, "curve", "*.pkl")):
            cv += pd.read_pickle(f)
        if cv:
            Cv = pd.DataFrame(cv)
            self.tsv(Cv, "T8_learning_curves_all_splits.tsv.gz")
            s1, gn, tr_ = curve_summaries(Cv)
            self.tsv(s1, "T8b_learning_curves_mean_auc.tsv")
            self.tsv(gn, "T8c_learning_curve_gains.tsv")
            self.tsv(tr_, "T8d_gain_vs_training_size.tsv")
        self.size_relation()
        ev = []
        for f in glob.glob(os.path.join(self.J, "evidence", "*.pkl")):
            ev += pd.read_pickle(f)
        if ev:
            E = pd.DataFrame(ev)
            E["fdr"] = p8.bh(E.p.fillna(1).values)
            self.tsv(E, "E3_target_model_comparisons.tsv.gz")
            s = []
            for (c, lab), g in E.groupby(["cohort", "comparison"]):
                dd = g.difference.dropna()
                if not len(dd):
                    continue
                pos = int((dd > 0).sum())
                s.append(dict(cohort=c, comparison=lab, combinations=len(dd), median_auc_a=g.auc_a.median(), median_auc_b=g.auc_b.median(),
                              median_difference=dd.median(), a_better=pos, a_significantly_better=int(((g.difference > 0) & (g.p < 0.05)).sum()),
                              b_significantly_better=int(((g.difference < 0) & (g.p < 0.05)).sum()),
                              sign_test_p=stats.binomtest(pos, len(dd)).pvalue,
                              wilcoxon_p=stats.wilcoxon(dd)[1] if len(dd) >= 5 and (dd != 0).any() else np.nan))
            self.tsv(pd.DataFrame(s), "E4_target_model_comparison_summary.tsv")

    def size_relation(self):
        """Gain of pathway scores over single miRNAs in every test cohort (ROSMAP CV, GEO transfer) against its size."""
        rows = []
        p = os.path.join(self.T, "T2_tuned_paired_comparisons.tsv.gz")
        if os.path.exists(p):
            Cm = pd.read_csv(p, sep="\t")
            h = Cm[(Cm.task == "AD_vs_CTRL") & (Cm.comparison == "pathways vs miRNAs") & (Cm.alg == Cm.comparator_alg) & Cm.alg.isin(["LR_L2", "ElasticNet", "Stacking"])]
            for _, r in h.iterrows():
                rows.append(dict(config=r.config, label=r.get("label"), test_cohort=r.cohort, setting="ROSMAP, 10-fold CV", alg=r.alg, n_test=r.n,
                                 n_train=round(0.9 * r.n), auc_pathways=r.value_a, auc_mirnas=r.value_b, gain=r.difference, se=r.se, p=r.p))
        p = os.path.join(self.T, "T7_external_geo_transfer.tsv")
        if os.path.exists(p):
            T7 = pd.read_csv(p, sep="\t")
            v = T7[T7.features == "pathways vs miRNAs"]
            base = T7[~T7.features.str.contains(" vs ")]
            for _, r in v.iterrows():
                a = base[(base.config == r.config) & (base.train == r.train) & (base.test == r.test) & (base.alg == r.alg)]
                pa = a[a.features == "pathways"].auc
                pb = a[a.features == "miRNAs"].auc
                ntr = len(self.D[r.train]["tasks"][0]["tiers"][0][3]) if r.train in self.D else np.nan
                rows.append(dict(config=r.config, label=r.get("label"), test_cohort=r.test, setting=f"trained on {r.train}, applied to GEO",
                                 alg=r.alg, n_test=r.n_test, n_train=ntr, auc_pathways=pa.iloc[0] if len(pa) else np.nan,
                                 auc_mirnas=pb.iloc[0] if len(pb) else np.nan, gain=r.auc, se=np.nan, p=r.delong_p))
        if not rows:
            return
        R = pd.DataFrame(rows)
        R["se"] = R.se.fillna(R.gain.abs() / stats.norm.isf(np.clip(R.p, 1e-12, 0.9999) / 2))
        R["independent_people"] = R.test_cohort.isin(["NS", "SEQ_new"]) | (R.setting == "trained on SEQ_all, applied to GEO")
        self.tsv(R, "T9_gain_by_test_cohort_size.tsv")
        out = []
        for (k, alg), g in R[R.independent_people].groupby(["config", "alg"]):
            g = g.dropna(subset=["gain", "se"])
            g = g[g.se > 0]
            if len(g) >= 3:
                w = 1 / g.se ** 2
                X = np.column_stack([np.ones(len(g)), np.log2(g.n_test.astype(float))])
                beta = np.linalg.solve(X.T @ (X * w.values[:, None]), X.T @ (w.values * g.gain.values))
                cov = np.linalg.inv(X.T @ (X * w.values[:, None]))
                se_b = np.sqrt(cov[1, 1])
                out.append(dict(config=k, alg=alg, cohorts=len(g), slope_per_doubling_of_test_size=beta[1], se=se_b,
                                p=2 * stats.norm.sf(abs(beta[1] / se_b)), spearman_gain_vs_size=stats.spearmanr(g.n_test, g.gain)[0],
                                test_sizes=", ".join(str(int(x)) for x in sorted(g.n_test))))
        if out:
            self.tsv(pd.DataFrame(out), "T9b_gain_vs_test_size_metaregression.tsv")

    # ------------------------------------------------------------------------------------------------ figures
    def figures(self):
        try:
            super().figures()
        except Exception as e:  # noqa: BLE001
            self.log(f"earlier figures: {e}")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        os.makedirs(self.F, exist_ok=True)
        p = os.path.join(self.T, "T4_tuned_best_per_family.tsv")
        if os.path.exists(p):
            B = pd.read_csv(p, sep="\t")
            fams = ["clinical", "miRNAs + clinical", "miRNAs (matched) + clinical", "pathways + clinical", "specific pathways + clinical",
                    "miRNAs + pathways + clinical", "Fusion + clinical", "PSR + clinical"]
            for k in B.config.unique():
                g = B[(B.config == k) & (B.task == "AD_vs_CTRL")]
                cohorts = [c for c in ["NS", "NS_proc"] + sorted(c for c in g.cohort.unique() if c.startswith("NS|")) + ["SEQ_new"]
                           + sorted(c for c in g.cohort.unique() if c.startswith("SEQ_new|")) if c in set(g.cohort)]
                if not cohorts:
                    continue
                fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.28 * len(cohorts)))
                yy = np.arange(len(cohorts))[::-1]
                cols = {"clinical": ("#999999", "s"), "miRNAs + clinical": ("#C27C0E", "o"), "miRNAs (matched) + clinical": ("#E8B04B", "o"),
                        "pathways + clinical": ("#1F3F73", "D"), "specific pathways + clinical": ("#5B8DB8", "D"),
                        "miRNAs + pathways + clinical": ("#6B4C9A", "^"), "Fusion + clinical": ("#2E8B57", "P"), "PSR + clinical": ("#B2182B", "X")}
                for fam in fams:
                    h = g[g.features == fam].set_index("cohort").reindex(cohorts)
                    if h.best.notna().any():
                        c_, mk = cols[fam]
                        ax.plot(h.best.values, yy, mk, color=c_, ms=4, ls="none", label=fam)
                ax.axvline(0.5, color="#DDDDDD", lw=0.8, zorder=0)
                ax.set_yticks(yy)
                ax.set_yticklabels(cohorts, fontsize=6)
                ax.set_xlabel("AD vs control AUC, best nested-tuned learner (10-fold grouped CV)")
                ax.set_title(f"{self.labels13.get(k, '')}: {k.replace('|', ' x ')}", loc="left", fontsize=7)
                ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=4)
                fig.savefig(os.path.join(self.F, f"F8_tuned_families__{_safe(m10.fkey(self.frozen13[k]))}.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "E3_target_model_comparisons.tsv.gz")
        if os.path.exists(p):
            E = pd.read_csv(p, sep="\t")
            labs = sorted(E.comparison.unique())
            from matplotlib.ticker import MaxNLocator
            fig, axs = plt.subplots(1, 2, figsize=(7.2, 1.1 + 0.3 * len(labs)), sharey=True)
            fig.subplots_adjust(wspace=0.12)
            rng = np.random.default_rng(0)
            for ax, c in zip(axs, ("NS", "SEQ_new")):
                for i, lab in enumerate(labs):
                    h = E[(E.cohort == c) & (E.comparison == lab)].difference.dropna()
                    ax.scatter(h, i + rng.uniform(-0.15, 0.15, len(h)), s=5, color="#1F3F73", alpha=0.5)
                    if len(h):
                        ax.plot([h.median()] * 2, [i - 0.3, i + 0.3], color="#B2182B", lw=1.5)
                ax.axvline(0, color="#999999", lw=0.8)
                ax.set_yticks(range(len(labs)))
                ax.set_yticklabels(labs, fontsize=6)
                ax.set_xlabel("AUC difference (first minus second)")
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.set_title(c.replace("SEQ_new", "sequencing").replace("NS", "NanoString"), loc="left")
            fig.suptitle("Target models on the same people and folds: each dot one combination of gene groups, weights and scoring method; "
                         "red bar = median", fontsize=6, y=1.02)
            fig.savefig(os.path.join(self.F, "F9_target_models.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)
        p = os.path.join(self.T, "T8b_learning_curves_mean_auc.tsv")
        if os.path.exists(p):
            s1 = pd.read_csv(p, sep="\t")
            gn = pd.read_csv(os.path.join(self.T, "T8c_learning_curve_gains.tsv"), sep="\t")
            sty = {"clinical": ("#999999", "s"), "miRNAs + clinical": ("#C27C0E", "o"), "miRNAs (matched) + clinical": ("#E8B04B", "o"),
                   "pathways + clinical": ("#1F3F73", "D"), "PSR + clinical": ("#B2182B", "X")}
            for k in s1.config.unique():
                fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
                for j, c in enumerate(("NS", "SEQ_new")):
                    ax = axs[0, j]
                    for fam, (col, mk) in sty.items():
                        h = s1[(s1.config == k) & (s1.cohort == c) & (s1.features == fam) & (s1.alg == ("PSR" if fam.startswith("PSR") else "LR_L2"))]
                        if len(h):
                            h = h.sort_values("n_train")
                            ax.errorbar(h.n_train, h["mean"], yerr=1.96 * h["std"] / np.sqrt(h["count"]), color=col, marker=mk, ms=3, lw=1, label=fam)
                    ax.set_xscale("log", base=2)
                    ax.set_title(c.replace("SEQ_new", "sequencing").replace("NS", "NanoString"), loc="left")
                    ax.set_ylabel("test AUC (mean of 20 splits)")
                    ax = axs[1, j]
                    for cp, col in (("pathways + clinical vs miRNAs + clinical", "#1F3F73"), ("pathways + clinical vs clinical", "#999999"),
                                    ("PSR + clinical vs miRNAs + clinical", "#B2182B")):
                        h = gn[(gn.config == k) & (gn.cohort == c) & (gn.comparison == cp) & (gn.alg == "LR_L2")].sort_values("n_train")
                        if len(h):
                            ax.fill_between(h.n_train, h.ci_low, h.ci_high, color=col, alpha=0.15, lw=0)
                            ax.plot(h.n_train, h.mean_gain, color=col, lw=1.2, label=cp)
                    ax.axhline(0, color="#666666", lw=0.8)
                    ax.set_xscale("log", base=2)
                    ax.set_xlabel("training people")
                    ax.set_ylabel("AUC gain (95% CI over splits)")
                ns_ = sorted(s1[s1.config == k].n_train.unique())
                for ax in axs.ravel():
                    ax.set_xticks(ns_)
                    ax.set_xticklabels([str(int(v)) for v in ns_], fontsize=6)
                    ax.minorticks_off()
                h0, l0 = axs[0, 0].get_legend_handles_labels()
                h1, l1 = axs[1, 0].get_legend_handles_labels()
                fig.suptitle(f"{self.labels13.get(k, '')}: {k.replace('|', ' x ')}", fontsize=7, x=0.01, ha="left")
                fig.tight_layout(rect=(0, 0.1, 1, 1))
                fig.legend(h0 + h1, l0 + l1, frameon=False, fontsize=6, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
                fig.savefig(os.path.join(self.F, f"F11_learning_curves__{_safe(m10.fkey(tuple(k.split('|'))))}.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "T9_gain_by_test_cohort_size.tsv")
        if os.path.exists(p):
            R = pd.read_csv(p, sep="\t")
            R = R[(R.alg == "LR_L2") & R.independent_people]
            if len(R):
                fig, ax = plt.subplots(figsize=(5.0, 3.2))
                for st, mk in zip(sorted(R.setting.unique()), "oDs^v"):
                    h = R[R.setting == st]
                    ax.errorbar(h.n_test, h.gain, yerr=1.96 * h.se, fmt=mk, ms=4, lw=0.8, alpha=0.8, label=st)
                ax.axhline(0, color="#666666", lw=0.8)
                ax.set_xscale("log", base=2)
                nt = sorted(R.n_test.unique())
                ax.set_xticks(nt)
                ax.set_xticklabels([str(int(v)) for v in nt], fontsize=6)
                ax.minorticks_off()
                ax.set_xlabel("people in the test cohort")
                ax.set_ylabel("AUC, pathway scores minus single miRNAs")
                ax.legend(frameon=False, fontsize=6)
                fig.savefig(os.path.join(self.F, "F12_gain_by_test_cohort_size.png"), dpi=300, bbox_inches="tight")
                plt.close(fig)
        p = os.path.join(self.T, "N3_full_vs_processed_per_person.tsv")
        if os.path.exists(p):
            N3 = pd.read_csv(p, sep="\t")
            fig, ax = plt.subplots(figsize=(3.5, 2.6))
            ax.hist(N3.spearman_across_mirnas.dropna(), bins=40, color="#1F3F73")
            ax.axvline(0.8, color="#B2182B", lw=1)
            ax.set_xlabel("per-person Spearman, all-array data vs processed file")
            ax.set_ylabel("people")
            fig.savefig(os.path.join(self.F, "F10_nanostring_verification.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)

    # ------------------------------------------------------------------------------------------------ report
    def report(self):
        try:
            super().report()
        except Exception as e:  # noqa: BLE001
            self.log(f"earlier report: {e}")
        L = [f"# miRBurden ROSMAP run 4 (v{VERSION})", "", "```", json.dumps(PLAN13, indent=1), "```"]
        for nm in ("N2_nanostring_audit_summary.tsv", "Q2_mirna_set_versions.tsv", "X0_frozen_configurations.tsv", "X0b_external_cohorts.tsv",
                   "T4_tuned_best_per_family.tsv", "T3_tuned_comparisons_over_learners.tsv", "T5_tuned_repeated_cv.tsv", "T7_external_geo_transfer.tsv",
                   "T8d_gain_vs_training_size.tsv", "T9_gain_by_test_cohort_size.tsv", "T9b_gain_vs_test_size_metaregression.tsv",
                   "E4_target_model_comparison_summary.tsv"):
            p = os.path.join(self.T, nm)
            if os.path.exists(p):
                L += ["", f"## {nm}", "", "```", pd.read_csv(p, sep="\t").head(150).round(4).to_string(index=False), "```"]
        with open(os.path.join(self.out, "REPORT_rosmap4.md"), "w") as f:
            f.write("\n".join(L) + "\n")


# ======================================================================================================== self-test
def selftest13(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(13)
    res = {}
    # NanoString QC on synthetic raw counts with controls; one failing array
    mir = [f"hsa-miR-{100 + i}" for i in range(120)]
    pos = ["POS_A(128)", "POS_B(32)", "POS_C(8)", "POS_D(2)", "POS_E(0.5)", "POS_F(0.125)"]
    neg = [f"NEG_{c}(0)" for c in "ABCDEFGH"]
    arrays = [f"DLPFC_{100 + i}_{1 + i // 12}{'ABCDEFGHIJKL'[i % 12]}" for i in range(60)]
    lam = np.exp(rng.normal(5, 1.5, len(mir)))
    M = rng.poisson(lam[:, None] * rng.uniform(0.7, 1.3, len(arrays))[None, :])
    Pm = rng.poisson(np.array([128, 32, 8, 2, 0.5, 0.125])[:, None] * 40 * rng.uniform(0.8, 1.2, len(arrays))[None, :])
    Nm = rng.poisson(10, (len(neg), len(arrays)))
    t = pd.DataFrame(np.vstack([M, Pm, Nm]), index=mir + pos + neg, columns=arrays).astype(float)
    t.iloc[len(mir):len(mir) + 6, 5] = t.iloc[len(mir):len(mir) + 6, 5] * 0.05
    final, det, Q, notes = ns_qc(t)
    res["nanostring_raw_counts_detected"] = notes["raw_counts"] and notes["positive_controls"] == 6 and notes["negative_controls"] == 8
    res["nanostring_bad_array_fails_qc"] = (not Q.qc_pass.iloc[5]) and Q.qc_pass.drop(Q.index[5]).mean() > 0.9
    res["nanostring_linearity_computed"] = "linearity_r2" in Q and Q.linearity_r2.drop(Q.index[5]).min() > 0.95
    # mapping through an ID key with a miRNA column; suffix-free fallback
    clin = pd.DataFrame(dict(individualID=[f"R{i:07d}" for i in range(60)], projid=[str(5000 + i) for i in range(60)]))
    idk = pd.DataFrame(dict(projid=[str(5000 + i) for i in range(60)], mirna_id=[re.sub(r"_\d+[A-L]$", "", a) for a in arrays]))
    res_ = make_resolver(clin, [idk.astype(str)])
    mp = [res_(a) for a in arrays]
    res["mapping_through_id_key_without_suffix"] = all(m == f"R{i:07d}" for i, m in enumerate(mp))
    # family tokens and MirGeneDB filter
    res["family_tokens"] = family_tokens("mir-106a+mir-17") == {"106", "17"} and family_tokens("Hsa-Let-7-P1a_5p") == {"let7"} \
        and family_tokens("Hsa-Mir-21_5p") == {"21"} and family_tokens("mir-1246") == {"1246"}
    # data weights use only the rows given
    GI = pd.Index([f"G{i}" for i in range(300)])
    Lm = pd.DataFrame(rng.normal(size=(200, 300)), index=[f"P{i}" for i in range(200)], columns=GI)
    y = (rng.random(200) < 0.5).astype(float)
    Lm.iloc[:, :20] += y[:, None] * 1.0
    w1 = data_weights(Lm, Lm.index[:120], y[:120], "binary", GI)
    y2 = y.copy()
    y2[120:] = 1 - y2[120:]
    w2 = data_weights(Lm, Lm.index[:120], y2[:120], "binary", GI)
    res["data_weights_ignore_other_rows"] = bool(np.allclose(w1, w2))
    res["data_weights_find_signal"] = bool(np.mean(w1[:20] > 0) > 0.8)
    # PSR: chooses r = 0 when miRNAs are noise, r > 0 when they carry signal beyond the pathways
    n = 300
    Pw = rng.normal(size=(n, 10))
    Mn = rng.normal(size=(n, 40))
    yb = (Pw[:, 0] + rng.normal(0, 1, n) > 0).astype(float)
    m_ = make_psr(np.arange(10, 50), "binary", 0)
    m_.fit(np.hstack([Pw, Mn]), yb)
    r_noise = m_.best_params_["s__r"]
    yc = (Pw[:, 0] + 2 * Mn[:, 0] + rng.normal(0, 1, n) > 0).astype(float)
    m_.fit(np.hstack([Pw, Mn]), yc)
    r_sig = m_.best_params_["s__r"]
    res["psr_tunes_mirna_weight"] = r_noise <= 0.1 and r_sig >= 0.3
    # every tuned learner fits and predicts
    Xs = rng.normal(size=(120, 8))
    ys = (Xs[:, 0] + rng.normal(0, 1, 120) > 0).astype(float)
    okb = []
    for a in m9.ALGS_BIN:
        try:
            mdl = make_tuned(a, "binary", 0)
            mdl.fit(Xs, ys)
            okb.append(np.isfinite(m9.predict(mdl, "binary", Xs)).all())
        except Exception:  # noqa: BLE001
            okb.append(False)
    res["tuned_binary_learners"] = all(okb)
    okc = []
    for a in m9.ALGS_CONT:
        try:
            mdl = make_tuned(a, "continuous", 0)
            mdl.fit(Xs, Xs[:, 0] + rng.normal(0, 1, 120))
            okc.append(np.isfinite(m9.predict(mdl, "continuous", Xs)).all())
        except Exception:  # noqa: BLE001
            okc.append(False)
    res["tuned_continuous_learners"] = all(okc)
    fu = make_fusion({"mi": np.arange(4), "pw": np.arange(4, 8)}, "binary", 0)
    fu.fit(Xs, ys)
    res["fusion_fits"] = bool(np.isfinite(m9.predict(fu, "binary", Xs)).all())
    try:
        r3 = m11.selftest11(os.path.join(out, "rosmap3"), _q)
        res.update({f"run3_{a}": v for a, v in r3.items() if isinstance(v, (bool, np.bool_)) and a != "passed"})
    except Exception as e:  # noqa: BLE001
        log(f"run-3 self-test not run: {e}")
        res["run3_selftest_ran"] = False
    res = {k: bool(v) for k, v in res.items()}
    res["passed"] = all(res.values())
    with open(os.path.join(out, "selftest_rosmap4.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"run-4 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


def fetch13(project, log):
    """Gene sets and metabolic models (as in runs 2 and 3); the NanoString GCT comes with the Synapse download."""
    m9.fetch9(project, log)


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
        return 0 if selftest13(args.out, mb.Log(os.path.join(args.out, "selftest_rosmap4.log")))["passed"] else 2
    if args.cmd == "fetch":
        fetch13(args.project, mb.Log())
        return 0
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_rosmap4")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_rosmap4.log"))
    log(f"miRBurden ROSMAP study run 4, v{VERSION}")
    cfg = p5.locate5(args.project, cfg1, log)
    cfg["project"] = args.project
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_rosmap4")
    for ov in ("config_phase2_overrides.json", "config_rosmap_overrides.json"):
        pth = os.path.join(args.project, ov)
        if os.path.exists(pth):
            cfg.update(json.load(open(pth)))
    if args.workers:
        cfg["workers"] = args.workers
    with open(os.path.join(out_dir, "analysis_plan_rosmap4.json"), "w") as fh:
        json.dump(dict(PLAN13, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return Rosmap4(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
