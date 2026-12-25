#!/usr/bin/env python
"""
miRBurden phase 4: gene-level miRNA pressure scores (PRS-like, per individual, per gene), with every CRISPR gene
weight and every miRNA-target resource, within and across cohorts.

For individual i, gene g, target resource T (validated-strong ... all-predicted) and CRISPR gene weight w:
    pressure      P_ig = sum_m x_im * A_mg            x_im = miRNA abundance (CPM, linear), A_mg = 1 if g is a target of m
    gene risk     R_ig = w_g * P_ig                   (the user's definition)
    PRS-like sum  S_i  = sum_g w_g * Pz_ig            Pz = per-gene standardized log2 pressure, w centred over genes
Note: the association of R_ig with an outcome does not depend on w_g (a constant per gene); the weights matter for
(a) the individual sum S_i and (b) the across-gene ENRICHMENT test: do genes on which neurons depend for survival
receive more (or less) miRNA pressure in AD than other genes?  That test is calibrated by permuting AD labels (keeps
the correlation between genes) and, as a second null, by permuting gene weights within target-degree deciles.

Cohorts (all with their own statistics, then meta-analysed across INDEPENDENT individuals):
    ROSMAP NanoString (525), ROSMAP small RNA-seq (all 672; and the ~440 not on NanoString = independent),
    GEO GSE354056, GSE309036, GSE48552.
Outputs: per-gene effects for every resource and cohort, per-gene meta-analysis, between-cohort concordance,
enrichment for every resource x CRISPR weight, PRS-like sums, mRNA engagement (does pressure lower target mRNA?),
mature-level sensitivity, figures, report. Individual-level matrices are written to results/private_phase4 (not zipped).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirburden as mb  # noqa: E402
import mirburden2 as m2  # noqa: E402
import mirburden3 as p3  # noqa: E402
import mirburden3_core as c3  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "4.0.0"
PLAN4 = {
    "version": VERSION, "seed": 20261217,
    "pressure": "P_ig = sum over expressed miRNA keys of CPM_im * A_mg (stem-level keys; A binary)",
    "analysis_scale": "log2(P + 1), standardized within cohort",
    "min_targeting_mirnas": 2,
    "gene_weights": "every CRISPR/essentiality vector of the engine (INT of -gene score: larger = more needed) plus "
                    "binary hit vectors (negative / positive hits) for every screen with >= 30 hits",
    "target_resources": "every target source the engine builds (miRTarBase releases strong/all and evidence tiers, "
                        "TarBase all/low/high/neural, consensus, TargetScan); duplicate files are skipped",
    "per_gene_tests": "ROSMAP: covariate-adjusted logistic score test (age, sex, PMI) and linear tests for Braak, "
                      "CERAD, MMSE, cognitive resilience; dominant-axis (miRNA PC1) adjusted AD test; GEO: Hedges g",
    "enrichment_statistic": "Pearson correlation across genes between rank(w) and the per-gene AD z",
    "nulls": {"label": "AD labels permuted (within sex where known), all genes re-tested: B = n_perm_label",
              "gene": "weights permuted within target-degree deciles: B = n_perm_gene"},
    "n_perm_label": 1000, "n_perm_gene": 2000, "n_perm_prs_gene": 200,
    "independent_meta_set": ["ROSMAP_NS", "ROSMAP_SEQ_new", "GSE354056", "GSE309036", "GSE48552"],
    "primary": {"source": "calibrated source from phase 2 (tarbase_all)", "weight": "screen:Survival",
                "statistic": "enrichment, Stouffer meta over the independent set"},
    "multiplicity": "BH over the whole resource x weight grid of the meta enrichment p-values; per-gene max-T "
                    "(label permutations) within each cohort",
}


def outcomes_for(P, covs):
    O = mb.build_outcomes(P, None, covs)
    if {"mmse_lv", "braak", "cerad_path"} <= set(P.columns):
        v = P.mmse_lv.values.astype(float)
        m = np.isfinite(v) & np.isfinite(P.braak.values) & np.isfinite(P.cerad_path.values)
        if m.sum() > 60:
            C, n = mb.design_matrix(P.loc[m], covs + ["braak", "cerad_path"])
            O.append(dict(name="resilience_mmse_given_pathology", kind="continuous", mask=m, y=v, C=C, Cnames=n,
                          label="MMSE adjusted for Braak and CERAD"))
    return O


def rank_corr_vec(w, Z):
    """corr(rank(w), z) for z = each row of Z (B x G) or a vector."""
    rw = stats.rankdata(w)
    rw = (rw - rw.mean()) / rw.std()
    Z = np.atleast_2d(Z)
    Zc = Z - Z.mean(1, keepdims=True)
    sd = Zc.std(1)
    return (Zc @ rw) / len(rw) / np.where(sd > 0, sd, np.nan)


class Phase4:
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.out = cfg["out_dir4"]
        self.T = os.path.join(self.out, "tables")
        self.F = os.path.join(self.out, "figures")
        self.G = os.path.join(self.out, "tables", "per_gene")
        self.PRIV = cfg["private_dir4"]
        for d in (self.T, self.F, self.G, self.PRIV):
            os.makedirs(d, exist_ok=True)
        self.rng = np.random.default_rng(PLAN4["seed"])
        self.BL = int(cfg.get("n_perm_label", PLAN4["n_perm_label"]))
        self.BG = int(cfg.get("n_perm_gene", PLAN4["n_perm_gene"]))
        self.minT = int(cfg.get("min_targeting_mirnas", PLAN4["min_targeting_mirnas"]))
        self.BP = int(cfg.get("n_perm_prs_gene", PLAN4["n_perm_prs_gene"]))
        self.prs_null = {}
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}
        self.findings = []

    def tsv(self, df, name, folder=None):
        p = os.path.join(folder or self.T, name)
        if name.endswith(".gz"):
            df.to_csv(p, sep="\t", index=False, compression="gzip")
        else:
            mb.write_tsv(df, p)

    def step(self, name, fn):
        self.log(f"===== PHASE 4 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # ============================================================================================ load
    def load(self):
        c, log = dict(self.cfg), self.log
        # skip duplicate miRTarBase files (same size and same first data line)
        seen, files = {}, []
        for p in c["mirtarbase_files"]:
            try:
                with open(p, "rb") as f:
                    f.readline()
                    key = (os.path.getsize(p), f.readline()[:200])
            except OSError:
                continue
            if key in seen:
                log(f"  {os.path.basename(p)} is identical to {os.path.basename(seen[key])}: skipped")
                continue
            seen[key] = p
            files.append(p)
        c["mirtarbase_files"] = files
        c["out_dir2"] = os.path.join(self.out, "engine")
        self.eng = m2.Engine(c, log)
        self.eng.load()
        self.eng.outcomes()
        eng = self.eng
        self.cal_src = self._calibrated_source()
        # binary hit vectors from every screen file
        files = list(dict.fromkeys(list(c.get("crispr_files", [])) + list(c.get("extra_screen_files", []))))
        hits = m2.load_screens_any(files, lambda *a: None)
        nh = 0
        for lab, t in hits.items():
            h = t.hit.astype(str)
            neg = h.str.contains("negative")
            pos = h.str.contains("positive")
            short = mb.screen_name(lab) if lab.lower().startswith("glutamatergic neuron-") and "survival-crispri" in lab.lower() else lab
            if neg.sum() >= 30:
                eng.vec[f"hitneg:{short}"] = pd.Series(neg.astype(float).values, index=t.index)
                nh += 1
            if pos.sum() >= 30:
                eng.vec[f"hitpos:{short}"] = pd.Series(pos.astype(float).values, index=t.index)
                nh += 1
        log(f"gene weights: {len(eng.vec)} vectors ({nh} binary hit vectors)")
        self.tsv(pd.DataFrame([(k, len(v), float(np.nanmean(v.values))) for k, v in eng.vec.items()],
                              columns=["gene_weight", "n_genes", "mean"]), "S1_gene_weights.tsv")
        # cohorts
        log("cohorts:")
        C = [c3.load_rosmap_nanostring(eng, log)]
        sq = c3.load_rosmap_smallrna(self.cfg, log)
        C += [sq] if sq is not None else []
        C += c3.load_geo(self.cfg, log, self.cfg.get("extra_geo"))
        canon = c3.build_canon([list(x["A"].columns) for x in C])
        self.canon = canon
        for x in C:
            x["K"] = c3.to_keys(x["A"], canon)
            L = c3.logcpm(x["K"])
            x["expr"] = c3.expressed_keys(x["K"], x["kind"])
            x["Lx"] = L[x["expr"]]
            x["X"] = (2 ** x["Lx"] - 1).clip(lower=0)
        ns = C[0]
        ns["O"] = eng.O
        if sq is not None:
            covs = [k for k in ("age_death", "female", "pmi") if k in sq["P"]]
            sq["O"] = outcomes_for(sq["P"], covs)
            new = ~np.isin(sq["indiv"], ns["indiv"])
            sn = dict(sq)
            sn.update(short="ROSMAP_SEQ_new", name="ROSMAP small RNA-seq, individuals not on NanoString",
                      A=sq["A"][new], y=sq["y"][new], P=sq["P"][new], indiv=sq["indiv"][new],
                      braak=sq["braak"][new] if sq["braak"] is not None else None,
                      K=sq["K"][new], Lx=sq["Lx"][new], X=sq["X"][new])
            sq["short"] = "ROSMAP_SEQ_all"
            if new.sum() >= 30:
                sn["O"] = outcomes_for(sn["P"], covs)
                C.insert(2, sn)
            log(f"  ROSMAP small RNA-seq split: {int(new.sum())} individuals not on NanoString (independent), "
                f"{int((~new).sum())} on both platforms")
        for x in C:
            if x.get("O") and "AD_vs_CTRL" not in {o["name"] for o in x["O"]}:
                x["O"] = None  # too few cases/controls for the covariate-adjusted tests: Hedges g is used instead
        for x in C:
            Xc = x["Lx"].values - x["Lx"].values.mean(0)
            U, S, _ = np.linalg.svd(Xc, full_matrices=False)
            x["pc1"] = U[:, 0] * S[0]
        self.C = [x for x in C if np.nansum(x["y"] == 1) >= 5 and np.nansum(x["y"] == 0) >= 5]
        self.indep = [x["short"] for x in self.C if x["short"] in PLAN4["independent_meta_set"]]
        self.allg = pd.Index(sorted(set().union(*[set(v.index) for v in eng.vec.values()])))
        rows = [dict(cohort=x["short"], n=len(x["y"]), cases=int(np.nansum(x["y"] == 1)), controls=int(np.nansum(x["y"] == 0)),
                     expressed_mirna_keys=len(x["expr"]), independent=x["short"] in self.indep) for x in self.C]
        self.tsv(pd.DataFrame(rows), "T0_cohorts.tsv")
        self.summary["cohorts"] = rows
        # resources with identical miRNA-target content (e.g. the same release downloaded twice) are analysed once
        seen, keep = {}, []
        for k, t in eng.src.items():
            sig = (len(t), hash(tuple(sorted(map(tuple, t[["mkey", "gene"]].astype(str).values.tolist())))))
            if sig in seen:
                log(f"  target resource {k} is identical to {seen[sig]}: skipped")
                continue
            seen[sig] = k
            keep.append(k)
        self.sources = keep
        log(f"target resources: {self.sources}")

    def _calibrated_source(self):
        p = self.cfg.get("phase2_calibration_table")
        if p and os.path.exists(p):
            t = pd.read_csv(p, sep="\t")
            t = t[np.isfinite(t.calibration_z)]
            if (t.n_genes >= 5000).any():
                t = t[t.n_genes >= 5000]
            if len(t):
                s = str(t.sort_values("calibration_z").iloc[0].source)
                if s in self.eng.src:
                    return s
        return "tarbase_all" if "tarbase_all" in self.eng.src else self.eng.ref_src

    # ============================================================================================ core
    def pressure(self, x, sk):
        keys, genes, A = c3.stem_target_matrix(self.eng.src[sk], self.canon, pd.Series(1.0, index=self.allg))
        sel = keys.isin(x["expr"])
        keys, A = keys[sel], A[sel]
        nt = A.sum(0)
        keep = nt >= self.minT
        A, genes, nt = A[:, keep], genes[keep], nt[keep]
        if len(genes) < 200:
            return None
        X = x["X"][list(keys)].values
        P = X @ A
        Y = np.log2(P + 1)
        sd = Y.std(0)
        ok = sd > 0
        Y = (Y[:, ok] - Y[:, ok].mean(0)) / sd[ok]
        genes, nt, P = genes[ok], nt[ok], P[:, ok]
        contrib = (X.mean(0)[:, None] * A[:, ok])
        top = np.array(keys)[contrib.argmax(0)]
        topshare = contrib.max(0) / np.where(contrib.sum(0) > 0, contrib.sum(0), 1)
        return dict(Y=Y, P=P, genes=genes, n_targeting=nt, top_mirna=top, top_share=topshare, keys=keys, A=A[:, ok])

    def per_gene_tests(self, x, pr):
        Y, y = pr["Y"], x["y"]
        res = pd.DataFrame({"gene": pr["genes"], "n_targeting_mirnas": pr["n_targeting"].astype(int),
                            "top_mirna": pr["top_mirna"], "top_mirna_share": pr["top_share"]})
        g, se = c3.g_cols(Y, y)
        res["g_AD"], res["se_AD"] = g, se
        res["p_AD_unadjusted"] = 2 * stats.norm.sf(np.abs(g / se))
        if x.get("O"):
            On = {o["name"]: o for o in x["O"]}
            for nm, o in On.items():
                if nm in ("AD_vs_CTRL", "MCI_vs_CTRL", "pathAD_vs_pathCTRL", "braak", "cerad_path", "mmse_lv",
                          "resilience_mmse_given_pathology", "stage_trend"):
                    res[f"z_{nm}"] = mb.test_outcome(o, Y)
            o = On["AD_vs_CTRL"]
            m = o["mask"]
            Ca = np.column_stack([o["C"], (x["pc1"][m] - x["pc1"][m].mean()) / x["pc1"][m].std()])
            res["z_AD_dominant_axis_adjusted"] = mb.score_test_binary(o["y"][m], Ca, Y[m])
            res["z_AD"] = res["z_AD_vs_CTRL"]
        else:
            res["z_AD"] = g / se
            Ca = np.column_stack([np.ones(len(y)), x["pc1"]])
            ga, sa = c3.adjusted_g(Y, y, x["pc1"][:, None])
            res["z_AD_dominant_axis_adjusted"] = ga / sa
        res["p_AD"] = 2 * stats.norm.sf(np.abs(res.z_AD))
        res["fdr_AD"] = mb.bh(res.p_AD.values)
        return res

    def label_perms(self, x, Y):
        """B x G matrix of per-gene AD z under permuted labels (within sex if known)."""
        y = x["y"]
        if x.get("O"):
            o = {o["name"]: o for o in x["O"]}["AD_vs_CTRL"]
            m = o["mask"]
            yy, C, Ym = o["y"][m], o["C"], Y[m]
            sex = x["P"].female.values[m] if (x["P"] is not None and "female" in x["P"]) else np.zeros(m.sum())
        else:
            ok = np.isfinite(y)
            yy, C, Ym = y[ok], None, Y[ok]
            sex = np.zeros(ok.sum())
        sex = np.where(np.isfinite(sex), sex, -1)
        Z = np.empty((self.BL, Y.shape[1]), dtype=np.float32)
        for b in range(self.BL):
            yp = yy.copy()
            for s in np.unique(sex):
                ix = np.where(sex == s)[0]
                yp[ix] = yy[self.rng.permutation(ix)]
            if C is not None:
                Z[b] = mb.score_test_binary(yp, C, Ym)
            else:
                g, se = c3.g_cols(Ym, yp)
                Z[b] = g / se
        return Z, (yy, C, Ym, sex)

    def run_core(self):
        log = self.log
        eng = self.eng
        vecs = list(eng.vec)
        enr, prs, gmeta_store = [], [], {}
        self.gene_tables = {}
        t0 = time.time()
        for sk in self.sources:
            per = {}
            for x in self.C:
                pr = self.pressure(x, sk)
                if pr is None:
                    continue
                res = self.per_gene_tests(x, pr)
                Zp, (yy, Cm, Ym, sex) = self.label_perms(x, pr["Y"])
                # per-gene max-T (family-wise over genes, within cohort)
                mx = np.nanmax(np.abs(Zp), axis=1)
                res["p_maxT_genes"] = [(1 + np.sum(mx >= abs(z))) / (1 + len(mx)) for z in res.z_AD.values]
                self.tsv(res.assign(cohort=x["short"], source=sk), f"G_{sk}__{x['short']}.tsv.gz", self.G)
                per[x["short"]] = res.set_index("gene")
                deg_strata = pd.qcut(stats.rankdata(res.n_targeting_mirnas.values + 1e-6 * np.arange(len(res))), 10,
                                     labels=False, duplicates="drop")
                # enrichment and PRS-like sums for every gene weight
                Smat, names = [], []
                G_ = len(res)
                idx_full = mb.strata_perm(deg_strata, self.BG, self.rng)
                zo_all = res.z_AD.values
                Zpc = Zp - Zp.mean(1, keepdims=True)
                Zpc = Zpc / np.where(Zpc.std(1, keepdims=True) > 0, Zpc.std(1, keepdims=True), 1)

                def stdz(v):
                    v = np.asarray(v, float)
                    return (v - v.mean()) / (v.std() or 1)

                zc_all = stdz(zo_all)
                for vk in vecs:
                    w = eng.vec[vk].reindex(res.gene).values.astype(float)
                    ok = np.isfinite(w)
                    if ok.sum() < 200 or np.nanstd(w[ok]) == 0:
                        continue
                    # standardized ranks of the weight; genes without a weight contribute 0 (same in every null)
                    rw = np.zeros(G_)
                    rr = stats.rankdata(w[ok])
                    rw[ok] = (rr - rr.mean()) / rr.std()
                    sw = rw / rw.std()
                    r = float(zc_all @ sw / G_)
                    rl = (Zpc @ sw) / G_
                    rg = (zc_all @ sw[idx_full]) / G_
                    p_label, p_gene = mb.emp_p(r, rl), mb.emp_p(r, rg)
                    r_adj = float(stdz(res.z_AD_dominant_axis_adjusted.values) @ sw / G_)
                    d = dict(source=sk, weight=vk, cohort=x["short"], n_genes=int(ok.sum()), r=r, p_label=p_label,
                             p_gene=p_gene, null_label_sd=float(np.nanstd(rl)), null_gene_sd=float(np.nanstd(rg)),
                             r_dominant_axis_adjusted=r_adj,
                             z_label=float(np.sign(r) * stats.norm.isf(min(p_label, 1) / 2)))
                    for oc in ("z_braak", "z_mmse_lv", "z_resilience_mmse_given_pathology"):
                        if oc in res:
                            d[f"r_{oc[2:]}"] = float(stdz(res[oc].values) @ sw / G_)
                    enr.append(d)
                    wfill = np.where(ok, w, np.nanmean(w))
                    wc = wfill - wfill.mean()
                    Smat.append(pr["Y"] @ wc / G_)
                    names.append(vk)
                    # gene-label null for the PRS-like sum (weights permuted within target-degree deciles)
                    Wn = wfill[idx_full[:, :min(self.BP, self.BG)]]
                    Sn = pr["Y"] @ (Wn - Wn.mean(0)) / G_
                    gn, _ = c3.g_cols(Sn, x["y"])
                    self.prs_null[(sk, vk, x["short"])] = gn
                if Smat:
                    S = np.column_stack(Smat)
                    if x.get("O"):
                        o = {o["name"]: o for o in x["O"]}["AD_vs_CTRL"]
                        m = o["mask"]
                        zS = mb.score_test_binary(o["y"][m], o["C"], S[m])
                        zSp = np.array([mb.score_test_binary(self._perm(o["y"][m], sex), o["C"], S[m]) for _ in range(min(self.BL, 500))])
                    else:
                        ok = np.isfinite(x["y"])
                        gS, sS = c3.g_cols(S[ok], x["y"][ok])
                        zS = gS / sS
                        zSp = []
                        for _ in range(min(self.BL, 500)):
                            g_, s_ = c3.g_cols(S[ok], self._perm(x["y"][ok], np.zeros(ok.sum())))
                            zSp.append(g_ / s_)
                        zSp = np.array(zSp)
                    gS, sS = c3.g_cols(S, x["y"])
                    for j, vk in enumerate(names):
                        prs.append(dict(source=sk, weight=vk, cohort=x["short"], z_AD=float(zS[j]), g_AD=float(gS[j]),
                                        se=float(sS[j]), p_label=mb.emp_p(zS[j], zSp[:, j])))
                    if sk == self.cal_src:
                        pd.DataFrame(S, index=x["Lx"].index, columns=names).to_csv(
                            os.path.join(self.PRIV, f"individual_PRS_like_sums_{sk}__{x['short']}.tsv.gz"), sep="\t",
                            compression="gzip")
                        pd.DataFrame(pr["P"], index=x["Lx"].index, columns=pr["genes"]).astype(np.float32).to_csv(
                            os.path.join(self.PRIV, f"individual_gene_pressure_{sk}__{x['short']}.tsv.gz"), sep="\t",
                            compression="gzip", float_format="%.4g")
                log(f"  {sk} x {x['short']}: {len(res)} genes; FDR<0.05 {int((res.fdr_AD < 0.05).sum())}, "
                    f"max-T<0.05 {int((res.p_maxT_genes < 0.05).sum())} ({time.time() - t0:.0f}s)")
            gmeta_store[sk] = per
            self._gene_meta(sk, per)
        self.ENR = pd.DataFrame(enr)
        self.PRS = pd.DataFrame(prs)
        self.tsv(self.ENR, "E1_enrichment_by_cohort.tsv")
        self.tsv(self.PRS, "S2_PRS_like_sums_by_cohort.tsv")
        self.gstore = gmeta_store

    def _perm(self, y, sex):
        yp = y.copy()
        sex = np.where(np.isfinite(sex), sex, -1)
        for s in np.unique(sex):
            ix = np.where(sex == s)[0]
            yp[ix] = y[self.rng.permutation(ix)]
        return yp

    def _gene_meta(self, sk, per):
        cs = [c for c in self.indep if c in per]
        if len(cs) < 2:
            return
        genes = sorted(set().union(*[set(per[c].index) for c in cs]))
        G = pd.DataFrame({c: per[c].g_AD.reindex(genes) for c in cs})
        S = pd.DataFrame({c: per[c].se_AD.reindex(genes) for c in cs})
        rows = [c3.re_meta(G.values[i], S.values[i]) for i in range(len(genes))]
        M = pd.DataFrame(rows, index=genes)
        M = M[M.k >= 2]
        M["fdr"] = mb.bh(M.p.values)
        M["all_same_sign"] = (M.n_pos == M.k) | (M.n_neg == M.k)
        M["consistent"] = M.all_same_sign & (M.k >= 3) & (M.I2 < 0.5) & (M.fdr < 0.05)
        for c in cs:
            M[f"g_{c}"] = G[c].reindex(M.index)
        M.index.name = "gene"
        self.tsv(M.reset_index().assign(source=sk), f"M_{sk}__gene_meta.tsv.gz", self.G)
        rows = []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = per[cs[i]], per[cs[j]]
                k = a.index.intersection(b.index)
                rows.append(dict(source=sk, cohort_a=cs[i], cohort_b=cs[j], n_genes=len(k),
                                 spearman_gene_effects=c3.spearman(a.g_AD[k], b.g_AD[k])[0]))
        self.__dict__.setdefault("conc", []).extend(rows)
        self.__dict__.setdefault("gm_summary", []).append(dict(
            source=sk, n_genes=len(M), n_fdr05=int((M.fdr < 0.05).sum()), n_consistent=int(M.consistent.sum()),
            top_consistent=", ".join(M[M.consistent].sort_values("p").index[:10])))

    # ============================================================================================ meta
    def meta(self):
        E = self.ENR
        rows = []
        for (sk, vk), d in E.groupby(["source", "weight"]):
            d = d[d.cohort.isin(self.indep)]
            if len(d) < 2:
                continue
            n = np.array([self._n(c) for c in d.cohort])
            zs = np.clip(d.z_label.values, -8, 8)
            zst = np.sum(np.sqrt(n) * zs) / np.sqrt(np.sum(n))
            rows.append(dict(source=sk, weight=vk, k=len(d), mean_r=d.r.mean(), n_same_sign=int(max((d.r > 0).sum(), (d.r < 0).sum())),
                             stouffer_z=zst, p_meta=float(2 * stats.norm.sf(abs(zst))),
                             n_p_label_05=int((d.p_label < 0.05).sum()), n_p_gene_05=int((d.p_gene < 0.05).sum()),
                             r_ROSMAP_NS=d.set_index("cohort").r.get("ROSMAP_NS", np.nan)))
        EM = pd.DataFrame(rows)
        if len(EM):
            EM["fdr_grid"] = mb.bh(EM.p_meta.values)
            EM["primary"] = (EM.source == self.cal_src) & (EM.weight == "screen:Survival")
        self.EM = EM
        self.tsv(EM.sort_values("p_meta"), "E2_enrichment_meta_independent_cohorts.tsv")
        P = self.PRS
        rows = []
        for (sk, vk), d in P.groupby(["source", "weight"]):
            d = d[d.cohort.isin(self.indep)]
            if len(d) < 2:
                continue
            mm = c3.re_meta(d.g_AD.values, d.se.values)
            nl = [self.prs_null.get((sk, vk, c)) for c in d.cohort]
            p_gene_meta = np.nan
            if all(v is not None for v in nl):
                B = min(len(v) for v in nl)
                gm = np.array([c3.re_meta([v[b] for v in nl], d.se.values)["g"] for b in range(B)])
                p_gene_meta = mb.emp_p(mm["g"], gm)
            n = np.array([self._n(c) for c in d.cohort])
            zl = np.clip(np.sign(d.g_AD.values) * stats.norm.isf(np.clip(d.p_label.values, 1e-12, 1) / 2), -8, 8)
            zst = np.sum(np.sqrt(n) * zl) / np.sqrt(np.sum(n))
            rows.append(dict(source=sk, weight=vk, **mm, n_p_label_05=int((d.p_label < 0.05).sum()),
                             p_gene_null_meta=p_gene_meta, p_label_stouffer=float(2 * stats.norm.sf(abs(zst)))))
        PM = pd.DataFrame(rows)
        if len(PM):
            PM["fdr_grid"] = mb.bh(PM.p.values)
            PM["robust"] = (PM.p_gene_null_meta < 0.05) & (PM.p_label_stouffer < 0.05) & ((PM.n_pos == PM.k) | (PM.n_neg == PM.k))
            self.findings.append(f"PRS-like sums: {len(PM)} resource x weight combinations; nominal meta p<0.05: "
                                 f"{int((PM.p < 0.05).sum())}; also beyond the gene-label null and label null with the "
                                 f"same sign in every cohort: {int(PM.robust.sum())}.")
        self.PM = PM
        self.tsv(PM.sort_values("p"), "S3_PRS_like_sums_meta.tsv")
        if hasattr(self, "conc"):
            self.tsv(pd.DataFrame(self.conc), "C1_gene_effect_concordance_between_cohorts.tsv")
        if hasattr(self, "gm_summary"):
            self.tsv(pd.DataFrame(self.gm_summary), "M1_gene_meta_summary.tsv")
        if len(EM):
            pr = EM[EM.primary]
            if len(pr):
                r = pr.iloc[0]
                self.findings.append(f"PRIMARY enrichment ({self.cal_src} x screen:Survival): mean r {r.mean_r:+.3f}, "
                                     f"Stouffer z {r.stouffer_z:+.2f}, p {r.p_meta:.3g}, same sign in {r.n_same_sign}/{r.k} cohorts.")
            sig = EM[EM.fdr_grid < 0.05]
            self.findings.append(f"Enrichment grid: {len(EM)} resource x weight combinations; {len(sig)} with grid FDR < 0.05; "
                                 f"{int(((EM.n_same_sign == EM.k) & (EM.p_meta < 0.05)).sum())} with p < 0.05 and the same sign in every cohort.")
            for r in EM.sort_values("p_meta").head(5).itertuples():
                self.findings.append(f"  {r.source} x {r.weight}: mean r {r.mean_r:+.3f}, z {r.stouffer_z:+.2f}, "
                                     f"p {r.p_meta:.2g}, FDR {r.fdr_grid:.2g}, {r.n_same_sign}/{r.k} same sign")
        if hasattr(self, "gm_summary"):
            g = pd.DataFrame(self.gm_summary)
            r = g[g.source == self.cal_src]
            if len(r):
                r = r.iloc[0]
                self.findings.append(f"Per-gene meta ({self.cal_src}): {r.n_genes} genes, {r.n_fdr05} FDR<0.05, "
                                     f"{r.n_consistent} consistent in every cohort (I2<0.5): {r.top_consistent}")

    def _n(self, c):
        x = next(x for x in self.C if x["short"] == c)
        return int(np.isfinite(x["y"]).sum())

    # ============================================================================================ mRNA engagement
    def engagement(self):
        log = self.log
        rows, gene_rows = [], []
        for x in self.C:
            if x["short"] not in ("ROSMAP_NS", "ROSMAP_SEQ_all") or x["P"] is None:
                continue
            P = x["P"]
            try:
                Ez, neur = m2.load_bulk(self.cfg, P.assign(individualID=P.individualID if "individualID" in P else P.index), log)
            except Exception as e:  # noqa: BLE001
                log(f"engagement: bulk RNA-seq not usable for {x['short']} ({e})")
                continue
            if Ez is None or len(Ez) < 50:
                continue
            pos = np.array([P.index.get_loc(i) for i in Ez.index])
            Pm = P.iloc[pos].copy()
            Pm["neuronal_content"] = neur
            Pm["dx_AD"] = (Pm.dx == "AD").astype(float)
            covs = [k for k in ("age_death", "female", "pmi") if k in Pm] + ["neuronal_content", "dx_AD"]
            Cm, _ = mb.design_matrix(Pm, covs)
            Q, _ = np.linalg.qr(Cm)
            for sk in self.sources:
                pr = self.pressure(x, sk)
                if pr is None:
                    continue
                gi = [g for g in pr["genes"] if g in Ez.columns]
                if len(gi) < 200:
                    continue
                ix = pd.Index(pr["genes"]).get_indexer(gi)
                R = pr["Y"][pos][:, ix]
                E = Ez[gi].values
                R = R - Q @ (Q.T @ R)
                E = E - Q @ (Q.T @ E)
                r = (R * E).sum(0) / np.sqrt((R ** 2).sum(0) * (E ** 2).sum(0))
                null = []
                for _ in range(200):
                    pi = self.rng.permutation(len(gi))
                    null.append(np.nanmean((R[:, pi] * E).sum(0) / np.sqrt((R[:, pi] ** 2).sum(0) * (E ** 2).sum(0))))
                null = np.array(null)
                zt = r * np.sqrt((len(pos) - Cm.shape[1] - 1) / np.clip(1 - r ** 2, 1e-9, None))
                pv = 2 * stats.t.sf(np.abs(zt), len(pos) - Cm.shape[1] - 1)
                rows.append(dict(cohort=x["short"], source=sk, n_individuals=len(pos), n_genes=len(gi),
                                 mean_partial_r=float(np.nanmean(r)), null_mean=float(null.mean()), null_sd=float(null.std()),
                                 engagement_z=float((np.nanmean(r) - null.mean()) / null.std()),
                                 frac_negative=float(np.mean(r < 0)), n_engaged_p05=int(((r < 0) & (pv < 0.05)).sum())))
                if sk == self.cal_src:
                    gene_rows.append(pd.DataFrame({"gene": gi, "partial_r_pressure_vs_mRNA": r, "p": pv, "cohort": x["short"]}))
        EG = pd.DataFrame(rows)
        self.tsv(EG, "R1_mRNA_engagement_by_resource.tsv")
        if gene_rows:
            self.tsv(pd.concat(gene_rows), f"R2_mRNA_engagement_per_gene_{self.cal_src}.tsv.gz", self.G)
        self.EG = EG
        if len(EG):
            b = EG.sort_values("engagement_z").iloc[0]
            self.findings.append(f"mRNA engagement: strongest {b.source} in {b.cohort} (z {b.engagement_z:+.1f}; "
                                 f"{100 * b.frac_negative:.0f}% of genes with lower mRNA when pressure is higher).")
            # enrichment restricted to engaged genes (sensitivity)
            if gene_rows:
                eng_genes = set(pd.concat(gene_rows).query("partial_r_pressure_vs_mRNA < 0 and p < 0.05").gene)
                rows = []
                for x in self.C:
                    f = os.path.join(self.G, f"G_{self.cal_src}__{x['short']}.tsv.gz")
                    if not os.path.exists(f):
                        continue
                    res = pd.read_csv(f, sep="\t")
                    res = res[res.gene.isin(eng_genes)]
                    for vk in ("screen:Survival", "composite", "screen:No Antioxidants", "screen:PSAP KO", "hitneg:Survival"):
                        if vk not in self.eng.vec:
                            continue
                        w = self.eng.vec[vk].reindex(res.gene).values.astype(float)
                        ok = np.isfinite(w)
                        if ok.sum() < 50:
                            continue
                        rows.append(dict(cohort=x["short"], weight=vk, n_engaged_genes=int(ok.sum()),
                                         r=float(rank_corr_vec(w[ok], res.z_AD.values[ok])[0])))
                self.tsv(pd.DataFrame(rows), "R3_enrichment_engaged_genes_only.tsv")

    # ============================================================================================ mature-level sensitivity
    def mature_sensitivity(self):
        eng = self.eng
        eng.build_sources()
        ns = self.C[0]
        Xf = np.power(2.0, eng.X.values)
        Xf = Xf / Xf.sum(1, keepdims=True) * 1e6
        rows = []
        for sk in self.sources:
            A0, G0 = eng.Afull[sk], eng.Gfull[sk]
            nt = (A0 > 0).sum(0)
            keep = nt >= self.minT
            Y = np.log2(Xf @ A0[:, keep] + 1)
            sd = Y.std(0)
            Y = (Y - Y.mean(0)) / np.where(sd > 0, sd, 1)
            o = eng.prim
            z = mb.score_test_binary(o["y"][o["mask"]], o["C"], Y[o["mask"]])
            mat = pd.Series(z, index=G0[keep])
            f = os.path.join(self.G, f"G_{sk}__ROSMAP_NS.tsv.gz")
            if not os.path.exists(f):
                continue
            stem = pd.read_csv(f, sep="\t").set_index("gene").z_AD
            k = mat.index.intersection(stem.index)
            rows.append(dict(source=sk, n_genes_mature=len(mat), n_common=len(k),
                             spearman_stem_vs_mature_gene_z=c3.spearman(mat[k], stem[k])[0]))
        self.tsv(pd.DataFrame(rows), "R4_mature_vs_stem_level_ROSMAP.tsv")

    # ============================================================================================ figures + report
    def figures(self):
        plt = mb._plt()
        if hasattr(self, "EM") and len(self.EM):
            EM = self.EM
            core = [v for v in ("screen:Survival", "composite", "screen:No Antioxidants", "screen:PSAP KO",
                                "screen:PSAP KO-No Antioxidants", "oxidative_specific", "lysosomal_specific", "time_slope",
                                "neuron_specific", "neuron_specific_vs_DepMap", "depmap", "loeuf", "hitneg:Survival")
                    if v in set(EM.weight)]
            extra = list(dict.fromkeys(v for v in EM.sort_values("p_meta").weight if v not in core))
            core += extra[: max(0, 30 - len(core))]
            H = EM[EM.weight.isin(core)].pivot(index="weight", columns="source", values="stouffer_z").reindex(core)
            fig, ax = plt.subplots(figsize=(0.45 * H.shape[1] + 3.5, 0.3 * H.shape[0] + 1.8))
            v = np.nanmax(np.abs(H.values)) if np.isfinite(H.values).any() else 1
            im = ax.imshow(H.values, cmap="RdBu_r", vmin=-max(v, 2), vmax=max(v, 2), aspect="auto")
            ax.set_xticks(range(H.shape[1]))
            ax.set_xticklabels(H.columns, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(H.shape[0]))
            ax.set_yticklabels([s[:45] for s in H.index], fontsize=7)
            fig.colorbar(im, ax=ax, label="enrichment Stouffer z (independent cohorts)")
            ax.set_title("Do neuron-essential genes receive more miRNA pressure in AD?", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig1_enrichment_heatmap.png"), dpi=200)
            plt.close(fig)
        if hasattr(self, "EG") and len(self.EG):
            d = self.EG[self.EG.cohort == "ROSMAP_NS"].sort_values("engagement_z")
            if len(d):
                fig, ax = plt.subplots(figsize=(6, 0.28 * len(d) + 1.3))
                ax.barh(range(len(d)), d.engagement_z, color=np.where(d.engagement_z < -2, "#0072B2", "#BBBBBB"))
                ax.set_yticks(range(len(d)))
                ax.set_yticklabels(d.source, fontsize=7)
                ax.axvline(-2, color="grey", ls=":", lw=0.8)
                ax.set_xlabel("mRNA engagement z (negative = predicted pressure lowers target mRNA)")
                fig.tight_layout()
                fig.savefig(os.path.join(self.F, "Fig2_mRNA_engagement.png"), dpi=200)
                plt.close(fig)
        f = os.path.join(self.G, f"M_{self.cal_src}__gene_meta.tsv.gz")
        if os.path.exists(f):
            M = pd.read_csv(f, sep="\t")
            w = self.eng.vec.get("screen:Survival")
            fig, ax = plt.subplots(figsize=(5, 4))
            col = "#BBBBBB" if w is None else None
            if w is not None:
                c = w.reindex(M.gene).values
                sc = ax.scatter(M.g, -np.log10(M.p), s=4, c=c, cmap="viridis", alpha=0.7)
                fig.colorbar(sc, ax=ax, label="neuron survival dependency (INT)")
            else:
                ax.scatter(M.g, -np.log10(M.p), s=4, color=col)
            ax.set_xlabel("meta AD effect of miRNA pressure on the gene (g)")
            ax.set_ylabel("-log10 p (random-effects meta)")
            ax.set_title(f"Gene-level miRNA pressure, {self.cal_src}", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(self.F, "Fig3_gene_pressure_meta_volcano.png"), dpi=200)
            plt.close(fig)

    def report(self):
        md = mb._md
        L = [f"# miRBurden phase 4 (v{VERSION}): gene-level miRNA pressure", "",
             f"Started {self.summary['started']}, finished {_dt.datetime.now().isoformat(timespec='seconds')}.", "",
             "## Key findings (computed in this run)", ""]
        L += [f"- {f}" for f in self.findings] or ["- (none)"]
        for title, f, n in [("Cohorts", "T0_cohorts.tsv", 20),
                            ("Enrichment meta (independent cohorts), best first", "E2_enrichment_meta_independent_cohorts.tsv", 40),
                            ("PRS-like sums, meta", "S3_PRS_like_sums_meta.tsv", 30),
                            ("Per-gene meta summary by resource", "M1_gene_meta_summary.tsv", 30),
                            ("Between-cohort concordance of gene effects", "C1_gene_effect_concordance_between_cohorts.tsv", 60),
                            ("mRNA engagement", "R1_mRNA_engagement_by_resource.tsv", 50),
                            ("Enrichment on mRNA-engaged genes only", "R3_enrichment_engaged_genes_only.tsv", 40),
                            ("Mature vs stem level (ROSMAP)", "R4_mature_vs_stem_level_ROSMAP.tsv", 30)]:
            p = os.path.join(self.T, f)
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, sep="\t")
            num = d.select_dtypes("number").columns
            d[num] = d[num].round(4)
            L += ["", f"## {title}", "", f"`tables/{f}` (first {min(n, len(d))} of {len(d)} rows)", "", md(d.head(n))]
        L += ["", "Per-gene tables for every resource and cohort: `tables/per_gene/`.",
              "", "## Steps", "", md(pd.DataFrame(list(self.summary.get("steps", {}).items()), columns=["step", "status"]))]
        with open(os.path.join(self.out, "REPORT_PHASE4.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        self.summary["findings"] = self.findings
        with open(os.path.join(self.out, "summary_phase4.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.step("load", self.load)
        if not hasattr(self, "C"):
            self.report()
            return 3
        self.step("gene_pressure_core", self.run_core)
        self.step("meta", self.meta)
        self.step("mRNA_engagement", self.engagement)
        self.step("mature_sensitivity", self.mature_sensitivity)
        self.step("figures", self.figures)
        self.report()
        failed = [k for k, v in self.summary.get("steps", {}).items() if v.startswith("FAILED")]
        self.log(f"phase 4 finished; failed steps: {failed or 'none'}")
        return 0 if not failed else 1


def selftest4(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(4)
    res = {}
    # 1. pressure = X @ A and the per-gene association is invariant to the gene weight
    X = rng.lognormal(3, 1, (80, 20))
    A = (rng.random((20, 300)) < 0.15).astype(float)
    P = X @ A
    y = (rng.random(80) < 0.5).astype(float)
    w = rng.normal(size=300)
    g1, _ = c3.g_cols(np.log2(P + 1), y)
    g2, _ = c3.g_cols(np.log2(P + 1) * (np.abs(w) + 0.1), y)
    res["gene_test_invariant_to_weight"] = bool(np.allclose(g1, g2, atol=1e-9, equal_nan=True))
    # 2. PRS-like sum equals the miRNA-weighted sum when the pressure is linear (identity used in the report)
    W = A @ w
    res["sum_identity"] = bool(np.allclose(P @ w, X @ W))
    # 3. enrichment statistic: label permutation is calibrated under the null (correlated genes)
    fp = []
    for _ in range(40):
        F = rng.normal(size=(120, 3))
        Y = F @ rng.normal(size=(3, 400)) + rng.normal(size=(120, 400))
        yy = (rng.random(120) < 0.5).astype(float)
        ww = rng.normal(size=400)
        g, se = c3.g_cols(Y, yy)
        r = rank_corr_vec(ww, g / se)[0]
        nul = []
        for _ in range(200):
            gp, sp = c3.g_cols(Y, rng.permutation(yy))
            nul.append(rank_corr_vec(ww, gp / sp)[0])
        fp.append(mb.emp_p(r, np.array(nul)) < 0.05)
    res["label_null_type1"] = float(np.mean(fp))
    res["label_null_calibrated"] = bool(np.mean(fp) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 40))
    # 4. power: planted pressure on high-weight genes is detected
    Y = rng.normal(size=(150, 500))
    yy = (rng.random(150) < 0.5).astype(float)
    ww = rng.normal(size=500)
    Y[:, ww > 1] += 0.5 * yy[:, None]
    g, se = c3.g_cols(Y, yy)
    r = rank_corr_vec(ww, g / se)[0]
    nul = [rank_corr_vec(ww, np.divide(*c3.g_cols(Y, rng.permutation(yy))))[0] for _ in range(200)]
    res["planted_enrichment_p"] = mb.emp_p(r, np.array(nul))
    res["planted_detected"] = bool(res["planted_enrichment_p"] < 0.01 and r > 0)
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool))
    with open(os.path.join(out, "selftest_phase4.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"phase-4 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selftest")
    a.add_argument("--out", required=True)
    b = sub.add_parser("run")
    b.add_argument("--config", required=True)
    b.add_argument("--project", required=True)
    args = ap.parse_args()
    if args.cmd == "selftest":
        log = mb.Log(os.path.join(args.out, "selftest_phase4.log"))
        return 0 if selftest4(args.out, log)["passed"] else 2
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase4")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase4.log"))
    log(f"miRBurden phase 4 v{VERSION}")
    cfg = p3.locate3(args.project, cfg1, log)
    cfg["out_dir4"] = out_dir
    cfg["private_dir4"] = os.path.join(args.project, "results", "private_phase4")
    for ov in ("config_phase2_overrides.json", "config_phase4_overrides.json"):
        p = os.path.join(args.project, ov)
        if os.path.exists(p):
            cfg.update(json.load(open(p)))
            log(f"overrides: {p}")
    with open(os.path.join(out_dir, "analysis_plan_phase4.json"), "w") as f:
        json.dump(dict(PLAN4, frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), f, indent=1)
    log("phase-4 plan frozen before outcomes are read: analysis_plan_phase4.json")
    return Phase4(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
