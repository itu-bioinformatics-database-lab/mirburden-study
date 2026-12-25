#!/usr/bin/env python
"""
miRBurden phase 3: why AD miRNA studies disagree, and a miRNA score that does not.

PART 1  Diagnosis of the reproducibility problem on every cohort we have (ROSMAP NanoString, ROSMAP small RNA-seq,
        GEO temporal/prefrontal cortex): per-miRNA AD effects under five representations, pairwise concordance,
        sign flips, reliability (noise) vs systematic disagreement, normalization sensitivity, the dominant latent
        axis of each cohort, same-individual cross-platform agreement, positive controls (miR-132/212), random-effects
        meta-analysis with heterogeneity for every miRNA.
PART 2  Axes defined WITHOUT AD labels, scored as zero-sum log-contrasts (exactly invariant to normalization and to
        per-miRNA platform bias): cell-composition axes learned from snRNA proportions, a literature neuron/glia
        axis, CRISPR target-dependency axes (all CRISPRbrain screens, calibrated target source), with gene-label and
        miRNA-label nulls in every cohort and in the meta-analysis.
PART 3  The reproducibility contest (leave-one-cohort-out): single best miRNA, top-k z-score signature, elastic net,
        zero-sum elastic net, top-scoring pairs, meta-analytic consensus log-contrast, and the label-free axes;
        performance in held-out cohorts, heterogeneity and sign consistency.
PART 4  Invariance check: every score re-evaluated under five normalizations of each held-out cohort.
PART 5  Confirmatory ROSMAP analysis with the phase-2 formulas: pre-specified vectors x calibrated source/formula,
        gene- and miRNA-label nulls in both tails, Holm within the primary family.
PART 6  Clinical: AD, MCI, Braak, CERAD, MMSE, cognitive resilience, sex and APOE interaction (fixed), strata,
        Cox model of age at AD diagnosis, cell-type proportions, composition-adjusted effects.
PART 7  Bridges: same-individual NanoString vs sequencing, brain vs serum (same donors).
PART 8  Genetic anchor (optional): miR-QTL (ROSMAP) x AD GWAS Wald ratios; do genetically raised levels of the
        high-burden miRNAs change AD risk in the direction the score assumes?
PART 9  Leave-one-genomic-cluster-out (14q32, C19MC, ...), if the miRBase GFF is available.
PART 10 miRTarBase file audit (which downloaded files are really different releases).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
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
import mirburden3_core as c3  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "3.0.0"

PLAN3 = {
    "version": VERSION,
    "seed": 20261216,
    "unit": "miRNA stem (number + letter); arms and paralogous precursors summed on the linear scale; probes that "
            "measure several stems define one merged key that every cohort builds identically",
    "scores": "every label-free score is a zero-sum log-contrast sum_m v_m log2(CPM_m + 1), weights re-centred on the "
              "miRNAs present in each cohort",
    "expression_filter": {"counts": "detected in >= 80% of samples and median CPM >= 5",
                          "normalized": ">= 80% non-missing, lowest 20% by median dropped"},
    "representations": ["R0_logCPM", "R1_reference_frame (minus the median effect)",
                        "R2_composition_adjusted (neuron axis as covariate)", "R3_composition_adjusted_reference_frame",
                        "R4_dominant_axis_removed (own PC1 removed)"],
    "normalizations": c3.NORMALIZATIONS,
    "cell_axes": "Spearman of each miRNA's CLR value with logit snRNA proportion in ROSMAP NanoString; AD never used",
    "literature_axis": {"neuron": ["mir-124", "mir-128", "mir-137", "mir-218", "mir-129", "mir-9"],
                        "glia": ["mir-219", "mir-338", "mir-142", "mir-223", "mir-146a", "mir-155", "mir-21"]},
    "crispr_axes": "stem-level shrunk mean centred dependency of targets (k0 = 5, >= 3 targets); LC = plain "
                   "log-contrast, LCa = abundance-weighted (sqrt of the reference abundance share)",
    "primary_family": ["survival", "oxidative_stress_survival", "lysosomal_failure_survival",
                       "lysosomal_oxidative_survival", "oxidative_specific", "lysosomal_specific"],
    "primary_source_rule": "phase-2 mRNA calibration: most negative calibration z among sources with >= 5000 genes "
                           "(AD label not used); LCa if that formula uses abundance, else LC",
    "independent_replication": "GEO cohorts (different donors); ROSMAP small RNA-seq = same donors, second platform",
    "supervised": {"top1": "single best miRNA by random-effects meta in training cohorts",
                   "topk_naive": "20 best miRNAs, sum of signed z-scores (common practice)",
                   "meta_LC": "miRNAs with the same sign in every training cohort and meta p < 0.05 (max 50), "
                              "weights = meta g, zero-sum log-contrast",
                   "enet_naive": "elastic net on per-cohort z-scored log CPM",
                   "enet_zerosum": "elastic net on CLR, coefficients centred to sum 0, applied as a log-contrast",
                   "ktsp": "7 disjoint top-scoring pairs averaged over training cohorts"},
    "n_perm_axes": 2000, "n_perm_engine_G": 1000, "n_perm_engine_M": 300,
    "mr": {"instrument_p": 1e-6, "fallback_p": 1e-5, "palindromic": "dropped",
           "gwas_default": "Bellenguez 2022, GWAS Catalog GCST90027158"},
}

PRESPEC_VECTORS = [
    ("survival", r"^screen:Survival$"),
    ("composite_survival", r"^composite$"),
    ("oxidative_stress_survival", r"^screen:No Antioxidants$"),
    ("lysosomal_failure_survival", r"^screen:PSAP KO$"),
    ("lysosomal_oxidative_survival", r"^screen:PSAP KO-No Antioxidants$"),
    ("oxidative_specific", r"^oxidative_specific$"),
    ("lysosomal_specific", r"^lysosomal_specific$"),
    ("time_slope", r"^time_slope$"),
    ("ROS_CellRox", r"^screen:.*CellRox"),
    ("lipid_peroxidation_Liperfluo", r"^screen:.*Liperfluo"),
    ("ferrous_iron_FeRhoNox", r"^screen:.*FeRhoNox"),
    ("lysosome_Lysotracker_neuron", r"^screen:Glutamatergic.*Lysotracker"),
    ("TDP43_neuron", r"^screen:Glutamatergic.*TDP-43"),
    ("tau_oligomer_T22_neuron", r"^screen:Glutamatergic-Neuron-T22-CRISPRi$|^screen:.*Tau oligomer"),
    ("survival_CRISPRa_neuron", r"^screen:Glutamatergic Neuron-Survival-CRISPRa$"),
    ("neuron_specific_vs_iPSC", r"^neuron_specific_vs_iPSC$"),
    ("iPSC_survival_control", r"^screen:iPSC-Survival"),
    ("DepMap_generic_control", r"^depmap$"),
    ("astrocyte_LAMP1_control", r"^screen:iAstrocyte-LAMP1-Veh"),
    ("microglia_control", r"^screen:.*Microglia"),
]


class Phase3:
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.out = cfg["out_dir3"]
        self.T = os.path.join(self.out, "tables")
        self.F = os.path.join(self.out, "figures")
        os.makedirs(self.T, exist_ok=True)
        os.makedirs(self.F, exist_ok=True)
        self.rng = np.random.default_rng(PLAN3["seed"])
        self.B = int(cfg.get("n_perm_axes", PLAN3["n_perm_axes"]))
        self.summary = {"version": VERSION, "started": _dt.datetime.now().isoformat(timespec="seconds")}
        self.findings = []

    def tsv(self, df, name):
        mb.write_tsv(df, os.path.join(self.T, name))

    def step(self, name, fn):
        self.log(f"===== PHASE 3 STEP {name} =====")
        t0 = time.time()
        try:
            fn()
            self.summary.setdefault("steps", {})[name] = f"ok ({time.time() - t0:.0f}s)"
        except Exception as e:  # noqa: BLE001
            self.summary.setdefault("steps", {})[name] = f"FAILED: {e}"
            self.log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")

    # =============================================================================================== load
    def calibration_choice(self):
        p = self.cfg.get("phase2_calibration_table")
        if p and os.path.exists(p):
            t = pd.read_csv(p, sep="\t")
            t = t[np.isfinite(t.calibration_z)]
            if (t.n_genes >= 5000).any():
                t = t[t.n_genes >= 5000]
            if len(t):
                r = t.sort_values("calibration_z").iloc[0]
                self.log(f"calibrated choice (phase-2 mRNA calibration, AD label not used): {r.source} / {r.formula} "
                         f"(z = {r.calibration_z:.2f})")
                return str(r.source), str(r.formula), float(r.calibration_z)
        self.log("phase-2 calibration table not found: tarbase_all / F3_linear_abundance assumed (phase-2 result)")
        return "tarbase_all", "F3_linear_abundance", np.nan

    def load(self):
        log, c = self.log, dict(self.cfg)
        self.cal_src, self.cal_formula, self.cal_z = self.calibration_choice()
        c["out_dir2"] = os.path.join(self.out, "engine")
        keep = [p for p in c["mirtarbase_files"] if c["mirtarbase_labels"].get(p) == "phase1"]
        m = re.match(r"mtb_([^_]+)_", self.cal_src)
        if m:
            keep += [p for p in c["mirtarbase_files"] if c["mirtarbase_labels"].get(p) == m.group(1) and p not in keep]
        c["mirtarbase_files"] = keep or c["mirtarbase_files"][:1]
        self.eng = m2.Engine(c, log)
        self.eng.load()
        eng = self.eng
        eng.outcomes()
        if self.cal_src not in eng.src:
            alt = "tarbase_all" if "tarbase_all" in eng.src else eng.ref_src
            log(f"calibrated source {self.cal_src} not available; using {alt}")
            self.cal_src = alt
        self.ref_src = eng.ref_src
        # cohorts
        log("cohorts:")
        C = [c3.load_rosmap_nanostring(eng, log)]
        sq = c3.load_rosmap_smallrna(self.cfg, log)
        if sq is not None:
            C.append(sq)
        C += c3.load_geo(self.cfg, log, self.cfg.get("extra_geo"))
        self.canon = c3.build_canon([list(x["A"].columns) for x in C])
        for x in C:
            x["K"] = c3.to_keys(x["A"], self.canon)
            x["L"] = c3.logcpm(x["K"])
            x["expr"] = c3.expressed_keys(x["K"], x["kind"])
            x["Lx"] = x["L"][x["expr"]]
            log(f"  {x['short']}: {x['K'].shape[1]} keys, {len(x['expr'])} expressed")
        self.C = C
        self.by = {x["short"]: x for x in C}
        self.Cad = [x for x in C if np.nansum(x["y"] == 1) >= 5 and np.nansum(x["y"] == 0) >= 5]
        refc = self.by.get("ROSMAP_SEQ", self.by["ROSMAP_NS"])
        cpm = (2 ** refc["Lx"] - 1).mean()
        self.share = (cpm / cpm.sum())
        self.ns = self.by["ROSMAP_NS"]
        ov = set(self.ns["indiv"]) & set(self.by["ROSMAP_SEQ"]["indiv"]) if "ROSMAP_SEQ" in self.by else set()
        self.overlap = ov
        log(f"ROSMAP individuals measured on both platforms: {len(ov)}")
        rows = [dict(cohort=x["short"], name=x["name"], platform=x["platform"], region=x["region"], design=x["design"],
                     n_samples=len(x["y"]), n_cases=int(np.nansum(x["y"] == 1)), n_controls=int(np.nansum(x["y"] == 0)),
                     n_features=x["A"].shape[1], n_keys=x["K"].shape[1], n_expressed=len(x["expr"]),
                     in_AD_analyses=x in self.Cad) for x in C]
        self.tsv(pd.DataFrame(rows), "T0_cohorts.tsv")
        self.summary["cohorts"] = rows
        self.summary["calibrated_choice"] = dict(source=self.cal_src, formula=self.cal_formula, z=self.cal_z)

    # =============================================================================================== axes
    def build_axes(self):
        log, ns = self.log, self.ns
        self.axes = {}
        # cell-composition axes (snRNA, ROSMAP NanoString), AD never used
        props = mb.load_snrna_props(self.cfg.get("snrna_props"), ns["P"], log)
        self.props = props
        rows = []
        if props is not None:
            L = ns["Lx"]
            clr = L.values - L.values.mean(1, keepdims=True)
            for col in props.columns:
                yv = c3.logit_prop(props[col].values)
                ok = np.isfinite(yv)
                if ok.sum() < 40:
                    continue
                rho = self._spear_cols(stats.rankdata(clr[ok], axis=0), yv[ok])
                v = pd.Series(rho, index=L.columns)
                name = "cell:" + col.replace("_prop", "")
                self.axes[name] = dict(v=v, family="cell_composition", label=f"{col} axis (snRNA-learned)")
                # split-half validation
                rr = []
                idx = np.where(ok)[0]
                for _ in range(20):
                    p = self.rng.permutation(idx)
                    a, b = p[: len(p) // 2], p[len(p) // 2:]
                    va = pd.Series(self._spear_cols(stats.rankdata(clr[a], axis=0), yv[a]), index=L.columns)
                    s, _ = c3.log_contrast(L.iloc[b], va)
                    rr.append(c3.spearman(s.values, yv[b])[0])
                lit = self._lit_axis()
                sl, _ = c3.log_contrast(L, lit)
                rows.append(dict(axis=name, n=int(ok.sum()), split_half_rho_mean=np.nanmean(rr), split_half_rho_sd=np.nanstd(rr),
                                 literature_axis_rho=c3.spearman(sl.values[ok], yv[ok])[0] if sl is not None else np.nan,
                                 top_positive=", ".join(v.nlargest(6).index), top_negative=", ".join(v.nsmallest(6).index)))
            self.tsv(pd.DataFrame(rows), "A1_cell_axes_validation.tsv")
            for r in rows:
                log(f"  {r['axis']}: split-half rho {r['split_half_rho_mean']:.2f}; top + {r['top_positive']}")
        self.axes["lit:neuron_vs_glia"] = dict(v=self._lit_axis(), family="literature", label="literature neuron vs glia miRNAs")
        self.comp_axis = "cell:exc_neuron" if "cell:exc_neuron" in self.axes else "lit:neuron_vs_glia"
        # positive control as log-contrast and as a raw level
        self.axes["control:mir-132_LC"] = dict(v=self._single_lc("mir-132", -1), family="positive_control",
                                               label="-CLR(miR-132): miR-132 relative to all other miRNAs")
        # CRISPR axes
        eng = self.eng
        self.vecmap = {}
        for lab, rx in PRESPEC_VECTORS:
            k = next((k for k in eng.vec if re.search(rx, k, re.I)), None)
            if k:
                self.vecmap[lab] = k
        log("pre-specified vectors resolved: " + ", ".join(f"{a}={b}" for a, b in self.vecmap.items()))
        missing = [a for a, _ in PRESPEC_VECTORS if a not in self.vecmap]
        if missing:
            log("  not available: " + ", ".join(missing))
        sources = [s for s in dict.fromkeys([self.cal_src, self.ref_src, "targetscan"]) if s in eng.src]
        measured = sorted(set().union(*[set(x["expr"]) for x in self.C]))
        self.tmat = {}
        allg = set().union(*[set(eng.vec[k].index) for k in self.vecmap.values()])
        for sk in sources:
            keys, genes, A = c3.stem_target_matrix(eng.src[sk], self.canon, pd.Series(1.0, index=sorted(allg)))
            sel = keys.isin(measured)
            self.tmat[sk] = (keys[sel], genes, A[sel])
            log(f"  target source {sk}: {int(sel.sum())} measured keys x {len(genes)} genes")
        for sk in sources:
            keys, genes, A = self.tmat[sk]
            for lab, vk in self.vecmap.items():
                vec = eng.vec[vk]
                gsel = genes.isin(vec.index)
                Ag = A[:, gsel]
                s = vec.reindex(genes[gsel]).values.astype(float)
                if len(s) < 200:
                    continue
                w = pd.Series(c3.stem_weights(Ag, s), index=keys)
                variants = ["LC", "LCa"]
                for var in variants:
                    v = w if var == "LC" else (w - w.mean()) * np.sqrt(self.share.reindex(keys))
                    if v.notna().sum() < 10:
                        continue
                    primary = (sk == self.cal_src and lab in PLAN3["primary_family"] and
                               var == ("LCa" if self.cal_formula in ("F3_linear_abundance", "F4_saturating", "F5_cooperative") else "LC"))
                    name = f"crispr:{lab}|{sk}|{var}"
                    self.axes[name] = dict(v=v, family="crispr_primary" if primary else "crispr", source=sk, vector=vk,
                                           vlabel=lab, variant=var, A=Ag, s=s, keys=keys,
                                           label=f"{lab} ({vk}) x {sk} [{var}]")
        n_p = sum(a["family"] == "crispr_primary" for a in self.axes.values())
        log(f"axes built: {len(self.axes)} ({n_p} in the primary CRISPR family)")
        W = pd.DataFrame({k: a["v"] for k, a in self.axes.items()})
        W.index.name = "mirna_key"
        W.reset_index().to_csv(os.path.join(self.T, "S1_axis_weights.tsv"), sep="\t", index=False)

    @staticmethod
    def _spear_cols(R, y):
        ry = stats.rankdata(y)
        Rc = R - R.mean(0)
        yc = ry - ry.mean()
        den = np.sqrt((Rc ** 2).sum(0) * (yc ** 2).sum())
        return (Rc * yc[:, None]).sum(0) / np.where(den > 0, den, np.nan)

    def _lit_axis(self):
        lit = PLAN3["literature_axis"]
        v = {}
        for s in lit["neuron"]:
            v[self.canon.get(s, s)] = 1.0
        for s in lit["glia"]:
            v[self.canon.get(s, s)] = -1.0
        return pd.Series(v)

    def _single_lc(self, stem, sign):
        k = self.canon.get(stem, stem)
        allk = sorted(set().union(*[set(x["expr"]) for x in self.C]))
        v = pd.Series(-sign / max(len(allk) - 1, 1), index=allk)
        v[k] = sign
        return v

    def axis_score(self, x, name, L=None):
        L = x["Lx"] if L is None else L
        return c3.log_contrast(L, self.axes[name]["v"])

    # =============================================================================================== part 1
    def diagnose(self):
        log = self.log
        comp = {}
        for x in self.C:
            s, _ = self.axis_score(x, self.comp_axis)
            comp[x["short"]] = s.values if s is not None else None
        eff = {}
        rows = []
        for x in self.Cad:
            L = x["Lx"]
            y = x["y"]
            keys = L.columns
            g0, se0 = c3.g_cols(L.values, y)
            reps = {"R0_logCPM": (g0, se0), "R1_reference_frame": (g0 - np.nanmedian(g0), se0)}
            cs = comp[x["short"]]
            if cs is not None:
                g2, se2 = c3.adjusted_g(L.values, y, cs[:, None])
                reps["R2_composition_adjusted"] = (g2, se2)
                reps["R3_composition_adjusted_reference_frame"] = (g2 - np.nanmedian(g2), se2)
            Xc = L.values - L.values.mean(0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            R4 = Xc - np.outer(U[:, 0] * S[0], Vt[0])
            reps["R4_dominant_axis_removed"] = c3.g_cols(R4, y)
            for rep, (g, se) in reps.items():
                eff[(x["short"], rep)] = pd.DataFrame({"g": g, "se": se}, index=keys)
                for k, gi, si in zip(keys, g, se):
                    rows.append(dict(cohort=x["short"], representation=rep, mirna_key=k, g=gi, se=si,
                                     p=2 * stats.norm.sf(abs(gi / si)) if si > 0 else np.nan))
        self.eff = eff
        self.tsv(pd.DataFrame(rows), "R1_per_mirna_effects.tsv")
        # reliability (sampling noise vs real per-cohort differences)
        rel = {}
        rr = []
        for x in self.Cad:
            e = eff[(x["short"], "R0_logCPM")]
            v, s2 = e.g.var(), (e.se ** 2).mean()
            rel[x["short"]] = max(v - s2, 0) / v if v > 0 else np.nan
            n_sig = int((np.abs(e.g / e.se) > 1.96).sum())
            rr.append(dict(cohort=x["short"], n_mirna=len(e), var_g=v, sampling_var=s2, reliability=rel[x["short"]],
                           n_nominal_p05=n_sig, median_g=e.g.median(), frac_negative=(e.g < 0).mean()))
        self.tsv(pd.DataFrame(rr), "R2_reliability_and_global_shift.tsv")
        # pairwise concordance
        pr = []
        reps = sorted(set(r for _, r in eff))
        cs = [x["short"] for x in self.Cad]
        for rep in reps:
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    a, b = cs[i], cs[j]
                    if (a, rep) not in eff or (b, rep) not in eff:
                        continue
                    ea, eb = eff[(a, rep)], eff[(b, rep)]
                    k = ea.index.intersection(eb.index)
                    if len(k) < 10:
                        continue
                    ga, gb = ea.g[k], eb.g[k]
                    sa, sb = np.abs(ga / ea.se[k]) > 1.96, np.abs(gb / eb.se[k]) > 1.96
                    both = sa & sb
                    rho = c3.spearman(ga, gb)[0]
                    pr.append(dict(representation=rep, cohort_a=a, cohort_b=b, n_common=len(k), spearman=rho,
                                   disattenuated=rho / np.sqrt(rel[a] * rel[b]) if rel[a] and rel[b] else np.nan,
                                   n_sig_a=int(sa.sum()), n_sig_b=int(sb.sum()), n_sig_both=int(both.sum()),
                                   sign_agreement_sig_both=float((np.sign(ga[both]) == np.sign(gb[both])).mean()) if both.any() else np.nan,
                                   n_opposite_significant=int((both & (np.sign(ga) != np.sign(gb))).sum()),
                                   replication_rate=float(both.sum() / max(sa.sum(), 1)),
                                   top30_overlap=len(set(ga.abs().nlargest(30).index) & set(gb.abs().nlargest(30).index))))
        PR = pd.DataFrame(pr)
        self.pairwise = PR
        self.tsv(PR, "R3_pairwise_concordance.tsv")
        # meta-analysis per miRNA
        mrows = []
        for rep in ("R0_logCPM", "R2_composition_adjusted"):
            keys = sorted(set().union(*[set(eff[(c, rep)].index) for c in cs if (c, rep) in eff]))
            for k in keys:
                g = [eff[(c, rep)].g.get(k, np.nan) for c in cs if (c, rep) in eff]
                se = [eff[(c, rep)].se.get(k, np.nan) for c in cs if (c, rep) in eff]
                r = c3.re_meta(g, se)
                if r["k"] < 2:
                    continue
                d = dict(representation=rep, mirna_key=k, **r)
                for c, gi in zip([c for c in cs if (c, rep) in eff], g):
                    d[f"g_{c}"] = gi
                mrows.append(d)
        M = pd.DataFrame(mrows)
        if len(M):
            M["fdr"] = np.nan
            for rep in M.representation.unique():
                ix = M.representation == rep
                M.loc[ix, "fdr"] = mb.bh(M.loc[ix, "p"].values)
            M["consistency"] = np.where((M.k >= 3) & ((M.n_pos == M.k) | (M.n_neg == M.k)) & (M.I2 < 0.5) & (M.fdr < 0.05),
                                        "consistent", np.where((M.fdr < 0.05) & (M.I2 >= 0.5), "significant_but_heterogeneous",
                                                               np.where(M.p_Q < 0.05, "heterogeneous", "no_evidence")))
        self.meta = M
        self.tsv(M, "R4_meta_per_mirna.tsv")
        # normalization sensitivity
        ns_rows = []
        for x in self.Cad:
            if x["kind"] != "counts":
                continue
            G = {}
            for meth in c3.NORMALIZATIONS:
                Ln = c3.normalize(x["K"], meth)[x["expr"]]
                G[meth] = c3.g_cols(Ln.values, x["y"])
            se = list(G.values())[0][1]
            Gm = pd.DataFrame({k: v[0] for k, v in G.items()}, index=x["expr"])
            S = Gm.abs().div(se, axis=0) > 1.96
            anym, allm = S.any(axis=1), S.all(axis=1)
            flips = (np.sign(Gm[anym]).nunique(axis=1) > 1)
            for meth in c3.NORMALIZATIONS:
                ns_rows.append(dict(cohort=x["short"], normalization=meth, n_significant=int(S[meth].sum()),
                                    median_g=float(Gm[meth].median())))
            ns_rows.append(dict(cohort=x["short"], normalization="ALL", n_significant=int(allm.sum()),
                                n_significant_any=int(anym.sum()), agreement=float(allm.sum() / max(anym.sum(), 1)),
                                n_sign_flips_among_significant=int(flips.sum())))
        self.tsv(pd.DataFrame(ns_rows), "R5_normalization_sensitivity.tsv")
        # dominant latent axis
        la, pc1 = [], {}
        for x in self.Cad:
            L = x["Lx"]
            y = x["y"]
            Xc = L.values - L.values.mean(0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            ve = S ** 2 / (S ** 2).sum()
            sc1 = U[:, 0] * S[0]
            ok = np.isfinite(y)
            if np.corrcoef(sc1[ok], y[ok])[0, 1] < 0:
                sc1, Vt[0] = -sc1, -Vt[0]
            pc1[x["short"]] = pd.Series(Vt[0], index=L.columns)
            g0 = eff[(x["short"], "R0_logCPM")].g
            d = dict(cohort=x["short"], var_PC1=ve[0], var_PC2=ve[1], var_PC3=ve[2],
                     AD_g_PC1=c3.gse(sc1, y)["g"], AD_g_PC2=c3.gse(U[:, 1] * S[1], y)["g"],
                     corr_PC1_loading_with_mirna_AD_effects=float(np.corrcoef(Vt[0], g0.values)[0, 1]),
                     corr_PC1_score_with_neuron_axis=c3.spearman(sc1, comp[x["short"]])[0] if comp[x["short"]] is not None else np.nan)
            if x["P"] is not None:
                for cc in ("rin", "pmi", "age_death"):
                    if cc in x["P"]:
                        d[f"corr_PC1_{cc}"] = c3.spearman(sc1, x["P"][cc].values)[0]
            la.append(d)
        self.pc1 = pc1
        self.latent = pd.DataFrame(la)
        lp = []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = pc1[cs[i]], pc1[cs[j]]
                k = a.index.intersection(b.index)
                lp.append(dict(cohort_a=cs[i], cohort_b=cs[j], n_common=len(k), PC1_loading_corr=float(np.corrcoef(a[k], b[k])[0, 1])))
        self.tsv(self.latent, "R6_dominant_axis.tsv")
        self.tsv(pd.DataFrame(lp), "R6b_dominant_axis_between_cohorts.tsv")
        # positive controls
        pcs = []
        for stem in self.cfg.get("positive_controls", ["mir-132", "mir-212"]):
            k = self.canon.get(stem, stem)
            sub = M[M.mirna_key == k] if len(M) else M
            for _, r in sub.iterrows():
                pcs.append(r.to_dict())
        self.tsv(pd.DataFrame(pcs), "R7_positive_controls.tsv")
        r0 = PR[PR.representation == "R0_logCPM"]
        if len(r0):
            self.findings.append(f"Per-miRNA AD effects: median between-cohort Spearman {r0.spearman.median():.2f} "
                                 f"(range {r0.spearman.min():.2f} to {r0.spearman.max():.2f}); of miRNAs significant in "
                                 f"one cohort, median {100 * r0.replication_rate.median():.0f}% are significant in another; "
                                 f"{int(r0.n_opposite_significant.sum())} opposite-direction significant pairs.")
        if len(self.latent):
            self.findings.append("Dominant axis per cohort: " + "; ".join(
                f"{r.cohort} PC1 {100 * r.var_PC1:.0f}% of variance, AD g {r.AD_g_PC1:+.2f}, r(loading, miRNA effects) "
                f"{r.corr_PC1_loading_with_mirna_AD_effects:+.2f}, r(neuron axis) {r.corr_PC1_score_with_neuron_axis:+.2f}"
                for r in self.latent.itertuples()))
        log("diagnosis tables written (R1-R7)")

    # =============================================================================================== part 2
    def axes_across_cohorts(self):
        log = self.log
        rows, mrows = [], []
        comp = {x["short"]: self.axis_score(x, self.comp_axis)[0] for x in self.Cad}
        self.indep = [x["short"] for x in self.Cad if x["short"].startswith("GSE")]
        o = self.eng.prim
        m = o["mask"]
        for name, a in self.axes.items():
            per = {}
            for x in self.Cad:
                s, mass = self.axis_score(x, name)
                if s is None:
                    continue
                r = c3.gse(s.values, x["y"])
                d = dict(axis=name, family=a["family"], cohort=x["short"], mass_present=mass, **r)
                cs = comp[x["short"]]
                if cs is not None and name != self.comp_axis:
                    ga, _ = c3.adjusted_g(s.values[:, None], x["y"], cs.values[:, None])
                    d["g_neuron_adjusted"] = float(ga[0])
                if x["short"] == "ROSMAP_NS":
                    d["z_adjusted"] = float(mb.score_test_binary(o["y"][m], o["C"], s.values[m][:, None])[0])
                    e = mb.fit_effect("binary", o["y"][m], o["C"], s.values[m])
                    d.update(OR_per_SD=e["effect"], OR_lo=e["lo"], OR_hi=e["hi"], p_adjusted=e["p"])
                    mrows.append(dict(axis=name, family=a["family"], meta="ROSMAP_NS", k=1, g=r["g"], se=r["se"],
                                      z=d["z_adjusted"], p=e["p"], OR_per_SD=e["effect"]))
                rows.append(d)
                per[x["short"]] = r
            for tag, sel in (("all", list(per)), ("independent", [c for c in per if c in self.indep])):
                mm = c3.re_meta([per[c]["g"] for c in sel], [per[c]["se"] for c in sel])
                mrows.append(dict(axis=name, family=a["family"], meta=tag, **mm))
        self.AX = pd.DataFrame(rows)
        self.tsv(self.AX, "A2_axes_by_cohort.tsv")
        ME = pd.DataFrame(mrows)
        cr = [k for k, a in self.axes.items() if a["family"].startswith("crispr")]
        log(f"gene-label and miRNA-label nulls for {len(cr)} CRISPR axes x {self.B} permutations")
        t0 = time.time()
        nrows = []
        for i, name in enumerate(cr):
            nrows += self._axis_nulls(name)
            if i and i % 20 == 0:
                log(f"  {i}/{len(cr)} axes ({time.time() - t0:.0f}s)")
        if nrows:
            ME = ME.merge(pd.DataFrame(nrows), on=["axis", "meta"], how="left")
        ME["holm_primary"] = np.nan
        for tag in ("ROSMAP_NS", "independent", "all"):
            ix = (ME.family == "crispr_primary") & (ME.meta == tag)
            if ix.sum() and "p_G" in ME:
                ME.loc[ix, "holm_primary"] = _holm(ME.loc[ix, "p_G"].values)
        self.ME = ME
        self.tsv(ME, "A3_axes_meta_and_nulls.tsv")
        prim = ME[ME.family == "crispr_primary"]
        for tag in ("ROSMAP_NS", "independent", "all"):
            sub = prim[prim.meta == tag]
            if len(sub) and "p_G" in sub:
                b = sub.sort_values("p_G").iloc[0]
                self.findings.append(f"Primary CRISPR axes [{tag}]: smallest gene-label p for {b.axis}: g {b.g:+.2f}, "
                                     f"p {b.p:.3g}, p_G {b.p_G:.3g}, p_M {b.p_M:.3g}, Holm {b.holm_primary:.3g}.")
        for r in ME[(ME.family.isin(["cell_composition", "literature", "positive_control"])) & (ME.meta == "independent")].itertuples():
            self.findings.append(f"{r.axis} in independent cohorts: meta g {r.g:+.2f} (p {r.p:.2g}, I2 {r.I2:.2f}, "
                                 f"{r.n_neg} of {r.k} cohorts negative).")

    def _axis_nulls(self, name):
        """Gene-label null (target-degree deciles) and miRNA-label null (abundance terciles) for ROSMAP (adjusted z)
        and for the random-effects meta g over all / independent cohorts."""
        a = self.axes[name]
        A, s, keys = a["A"], a["s"], a["keys"]
        strata = pd.qcut(stats.rankdata(A.sum(0)), 10, labels=False, duplicates="drop")
        WG = pd.DataFrame(c3.stem_weights(A, s[mb.strata_perm(strata, self.B, self.rng)]), index=keys)
        if a["variant"] == "LCa":
            WG = (WG - WG.mean()) * np.sqrt(self.share.reindex(keys)).values[:, None]
        w0 = a["v"].dropna()
        terc = pd.qcut(stats.rankdata(self.share.reindex(w0.index).fillna(0).values), 3, labels=False, duplicates="drop")
        WM = pd.DataFrame(w0.values[mb.strata_perm(terc, self.B, self.rng)], index=w0.index)
        o = self.eng.prim
        m = o["mask"]
        AX = self.AX[self.AX.axis == name].set_index("cohort")
        res = {}
        for tag, W in (("G", WG), ("M", WM)):
            per = {}
            for x in self.Cad:
                Wk = W.reindex([k for k in W.index if k in x["Lx"].columns])
                Wk = Wk[Wk.notna().all(axis=1)]
                if len(Wk) < 3 or x["short"] not in AX.index:
                    continue
                V = Wk.values - Wk.values.mean(0)
                V = V / np.where(np.abs(V).sum(0) > 0, np.abs(V).sum(0), 1) * 2
                S = x["Lx"][Wk.index].values @ V
                g, se = c3.g_cols(S, x["y"])
                per[x["short"]] = (g, se, S)
            res[tag] = per
        rows = []
        for tag_meta, sel in (("all", None), ("independent", self.indep), ("ROSMAP_NS", ["ROSMAP_NS"])):
            d = dict(axis=name, meta=tag_meta)
            for tag in ("G", "M"):
                per = res[tag]
                cs = [c for c in per if sel is None or c in sel]
                if not cs:
                    continue
                if tag_meta == "ROSMAP_NS":
                    zn = mb.score_test_binary(o["y"][m], o["C"], per["ROSMAP_NS"][2][m])
                    d[f"p_{tag}"] = mb.emp_p(AX.loc["ROSMAP_NS", "z_adjusted"], zn)
                    d[f"null{tag}_sd"] = float(np.nanstd(zn))
                    continue
                gm = np.array([c3.re_meta([per[c][0][b] for c in cs], [per[c][1][b] for c in cs])["g"] for b in range(self.B)])
                go = c3.re_meta(AX.loc[cs, "g"].values, AX.loc[cs, "se"].values)["g"]
                d[f"p_{tag}"] = mb.emp_p(go, gm)
                d[f"null{tag}_sd"] = float(np.nanstd(gm))
            rows.append(d)
        return rows

    # =============================================================================================== part 3
    def loco(self):
        log = self.log
        P3 = PLAN3["supervised"]
        rows = []
        self.fold_models = {}
        unsup = [k for k, a in self.axes.items() if a["family"] in ("cell_composition", "literature", "crispr_primary",
                                                                     "positive_control")]
        unsup += [k for k in self.axes if k.startswith("crispr:survival|") and k.endswith("|LC")]
        for test in self.Cad:
            train = [x for x in self.Cad if x is not test]
            tr = []
            for x in train:
                keep = np.isfinite(x["y"])
                if {x["short"], test["short"]} == {"ROSMAP_NS", "ROSMAP_SEQ"}:
                    keep &= ~np.isin(x["indiv"], list(set(test["indiv"])))  # same people never in training and test
                if (x["y"][keep] == 1).sum() >= 5 and (x["y"][keep] == 0).sum() >= 5:
                    tr.append((x, keep))
            if len(tr) < 2:
                log(f"  fold {test['short']}: fewer than two usable training cohorts; skipped")
                continue
            sets = [set(x["expr"]) for x, _ in tr]
            keys = sorted(set(test["expr"]).intersection(*sets))
            if len(keys) < 30:
                cnt = pd.Series([k for s in sets for k in s]).value_counts()
                keys = sorted(set(test["expr"]) & set(cnt[cnt >= max(len(sets) - 1, 1)].index))
            if len(keys) < 15:
                log(f"  fold {test['short']}: only {len(keys)} shared miRNAs; skipped")
                continue
            Ls = [x["Lx"].loc[k, [c for c in keys if c in x["Lx"]]].reindex(columns=keys) for x, k in tr]
            Ls = [L.fillna(L.median()) for L in Ls]
            ys = [x["y"][k] for x, k in tr]
            # per-key meta across training cohorts
            G = []
            for L, y in zip(Ls, ys):
                G.append(c3.g_cols(L.values, y))
            meta = pd.DataFrame([c3.re_meta([g[0][i] for g in G], [g[1][i] for g in G]) for i in range(len(keys))], index=keys)
            meta["allsame"] = (meta.n_pos == meta.k) | (meta.n_neg == meta.k)
            models = {}
            best = meta.p.idxmin()
            sg1 = np.sign(meta.g[best])
            models["top1"] = lambda L, k=best, s=sg1: s * L[k] if k in L else None
            top = meta.sort_values("p").index[:20]
            sgk = np.sign(meta.g[top])
            models["topk_naive"] = lambda L, t=top, s=sgk: pd.Series(c3.zscore_cols(L, [k for k in t if k in L]) @ s[[k for k in t if k in L]].values, index=L.index)
            cons = meta[meta.allsame & (meta.p < 0.05)].sort_values("p").index[:50]
            if len(cons) >= 3:
                vm = meta.g[cons]
                models["meta_LC"] = lambda L, v=vm: c3.log_contrast(L, v, min_mass=0.3)[0]
            Xn = np.vstack([c3.zscore_cols(L, keys) for L in Ls])
            Xz = np.vstack([c3.clr_centered(L, keys) for L in Ls])
            yy = np.concatenate(ys)
            try:
                bn = c3.enet_fit(Xn, yy, PLAN3["seed"])
                models["enet_naive"] = lambda L, b=pd.Series(bn, index=keys), kk=keys: pd.Series(c3.zscore_cols(L, kk) @ b.values, index=L.index)
                bz = c3.enet_fit(Xz, yy, PLAN3["seed"])
                bz = pd.Series(bz - bz.mean(), index=keys)
                models["enet_zerosum"] = lambda L, b=bz, kk=keys: pd.Series(L[kk].values @ b.values, index=L.index)
            except Exception as e:  # noqa: BLE001
                log(f"  fold {test['short']}: elastic net failed ({e})")
            pairs = c3.ktsp_train(Ls, ys, k=7)
            models["ktsp"] = lambda L, p=pairs: c3.ktsp_score(L, p)
            self.fold_models[test["short"]] = dict(models=models, keys=keys, top1=best, pairs=pairs,
                                                   n_consensus=len(cons), consensus=list(cons))
            Lt = test["Lx"]
            for nm, f in models.items():
                s = f(Lt)
                if s is None:
                    continue
                r = c3.gse(np.asarray(s, float), test["y"])
                rows.append(dict(held_out=test["short"], score=nm, kind="supervised", description=P3.get(nm, ""),
                                 n_train=int(sum(k.sum() for _, k in tr)), n_keys=len(keys), **r))
            for nm in unsup:
                s, mass = self.axis_score(test, nm)
                if s is None:
                    continue
                r = c3.gse(s.values, test["y"])
                rows.append(dict(held_out=test["short"], score=nm, kind=self.axes[nm]["family"],
                                 description=self.axes[nm]["label"], n_train=0, n_keys=np.nan, weight_mass_present=mass, **r))
            log(f"  fold {test['short']}: {len(keys)} shared miRNAs; top1 {best}; consensus {len(cons)}; "
                f"pairs {[(a, b) for a, b, _ in pairs][:3]}")
        LO = pd.DataFrame(rows)
        self.tsv(LO, "L1_loco_by_heldout_cohort.tsv")
        srows = []
        for sc, d in LO.groupby("score"):
            for tag, sel in (("all", d), ("independent", d[d.held_out.str.startswith("GSE")])):
                if not len(sel):
                    continue
                mm = c3.re_meta(sel.g.values, sel.se.values)
                srows.append(dict(score=sc, kind=d.kind.iloc[0], heldout_set=tag, mean_auc=sel.auc.mean(),
                                  sign_consistency=max(mm["n_pos"], mm["n_neg"]) / max(mm["k"], 1), **mm))
        LS = pd.DataFrame(srows)
        self.tsv(LS, "L2_loco_summary.tsv")
        self.LO, self.LS = LO, LS
        sub = LS[(LS.heldout_set == "all")].sort_values("p")
        if len(sub):
            self.findings.append("Leave-one-cohort-out (held-out meta g, I2, sign consistency): " + "; ".join(
                f"{r.score} {r.g:+.2f} (p {r.p:.2g}, I2 {r.I2:.2f}, {r.sign_consistency:.0%})" for r in sub.head(8).itertuples()))

    # =============================================================================================== part 4
    def invariance(self):
        rows = []
        for test in self.Cad:
            if test["kind"] != "counts" or test["short"] not in self.fold_models:
                continue
            fm = self.fold_models[test["short"]]["models"]
            names = list(fm) + [k for k in self.axes if self.axes[k]["family"] in ("cell_composition", "literature",
                                                                                 "crispr_primary", "positive_control")]
            for meth in c3.NORMALIZATIONS:
                Ln = c3.normalize(test["K"], meth)[test["expr"]]
                for nm in names:
                    if nm in fm:
                        s = fm[nm](Ln)
                    else:
                        s = c3.log_contrast(Ln, self.axes[nm]["v"])[0]
                    if s is None:
                        continue
                    rows.append(dict(cohort=test["short"], score=nm, normalization=meth,
                                     g=c3.gse(np.asarray(s, float), test["y"])["g"]))
            # raw level of the positive control (what single-miRNA papers report)
            k = self.canon.get("mir-132", "mir-132")
            if k in test["Lx"]:
                for meth in c3.NORMALIZATIONS:
                    Ln = c3.normalize(test["K"], meth)
                    rows.append(dict(cohort=test["short"], score="control:mir-132_raw_level", normalization=meth,
                                     g=c3.gse(-Ln[k].values, test["y"])["g"]))
        I = pd.DataFrame(rows)
        self.tsv(I, "I1_scores_under_five_normalizations.tsv")
        if len(I):
            S = I.groupby(["score", "cohort"]).g.agg(lambda v: v.max() - v.min()).reset_index(name="range_g")
            S = S.groupby("score").range_g.agg(["mean", "max"]).reset_index().rename(
                columns={"mean": "mean_range_of_g_across_normalizations", "max": "max_range"})
            self.tsv(S.sort_values("mean_range_of_g_across_normalizations"), "I2_invariance_summary.tsv")
            self.inv = S
            lc = S[S.score.str.contains("crispr|cell:|lit:|_LC|zerosum|ktsp")]
            nv = S[S.score.isin(["top1", "topk_naive", "enet_naive", "control:mir-132_raw_level"])]
            if len(lc) and len(nv):
                self.findings.append(f"Normalization invariance: mean range of AD g across five normalizations "
                                     f"{lc['mean_range_of_g_across_normalizations'].mean():.3f} for log-contrast scores vs "
                                     f"{nv['mean_range_of_g_across_normalizations'].mean():.3f} for conventional scores.")

    # =============================================================================================== part 5
    def engine_confirmatory(self):
        eng, log = self.eng, self.log
        eng.build_sources()
        fms = list(dict.fromkeys(["F0_linear_z", self.cal_formula]))
        srcs = [s for s in dict.fromkeys([self.cal_src, self.ref_src, "targetscan"]) if s in eng.src]
        rows = []
        BG = int(self.cfg.get("n_perm_engine_G", PLAN3["n_perm_engine_G"]))
        BM = int(self.cfg.get("n_perm_engine_M", PLAN3["n_perm_engine_M"]))
        outs = [o for o in eng.O if o["name"] in ("AD_vs_CTRL", "MCI_vs_CTRL", "braak", "cerad_path", "mmse_lv",
                                                  "resilience_mmse_given_pathology", "resilience_dementia_given_pathology",
                                                  "pathAD_vs_pathCTRL")]
        t0 = time.time()
        for sk in srcs:
            for fm in fms:
                for lab, vk in self.vecmap.items():
                    r = eng.M_for(sk, vk, fm)
                    if r is None:
                        continue
                    M, sc, strata = r
                    s = eng.std(M @ sc)
                    if not np.isfinite(s).all():
                        continue
                    d = dict(source=sk, formula=fm, vector_label=lab, vector=vk,
                             primary=(sk == self.cal_src and fm == self.cal_formula and lab in PLAN3["primary_family"]))
                    for o in outs:
                        d[f"z_{o['name']}"] = float(mb.test_outcome(o, s[:, None])[0])
                    o = eng.prim
                    e = mb.fit_effect("binary", o["y"][o["mask"]], o["C"], s[o["mask"]])
                    d.update(OR_AD=e["effect"], OR_lo=e["lo"], OR_hi=e["hi"], p_AD=e["p"])
                    Pi = mb.strata_perm(strata, BG, self.rng)
                    zn = np.concatenate([mb.test_outcome(o, M @ sc[Pi[:, b:b + 250]]) for b in range(0, BG, 250)])
                    d["p_G"] = mb.emp_p(d["z_AD_vs_CTRL"], zn)
                    if d["primary"] or (sk == self.ref_src and fm == "F0_linear_z" and lab in ("composite_survival", "survival")):
                        d["p_M"], d["nullM_sd"] = self._engine_mperm(sk, vk, fm, d["z_AD_vs_CTRL"], BM)
                    rows.append(d)
        E = pd.DataFrame(rows)
        if len(E):
            E["holm_primary_pG"] = np.nan
            ix = E.primary
            E.loc[ix, "holm_primary_pG"] = _holm(E.loc[ix, "p_G"].values)
            E["p_maxM_G"] = np.nan
        self.tsv(E, "E1_confirmatory_ROSMAP_phase2_formulas.tsv")
        self.E = E
        log(f"confirmatory ROSMAP: {len(E)} combinations in {time.time() - t0:.0f}s")
        if len(E) and E.primary.any():
            b = E[E.primary].sort_values("p_G").iloc[0]
            self.findings.append(f"Confirmatory ROSMAP (calibrated {self.cal_src}/{self.cal_formula}): best primary "
                                 f"{b.vector_label} z {b.z_AD_vs_CTRL:+.2f}, OR {b.OR_AD:.2f}, p_G {b.p_G:.3g}, "
                                 f"p_M {b.get('p_M', np.nan):.3g}, Holm {b.holm_primary_pG:.3g}.")

    def _engine_mperm(self, sk, vk, fm, zobs, B):
        eng = self.eng
        o = eng.prim
        A0 = eng.Afull[sk]
        G0 = eng.Gfull[sk]
        v = eng.vec[vk]
        A = A0[:, G0.isin(v.index)]
        valid = (A > 0).sum(1) >= mb.MIN_TARGETS
        vi = np.where(valid)[0]
        terc = pd.qcut(stats.rankdata(eng.abund.values[vi]), 3, labels=False)
        zs = []
        for b in range(B):
            perm = np.arange(A0.shape[0])
            perm[vi] = vi[mb.strata_perm(terc, 1, self.rng)[:, 0]]
            rr = eng.M_for(sk, vk, fm, A_override=A0[perm])
            if rr is None:
                continue
            M, sc, _ = rr
            zs.append(mb.test_outcome(o, (M @ sc)[:, None])[0])
        z = np.array(zs)
        return mb.emp_p(zobs, z), float(np.nanstd(z))

    # =============================================================================================== part 6
    def clinical(self):
        eng, ns, log = self.eng, self.ns, self.log
        P = ns["P"]
        names = [k for k, a in self.axes.items() if a["family"] in ("cell_composition", "literature", "crispr_primary",
                                                                     "positive_control")]
        S = {}
        for k in names:
            s, _ = self.axis_score(ns, k)
            if s is not None:
                S[k] = s.values
        fm = self.fold_models.get("ROSMAP_NS", {}).get("models", {})
        for nm in ("meta_LC", "enet_zerosum", "ktsp"):
            if nm in fm:
                s = fm[nm](ns["Lx"])
                if s is not None:
                    S[f"trained_without_ROSMAP:{nm}"] = np.asarray(s, float)
        comp, _ = self.axis_score(ns, self.comp_axis)
        rows = []
        for o in eng.O:
            m = o["mask"]
            for k, s in S.items():
                e = mb.fit_effect(o["kind"], o["y"][m], o["C"], s[m])
                d = dict(score=k, analysis=o["name"], label=o["label"], n=int(m.sum()), estimate=e["effect"], lo=e["lo"],
                         hi=e["hi"], z=e["z"], p=e["p"], scale=e["scale"])
                if comp is not None and k != self.comp_axis:
                    e2 = mb.fit_effect(o["kind"], o["y"][m], o["C"], s[m], extra=comp.values[m])
                    d.update(estimate_neuron_adjusted=e2["effect"], p_neuron_adjusted=e2["p"])
                rows.append(d)
        # interactions and strata (sex, APOE4): modifier removed from the covariate set before it is added
        import statsmodels.api as sm
        o = eng.prim
        m = o["mask"]
        y = o["y"][m]
        Pm = P.loc[m]
        for mod, col in (("female", "female"), ("apoe4_carrier", "apoe4")):
            if col not in Pm:
                continue
            mv = Pm[col].values.astype(float)
            if mod == "apoe4_carrier":
                mv = np.where(np.isfinite(mv), (mv > 0).astype(float), np.nan)
            ok = np.isfinite(mv)
            Cm, _ = mb.design_matrix(Pm.loc[ok], [c for c in eng.covs if c != col])
            for k, s in S.items():
                x = s[m][ok]
                x = (x - x.mean()) / x.std()
                D = np.column_stack([Cm, x, mv[ok], x * mv[ok]])
                try:
                    f = sm.Logit(y[ok], D).fit(disp=0, maxiter=200)
                    b, se, p = f.params[-1], f.bse[-1], f.pvalues[-1]
                    rows.append(dict(score=k, analysis=f"interaction score x {mod} (AD vs CTRL)", n=int(ok.sum()),
                                     estimate=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                                     z=float(b / se), p=float(p), scale="OR ratio per SD"))
                except Exception as e:  # noqa: BLE001
                    rows.append(dict(score=k, analysis=f"interaction score x {mod}", p=np.nan, scale=str(e)[:60]))
                for lev in (0.0, 1.0):
                    sel = ok & (mv == lev)
                    if (y[sel] == 1).sum() < 10 or (y[sel] == 0).sum() < 10:
                        continue
                    Cs, _ = mb.design_matrix(Pm.loc[sel], [c for c in eng.covs if c != col])
                    e = mb.fit_effect("binary", y[sel], Cs, s[m][sel])
                    rows.append(dict(score=k, analysis=f"AD vs CTRL in {mod}={int(lev)}", n=int(sel.sum()), estimate=e["effect"],
                                     lo=e["lo"], hi=e["hi"], z=e["z"], p=e["p"], scale=e["scale"]))
        # Cox model of age at AD diagnosis
        rows += self._cox(S)
        # cell-type proportions
        if self.props is not None:
            for k, s in S.items():
                for col in self.props.columns:
                    r, p = c3.spearman(s, c3.logit_prop(self.props[col].values))
                    rows.append(dict(score=k, analysis=f"Spearman with snRNA {col}", n=int(np.isfinite(self.props[col]).sum()),
                                     estimate=r, p=p, scale="Spearman rho"))
        CL = pd.DataFrame(rows)
        self.tsv(CL, "C1_clinical_ROSMAP_NanoString.tsv")
        self.CL = CL
        # second platform (same individuals): AD and resilience only
        if "ROSMAP_SEQ" in self.by:
            sq = self.by["ROSMAP_SEQ"]
            rr = []
            Pq = sq["P"]
            covs = [c for c in ("age_death", "female", "pmi") if c in Pq]
            yq = sq["y"]
            mq = np.isfinite(yq)
            Cq, _ = mb.design_matrix(Pq.loc[mq], covs)
            for k in names:
                s, _ = self.axis_score(sq, k)
                if s is None:
                    continue
                e = mb.fit_effect("binary", yq[mq], Cq, s.values[mq])
                rr.append(dict(score=k, analysis="AD_vs_CTRL", n=int(mq.sum()), estimate=e["effect"], lo=e["lo"], hi=e["hi"],
                               p=e["p"], scale=e["scale"]))
            self.tsv(pd.DataFrame(rr), "C2_clinical_ROSMAP_smallRNAseq.tsv")
        res = CL[(CL.analysis == "resilience_mmse_given_pathology")].sort_values("p")
        if len(res):
            b = res.iloc[0]
            self.findings.append(f"Cognitive resilience (MMSE given Braak and CERAD): strongest {b.score} "
                                 f"{b.estimate:+.3f} SD/SD, p {b.p:.2g}.")

    def _cox(self, S):
        import statsmodels.api as sm  # noqa: F401
        from statsmodels.duration.hazard_regression import PHReg
        cp = self.cfg.get("clinical")
        if not cp or not os.path.exists(cp):
            return []
        cl = pd.read_csv(cp, dtype=str, low_memory=False)
        need = {"individualID", "age_first_ad_dx"}
        if not need <= set(cl.columns):
            self.log("Cox: age_first_ad_dx not in the clinical file; skipped")
            return []
        cl = cl.drop_duplicates("individualID").set_index(cl.drop_duplicates("individualID").individualID.map(mb.clean_id))
        P = self.ns["P"]
        ind = P.individualID.astype(str).values
        sub = cl.reindex(ind)
        dx = c3.num(sub.age_first_ad_dx.values)
        last = c3.num(sub["age_at_visit_max"].values) if "age_at_visit_max" in sub else np.full(len(sub), np.nan)
        death = c3.num(sub["age_death"].values) if "age_death" in sub else np.full(len(sub), np.nan)
        t = np.where(np.isfinite(dx), dx, np.where(np.isfinite(last), last, death))
        ev = np.isfinite(dx).astype(float)
        covs = []
        for c in ("female", "educ", "apoe4"):
            if c in P:
                v = P[c].values.astype(float)
                covs.append(np.where(np.isfinite(v), v, np.nanmedian(v)))
        rows = []
        ok = np.isfinite(t) & (t > 0)
        for k, s in S.items():
            x = (s - np.nanmean(s)) / np.nanstd(s)
            X = np.column_stack([x] + covs)[ok]
            try:
                r = PHReg(t[ok], X, status=ev[ok], ties="efron").fit()
                b, se = r.params[0], r.bse[0]
                rows.append(dict(score=k, analysis="Cox: age at AD diagnosis (time = age; censored at last visit)",
                                 n=int(ok.sum()), n_events=int(ev[ok].sum()), estimate=float(np.exp(b)),
                                 lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)), z=float(b / se),
                                 p=float(2 * stats.norm.sf(abs(b / se))), scale="HR per SD"))
            except Exception as e:  # noqa: BLE001
                rows.append(dict(score=k, analysis="Cox", p=np.nan, scale=str(e)[:60]))
        return rows

    # =============================================================================================== part 7
    def bridges(self):
        rows = []
        if "ROSMAP_SEQ" in self.by and self.overlap:
            a, b = self.ns, self.by["ROSMAP_SEQ"]
            ov = sorted(self.overlap)
            ia = pd.Series(np.arange(len(a["indiv"])), index=a["indiv"])
            ib = pd.Series(np.arange(len(b["indiv"])), index=b["indiv"])
            ia = ia[~ia.index.duplicated()]
            ib = ib[~ib.index.duplicated()]
            La, Lb = a["Lx"].iloc[ia[ov].values], b["Lx"].iloc[ib[ov].values]
            keys = La.columns.intersection(Lb.columns)
            per = [c3.spearman(La[k].values, Lb[k].values)[0] for k in keys]
            PK = pd.DataFrame({"mirna_key": keys, "spearman_same_individuals": per})
            self.tsv(PK, "P1_platform_agreement_per_mirna.tsv")
            for k in self.axes:
                if self.axes[k]["family"] not in ("cell_composition", "literature", "crispr_primary", "positive_control"):
                    continue
                sa, _ = c3.log_contrast(La, self.axes[k]["v"])
                sb, _ = c3.log_contrast(Lb, self.axes[k]["v"])
                if sa is None or sb is None:
                    continue
                rows.append(dict(bridge="NanoString vs small RNA-seq (same individuals)", score=k, n=len(ov),
                                 spearman=c3.spearman(sa.values, sb.values)[0]))
            ya = a["y"][ia[ov].values]
            ga, sa_ = c3.g_cols(La[keys].values, ya)
            gb, sb_ = c3.g_cols(Lb[keys].values, ya)
            rows.append(dict(bridge="per-miRNA AD effects, same individuals, two platforms", score="all miRNAs",
                             n=len(keys), spearman=c3.spearman(ga, gb)[0]))
            self.findings.append(f"Same {len(ov)} individuals on two platforms: median per-miRNA Spearman "
                                 f"{np.nanmedian(per):.2f}; per-miRNA AD effects agree with Spearman {c3.spearman(ga, gb)[0]:.2f}.")
        se = c3.serum_cohort(self.cfg, self.log)
        if se is not None and "GSE354056" in self.by:
            br = self.by["GSE354056"]
            donors = c3.geo_donors(self.cfg)
            Ks = c3.to_keys(se["A"], self.canon)
            Ls = c3.logcpm(Ks)[c3.expressed_keys(Ks, "counts")]
            pos_b = {d: i for i, d in enumerate(donors)}
            pairs = [(pos_b[d], j) for j, d in enumerate(se["donor"]) if d in pos_b]
            if len(pairs) >= 10:
                ib, js = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
                for k in self.axes:
                    if self.axes[k]["family"] not in ("cell_composition", "literature", "crispr_primary", "positive_control"):
                        continue
                    sb_, _ = c3.log_contrast(br["Lx"], self.axes[k]["v"])
                    ss_, _ = c3.log_contrast(Ls, self.axes[k]["v"], min_mass=0.2)
                    if sb_ is None or ss_ is None:
                        continue
                    r = c3.gse(ss_.values, se["y"])
                    rows.append(dict(bridge="temporal cortex vs serum (same donors, GSE354056)", score=k, n=len(pairs),
                                     spearman=c3.spearman(sb_.values[ib], ss_.values[js])[0], serum_g_AD=r["g"], serum_p=r["p"]))
        self.tsv(pd.DataFrame(rows), "P2_bridges.tsv")

    # =============================================================================================== part 8
    def mendelian(self):
        log = self.log
        q = self.cfg.get("mirqtl_file")
        gw = self.cfg.get("gwas_file")
        if not q or not os.path.exists(q):
            log("miR-QTL file not found; genetic anchor skipped")
            return
        if not gw or not os.path.exists(gw):
            log("AD GWAS summary statistics not found (data/gwas/); genetic anchor skipped")
            return
        Q = read_sumstats(q, log, kind="qtl", pmax=1e-4)
        if Q is None:
            return
        Q["key"] = [c3.key_of(f, self.canon) for f in Q.feature]
        Q = Q[Q.key.notna()]
        thr = PLAN3["mr"]["instrument_p"]
        lead = Q.sort_values("p").drop_duplicates("key")
        lead["instrument_strength"] = np.where(lead.p < thr, "p<1e-6", np.where(lead.p < PLAN3["mr"]["fallback_p"], "p<1e-5", "weak"))
        lead = lead[lead.p < PLAN3["mr"]["fallback_p"]]
        log(f"miR-QTL lead instruments: {len(lead)} miRNA keys (p < 1e-5), {int((lead.p < thr).sum())} at p < 1e-6")
        if not len(lead):
            return
        Gd = read_sumstats(gw, log, kind="gwas", ids=set(lead.snp), cp=set(lead.cp))
        if Gd is None or not len(Gd):
            log("no instrument found in the GWAS file; genetic anchor skipped")
            return
        byid = Gd.drop_duplicates("snp").set_index("snp")
        bycp = Gd.drop_duplicates("cp").set_index("cp")
        rows = []
        for r in lead.itertuples():
            g = byid.loc[r.snp] if r.snp in byid.index else (bycp.loc[r.cp] if r.cp in bycp.index and r.cp else None)
            if g is None:
                continue
            ea, oa, gea, goa = str(r.ea).upper(), str(r.oa).upper(), str(g.ea).upper(), str(g.oa).upper()
            if {ea, oa} in ({"A", "T"}, {"C", "G"}):
                continue
            if ea == gea and oa == goa:
                bg = g.beta
            elif ea == goa and oa == gea:
                bg = -g.beta
            else:
                continue
            ratio = bg / r.beta
            se = abs(g.se / r.beta)
            rows.append(dict(mirna_key=r.key, feature=r.feature, snp=r.snp, qtl_beta=r.beta, qtl_p=r.p,
                             instrument=r.instrument_strength, F_stat=(r.beta / r.se) ** 2 if r.se > 0 else np.nan,
                             gwas_beta=bg, gwas_p=g.p, wald_ratio=ratio, wald_se=se,
                             wald_p=float(2 * stats.norm.sf(abs(ratio / se))) if se > 0 else np.nan))
        MR = pd.DataFrame(rows)
        self.tsv(MR, "G1_mendelian_randomization_per_mirna.tsv")
        if len(MR) < 5:
            log(f"only {len(MR)} harmonised instruments; summary skipped")
            return
        out = []
        w = 1 / MR.wald_se ** 2
        if len(self.meta):
            for rep in ("R0_logCPM", "R2_composition_adjusted"):
                mm = self.meta[self.meta.representation == rep].set_index("mirna_key").g
                j = MR.mirna_key.isin(mm.index)
                if j.sum() >= 5:
                    x = mm.reindex(MR.mirna_key[j]).values
                    r = _wls_slope(MR.wald_ratio[j].values, x, w[j].values)
                    out.append(dict(test=f"Wald ratio vs observed brain AD effect ({rep})", n=int(j.sum()), **r))
        for k, a in self.axes.items():
            if a["family"] != "crispr_primary":
                continue
            v = a["v"]
            j = MR.mirna_key.isin(v.dropna().index)
            if j.sum() < 5:
                continue
            x = v.reindex(MR.mirna_key[j]).values
            r = _wls_slope(MR.wald_ratio[j].values, x, w[j].values)
            null = [_wls_slope(MR.wald_ratio[j].values, self.rng.permutation(x), w[j].values)["slope"] for _ in range(2000)]
            r["p_perm"] = mb.emp_p(r["slope"], np.array(null))
            out.append(dict(test=f"Wald ratio vs burden weight: {k}", n=int(j.sum()), **r))
        self.tsv(pd.DataFrame(out), "G2_mendelian_randomization_summary.tsv")
        self.findings.append(f"Genetic anchor: {len(MR)} miRNAs with harmonised miR-QTL instruments in the AD GWAS "
                             f"({int((MR.wald_p < 0.05).sum())} nominal Wald-ratio p < 0.05).")

    # =============================================================================================== part 9
    def clusters(self):
        gff = self.cfg.get("mirbase_gff")
        if not gff or not os.path.exists(gff):
            self.log("miRBase GFF not found; cluster analysis skipped")
            return
        pre = []
        with open(gff) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 9 or p[2] != "miRNA_primary_transcript":
                    continue
                nm = re.search(r"Name=([^;]+)", p[8])
                if nm:
                    pre.append((p[0], int(p[3]), int(p[4]), nm.group(1)))
        D = pd.DataFrame(pre, columns=["chr", "start", "end", "name"]).sort_values(["chr", "start"])
        cl, cid, last = [], -1, (None, -1e12)
        for r in D.itertuples():
            if r.chr != last[0] or r.start - last[1] > 10000:
                cid += 1
            cl.append(cid)
            last = (r.chr, r.end)
        D["cluster"] = cl
        D["key"] = [c3.key_of(n, self.canon) for n in D.name]
        size = D.groupby("cluster").key.nunique()
        D = D[D.cluster.isin(size[size >= 3].index)]
        lab = D.groupby("cluster").agg(chr=("chr", "first"), start=("start", "min"), end=("end", "max"),
                                       keys=("key", lambda k: sorted(set(x for x in k if x))))
        rows = []
        targets = [k for k, a in self.axes.items() if a["family"] in ("crispr_primary", "cell_composition", "literature")]
        for k in targets:
            v0 = self.axes[k]["v"]
            base = {x["short"]: c3.gse(self.axis_score(x, k)[0].values, x["y"])["g"] for x in self.Cad
                    if self.axis_score(x, k)[0] is not None}
            for cidx, r in lab.iterrows():
                ks = [x for x in r["keys"] if x in v0.dropna().index]
                if len(ks) < 2:
                    continue
                v = v0.drop(ks)
                d = dict(score=k, cluster=f"{r['chr']}:{r['start']}-{r['end']}", n_keys_removed=len(ks),
                         members=",".join(ks[:12]))
                for x in self.Cad:
                    s, _ = c3.log_contrast(x["Lx"], v)
                    if s is None:
                        continue
                    d[f"g_{x['short']}"] = c3.gse(s.values, x["y"])["g"]
                    d[f"delta_{x['short']}"] = d[f"g_{x['short']}"] - base.get(x["short"], np.nan)
                rows.append(d)
        self.tsv(pd.DataFrame(rows), "K1_leave_one_cluster_out.tsv")

    # =============================================================================================== part 10
    def audit(self):
        rows, sets = [], {}
        for p in self.cfg.get("all_mirtarbase_files", []):
            try:
                h = hashlib.md5()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
                hdr = pd.read_csv(p, nrows=2)
                sp = next((c for c in hdr.columns if c.lower().startswith("species (mirna")), None)
                mi = next((c for c in hdr.columns if c.lower() == "mirna"), None)
                tg = next((c for c in hdr.columns if c.lower() == "target gene"), None)
                d = pd.read_csv(p, usecols=[c for c in (sp, mi, tg) if c], dtype=str)
                spc = d[sp].value_counts() if sp else pd.Series(dtype=int)
                hs = d[d[sp].str.contains("sapiens|^hsa$", case=False, na=False)] if sp else d
                pairs = set(zip(hs[mi].str.lower(), hs[tg].str.upper()))
                sets[p] = pairs
                rows.append(dict(file=os.path.basename(p), size_MB=os.path.getsize(p) / 1e6, md5=h.hexdigest(), rows=len(d),
                                 species=";".join(f"{k}:{v}" for k, v in spc.head(4).items()), human_rows=len(hs),
                                 human_unique_pairs=len(pairs)))
            except Exception as e:  # noqa: BLE001
                rows.append(dict(file=os.path.basename(p), error=str(e)[:80]))
        A = pd.DataFrame(rows)
        ps = list(sets)
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                j = len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1)
                A.loc[A.file == os.path.basename(a), f"jaccard_vs_{os.path.basename(b)}"] = j
        self.tsv(A, "S2_mirtarbase_file_audit.tsv")

    # =============================================================================================== figures
    def figures(self):
        plt = mb._plt()
        F = self.F
        okabe = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
        # Fig 1: pairwise concordance per representation
        if hasattr(self, "pairwise") and len(self.pairwise):
            PR = self.pairwise
            reps = list(dict.fromkeys(PR.representation))
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            for i, rep in enumerate(reps):
                d = PR[PR.representation == rep]
                ax.scatter(np.full(len(d), i) + self.rng.uniform(-0.12, 0.12, len(d)), d.spearman, s=22, color=okabe[i % 8], alpha=0.8)
                ax.plot([i - 0.25, i + 0.25], [d.spearman.median()] * 2, color="k", lw=2)
            ax.axhline(0, color="grey", lw=0.8, ls=":")
            ax.set_xticks(range(len(reps)))
            ax.set_xticklabels([r.split("_", 1)[1].replace("_", " ") for r in reps], rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Spearman of per-miRNA AD effects\nbetween two cohorts")
            ax.set_title("Single-miRNA AD effects agree poorly between cohorts", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig1_between_cohort_concordance.png"), dpi=200)
            plt.close(fig)
        # Fig 2: dominant axis drives per-miRNA effects
        if hasattr(self, "pc1"):
            cs = [x for x in self.Cad if (x["short"], "R0_logCPM") in self.eff]
            fig, axs = plt.subplots(1, len(cs), figsize=(2.6 * len(cs), 2.8), squeeze=False)
            for a, x in zip(axs[0], cs):
                g = self.eff[(x["short"], "R0_logCPM")].g
                l1 = self.pc1[x["short"]].reindex(g.index)
                a.scatter(l1, g, s=8, color="#0072B2", alpha=0.6)
                r = np.corrcoef(l1, g)[0, 1]
                a.set_title(f"{x['short']}\nr = {r:+.2f}", fontsize=8)
                a.set_xlabel("PC1 loading", fontsize=8)
                a.axhline(0, color="grey", lw=0.6)
            axs[0][0].set_ylabel("per-miRNA AD effect (g)", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig2_dominant_axis_vs_mirna_effects.png"), dpi=200)
            plt.close(fig)
        # Fig 3: LOCO
        if hasattr(self, "LO") and len(self.LO):
            LO = self.LO
            LS = self.LS[self.LS.heldout_set == "all"].set_index("score")
            order = [s for s in ["top1", "topk_naive", "enet_naive", "enet_zerosum", "ktsp", "meta_LC"] if s in LS.index]
            order += [s for s in LS.index if s not in order and (s.startswith("cell:") or s.startswith("lit:") or s.startswith("control"))]
            order += [s for s in LS.index if s not in order]
            order = order[:24]
            cohorts = list(dict.fromkeys(LO.held_out))
            fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(order) + 1.4))
            for i, s in enumerate(order):
                d = LO[LO.score == s]
                for j, c in enumerate(cohorts):
                    r = d[d.held_out == c]
                    if len(r):
                        ax.errorbar(r.g.values[0], i + (j - len(cohorts) / 2) * 0.08, xerr=1.96 * r.se.values[0], fmt="o",
                                    ms=3, color=okabe[j % 8], lw=0.7, label=c if i == 0 else None)
                if s in LS.index:
                    ax.plot(LS.loc[s, "g"], i, marker="D", color="k", ms=5)
            ax.axvline(0, color="grey", lw=0.8)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([o[:48] for o in order], fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel("AD effect in the held-out cohort (Hedges g, 95% CI); diamond = random-effects meta")
            ax.legend(fontsize=7, loc="lower right", frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig3_leave_one_cohort_out.png"), dpi=200)
            plt.close(fig)
        # Fig 4: invariance
        if hasattr(self, "inv") and len(self.inv):
            S = self.inv.sort_values("mean_range_of_g_across_normalizations").tail(30)
            fig, ax = plt.subplots(figsize=(6.5, 0.25 * len(S) + 1.2))
            col = ["#D55E00" if s in ("top1", "topk_naive", "enet_naive", "control:mir-132_raw_level") else "#0072B2" for s in S.score]
            ax.barh(range(len(S)), S.mean_range_of_g_across_normalizations, color=col)
            ax.set_yticks(range(len(S)))
            ax.set_yticklabels([s[:48] for s in S.score], fontsize=7)
            ax.set_xlabel("range of AD g across five normalizations (mean over cohorts)")
            ax.set_title("orange: conventional scores; blue: zero-sum log-contrasts", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig4_normalization_invariance.png"), dpi=200)
            plt.close(fig)
        # Fig 5: per-miRNA meta g vs heterogeneity
        if hasattr(self, "meta") and len(self.meta):
            M = self.meta[self.meta.representation == "R0_logCPM"]
            fig, ax = plt.subplots(figsize=(5, 4))
            colr = M.consistency.map({"consistent": "#009E73", "significant_but_heterogeneous": "#E69F00",
                                      "heterogeneous": "#D55E00"}).fillna("#BBBBBB")
            ax.scatter(M.g, M.I2, s=10, c=colr)
            for stem in ("mir-132", "mir-212"):
                k = self.canon.get(stem, stem)
                r = M[M.mirna_key == k]
                if len(r):
                    ax.annotate(stem, (r.g.values[0], r.I2.values[0]), fontsize=8)
            ax.set_xlabel("random-effects meta AD effect (g)")
            ax.set_ylabel("heterogeneity I$^2$")
            ax.set_title("green: consistent; orange: significant but heterogeneous", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig5_mirna_meta_heterogeneity.png"), dpi=200)
            plt.close(fig)
        # Fig 6: primary CRISPR axes across cohorts
        if hasattr(self, "AX") and len(self.AX):
            d = self.AX[self.AX.family.isin(["crispr_primary", "cell_composition", "literature", "positive_control"])]
            axes = list(dict.fromkeys(d.axis))
            cohorts = list(dict.fromkeys(d.cohort))
            fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(axes) + 1.3))
            for i, a in enumerate(axes):
                for j, c in enumerate(cohorts):
                    r = d[(d.axis == a) & (d.cohort == c)]
                    if len(r):
                        ax.errorbar(r.g.values[0], i + (j - len(cohorts) / 2) * 0.09, xerr=1.96 * r.se.values[0], fmt="o", ms=3,
                                    color=okabe[j % 8], lw=0.7, label=c if i == 0 else None)
            ax.axvline(0, color="grey", lw=0.8)
            ax.set_yticks(range(len(axes)))
            ax.set_yticklabels([a[:52] for a in axes], fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel("AD effect (Hedges g, 95% CI)")
            ax.legend(fontsize=7, frameon=False, loc="lower right")
            fig.tight_layout()
            fig.savefig(os.path.join(F, "Fig6_label_free_axes_by_cohort.png"), dpi=200)
            plt.close(fig)

    # =============================================================================================== report
    def report(self):
        md = mb._md
        L = [f"# miRBurden phase 3 (v{VERSION})", "",
             f"Started {self.summary['started']}, finished {_dt.datetime.now().isoformat(timespec='seconds')}.", "",
             "## Key findings (numbers computed in this run)", ""]
        L += [f"- {f}" for f in self.findings] or ["- (none)"]
        L += ["", "## Cohorts", ""]
        if os.path.exists(os.path.join(self.T, "T0_cohorts.tsv")):
            L.append(md(pd.read_csv(os.path.join(self.T, "T0_cohorts.tsv"), sep="\t")))
        sections = [("Part 1: between-cohort concordance of single-miRNA effects", "R3_pairwise_concordance.tsv", None, 40),
                    ("Part 1: reliability and global shift", "R2_reliability_and_global_shift.tsv", None, 20),
                    ("Part 1: normalization sensitivity", "R5_normalization_sensitivity.tsv", None, 40),
                    ("Part 1: dominant axis of each cohort", "R6_dominant_axis.tsv", None, 20),
                    ("Part 1: positive controls", "R7_positive_controls.tsv", None, 10),
                    ("Part 2: label-free axes, meta-analysis and nulls", "A3_axes_meta_and_nulls.tsv",
                     lambda d: d[d.family.isin(["crispr_primary", "cell_composition", "literature", "positive_control"])], 80),
                    ("Part 3: leave-one-cohort-out summary", "L2_loco_summary.tsv", lambda d: d.sort_values(["heldout_set", "p"]), 60),
                    ("Part 4: normalization invariance", "I2_invariance_summary.tsv", None, 40),
                    ("Part 5: confirmatory ROSMAP (phase-2 formulas)", "E1_confirmatory_ROSMAP_phase2_formulas.tsv",
                     lambda d: d.sort_values("p_G"), 30),
                    ("Part 6: clinical (AD, resilience, interactions, Cox)", "C1_clinical_ROSMAP_NanoString.tsv",
                     lambda d: d[d.analysis.str.contains("AD_vs_CTRL|resilience|interaction|Cox")].sort_values("p"), 40),
                    ("Part 7: bridges", "P2_bridges.tsv", None, 40),
                    ("Part 8: genetic anchor", "G2_mendelian_randomization_summary.tsv", None, 20),
                    ("Part 10: miRTarBase file audit", "S2_mirtarbase_file_audit.tsv", None, 10)]
        for title, f, flt, n in sections:
            p = os.path.join(self.T, f)
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, sep="\t")
            if flt is not None:
                try:
                    d = flt(d)
                except Exception:  # noqa: BLE001
                    pass
            num = d.select_dtypes("number").columns
            d[num] = d[num].round(4)
            L += ["", f"## {title}", "", f"`tables/{f}` (first {min(n, len(d))} of {len(d)} rows)", "", md(d.head(n))]
        L += ["", "## Steps", "", md(pd.DataFrame(list(self.summary.get("steps", {}).items()), columns=["step", "status"]))]
        with open(os.path.join(self.out, "REPORT_PHASE3.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        self.summary["findings"] = self.findings
        with open(os.path.join(self.out, "summary_phase3.json"), "w") as f:
            json.dump(self.summary, f, indent=1, default=str)

    def run(self):
        self.step("load", self.load)
        if not hasattr(self, "C"):
            self.report()
            return 3
        self.step("axes", self.build_axes)
        self.step("diagnosis", self.diagnose)
        self.step("axes_across_cohorts", self.axes_across_cohorts)
        self.step("leave_one_cohort_out", self.loco)
        self.step("invariance", self.invariance)
        self.step("engine_confirmatory", self.engine_confirmatory)
        self.step("clinical", self.clinical)
        self.step("bridges", self.bridges)
        self.step("mendelian_randomization", self.mendelian)
        self.step("clusters", self.clusters)
        self.step("mirtarbase_audit", self.audit)
        self.step("figures", self.figures)
        self.report()
        failed = [k for k, v in self.summary.get("steps", {}).items() if v.startswith("FAILED")]
        self.log(f"phase 3 finished; failed steps: {failed or 'none'}")
        return 0 if not failed else 1


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def _holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    o = np.argsort(q)
    m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[o])
    r = np.empty(m)
    r[o] = np.minimum(adj, 1)
    out[ok] = r
    return out


def _wls_slope(y, x, w):
    y, x, w = map(lambda a: np.asarray(a, float), (y, x, w))
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(w)
    y, x, w = y[ok], x[ok], w[ok]
    if len(y) < 4 or np.std(x) == 0:
        return dict(slope=np.nan, se=np.nan, p=np.nan)
    X = np.column_stack([np.ones(len(x)), x])
    W = np.sqrt(w)
    b, res, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    r = y * W - (X * W[:, None]) @ b
    s2 = (r ** 2).sum() / max(len(y) - 2, 1)
    cov = s2 * np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    se = float(np.sqrt(cov[1, 1]))
    return dict(slope=float(b[1]), se=se, p=float(2 * stats.t.sf(abs(b[1] / se), len(y) - 2)))


_SYN = {
    "feature": ("mirna", "mir", "gene", "phenotype", "pheno", "pid", "phenotypeid", "feature", "geneid", "mirnaid",
                "mirnaname", "probe"),
    "snp": ("snp", "rsid", "rs", "variantid", "variant", "sid", "snpid", "id", "markername", "marker"),
    "beta": ("beta", "slope", "effect", "b", "estimate", "betaqtl"),
    "se": ("se", "stderr", "slopese", "standarderror", "sebeta", "sebeta", "standard_error"),
    "t": ("t", "tstat", "tstatistic", "statistic", "zscore", "z"),
    "p": ("p", "pval", "pvalue", "pvalnominal", "npval", "pvaluenominal", "pv"),
    "ea": ("effectallele", "alt", "a1", "ea", "allele1", "assessedallele", "testedallele", "effect_allele", "counted"),
    "oa": ("otherallele", "ref", "a2", "nea", "allele2", "noneffectallele", "other_allele"),
    "chr": ("chr", "chrom", "chromosome", "snpchr", "hg38chrc", "chrname"),
    "pos": ("pos", "position", "bp", "snppos", "basepairlocation", "genpos", "positionhg38"),
    "or": ("or", "oddsratio"),
}


def _detect(cols):
    n = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
    out = {}
    for k, syn in _SYN.items():
        for s in syn:
            s2 = re.sub(r"[^a-z0-9]", "", s)
            if s2 in n:
                out[k] = n[s2]
                break
    return out


def read_sumstats(path, log, kind, pmax=None, ids=None, cp=None):
    """Column-name-agnostic reader for miR-QTL tables and GWAS summary statistics."""
    opener = __import__("gzip").open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        head = f.readline()
    sep = "\t" if "\t" in head else ("," if "," in head else r"\s+")
    cols = re.split(sep if sep != r"\s+" else r"\s+", head.strip())
    m = _detect(cols)
    need = ["snp", "beta" if "or" not in m else "or"]
    if kind == "qtl":
        need.append("feature")
    if any(k not in m for k in need) or not ({"se", "t", "p"} & set(m)):
        log(f"{os.path.basename(path)}: columns not recognised {cols[:15]}; skipped")
        return None
    use = list(dict.fromkeys(m.values()))
    parts = []
    for ch in pd.read_csv(path, sep=sep, usecols=use, chunksize=1_000_000, dtype=str, engine="c" if sep != r"\s+" else "python"):
        d = pd.DataFrame({"snp": ch[m["snp"]].astype(str)})
        d["beta"] = np.log(pd.to_numeric(ch[m["or"]], errors="coerce")) if "beta" not in m and "or" in m else pd.to_numeric(ch[m["beta"]], errors="coerce")
        d["p"] = pd.to_numeric(ch[m["p"]], errors="coerce") if "p" in m else np.nan
        if "se" in m:
            d["se"] = pd.to_numeric(ch[m["se"]], errors="coerce")
        elif "t" in m:
            d["se"] = (d.beta / pd.to_numeric(ch[m["t"]], errors="coerce")).abs()
        else:
            d["se"] = (d.beta / stats.norm.isf(d.p.clip(1e-300, 1) / 2)).abs()
        if d.p.isna().all():
            d["p"] = 2 * stats.norm.sf((d.beta / d.se).abs())
        d["ea"] = ch[m["ea"]].astype(str) if "ea" in m else ""
        d["oa"] = ch[m["oa"]].astype(str) if "oa" in m else ""
        if "chr" in m and "pos" in m:
            d["cp"] = ch[m["chr"]].astype(str).str.replace("chr", "", case=False) + ":" + ch[m["pos"]].astype(str)
        else:
            sp = d.snp.str.replace("chr", "", case=False).str.split(r"[:_]", expand=True)
            d["cp"] = (sp[0] + ":" + sp[1]) if sp.shape[1] >= 2 else ""
            if sp.shape[1] >= 4 and (d.ea == "").all():
                d["oa"], d["ea"] = sp[2], sp[3]
        if kind == "qtl":
            d["feature"] = ch[m["feature"]].astype(str)
            if pmax is not None:
                d = d[d.p < pmax]
        else:
            sel = d.snp.isin(ids or set()) | d.cp.isin(cp or set())
            d = d[sel]
        parts.append(d)
    D = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    D = D[np.isfinite(D.beta) & np.isfinite(D.se) & (D.se > 0)]
    if (D.ea == "").all():
        log(f"{os.path.basename(path)}: no allele columns; alleles cannot be harmonised, skipped")
        return None
    log(f"{os.path.basename(path)}: {len(D)} rows kept (columns {m})")
    return D


# --------------------------------------------------------------------------------------------------
# input discovery and self-test
# --------------------------------------------------------------------------------------------------
def locate3(project, cfg1, log):
    c = m2.locate2(project, os.path.dirname(project), cfg1, log)
    c["all_mirtarbase_files"] = list(c["mirtarbase_files"])
    c["phase2_calibration_table"] = os.path.join(project, "results", "miRBurden_phase2", "tables",
                                                 "T3_formula_calibration_on_mRNA.tsv")
    sd = c["smallrna_dir"]
    q = sorted(m2.glob_any(sd, ("*QTL*miRBase*", "*QTL*mirbase*")) or m2.glob_any(sd, ("*QTL*",)))
    c["mirqtl_file"] = q[0] if q else ""
    gw = sorted(m2.glob_any(os.path.join(project, "data", "gwas"), ("*.tsv.gz", "*.txt.gz", "*.tsv", "*.txt", "*.csv.gz")),
                key=os.path.getsize, reverse=True)
    c["gwas_file"] = gw[0] if gw else ""
    g = m2.glob_any(os.path.join(project, "data", "external"), ("hsa.gff3", "*.gff3"))
    c["mirbase_gff"] = g[0] if g else ""
    c["out_dir3"] = os.path.join(project, "results", "miRBurden_phase3")
    for k in ("mirqtl_file", "gwas_file", "mirbase_gff", "phase2_calibration_table"):
        log(f"  {k}: {c[k]}")
    return c


def selftest3(out, log):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(11)
    res = {}
    # 1. stem parsing and merged probes
    cases = {"hsa-miR-132-3p": ["mir-132"], "hsa-mir-124-1": ["mir-124"], "hsa-let-7a-2-3p": ["let-7a"],
             "hsa-miR-20a_hsa-miR-20b": ["mir-20a", "mir-20b"], "Hsa-Mir-124-P1_5p": ["mir-124"],
             "mir-219-2-3p": ["mir-219"], "hsa-miR-199a-3p_hsa-miR-199b-3p": ["mir-199a", "mir-199b"]}
    res["stem_parsing"] = all(c3.stems_of(k) == v for k, v in cases.items())
    canon = c3.build_canon([["hsa-miR-20a_hsa-miR-20b", "hsa-miR-21"], ["hsa-miR-20a-5p", "hsa-miR-20b-5p", "hsa-miR-21-5p"]])
    A = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["hsa-miR-20a-5p", "hsa-miR-20b-5p", "hsa-miR-21-5p"])
    K = c3.to_keys(A, canon)
    res["merged_probe_key"] = list(K.columns) == ["mir-20a+mir-20b", "mir-21"] and float(K.iloc[0, 0]) == 3.0
    # 2. exact invariance of a zero-sum log-contrast to per-sample scale and per-miRNA bias
    n, p = 60, 40
    T = rng.lognormal(3, 1, (n, p))
    L1 = pd.DataFrame(np.log2(T))
    L2 = pd.DataFrame(np.log2(T * rng.lognormal(0, 1, (n, 1)) * rng.lognormal(0, 1, (1, p))))
    v = pd.Series(rng.normal(size=p))
    s1, _ = c3.log_contrast(L1, v)
    s2, _ = c3.log_contrast(L2, v)
    res["log_contrast_invariance_max_dev"] = float(np.max(np.abs((s1 - s1.mean()) - (s2 - s2.mean()))))
    res["log_contrast_invariant"] = res["log_contrast_invariance_max_dev"] < 1e-8
    z1 = (L1 - L1.mean()) / L1.std()
    z2 = (L2 - L2.mean()) / L2.std()
    res["zscore_sum_not_invariant_corr"] = float(np.corrcoef(z1 @ v, z2 @ v)[0, 1])
    # 3. random-effects meta against a hand calculation
    r = c3.re_meta([0.5, 0.1, 0.3], [0.1, 0.1, 0.2])
    w = np.array([100, 100, 25.0])
    gf = (w * [0.5, 0.1, 0.3]).sum() / w.sum()
    Q = (w * (np.array([0.5, 0.1, 0.3]) - gf) ** 2).sum()
    res["re_meta_Q"] = bool(abs(r["Q"] - Q) < 1e-9 and r["tau2"] > 0 and 0 < r["I2"] < 1)
    # 4. k-TSP recovers a planted pair
    Ls, ys = [], []
    for _ in range(3):
        X = rng.normal(0, 1, (80, 30))
        y = (rng.random(80) < 0.5).astype(float)
        X[:, 3] += 1.5 * y
        X[:, 7] -= 1.5 * y
        Ls.append(pd.DataFrame(X, columns=[f"k{i}" for i in range(30)]))
        ys.append(y)
    pr = c3.ktsp_train(Ls, ys, k=3)
    res["ktsp_planted_pair"] = bool({pr[0][0], pr[0][1]} == {"k3", "k7"} or {"k3", "k7"} <= {pr[0][0], pr[0][1], pr[1][0], pr[1][1]})
    # 5. transfer under platform bias and a global shift: zero-sum elastic net vs naive (reported, not asserted)
    def world(shift):
        X = rng.normal(0, 1, (150, 40))
        y = (rng.random(150) < 0.5).astype(float)
        X[:, :5] += 0.8 * y[:, None]
        X += shift * y[:, None]  # AD-associated global shift (composition / RNA quality) in this cohort only
        X += rng.normal(0, 2, (1, 40))  # platform bias
        return pd.DataFrame(X, columns=[f"k{i}" for i in range(40)]), y
    tr = [world(0.0), world(0.0)]
    te = world(-1.0)
    keys = list(te[0].columns)
    try:
        bz = c3.enet_fit(np.vstack([c3.clr_centered(L, keys) for L, _ in tr]), np.concatenate([y for _, y in tr]), 1)
        bz -= bz.mean()
        bn = c3.enet_fit(np.vstack([c3.zscore_cols(L, keys) for L, _ in tr]), np.concatenate([y for _, y in tr]), 1)
        res["transfer_auc_zerosum"] = c3.gse(te[0][keys].values @ bz, te[1])["auc"]
        res["transfer_auc_naive"] = c3.gse(c3.zscore_cols(te[0], keys) @ bn, te[1])["auc"]
    except Exception as e:  # noqa: BLE001
        res["transfer_note"] = str(e)[:80]
    # 6. stem weights: a miRNA whose targets are essential gets a positive weight
    Am = np.zeros((3, 50), dtype=np.float32)
    Am[0, :10] = 1
    Am[1, 40:] = 1
    Am[2, :2] = 1
    s = np.linspace(2, -2, 50)
    w = c3.stem_weights(Am, s)
    res["stem_weights"] = bool(w[0] > 0 > w[1] and np.isnan(w[2]))
    res["holm"] = bool(np.allclose(_holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}
    res["passed"] = all(v for k, v in res.items() if isinstance(v, bool))
    with open(os.path.join(out, "selftest_phase3.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"phase-3 self-test {'PASSED' if res['passed'] else 'FAILED'}: {res}")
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
        log = mb.Log(os.path.join(args.out, "selftest_phase3.log"))
        return 0 if selftest3(args.out, log)["passed"] else 2
    cfg1 = json.load(open(args.config))
    out_dir = os.path.join(args.project, "results", "miRBurden_phase3")
    os.makedirs(out_dir, exist_ok=True)
    log = mb.Log(os.path.join(out_dir, "analysis_phase3.log"))
    log(f"miRBurden phase 3 v{VERSION}")
    cfg = locate3(args.project, cfg1, log)
    for ov in ("config_phase2_overrides.json", "config_phase3_overrides.json"):
        p = os.path.join(args.project, ov)
        if os.path.exists(p):
            cfg.update(json.load(open(p)))
            log(f"overrides: {p}")
    with open(os.path.join(out_dir, "analysis_plan_phase3.json"), "w") as f:
        json.dump(dict(PLAN3, prespecified_vectors=PRESPEC_VECTORS,
                       inputs={k: cfg.get(k) for k in ("all_mirtarbase_files", "tarbase", "depmap", "extra_screen_files",
                                                       "mirqtl_file", "gwas_file", "mirbase_gff", "phase2_calibration_table")},
                       frozen_at=_dt.datetime.now().isoformat(timespec="seconds")), f, indent=1)
    log("phase-3 plan frozen before outcomes are read: analysis_plan_phase3.json")
    return Phase3(cfg, log).run()


if __name__ == "__main__":
    sys.exit(main())
