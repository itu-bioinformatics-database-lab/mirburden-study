exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
import re
TD = TOUT
def tex_escape(x):
    s = str(x)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("α", "$\\alpha$"), ("−", "$-$"), ("–", "--")]:
        s = s.replace(a, b)
    return s
def num(x, d=3, sign=False):
    if pd.isna(x):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
A0 = T("A0_datasets"); A0 = A0[A0.role == "main"].set_index("dataset")
G4 = T("G4_best_configuration_per_cohort").set_index("dataset")
AB = {"consensus_mtb_tarbase": "Consensus", "mtb_phase1_strong": "MTB strong", "mtb_phase1_all": "MTB all", "mtb_v10_strong": "MTB10 strong",
      "mtb_v10_all": "MTB10 all", "tier_reporter_phase1": "Reporter", "tier_western_phase1": "Western", "tier_qpcr_phase1": "qPCR", "tier_clip_phase1": "CLIP",
      "tier_expression_phase1": "Expression", "tarbase_all": "TarBase", "tarbase_high": "TarBase high", "tarbase_low": "TarBase low", "tarbase_neural": "TarBase neural",
      "targetscan": "TargetScan"}
CB = {"GOBP": "GO BP", "GOMF": "GO MF", "GOCC": "GO CC", "KEGG": "KEGG", "RECON3D": "Recon3D", "HUMANGEM": "Human-GEM"}
WB = {"UNIFORM": "uniform", "CONSTRAINT": "LOEUF", "CRISPR": "CRISPR", "PRIOR": "prior", "CRISPR_OXIDATIVE": "CRISPRbrain ox.", "CRISPR_LYSOSOMAL": "CRISPRbrain lys.",
      "CRISPR_LYSO_OXIDATIVE": "CRISPRbrain lys.+ox."}
def cfg_label(q):
    b, rest = q.split("@"); a, c, w, s = rest.split("|")
    return f"{AB[b]}, $\\alpha$={a}, {CB[c]}, {WB[w]}, {s}"
fam_order = ["AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]
rows = []
for f_ in fam_order:
    rows += sorted(W[W.family == f_].index, key=lambda n: short_name(n))
SELC, REFC, CLIN = "miRBurden (selected) + clinical", "miRNAs (log) + clinical", "clinical"
ENSC, MENSC = "miRBurden: ensemble + clinical", "miRNAs: ensemble + clinical"
HYB, HYBC = "miRBurden: hybrid (configurations + miRNA ridge)", "miRBurden: hybrid + clinical"
M19 = pd.read_csv(os.path.join(RUN19, "M1_metrics_every_model_every_cohort.tsv"), sep="\t")
M19["auc_scale"] = np.where(M19.kind == "continuous", (1 + M19.spearman) / 2, M19.auc)
P19 = pd.read_csv(os.path.join(RUN19, "M2_paired_tests_every_cohort.tsv"), sep="\t")
W[ENSC] = M19[M19.model == ENSC].set_index("dataset").auc_scale.reindex(W.index)
W[MENSC] = M19[M19.model == MENSC].set_index("dataset").auc_scale.reindex(W.index)
if HYB not in set(M19.model):
    raise SystemExit(f"{RUN19} has no hybrid models: give the metrics of run 20 (results/miRBurden_run20), which include runs 18 and 19")
W[HYB] = M19[M19.model == HYB].set_index("dataset").auc_scale.reindex(W.index)
W[HYBC] = M19[M19.model == HYBC].set_index("dataset").auc_scale.reindex(W.index)
assert W[ENSC].notna().all() and W[HYB].notna().all() and W[HYBC].notna().all()
import sys as _sys; _sys.path.insert(0, os.environ["MIRB_PIPELINE"]); import mirb16_core as _k16
_A0all = T("A0_datasets").set_index("dataset")
def re19(m, ref):
    x = P19[(P19.model == m) & (P19.reference == ref)].dropna(subset=["diff", "se"])
    o = _k16.random_effects(x["diff"].values, x["se"].values, clusters=_A0all.loc[x.dataset, "cluster"].values)
    return o["mean"], o["low"], o["high"], int((x["diff"] > 0).sum())
def sig19(m, ref, n):
    x = P19[(P19.model == m) & (P19.reference == ref) & (P19.dataset == n)]
    return bool(len(x) and x.p.iloc[0] < 0.05 and x["diff"].iloc[0] > 0)
def sigdn19(m, ref, n):
    x = P19[(P19.model == m) & (P19.reference == ref) & (P19.dataset == n)]
    return bool(len(x) and x.p.iloc[0] < 0.05 and x["diff"].iloc[0] < 0)
SIGREF = {ENS: REF, ENSC: REFC, SEL: REF, SELC: REFC, HYB: REF, HYBC: REFC}
COLS = [ENS, ENSC, SEL, SELC, HYB, HYBC, REF, REFC, CLIN]
MBCOLS = [ENS, ENSC, SEL, SELC, HYB, HYBC]
FAMILY_FULL = {"AD brain (ROSMAP)": "AD brain (ROSMAP; NanoString and small RNA sequencing)", "dementia serum (GSE120584)": "Dementia serum (GSE120584; microarray)",
               "cancer serum (GSE211692)": "Cancer serum (GSE211692; microarray)", "cancer tissue (TCGA)": "Cancer tissue (TCGA; small RNA sequencing)"}          # miRBurden block, miRNA block, clinical
OUTC = {"AD_vs_CTRL": "AD", "AD_vs_NC": "AD", "late_stage": "III--IV", "stage": "Stage$^{o}$", "OS_5y": "Death 5y", "PFI_3y": "Progr. 3y"}
L = []
cur = None
for n in rows:
    f_ = W.loc[n, "family"]
    if f_ != cur:
        L.append(f"\\rowcolor{{famgrey}}\\multicolumn{{13}}{{@{{}}l}}{{\\rule{{0pt}}{{9pt}}\\textbf{{{FAMILY_FULL[f_]}}}}}\\\\")
        cur = f_
    v = [W.loc[n, m] for m in COLS]
    mx = max(x for x in v if pd.notna(x))
    cells = [("\\textbf{" + num(x) + "}") if abs(x - mx) < 5e-7 else num(x) for x in v]
    cells = [c_ + ("$^{*}$" if (m_ in SIGREF and sig19(m_, SIGREF[m_], n)) else "") for c_, m_ in zip(cells, COLS)]
    mb_best = any(abs(v[i] - mx) < 5e-7 for i in range(len(MBCOLS)))
    cl_best = abs(v[COLS.index(CLIN)] - mx) < 5e-7
    L.append(("\\rowcolor{mbshade}" if mb_best else ("\\rowcolor{clinshade}" if cl_best else "")) + " & ".join([tex_escape(short_name(n)), OUTC.get(A0.loc[n, "outcome"], A0.loc[n, "outcome"]), f"{int(A0.loc[n, 'n']):,}", *cells,
                         "\\cellcolor{bestshade}" + num(G4.loc[n, "auc"])]) + " \\\\")
L.append("\\midrule")
L.append(" & ".join(["\\multicolumn{3}{l}{\\textit{Mean AUC over 42 cohorts}}", *[num(W[m].mean()) for m in COLS], "\\cellcolor{bestshade}" + num(G4.auc.mean())]) + " \\\\")
mxr = W[COLS].max(axis=1)
L.append(" & ".join(["\\multicolumn{3}{l}{\\textit{Cohorts in which highest}}", *[str(int(((W[m] - mxr).abs() < 5e-7).sum())) for m in COLS], ""]) + " \\\\")
S2_ = T("A2_models_side_by_side"); S2_["subset"] = S2_["subset"].fillna("all cohorts")
def red(m, ref):
    x = S2_[(S2_.model == m) & (S2_.reference == ref) & (S2_.subset == "all cohorts")]
    if not len(x):
        return "--"
    x = x.iloc[0]
    a, b = num(x.mean_difference, sign=True), f"({num(x.low_95)},\\\\{num(x.high_95)})"
    if x.low_95 > 0 or x.high_95 < 0:
        a = "\\textbf{" + a + "}"
    return "{\\fontsize{5.6pt}{6.7pt}\\selectfont\\begin{tabular}[t]{@{}c@{}}" + a + "\\\\" + b + "\\end{tabular}}"
L.append("\\midrule")
def red19(m, ref):
    mean_, lo_, hi_, _ = re19(m, ref)
    a, b = num(mean_, sign=True), f"({num(lo_)},\\\\{num(hi_)})"
    if lo_ > 0 or hi_ < 0:
        a = "\\textbf{" + a + "}"
    return "{\\fontsize{5.6pt}{6.7pt}\\selectfont\\begin{tabular}[t]{@{}c@{}}" + a + "\\\\" + b + "\\end{tabular}}"
L.append(" & ".join(["\\multicolumn{3}{l}{\\begin{tabular}[t]{@{}l@{}}\\textit{Difference from}\\\\\\textit{miRNA ridge (95\\% CI)}\\end{tabular}}", red(ENS, REF), red19(ENSC, REF), red(SEL, REF), red(SELC, REF), red19(HYB, REF), "--", "--", red(REFC, REF), red(CLIN, REF), ""]) + " \\\\[8pt]")
L.append(" & ".join(["\\multicolumn{3}{l}{\\begin{tabular}[t]{@{}l@{}}\\textit{Difference from}\\\\\\textit{covariates only (95\\% CI)}\\end{tabular}}", "", red19(ENSC, CLIN), "", red(SELC, CLIN), "", red19(HYBC, CLIN), "", red(REFC, CLIN), "--", ""]) + " \\\\[8pt]")
L.append(" & ".join(["\\multicolumn{3}{l}{\\begin{tabular}[t]{@{}l@{}}\\textit{Difference from miRNA}\\\\\\textit{ridge + clinical (95\\% CI)}\\end{tabular}}", "", red19(ENSC, REFC), "", red(SELC, REFC), "", red19(HYBC, REFC), "", "--", "", ""]) + " \\\\[8pt]")
def st(x): return "\\textbf{\\begin{tabular}[b]{@{}c@{}}" + x + "\\end{tabular}}"
head1 = ("& & & \\multicolumn{6}{c}{\\textbf{miRBurden}} & \\multicolumn{2}{c}{\\textbf{miRNA model}} & \\textbf{Clinical} & \\cellcolor{bestshade}\\textbf{miRBurden}\\\\")
head2 = ("\\cmidrule(lr){4-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-12}"
         "& & & \\multicolumn{2}{c}{\\textbf{Ensemble}} & \\multicolumn{2}{c}{\\textbf{Selected formula}} & \\multicolumn{2}{c}{\\textbf{Hybrid}} & "
         "\\multicolumn{2}{c}{\\textbf{Ridge}} & \\textbf{Covariates} & \\cellcolor{bestshade}\\textbf{Best}\\\\")
head3 = ("\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}"
         "\\textbf{Cohort} & \\textbf{Outcome} & \\textbf{\\textit{n}} & " + " & ".join(["\\textbf{alone}", "\\textbf{+ clin.}"] * 4 + ["\\textbf{only}", "\\cellcolor{bestshade}\\textbf{formula}"]) + "\\\\")
_mxr = W[COLS].max(axis=1)
_mbbest = int((W[MBCOLS].max(axis=1) >= _mxr - 5e-7).sum())
_clbest = int(((W[CLIN] >= _mxr - 5e-7) & (W[MBCOLS].max(axis=1) < _mxr - 5e-7)).sum())
_mirbest = 42 - _mbbest - _clbest
print("Table 2 counts", _mbbest, _clbest, _mirbest)
for _a, _r in [(ENSC, SELC), (ENSC, ENS), (ENSC, MENSC), (ENS, MENS), (MENSC, REFC)]:
    print("RE19", _a, "|", _r, ["%.4f" % v for v in re19(_a, _r)[:3]])
for _a, _r in [(HYB, REF), (HYB, ENS), (HYB, MENS), (HYB, SEL), (HYBC, REFC), (HYBC, ENSC), (HYBC, CLIN), (HYBC, MENSC), (HYBC, HYB)]:
    print("RE20", _a, "|", _r, ["%.4f" % v for v in re19(_a, _r)[:3]], re19(_a, _r)[3])
for _m in MBCOLS:
    print("SIG", _m, sum(sig19(_m, SIGREF[_m], n) for n in rows), sum(sigdn19(_m, SIGREF[_m], n) for n in rows))
cap = ("\\textbf{Cohort-by-cohort comparison of miRBurden with miRNA-level and clinical models.} "
       "Out-of-fold AUC from the same person-grouped 10-fold cross-validation for every model (Outcome: AD, Alzheimer's disease vs controls; III--IV, stage III--IV vs I--II; $^{o}$ordinal stage, Spearman $\\rho$ on the AUC scale; Death 5y and Progr. 3y, death or progression within 5 or 3 years). "
       f"Each model is shown alone and with clinical covariates (+ clin.). \\textbf{{Bold AUC}}: the highest of the nine compared models in that cohort; $^{{*}}$, a miRBurden model significantly better than the matching miRNA ridge model in that cohort (miRNA ridge, or miRNA ridge + clinical for models with covariates; paired DeLong test, \\textit{{P}} $<$ 0.05). Row shading shows which model was highest: "
       f"{{\\setlength{{\\fboxsep}}{{1pt}}\\colorbox{{mbshade}}{{blue}}}}, a miRBurden model ({_mbbest} of 42 cohorts); {{\\setlength{{\\fboxsep}}{{1pt}}\\colorbox{{clinshade}}{{green}}}}, clinical covariates alone ({_clbest}); unshaded, a miRNA model ({_mirbest}). "
       "miRBurden models: the \\emph{ensemble} of the best configurations of each training fold, alone or with the clinical model added as one more member of the ensemble; the \\emph{selected formula}, the single configuration chosen for the cohort inside each training fold from the training people only, alone and combined with the cohort's clinical covariates; and the \\emph{hybrid}, the ensemble with miRNA ridge added as one more member (and the clinical model, for hybrid + clinical), which equalled the ensemble in 39 of 42 cohorts. "
       "\\emph{miRNA ridge}: ridge regression on standardized log miRNA levels, alone or with the same covariates; \\emph{Covariates only}: the covariates alone (age and, where recorded, sex, post-mortem interval or stage). "
       "Bottom rows: random-effects mean difference over the 42 cohorts with Hartung--Knapp 95\\% interval (lower, upper bound); the difference is \\textbf{bold} where the interval excludes zero. "
       "{\\setlength{\\fboxsep}{1pt}\\colorbox{bestshade}{miRBurden best formula}}, for reference only and not compared: the single configuration with the highest out-of-fold AUC among all 4,770--9,105 configurations of the cohort. Chosen after the held-out results were seen, its AUC is optimistic; it shows how much signal the best pathway score of each cohort can carry (formulas in \\ST{18}).")
T_ = ["\\begin{table*}[p]", f"\\caption{{{cap}}}\\label{{tab:headtohead}}%", "\\centering\\fontsize{6.3pt}{7.6pt}\\selectfont\\setlength{\\tabcolsep}{2.05pt}",
      "\\begin{tabular}{@{}l l r@{\\hspace{6pt}} c c@{\\hspace{6pt}} c c@{\\hspace{6pt}} c c@{\\hspace{6pt}} c c@{\\hspace{6pt}} c@{\\hspace{5pt}} c@{}}", "\\toprule", head1, head2, head3, "\\midrule"] + L + ["\\botrule", "\\end{tabular}", "\\end{table*}"]
open(TD + "st_headtohead.tex", "w").write("\n".join(T_) + "\n")
# Supplementary Table S18: best formula per cohort (after the fact)
rr = [{"Cohort": tex_escape(short_name(n)), "Best AUC (after the fact)": num(G4.loc[n, "auc"]), "miRBurden ensemble": num(W.loc[n, ENS]), "miRNA ridge": num(W.loc[n, REF]),
       "Formula": cfg_label(G4.loc[n, "config"]), "Configurations": f"{int(G4.loc[n, 'configurations']):,}", "Share above miRNA ridge": f"{100 * G4.loc[n, 'share_above_mirna_ridge']:.0f}\\%"} for n in rows]
BEST = pd.DataFrame(rr)

def simple_table(df, name, colspec, caption, label, size="\\footnotesize"):
    head = " & ".join(f"\\textbf{{{c}}}" for c in df.columns) + " \\\\"
    Lx = [size, f"\\begin{{longtable}}{{{colspec}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", head, "\\midrule", "\\endfirsthead",
          "\\toprule", head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    for _, r_ in df.iterrows():
        Lx.append(" & ".join(str(v) for v in r_.values) + " \\\\")
    Lx += ["\\end{longtable}", "\\normalsize"]
    open(TD + name + ".tex", "w").write("\n".join(Lx) + "\n")

# learners
LT = pd.read_csv(os.path.join(SOUT, "learners_vs_mirburden.tsv"), sep="\t").sort_values("auc", ascending=False)
d = pd.DataFrame({"Classifier on log miRNA levels": LT.label.map(tex_escape), "Mean AUC": LT.auc.map(num),
                  "Difference (95\\% CI)": [f"{num(a, sign=True)} ({num(b)} to {num(c)})" for a, b, c in zip(LT["diff"], LT.lo, LT.hi)],
                  "miRBurden higher": [f"{h}/{k}" for h, k in zip(LT.higher, LT.k)],
                  "Wilcoxon \\textit{P}": ["$<$0.001" if p < 0.001 else f"{p:.3f}" for p in LT.p]})
simple_table(d, "st_learners", "@{}lcccc@{}",
             "\\textbf{The miRBurden ensemble compared with 15 machine-learning classifiers and AutoML trained on miRNA levels.} All classifiers used the same person-grouped 10-fold partitions as miRBurden and log miRNA levels as input; "
             "hyperparameters were tuned by inner cross-validation inside each training fold. AutoML chose, inside each training fold, the classifier with the best inner cross-validation score. "
             "Mean AUC is over the cohorts in which the classifier could be fitted (Gaussian naive Bayes and shrinkage LDA: 39 cohorts with binary outcomes); the miRBurden ensemble averaged 0.669 over all 42 cohorts and 0.680 over those 39. "
             "Difference: mean over cohorts of the per-cohort AUC difference (miRBurden minus classifier), with a paired $t$ interval; \\textit{P}: two-sided Wilcoxon signed-rank test over cohorts.", "stab:learners")
# clinical
S2 = T("A2_models_side_by_side"); S2["subset"] = S2.subset.fillna("all cohorts")
pairs = [("miRBurden (selected) + clinical", "clinical"), ("miRNAs (log) + clinical", "clinical"), ("miRBurden (selected) + clinical", "miRNAs (log) + clinical"),
         ("miRBurden (selected) + clinical", REF), ("miRNAs (log) + clinical", REF)]
NM = {"miRBurden (selected) + clinical": "miRBurden selected + clinical", "miRNAs (log) + clinical": "miRNA ridge + clinical", "clinical": "Clinical only", REF: "miRNA ridge"}
FS = {"all cohorts": "All 42 cohorts", "AD brain (ROSMAP)": "AD brain (2)", "dementia serum (GSE120584)": "Dementia serum (1)", "cancer serum (GSE211692)": "Cancer serum (12)", "cancer tissue (TCGA)": "Cancer tissue (27)"}
rr = []
for a, b in pairs:
    for sub in ["all cohorts", "AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]:
        x = S2[(S2.model == a) & (S2.reference == b) & (S2.subset == sub)].iloc[0]
        rr.append({"Model": NM[a] if sub == "all cohorts" else "", "Reference": NM[b] if sub == "all cohorts" else "", "Cohorts": FS[sub], "AUC model": num(x.mean_auc_model), "AUC reference": num(x.mean_auc_reference),
                   "Difference (95\\% CI)": f"{num(x.mean_difference, sign=True)} ({num(x.low_95)} to {num(x.high_95)})", "Higher": f"{int(x.cohorts_higher)}/{int(x.cohorts)}"})
simple_table(pd.DataFrame(rr), "st_clinical", "@{}llccccc@{}",
             "\\textbf{Pathway scores and miRNAs combined with clinical covariates.} Random-effects mean AUC difference (Paule--Mandel, Hartung--Knapp 95\\% interval) over cohorts, as in the main analysis. "
             "Clinical covariates were age and, where recorded, sex, post-mortem interval or stage (Supplementary Table~S1). Both feature sets added strongly to clinical covariates; with covariates in the model, pathway scores and miRNAs performed alike.", "stab:clinical")
# AD repeats
R2 = T("R2_ad_cohorts_over_fold_splits")
models = [(ENS, "miRBurden ensemble"), (TOP, "miRBurden top-10 average"), (SEL, "miRBurden selected"), ("miRBurden: P1 (run-13 configuration)", "Configuration fixed in advance$^{a}$"),
          (MENS, "Ensemble of miRNA models"), ("miRNAs: model selected in training", "miRNA model selected in training")]
CO = [("AD-brain-ROSMAP_NS", "ROSMAP NanoString"), ("AD-brain-ROSMAP_SEQ_new", "ROSMAP sequencing"), ("serum-dementia-GSE120584", "Dementia serum")]
rr = []
for cid, cl in CO:
    for m, lab in models:
        x = R2[(R2.dataset == cid) & (R2.model == m) & (R2.reference == REF)].iloc[0]
        rr.append({"Cohort": cl if m == ENS else "", "Model": lab, "Mean AUC (SD)": f"{num(x.mean_auc_model)} ({x.sd_auc_model:.3f})", "miRNA ridge": num(x.mean_auc_reference),
                   "Difference (95\\% CI)": f"{num(x.mean_difference, sign=True)} ({num(x.low_95)} to {num(x.high_95)})", "Partitions higher": f"{round(x.share_splits_higher * x.splits):.0f}/{int(x.splits)}"})
simple_table(pd.DataFrame(rr), "st_ad_repeats", "@{}llcccc@{}",
             "\\textbf{AD and dementia cohorts over 20 random 10-fold partitions.} Each partition re-ran the whole pipeline, including the configuration search, so these values show how stable each comparison is to the choice of folds. "
             "Difference: mean over partitions of the AUC difference from miRNA ridge in the same partition, with a 95\\% interval over partitions. "
             "$^{a}$Consensus map, $\\alpha$=1, Recon3D, LOEUF weights, SUM; chosen in an earlier analysis of the ROSMAP NanoString data only. In the NanoString cohort it was therefore not tested independently; "
             "the ROSMAP sequencing cohort (different people, different platform) is an independent test.", "stab:adrepeats")
print("tables ok")

# ---------------- run-16 analyses on the same cohorts and folds: alternative target maps
R16 = RUN16
CFG = {"P1": "Consensus, $\\alpha$=1, Recon3D, LOEUF, SUM", "P2": "TargetScan, $\\alpha$=1, Recon3D, LOEUF, SUM", "P3": "Consensus, $\\alpha$=1, KEGG, uniform, SUM",
       "P4": "Consensus, $\\alpha$=1, KEGG, uniform, ZSUM", "P5": "Consensus, $\\alpha$=1, GO BP, uniform, SUM", "P6": "TarBase, KEGG, prior, SUM", "P7": "miRTarBase strong, KEGG, uniform, SUM"}
B2 = pd.read_csv(R16 + "B2_global_tests_full_cohorts.tsv", sep="\t")
b = B2[(B2.scope == "confirmatory") & (B2.features == "pathways") & B2.alternative.isin(["rewired", "family"])]
rr = []
for cid in CFG:
    for alt, al in (("rewired", "Degree-preserving rewired"), ("family", "Seed-family permuted")):
        x = b[(b.config == cid) & (b.alternative == alt)].iloc[0]
        rr.append({"Configuration": CFG[cid] if alt == "rewired" else "", "Alternative maps": al, "Maps": int(x.n_maps), "Cohorts": int(x.datasets),
                   "Real minus alternative (95\\% CI)": f"{num(x.mean_difference_auc, 4, sign=True)} ({num(x.mean_difference_low, 4)} to {num(x.mean_difference_high, 4)})",
                   "Real map better": f"{round(x.share_of_datasets_with_true_map_better * x.datasets):.0f}/{int(x.datasets)}", "\\textit{P}": f"{x.p:.3f}"})
simple_table(pd.DataFrame(rr), "st_altmaps", "@{}p{4.6cm}lrrccc@{}",
             "\\textbf{Real target maps do not predict better than alternative maps of the same shape.} For seven fixed configurations, pathway scores were built on the real miRNA--target map and on 100--1,000 alternative maps: degree-preserving rewired maps, in which every miRNA keeps its number of targets and every gene its number of targeting miRNAs (about 31\\% of real pairs remain), and seed-family-permuted maps, in which seed families exchange target profiles. "
             "Each model was fitted on the same folds as in the main analysis. Real minus alternative: mean over the 41 cohorts not used to choose any configuration of the out-of-fold AUC difference between the real map and the alternative maps; \\textit{P}: one-sided permutation test that the real map predicts better (the same alternative map in every cohort). "
             "Simulations on the real miRNA matrices showed 87\\% power to detect a real-map advantage when the pathway scores explain 10\\% of the outcome liability (Supplementary Note~S7).", "stab:altmaps")
I2 = pd.read_csv(R16 + "I2_pathway_summary.tsv", sep="\t")
GL = {"AD brain (ROSMAP)": "AD vs NCI, ROSMAP brain (2)", "pathological AD brain (ROSMAP)": "Pathological AD, ROSMAP brain (2)", "last MMSE, brain (ROSMAP)": "Last MMSE, ROSMAP brain (2)",
      "late stage (TCGA)": "Late stage, TCGA tumours (22)", "tumour vs normal (TCGA)": "Tumour vs normal, TCGA (12)"}
CL = {"P1": "Recon3D", "P2": "Recon3D (TargetScan)", "P3": "KEGG", "P5": "GO BP"}
rr = []
for g in GL:
    for cid in ("P1", "P2", "P3", "P5"):
        x = I2[(I2.group == g) & (I2.config == cid) & (I2.score == "pathways")].iloc[0]
        rep = f"{int(x.replicated_pathways)} vs {x.replicated_on_alternative_maps:.1f} (\\textit{{P}} = {x.p_replicated:.3f})" if pd.notna(x.replicated_pathways) else "--"
        rr.append({"Outcome (cohorts)": GL[g] if cid == "P1" else "", "Collection": CL[cid], "Pathways": f"{int(x.pathways):,}", "Associated": f"{int(x.associated_fdr05):,}",
                   "Associated and map-specific": int(x.associated_and_map_specific), "Replicated in both ROSMAP cohorts: real vs rewired maps": rep})
simple_table(pd.DataFrame(rr), "st_pathway_specificity", "@{}llrrcp{4.4cm}@{}",
             "\\textbf{Pathway associations found with real target maps are rarely specific to the real map.} For each pathway, the association of its score with the outcome (partial $z$ adjusted for clinical covariates) was combined over the cohorts of a group (weights $\\sqrt{n}$). Associated: FDR $<$ 5\\%. "
             "Map-specific: the combined association lies outside the distribution obtained with 100--500 degree-preserving rewired maps (FDR $<$ 5\\%). Thousands of pathways are associated with each outcome, but almost none more strongly than expected from a target map of the same shape. "
             "Last column (ROSMAP only): pathways significant in the same direction in both ROSMAP cohorts, with the real map and on average with rewired maps; only the Recon3D configuration chosen on ROSMAP NanoString replicated more pathways than rewired maps.", "stab:pathspec")
I1 = pd.read_csv(R16 + "I1b_top_pathways.tsv", sep="\t")
s = I1[(I1.associated_and_map_specific == True) & (I1.score == "pathways") & I1.group.isin(list(GL))]
rr = [{"Outcome": GL[r_.group], "Collection": CL.get(r_.config, r_.config), "Pathway": tex_escape(r_.pathway.split(": ", 1)[-1]), "Combined $z$": num(r_.z_combined, 2), "$z$ vs rewired maps": num(r_.z_against_maps, 2), "FDR vs maps": ("$<$0.001" if r_.fdr_maps < 0.001 else f"{r_.fdr_maps:.3f}")} for r_ in s.itertuples()]
simple_table(pd.DataFrame(rr), "st_specific_pathways", "@{}llp{6.2cm}rrr@{}",
             "\\textbf{The few pathway associations that were specific to the real target map.} All are in the ROSMAP brain cohorts, and all but one concern steroid, fatty-acid or xenobiotic metabolism; no association in the TCGA tumours was specific. Negative $z$ for AD and pathological AD, and positive $z$ for the last MMSE score, both mean lower pathway burden with worse disease.", "stab:specpath")
G2 = pd.read_csv(R16 + "G2_hold_out_summary.tsv", sep="\t")
g = G2[(G2.config == "P1") & G2.features.isin(["miRNAs", "pathways", "pathways + clinical", "clinical"])]
FN = {"miRNAs": "miRNAs (ridge)", "pathways": "Pathway scores (fixed configuration)", "pathways + clinical": "Pathway scores + clinical", "clinical": "Clinical only"}
rr = [{"Setting": ("ROSMAP: held-out batches (2 cohorts)" if r_.setting.startswith("ROSMAP") else "TCGA: held-out hospitals (24 cohorts)"), "Features": FN[r_.features],
       "AUC, random folds": num(r_.mean_random), "AUC, held-out sites": num(r_.mean_held_out), "Loss (95\\% CI)": f"{num(r_.mean_loss, sign=True)} ({num(r_.low)} to {num(r_.high)})"} for r_ in g.sort_values(["setting", "features"]).itertuples()]
simple_table(pd.DataFrame(rr), "st_holdout", "@{}llccc@{}",
             "\\textbf{Pathway scores are as robust as miRNAs to unseen processing batches and hospitals.} Models were trained with whole processing batches (ROSMAP) or tissue source sites (TCGA) held out and tested on the held-out ones; the loss is the AUC with random folds minus the AUC on held-out sites (positive = loss). Pathway scores lost no more than miRNAs.", "stab:holdout")
simple_table(BEST, "st_best_formula", "@{}lccc>{\\raggedright\\arraybackslash}p{4.6cm}rr@{}",
             "\\textbf{The best single formula of each cohort, identified after the fact.} For reference: the configuration with the highest out-of-fold AUC among all configurations of the cohort. Because it was chosen by looking at the held-out results, its AUC is optimistic; the honest counterparts are the miRBurden ensemble and the selected formula (Table~2 of the main text). Formula: target map (MTB, miRTarBase current; MTB10, miRTarBase v10; Consensus, pairs in both miRTarBase and TarBase; Reporter/Western/qPCR/CLIP/Expression, miRTarBase pairs supported by that experiment), dilution $\\alpha$, gene-set collection, gene weight (LOEUF, loss-of-function constraint; CRISPR, CRISPRbrain neuronal survival or DepMap dependency; ox., oxidative stress; lys., lysosomal failure) and scoring rule. Share above miRNA ridge: share of the cohort's configurations that beat miRNA ridge.", "stab:bestformula", size="\\scriptsize")

# Supplementary Table S19: the best formula of one cohort applied unchanged to other cohorts
from scipy import stats as _st
_G1 = T("G1_every_configuration_every_cohort")
_P = _G1.pivot_table(index="config", columns="dataset", values="auc")
_AD = ["AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new", "serum-dementia-GSE120584"]
rr = []
TRANSFER = {}
for a_ in _AD:
    c_ = _P[a_].idxmax()
    for b_ in _AD:
        if a_ == b_:
            continue
        v_ = _P.loc[c_, b_]; pct_ = _st.percentileofscore(_P[b_].dropna(), v_)
        TRANSFER[(a_, b_)] = (v_, W.loc[b_, REF], pct_)
        rr.append({"Formula found in": tex_escape(short_name(a_)), "Applied to": tex_escape(short_name(b_)), "Formula": cfg_label(c_),
                   "AUC": ("\\textbf{" + num(v_) + "}") if v_ > W.loc[b_, REF] else num(v_), "miRNA ridge": num(W.loc[b_, REF]),
                   "miRBurden ensemble": num(W.loc[b_, ENS]), "Rank among configurations": f"top {100 - pct_:.0f}\\%"})
_tc = [d_ for d_ in _P.columns if d_.startswith("TCGA")]
_gains = [(_P.loc[_P[a_].idxmax(), b_] - W.loc[b_, REF]) for a_ in _tc for b_ in _tc if a_ != b_ and np.isfinite(_P.loc[_P[a_].idxmax(), b_])]
TCGA_TRANSFER = (float(np.mean(_gains)), float(np.mean(np.array(_gains) > 0)), len(_gains))
rr.append({"Formula found in": "Each TCGA tumour type", "Applied to": "Each other tumour type", "Formula": f"{TCGA_TRANSFER[2]} pairs",
           "AUC": f"{num(TCGA_TRANSFER[0], sign=True)} vs ridge", "miRNA ridge": "", "miRBurden ensemble": "", "Rank among configurations": f"{100 * TCGA_TRANSFER[1]:.0f}\\% above ridge"})
simple_table(pd.DataFrame(rr), "st_transfer", "@{}ll>{\\raggedright\\arraybackslash}p{4.4cm}ccccc@{}",
             "\\textbf{The best formula of a cohort, applied unchanged to cohorts it has never seen.} For each AD or dementia cohort, the miRBurden best formula (the configuration with the highest out-of-fold AUC in that cohort; Supplementary Table~S18) was applied without any change to the other two cohorts, whose people, platforms or tissues differ. AUC: out-of-fold AUC of that formula in the new cohort, \\textbf{bold} where it exceeded miRNA ridge of the new cohort; rank: position of the transferred formula among all configurations of the new cohort. Formulas transferred between the brain cohorts and from dementia serum to brain ranked among the top 5--38\\% of the new cohort's configurations and beat miRNA ridge in three of four transfers into a brain cohort. The last row applies the best formula of each TCGA tumour type to every other tumour type (different diseases): mean AUC difference from miRNA ridge of the new tumour type and share of pairs above it. Formula abbreviations as in Supplementary Table~S18.", "stab:transfer", size="\\scriptsize")
print("transfer", {k: tuple(round(x, 3) for x in v) for k, v in TRANSFER.items()}, TCGA_TRANSFER)

# Supplementary Table S20: precision-recall and threshold metrics (run 19)
from scipy import stats as _st2
_B = M19[M19.kind == "binary"]
_mets = [("auc", "AUC"), ("auprc", "AUPRC"), ("balanced_accuracy", "Balanced accuracy"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("f1", "F1"), ("mcc", "MCC")]
_mods = [(ENS, "miRBurden ensemble"), (ENSC, "miRBurden ensemble + clinical"), (SEL, "miRBurden selected formula"), (SELC, "miRBurden selected formula + clinical"),
         (HYB, "miRBurden hybrid"), (HYBC, "miRBurden hybrid + clinical"),
         (REF, "miRNA ridge"), (REFC, "miRNA ridge + clinical"), (MENS, "Ensemble of miRNA models"), (MENSC, "Ensemble of miRNA models + clinical"), (CLIN, "Clinical only")]
rr = []
for m_, lab_ in _mods:
    x_ = _B[_B.model == m_]
    rr.append({"Model": lab_, **{h_: num(x_[c_].mean()) for c_, h_ in _mets}})
for a_, r_, lab_ in [(ENS, REF, "miRBurden ensemble $-$ miRNA ridge"), (ENSC, REFC, "miRBurden ensemble + clinical $-$ miRNA ridge + clinical"),
                     (ENS, MENS, "miRBurden ensemble $-$ ensemble of miRNA models"), (ENSC, MENSC, "miRBurden ensemble + clinical $-$ ensemble of miRNA models + clinical"),
                     (SEL, REF, "miRBurden selected formula $-$ miRNA ridge"), (SELC, REFC, "miRBurden selected formula + clinical $-$ miRNA ridge + clinical"), (ENSC, CLIN, "miRBurden ensemble + clinical $-$ clinical only"),
                     (HYB, REF, "miRBurden hybrid $-$ miRNA ridge"), (HYBC, REFC, "miRBurden hybrid + clinical $-$ miRNA ridge + clinical"), (HYB, ENS, "miRBurden hybrid $-$ miRBurden ensemble")]:
    pa_ = _B[_B.model == a_].set_index("dataset"); pr_ = _B[_B.model == r_].set_index("dataset")
    row_ = {"Model": "\\textit{" + lab_ + "}"}
    for c_, h_ in _mets:
        d_ = (pa_[c_] - pr_[c_]).dropna(); pv_ = _st2.wilcoxon(d_).pvalue
        cell_ = f"{num(d_.mean(), sign=True)} ({int((d_ > 0).sum())}/{len(d_)})"
        row_[h_] = ("\\textbf{" + cell_ + "}") if pv_ < 0.05 else cell_
    rr.append(row_)
_T20 = pd.DataFrame(rr)
simple_table(_T20, "st_metrics", "@{}>{\\raggedright\\arraybackslash}p{4.6cm}ccccccc@{}",
             "\\textbf{Precision--recall and threshold-dependent metrics over the 39 binary outcomes.} Upper rows: mean over cohorts of each metric from the out-of-fold predictions. Threshold-dependent metrics (balanced accuracy, sensitivity, specificity, F1 score and Matthews correlation coefficient, MCC) use a threshold equal to the outcome prevalence among the training people of each fold, so no held-out information is used. Lower rows (italics): mean per-cohort difference between two models and, in parentheses, the cohorts in which the first model was higher; \\textbf{bold}, two-sided Wilcoxon signed-rank \\textit{P} $<$ 0.05. AUPRC, area under the precision--recall curve.", "stab:metrics", size="\\scriptsize")
print("run16 tables ok")
