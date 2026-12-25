exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
import shutil
TD = TOUT
os.makedirs(TD, exist_ok=True)
A0 = T("A0_datasets"); A0 = A0[A0.role == "main"].copy()
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
G = T("G1_every_configuration_every_cohort")
S = T("A2_models_side_by_side"); S["subset"] = S["subset"].fillna("all cohorts")
T1 = T("T1_design_choice_transitions_all_pairs")
A3 = T("A3_recipe_learned_on_other_cohorts_per_cohort")
G2 = T("G2_configurations_ranked_over_all_cohorts")
G0m = T("G0_target_maps"); G0w = T("G0_gene_weights")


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


# captions, column layouts and notes as edited for the manuscript
MS_TEXT = {
    'st_cohorts': ('llllp{3.0cm}rrrp{2.2cm}',
        '\\textbf{The 42 cohorts analysed.} One outcome per cohort (Materials and Methods). People: individuals with the outcome recorded; Cases: people in the case group (AD, or advanced stage, death or progression); miRNAs: miRNAs measured after quality control and harmonization; Clinical: covariates used in the models with clinical covariates.',
        'Cancer serum cohorts: GSE211692 (cancer cases only; outcome = stage at diagnosis). Dementia serum: GSE120584. AD brain: ROSMAP; the sequencing cohort contains no person of the NanoString cohort. PMI, post-mortem interval. Ordinal stage outcomes were evaluated by Spearman correlation, reported on the AUC scale.'),
    'st_collections': ('llrr',
        '\\textbf{Gene-set collections.} Pathways (max): the largest number of pathways that passed the filters (at least five targeted genes with non-zero weight and at least two targeting miRNAs) in any configuration; Pathways scored (median): the median over configurations and cohorts.',
        None),
    'st_maps': ('lp{5cm}rrr',
        '\\textbf{The 15 miRNA--target maps.} Pairs: miRNA--gene pairs after harmonization; miRNAs: miRNAs of the analysed cohorts with at least one target; Median targets: median number of target genes per miRNA. The maps range from a few thousand pairs supported by low-throughput experiments to millions of pairs from CLIP or prediction.',
        'miRTarBase current and v10: two releases of miRTarBase; single-method maps keep miRTarBase pairs supported by that method. Identical maps were removed before analysis.'),
    'st_per_cohort': ('lrrrrrrrrr',
        '\\textbf{Out-of-fold AUC of every miRNA and miRBurden model in every cohort.} miRNA ridge: ridge regression on log miRNA levels (the reference); miRNA ensemble: non-negative stacking of five miRNA-level ridge models; Selected: the miRBurden configuration with the lowest training error, chosen inside each training fold; Top-10: average of the ten configurations with the lowest training error; Ensemble: the miRBurden ensemble; Ens. + miRNA: ensemble whose library also contained the miRNA models; Best (after fact): the configuration with the highest out-of-fold AUC in the cohort, an optimistic upper reference that was not chosen honestly; Configs: configurations evaluated; \\% > ridge: share of configurations with a higher AUC than miRNA ridge.',
        None),
    'st_recipes': ('llp{6.6cm}rr',
        "\\textbf{A single recipe chosen on other cohorts and applied unchanged.} For each held-out cohort, the configuration with the largest mean gain over miRNA ridge in all other cohorts (rows ``Other cohorts'') or in the other cohorts of its family (``Same family''); cohorts sharing people or controls were excluded together. Gain in training cohorts: the mean gain that made the recipe win; Gain in held-out cohort: what it achieved when applied unchanged. The gains seen in the training cohorts did not carry over.",
        None),
    'st_summaries': ('p{3.6cm}p{1.8cm}lrrlr',
        "\\textbf{All model comparisons, overall and by disease family.} Random-effects mean AUC difference (Paule--Mandel heterogeneity, Hartung--Knapp 95\\% interval) with per-cohort influence-function standard errors; serum cancer cohorts sharing controls were treated as one cluster. AUC columns are unweighted means. Within one family the interval is computed over that family's cohorts; for the single dementia cohort it is the cohort's own 95\\% confidence interval.",
        None),
    'st_top_configs': ('rp{8.5cm}rrr',
        '\\textbf{The 25 configurations with the best average performance across all cohorts.} Among configurations evaluated in at least 80\\% of cohorts, ranked by the mean AUC gain over miRNA ridge. Even the best fixed configuration did not beat miRNA ridge on average, which is why \\mb\\ learns the configuration within each cohort.',
        None),
    'st_transitions': ('llp{3.6cm}rrlr',
        '\\textbf{Effect of every single design-choice change.} Each row compares configurations that differ only in the named choice (From $\\rightarrow$ To), within a cohort; the change in out-of-fold AUC was averaged over these pairs within each cohort and then over cohorts (95\\% $t$ interval over cohorts). Pairs: matched configuration pairs; Cohorts better: share of cohorts with a positive mean change. Figure~5 of the main text summarizes the comparisons with the reference level of each choice.',
        None),
    'st_weights': ('lp{7cm}lr',
        '\\textbf{Gene weights.} How much each gene counts in a pathway score. The last column gives the number of genes with a non-zero weight for the AD and dementia cohorts; CRISPRbrain screens were available for these three cohorts only.',
        None),
}
CLIN_NAMES = {"age": "age", "female": "sex", "age_death": "age at death", "pmi": "PMI", "stage": "stage"}


def longtable(df, name, colspec, caption, label, notes=None, size="\\scriptsize"):
    if name in MS_TEXT:
        colspec, caption, notes = MS_TEXT[name]
    head = " & ".join(f"\\textbf{{{c if chr(92) in str(c) else tex_escape(c)}}}" for c in df.columns) + " \\\\"
    L = [size, f"\\begin{{longtable}}{{{colspec}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", head, "\\midrule", "\\endfirsthead",
         "\\toprule", head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    for _, r in df.iterrows():
        L.append(" & ".join(str(v) for v in r.values) + " \\\\")
    L.append("\\end{longtable}")
    if notes:
        L.append(f"\\vspace{{-6pt}}{{\\scriptsize {notes}}}")
    L.append("\\normalsize")
    open(TD + name + ".tex", "w").write("\n".join(L) + "\n")


PLAT = {"AD-brain-ROSMAP_NS": "NanoString nCounter", "AD-brain-ROSMAP_SEQ_new": "Small RNA-seq"}
OUTC = {"late_stage": "Stage III--IV vs I--II", "stage": "Stage (ordinal)", "PFI_3y": "Progression within 3 y", "OS_5y": "Death within 5 y",
        "AD_vs_CTRL": "AD vs no cognitive impairment", "AD_vs_NC": "AD vs normal cognition"}
fam_order = {f: i for i, f in enumerate(["AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"])}
A0["o"] = A0.family.map(fam_order)
A0 = A0.sort_values(["o", "n"], ascending=[True, False])
# ST1 cohorts
st1 = pd.DataFrame({
    "Cohort": [tex_escape(short_name(d)) for d in A0.dataset],
    "Family": [FAMILY_SHORT[f] for f in A0.family],
    "Tissue": A0.tissue.str.capitalize(),
    "Platform": [PLAT.get(d, "3D-Gene microarray" if t == "serum" else "Illumina miRNA-seq") for d, t in zip(A0.dataset, A0.tissue)],
    "Outcome": [OUTC.get(o, o) for o in A0.outcome],
    "People": [f"{int(n):,}" for n in A0.n],
    "Cases": ["--" if pd.isna(c) else f"{int(c):,}" for c in A0.cases],
    "miRNAs": A0.mirnas.astype(int),
    "Clinical": [", ".join(CLIN_NAMES.get(v.strip(), v.strip()) for v in str(c).split(",")) for c in A0.clinical]})
longtable(st1, "st_cohorts", "llllp{3.2cm}rrr", "\\textbf{The 42 cohorts.} People and cases of the analysed outcome; miRNAs measured after quality control.", "stab:cohorts",
          "Cancer serum cohorts: GSE211692 (cancer cases only; outcome = stage at diagnosis). Dementia serum: GSE120584. AD brain: ROSMAP; the sequencing cohort contains no person of the NanoString cohort. Ordinal stage outcomes were evaluated by Spearman correlation, reported on the AUC scale.")
# ST2 target maps
EVID = {"consensus_mtb_tarbase": "Pairs in both miRTarBase and TarBase", "mtb_phase1_strong": "Reporter assay, western blot or qPCR",
        "mtb_phase1_all": "All experimental methods", "mtb_v10_strong": "Reporter assay, western blot or qPCR", "mtb_v10_all": "All experimental methods",
        "tier_reporter_phase1": "Luciferase reporter assay", "tier_western_phase1": "Western blot", "tier_qpcr_phase1": "qPCR", "tier_clip_phase1": "CLIP-based methods",
        "tier_expression_phase1": "Expression profiling (microarray, sequencing)", "tarbase_all": "All supported pairs", "tarbase_high": "High-confidence pairs",
        "tarbase_low": "Low-throughput experiments", "tarbase_neural": "Neural cells and tissues", "targetscan": "Conserved seed matches (prediction)"}
m = G0m.copy()
st2 = pd.DataFrame({"Target map": [tex_escape(MAP_LABEL[b]) for b in m.target_map], "Evidence": [EVID[b] for b in m.target_map],
                    "Pairs": [f"{int(x):,}" for x in m.pairs], "miRNAs": [f"{int(x):,}" for x in m.mirnas_with_targets], "Median targets": [f"{x:g}" for x in m.median_targets]})
longtable(st2, "st_maps", "lp{5cm}rrr", "\\textbf{Target maps.} Pairs, miRNAs with at least one target and median targets per miRNA (miRNA keys of the analysed cohorts).", "stab:maps",
          "miRTarBase current and v10: two releases of miRTarBase; single-method maps keep miRTarBase pairs supported by that method. Identical maps were removed before analysis.")
# ST3 weights (AD and one cancer context)
WDESC = {"UNIFORM": ("Uniform", "All genes weighted 1", "All"), "CONSTRAINT": ("LoF constraint", "gnomAD LOEUF, transformed so that constrained genes weigh more", "All"),
         "CRISPR": ("CRISPR survival / dependency", "CRISPRbrain neuronal survival (dementia); DepMap lineage dependency (cancer)", "All"),
         "CRISPR_OXIDATIVE": ("CRISPRbrain oxidative stress", "Survival of glutamatergic neurons without antioxidants (CRISPRi)", "Dementia"),
         "CRISPR_LYSOSOMAL": ("CRISPRbrain lysosomal failure", "Survival of PSAP-knockout glutamatergic neurons (CRISPRi)", "Dementia"),
         "CRISPR_LYSO_OXIDATIVE": ("CRISPRbrain lysosomal + oxidative", "PSAP knockout without antioxidants (CRISPRi)", "Dementia"),
         "PRIOR": ("Disease-gene prior", "Curated disease-gene lists of the cohort's disease", "All")}
ad = G0w[G0w.context == "AD"].set_index("gene_weight").genes_nonzero
st3 = pd.DataFrame([dict(Weight=WDESC[w][0], Source=WDESC[w][1], Cohorts=WDESC[w][2], **{"Genes (dementia)": f"{int(ad[w]):,}" if w in ad else "--"}) for w in WDESC])
longtable(st3, "st_weights", "lp{7cm}lr", "\\textbf{Gene weights.} Genes with a non-zero weight in the dementia context.", "stab:weights")
# ST4 collections
CDESC = {"KEGG": "KEGG pathways (MSigDB)", "GOBP": "Gene Ontology biological process (MSigDB)", "GOMF": "Gene Ontology molecular function (MSigDB)",
         "GOCC": "Gene Ontology cellular component (MSigDB)", "RECON3D": "Recon3D metabolic subsystems", "HUMANGEM": "Human-GEM metabolic subsystems"}
c = G.groupby("collection").pathways.agg(["max", "median"])
st4 = pd.DataFrame([dict(Collection=COLL_LABEL[k], Source=CDESC[k], **{"Pathways (max)": int(c.loc[k, "max"]), "Pathways scored (median)": int(c.loc[k, "median"])})
                    for k in ["KEGG", "GOBP", "GOMF", "GOCC", "RECON3D", "HUMANGEM"]])
longtable(st4, "st_collections", "llrr", "\\textbf{Gene-set collections.} Largest number of pathways with at least five targeted genes over configurations, and the median.", "stab:collections")
# ST5 per-cohort AUC
share = G.groupby("dataset").delta.apply(lambda v: 100 * (v > 0).mean())
ncfg = G.groupby("dataset").size()
rows = []
for d in A0.dataset:
    r = W.loc[d]
    rows.append({"Cohort": tex_escape(short_name(d)), "miRNA ridge": num(r[REF]), "miRNA ensemble": num(r[MENS]), "Selected": num(r[SEL]), "Top-10": num(r[TOP]),
                 "Ensemble": num(r[ENS]), "Ens. + miRNA": num(r[PLUS]), "Best (after fact)": num(r["best configuration chosen after the fact (optimistic reference)"]),
                 "Configs": f"{int(ncfg[d]):,}", "\\% > ridge": f"{share[d]:.0f}"})
longtable(pd.DataFrame(rows), "st_per_cohort", "lrrrrrrrrr", "\\textbf{Out-of-fold AUC of every model in every cohort.} Selected, configuration selected in training; Top-10, ten configurations with the lowest training error averaged; Ensemble, miRBurden; Best (after fact), the configuration with the highest out-of-fold AUC in the cohort, an optimistic upper reference; Configs, configurations evaluated; \\% > ridge, share of configurations above miRNA ridge.", "stab:percohort")
# ST6 summaries
models = [(ENS, "miRBurden ensemble"), (PLUS, "miRBurden + miRNA ensemble"), (TOP, "miRBurden top-10 average"), (SEL, "miRBurden, one configuration selected"),
          ("miRBurden: P1 (run-13 configuration)", "One fixed configuration (P1)"), (MENS, "Ensemble of miRNA models"), ("miRNAs: model selected in training", "miRNA model selected in training"),
          ("seed families", "Seed-family sums"), ("PCA of miRNAs", "Principal components"), ("miRNAs (lasso)", "Lasso"), ("miRNAs (log, unscaled)", "Ridge, unscaled log"),
          ("miRNAs (abundance)", "Ridge, abundance"), ("best configuration chosen after the fact (optimistic reference)", "Best configuration (after the fact)")]
rows = []
for ref, rlab in [(REF, "miRNA ridge"), (MENS, "miRNA ensemble")]:
    for mm, ml in models:
        if mm == ref:
            continue
        for sub, sl in [("all cohorts", "All (42)"), ("cancer serum (GSE211692)", "Cancer serum (12)"), ("cancer tissue (TCGA)", "Cancer tissue (27)"), ("AD brain (ROSMAP)", "AD brain (2)"),
                        ("dementia serum (GSE120584)", "Dementia serum (1)")]:
            x = S[(S.model == mm) & (S.reference == ref) & (S.subset == sub)]
            if not len(x):
                continue
            x = x.iloc[0]
            rows.append({"Model": ml if sub == "all cohorts" else "", "Reference": rlab if sub == "all cohorts" else "", "Cohorts": sl, "AUC": num(x.mean_auc_model),
                         "Ref. AUC": num(x.mean_auc_reference), "Difference (95\\% CI)": f"{num(x.mean_difference, 3, True)} ({num(x.low_95, 3, True)} to {num(x.high_95, 3, True)})",
                         "Higher": f"{int(x.cohorts_higher)}/{int(x.cohorts)}"})
longtable(pd.DataFrame(rows), "st_summaries", "p{3.6cm}p{1.8cm}lrrlr", "\\textbf{Model comparisons.} Random-effects mean AUC difference (Paule--Mandel heterogeneity, Hartung--Knapp interval) over cohorts with influence-function standard errors; AUC columns are unweighted means. Within one family the interval is computed over that family's cohorts.", "stab:summaries")
# ST7 transitions
R = T1[T1.is_reference_pair].copy()
FL = {"target_map": "Target map", "dilution": "Dilution", "collection": "Collection", "gene_weight": "Gene weight", "scoring": "Scoring rule"}
LABS = {**MAP_LABEL, **COLL_LABEL, **{k: v.replace("*", "") for k, v in WEIGHT_LABEL.items()}, **SCORE_LABEL, "0.0": "0", "0.5": "0.5", "1.0": "1"}
rows = []
for fac in ["collection", "scoring", "gene_weight", "target_map", "dilution"]:
    for x in R[R.factor == fac].sort_values("mean_change", ascending=False).itertuples():
        rows.append({"Design choice": FL[fac], "From": tex_escape(LABS.get(str(x.change_from), x.change_from)), "To": tex_escape(LABS.get(str(x.change_to), x.change_to)),
                     "Cohorts": x.cohorts, "Pairs": f"{int(x.matched_configurations):,}", "Change (95\\% CI)": f"{num(x.mean_change, 4, True)} ({num(x.low_95, 4, True)} to {num(x.high_95, 4, True)})",
                     "Cohorts better": f"{100 * x.share_cohorts_better:.0f}\\%"})
longtable(pd.DataFrame(rows), "st_transitions", "llp{3.6cm}rrlr", "\\textbf{Design-choice transitions.} Change in out-of-fold AUC when one choice changes and all others stay fixed, averaged within each cohort and then over cohorts (95\\% $t$ interval over cohorts).", "stab:transitions")
# ST8 recipes
rows = []
for d in A0.dataset:
    for lo, ll in [("other cohorts", "Other cohorts"), ("same family", "Same family")]:
        x = A3[(A3.cohort == d) & (A3.learned_on == lo)]
        if not len(x):
            continue
        x = x.iloc[0]
        b, rest = x.configuration.split("@"); a, coll, w, sc = rest.split("|")
        rows.append({"Held-out cohort": tex_escape(short_name(d)) if lo == "other cohorts" else "", "Learned on": ll,
                     "Recipe": tex_escape(f"{MAP_LABEL[b]}, α {a}, {COLL_LABEL[coll]}, {WEIGHT_LABEL[w].replace('*', '')}, {sc}"),
                     "Gain in training cohorts": num(x.mean_gain_in_training_cohorts, 3, True), "Gain in held-out cohort": num(x.gain_in_this_cohort, 3, True)})
longtable(pd.DataFrame(rows), "st_recipes", "llp{6.6cm}rr", "\\textbf{A single recipe chosen on other cohorts.} For each held-out cohort, the configuration with the largest mean gain over miRNA ridge in all other cohorts (or the other cohorts of its family), applied unchanged. Cohorts sharing people or controls were excluded together.", "stab:recipes")
# ST9 top configurations over all cohorts
rows = []
for x in G2.head(25).itertuples():
    b, rest = x.config.split("@"); a, coll, w, sc = rest.split("|")
    rows.append({"Rank": x.rank, "Configuration": tex_escape(f"{MAP_LABEL[b]}, α {a}, {COLL_LABEL[coll]}, {WEIGHT_LABEL[w].replace('*', '')}, {sc}"),
                 "Mean AUC": num(x.mean_auc), "Mean gain": num(x.mean_gain_vs_mirna_ridge, 4, True), "Cohorts higher": f"{100 * x.share_cohorts_higher:.0f}\\%"})
longtable(pd.DataFrame(rows), "st_top_configs", "rp{8.5cm}rrr", "\\textbf{The 25 configurations with the largest mean gain over miRNA ridge across all cohorts} (configurations evaluated in at least 80\\% of cohorts).", "stab:topconfigs")
print(sorted(os.listdir(TD)))
