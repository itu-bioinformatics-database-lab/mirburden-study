exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
# Methods:
# 1. All panels read the run-18 tables (out-of-fold AUC on shared folds; ridge inside training folds).
# 2. S1: mean AUC (centred within cohort) of every pair of levels of two design choices.
# 3. S2: share of training folds in which each level was part of the configuration selected in training.
# 4. S3: out-of-fold AUC of four models in every cohort.
# 5. S4: configurations with the highest mean gain over miRNA ridge within each disease family.
# 6. S5: random-effects mean difference per disease family (95 % interval).
# 7. S6: share of cases in quintiles of out-of-fold risk from the configuration selected most often.
G = T("G1_every_configuration_every_cohort")
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
I = T("T3_two_way_interactions")
A6 = T("A6_how_often_each_choice_was_selected")
G3 = T("G3_best_recipes_per_disease_family")
S = T("A2_models_side_by_side"); S["subset"] = S["subset"].fillna("all cohorts")
P1 = T("P1_risk_quintiles_per_cohort")

# ---------- S1 interactions: collection x scoring, collection x gene weight
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[5, 4.2], wspace=0.75))
for ax, (fa, fb, la, lb, lev_b) in zip(axs, [("collection", "scoring", COLL_LABEL, SCORE_LABEL, ["SUM", "LOGSUM", "ZSUM", "ZIDF", "PLAGE"]),
                                            ("collection", "gene_weight", COLL_LABEL, WEIGHT_LABEL, ["UNIFORM", "CONSTRAINT", "CRISPR", "PRIOR"])]):
    d = I[(I.factor_a == fa) & (I.factor_b == fb)].pivot(index="level_a", columns="level_b", values="mean_centred_auc")
    rows = ["GOBP", "GOMF", "KEGG", "GOCC", "HUMANGEM", "RECON3D"]
    d = d.reindex(index=rows, columns=lev_b)
    im = ax.imshow(d.values, cmap="RdBu", vmin=-0.05, vmax=0.05, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v_ = d.values[i, j]
            ax.text(j, i, "not\nscored" if not np.isfinite(v_) else f"{v_:+.3f}", ha="center", va="center", fontsize=6.5,
                    color="#6B6B6B" if not np.isfinite(v_) else ("white" if abs(v_) > 0.033 else "black"))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([la[r] for r in rows])
    ax.set_xticks(range(len(lev_b))); ax.set_xticklabels([lb[c].replace("*", "") for c in lev_b], rotation=30, ha="right")
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("AUC relative to cohort mean", fontsize=7); cb.ax.tick_params(labelsize=6.5)
panel_letter(axs[0], "a", dx=-0.62, dy=1.05); panel_letter(axs[1], "b", dx=-0.7, dy=1.05)
save(fig, "sfig1_interactions", out=SOUT)

# ---------- S2 selection frequencies
fig = plt.figure(figsize=(W2, 4.4))
gs2 = gridspec.GridSpec(2, 3, wspace=1.3, hspace=0.55, width_ratios=[1, 1, 0.8])
spots = {"target_map": gs2[:, 0], "dilution": gs2[1, 2], "collection": gs2[0, 1], "gene_weight": gs2[1, 1], "scoring": gs2[0, 2]}
for fac, labf in [("target_map", MAP_LABEL), ("dilution", None), ("collection", COLL_LABEL), ("gene_weight", WEIGHT_LABEL), ("scoring", SCORE_LABEL)]:
    ax = fig.add_subplot(spots[fac])
    a = A6[A6.design_choice == fac].sort_values("share_of_training_folds")
    labs = [labf.get(x, x).replace("*", "") if labf else f"{float(x):g}" for x in a.level]
    ax.barh(range(len(a)), 100 * a.share_of_training_folds, color=C_MB, height=0.7)
    ax.set_yticks(range(len(a))); ax.set_yticklabels(labs, fontsize=6.5)
    ax.set_title({"target_map": "Target map", "dilution": "Dilution", "collection": "Collection", "gene_weight": "Gene weight", "scoring": "Scoring"}[fac], loc="left", fontsize=7)
    ax.set_xlabel("% of training folds", fontsize=7)
save(fig, "sfig2_selection_frequencies", out=SOUT)

# ---------- S3 per-cohort AUC
order = W[REF].sort_values().index
fig, ax = plt.subplots(figsize=(W1 + 0.4, 6.6))
yv = np.arange(len(order))
for m, col, mk, lab in [(REF, C_MIR, "s", "miRNA ridge"), (MENS, "#E8A87C", "s", "Ensemble of miRNA models"), (SEL, "#8DB6DD", "o", "miRBurden, one selected configuration"),
                        (ENS, C_MB, "D", "miRBurden ensemble")]:
    ax.scatter(W.loc[order, m], yv, s=10 if m == ENS else 7, marker=mk, color=col, label=lab, zorder=3 if m == ENS else 2, lw=0)
ax.axvline(0.5, color="#BDBDBD", lw=0.6, ls=":")
ax.set_yticks(yv); ax.set_yticklabels([short_name(n) for n in order], fontsize=6.5)
ax.set_xlabel("Out-of-fold AUC")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=2, handletextpad=0.2, columnspacing=0.8)
ax.set_ylim(-0.7, len(order) - 0.3)
save(fig, "sfig3_per_cohort_auc", width=W1 + 0.6, out=SOUT)

# ---------- S4 best recipes per family
fams = ["cancer serum (GSE211692)", "cancer tissue (TCGA)", "AD brain (ROSMAP)", "dementia serum (GSE120584)"]
fig, axs = plt.subplots(4, 1, figsize=(4.6, 7.0), gridspec_kw=dict(hspace=0.7))
for ax, f_ in zip(axs.ravel(), fams):
    g = G3[G3.family == f_].head(8).iloc[::-1]

    def lab(q):
        b, a, c, w, s = q.split("@")[0], q.split("@")[1].split("|")[0], q.split("|")[1], q.split("|")[2], q.split("|")[3]
        AB = {"consensus_mtb_tarbase": "Consensus", "mtb_phase1_strong": "MTB cur. strong", "mtb_phase1_all": "MTB cur. all", "mtb_v10_strong": "MTB v10 strong",
              "mtb_v10_all": "MTB v10 all", "tier_reporter_phase1": "Reporter", "tier_western_phase1": "Western", "tier_qpcr_phase1": "qPCR", "tier_clip_phase1": "CLIP",
              "tier_expression_phase1": "Expression", "tarbase_all": "TarBase all", "tarbase_high": "TarBase high", "tarbase_low": "TarBase low", "tarbase_neural": "TarBase neural",
              "targetscan": "TargetScan"}
        CB = {"GOBP": "GO BP", "GOMF": "GO MF", "GOCC": "GO CC", "KEGG": "KEGG", "RECON3D": "Recon3D", "HUMANGEM": "Human-GEM"}
        WB = {"UNIFORM": "uniform", "CONSTRAINT": "LOEUF", "CRISPR": "CRISPR", "PRIOR": "prior", "CRISPR_OXIDATIVE": "CRISPRbrain ox.", "CRISPR_LYSOSOMAL": "CRISPRbrain lys.",
              "CRISPR_LYSO_OXIDATIVE": "CRISPRbrain lys.+ox."}
        return f"{AB[b]} · α {a} · {CB[c]} · {WB[w]} · {s}"
    ax.barh(range(len(g)), g.mean_gain_vs_mirna_ridge, color=np.where(g.mean_gain_vs_mirna_ridge > 0, C_MB, C_MIR), height=0.7)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([lab(q) for q in g.config], fontsize=6.5)
    ax.axvline(0, color="k", lw=0.6)
    k = int(G[G.family == f_].dataset.nunique())
    ax.set_title(f"{FAMILY_SHORT[f_]} ({k} cohort{'s' if k > 1 else ''})", loc="left", fontsize=7)
    ax.set_xlabel("Mean AUC gain over miRNA ridge", fontsize=7)
save(fig, "sfig4_best_recipes_per_family", out=SOUT)

# ---------- S5 by family
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw=dict(wspace=0.15))
subs = ["all cohorts", "cancer serum (GSE211692)", "cancer tissue (TCGA)", "AD brain (ROSMAP)", "dementia serum (GSE120584)"]
labs = ["All 42 cohorts", "Cancer serum (12)", "Cancer tissue (27)", "AD brain (2)", "Dementia serum (1)"]
for ax, ref, ttl in zip(axs, [REF, MENS], ["vs miRNA ridge", "vs ensemble of miRNA models"]):
    s = S[(S.model == ENS) & (S.reference == ref)].set_index("subset").reindex(subs)
    yv = np.arange(len(subs))[::-1]
    ax.hlines(yv, s.low_95, s.high_95, color=C_MB, lw=1.1)
    ax.scatter(s.mean_difference, yv, color=C_MB, s=16, zorder=3)
    for y, r in zip(yv, s.itertuples()):
        ax.text(0.068, y, f"{int(r.cohorts_higher)}/{int(r.cohorts)}", va="center", fontsize=6.5, color="#4A4A4A")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(yv); ax.set_yticklabels(labs if ref == REF else [])
    ax.set_xlim(-0.03, 0.08)
    ax.set_title(f"miRBurden ensemble {ttl}", loc="left", fontsize=7)
    ax.set_xlabel("AUC difference (95% interval)")
    ax.set_ylim(-0.6, len(subs) - 0.1)
    ax.text(0.068, len(subs) - 0.35, "Cohorts\nhigher", fontsize=6.5, color="#4A4A4A", va="center")
    ax.set_title(f"miRBurden ensemble {ttl}", loc="left", fontsize=7, pad=14)
save(fig, "sfig5_by_family", out=SOUT)

# ---------- S6 person-level risk strata
P = P1[P1.case_rate.notna()].copy()
show = ["AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new", "serum-dementia-GSE120584", "serum-colorectal", "serum-pancreatic", "TCGA-BRCA", "TCGA-KIRC", "TCGA-THCA"]
show = [s_ for s_ in show if s_ in set(P.dataset)]
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.4), sharey=True, gridspec_kw=dict(wspace=0.25, hspace=0.7))
for ax, n in zip(axs.ravel(), show):
    g = P[P.dataset == n]
    f_ = W.loc[n, "family"]
    ax.bar(g.risk_quintile, 100 * g.case_rate, color=FAMILY_COLOR[f_], alpha=0.8, width=0.7)
    ax.set_title(short_name(n), loc="left", fontsize=7)
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_ylim(0, 100)
for ax in axs[:, 0]:
    ax.set_ylabel("Cases (%)")
for ax in axs[1]:
    ax.set_xlabel("Risk quintile")
save(fig, "sfig6_person_level_strata", out=SOUT)
