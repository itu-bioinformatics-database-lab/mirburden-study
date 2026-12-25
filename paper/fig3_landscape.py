exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
# Methods:
# 1. Every pathway configuration was scored in every cohort with ridge regression on the folds shared by all models (out-of-fold AUC).
# 2. a: AUC of each configuration minus AUC of ridge on log miRNA expression; boxes show all configurations of a cohort (whiskers 5-95 %).
# 3. Diamonds: the miRBurden ensemble, whose configurations and weights were chosen inside each training fold.
#    Open triangles: the best formula, the configuration with the highest out-of-fold AUC, identified after the fact (optimistic).
# 4. b: share of the variance between configurations explained by each design choice, shared by all cohorts or cohort-specific.
# 5. c: Spearman correlation of configuration rankings between pairs of cohorts.
# 6. d: gain over miRNA ridge of a recipe chosen on the other cohorts, applied unchanged, and of the in-cohort ensemble.
G = T("G1_every_configuration_every_cohort")
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
V = T("T4_variance_between_configurations")
RT = T("T5_configuration_rankings_between_cohorts")
A3 = T("A3_recipe_learned_on_other_cohorts_per_cohort")
G4 = T("G4_best_configuration_per_cohort").set_index("dataset")

fig = plt.figure(figsize=(W2, 6.3))
gs = gridspec.GridSpec(3, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 1], wspace=0.55, hspace=1.05, left=0.17, right=0.98, top=0.92, bottom=0.07)

# a: landscape
ax = fig.add_subplot(gs[:, 0])
order = G.groupby("dataset").delta.median().sort_values().index
data = [G[G.dataset == n].delta.dropna().values for n in order]
fams = [G[G.dataset == n].family.iloc[0] for n in order]
bp = ax.boxplot(data, **HORIZONTAL, widths=0.62, showfliers=False, whis=(5, 95), patch_artist=True,
                medianprops=dict(color="#1F1F1F", lw=0.8), whiskerprops=dict(lw=0.5, color="#6B6B6B"), capprops=dict(lw=0.5, color="#6B6B6B"))
for b_, f_ in zip(bp["boxes"], fams):
    b_.set(facecolor=FAMILY_COLOR[f_], alpha=0.28, edgecolor=FAMILY_COLOR[f_], lw=0.5)
ens = (W[ENS] - W[REF]).reindex(order)
best = (G4["auc"] - W[REF]).reindex(order)
ax.scatter(best.values, np.arange(1, len(order) + 1), marker="^", s=13, facecolor="white", edgecolor="#1F1F1F", lw=0.6, zorder=5,
           label="best formula (after the fact)")
ax.scatter(ens.values, np.arange(1, len(order) + 1), marker="D", s=9, color=C_MB, zorder=4, label="miRBurden ensemble (out of fold)")
print("best formula minus ridge: min", round(float(best.min()), 3), "max", round(float(best.max()), 3), "mean", round(float(best.mean()), 3))
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(np.arange(1, len(order) + 1))
ax.set_yticklabels([short_name(n) for n in order], fontsize=6.5)
for t_, f_ in zip(ax.get_yticklabels(), fams):
    t_.set_color(FAMILY_COLOR[f_])
ax.set_xlabel("AUC difference from miRNA ridge")
ax.set_xlim(-0.5, 0.47)
ax.set_ylim(0.3, len(order) + 0.7)
from matplotlib.patches import Patch
hs = [Patch(facecolor=FAMILY_COLOR[f_], alpha=0.35, edgecolor=FAMILY_COLOR[f_], label=FAMILY_SHORT[f_]) for f_ in FAMILY_ORDER]
hs.append(plt.Line2D([], [], marker="D", ls="", color=C_MB, markersize=3.5, label="miRBurden ensemble"))
hs.append(plt.Line2D([], [], marker="^", ls="", markerfacecolor="white", markeredgecolor="#1F1F1F", markeredgewidth=0.6,
                     markersize=4.2, label="best formula (after the fact)"))
ax.legend(handles=hs, frameon=False, loc="lower left", bbox_to_anchor=(-0.38, 1.0), fontsize=6.5, ncol=3, borderaxespad=0.2, handletextpad=0.4, columnspacing=0.8, handlelength=1.2)
panel_letter(ax, "a", dx=-0.4, dy=1.09)

# b: variance decomposition
ax = fig.add_subplot(gs[0, 1])
lab = {"target_map": "Target map", "dilution": "Dilution", "collection": "Gene-set collection", "gene_weight": "Gene weight", "scoring": "Scoring rule"}
v = V.dropna(subset=["share_shared_by_all_cohorts"]).set_index("design_choice").reindex(["scoring", "collection", "target_map", "dilution", "gene_weight"])
rest = float(V[V.share_shared_by_all_cohorts.isna()].share_cohort_specific.iloc[0])
yv = np.arange(len(v))[::-1]
ax.barh(yv + 0.19, 100 * v.share_shared_by_all_cohorts, height=0.36, color="#3C3C3C", label="shared by all cohorts")
ax.barh(yv - 0.19, 100 * v.share_cohort_specific, height=0.36, color="#BDBDBD", label="cohort-specific")
ax.set_yticks(yv)
ax.set_yticklabels([lab[k] for k in v.index])
ax.set_xlabel("Variance between configurations (%)")
ax.legend(frameon=False, loc="lower right", fontsize=6.5, handlelength=1.0)
ax.set_xlim(0, 40)
ax.text(0.98, 1.02, f"combinations of choices: {100 * rest:.0f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#4A4A4A")
ax.set_title("Most variance between configurations\nis cohort-specific", loc="left", fontsize=8, pad=14)
panel_letter(ax, "b", dx=-0.55, dy=1.02)

# c: rank transfer
ax = fig.add_subplot(gs[1, 1])
bins = np.linspace(-0.6, 0.85, 30)
for same, col, lab_ in ((False, "#BDBDBD", "different disease families"), (True, "#3C3C3C", "same disease family")):
    s = RT[RT.same_family == same].spearman
    ax.hist(s, bins=bins, color=col, alpha=0.85 if same else 1.0, label=f"{lab_} (median {s.median():.2f})", histtype="stepfilled" if not same else "step", lw=1.0)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Rank correlation of configuration\nperformance between two cohorts")
ax.set_ylabel("Cohort pairs")
ad = RT[RT.cohort_a.str.contains("ROSMAP|dementia") & RT.cohort_b.str.contains("ROSMAP|dementia")].spearman
ymax = ax.get_ylim()[1]
ax.scatter(ad, np.full(len(ad), ymax * 1.06), marker="v", s=16, color=FAMILY_COLOR["AD brain (ROSMAP)"], zorder=5, clip_on=False,
           label=f"pairs of the three AD/dementia cohorts ({ad.min():.2f}-{ad.max():.2f})")
ax.set_ylim(0, ymax * 1.15)
ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(-0.02, 1.03), handlelength=1.2, borderaxespad=0.0)
panel_letter(ax, "c", dx=-0.32, dy=1.42)

# d: recipe transfer vs in-cohort ensemble
ax = fig.add_subplot(gs[2, 1])
oc = A3[A3.learned_on == "other cohorts"].set_index("cohort").gain_in_this_cohort
sf = A3[A3.learned_on == "same family"].set_index("cohort").gain_in_this_cohort
en = (W[ENS] - W[REF])
groups = [("Recipe from\nother cohorts", oc, C_GREY), ("Recipe from\nsame family", sf, C_GREY), ("miRBurden\nensemble", en, C_MB)]
rng = np.random.default_rng(3)
for i, (lab_, vals, col) in enumerate(groups):
    v_ = vals.dropna().values
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v_)), v_, s=5, color=col, alpha=0.7, lw=0)
    ax.hlines(np.median(v_), i - 0.3, i + 0.3, color="k", lw=1.2)
    ax.text(i, 0.36, f"{(v_ > 0).sum()}/{len(v_)}", ha="center", va="bottom", fontsize=6.5)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(3))
ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
ax.set_ylabel("AUC difference\nfrom miRNA ridge")
ax.set_ylim(-0.32, 0.42)
ax.set_title("Recipes fixed in advance fall short;\nlearning in each cohort works", loc="left", fontsize=8)
panel_letter(ax, "d", dx=-0.32, dy=1.05)
save(fig, "fig2_landscape")
