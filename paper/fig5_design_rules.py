exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
# Methods:
# 1. Every configuration was scored in every cohort (out-of-fold AUC, closed-form ridge, shared folds).
# 2. For one design choice, configurations that differ only in that choice were paired within a cohort; the AUC change was averaged per cohort.
# 3. Points: mean of the per-cohort changes over the cohorts in which both levels exist; lines: 95 % t intervals over cohorts.
# 4. b: the same paired change of each scoring rule against SUM, averaged within each platform family.
# 5. Numbers: cohorts in which the change was positive, out of the cohorts compared.
G = T("G1_every_configuration_every_cohort")
T1 = T("T1_design_choice_transitions_all_pairs")
R = T1[T1.is_reference_pair]
facs = ["target_map", "dilution", "collection", "gene_weight", "scoring"]


def paired(fac, l0, l1, D):
    others = [x for x in facs if x != fac]
    P = D.pivot_table(index=["dataset"] + others, columns=fac, values="auc")
    if l0 not in P or l1 not in P:
        return pd.Series(dtype=float)
    return (P[l1] - P[l0]).dropna().groupby(level="dataset").mean()


def dotpanel(ax, rows, labels, title_ref):
    yv = np.arange(len(rows))[::-1]
    for y, r in zip(yv, rows):
        col = C_MB if r["low"] > 0 else ("#B03A2E" if r["high"] < 0 else "#7A7A7A")
        ax.hlines(y, r["low"], r["high"], color=col, lw=1.0)
        ax.scatter(r["mean"], y, color=col, s=13, zorder=3)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(yv)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"AUC change vs {title_ref}")
    return yv


fig = plt.figure(figsize=(6.5, 5.9))
gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1.45], width_ratios=[1, 1], wspace=1.05, hspace=0.42, left=0.22, right=0.97, top=0.95, bottom=0.15)

# a: gene-set collections
ax = fig.add_subplot(gs[0, 0])
r = R[R.factor == "collection"].copy()
r = pd.concat([pd.DataFrame([dict(change_to="KEGG", mean_change=0, low_95=0, high_95=0, share_cohorts_better=np.nan, cohorts=42)]), r])
r = r.sort_values("mean_change", ascending=False)
rows = [dict(mean=x.mean_change, low=x.low_95, high=x.high_95) for x in r.itertuples()]
yv = dotpanel(ax, rows, [COLL_LABEL[x] for x in r.change_to], "KEGG")
for y, x in zip(yv, r.itertuples()):
    if np.isfinite(x.share_cohorts_better):
        ax.text(0.035, y, f"{round(x.share_cohorts_better * x.cohorts):.0f}/{x.cohorts}", va="center", fontsize=6.5, color="#4A4A4A")
ax.set_xlim(-0.03, 0.05)
ax.set_title("Gene-set collection", loc="left")
panel_letter(ax, "a", dx=-0.95, dy=1.05)

# b: scoring by platform
ax = fig.add_subplot(gs[0, 1])
fams = ["cancer serum (GSE211692)", "dementia serum (GSE120584)", "AD brain (ROSMAP)", "cancer tissue (TCGA)"]
meths = ["LOGSUM", "ZSUM", "ZIDF", "PLAGE"]
M = np.zeros((len(fams), len(meths)))
lab = [[""] * len(meths) for _ in fams]
for i, f_ in enumerate(fams):
    for j, m in enumerate(meths):
        s = paired("scoring", "SUM", m, G[G.family == f_])
        M[i, j] = s.mean()
        lab[i][j] = f"{s.mean():+.3f}\n{(s > 0).sum()}/{len(s)}"
im = ax.imshow(M, cmap="RdBu", vmin=-0.06, vmax=0.06, aspect="auto")
for i in range(len(fams)):
    for j in range(len(meths)):
        ax.text(j, i, lab[i][j], ha="center", va="center", fontsize=6.5, color="white" if abs(M[i, j]) > 0.04 else "black")
ax.set_xticks(range(len(meths)))
ax.set_xticklabels(meths, rotation=30, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(fams)))
ax.set_yticklabels(["Cancer serum\n(microarray)", "Dementia serum\n(microarray)", "AD brain\n(NanoString, seq.)", "Cancer tissue\n(sequencing)"])
ax.tick_params(length=0)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-0.06, 0, 0.06])
cb.set_label("AUC change vs SUM", fontsize=7)
cb.ax.tick_params(labelsize=6.5, length=2)
ax.set_title("Scoring rule by platform", loc="left")
panel_letter(ax, "b", dx=-0.75, dy=1.05)

# c: gene weights
ax = fig.add_subplot(gs[1, 0])
r = R[R.factor == "gene_weight"].copy()
r = pd.concat([pd.DataFrame([dict(change_to="UNIFORM", mean_change=0, low_95=0, high_95=0, share_cohorts_better=np.nan, cohorts=42)]), r])
order = ["CRISPR_OXIDATIVE", "CRISPR_LYSOSOMAL", "CRISPR_LYSO_OXIDATIVE", "CRISPR", "UNIFORM", "CONSTRAINT", "PRIOR"]
r = r.set_index("change_to").loc[order].reset_index()
rows = [dict(mean=x.mean_change, low=x.low_95, high=x.high_95) for x in r.itertuples()]
yv = dotpanel(ax, rows, [WEIGHT_LABEL[x] for x in r.change_to], "uniform weights")
for y, x in zip(yv, r.itertuples()):
    if np.isfinite(x.share_cohorts_better):
        ax.text(0.0135, y, f"{round(x.share_cohorts_better * x.cohorts):.0f}/{x.cohorts}", va="center", fontsize=6.5, color="#4A4A4A")
ax.set_xlim(-0.018, 0.018)
ax.set_title("Gene weight", loc="left")

panel_letter(ax, "c", dx=-0.95, dy=1.03)

# d: target maps and dilution
ax = fig.add_subplot(gs[1, 1])
r = R[R.factor == "target_map"].copy().sort_values("mean_change", ascending=False)
d_ = R[R.factor == "dilution"].copy()
rows, labels = [], []
for x in r.itertuples():
    rows.append(dict(mean=x.mean_change, low=x.low_95, high=x.high_95)); labels.append(MAP_LABEL[x.change_to])
rows.append(dict(mean=0, low=0, high=0)); labels.append("Consensus (reference)")
for x in d_.itertuples():
    rows.append(dict(mean=x.mean_change, low=x.low_95, high=x.high_95)); labels.append(f"Dilution {float(x.change_to):g} (vs 0)")
yv = dotpanel(ax, rows, labels, "reference")
ax.axhline(yv[-2] + 0.5, color="#BDBDBD", lw=0.5, ls=":")
ax.set_xlim(-0.032, 0.012)
ax.tick_params(axis="y", labelsize=6.5)
ax.set_title("Target map and dilution", loc="left")
panel_letter(ax, "d", dx=-1.05, dy=1.03)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=C_MB, marker="o", lw=1.2, ms=4, label="better than the reference (95% CI above 0)"),
                    Line2D([], [], color="#B03A2E", marker="o", lw=1.2, ms=4, label="worse than the reference (95% CI below 0)"),
                    Line2D([], [], color="#7A7A7A", marker="o", lw=1.2, ms=4, label="no significant difference"),
                    Line2D([], [], color="none", label="* AD and dementia cohorts only (n = 3)")],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=1.4)
save(fig, "fig3_design_rules")
