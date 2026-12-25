exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
# Methods:
# 1. Alternative target maps: 100-1,000 degree-preserving rewired maps per configuration (curveball algorithm; every miRNA keeps its number of targets and every gene its number of targeting miRNAs) and seed-family-permuted maps.
# 2. a: out-of-fold AUC of pathway scores built on the real map minus the mean over alternative maps, per cohort, averaged over the 41 cohorts not used to choose any configuration; 95% interval from the permutation analysis.
# 3. b: per pathway, the association of the pathway score with the outcome (adjusted for clinical covariates) was combined over the cohorts of a group; associated = FDR < 5%;
#    specific to the real map = the association is stronger than on the rewired maps (FDR < 5% against the rewired-map distribution).
R16 = RUN16
B2 = pd.read_csv(R16 + "B2_global_tests_full_cohorts.tsv", sep="\t")
I2 = pd.read_csv(R16 + "I2_pathway_summary.tsv", sep="\t")
CFG = {"P1": "Consensus, Recon3D, LOEUF, SUM", "P2": "TargetScan, Recon3D, LOEUF, SUM", "P3": "Consensus, KEGG, uniform, SUM",
       "P4": "Consensus, KEGG, uniform, ZSUM", "P5": "Consensus, GO BP, uniform, SUM", "P6": "TarBase, KEGG, prior, SUM", "P7": "miRTarBase strong, KEGG, uniform, SUM"}
fig = plt.figure(figsize=(W2, 3.5))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.15], wspace=0.95, left=0.24, right=0.98, top=0.88, bottom=0.17)
ax = fig.add_subplot(gs[0, 0])
b = B2[(B2.scope == "confirmatory") & (B2.features == "pathways")]
yv = np.arange(len(CFG))[::-1]
for y, cid in zip(yv, CFG):
    for off, alt, col, mk in ((0.17, "rewired", "#3C3C3C", "o"), (-0.17, "family", "#9A9A9A", "s")):
        r = b[(b.config == cid) & (b.alternative == alt)].iloc[0]
        ax.hlines(y + off, r.mean_difference_low, r.mean_difference_high, color=col, lw=1.1)
        ax.scatter(r.mean_difference_auc, y + off, color=col, s=13, marker=mk, zorder=3,
                   label={"rewired": "vs degree-preserving rewired maps", "family": "vs seed-family-permuted maps"}[alt] if cid == "P1" else None)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(yv); ax.set_yticklabels([CFG[c] for c in CFG], fontsize=7)
ax.set_xlim(-0.022, 0.022)
ax.set_xlabel("AUC of real target map minus\nAUC of alternative maps (41 cohorts)")
ax.set_ylim(-0.7, len(CFG) - 0.1)
ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.9, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.9)
panel_letter(ax, "a", dx=-1.25, dy=1.09)
ax = fig.add_subplot(gs[0, 1])
G_ = [("AD brain (ROSMAP)", "AD vs NCI, ROSMAP (2 cohorts)"), ("last MMSE, brain (ROSMAP)", "Last MMSE, ROSMAP (2)"), ("late stage (TCGA)", "Late stage, TCGA (22)"), ("tumour vs normal (TCGA)", "Tumour vs normal, TCGA (12)")]
C_ = [("P1", "Recon3D"), ("P3", "KEGG"), ("P5", "GO BP")]
rows = []
for g, gl in G_:
    for cid, cl in C_:
        r = I2[(I2.group == g) & (I2.config == cid) & (I2.score == "pathways")].iloc[0]
        rows.append((f"{gl}: {cl}", r.associated_fdr05, r.associated_and_map_specific, r.pathways))
rows = rows[::-1]
yv = np.arange(len(rows))
ax.barh(yv, [r[1] for r in rows], color="#BDBDBD", height=0.7, label="associated with the outcome (FDR < 5%)")
ax.barh(yv, [max(r[2], 0) for r in rows], color=C_MB, height=0.7, label="associated and specific to the real map")
for y, r in zip(yv, rows):
    ax.text(max(r[1], 1) * 1.15, y, f"{int(r[2])} of {int(r[1])}", va="center", fontsize=7, color="#1F1F1F")
ax.set_xscale("log"); ax.set_xlim(1, 30000)
ax.set_yticks(yv); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
ax.set_xlabel("Pathways (log scale)")
ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, handlelength=1.0)
panel_letter(ax, "b", dx=-0.95, dy=1.09)
save(fig, "fig5_target_specificity")
