exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from scipy import stats
# Methods: sfig7_learners.png
# 1. Out-of-fold AUC of 15 classifiers trained on log miRNA levels, and of AutoML (the classifier with the best inner cross-validation score chosen inside each training fold), on the folds shared by all models.
# 2. Per cohort, the AUC of the miRBurden ensemble minus that of each classifier; points: mean over cohorts; lines: paired t 95% intervals over cohorts.
# 3. Numbers: cohorts in which the miRBurden ensemble had the higher AUC; P: two-sided Wilcoxon signed-rank test.
# Methods: sfig8_ad_repeats.png
# 1. AD and dementia cohorts re-analysed over 20 independent random 10-fold partitions.
# 2. Each model's AUC minus that of miRNA ridge in the same partition; points: mean over partitions; lines: 95% intervals over partitions.
# 3. The configuration fixed in advance was chosen in an earlier analysis of ROSMAP NanoString data only.
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
L1 = T("L1_every_learner_every_representation_every_cohort")
R2 = T("R2_ad_cohorts_over_fold_splits")
LN = {"SoftVoting": "Soft voting of classifiers", "XGBoost": "XGBoost", "LR_L2": "Logistic regression, L2", "RF": "Random forest",
      "ExtraTrees": "Extremely randomized trees", "MLP": "Multilayer perceptron", "ElasticNet": "Elastic net logistic regression",
      "LR_L1": "Logistic regression, L1", "HistGB": "Histogram gradient boosting", "LDA_shrink": "Shrinkage LDA", "Stacking": "Stacked classifiers",
      "NaiveBayes": "Gaussian naive Bayes", "SVM_RBF": "SVM, RBF kernel", "kNN": "k-nearest neighbours", "SVM_linear": "SVM, linear kernel"}
Lm = L1[L1.representation == "miRNAs"].pivot_table(index="dataset", columns="learner", values="auc_scale")
Lm["AutoML"] = W["AutoML: miRNAs"]
rows = []
for lr in Lm.columns:
    d = (W[ENS] - Lm[lr]).dropna(); k = len(d); m = d.mean(); q = stats.t.ppf(.975, k - 1) * d.std(ddof=1) / np.sqrt(k)
    rows.append(dict(learner=lr, label="AutoML: best classifier chosen in training" if lr == "AutoML" else LN[lr], k=k, auc=Lm[lr].mean(),
                     diff=m, lo=m - q, hi=m + q, higher=int((d > 0).sum()), p=stats.wilcoxon(d).pvalue))
LT = pd.DataFrame(rows).sort_values("auc")
LT.to_csv(os.path.join(SOUT, "learners_vs_mirburden.tsv"), sep="\t", index=False)
fig, ax = plt.subplots(figsize=(W2 * 0.82, 3.6))
yv = np.arange(len(LT))
for y, r in zip(yv, LT.itertuples()):
    col = "#1F1F1F" if r.learner == "AutoML" else C_MIR
    ax.hlines(y, r.lo, r.hi, color=col, lw=1.1)
    ax.scatter(r.diff, y, color=col, s=16, zorder=3, marker="s")
    ptxt = "P < 0.001" if r.p < 0.001 else f"P = {r.p:.3f}"
    ax.text(0.118, y, f"{r.higher}/{r.k}   {ptxt}", va="center", fontsize=6.5, color="#4A4A4A")
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(yv)
ax.set_yticklabels([f"{r.label} ({r.auc:.3f})" for r in LT.itertuples()], fontsize=6.5)
ax.set_xlim(-0.01, 0.17)
ax.set_ylim(-0.7, len(LT) + 0.3)
ax.text(0.118, len(LT) - 0.35, "miRBurden higher   Wilcoxon", fontsize=6.5, color="#4A4A4A", va="bottom")
ax.set_xlabel("AUC of miRBurden ensemble minus AUC of the classifier on miRNAs\n(mean over 42 cohorts, paired 95% interval)")
save(fig, "sfig7_learners", out=SOUT)

# AD repeated partitions
models = [(ENS, "miRBurden ensemble"), (TOP, "miRBurden top-10 average"), (SEL, "miRBurden, selected formula"),
          ("miRBurden: P1 (run-13 configuration)", "One configuration fixed in advance\n(chosen on ROSMAP NanoString)"),
          (MENS, "Ensemble of miRNA models"), ("miRNAs: model selected in training", "miRNA model selected in training")]
cohorts = [("AD-brain-ROSMAP_NS", "ROSMAP NanoString\n(n = 458)"), ("AD-brain-ROSMAP_SEQ_new", "ROSMAP sequencing\n(n = 277, other people)"),
           ("serum-dementia-GSE120584", "Dementia serum\n(n = 1,309)")]
R = R2[R2.reference == REF]
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.12))
yv = np.arange(len(models))[::-1]
for ax, (cid, ttl) in zip(axs, cohorts):
    for y, (m, lab) in zip(yv, models):
        r = R[(R.dataset == cid) & (R.model == m)]
        if not len(r):
            continue
        r = r.iloc[0]
        col = C_MB if m.startswith("miRBurden") else C_MIR
        if "P1" in m:
            col = "#7D3C98"
        ax.hlines(y, r.low_95, r.high_95, color=col, lw=1.2)
        ax.scatter(r.mean_difference, y, color=col, s=16, zorder=3, marker="o" if col != C_MIR else "s")
        ax.text(0.052, y, f"{round(r.share_splits_higher * r.splits):.0f}/{int(r.splits)}", va="center", fontsize=6.5, color="#4A4A4A")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlim(-0.12, 0.065)
    ax.set_title(ttl, loc="left", fontsize=7)
    ax.set_xlabel("AUC difference from miRNA ridge")
    ax.set_ylim(-0.6, len(models) + 0.5)
axs[0].set_yticks(yv); axs[0].set_yticklabels([m[1] for m in models], fontsize=6.5)
for ax, L_ in zip(axs, "abc"):
    panel_letter(ax, L_, dx=-0.08 if L_ != "a" else -0.92, dy=1.18)
from matplotlib.lines import Line2D
fig.subplots_adjust(bottom=0.30)
fig.legend(handles=[Line2D([], [], color=C_MB, marker="o", lw=1.2, ms=4, label="miRBurden, learned in each training fold"),
                    Line2D([], [], color="#7D3C98", marker="o", lw=1.2, ms=4, label="miRBurden configuration fixed in advance"),
                    Line2D([], [], color=C_MIR, marker="s", lw=1.2, ms=4, label="miRNA-level models")],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=1.6)
for ax in axs:
    ax.text(0.052, len(models) - 0.05, "Higher", fontsize=6.5, color="#4A4A4A", va="center")
save(fig, "sfig9_ad_partitions", out=SOUT)
