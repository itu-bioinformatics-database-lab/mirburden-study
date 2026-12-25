exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from scipy import stats
L1 = T("L1_every_learner_every_representation_every_cohort")
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
LN = {"SoftVoting": "Soft voting", "XGBoost": "XGBoost", "LR_L2": "Logistic regression, L2", "RF": "Random forest",
      "ExtraTrees": "Extremely randomized trees", "MLP": "Multilayer perceptron", "ElasticNet": "Elastic net",
      "LR_L1": "Logistic regression, L1", "HistGB": "Histogram gradient boosting", "LDA_shrink": "Shrinkage LDA", "Stacking": "Stacked classifiers",
      "NaiveBayes": "Gaussian naive Bayes", "SVM_RBF": "SVM, RBF kernel", "kNN": "k-nearest neighbours", "SVM_linear": "SVM, linear kernel"}
Lm = L1[L1.representation == "miRNAs"].pivot_table(index="dataset", columns="learner", values="auc_scale")
M = Lm.rename(columns=LN).copy()
M["AutoML (best classifier chosen in training)"] = W["AutoML: miRNAs"]
M["miRNA ridge"] = W[REF]
M["miRBurden ensemble"] = W[ENS]
M = M.loc[W.index]
fam = W["family"]
# ---- A: average ranks over cohorts with every model (Friedman, Nemenyi critical difference)
CC = M.dropna()
R = CC.rank(axis=1, ascending=False)
avg = R.mean().sort_values()
N, k = CC.shape
fr = stats.friedmanchisquare(*[CC[c] for c in CC.columns])
qa = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
CD = qa * np.sqrt(k * (k + 1) / (6 * N))
print("complete cohorts", N, "models", k, "Friedman chi2 %.1f P=%.2g" % (fr.statistic, fr.pvalue), "CD %.2f" % CD)
print(avg.round(2).to_string())
# ---- B: per-cohort difference miRBurden minus each model
comp = [c for c in M.columns if c != "miRBurden ensemble"]
D = M[comp].rsub(M["miRBurden ensemble"], axis=0)
wins = (D > 0).sum(); cnt = D.notna().sum()
order_rows = list(D.mean().sort_values().index)  # smallest mean gain first (strongest competitor on top)
print(pd.DataFrame({"mean_gain": D.mean().round(3), "wins": wins, "n": cnt}).loc[order_rows].to_string())
# cohort order: family, then gain over AutoML
fam_order = ["AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]
cols = []
for f in fam_order:
    ids = D.index[fam == f]
    cols += list(D.loc[ids].mean(axis=1).sort_values(ascending=False).index)
au = W["AutoML: miRNAs"]; ens = W[ENS]
print("AutoML wins", int((ens > au).sum()), "max gain", round((ens - au).max(), 3))
cmap = LinearSegmentedColormap.from_list("mbdiv", [C_MIR, "#F6E3D3", "#FFFFFF", "#D5E4F2", C_MB])
Z = D.loc[cols, order_rows].T.values
lo_, hi_ = 0.33, 0.93
nw = int((ens > au).sum())
shortlab = {"AD brain (ROSMAP)": "AD", "dementia serum (GSE120584)": "D", "cancer serum (GSE211692)": "Cancer serum", "cancer tissue (TCGA)": "Cancer tissue"}
names = list(avg.index); y = np.arange(len(names))[::-1]
best = avg.iloc[0]
from matplotlib.patches import Rectangle
fig = plt.figure(figsize=(W2, 7.9))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.35, 1.0], hspace=0.42, wspace=0.42,
                       left=0.30, right=0.92, top=0.97, bottom=0.17)
# Methods: sfig7_ml_classifiers.pdf
# 1. Out-of-fold AUC (Spearman rho on the AUC scale for ordinal stage) of the miRBurden ensemble, miRNA ridge, 15 machine-learning classifiers trained on log miRNA levels and AutoML, all on the same person-grouped 10-fold partitions of the 42 cohorts.
# 2. A: models ranked within each of the 39 cohorts in which all 18 models were fitted (1 = highest AUC), ranks averaged; Friedman test over cohorts; Nemenyi critical difference at alpha = 0.05.
# 3. B: per cohort, AUC of the miRBurden ensemble minus that of each model; colour clipped at +/-0.15; numbers at right, cohorts in which miRBurden was higher.
# 4. C: per-cohort AUC of the miRBurden ensemble against AutoML, coloured by disease family.
axA = fig.add_subplot(gs[0, 0])
axA.axvspan(best, best + CD, color="#DCE8F4", lw=0, zorder=0)
for yy, nm in zip(y, names):
    col = C_MB if nm == "miRBurden ensemble" else ("#1F1F1F" if nm.startswith("AutoML") else (C_MIR if nm == "miRNA ridge" else C_GREY))
    mk = "D" if nm == "miRBurden ensemble" else ("s" if nm.startswith("AutoML") else ("^" if nm == "miRNA ridge" else "o"))
    axA.hlines(yy, 1, avg[nm], color="#D9D9D9", lw=0.6, zorder=1)
    axA.scatter(avg[nm], yy, color=col, marker=mk, s=28 if col != C_GREY else 16, zorder=3)
    axA.text(avg[nm] + 0.45, yy, f"{avg[nm]:.1f}", va="center", fontsize=7, color="#333333")
axA.set_yticks(y); axA.set_yticklabels(names)
for t in axA.get_yticklabels():
    if t.get_text() == "miRBurden ensemble": t.set_fontweight("bold"); t.set_color(C_MB)
axA.set_xlim(1, 15.5); axA.set_ylim(-0.7, len(names) - 0.3)
axA.set_xlabel("Average rank over 39 cohorts (1 = highest AUC)")
axA.text(best + CD / 2, 1.2, f"not significantly\ndifferent from\nmiRBurden\n(Nemenyi, CD = {CD:.1f})", ha="center", va="center", fontsize=7, color=C_MB)
axA.set_title("miRBurden has the best average rank (Friedman P = 8×10$^{-18}$)", fontsize=8, loc="left")
panel_letter(axA, "A", case="upper", dx=-0.95)
axC = fig.add_subplot(gs[0, 1])
for f in fam_order:
    ids = W.index[fam == f]
    axC.scatter(au[ids], ens[ids], s=18, marker=FAMILY_MARK[f], color=FAMILY_COLOR[f], edgecolor="white", lw=0.3, label=FAMILY_SHORT[f], zorder=3)
axC.plot([lo_, hi_], [lo_, hi_], color="k", lw=0.6, ls="--", zorder=1)
axC.set_xlim(lo_, hi_); axC.set_ylim(lo_, hi_); axC.set_aspect("equal")
axC.set_xlabel("AUC of AutoML on miRNAs"); axC.set_ylabel("AUC of miRBurden ensemble")
axC.text(0.35, 0.91, f"miRBurden higher\nin {nw} of 42 cohorts\nmean +0.025\nWilcoxon P = 3×10$^{{-4}}$", fontsize=7, va="top")
axC.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.1)
axC.set_title("Against AutoML, cohort by cohort", fontsize=8, loc="left")
panel_letter(axC, "C", case="upper", dx=-0.32)
axB = fig.add_subplot(gs[1, :])
im = axB.imshow(np.clip(Z, -0.15, 0.15), aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -0.15, 0.15), interpolation="nearest")
for (i, j) in zip(*np.where(np.isnan(Z))):
    axB.text(j, i, "–", ha="center", va="center", fontsize=7, color="#777777")
pos = 0
for f in fam_order:
    nf = int((fam == f).sum())
    axB.add_patch(Rectangle((pos - 0.5, -1.45), nf, 0.7, color=FAMILY_COLOR[f], clip_on=False, lw=0))
    axB.text(pos + nf / 2 - 0.5, -1.6, shortlab[f], ha="center", va="bottom", fontsize=7, color=FAMILY_COLOR[f], fontweight="bold")
    if pos > 0: axB.axvline(pos - 0.5, color="k", lw=0.8)
    pos += nf
axB.text(len(cols) - 0.2, -1.6, " miRBurden\n higher", va="bottom", fontsize=7, color="#333333")
axB.set_ylim(len(order_rows) - 0.5, -0.5)
axB.set_yticks(range(len(order_rows))); axB.set_yticklabels(order_rows)
axB.set_xticks(range(len(cols))); axB.set_xticklabels([short_name(c) for c in cols], rotation=90, fontsize=7)
for i, r in enumerate(order_rows):
    axB.text(len(cols) - 0.2, i, f" {wins[r]}/{cnt[r]}", va="center", fontsize=7, color="#333333")
axB.tick_params(length=0)
for s in axB.spines.values(): s.set_visible(False)
cax = fig.add_axes([0.30, 0.022, 0.32, 0.011])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.4)
cb.set_label("AUC of miRBurden ensemble minus AUC of the model (blue: miRBurden higher)", fontsize=7)
panel_letter(axB, "B", case="upper", dx=-0.40, dy=1.07)
save(fig, "sfig7_ml_classifiers", out=SOUT)
