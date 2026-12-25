exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from scipy import stats
# Methods:
# 1. Out-of-fold AUC on the folds shared by all models in 42 cohorts (Spearman rho on the AUC scale for three stage outcomes).
# 2. miRBurden ensemble: non-negative stacking of the 200 configurations with the lowest training leave-one-out error, fitted inside each training fold.
# 3. b, c: random-effects mean difference from miRNA ridge (Paule-Mandel, Hartung-Knapp 95 % interval), per-cohort influence-function standard errors;
#    serum cancers sharing controls counted as one cluster. Numbers: cohorts with a higher AUC.
# 4. d: per-cohort difference against the AUC of miRNA ridge; Spearman correlation over 42 cohorts.
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
fam = W["family"]
S = T("A2_models_side_by_side")
S["subset"] = S["subset"].fillna("all cohorts")

fig = plt.figure(figsize=(W2, 7.4))
gs = gridspec.GridSpec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 1.2], wspace=0.95, hspace=0.42, left=0.08, right=0.98, top=0.96, bottom=0.07)

# a
ax = fig.add_subplot(gs[0, 0])
for f_ in FAMILY_ORDER:
    m = fam == f_
    ax.scatter(W.loc[m, REF], W.loc[m, ENS], s=14, marker=FAMILY_MARK[f_], color=FAMILY_COLOR[f_], label=FAMILY_SHORT[f_], lw=0, alpha=0.9)
ax.plot([0.3, 1], [0.3, 1], color="k", lw=0.6)
ax.set_xlim(0.3, 0.95); ax.set_ylim(0.3, 0.95)
ax.set_xlabel("miRNA ridge AUC"); ax.set_ylabel("miRBurden ensemble AUC")
n_hi = int((W[ENS] > W[REF]).sum())
ax.text(0.04, 0.96, f"higher in {n_hi} of 42 cohorts", transform=ax.transAxes, va="top", fontsize=7)
ax.legend(frameon=False, loc="lower right", fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
ax.set_aspect("equal")
ax.set_title("miRBurden beats miRNA ridge in most cohorts", loc="left", fontsize=8)
LET = [(ax, "A", -0.32, 0)]

# b
ax = fig.add_subplot(gs[0, 1])
models = [(ENS, "miRBurden ensemble"), (PLUS, "miRBurden + miRNA ensemble"), (TOP, "miRBurden top-10 average"),
          (SEL, "miRBurden, selected formula"), ("miRBurden: P1 (run-13 configuration)", "One configuration fixed in advance"),
          (MENS, "Ensemble of miRNA models"), ("miRNAs: model selected in training", "miRNA model selected in training"),
          ("seed families", "Seed-family sums"), ("PCA of miRNAs", "Principal components"), ("miRNAs (lasso)", "Lasso on miRNAs"),
          ("miRNAs (abundance)", "Ridge on miRNA abundance")]
s = S[(S.subset == "all cohorts") & (S.reference == REF)].set_index("model")
yv = np.arange(len(models))[::-1]
for y, (m, lab) in zip(yv, models):
    r = s.loc[m]
    col = C_MB if m.startswith("miRBurden") or "P1" in m else C_MIR
    ax.hlines(y, r.low_95, r.high_95, color=col, lw=1.2)
    ax.scatter(r.mean_difference, y, color=col, s=18, zorder=3, marker="o" if col == C_MB else "s")
    ax.text(0.052, y, f"{int(r.cohorts_higher)}/42", va="center", fontsize=6.5, color="#4A4A4A")
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(yv); ax.set_yticklabels([m[1] for m in models])
ax.axhline(yv[4] - 0.5, color="#BDBDBD", lw=0.5, ls=":")
ax.set_xlim(-0.075, 0.06)
ax.set_xlabel("AUC difference from miRNA ridge\n(random-effects mean, 95% interval)")
ax.set_ylim(-0.6, yv[0] + 1.3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=C_MB, marker="o", ls="-", lw=1.2, ms=4, label="miRBurden"),
                   Line2D([], [], color=C_MIR, marker="s", ls="-", lw=1.2, ms=4, label="miRNA-level models")],
          loc="lower left", bbox_to_anchor=(-0.02, 0.995), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.8, borderaxespad=0.1)
ax.text(0.052, yv[0] + 0.75, "Cohorts\nhigher", fontsize=6.5, color="#4A4A4A", va="bottom")
ax.set_title("The stacked ensemble carries the gain;\nmiRNA-level alternatives do not", loc="left", fontsize=8, pad=16)
LET.append((ax, "B", -0.72, 0))

# c: by family (moved to bottom-left as d), d: gain vs baseline
ax = fig.add_subplot(gs[1, 0])
d = (W[ENS] - W[REF])
for f_ in FAMILY_ORDER:
    m = fam == f_
    ax.scatter(W.loc[m, REF], d[m], s=14, marker=FAMILY_MARK[f_], color=FAMILY_COLOR[f_], lw=0, alpha=0.9)
ax.axhline(0, color="k", lw=0.6)
ax.axvspan(0.3, 0.5, color="#EEEEEE", zorder=0)
ax.text(0.31, -0.065, "miRNA ridge\nbelow chance", fontsize=6.5, color="#4A4A4A", va="bottom")
rho, p = stats.spearmanr(W[REF], d)
ax.text(0.97, 0.96, f"Spearman ρ = {rho:.2f}, P = {p:.0e}".replace("e-0", "×10$^{-") + "}$", transform=ax.transAxes, ha="right", va="top", fontsize=7)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=FAMILY_COLOR[f_], marker=FAMILY_MARK[f_], ls="", ms=4, label=FAMILY_SHORT[f_]) for f_ in FAMILY_ORDER],
          loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
ax.set_xlim(0.3, 0.95)
ax.set_xlabel("miRNA ridge AUC"); ax.set_ylabel("Gain of miRBurden\nensemble (AUC)")
ax.set_title("Largest gains where miRNA models fail", loc="left", fontsize=8)
LET.append((ax, "C", -0.32, 1))
# d: machine-learning classifiers on miRNAs
LT = pd.read_csv(os.path.join(SOUT, "learners_vs_mirburden.tsv"), sep="\t").sort_values("auc")
ax = fig.add_subplot(gs[1, 1])
yv = np.arange(len(LT))
for y, r in zip(yv, LT.itertuples()):
    col = "#1F1F1F" if r.learner == "AutoML" else C_MIR
    ax.hlines(y, r.lo, r.hi, color=col, lw=1.1)
    ax.scatter(r.diff, y, color=col, s=14, zorder=3, marker="s")
    ax.text(0.112, y, f"{r.higher}/{r.k}", va="center", fontsize=6.5, color="#4A4A4A")
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(yv)
ax.set_yticklabels([("AutoML (best of the 15)" if r.learner == "AutoML" else r.label) + f" ({r.auc:.3f})" for r in LT.itertuples()], fontsize=6.5)
ax.set_xlim(-0.01, 0.125)
ax.set_ylim(-0.7, len(LT) + 0.6)
ax.text(0.112, len(LT) - 0.2, "Cohorts\nhigher", fontsize=6.5, color="#4A4A4A", va="bottom")
ax.set_xlabel("AUC of miRBurden minus AUC of classifier\n(mean over cohorts, paired 95% interval)")
ax.set_title("miRBurden outperforms machine-learning\nclassifiers trained on miRNAs", loc="left", fontsize=8)
LET.append((ax, "D", -0.72, 1))
align_panel_letters(fig, LET)
save(fig, "fig4_performance")
