exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from scipy import stats
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
fam = W["family"]
fam_order = ["AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]
S2_ = T("A2_models_side_by_side"); S2_["subset"] = S2_["subset"].fillna("all cohorts")
SELC, REFC, CLIN = "miRBurden (selected) + clinical", "miRNAs (log) + clinical", "clinical"
S2a = S2_[S2_.subset == "all cohorts"]
pairs = [(SELC, CLIN), (REFC, CLIN), (SELC, REF), (REFC, REF), (SELC, REFC), (SEL, REF), (ENS, REF)]
rows = []
for m, r in pairs:
    x = S2a[(S2a.model == m) & (S2a.reference == r)]
    if len(x): x = x.iloc[0]; rows.append(dict(model=m, ref=r, d=x.mean_difference, lo=x.low_95, hi=x.high_95, **{c: x[c] for c in x.index if "higher" in c or c == "cohorts"}))
FR = pd.DataFrame(rows); print(FR.round(4).to_string())
print(S2a.columns.tolist())
print(W[[CLIN, SELC, REFC]].describe().round(3))
# ---- layout variables of the first drawing
# Methods: sfig8_clinical.pdf
# 1. Out-of-fold AUC of the clinical covariates alone (age and, where recorded, sex, post-mortem interval or stage), of the miRBurden selected formula combined with them, and of miRNA ridge combined with them; covariates entered one ridge model as a separate block; same person-grouped 10-fold partitions.
# 2. A: per cohort, the three AUCs; the line joins clinical only and miRBurden + clinical; cohorts ordered by family and by miRBurden + clinical AUC.
# 3. B: random-effects mean differences over the 42 cohorts (Paule-Mandel heterogeneity, Hartung-Knapp 95% intervals; serum cancers clustered); numbers, cohorts in which the first model was higher.
# 4. C: per-cohort gain of miRBurden + clinical over clinical only against the AUC of clinical only.
fig = plt.figure(figsize=(W2, 6.6))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[0.8, 1.0], wspace=0.75, hspace=0.55,
                       left=0.17, right=0.97, top=0.95, bottom=0.08)
axA = fig.add_subplot(gs[:, 0])
order = []
for f in fam_order:
    ids = W.index[fam == f]
    order += list(W.loc[ids, SELC].sort_values(ascending=False).index)
yy = np.arange(len(order))[::-1]
gap = 0; ypos = {}
cur = None; yv = 0
for c in order:
    if fam[c] != cur and cur is not None: yv += 0.8
    cur = fam[c]; ypos[c] = yv; yv += 1
ymax = yv
for c in order:
    y0 = ymax - ypos[c]
    axA.hlines(y0, W.loc[c, CLIN], W.loc[c, SELC], color="#BFD3E8", lw=1.2, zorder=1)
    axA.scatter(W.loc[c, CLIN], y0, color=C_GREY, s=12, marker="o", zorder=2)
    axA.scatter(W.loc[c, REFC], y0, color=C_MIR, s=13, marker="^", zorder=3)
    axA.scatter(W.loc[c, SELC], y0, color=C_MB, s=14, marker="D", zorder=4)
axA.set_yticks([ymax - ypos[c] for c in order]); axA.set_yticklabels([short_name(c) for c in order], fontsize=6.5)
for t, c in zip(axA.get_yticklabels(), order): t.set_color(FAMILY_COLOR[fam[c]])
axA.axvline(0.5, color="k", lw=0.5, ls=":")
axA.set_xlim(0.2, 0.95); axA.set_ylim(0.3, ymax + 0.7)
axA.set_xlabel("Out-of-fold AUC")
from matplotlib.lines import Line2D
hd = [Line2D([], [], color=C_MB, marker="D", ls="", ms=4, label="miRBurden selected formula + clinical"),
      Line2D([], [], color=C_MIR, marker="^", ls="", ms=4, label="miRNA ridge + clinical"),
      Line2D([], [], color=C_GREY, marker="o", ls="", ms=4, label="Clinical only")]
axA.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=1, frameon=False, fontsize=7, handletextpad=0.2)
panel_letter(axA, "A", case="upper", dx=-0.55, dy=1.0)
# B forest
axB = fig.add_subplot(gs[0, 1])
lab = {(SELC, CLIN): "miRBurden formula + clinical\nvs clinical only", (REFC, CLIN): "miRNA ridge + clinical\nvs clinical only",
       (SELC, REF): "miRBurden formula + clinical\nvs miRNA ridge", (REFC, REF): "miRNA ridge + clinical\nvs miRNA ridge",
       (SELC, REFC): "miRBurden formula + clinical\nvs miRNA ridge + clinical"}
FB = FR.iloc[:5]
for i, r in enumerate(FB.itertuples()):
    yb = len(FB) - 1 - i
    col = C_MB if r.model == SELC else C_MIR
    sig = r.lo > 0 or r.hi < 0
    axB.hlines(yb, r.lo, r.hi, color=col, lw=1.1)
    axB.scatter(r.d, yb, color=col if sig else "white", edgecolor=col, marker="D" if r.model == SELC else "^", s=24, zorder=3, lw=1)
    axB.text(0.215, yb, f"{r.d:+.3f}  {r.cohorts_higher}/{r.cohorts}", va="center", fontsize=7, color="#333333")
axB.axvline(0, color="k", lw=0.6)
axB.set_yticks(range(len(FB))[::-1]); axB.set_yticklabels([lab[(r.model, r.ref)] for r in FB.itertuples()], fontsize=6.5)
axB.set_xlim(-0.03, 0.21); axB.set_ylim(-0.6, len(FB) - 0.4)
axB.set_xlabel("AUC difference (random effects, 95% CI)")
axB.text(0.215, len(FB) - 0.45, "mean  higher", fontsize=7, color="#333333", va="bottom")
axB.set_title("Pathway scores add to clinical covariates", fontsize=8, loc="left")
panel_letter(axB, "B", case="upper", dx=-0.95, dy=1.04)
# C gain vs clinical AUC
axC = fig.add_subplot(gs[1, 1])
g = W[SELC] - W[CLIN]
for f in fam_order:
    ids = W.index[fam == f]
    axC.scatter(W.loc[ids, CLIN], g[ids], s=18, marker=FAMILY_MARK[f], color=FAMILY_COLOR[f], edgecolor="white", lw=0.3, label=FAMILY_SHORT[f], zorder=3)
axC.axhline(0, color="k", lw=0.6)
axC.set_xlabel("AUC of clinical covariates alone"); axC.set_ylabel("Gain of miRBurden formula + clinical\nover clinical only (AUC)")
rho = stats.spearmanr(W[CLIN], g)
axC.legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.2)
axC.set_title(f"Largest gains where covariates are weak", fontsize=8, loc="left")
axC.text(0.02, 0.04, f"higher in {int((g>0).sum())} of 42 cohorts\nSpearman ρ = {rho.correlation:.2f}", transform=axC.transAxes, fontsize=7)
axC.margins(0.06)
panel_letter(axC, "C", case="upper", dx=-0.42, dy=1.04)
print("rho", rho)
plt.close(fig)        # first layout; the final drawing follows
plt.close('all')
fig = plt.figure(figsize=(W2, 7.0))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[0.8, 1.0], wspace=0.95, hspace=0.5,
                       left=0.19, right=0.985, top=0.91, bottom=0.07)
# Methods: sfig8_clinical.pdf
# 1. Out-of-fold AUC of the clinical covariates alone (age and, where recorded, sex, post-mortem interval or stage), of the miRBurden selected formula combined with them, and of miRNA ridge combined with them; covariates entered one ridge model as a separate block; same person-grouped 10-fold partitions.
# 2. A: per cohort, the three AUCs; the line joins clinical only and miRBurden + clinical; cohorts ordered by family and by miRBurden + clinical AUC.
# 3. B: random-effects mean differences over the 42 cohorts (Paule-Mandel heterogeneity, Hartung-Knapp 95% intervals; serum cancers clustered); numbers, cohorts in which the first model was higher.
# 4. C: per-cohort gain of miRBurden + clinical over clinical only against the AUC of clinical only; Spearman correlation.
axA = fig.add_subplot(gs[:, 0])
for c in order:
    y0 = ymax - ypos[c]
    axA.hlines(y0, W.loc[c, CLIN], W.loc[c, SELC], color="#BFD3E8", lw=1.2, zorder=1)
    axA.scatter(W.loc[c, CLIN], y0, color=C_GREY, s=12, marker="o", zorder=2)
    axA.scatter(W.loc[c, REFC], y0, color=C_MIR, s=13, marker="^", zorder=3)
    axA.scatter(W.loc[c, SELC], y0, color=C_MB, s=14, marker="D", zorder=4)
axA.set_yticks([ymax - ypos[c] for c in order]); axA.set_yticklabels([short_name(c) for c in order], fontsize=7)
for t, c in zip(axA.get_yticklabels(), order): t.set_color(FAMILY_COLOR[fam[c]])
axA.axvline(0.5, color="k", lw=0.5, ls=":")
axA.set_xlim(0.2, 0.95); axA.set_ylim(0.3, ymax + 0.7)
axA.set_xlabel("Out-of-fold AUC")
fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=3, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.2)
panel_letter(axA, "A", case="upper", dx=-0.62, dy=1.01)
axB = fig.add_subplot(gs[0, 1])
for i, r in enumerate(FB.itertuples()):
    yb = len(FB) - 1 - i
    col = C_MB if r.model == SELC else C_MIR
    sig = r.lo > 0 or r.hi < 0
    axB.hlines(yb, r.lo, r.hi, color=col, lw=1.1)
    axB.scatter(r.d, yb, color=col if sig else "white", edgecolor=col, marker="D" if r.model == SELC else "^", s=24, zorder=3, lw=1)
    axB.text(0.205, yb, f"{r.d:+.3f}".replace("-", "−") + f"  {r.cohorts_higher}/{r.cohorts}", va="center", fontsize=7, color="#333333")
axB.axvline(0, color="k", lw=0.6)
axB.set_yticks(range(len(FB))[::-1]); axB.set_yticklabels([lab[(r.model, r.ref)] for r in FB.itertuples()], fontsize=7)
axB.set_xlim(-0.03, 0.30); axB.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
axB.set_ylim(-0.6, len(FB) - 0.2)
axB.set_xlabel("AUC difference (random effects, 95% CI)")
axB.text(0.205, len(FB) - 0.55, "mean   higher", fontsize=7, color="#333333", va="center")
axB.set_title("Pathway scores add to clinical covariates", fontsize=8, loc="left", pad=8)
panel_letter(axB, "B", case="upper", dx=-1.05, dy=1.06)
axC = fig.add_subplot(gs[1, 1])
for f in fam_order:
    ids = W.index[fam == f]
    axC.scatter(W.loc[ids, CLIN], g[ids], s=18, marker=FAMILY_MARK[f], color=FAMILY_COLOR[f], edgecolor="white", lw=0.3, label=FAMILY_SHORT[f], zorder=3)
axC.axhline(0, color="k", lw=0.6)
axC.set_xlabel("AUC of clinical covariates alone"); axC.set_ylabel("Gain of miRBurden formula + clinical\nover clinical only (AUC)")
axC.legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.2)
axC.set_title(f"Largest gains where covariates are weak\n(Spearman ρ = −{abs(rho.correlation):.2f}, P = {rho.pvalue:.3f})", fontsize=8, loc="left")
axC.margins(0.06)
panel_letter(axC, "C", case="upper", dx=-0.42, dy=1.10)
save(fig, "sfig8_clinical", out=SOUT)
