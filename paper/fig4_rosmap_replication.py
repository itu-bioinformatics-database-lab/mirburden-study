exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from scipy import stats
from matplotlib.lines import Line2D
# Methods: fig_rosmap_replication.png
# 1. A: median per-miRNA Spearman correlation between NanoString and sequencing levels in the 274 people measured on both (range over 11 normalizations); Spearman correlation of the out-of-fold AUCs of all 4,770 shared configurations between two cohorts; medians over all 861 cohort pairs.
# 2. B: out-of-fold AUC of every shared configuration in ROSMAP NanoString and ROSMAP sequencing; dashed lines, miRNA ridge in each cohort; star, the configuration fixed in advance from the NanoString cohort.
# 3. C, D: 20 independent random 10-fold partitions per cohort, the whole pipeline repeated in each; points, AUC minus miRNA ridge AUC in the same partition; bar, mean.
W = T("A1b_every_model_every_cohort_wide").set_index("dataset")
R1 = T("R1_ad_cohorts_every_fold_split")
T5 = T("T5_configuration_rankings_between_cohorts")
Q1 = T("Q1_sequencing_correction_candidates")
G = T("G1_every_configuration_every_cohort")
NS, SQ, DM = "AD-brain-ROSMAP_NS", "AD-brain-ROSMAP_SEQ_new", "serum-dementia-GSE120584"
P1 = "consensus_mtb_tarbase@1|RECON3D|CONSTRAINT|SUM"; P1M = "miRBurden: P1 (run-13 configuration)"; C_P1 = "#7D3C98"
def rc(a, b):
    x = T5[((T5.cohort_a == a) & (T5.cohort_b == b)) | ((T5.cohort_a == b) & (T5.cohort_b == a))]
    return float(x.spearman.iloc[0])
fig = plt.figure(figsize=(W2, 5.6))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 0.95], wspace=0.55, hspace=0.62,
                       left=0.26, right=0.985, top=0.92, bottom=0.10)
# ---------- A
ax = fig.add_subplot(gs[0, 0])
qa = Q1.nanostring_agreement
items = [("miRNA levels, NanoString vs\nsequencing (274 people on both)", qa.median(), qa.min(), qa.max(), C_MIR),
         ("NanoString vs sequencing", rc(NS, SQ), None, None, C_MB),
         ("NanoString vs dementia serum", rc(NS, DM), None, None, C_MB),
         ("Sequencing vs dementia serum", rc(SQ, DM), None, None, C_MB),
         ("Typical pair, same family", T5[T5.same_family].spearman.median(), None, None, C_GREY),
         ("Typical pair, different families", T5[~T5.same_family].spearman.median(), None, None, C_GREY)]
yv = np.arange(len(items))[::-1]
for y, (lab, v, lo, hi, col) in zip(yv, items):
    ax.barh(y, v, color=col, height=0.62)
    if lo is not None:
        ax.hlines(y, lo, hi, color="k", lw=0.8); ax.vlines([lo, hi], y - 0.12, y + 0.12, color="k", lw=0.8)
    ax.text(max(v, hi or 0) + 0.015, y, f"{v:.2f}", va="center", fontsize=7)
ax.set_yticks(yv); ax.set_yticklabels([i[0] for i in items], fontsize=7)
ax.text(0.74, yv[1] + 0.5, "below: agreement of configuration rankings", ha="right", va="center", fontsize=6.5, style="italic", color="#4A4A4A", bbox=dict(fc="white", ec="none", pad=0.5))
ax.text(0.74, yv[0] + 0.05, "agreement of miRNA levels", ha="right", va="center", fontsize=6.5, style="italic", color="#4A4A4A")
ax.set_xlim(0, 0.75); ax.set_xlabel("Spearman correlation between platforms or cohorts")
ax.axhline(yv[0] - 0.5, color="#BDBDBD", lw=0.5, ls=":")
ax.set_title("Pathway structure agrees where miRNA levels do not", loc="left", fontsize=8)
panel_letter(ax, "A", case="upper", dx=-0.95, dy=1.06)
# ---------- B
ax = fig.add_subplot(gs[0, 1])
a = G[G.dataset == NS].set_index("config").auc; b = G[G.dataset == SQ].set_index("config").auc
allc = None
for _d, _g in G.groupby("dataset"):
    _s = set(_g.config); allc = _s if allc is None else allc & _s
cc = [c for c in a.index.intersection(b.index) if c in allc]; a, b = a[cc], b[cc]  # the 4,770 configurations shared by all 42 cohorts
rN, rS = W.loc[NS, REF], W.loc[SQ, REF]
ax.scatter(a, b, s=2, color="#9DB7D5", alpha=0.35, lw=0, rasterized=True, zorder=1)
ax.axvline(rN, color=C_MIR, lw=0.8, ls="--", zorder=2); ax.axhline(rS, color=C_MIR, lw=0.8, ls="--", zorder=2)
ax.scatter([a[P1]], [b[P1]], marker="*", s=90, color=C_P1, edgecolor="white", lw=0.4, zorder=4)
ax.annotate("formula fixed on\nNanoString", (a[P1], b[P1]), xytext=(0.66, 0.79), fontsize=7, color=C_P1,
            arrowprops=dict(arrowstyle="-", color=C_P1, lw=0.6), ha="center", va="bottom")
both = float(((a > rN) & (b > rS)).mean())
rho = stats.spearmanr(a, b).correlation
ax.set_title(f"Configurations that work on one platform\nwork on the other (ρ = {rho:.2f})", loc="left", fontsize=8)
ax.text(rN + 0.003, ax.get_ylim()[0] if False else 0.53, "miRNA ridge", rotation=90, fontsize=7, color=C_MIR, va="bottom")
ax.set_xlabel("AUC in ROSMAP NanoString"); ax.set_ylabel("AUC in ROSMAP sequencing")
ax.set_xlim(0.5, 0.88); ax.set_ylim(0.5, 0.83)
panel_letter(ax, "B", case="upper", dx=-0.30, dy=1.06)
# ---------- C, D
r = R1.pivot_table(index=["dataset", "split"], columns="model", values="auc")
cohorts = [(NS, "ROSMAP\nNanoString", "where the formula\nwas chosen"), (SQ, "ROSMAP\nsequencing", "other people,\nother platform"), (DM, "Dementia\nserum", "other tissue,\nother platform")]
rng = np.random.default_rng(1)
for k, (m, col, ttl, letter) in enumerate([(P1M, C_P1, "A formula fixed on NanoString replicates\nin independent brain sequencing data", "C"),
                                           (ENS, C_MB, "miRBurden learned inside each cohort: better\nin NanoString, close to miRNA ridge elsewhere", "D")]):
    ax = fig.add_subplot(gs[1, k])
    for i, (d, lab, sub) in enumerate(cohorts):
        dd = (r.loc[d][m] - r.loc[d][REF]).values
        x = i + rng.uniform(-0.16, 0.16, len(dd))
        ax.scatter(x, dd, s=9, color=col, alpha=0.75, lw=0, zorder=3)
        ax.hlines(dd.mean(), i - 0.28, i + 0.28, color="k", lw=1.4, zorder=4)
        ax.text(i, 0.072, f"{int((dd > 0).sum())}/20\nhigher", ha="center", va="bottom", fontsize=7, color="#333333")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{c[1]}\n({c[2]})" if k == 0 else c[1] for c in cohorts], fontsize=7)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.13, 0.11)
    ax.set_ylabel("AUC minus miRNA ridge AUC\n(each point one partition)" if k == 0 else "")
    ax.set_title(ttl, loc="left", fontsize=8)
    panel_letter(ax, letter, case="upper", dx=-0.30 if k else -0.32, dy=1.12)
save(fig, "fig_rosmap_replication")
