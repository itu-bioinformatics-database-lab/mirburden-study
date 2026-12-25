exec(open(os.path.join(os.environ["MIRB_PAPER_CODE"], "style.py")).read())
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
# Methods:
# 1. Schematic of the method; panel d counts cohorts and people of the 42 cohorts analysed.
rng = np.random.default_rng(7)
fig = plt.figure(figsize=(W2, 4.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 65); ax.axis("off")
BLUE, GREY, ORANGE = C_MB, "#6B6B6B", C_MIR


def heat(x, y, w, h, nr, nc, cmap, density=1.0, vals=None):
    cw, ch = w / nc, h / nr
    for i in range(nr):
        for j in range(nc):
            v = rng.random() if vals is None else vals[i, j]
            if rng.random() > density:
                continue
            ax.add_patch(Rectangle((x + j * cw, y + h - (i + 1) * ch), cw, ch, facecolor=plt.get_cmap(cmap)(0.15 + 0.75 * v), lw=0))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.6, edgecolor="#333333"))


def label(x, y, s, **k):
    k.setdefault("fontsize", 7); k.setdefault("ha", "center"); k.setdefault("va", "center")
    ax.text(x, y, s, **k)


def box(x, y, w, h, s, fc="#F4F6F8", ec="#9AA5B1", fs=6.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, col="#555555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=col))


# ---------------- a: score
ax.text(1, 63.5, "A", fontsize=9, fontweight="bold", va="top")
ax.text(4, 63.5, "A person-level miRNA pathway burden score", fontsize=7.5, va="top")
y0, H = 40, 14
heat(4, y0, 8, H, 9, 6, "Oranges"); label(8, y0 - 2.2, "X\npeople × miRNAs", fontsize=6.5, va="top")
label(14, y0 + H / 2, "×", fontsize=10)
heat(16, y0, 12, H, 6, 12, "Greys", density=0.25, vals=np.ones((6, 12)) * 0.8); label(22, y0 - 2.2, "T\nmiRNA targets", fontsize=6.5, va="top")
label(30, y0 + H / 2, "×", fontsize=10)
heat(32, y0 + H - 2.2, 12, 2.2, 1, 12, "Purples"); label(38, y0 + H - 4.5, "diag(w)\ngene weights", fontsize=6.5, va="top")
label(46, y0 + H / 2, "×", fontsize=10)
heat(48, y0, 7, H, 12, 5, "Greys", density=0.3, vals=np.ones((12, 5)) * 0.8); label(51.5, y0 - 2.2, "G\ngenes × pathways", fontsize=6.5, va="top")
label(57.5, y0 + H / 2, "=", fontsize=10)
heat(60, y0, 6, H, 9, 5, "Blues"); label(63, y0 - 2.2, "S\npeople × pathways", fontsize=6.5, va="top")
ax.text(4, 33.3, "T: which genes each miRNA represses (experimental or predicted); D$_\\alpha$: dilution by the miRNA's number of targets\n"
        "w: how much each gene matters for the disease cell type (e.g. CRISPR survival screens in neurons)\n"
        "G: which genes form each pathway;   S = X D$_\\alpha$ T diag(w) G, then one of five scoring rules", fontsize=6.3, va="top", color="#333333", linespacing=1.35)

# ---------------- b: configuration space
ax.text(70, 63.5, "B", fontsize=9, fontweight="bold", va="top")
ax.text(73, 63.5, "Configuration space", fontsize=7.5, va="top")
comps = [("Target map", "15"), ("Dilution", "3"), ("Gene-set collection", "6"), ("Gene weight", "4–7"), ("Scoring rule", "5")]
for i, (n_, k_) in enumerate(comps):
    yy = 56.5 - i * 4.4
    box(72, yy, 18, 3.0, n_, fs=6.5)
    ax.text(94.5, yy + 1.5, k_, fontsize=7, ha="center", va="center", fontweight="bold")
ax.text(81, 33.5, "4,770–9,105 configurations\nper cohort", fontsize=6.8, ha="center", va="center", color=BLUE)

# ---------------- c: algorithm
ax.text(1, 27.5, "C", fontsize=9, fontweight="bold", va="top")
ax.text(4, 27.5, "miRBurden inside each training fold", fontsize=7.5, va="top")
box(3, 13.5, 13, 8, "Training\npeople", fc="#FFFFFF")
arrow(16.6, 17.5, 19.4, 17.5)
box(20, 13.5, 16, 8, "Score every\nconfiguration;\nridge per configuration", fc="#EEF4FA", ec="#7FA6CC", fs=6.4)
arrow(36.6, 17.5, 39.4, 17.5)
box(40, 13.5, 15, 8, "Closed-form\nleave-one-out error\nand predictions", fc="#EEF4FA", ec="#7FA6CC", fs=6.4)
arrow(55.6, 17.5, 58.4, 17.5)
box(59, 13.5, 15, 8, "Stack 200 best\n(non-negative\nweights)", fc=BLUE, ec=BLUE, fs=6.5)
ax.texts[-1].set_color("white")
arrow(66.5, 13.0, 66.5, 9.8)
box(59, 3.0, 15, 6, "Predict held-out\npeople", fc="#FFFFFF")
box(3, 3.0, 13, 6, "Held-out fold\n(never seen)", fc="#FFFFFF", ec="#BDBDBD")
ax.add_patch(FancyArrowPatch((16.6, 6.0), (58.4, 6.0), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#AAAAAA", ls=(0, (3, 2))))

# ---------------- d: evaluation
ax.text(76, 27.5, "D", fontsize=9, fontweight="bold", va="top")
ax.text(79, 27.5, "42 cohorts, 18,102 people", fontsize=7.5, va="top")
fams = [("AD brain", 2, 735, "AD brain (ROSMAP)"), ("Dementia serum", 1, 1309, "dementia serum (GSE120584)"),
        ("Cancer serum", 12, 8034, "cancer serum (GSE211692)"), ("Cancer tissue", 27, 8024, "cancer tissue (TCGA)")]
for i, (n_, k_, p_, f_) in enumerate(fams):
    yy = 21.5 - i * 4.6
    ax.scatter(77.5, yy + 1.2, marker=FAMILY_MARK[f_], color=FAMILY_COLOR[f_], s=16)
    ax.text(79.3, yy + 1.2, f"{n_}: {k_} cohort{'s' if k_ > 1 else ''}, {p_:,}", fontsize=6.5, va="center")
ax.text(77, 2.5, "Same folds for every model;\ncompared with miRNA models", fontsize=6.3, va="bottom", color="#333333")
fig.savefig(OUT + "fig1_overview.pdf"); fig.savefig(OUT + "fig1_overview.png", dpi=300)
check_figure(fig, OUT + "fig1_overview.png", final_width_in=W2, min_pt=6.0, pictures=False)
plt.close(fig)
