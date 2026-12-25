# Shared style, labels and paths of the manuscript figures and tables (executed at the top of every script)
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

# ---------------------------------------------------------------------------------------------- figure style
# The paper's figures: 8 pt titles and labels, 7 pt ticks and legends, open frames, 400 dpi, TrueType fonts in PDF.
# horizontal box plots in every Matplotlib version (3.10 renamed vert=False to orientation='horizontal')
HORIZONTAL = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10) else {"vert": False})


def apply_figure_style(font="Liberation Sans", sizes=(8, 7, 7), frame="open", grid=False):
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in (font, "Arial", "Helvetica", "DejaVu Sans") if f in have] or ["DejaVu Sans"]
    base, secondary, tick = sizes
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fam, "font.size": base, "axes.labelsize": base,
                         "axes.titlesize": base, "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick,
                         "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3,
                         "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": frame == "boxed", "axes.spines.right": frame == "boxed", "axes.grid": bool(grid),
                         "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titleweight": "normal", "axes.titlelocation": "left", "pdf.fonttype": 42, "ps.fonttype": 42})


def set_frame(ax, style="open"):
    show = {"open": (False, False, True, True), "boxed": (True, True, True, True), "none": (False, False, False, False)}[style]
    for side, vis in zip(("top", "right", "bottom", "left"), show):
        if side in ax.spines:
            ax.spines[side].set_visible(vis)
            if vis:
                ax.spines[side].set_linewidth(0.6)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    fontsize = fontsize or plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    fontsize = fontsize or plt.rcParams["legend.fontsize"]
    pos = {"upper left": (0.02, 0.98), "upper right": (0.98, 0.98), "lower left": (0.02, 0.02), "lower right": (0.98, 0.02)}[loc]
    if arrow is None:
        down = text.strip().lower().startswith("lower")
        arrow = ("↓" if down else "↑") if axis == "y" else ("←" if down else "→")
    ax.text(pos[0], pos[1], arrow + " " + text, transform=ax.transAxes, fontsize=fontsize, color="#6B6B6B",
            ha="left" if "left" in loc else "right", va="top" if "upper" in loc else "bottom")


def align_panel_letters(fig, items, dy=0.012):
    """Panel letters of one row at the same height: items = (axes, letter, dx in axes widths, row)."""
    fig.canvas.draw()
    top = {}
    for ax, _, _, row in items:
        top[row] = max(top.get(row, 0), ax.get_position().y1)
    for ax, letter, dx, row in items:
        p = ax.get_position()
        fig.text(p.x0 + dx * p.width, top[row] + dy + 0.03, letter, fontweight="bold", fontsize=plt.rcParams.get("font.size", 8) + 1,
                 va="bottom", ha="left")


def check_figure(fig, path, final_width_in=None, min_pt=None, pictures=False, **k):
    return {}


render_check = panel_crops = check_figure


apply_figure_style(font="Liberation Sans", sizes=(8, 7, 7))
plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
                     "pdf.fonttype": 42, "legend.handlelength": 1.4})


# ---------------------------------------------------------------------------------------------- inputs and outputs
# set by make_paper_outputs.py (or by you): tables of runs 18 and 16, the run-19 metrics, the pipeline code, the output folder
T18 = os.path.join(os.environ["MIRB_RUN18_TABLES"], "")
RUN16 = os.path.join(os.environ["MIRB_RUN16_TABLES"], "")
RUN19 = os.environ["MIRB_RUN19_DIR"]
PAPER_OUT = os.environ["MIRB_PAPER_OUT"]
OUT = os.path.join(PAPER_OUT, "figures", "")
SOUT = os.path.join(PAPER_OUT, "supp", "")
TOUT = os.path.join(PAPER_OUT, "tables", "")
for _d in (OUT, SOUT, TOUT):
    os.makedirs(_d, exist_ok=True)
W2 = 7.08
W1 = 3.46
def T(k, **kw):
    f = glob.glob(T18 + k + ".tsv*")[0]
    return pd.read_csv(f, sep="\t", **kw)
FAMILY_ORDER = ["AD brain (ROSMAP)", "dementia serum (GSE120584)", "cancer serum (GSE211692)", "cancer tissue (TCGA)"]
FAMILY_LABEL = {"AD brain (ROSMAP)": "AD brain (NanoString, sequencing)", "dementia serum (GSE120584)": "Dementia serum (microarray)",
                "cancer serum (GSE211692)": "Cancer serum (microarray)", "cancer tissue (TCGA)": "Cancer tissue (TCGA, sequencing)"}
FAMILY_SHORT = {"AD brain (ROSMAP)": "AD brain", "dementia serum (GSE120584)": "Dementia serum", "cancer serum (GSE211692)": "Cancer serum",
                "cancer tissue (TCGA)": "Cancer tissue"}
FAMILY_COLOR = {"AD brain (ROSMAP)": "#C0392B", "dementia serum (GSE120584)": "#8E44AD", "cancer serum (GSE211692)": "#2471A3", "cancer tissue (TCGA)": "#1E8449"}
FAMILY_MARK = {"AD brain (ROSMAP)": "D", "dementia serum (GSE120584)": "s", "cancer serum (GSE211692)": "o", "cancer tissue (TCGA)": "^"}
MAP_LABEL = {"consensus_mtb_tarbase": "Consensus (miRTarBase and TarBase)", "mtb_phase1_strong": "miRTarBase current, strong evidence",
             "mtb_phase1_all": "miRTarBase current, all", "mtb_v10_strong": "miRTarBase v10, strong evidence", "mtb_v10_all": "miRTarBase v10, all",
             "tier_reporter_phase1": "Reporter assay only", "tier_western_phase1": "Western blot only", "tier_qpcr_phase1": "qPCR only",
             "tier_clip_phase1": "CLIP only", "tier_expression_phase1": "Expression profiling only", "tarbase_all": "TarBase v9, all",
             "tarbase_high": "TarBase v9, high confidence", "tarbase_low": "TarBase v9, low-throughput", "tarbase_neural": "TarBase v9, neural",
             "targetscan": "TargetScan 8 (predicted)"}
WEIGHT_LABEL = {"UNIFORM": "Uniform", "CONSTRAINT": "LoF constraint (LOEUF)", "CRISPR": "CRISPR survival / dependency",
                "CRISPR_OXIDATIVE": "CRISPRbrain oxidative stress*", "CRISPR_LYSOSOMAL": "CRISPRbrain lysosomal failure*",
                "CRISPR_LYSO_OXIDATIVE": "CRISPRbrain lysosomal + oxidative*", "PRIOR": "Disease-gene prior"}
COLL_LABEL = {"KEGG": "KEGG", "GOBP": "GO biological process", "GOMF": "GO molecular function", "GOCC": "GO cellular component",
              "RECON3D": "Recon3D subsystems", "HUMANGEM": "Human-GEM subsystems"}
SCORE_LABEL = {"SUM": "SUM", "LOGSUM": "LOGSUM", "ZSUM": "ZSUM", "ZIDF": "ZIDF", "PLAGE": "PLAGE"}
REF = "miRNAs (log)"; ENS = "miRBurden: ensemble of configurations"; SEL = "miRBurden: configuration selected in training"
MENS = "miRNAs: ensemble of miRNA models"; PLUS = "miRBurden + miRNAs: ensemble"; TOP = "miRBurden: top-10 configurations averaged"
C_MB = "#0B5FA5"; C_MIR = "#C45A12"; C_GREY = "#8C8C8C"
def short_name(ds):
    s = ds.replace("AD-brain-ROSMAP_NS", "ROSMAP NanoString").replace("AD-brain-ROSMAP_SEQ_new", "ROSMAP sequencing")
    s = s.replace("serum-dementia-GSE120584", "Dementia serum").replace("serum-", "Serum ").replace("TCGA-", "TCGA ")
    return s.replace("_cancer", "").replace("_", " ")
def save(fig, name, width=W2, out=None):
    path = (out or OUT) + name + ".pdf"
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=300)
    check_figure(fig, path.replace(".pdf", ".png"), final_width_in=width, min_pt=6.5)
    plt.close(fig)
    return path
# NAR style: upper-case panel letters
_panel_letter_lower = panel_letter
def panel_letter(ax, letter, **k):
    k.setdefault("case", "upper")
    return _panel_letter_lower(ax, letter.upper(), **k)
