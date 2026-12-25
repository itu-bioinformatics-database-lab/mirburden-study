"""Make every figure and table of the manuscript and the supplement from the outputs of the pipeline.

usage:
  python paper/make_paper_outputs.py --run18 RESULTS/miRBurden_algo/tables --run16 RESULTS/miRBurden_decisive/tables \
                                     --run19 RESULTS/miRBurden_run20 --out paper_outputs

Writes paper_outputs/figures (Figures 1-6), paper_outputs/supp (Supplementary Figures S1-S9) and paper_outputs/tables
(Tables 1-2 inputs and Supplementary Tables S1-S20, LaTeX). Each script is run in a fresh namespace; a failed script is
reported and the others still run.
"""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# order matters: S7 (learners) writes the table that Figure 2 and the tables read
SCRIPTS = [
    ("sfigs_7learners_9.py", "Supplementary Figure S9 and the learner summary"),
    ("fig1_overview.py", "Figure 1"),
    ("fig2_performance.py", "Figure 2"),
    ("fig3_landscape.py", "Figure 3"),
    ("fig4_rosmap_replication.py", "Figure 4"),
    ("fig5_design_rules.py", "Figure 5"),
    ("fig6_target_specificity.py", "Figure 6"),
    ("sfigs_1_to_6.py", "Supplementary Figures S1-S6"),
    ("sfig7_ml_classifiers.py", "Supplementary Figure S7"),
    ("sfig8_clinical.py", "Supplementary Figure S8"),
    ("tables_part1.py", "Supplementary Tables (cohorts, maps, weights, collections, per cohort, summaries, transitions, recipes)"),
    ("tables_main.py", "Table 2 and the remaining Supplementary Tables"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run18", required=True, help="tables folder of run 18 (results/miRBurden_algo/tables)")
    ap.add_argument("--run16", required=True, help="tables folder of run 16 (results/miRBurden_decisive/tables)")
    ap.add_argument("--run19", required=True, help="folder with M1_metrics_every_model_every_cohort.tsv and M2_paired_tests_every_cohort.tsv")
    ap.add_argument("--out", default="paper_outputs")
    ap.add_argument("--only", nargs="+", help="run only these scripts")
    a = ap.parse_args()
    os.environ.update(MIRB_RUN18_TABLES=os.path.abspath(a.run18), MIRB_RUN16_TABLES=os.path.abspath(a.run16),
                      MIRB_RUN19_DIR=os.path.abspath(a.run19), MIRB_PAPER_OUT=os.path.abspath(a.out),
                      MIRB_PAPER_CODE=HERE, MIRB_PIPELINE=os.path.join(ROOT, "pipeline"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, os.path.join(ROOT, "pipeline"))
    ok, bad = [], []
    for fn, what in SCRIPTS:
        if a.only and fn not in a.only:
            continue
        t0 = time.time()
        ns = {"__name__": "__main__", "os": os}
        try:
            exec(compile(open(os.path.join(HERE, fn)).read(), fn, "exec"), ns)
            ok.append(fn)
            print(f"[ok]     {fn:30s} {what} ({time.time() - t0:.0f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad.append(fn)
            print(f"[FAILED] {fn:30s} {what}\n{traceback.format_exc()}", flush=True)
        finally:
            import matplotlib.pyplot as plt
            plt.close("all")
    print(f"\n{len(ok)} scripts ran, {len(bad)} failed; outputs in {os.path.abspath(a.out)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
