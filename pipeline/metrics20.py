"""Per-cohort metrics and paired tests from the saved out-of-fold predictions of runs 18, 19 and 20 (no refitting; aggregate output
only). Identical to the run-19 metrics, with the two hybrid models of run 20 added."""
import glob, os, pickle, sys, json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ENS, SEL, REF = "miRBurden: ensemble of configurations", "miRBurden: configuration selected in training", "miRNAs (log)"
SELC, REFC, CLIN, MENS = "miRBurden (selected) + clinical", "miRNAs (log) + clinical", "clinical", "miRNAs: ensemble of miRNA models"
ENSC, MENSC = "miRBurden: ensemble + clinical", "miRNAs: ensemble + clinical"
HYB, HYBC = "miRBurden: hybrid (configurations + miRNA ridge)", "miRBurden: hybrid + clinical"
PAIRS = [(ENSC, REFC), (ENSC, CLIN), (ENSC, ENS), (ENSC, SELC), (ENSC, MENSC), (MENSC, REFC), (ENSC, REF), (ENS, REF), (SEL, REF), (ENS, MENS), (ENS, CLIN), (ENS, REFC), (SELC, REFC), (SELC, CLIN), (SELC, REF), (REFC, CLIN),
         (HYB, REF), (HYB, ENS), (HYB, MENS), (HYB, SEL), (HYBC, REFC), (HYBC, ENSC), (HYBC, MENSC), (HYBC, CLIN), (HYBC, HYB)]


def delong_components(y, P):
    pos, neg = P[:, y == 1], P[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    V10, V01, auc = [], [], []
    for k in range(P.shape[0]):
        tx, ty = stats.rankdata(pos[k]), stats.rankdata(neg[k])
        tz = stats.rankdata(np.concatenate([pos[k], neg[k]]))
        V10.append((tz[:m] - tx) / n)
        V01.append(1.0 - (tz[m:] - ty) / m)
        auc.append((tz[:m].sum() / m - (m + 1) / 2) / n)
    V10, V01 = np.array(V10), np.array(V01)
    S = np.cov(V10) / m + np.cov(V01) / n
    return np.array(auc), np.atleast_2d(S)


def paired_auc_test(y, a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    y_, P = y[ok].astype(int), np.vstack([a[ok], b[ok]])
    if len(np.unique(y_)) < 2:
        return dict(diff=np.nan, se=np.nan, p=np.nan, n=int(ok.sum()))
    auc, S = delong_components(y_, P)
    v = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    d = auc[0] - auc[1]
    se = np.sqrt(max(v, 1e-12))
    return dict(diff=float(d), se=float(se), p=float(2 * stats.norm.sf(abs(d) / se)), n=int(ok.sum()))


def paired_spearman_test(y, a, b, B=2000, seed=7):
    ok = np.isfinite(a) & np.isfinite(b)
    y_, a_, b_ = y[ok], a[ok], b[ok]
    f = lambda i: (stats.spearmanr(a_[i], y_[i])[0] - stats.spearmanr(b_[i], y_[i])[0]) / 2  # noqa: E731
    d = f(np.arange(len(y_)))
    rng = np.random.default_rng(seed)
    bs = np.array([f(rng.integers(0, len(y_), len(y_))) for _ in range(B)])
    se = np.nanstd(bs)
    return dict(diff=float(d), se=float(se), p=float(2 * stats.norm.sf(abs(d) / se)) if se > 0 else np.nan, n=int(ok.sum()))


def binary_metrics(y, p, folds):
    ok = np.isfinite(p)
    y_, p_, f_ = y[ok].astype(int), p[ok], folds[ok]
    pred = np.zeros(len(y_), int)
    for k in np.unique(f_):
        thr = y[(folds != k) & np.isfinite(p)].mean()     # prevalence of the training people of that fold
        pred[f_ == k] = (p_[f_ == k] >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y_ == 1)).sum()), int(((pred == 0) & (y_ == 0)).sum())
    fp, fn = int(((pred == 1) & (y_ == 0)).sum()), int(((pred == 0) & (y_ == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    order = np.argsort(-p_)
    ys = y_[order]
    cum_tp = np.cumsum(ys)
    prec_k = cum_tp / np.arange(1, len(ys) + 1)
    ap = float((prec_k * ys).sum() / max(ys.sum(), 1))
    auc, _ = delong_components(y_, p_[None, :])
    return dict(auc=float(auc[0]), auprc=ap, balanced_accuracy=(sens + spec) / 2, sensitivity=sens, specificity=spec, f1=f1, mcc=mcc,
                prevalence=float(y_.mean()), n=int(len(y_)))


files = sorted(glob.glob(os.path.join(ROOT, "**", "jobs18", "ens", "*__0.pkl"), recursive=True))
print("prediction files:", len(files))
M, T, C = [], [], []
for fn in files:
    with open(fn, "rb") as fh:
        e = pickle.load(fh)
    y, kind, folds, P = np.asarray(e["y"], float), e["kind"], np.asarray(e["folds"]), dict(e["oof"])
    ds, task = e["dataset"], e["task"]
    f19 = fn.replace(os.sep + "jobs18" + os.sep + "ens" + os.sep, os.sep + "jobs19" + os.sep)[: -len("__0.pkl")] + ".pkl"
    if os.path.exists(f19):
        with open(f19, "rb") as fh:
            e19 = pickle.load(fh)
        if np.allclose(np.asarray(e19["y"], float), y) and np.array_equal(np.asarray(e19["folds"]), folds):
            for k_, v_ in e19["oof"].items():
                if "(recomputed)" not in k_:
                    P[k_] = v_
            C.append(dict(dataset=ds, outcome=task, **{f"max_abs_diff_{k_}": v_ for k_, v_ in e19.get("check_max_abs_diff", {}).items()},
                          **{f"clinical_weight_share_{k_}": (float(np.nanmean(v_)) if len(v_) else np.nan) for k_, v_ in e19.get("clinical_weight_share", {}).items()}))
        else:
            C.append(dict(dataset=ds, outcome=task, note="run-19 file does not match the run-18 people or folds: not used"))
    f20 = fn.replace(os.sep + "jobs18" + os.sep + "ens" + os.sep, os.sep + "jobs20" + os.sep)[: -len("__0.pkl")] + ".pkl"
    if os.path.exists(f20):
        with open(f20, "rb") as fh:
            e20 = pickle.load(fh)
        if np.allclose(np.asarray(e20["y"], float), y) and np.array_equal(np.asarray(e20["folds"]), folds):
            for k_ in (HYB, HYBC):
                if k_ in e20["oof"]:
                    P[k_] = e20["oof"][k_]
            C.append(dict(dataset=ds, outcome=task, run=20,
                          **{f"max_abs_diff_{k_}": v_ for k_, v_ in e20.get("check_max_abs_diff", {}).items()},
                          **{f"weight_share_{k_}": (float(np.nanmean(v_)) if len(v_) else np.nan) for k_, v_ in e20.get("weight_share", {}).items()}))
        else:
            C.append(dict(dataset=ds, outcome=task, run=20, note="run-20 file does not match the run-18 people or folds: not used"))
    for name, p in P.items():
        p = np.asarray(p, float)
        if np.isfinite(p).sum() < 10:
            continue
        if kind == "binary":
            row = binary_metrics(y, p, folds)
        else:
            ok = np.isfinite(p)
            rho = stats.spearmanr(p[ok], y[ok])[0]
            row = dict(auc=(1 + rho) / 2, spearman=rho, n=int(ok.sum()))
        M.append(dict(dataset=ds, outcome=task, kind=kind, model=name, **row))
    for a, b in PAIRS:
        if a in P and b in P:
            r = paired_auc_test(y, np.asarray(P[a], float), np.asarray(P[b], float)) if kind == "binary" else \
                paired_spearman_test(y, np.asarray(P[a], float), np.asarray(P[b], float))
            T.append(dict(dataset=ds, outcome=task, kind=kind, model=a, reference=b, **r))
pd.DataFrame(M).to_csv(os.path.join(OUT, "M1_metrics_every_model_every_cohort.tsv"), sep="\t", index=False)
pd.DataFrame(T).to_csv(os.path.join(OUT, "M2_paired_tests_every_cohort.tsv"), sep="\t", index=False)
pd.DataFrame(C).to_csv(os.path.join(OUT, "M3_run19_run20_checks.tsv"), sep="\t", index=False)
json.dump(dict(files=len(files), rows_metrics=len(M), rows_tests=len(T),
               note="Aggregate per-cohort metrics only; no individual-level data. AUC tests: paired DeLong; ordinal outcomes: bootstrap of the Spearman difference on the AUC scale. Threshold metrics: threshold = outcome prevalence of the training people of each fold."),
          open(os.path.join(OUT, "README_metrics.json"), "w"), indent=1)
print("metrics rows", len(M), "tests rows", len(T))
