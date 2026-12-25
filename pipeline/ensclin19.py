"""miRBurden run 19: 'miRBurden ensemble + clinical' and 'miRNA ensemble + clinical'.

Uses the run-18 code and outputs unchanged. Inside each outer training fold (the folds of run 18), the clinical-covariate ridge model is
added to the stacking library: the 200 configurations with the lowest training leave-one-out error (miRBurden) or the five miRNA ridge
models (miRNAs), plus the clinical model, are combined by non-negative least squares on their leave-one-out predictions, exactly as the
run-18 ensembles. Held-out people are predicted only at the end. As a check, the run-18 ensemble without clinical covariates is
recomputed and compared with the stored predictions.

usage: python ensclin19.py run  --algo DIR --out DIR --run16-tables DIR --workers N
       python ensclin19.py toy  --algo DIR --out DIR --workers N --scale S     (synthetic cohorts of the run-18 toy study)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ENS, MENS, CLIN = "miRBurden: ensemble of configurations", "miRNAs: ensemble of miRNA models", "clinical"
ENSC, MENSC = "miRBurden: ensemble + clinical", "miRNAs: ensemble + clinical"


def _job_ensclin(args):
    import mirburden18 as m18
    m16, k16, _R = m18.m16, m18.k16, m18._R
    dname, task = args
    outdir = os.path.join(_R["private18"], "jobs19")
    fn = os.path.join(outdir, m18._safe(f"{dname}__{task}") + ".pkl")
    if os.path.exists(fn):
        return "done"
    c = m16.ctx(dname, task)
    if c is None:
        return "no context"
    y, n, K = c["y"], len(c["y"]), m18.K
    hasc = c["C"] is not None
    f = m18.folds18(c, 0)
    G = m18.load_grid(dname, task, 0)
    mfile = m18._out18("mir", dname, task, 0)
    if not G or not os.path.exists(mfile):
        return "missing inputs"
    Mi = pd.read_pickle(mfile)["res"]
    lib_pw, lib_mi = sorted(G), [r for r in m18.MIR_REPS if r in Mi]
    allres = dict(G, **{r: Mi[r] for r in lib_mi})
    P = {ENS + " (recomputed)": np.full(n, np.nan)}
    if hasc:
        P.update({ENSC: np.full(n, np.nan), MENSC: np.full(n, np.nan), CLIN + " (recomputed)": np.full(n, np.nan)})
    wclin = {ENSC: [], MENSC: []}
    for k in range(K):
        tr, te = f != k, f == k
        if not m16.usable(c, tr, te):
            continue

        def cand(lib):
            return [q for q in lib if np.isfinite(allres[q]["mse"][k]) and np.isfinite(allres[q]["oof"][te]).all()
                    and np.isfinite(allres[q]["loo"][tr, k].astype(float)).all()]
        cp, cm = cand(lib_pw), cand(lib_mi)
        cp = sorted(cp, key=lambda z: G[z]["mse"][k])[: m18.TOP_LIBRARY]
        if cp:
            Ztr = np.column_stack([allres[q]["loo"][tr, k] for q in cp]).astype(float)
            Zte = np.column_stack([allres[q]["oof"][te] for q in cp]).astype(float)
            P[ENS + " (recomputed)"][te] = m18.nnls_stack(Ztr, y[tr], Zte)[0]
        if not hasc:
            continue
        cl = m16.clin_block(c, tr, te)
        prc, infc = k16.ridge_blocks([cl[0]], [cl[1]], y[tr])
        P[CLIN + " (recomputed)"][te] = prc
        cl_loo = np.asarray(infc["loo"], float)
        for lab, lib in ((ENSC, cp), (MENSC, cm)):
            if not lib:
                continue
            Ztr = np.column_stack([allres[q]["loo"][tr, k] for q in lib] + [cl_loo]).astype(float)
            Zte = np.column_stack([allres[q]["oof"][te] for q in lib] + [prc]).astype(float)
            pr, w = m18.nnls_stack(Ztr, y[tr], Zte)
            P[lab][te] = pr
            wclin[lab].append(float(w[-1] / w.sum()) if w.sum() > 0 else np.nan)
    # check against the stored run-18 predictions
    chk = {}
    efn = m18._out18("ens", dname, task, 0)
    if os.path.exists(efn):
        e = pd.read_pickle(efn)
        for a, b in ((ENS + " (recomputed)", ENS), (CLIN + " (recomputed)", CLIN)):
            if a in P and b in e["oof"]:
                x, z = P[a], np.asarray(e["oof"][b], float)
                ok = np.isfinite(x) & np.isfinite(z)
                chk[b] = float(np.max(np.abs(x[ok] - z[ok]))) if ok.any() else np.nan
    os.makedirs(outdir, exist_ok=True)
    tmp = fn + ".part"
    with open(tmp, "wb") as fh:
        pickle.dump(dict(dataset=dname, task=task, kind=c["kind"], n=n, y=y, folds=f, oof=P, check_max_abs_diff=chk,
                         clinical_weight_share=wclin), fh, protocol=4)
    os.replace(tmp, fn)
    return "ok"


def build_study(args):
    sys.path.insert(0, args.code or os.path.join(args.algo, "code"))
    import mirburden18 as m18
    m18._job_ensclin = _job_ensclin            # the run-18 pool looks jobs up by name in this module
    os.makedirs(args.out, exist_ok=True)
    log = m18.mb.Log(os.path.join(args.out, "analysis19.log"))
    if args.cmd == "toy":
        cfg = dict(project=args.algo, out_dir4=args.out, private_dir4=os.path.join(args.algo, "private"),
                   geneset_dir=os.path.join(args.algo, "genesets"), workers=args.workers, decisive_scale=args.scale, algo_scale=args.scale)
        base = m18.Toy18
    else:
        cfg1 = json.load(open(os.path.join(args.algo, "config.json")))
        cfg = m18.p5.locate5(args.algo, cfg1, log)
        cfg["project"] = args.algo
        cfg["out_dir4"] = args.out                                   # nothing is written into the run-18 results
        cfg["private_dir4"] = os.path.join(args.algo, "results", "private_algo")
        cfg["run16_tables"] = args.run16_tables
        for ov in ("config_phase2_overrides.json", "config_algo_overrides.json"):
            pth = os.path.join(args.algo, ov)
            if os.path.exists(pth):
                cfg.update(json.load(open(pth)))
        cfg["workers"] = args.workers
        base = m18.Study18
    return m18, base(cfg, log), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "toy"])
    ap.add_argument("--algo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run16-tables", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--scale", type=float, default=0.1)
    args = ap.parse_args()
    t0 = time.time()
    m18, st, log = build_study(args)
    log("run 19: ensemble + clinical covariates, from the run-18 outputs")
    for name, fn in (("load", st.load), ("sequencing_correction", st.seqfix), ("prepare", st.prepare), ("outcomes", st.outcomes)):
        st.step(name, fn)
        if name != "sequencing_correction" and str(st.summary.get("steps", {}).get(name, "")).startswith("FAILED"):
            log(f"step {name} failed: stop")
            return 2
    jobs = [(n, st.atask[n]) for n in sorted(st.main, key=st._size, reverse=True)]
    res = st.pool("_job_ensclin", jobs, "run 19: ensemble + clinical", 4, max_workers=args.workers)
    bad = [r for r in res if isinstance(r, str) and r.startswith("ERROR")]
    log(f"run 19 finished in {(time.time() - t0) / 60:.1f} min: {len(res)} of {len(jobs)} cohorts, {len(bad)} errors")
    json.dump(dict(cohorts=len(jobs), finished=len(res), errors=len(bad), steps=st.summary.get("steps", {})),
              open(os.path.join(args.out, "run19_summary.json"), "w"), indent=1)
    return 1 if bad or len(res) < len(jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
