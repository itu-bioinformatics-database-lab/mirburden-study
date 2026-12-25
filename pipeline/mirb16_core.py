#!/usr/bin/env python
"""
miRBurden decisive study (v16): statistical engine.  No file access and no global state; every function is tested in
mirburden16.py selftest on data whose answer is known.

The central idea: every claim about target biology is tested against the same set of ALTERNATIVE miRNA -> target maps.
  rewired   every miRNA keeps its number of targets, every gene keeps its number of miRNAs, who targets whom is random
            (curveball algorithm, Strona et al. 2014)
  family    whole seed families exchange their target profiles, so members of a family still share targets
  mirna     miRNAs exchange target profiles within strata of the number of targets
  groups    pathways are replaced by random gene groups of the same size and target degree
  columns   every pathway keeps its number of miRNAs and its weights, assigned to random miRNAs (random sparse projection)
Map number b is the same map in every dataset, so a statistic summed over datasets has an exact permutation p-value even
when datasets share people (Winkler-style non-parametric combination).
"""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
from scipy import stats

LAM = 10.0 ** np.arange(-4.0, 1.75, 0.5)

# ======================================================================================================== miRNA families, clusters
# broadly conserved seed families whose members carry different numbers (TargetScan / miRBase nomenclature); every other
# miRNA falls back to its number (mir-30a, mir-30b -> mir-30)
_FAM = {
    "let-7": "let-7 mir-98 mir-4458 mir-4500", "mir-17": "mir-17 mir-20 mir-93 mir-106 mir-519d mir-526b", "mir-18": "mir-18 mir-4735",
    "mir-92": "mir-25 mir-32 mir-92 mir-363 mir-367", "mir-15": "mir-15 mir-16 mir-195 mir-424 mir-497 mir-6838",
    "mir-130": "mir-130 mir-301 mir-454 mir-4295 mir-3666", "mir-141": "mir-141 mir-200a", "mir-200bc": "mir-200b mir-200c mir-429",
    "mir-34": "mir-34 mir-449", "mir-132": "mir-132 mir-212", "mir-221": "mir-221 mir-222", "mir-26": "mir-26 mir-1297 mir-4465",
    "mir-103": "mir-103 mir-107", "mir-148": "mir-148 mir-152", "mir-302": "mir-302 mir-372 mir-373 mir-520", "mir-181": "mir-181 mir-4262",
    "mir-204": "mir-204 mir-211", "mir-99": "mir-99 mir-100", "mir-125": "mir-125 mir-4319", "mir-1": "mir-1 mir-206 mir-613",
    "mir-96": "mir-96 mir-1271", "mir-124": "mir-124 mir-506", "mir-192": "mir-192 mir-215", "mir-214": "mir-214 mir-761 mir-3619",
    "mir-21": "mir-21 mir-590", "mir-28": "mir-28 mir-708", "mir-320": "mir-320 mir-4429",
}
_FAMILY_OF = {m: f for f, ms in _FAM.items() for m in ms.split()}
_CLUSTERS = [
    "mir-17 mir-18a mir-19a mir-20a mir-19b mir-92a", "mir-106b mir-93 mir-25", "mir-106a mir-18b mir-20b mir-19b mir-92a mir-363",
    "mir-182 mir-96 mir-183", "mir-143 mir-145", "mir-23a mir-27a mir-24", "mir-23b mir-27b mir-24", "mir-29a mir-29b", "mir-29b mir-29c",
    "mir-30a mir-30c", "mir-30b mir-30d", "mir-30e mir-30c", "mir-132 mir-212", "mir-99a let-7c mir-125b", "mir-99b let-7e mir-125a",
    "mir-100 let-7a mir-125b", "let-7a let-7f let-7d", "let-7a let-7b", "let-7f mir-98", "mir-1 mir-133a", "mir-206 mir-133b",
    "mir-144 mir-451 mir-451a", "mir-192 mir-194", "mir-215 mir-194", "mir-200a mir-200b mir-429", "mir-200c mir-141", "mir-221 mir-222",
    "mir-15a mir-16", "mir-15b mir-16", "mir-424 mir-503 mir-542 mir-450a mir-450b mir-351", "mir-181a mir-181b", "mir-181c mir-181d",
    "mir-193b mir-365a mir-365", "mir-193a mir-365b mir-365", "mir-195 mir-497", "mir-130b mir-301b", "mir-130a mir-301a", "mir-34b mir-34c",
    "mir-216a mir-216b mir-217", "mir-191 mir-425", "mir-199a mir-214", "mir-302a mir-302b mir-302c mir-302d mir-367", "mir-371 mir-372 mir-373",
    "mir-374a mir-545", "mir-374b mir-421", "mir-532 mir-188 mir-500a mir-362 mir-501 mir-660 mir-502 mir-500b mir-500", "mir-222 mir-221",
    "mir-508 mir-509 mir-506 mir-507 mir-513a mir-513b mir-513c mir-510 mir-514a mir-514b mir-514", "mir-379 mir-411 mir-299 mir-380 mir-1197 "
    "mir-323a mir-323b mir-758 mir-329 mir-494 mir-1193 mir-543 mir-495 mir-376a mir-376b mir-376c mir-654 mir-300 mir-1185 mir-381 mir-487a "
    "mir-487b mir-539 mir-889 mir-544a mir-544 mir-655 mir-382 mir-134 mir-668 mir-485 mir-453 mir-154 mir-496 mir-377 mir-541 mir-409 mir-412 "
    "mir-369 mir-410 mir-656 mir-493 mir-337 mir-665 mir-431 mir-433 mir-127 mir-432 mir-136 mir-370 mir-770",
    "mir-512 mir-1323 mir-498 mir-520e mir-515 mir-519e mir-520f mir-519c mir-1283 mir-520a mir-526b mir-519b mir-525 mir-523 mir-518f mir-520b "
    "mir-518b mir-526a mir-520c mir-518c mir-524 mir-517a mir-519d mir-521 mir-520d mir-517b mir-520g mir-516b mir-518e mir-518a mir-518d "
    "mir-517c mir-520h mir-522 mir-519a mir-527 mir-516a",
]
_CLUSTER_OF = {}
for _i, _c in enumerate(_CLUSTERS):
    for _m in _c.split():
        _CLUSTER_OF.setdefault(_m, set()).add(_i)


def key_stems(key):
    return [s for s in str(key).split("+") if s]


def key_family(key):
    """Seed family of a miRNA key ('mir-20a' or a probe that measures several stems, 'mir-20a+mir-20b')."""
    out = []
    for s in key_stems(key):
        num = re.sub(r"[a-z]+$", "", s) if re.match(r"^(mir|let)-\d+[a-z]*$", s) else s
        out.append(_FAMILY_OF.get(s) or _FAMILY_OF.get(num) or num)
    return sorted(set(out))[0] if out else str(key)


def key_clusters(key):
    out = set()
    for s in key_stems(key):
        out |= _CLUSTER_OF.get(s, set())
    return out


def related_mask(keys):
    """True where two keys are the same miRNA, one seed family or one genomic cluster."""
    fam = np.array([key_family(k) for k in keys])
    cl = [key_clusters(k) for k in keys]
    m = fam[:, None] == fam[None, :]
    has = [i for i, c in enumerate(cl) if c]
    for a in has:
        for b in has:
            if a < b and cl[a] & cl[b]:
                m[a, b] = m[b, a] = True
    np.fill_diagonal(m, True)
    return m


# ======================================================================================================== alternative maps
def rows_of(A):
    """Support of a (keys x genes) matrix as a list of index arrays, and the values in the same order."""
    A = sp.csr_matrix(A)
    A.eliminate_zeros()
    A.sort_indices()
    return ([A.indices[A.indptr[i]:A.indptr[i + 1]].copy() for i in range(A.shape[0])],
            [A.data[A.indptr[i]:A.indptr[i + 1]].copy() for i in range(A.shape[0])])


def curveball(rows, n_genes, rng, sweeps=10):
    """Degree-preserving randomisation of a bipartite graph: pairs of rows trade the targets they do not share."""
    R = [np.array(r) for r in rows]
    act = np.array([i for i, r in enumerate(R) if len(r)])
    if len(act) < 2:
        return R
    mark = np.zeros(n_genes, bool)
    nt = int(sweeps * len(act))
    I = act[rng.integers(0, len(act), nt)]
    J = act[rng.integers(0, len(act), nt)]
    for i, j in zip(I, J):
        if i == j:
            continue
        a, b = R[i], R[j]
        mark[a] = True
        inb = mark[b]
        mark[a] = False
        bo = b[~inb]
        if not len(bo):
            continue
        shared = b[inb]
        mark[b] = True
        ao = a[~mark[a]]
        mark[b] = False
        if not len(ao):
            continue
        pool = np.concatenate([ao, bo])
        rng.shuffle(pool)
        R[i] = np.concatenate([shared, pool[:len(ao)]])
        R[j] = np.concatenate([shared, pool[len(ao):]])
    return R


def rewired_map(rows, vals, n_genes, rng, sweeps=10):
    R = curveball(rows, n_genes, rng, sweeps)
    V = [v if len(v) < 2 or v.min() == v.max() else rng.permutation(v) for v in vals]
    return to_csr(R, V, n_genes)


def to_csr(R, V, n_genes):
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in R])])
    ind = np.concatenate(R) if len(R) else np.zeros(0, int)
    dat = np.concatenate(V) if len(V) else np.zeros(0)
    M = sp.csr_matrix((dat.astype(np.float32), ind.astype(np.int32), ptr), shape=(len(R), n_genes))
    M.sort_indices()
    return M


def strata_of(x, k):
    x = np.asarray(x, float)
    r = stats.rankdata(x, method="average") / max(len(x), 1)
    return np.minimum((r * k).astype(int), k - 1)


def permuted_keys(deg, rng, k=10):
    """Row order in which miRNAs exchange target profiles within strata of the number of targets (rows without targets stay)."""
    deg = np.asarray(deg)
    out = np.arange(len(deg))
    act = np.where(deg > 0)[0]
    st = strata_of(deg[act], min(k, max(1, len(act) // 5)))
    for s in np.unique(st):
        ix = act[st == s]
        out[ix] = rng.permutation(ix)
    return out


def permuted_families(families, deg, rng, k=5):
    """Row order in which seed families exchange target profiles within strata of the mean number of targets. Members of a family
    receive the profiles of members of one other family, so within-family sharing is kept (or increased)."""
    families, deg = np.asarray(families), np.asarray(deg, float)
    out = np.arange(len(deg))
    act = deg > 0
    fams = np.unique(families[act])
    members = {f: np.where((families == f) & act)[0] for f in fams}
    mean = np.array([np.log1p(deg[members[f]]).mean() for f in fams])
    st = strata_of(mean, min(k, max(1, len(fams) // 5)))
    for s in np.unique(st):
        fs = fams[st == s]
        for f, g in zip(fs, fs[rng.permutation(len(fs))]):
            src = rng.permutation(members[g])
            out[members[f]] = src[np.arange(len(members[f])) % len(src)]
    return out


def permute_columns(W, rng):
    """Every column (pathway) keeps its multiset of weights, assigned to random miRNAs."""
    return np.take_along_axis(W, np.argsort(rng.random(W.shape), axis=0), axis=0)


# ======================================================================================================== weights and scores
def pathway_weights(A, w, Sc, min_genes=5, min_mirnas=2):
    """W_mP = sum over genes of A_mg w_g S_Pg and the usable pathways (rule of runs 9-15: >= 5 targeted genes with a weight,
    >= 2 miRNAs). A: csr keys x genes (>= 0), w >= 0, Sc: csr pathways x genes."""
    A = sp.csr_matrix(A)
    Sw = sp.csr_matrix(Sc).multiply(np.asarray(w, float)[None, :]).tocsr()
    W = np.asarray((A @ Sw.T).todense(), float)
    tg = np.asarray((A > 0).sum(0)).ravel() > 0
    ncon = np.asarray(sp.csr_matrix(Sc) @ (tg & (np.asarray(w) != 0)).astype(float)).ravel()
    ok = (ncon >= min_genes) & ((W > 0).sum(0) >= min_mirnas)
    return W, ok


def fit_scale(S):
    """Transform of runs 9-15 (asinh with the training scale, z with training mean / sd), estimated on S only."""
    s = np.median(np.abs(S), axis=0)
    s = np.where(s > 0, s, np.abs(S).mean(0) + 1e-12)
    a = np.arcsinh(S / s)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 1e-12, sd, np.inf)
    return s, mu, sd


def apply_scale(S, par):
    s, mu, sd = par
    return (np.arcsinh(S / s) - mu) / sd


def fit_z(M):
    mu, sd = M.mean(0), M.std(0)
    return mu, np.where(sd > 1e-12, sd, np.inf)


def apply_z(M, par):
    return (M - par[0]) / par[1]


# ======================================================================================================== closed-form ridge
def ridge_select(E, y, n):
    """Penalty with the smallest leave-one-out error (closed form); returns (error, lambda, leave-one-out predictions)."""
    best = (np.inf, None, None)
    for lam in LAM * n:
        g = 1.0 / (E["d"] + lam) if E["primal"] else E["d"] / (E["d"] + lam)
        fit = E["U"] @ (g * E["c"])
        h = E["U2"] @ g + 1.0 / n
        r = (y - fit) / np.clip(1.0 - h, 1e-6, None)
        e = float(r @ r)
        if e < best[0]:
            best = (e, lam, y - r)
    return best


def ridge_blocks(tr, te, y, grid=None):
    """Ridge on the weighted concatenation of feature blocks (each block divided by sqrt of its width, so blocks have equal
    total variance); block weights and penalty chosen by leave-one-out error in the training people only.
    tr, te: lists of (n x p_b) arrays, columns standardised on the training people. -> (test prediction, info)"""
    y = np.asarray(y, float)
    ym = y.mean()
    yc = y - ym
    n = len(y)
    tr = [np.asarray(b, float) / np.sqrt(max(b.shape[1], 1)) for b in tr]
    te = [np.asarray(b, float) / np.sqrt(max(b.shape[1], 1)) for b in te]
    grid = grid or [(1.0,) * len(tr)]
    nb = len(tr)
    wid = [b.shape[1] for b in tr]
    st = np.concatenate([[0], np.cumsum(wid)])
    primal = st[-1] <= n                       # one Gram matrix for the whole grid of block weights
    if primal:
        A = np.hstack(tr)
        G = A.T @ A
    else:
        Kb = [b @ b.T for b in tr]
    best = None
    for ws in grid:
        use = [i for i in range(nb) if ws[i] > 0]
        if primal:
            ix = np.concatenate([np.arange(st[i], st[i + 1]) for i in use])
            w = np.sqrt(np.concatenate([np.full(wid[i], ws[i]) for i in use]))
            d, V = np.linalg.eigh(G[np.ix_(ix, ix)] * w[:, None] * w[None, :])
            U = A[:, ix] @ (w[:, None] * V)
        else:
            K = Kb[use[0]] * ws[use[0]]
            for i in use[1:]:
                K = K + Kb[i] * ws[i]
            d, V = np.linalg.eigh(K)
            U, ix, w = V, None, None
        d = np.clip(d, 0, None)
        E = dict(primal=primal, d=d, U=U, U2=U ** 2, c=U.T @ yc)
        e, lam, loo = ridge_select(E, yc, n)
        if best is None or e < best[0] - 1e-12:
            best = (e, lam, loo, ws, V, d, E["c"], use, ix, w)
    e, lam, loo, ws, V, d, c, use, ix, w = best
    co = V @ (c / (d + lam))
    if primal:
        pred = np.hstack(te)[:, ix] @ (w * co)
    else:
        pred = sum(ws[i] * (te[i] @ (tr[i].T @ co)) for i in use)
    return ym + pred, dict(weights=ws, lam=lam, loo=ym + loo, press=e)


# ======================================================================================================== metrics
def auc_cols(y, P):
    """AUC of every column of P (ties count one half)."""
    y = np.asarray(y)
    P = np.asarray(P, float)
    one = P.ndim == 1
    P = P[:, None] if one else P
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 < 1 or n0 < 1:
        return np.nan if one else np.full(P.shape[1], np.nan)
    r = stats.rankdata(P, axis=0)
    a = (r[y == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(a[0]) if one else a


def spearman_cols(y, P):
    P = np.asarray(P, float)
    one = P.ndim == 1
    P = P[:, None] if one else P
    ry = stats.rankdata(y)
    ry = ry - ry.mean()
    r = stats.rankdata(P, axis=0)
    r = r - r.mean(0)
    den = np.sqrt((r ** 2).sum(0) * (ry ** 2).sum())
    out = np.where(den > 0, (r * ry[:, None]).sum(0) / np.where(den > 0, den, 1), 0.0)
    return float(out[0]) if one else out


def metric_cols(y, P, kind):
    return auc_cols(y, P) if kind == "binary" else spearman_cols(y, P)


def influence(y, P, kind):
    """Per-person contributions whose mean differences give the metric's differences and whose variance gives DeLong standard
    errors (binary) or the influence-function standard error of the rank correlation (continuous). -> (n x columns)"""
    y = np.asarray(y)
    P = np.asarray(P, float)
    P = P[:, None] if P.ndim == 1 else P
    n = len(y)
    if kind == "binary":
        pos, neg = y == 1, y == 0
        n1, n0 = pos.sum(), neg.sum()
        ra = stats.rankdata(P, axis=0)
        out = np.zeros(P.shape)
        out[pos] = (ra[pos] - stats.rankdata(P[pos], axis=0)) / n0
        out[neg] = 1.0 - (ra[neg] - stats.rankdata(P[neg], axis=0)) / n1
        return out
    ry = stats.rankdata(y)
    ry = (ry - ry.mean()) / ry.std()
    r = stats.rankdata(P, axis=0)
    sd = r.std(0)
    r = (r - r.mean(0)) / np.where(sd > 0, sd, 1)
    rho = (r * ry[:, None]).mean(0)
    return r * ry[:, None] - 0.5 * rho[None, :] * (r ** 2 + ry[:, None] ** 2) + rho[None, :]


def influence_se(y, D, kind):
    """Standard error of a difference from its per-person contributions D (n,)."""
    y, D = np.asarray(y), np.asarray(D, float)
    if kind == "binary":
        a, b = D[y == 1], D[y == 0]
        return float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return float(np.sqrt(D.var(ddof=1) / len(D)))


# ======================================================================================================== inference over shared maps
def global_map_test(T0, TB, clusters):
    """Exact test over datasets that share the alternative maps.
    T0: (D,) statistic of the true map in every dataset; TB: (D, B) statistic of map b in every dataset; clusters: datasets of
    one cluster share weight 1. Each dataset is standardised over all B + 1 maps, the cluster-weighted sum is the statistic."""
    T0, TB = np.asarray(T0, float), np.asarray(TB, float)
    ok = np.isfinite(T0) & (np.isfinite(TB).mean(1) > 0.99) if len(T0) else np.zeros(0, bool)
    if not ok.any():
        return dict(p=np.nan, z=np.nan, n_datasets=0, n_maps=0)
    A = np.column_stack([T0[ok], TB[ok]])
    med = np.nanmean(A, axis=1, keepdims=True)
    A = np.where(np.isfinite(A), A, med)
    sd = A.std(1, keepdims=True)
    keep = sd[:, 0] > 1e-12
    if not keep.any():
        return dict(p=np.nan, z=np.nan, n_datasets=0, n_maps=0)
    Z = (A[keep] - A[keep].mean(1, keepdims=True)) / sd[keep]
    cl = np.asarray(clusters)[ok][keep]
    w = np.array([1.0 / (cl == c).sum() for c in cl])
    s = w @ Z
    b = s[1:]
    return dict(p=float((1 + (b >= s[0] - 1e-12).sum()) / (1 + len(b))), z=float((s[0] - b.mean()) / b.std()) if b.std() > 0 else np.nan,
                n_datasets=int(keep.sum()), n_clusters=int(len(set(cl))), n_maps=int(len(b)))


def map_p(t0, tb):
    tb = np.asarray(tb, float)
    tb = tb[np.isfinite(tb)]
    if not np.isfinite(t0) or len(tb) < 10:
        return np.nan, np.nan
    sd = tb.std()
    return float((1 + (tb >= t0 - 1e-12).sum()) / (1 + len(tb))), float((t0 - tb.mean()) / sd) if sd > 0 else np.nan


def random_effects(d, se, clusters=None):
    """Paule-Mandel random-effects mean with the Hartung-Knapp interval; with clusters, datasets of a cluster are first
    averaged (inverse variance) and the cluster's variance is not allowed to fall below the smallest member's variance,
    which is conservative when members share people."""
    d, se = np.asarray(d, float), np.asarray(se, float)
    ok = np.isfinite(d) & np.isfinite(se) & (se > 0)
    d, v = d[ok], se[ok] ** 2
    if clusters is not None and len(d):
        c = np.asarray(clusters)[ok]
        dd, vv = [], []
        for u in dict.fromkeys(c):
            m = c == u
            iw = 1 / v[m]
            dd.append((d[m] * iw).sum() / iw.sum())
            vv.append(max(1 / iw.sum(), v[m].min()))
        d, v = np.array(dd), np.array(vv)
    k = len(d)
    if k == 0:
        return dict(k=0, mean=np.nan, low=np.nan, high=np.nan, p=np.nan, tau2=np.nan, i2=np.nan)
    if k == 1:
        s = np.sqrt(v[0])
        return dict(k=1, mean=float(d[0]), low=float(d[0] - 1.96 * s), high=float(d[0] + 1.96 * s), p=float(2 * stats.norm.sf(abs(d[0]) / s)),
                    tau2=0.0, i2=0.0)

    def q(t):
        w = 1 / (v + t)
        return (w * (d - (w * d).sum() / w.sum()) ** 2).sum() - (k - 1)
    lo, hi = 0.0, 1.0
    if q(0.0) <= 0:
        t2 = 0.0
    else:
        while q(hi) > 0 and hi < 1e4:
            hi *= 2
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if q(mid) > 0 else (lo, mid)
        t2 = 0.5 * (lo + hi)
    w = 1 / (v + t2)
    m = (w * d).sum() / w.sum()
    few = k < 4                                # the Hartung-Knapp interval is not usable with two or three cohorts: normal interval
    s = np.sqrt((1.0 if few else max((w * (d - m) ** 2).sum() / (k - 1), 1.0)) / w.sum())
    tq = 1.96 if few else stats.t.ppf(0.975, k - 1)
    w0 = 1 / v
    Q = (w0 * (d - (w0 * d).sum() / w0.sum()) ** 2).sum()
    return dict(k=k, mean=float(m), low=float(m - tq * s), high=float(m + tq * s), p=float(2 * (stats.norm.sf(abs(m) / s) if few else stats.t.sf(abs(m) / s, k - 1))), tau2=float(t2),
                i2=float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0)


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ix = np.where(np.isfinite(p))[0]
    o = ix[np.argsort(p[ix])]
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(o) - r) * p[i]))
        out[i] = run
    return out


def bh(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    if not len(q):
        return out
    o = np.argsort(q)
    r = q[o] * len(q) / np.arange(1, len(q) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    z = np.empty(len(q))
    z[o] = np.minimum(r, 1)
    out[ok] = z
    return out


# ======================================================================================================== functional convergence
def target_profile(W):
    """Degree-corrected target profile of every miRNA: Pearson residuals of W (what a miRNA targets more than expected from its number
    of targets and the pathway's size), centred and scaled to unit length per miRNA. Hub miRNAs and large pathways lose their
    built-in advantage."""
    W = np.asarray(W, float)
    tot = W.sum()
    ex = np.outer(W.sum(1), W.sum(0)) / tot if tot > 0 else np.zeros_like(W)
    E = np.where(ex > 0, (W - ex) / np.sqrt(np.where(ex > 0, ex, 1)), 0.0)
    E = E - E.mean(1, keepdims=True)
    nrm = np.sqrt((E ** 2).sum(1))
    return E / np.where(nrm > 1e-12, nrm, np.inf)[:, None]


def target_similarity(W):
    """miRNA x miRNA similarity: correlation of the degree-corrected target profiles. Unit diagonal, positive semi-definite."""
    E = target_profile(W)
    R = E @ E.T
    np.fill_diagonal(R, 1.0)
    return R


def corrected_scores(Ztr, Zte, E):
    """Degree-corrected pathway score: sum over miRNAs of the standardised log expression times the degree-corrected target profile.
    Ridge on these scores is the best linear predictor when miRNA effects are shared along targets (the model of convergence_scan with
    rho = 1). One common scale from the training people; differences in spread between pathways carry information and are kept."""
    a = Ztr @ E
    s = np.sqrt(max(float(a.var(0).mean()), 1e-300))
    return a / s, (Zte @ E) / s


H_GRID = np.r_[0.0, np.linspace(0.01, 0.95, 48), 0.97, 0.985]
RHO_GRID = np.round(np.arange(0.0, 1.01, 0.1), 2)


def reml_setup(Z, y, C=None):
    """Covariates and intercept projected out once."""
    n = len(y)
    Q = np.column_stack([np.ones(n)] + ([C] if C is not None and np.size(C) else []))
    Q, r = np.linalg.qr(Q)
    Q = Q[:, np.abs(np.diag(r)) > 1e-8]
    Zp = Z - Q @ (Q.T @ Z)
    yp = np.asarray(y, float) - Q @ (Q.T @ np.asarray(y, float))
    s = yp.std()
    yp = yp / (s if s > 0 else 1.0)
    return dict(G=Zp.T @ Zp, g=Zp.T @ yp, yy=float(yp @ yp), n=n, q=Q.shape[1], m=Z.shape[1])


def reml_profile(P, M):
    """Restricted log-likelihood of y = C b + Z u + e, u ~ N(0, s2 h M / c), e ~ N(0, s2 (1 - h)), maximised over h.
    M: miRNA x miRNA covariance of the effects. -> (log-likelihood, h)"""
    m, n, q = P["m"], P["n"], P["q"]
    c = max((P["G"] * M).sum() / n, 1e-12)
    L = np.linalg.cholesky(M + 1e-6 * np.eye(m))
    H = L.T @ P["G"] @ L / c
    d, V = np.linalg.eigh(H)
    keep = d > 1e-8 * max(d.max(), 1e-12)
    d = d[keep]
    u = (V[:, keep].T @ (L.T @ P["g"])) / np.sqrt(c * d)
    k = n - q
    if len(d) > k:
        d, u = d[-k:], u[-k:]
    rest = max(P["yy"] - float(u @ u), 1e-10)
    v = H_GRID[:, None] * d[None, :] + (1 - H_GRID)[:, None]
    s2 = ((u ** 2)[None, :] / v).sum(1) + rest / (1 - H_GRID)
    ll = -0.5 * (k * np.log(s2 / k) + np.log(v).sum(1) + (k - len(d)) * np.log(1 - H_GRID))
    i = int(np.argmax(ll))
    return float(ll[i]), float(H_GRID[i]), float(ll[0])


def convergence_scan(P, R, rhos=RHO_GRID, base=None):
    """Profile over rho of u ~ N(0, (1 - rho) I + rho R): does sharing targets make miRNA effects similar, given co-expression
    (which is in Z)? -> dict(llr against rho = 0, rho, h at the optimum, h at rho = 0)"""
    I = np.eye(P["m"])
    ll0, h0, llnull = base if base is not None else reml_profile(P, I)
    best = (ll0, 0.0, h0)
    for r in rhos:
        if r == 0:
            continue
        ll, h, _ = reml_profile(P, (1 - r) * I + r * R)
        if ll > best[0]:
            best = (ll, float(r), h)
    return dict(llr=2 * (best[0] - ll0), rho=best[1], h=best[2], h0=h0, llr_mirna=2 * (ll0 - llnull))


def partial_z(X, y, C=None):
    """z of the partial correlation of every column of X with y given C."""
    n = len(y)
    Q = np.column_stack([np.ones(n)] + ([C] if C is not None and np.size(C) else []))
    Q, r = np.linalg.qr(Q)
    Q = Q[:, np.abs(np.diag(r)) > 1e-8]
    Xr = X - Q @ (Q.T @ X)
    yr = y - Q @ (Q.T @ y)
    den = np.sqrt((Xr ** 2).sum(0) * (yr ** 2).sum())
    ok = den > 1e-12
    rr = np.where(ok, (Xr.T @ yr) / np.where(ok, den, 1), np.nan)
    return np.arctanh(np.clip(rr, -0.999999, 0.999999)) * np.sqrt(max(n - Q.shape[1] - 2, 1))


def functional_replication(z1, z2, R, exclude, C=None):
    """Is the effect of miRNA i in cohort 1 predicted by the effects, in cohort 2, of OTHER miRNAs with similar targets?
    exclude: pairs that may not contribute (same miRNA, family, cluster, strong co-expression). C: co-expression matrix; then the
    partial rank correlation given the co-expression-based prediction is returned as well. Both directions are averaged."""
    out, par = [], []
    for a, b in ((z1, z2), (z2, z1)):
        b = np.where(np.isfinite(b), b, 0.0)
        b = b - b.mean()
        K = np.where(exclude, 0.0, R)
        w = np.abs(K).sum(1)
        pr = (K @ b) / np.where(w > 0, w, np.inf)
        ok = np.isfinite(a) & (w > 0)
        if ok.sum() < 20 or np.std(pr[ok]) == 0:
            return np.nan, np.nan
        ra, rp = stats.rankdata(a[ok]), stats.rankdata(pr[ok])
        r = np.corrcoef(ra, rp)[0, 1]
        out.append(r)
        if C is not None:
            Kc = np.where(exclude, 0.0, C)
            wc = np.abs(Kc).sum(1)
            pc = ((Kc @ b) / np.where(wc > 0, wc, np.inf))[ok]
            rc = stats.rankdata(pc)
            r1, r2 = np.corrcoef(ra, rc)[0, 1], np.corrcoef(rp, rc)[0, 1]
            den = np.sqrt(max((1 - r1 ** 2) * (1 - r2 ** 2), 1e-12))
            par.append((r - r1 * r2) / den)
    return float(np.mean(out)), float(np.mean(par)) if par else np.nan


# ======================================================================================================== learning curves
def monotone(v):
    """Isotonic (non-decreasing) fit, equal weights."""
    v = [float(x) for x in v]
    blocks = [[x, 1] for x in v]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-15:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.array([x for x, k in blocks for _ in range(k)])


def equivalent_n(ns, ref, value):
    """Training size at which the reference learning curve reaches `value` (log2 interpolation on the isotonic curve).
    -> (size, 'exact' | 'below smallest' | 'above largest')"""
    ns, m = np.asarray(ns, float), monotone(ref)
    if value <= m[0]:
        return float(ns[0]), "below smallest"
    if value > m[-1]:
        return float(ns[-1]), "above largest"
    i = int(np.searchsorted(m, value, side="left"))
    if m[i] == m[i - 1]:
        return float(ns[i]), "exact"
    f = (value - m[i - 1]) / (m[i] - m[i - 1])
    return float(2 ** (np.log2(ns[i - 1]) + f * (np.log2(ns[i]) - np.log2(ns[i - 1])))), "exact"


# ======================================================================================================== clinical utility
def platt(s_train, y_train, s_test):
    """Probability from a score: logistic calibration fitted on leave-one-out training scores (Newton, tiny ridge)."""
    m, sd = np.mean(s_train), np.std(s_train)
    sd = sd if sd > 0 else 1.0
    X = np.column_stack([np.ones(len(s_train)), (s_train - m) / sd])
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-3 * np.eye(2)
        st = np.linalg.solve(H, X.T @ (y_train - p) - 1e-3 * b)
        b = b + st
        if np.abs(st).max() < 1e-9:
            break
    return 1 / (1 + np.exp(-np.clip(b[0] + b[1] * (s_test - m) / sd, -30, 30)))


def net_benefit(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    hi = p >= thr
    return float((hi & (y == 1)).sum() / n - (hi & (y == 0)).sum() / n * thr / (1 - thr))


def calibration(y, p):
    """Calibration intercept (calibration in the large), slope and Brier score of predicted probabilities."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p))

    def newton(X, off):
        b = np.zeros(X.shape[1])
        for _ in range(60):
            q = 1 / (1 + np.exp(-np.clip(X @ b + off, -30, 30)))
            H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(X.shape[1])
            st = np.linalg.solve(H, X.T @ (y - q))
            b = b + st
            if np.abs(st).max() < 1e-9:
                break
        return b
    o = np.ones((len(y), 1))
    return dict(calibration_intercept=float(newton(o, lo)[0]), calibration_slope=float(newton(np.column_stack([o, lo]), np.zeros(len(y)))[1]),
                brier=float(np.mean((p - y) ** 2)), brier_prevalence_only=float(np.mean((y.mean() - y) ** 2)))


def matched_pairs(y, age, sex, caliper=2.0, seed=0):
    """1:1 nearest-age matching of cases to controls of the same sex, without replacement (random case order)."""
    rng = np.random.default_rng(seed)
    y, age, sex = np.asarray(y), np.asarray(age, float), np.asarray(sex)
    free = {s: list(np.where((y == 0) & (sex == s) & np.isfinite(age))[0]) for s in np.unique(sex)}
    out = []
    for i in rng.permutation(np.where((y == 1) & np.isfinite(age))[0]):
        c = free.get(sex[i], [])
        if not c:
            continue
        k = int(np.argmin(np.abs(age[c] - age[i])))
        if abs(age[c[k]] - age[i]) <= caliper:
            out.append((i, c.pop(k)))
    return np.array(out, int).reshape(-1, 2)
