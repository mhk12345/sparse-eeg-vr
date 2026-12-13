"""Shared statistics for steps 6f–6o: t-based CI, Holm, Wilcoxon with matched-pairs rank-biserial, Kuncheva (Lustgarten)."""
import itertools
import numpy as np
from scipy import stats


def ci(v):
    v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
    return adj


TIE_TOL = 1e-9   # |a - b| below this is a tie (floating-point noise; real BA differences are >= ~1e-5)


def pdiff(a, b):
    """Paired differences a - b with floating-point ties (|d| < TIE_TOL) set to exactly 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return np.where(np.abs(d) < TIE_TOL, 0.0, d)


def wilcox_p(a, b):
    """Two-sided Wilcoxon signed-rank p on pdiff(a, b), scipy defaults: zero_method='wilcox' (zero differences
    dropped), no continuity correction; method 'auto' = exact null if n <= 50 and no zero or tied |d|, else normal
    approximation (tie-corrected variance)."""
    return float(stats.wilcoxon(pdiff(a, b)).pvalue)


def rank_biserial(a, b):
    """Matched-pairs rank-biserial r = (W+ - W-) / (W+ + W-), zero differences dropped (as wilcox_p)."""
    d = pdiff(a, b); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d)); wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def wilcox(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = pdiff(a, b)
    return dict(diff_mean=float((a - b).mean()), n_higher=int((d > 0).sum()), n_lower=int((d < 0).sum()),
                n_tied=int((d == 0).sum()), p_wilcoxon=wilcox_p(a, b), r_rb=rank_biserial(a, b))


def kuncheva(sets, n=60):
    vals = []
    for A, B in itertools.combinations([set(s) for s in sets], 2):
        ka, kb, r = len(A), len(B), len(A & B)
        vals.append((r - ka * kb / n) / (min(ka, kb) - max(0, ka + kb - n)))
    return float(np.mean(vals)), vals
