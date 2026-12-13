"""Step 6 pre-check: time one fitness evaluation and one full BGWO outer fold.
Fitness: F = 1*(1 - BA_target) + 0.05*(k/60) + 0.5*max(0, BA_session,within - 0.5)
  BA_target: 5-fold participant-grouped inner CV on the outer-training participants, cached LDA(OAS).
  BA_session,within: per inner-training participant, 5 contiguous chunks per session; averaged over
  chunk folds, then over the inner-training participants of each inner fold, then over inner folds.
  A participant's within-session BA does not depend on the inner fold, so it is computed once per
  participant and averaged with the inner-fold weights (identical result).
BGWO: 20 wolves, 50 iterations, sigmoid transfer, seed 0 -> 1,000 evaluations.
Usage: python step6_timing.py [outer_fold] [--full]   (without --full only per-evaluation timing runs)
Writes progress to stdout; timing only, no result is used for any decision."""
import os, sys, time
import numpy as np, pandas as pd
from scipy import linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.covariance import OAS
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
N_OUTER, N_INNER, N_CHUNKS, SEED = 10, 5, 5, 0
ALPHA, BETA, GAMMA = 1.0, 0.05, 0.5
N_WOLVES, N_ITER = 20, 50
FOLD = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
FULL = "--full" in sys.argv
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f} s] {m}", flush=True)

# ---- data (identical to step5_baselines.py)
z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
meta = meta[sel].reset_index(drop=True)
y = (meta.window.values == "maintenance").astype(int)
sess = (meta.session.values == "stick").astype(int)
part = meta.participant.values
names = z["feature_names"]
CH = list(dict.fromkeys(n.split("|")[0] for n in names))
X = z["X"][sel].astype(np.float64)
for p in np.unique(part):
    m = part == p; mu, sd = X[m].mean(0), X[m].std(0); X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
CHIDX = [np.array([i for i, n in enumerate(names) if n.split("|")[0] == c]) for c in CH]
subs = np.unique(part)
fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(subs)), groups=subs)):
    for s in subs[te]: fold_of[s] = f
fold = np.array([fold_of[p] for p in part])


class ClassStats:   # copied from step5_baselines.py (verified there against sklearn)
    def __init__(self, X, yy):
        self.n = np.array([(yy == c).sum() for c in (0, 1)]); self.priors = self.n / self.n.sum()
        self.means = np.stack([X[yy == c].mean(0) for c in (0, 1)])
        self.S = [np.cov(X[yy == c], rowvar=False, bias=True) for c in (0, 1)]
    @staticmethod
    def _oas(S, n):
        p = S.shape[0]
        if p == 1: return S
        alpha, mu = np.mean(S ** 2), np.trace(S) / p
        num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
        sh = 1.0 if den == 0 else min(num / den, 1.0)
        out = (1 - sh) * S; out.flat[:: p + 1] += sh * mu; return out
    def fit(self, idx):
        cov = sum(pr * self._oas(S[np.ix_(idx, idx)], n) for pr, S, n in zip(self.priors, self.S, self.n))
        M = self.means[:, idx]; coef = linalg.lstsq(cov, M.T)[0].T
        icpt = -0.5 * np.diag(M @ coef.T) + np.log(self.priors)
        return coef[1] - coef[0], icpt[1] - icpt[0]


# ---- caches for one outer fold (outer-training participants only)
otr = np.where(fold != FOLD)[0]
otr_subs = np.unique(part[otr])
inner = list(GroupKFold(N_INNER, shuffle=True, random_state=SEED).split(otr, groups=part[otr]))
tgt = [(ClassStats(X[otr[a]], y[otr[a]]), X[otr[b]], y[otr[b]], part[otr[b]]) for a, b in inner]
sess_cache = {}
for p in otr_subs:
    m = np.where(part == p)[0]; chunk = np.zeros(len(m), int)
    cue = meta.cue_sample.values[m]
    for s in (0, 1):
        ms = np.where(sess[m] == s)[0]
        for i, tset in enumerate(np.array_split(np.unique(cue[ms]), N_CHUNKS)):
            chunk[ms[np.isin(cue[ms], tset)]] = i
    sess_cache[p] = [(ClassStats(X[m[chunk != i]], sess[m[chunk != i]]), X[m[chunk == i]], sess[m[chunk == i]]) for i in range(N_CHUNKS)]
# weight of each participant in "mean over inner-train participants, then over inner folds"
wpart = {p: 0.0 for p in otr_subs}
for a, _ in inner:
    ps = np.unique(part[otr[a]])
    for p in ps: wpart[p] += 1.0 / (len(ps) * N_INNER)
log(f"outer fold {FOLD}: {len(otr_subs)} training participants, caches built")


def fitness(bits):
    ch = np.where(bits)[0]
    if len(ch) == 0: return np.inf
    idx = np.sort(np.concatenate([CHIDX[c] for c in ch]))
    bas = []
    for cs, Xte, yte, pte in tgt:                        # target BA: pooled over the inner-test windows... per participant mean
        w, b = cs.fit(idx); pr = (Xte[:, idx] @ w + b > 0).astype(int)
        bas.append(np.mean([balanced_accuracy_score(yte[pte == q], pr[pte == q]) for q in np.unique(pte)]))
    ba_t = np.mean(bas)
    ba_s = 0.0
    for p, folds in sess_cache.items():
        v = []
        for cs, Xte, ste in folds:
            w, b = cs.fit(idx); v.append(balanced_accuracy_score(ste, (Xte[:, idx] @ w + b > 0).astype(int)))
        ba_s += wpart[p] * np.mean(v)
    return ALPHA * (1 - ba_t) + BETA * len(ch) / 60 + GAMMA * max(0.0, ba_s - 0.5)


# ---- verify cached LDA against sklearn on this fold's first inner fold and one session chunk
rng = np.random.default_rng(1)
idx = np.sort(np.concatenate([CHIDX[c] for c in rng.choice(60, 20, replace=False)]))
a, b = inner[0]; w, b0 = tgt[0][0].fit(idx)
sk = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS()).fit(X[otr[a]][:, idx], y[otr[a]])
agree_t = np.mean(((X[otr[b]][:, idx] @ w + b0) > 0).astype(int) == sk.predict(X[otr[b]][:, idx]))
p0 = otr_subs[0]; cs, Xte, ste = sess_cache[p0][0]; w, b0 = cs.fit(idx)
m = np.where(part == p0)[0]
log(f"cached-LDA check (k=20): target prediction agreement {agree_t:.6f}")

# ---- per-evaluation timing at several subset sizes
for k in [5, 15, 30, 45, 60]:
    ts = []
    for r in range(5):
        bits = np.zeros(60, bool); bits[rng.choice(60, k, replace=False)] = True
        t = time.perf_counter(); fitness(bits); ts.append(time.perf_counter() - t)
    log(f"fitness eval k={k:2d}: median {np.median(ts):.3f} s (min {min(ts):.3f}, max {max(ts):.3f}) over 5")

if not FULL:
    sys.exit()

# ---- BGWO, one full outer fold (1,000 evaluations)
rng = np.random.default_rng(SEED + FOLD)
pos = rng.random((N_WOLVES, 60)) < 0.5
fit = np.array([fitness(b) for b in pos]); n_eval = N_WOLVES
log(f"BGWO init: best F {fit.min():.4f}")
for it in range(1, N_ITER):
    order = np.argsort(fit); leaders = pos[order[:3]].astype(float)
    a = 2 - 2 * it / (N_ITER - 1)
    for i in range(N_WOLVES):
        xs = []
        for L in leaders:
            A = 2 * a * rng.random(60) - a; Cc = 2 * rng.random(60)
            xs.append(L - A * np.abs(Cc * L - pos[i]))
        xm = np.mean(xs, 0)
        pos[i] = rng.random(60) < 1 / (1 + np.exp(-10 * (xm - 0.5)))
        fit[i] = fitness(pos[i]); n_eval += 1
    if it % 5 == 0 or it == N_ITER - 1:
        log(f"BGWO iter {it + 1}/{N_ITER}: evals {n_eval}, best F {fit.min():.4f}, k_best {int(pos[np.argmin(fit)].sum())}")
# final refit on all outer-training participants and test (as Step 6 will)
best = np.sort(np.concatenate([CHIDX[c] for c in np.where(pos[np.argmin(fit)])[0]]))
cs = ClassStats(X[otr], y[otr]); w, b = cs.fit(best)
log(f"outer fold {FOLD} done: {n_eval} evaluations, total wall time {time.time() - T0:.0f} s")
