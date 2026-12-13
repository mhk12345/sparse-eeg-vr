"""Step 6 (job B): BGWO and GA channel selection under nested 10-fold participant-grouped CV.

Pre-registered grid (9 configurations x 10 outer folds = 90 runs):
  bgwo_default, ga_default            main features (540), alpha=1, beta=0.05, gamma=0.5
  bgwo_g0, bgwo_g0.25, bgwo_g1        main, gamma in {0, 0.25, 1}, beta=0.05      (gamma=0: confound-unaware control)
  bgwo_b0, bgwo_b0.1                  main, beta in {0, 0.1}, gamma=0.5
  bgwo_default_nodg, ga_default_nodg  no delta/gamma features (420), default weights
Fitness on outer-training participants only:
  F = alpha*(1 - BA_target) + beta*k/60 + gamma*max(0, BA_session_within - 0.5)
  BA_target: inner GroupKFold(5, shuffle, seed 0); per inner fold, mean of per-participant BA over the inner-test
             participants; then mean over inner folds.
  BA_session_within: every outer-training participant, 5 contiguous chunks per session; mean over chunk folds,
             then over inner-training participants of each inner fold, then over inner folds (computed as a weighted
             participant mean, which is identical). Computed for every evaluation, except when gamma = 0, where it is
             computed for the final subset only (it cannot affect the search).
  The no-delta/gamma set uses the main-set caches sliced to its columns (z-scoring is per column, so identical).
  LDA(OAS) via cached class statistics (verified against sklearn at start).
Optimisers, budget 1,000 fitness evaluations each (20 x 50; repeated bitstrings are memoised but still counted):
  BGWO: 20 wolves, 50 iterations, BGWO2 update (mean of the three leader-guided positions), sigmoid transfer
        1/(1+exp(-10(x-0.5))), stochastic binarisation; alpha/beta/delta = best three found so far.
  GA:   population 20, 50 generations, tournament 3, uniform crossover p=0.8, bit-flip p=1/60, elitism 2.
  Seed: default_rng(fold) for every configuration (common random numbers across configurations).
Final: the best subset is refitted with sklearn LDA(OAS) on all outer-training windows and tested on the outer-test
participants (BA, macro F1 per participant); session BA of the final subset within (5 chunks) and across participants.

Outputs: cache/step6/<config>_fold<f>.json (resumable), step6_runs.csv, step6_per_participant.csv,
         step6_convergence.csv; progress in step6_run.log
Usage:   python step6_selection.py [n_workers]
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from scipy import linalg
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/cache/step6"
N_OUTER, N_INNER, N_CHUNKS, SEED = 10, 5, 5, 0
N_POP, N_ITER = 20, 50
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

CONFIGS = {  # name: (algorithm, feature set, alpha, beta, gamma)
    "bgwo_b0": ("bgwo", "main", 1, 0.0, 0.5),
    "bgwo_g0": ("bgwo", "main", 1, 0.05, 0.0),
    "bgwo_default": ("bgwo", "main", 1, 0.05, 0.5),
    "ga_default": ("ga", "main", 1, 0.05, 0.5),
    "bgwo_g0.25": ("bgwo", "main", 1, 0.05, 0.25),
    "bgwo_g1": ("bgwo", "main", 1, 0.05, 1.0),
    "bgwo_b0.1": ("bgwo", "main", 1, 0.1, 0.5),
    "bgwo_default_nodg": ("bgwo", "no_delta_gamma", 1, 0.05, 0.5),
    "ga_default_nodg": ("ga", "no_delta_gamma", 1, 0.05, 0.5),
}

# ---------------------------------------------------------------- data (as step5_baselines.py)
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
CHIDX = {"main": [np.array([i for i, n in enumerate(names) if n.split("|")[0] == c]) for c in CH],
         "no_delta_gamma": [np.array([i for i, n in enumerate(names) if n.split("|")[0] == c
                                      and n.split("|")[1] not in ("delta", "gamma")]) for c in CH]}
subs = np.unique(part); fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(subs)), groups=subs)):
    for s in subs[te]: fold_of[s] = f
fold = np.array([fold_of[p] for p in part])
lda = lambda: LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())


class ClassStats:   # as step5_baselines.py (verified there against sklearn)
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


def chunks_of(p):
    """5 contiguous chunks per session, in trial order, for participant p (as step5 session decodability)."""
    m = np.where(part == p)[0]; chunk = np.zeros(len(m), int); cue = meta.cue_sample.values[m]
    for s in (0, 1):
        ms = np.where(sess[m] == s)[0]
        for i, tset in enumerate(np.array_split(np.unique(cue[ms]), N_CHUNKS)):
            chunk[ms[np.isin(cue[ms], tset)]] = i
    return m, chunk


# Session caches are within-participant, so identical in every outer fold: built once, shared with workers by fork.
SESS = {}
for p in subs:
    m, chunk = chunks_of(p)
    SESS[p] = [(ClassStats(X[m[chunk != i]], sess[m[chunk != i]]), X[m[chunk == i]], sess[m[chunk == i]]) for i in range(N_CHUNKS)]


def session_within(p, idx):
    v = []
    for cs, Xte, ste in SESS[p]:
        w, b = cs.fit(idx); v.append(balanced_accuracy_score(ste, (Xte[:, idx] @ w + b > 0).astype(int)))
    return float(np.mean(v))


def run(task):
    name, f = task
    out = f"{OUT}/{name}_fold{f}.json"
    if os.path.exists(out):
        return name, f, json.load(open(out)), True
    algo, fset, A, B, G = CONFIGS[name]
    t0 = time.time()
    otr = np.where(fold != f)[0]; ote = np.where(fold == f)[0]
    otr_subs = np.unique(part[otr])
    inner = list(GroupKFold(N_INNER, shuffle=True, random_state=SEED).split(otr, groups=part[otr]))
    tgt = [(ClassStats(X[otr[a]], y[otr[a]]), X[otr[b]], y[otr[b]], part[otr[b]]) for a, b in inner]
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        ps = np.unique(part[otr[a]])
        for p in ps: wpart[p] += 1.0 / (len(ps) * N_INNER)
    chidx = CHIDX[fset]
    memo = {}

    def components(bits, with_session=True):
        ch = np.where(bits)[0]
        idx = np.sort(np.concatenate([chidx[c] for c in ch]))
        bas = []
        for cs, Xte, yte, pte in tgt:
            w, b = cs.fit(idx); pr = (Xte[:, idx] @ w + b > 0).astype(int)
            bas.append(np.mean([balanced_accuracy_score(yte[pte == q], pr[pte == q]) for q in np.unique(pte)]))
        ba_s = sum(wpart[p] * session_within(p, idx) for p in otr_subs) if with_session else np.nan
        return float(np.mean(bas)), float(ba_s)

    def fitness(bits):
        key = np.packbits(bits).tobytes()
        if key not in memo:
            k = int(bits.sum())
            if k == 0:
                memo[key] = (np.inf, np.nan, np.nan)
            else:
                ba_t, ba_s = components(bits, with_session=G > 0)
                pen = G * max(0.0, ba_s - 0.5) if G > 0 else 0.0
                memo[key] = (A * (1 - ba_t) + B * k / 60 + pen, ba_t, ba_s)
        return memo[key][0]

    rng = np.random.default_rng(f)
    curve, n_eval = [], 0
    pop = rng.random((N_POP, 60)) < 0.5
    fit = np.array([fitness(b) for b in pop]); n_eval += N_POP
    best_bits, best_f = pop[np.argmin(fit)].copy(), fit.min()
    if algo == "bgwo":
        arch = sorted(zip(fit, range(N_POP)))[:3]
        leaders = [pop[i].copy() for _, i in arch]; lf = [v for v, _ in arch]
        def update_leaders(cands):
            nonlocal leaders, lf
            allc = list(zip(lf, [l.tobytes() for l in leaders], leaders)) + cands
            seen, nl, nf = set(), [], []
            for v, key, b in sorted(allc, key=lambda t: t[0]):
                if key in seen: continue
                seen.add(key); nl.append(b.copy()); nf.append(v)
                if len(nl) == 3: break
            leaders, lf = nl, nf
        curve.append(lf[0])
        for it in range(1, N_ITER):
            a = 2 - 2 * it / (N_ITER - 1)
            L = np.array(leaders, float)
            for i in range(N_POP):
                xs = [L[j] - (2 * a * rng.random(60) - a) * np.abs(2 * rng.random(60) * L[j] - pop[i]) for j in range(3)]
                pop[i] = rng.random(60) < 1 / (1 + np.exp(-10 * (np.mean(xs, 0) - 0.5)))
                fit[i] = fitness(pop[i]); n_eval += 1
            update_leaders([(fit[i], pop[i].tobytes(), pop[i]) for i in range(N_POP)])
            curve.append(lf[0])
        best_bits, best_f = leaders[0], lf[0]
    else:
        curve.append(best_f)
        for g in range(1, N_ITER):
            order = np.argsort(fit); new = [pop[order[0]].copy(), pop[order[1]].copy()]
            def tour():
                c = rng.choice(N_POP, 3, replace=False); return pop[c[np.argmin(fit[c])]]
            while len(new) < N_POP:
                p1, p2 = tour(), tour()
                if rng.random() < 0.8:
                    m = rng.random(60) < 0.5; c1, c2 = np.where(m, p1, p2), np.where(m, p2, p1)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                for c in (c1, c2):
                    if len(new) < N_POP:
                        new.append(c ^ (rng.random(60) < 1 / 60))
            pop = np.array(new); fit = np.array([fitness(b) for b in pop]); n_eval += N_POP
            if fit.min() < best_f: best_f, best_bits = fit.min(), pop[np.argmin(fit)].copy()
            curve.append(best_f)
    assert n_eval == N_POP * N_ITER
    ba_t, ba_s = memo[np.packbits(best_bits).tobytes()][1:]
    if G == 0:
        _, ba_s = components(best_bits, True)
    ch = np.where(best_bits)[0]; idx = np.sort(np.concatenate([chidx[c] for c in ch]))
    # outer test
    pred = lda().fit(X[otr][:, idx], y[otr]).predict(X[ote][:, idx])
    pp = {}
    for p in np.unique(part[ote]):
        m = part[ote] == p
        pp[p] = dict(ba=balanced_accuracy_score(y[ote][m], pred[m]), f1=f1_score(y[ote][m], pred[m], average="macro"),
                     session_ba_within=session_within(p, idx))
    spred = lda().fit(X[otr][:, idx], sess[otr]).predict(X[ote][:, idx])
    for p in pp:
        m = part[ote] == p; pp[p]["session_ba_across"] = balanced_accuracy_score(sess[ote][m], spred[m])
    res = dict(config=name, algorithm=algo, feature_set=fset, alpha=A, beta=B, gamma=G, fold=f,
               channels=[CH[c] for c in ch], k=int(len(ch)), F=float(best_f), BA_target_inner=ba_t,
               BA_session_within_inner=ba_s, n_eval=n_eval, n_unique_eval=len(memo), curve=[float(c) for c in curve],
               test_ba_mean=float(np.mean([v["ba"] for v in pp.values()])), per_participant=pp, seconds=time.time() - t0)
    json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    return name, f, res, False


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    log(f"windows {len(y)}, participants {len(subs)}, workers {N_WORKERS} (BLAS 1 thread each), "
        f"configs {len(CONFIGS)} x folds {N_OUTER} = {len(CONFIGS) * N_OUTER} runs; session caches built")
    # cached-LDA check against sklearn (fold 0, first inner fold, both feature sets)
    otr = np.where(fold != 0)[0]
    a, b = next(GroupKFold(N_INNER, shuffle=True, random_state=SEED).split(otr, groups=part[otr]))
    cs = ClassStats(X[otr[a]], y[otr[a]]); rng = np.random.default_rng(1); agree = []
    for fs in CHIDX:
        for k in (1, 7, 30, 60):
            idx = np.sort(np.concatenate([CHIDX[fs][c] for c in rng.choice(60, k, replace=False)]))
            w, b0 = cs.fit(idx)
            agree.append(np.mean(((X[otr[b]][:, idx] @ w + b0) > 0).astype(int) == lda().fit(X[otr[a]][:, idx], y[otr[a]]).predict(X[otr[b]][:, idx])))
    log(f"cached-LDA vs sklearn (fold 0, inner fold 0, 8 subsets): min prediction agreement {min(agree):.6f}")
    assert min(agree) == 1.0
    tasks = [(n, f) for n in CONFIGS for f in range(N_OUTER)]
    done = 0
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for name, f, r, cached in pool.imap_unordered(run, tasks):
            done += 1
            log(f"[{done}/{len(tasks)}] {name} fold {f}{' (cached)' if cached else ''}: k={r['k']} F={r['F']:.4f} "
                f"BA_target={r['BA_target_inner']:.4f} BA_session_within={r['BA_session_within_inner']:.4f} "
                f"test BA={r['test_ba_mean']:.4f} unique evals={r['n_unique_eval']} {r['seconds']:.0f} s | "
                f"channels {' '.join(r['channels'])} | curve {' '.join(f'{c:.4f}' for c in r['curve'])}")
    runs, pps, curves = [], [], []
    for n in CONFIGS:
        for f in range(N_OUTER):
            r = json.load(open(f"{OUT}/{n}_fold{f}.json"))
            runs.append({k: (" ".join(v) if k == "channels" else v) for k, v in r.items() if k not in ("curve", "per_participant")})
            pps += [dict(config=n, fold=f, participant=p, **v) for p, v in r["per_participant"].items()]
            curves += [dict(config=n, fold=f, iteration=i, best_F=c) for i, c in enumerate(r["curve"])]
    pd.DataFrame(runs).to_csv(f"{HERE}/step6_runs.csv", index=False)
    pd.DataFrame(pps).to_csv(f"{HERE}/step6_per_participant.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{HERE}/step6_convergence.csv", index=False)
    log("done")
