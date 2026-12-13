"""Step 5: baselines under nested 10-fold participant-grouped CV.

Target: encoding (0) vs maintenance (1) window. Retained windows of the 47 included participants.
Features are z-scored within participant over that participant's retained windows (N1, label-free).
Outer CV: GroupKFold(10, shuffle=True, random_state=0) by participant (same folds for every method).
Every LDA is LDA(solver="lsqr", covariance_estimator=OAS()).

Baselines
  B1  all 60 channels, LDA(OAS)                         feature sets: main, no_delta_gamma, bw8
  B2  Riemannian: OAS window covariances, per-participant recentring, tangent space,
      logistic regression (C in {0.01, 0.1, 1, 10}, inner GroupKFold(5))
  B3  random channel subsets, k = 1..59, 100 draws per k and fold  (main, no_delta_gamma)
  B4  mutual-information channel ranking (training data only), top-k, k = 1..60  (main, no_delta_gamma, bw8)
  B5  EOG-proxy features (F7-F8, Fp2) before ICA and after ICA     (main = 4 Hz, bw8)
B3/B4 are stored as curves over k (balanced accuracy per test participant) so that Step 6 can
read them at the k each metaheuristic selects in each fold.
Also: B1 session decodability (within-participant, 5 contiguous chunks per session; and across
participants), a label-permutation null for B1 (100 permutations, labels swapped within trial pairs),
and a check that the cached-statistics LDA reproduces sklearn LDA(OAS) predictions.

Outputs: step5_per_participant.csv, step5_summary.csv, step5_subset_curves.csv.gz, step5_run.log
Usage:   python step5_baselines.py
"""
import os, sys, time
import numpy as np, pandas as pd
from scipy import linalg, stats
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm

HERE = os.path.dirname(os.path.abspath(__file__))
N_OUTER, N_INNER, SEED = 10, 5, 0
N_RANDOM, N_PERM_LABEL, N_SIGNFLIP = 100, 100, 10_000
N_CHUNKS = 5
C_GRID = [0.01, 0.1, 1, 10]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())


# ---------------------------------------------------------------- data
z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
meta = meta[sel].reset_index(drop=True)
y = (meta.window.values == "maintenance").astype(int)
sess = (meta.session.values == "stick").astype(int)
part = meta.participant.values
names = z["feature_names"]
CH = list(dict.fromkeys(n.split("|")[0] for n in names))
FEATS = list(dict.fromkeys(n.split("|")[1] for n in names))


def zscore_within(X):
    X = X.astype(np.float64).copy()
    for p in np.unique(part):
        m = part == p
        mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
    return X


keep_dg = [i for i, n in enumerate(names) if n.split("|")[1] not in ("delta", "gamma")]
XSETS = {"main": zscore_within(z["X"][sel]),
         "no_delta_gamma": zscore_within(z["X"][sel][:, keep_dg]),
         "bw8": zscore_within(z["X_bw8"][sel])}
FNAMES = {"main": names, "no_delta_gamma": names[keep_dg], "bw8": names}
CHIDX = {k: [np.array([i for i, n in enumerate(v) if n.split("|")[0] == c]) for c in CH] for k, v in FNAMES.items()}
eog_names = z["eog_feature_names"]
EOG = {}
for bw, key in [("main", "X_eog"), ("bw8", "X_eog_bw8")]:
    for v in ["preICA", "postICA"]:
        cols = [i for i, n in enumerate(eog_names) if n.startswith(v)]
        EOG[(bw, v)] = zscore_within(z[key][sel][:, cols])

subs = np.unique(part)
fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(subs)), groups=subs)):
    for s in subs[te]:
        fold_of[s] = f
fold = np.array([fold_of[p] for p in part])
log(f"windows {len(y)} (encoding {int((y == 0).sum())}, maintenance {int((y == 1).sum())}), participants {len(subs)}, "
    f"fold sizes {np.bincount([fold_of[s] for s in subs]).tolist()}")


# ---------------------------------------------------------------- metrics
def per_participant(pred, mask, method, fset, extra=None):
    rows = []
    for p in np.unique(part[mask]):
        m = mask & (part == p)
        rows.append(dict(method=method, feature_set=fset, participant=p, fold=fold_of[p], n_test=int(m.sum()),
                         ba=balanced_accuracy_score(y[m], pred[m]), f1=f1_score(y[m], pred[m], average="macro"), **(extra or {})))
    return rows


def summarise(ba, rng_seed=0):
    ba = np.asarray(ba, float); n = len(ba); d = ba - 0.5
    rng = np.random.default_rng(rng_seed)
    null = (rng.choice([-1, 1], size=(N_SIGNFLIP, n)) * d).mean(1)
    half = stats.t.ppf(0.975, n - 1) * ba.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=ba.mean(), sd=ba.std(ddof=1), ci_low=ba.mean() - half, ci_high=ba.mean() + half,
                p_signflip=(np.sum(null >= d.mean()) + 1) / (N_SIGNFLIP + 1))


# ---------------------------------------------------------------- cached-statistics LDA
class ClassStats:
    """Per-class means and empirical covariances of all features; LDA(OAS) on any column subset
    reproduces sklearn LDA(solver='lsqr', covariance_estimator=OAS()) (per-class OAS, prior-weighted)."""

    def __init__(self, X, yy):
        self.n = np.array([(yy == c).sum() for c in (0, 1)])
        self.priors = self.n / self.n.sum()
        self.means = np.stack([X[yy == c].mean(0) for c in (0, 1)])
        self.S = [np.cov(X[yy == c], rowvar=False, bias=True) for c in (0, 1)]

    @staticmethod
    def _oas(S, n):
        p = S.shape[0]
        if p == 1:
            return S
        alpha, mu = np.mean(S ** 2), np.trace(S) / p
        num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
        sh = 1.0 if den == 0 else min(num / den, 1.0)
        out = (1 - sh) * S
        out.flat[:: p + 1] += sh * mu
        return out

    def fit(self, idx):
        cov = sum(pr * self._oas(S[np.ix_(idx, idx)], n) for pr, S, n in zip(self.priors, self.S, self.n))
        M = self.means[:, idx]
        coef = linalg.lstsq(cov, M.T)[0].T
        icpt = -0.5 * np.diag(M @ coef.T) + np.log(self.priors)
        return coef[1] - coef[0], icpt[1] - icpt[0]


rows, curve_rows, summ = [], [], []

# ---------------------------------------------------------------- B1 all channels
for fset, X in XSETS.items():
    pred = np.zeros_like(y)
    for f in range(N_OUTER):
        tr, te = fold != f, fold == f
        pred[te] = lda().fit(X[tr], y[tr]).predict(X[te])
    rows += per_participant(pred, np.ones_like(y, bool), "B1_all_channels_LDA", fset)
    log(f"B1 {fset}: mean BA {np.mean([r['ba'] for r in rows if r['method'] == 'B1_all_channels_LDA' and r['feature_set'] == fset]):.4f}")

# ---------------------------------------------------------------- B5 EOG proxies
for (bw, v), X in EOG.items():
    pred = np.zeros_like(y)
    for f in range(N_OUTER):
        tr, te = fold != f, fold == f
        pred[te] = lda().fit(X[tr], y[tr]).predict(X[te])
    rows += per_participant(pred, np.ones_like(y, bool), f"B5_EOG_proxy_{v}", bw)
log("B5 done")

# ---------------------------------------------------------------- fast-LDA check (one fold)
X = XSETS["main"]; tr, te = fold != 0, fold == 0
cs = ClassStats(X[tr], y[tr]); rng = np.random.default_rng(1); agree, maxdiff = [], []
for k in [1, 5, 20, 60]:
    for _ in range(3):
        idx = np.sort(np.concatenate([CHIDX["main"][c] for c in rng.choice(60, k, replace=False)]))
        w, b = cs.fit(idx); dec = X[te][:, idx] @ w + b
        sk = lda().fit(X[tr][:, idx], y[tr])
        agree.append(np.mean((dec > 0).astype(int) == sk.predict(X[te][:, idx])))
        maxdiff.append(np.max(np.abs(dec - sk.decision_function(X[te][:, idx]))))
log(f"fast-LDA check (fold 0, 12 subsets, k=1..60 channels): prediction agreement min {min(agree):.6f}, "
    f"max |decision difference| {max(maxdiff):.3e}")
assert min(agree) == 1.0

# ---------------------------------------------------------------- B1 session decodability
X = XSETS["main"]
ws = []
for p in subs:
    m = np.where(part == p)[0]
    chunk = np.zeros(len(m), int)
    for s in (0, 1):
        ms = np.where(sess[m] == s)[0]
        trials = np.unique(meta.cue_sample.values[m][ms])          # trial order within session
        for i, tset in enumerate(np.array_split(trials, N_CHUNKS)):
            chunk[ms[np.isin(meta.cue_sample.values[m][ms], tset)]] = i
    bas = []
    for i in range(N_CHUNKS):
        trn, tst = m[chunk != i], m[chunk == i]
        bas.append(balanced_accuracy_score(sess[tst], lda().fit(X[trn], sess[trn]).predict(X[tst])))
    ws.append(dict(participant=p, session_ba_within=np.mean(bas)))
ws = pd.DataFrame(ws)
pred = np.zeros_like(sess)
for f in range(N_OUTER):
    tr, te = fold != f, fold == f
    pred[te] = lda().fit(X[tr], sess[tr]).predict(X[te])
across = {p: balanced_accuracy_score(sess[part == p], pred[part == p]) for p in subs}
for r in rows:
    if r["method"] == "B1_all_channels_LDA" and r["feature_set"] == "main":
        r["session_ba_within"] = float(ws.set_index("participant").session_ba_within[r["participant"]])
        r["session_ba_across"] = across[r["participant"]]
log(f"B1 main session BA: within {ws.session_ba_within.mean():.4f}, across {np.mean(list(across.values())):.4f}")

# ---------------------------------------------------------------- B1 label-permutation null
pair = meta.participant.astype(str) + "_" + meta.cue_sample.astype(str)
pair_codes = pd.factorize(pair)[0]
full = np.arange(X.shape[1]); perm_means = []
rng = np.random.default_rng(SEED)
for i in range(N_PERM_LABEL):
    flip = rng.integers(0, 2, pair_codes.max() + 1)[pair_codes].astype(bool)
    yp = np.where(flip, 1 - y, y); pred = np.zeros_like(y)
    for f in range(N_OUTER):
        tr, te = fold != f, fold == f
        w, b = ClassStats(X[tr], yp[tr]).fit(full)
        pred[te] = (X[te] @ w + b > 0).astype(int)
    perm_means.append(np.mean([balanced_accuracy_score(yp[part == p], pred[part == p]) for p in subs]))
    if (i + 1) % 20 == 0:
        log(f"label permutations {i + 1}/{N_PERM_LABEL}")
perm_means = np.array(perm_means)

# ---------------------------------------------------------------- B3 / B4 curves
for fset in ["main", "no_delta_gamma", "bw8"]:
    X, chidx = XSETS[fset], CHIDX[fset]
    for f in range(N_OUTER):
        tr, te = fold != f, fold == f
        cs = ClassStats(X[tr], y[tr]); te_parts = np.unique(part[te])
        Xte, yte, pte = X[te], y[te], part[te]

        def score(idx):
            w, b = cs.fit(np.sort(idx)); pr = (Xte[:, np.sort(idx)] @ w + b > 0).astype(int)
            return {p: balanced_accuracy_score(yte[pte == p], pr[pte == p]) for p in te_parts}

        mi = mutual_info_classif(X[tr], y[tr], random_state=SEED)
        order = np.argsort([-mi[ix].sum() for ix in chidx])
        for k in range(1, 61):
            for p, v in score(np.concatenate([chidx[c] for c in order[:k]])).items():
                curve_rows.append((fset, "B4_MI_topk", f, k, -1, p, v))
        if fset != "bw8":
            rng = np.random.default_rng(SEED + f)
            for k in range(1, 60):
                for d in range(N_RANDOM):
                    for p, v in score(np.concatenate([chidx[c] for c in rng.choice(60, k, replace=False)])).items():
                        curve_rows.append((fset, "B3_random", f, k, d, p, v))
        log(f"curves {fset} fold {f + 1}/{N_OUTER}")
curves = pd.DataFrame(curve_rows, columns=["feature_set", "method", "fold", "k", "draw", "participant", "ba"])
curves.to_csv(f"{HERE}/step5_subset_curves.csv.gz", index=False)

# ---------------------------------------------------------------- B2 Riemannian
C = np.load(f"{HERE}/cache/step4_cov.npy", mmap_mode="r")[np.where(sel)[0]].astype(np.float64)
C = np.stack([ClassStats._oas(c, 250) for c in C])
for p in subs:                                               # per-participant recentring (label-free)
    m = part == p
    R = invsqrtm(mean_riemann(C[m]))
    C[m] = R @ C[m] @ R
log("B2 covariances shrunk and recentred")
pred = np.zeros_like(y); best_c = {}
for f in range(N_OUTER):
    tr, te = fold != f, fold == f
    gs = GridSearchCV(make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(max_iter=2000)),
                      {"logisticregression__C": C_GRID}, scoring="balanced_accuracy",
                      cv=GroupKFold(N_INNER, shuffle=True, random_state=SEED), n_jobs=4)
    gs.fit(C[tr], y[tr], groups=part[tr])
    pred[te] = gs.predict(C[te]); best_c[f] = gs.best_params_["logisticregression__C"]
    log(f"B2 fold {f + 1}/{N_OUTER}, C={best_c[f]}")
rows += per_participant(pred, np.ones_like(y, bool), "B2_Riemann_TS_LR", "covariance")
for r in rows:
    if r["method"] == "B2_Riemann_TS_LR":
        r["chosen_C"] = best_c[r["fold"]]

# ---------------------------------------------------------------- outputs
P = pd.DataFrame(rows)
P.to_csv(f"{HERE}/step5_per_participant.csv", index=False)
for (m, fs), g in P.groupby(["method", "feature_set"], sort=False):
    s = summarise(g.ba)
    summ.append(dict(method=m, feature_set=fs, k_channels=60 if m.startswith("B1") else np.nan, **s,
                     f1_mean=g.f1.mean(), f1_sd=g.f1.std(ddof=1)))
for (fs, m, k), g in curves.groupby(["feature_set", "method", "k"]):
    if k in (5, 10, 20, 30, 40):
        pp = g.groupby("participant").ba.mean()               # random: mean over draws per participant
        summ.append(dict(method=m, feature_set=fs, k_channels=k, **summarise(pp)))
S = pd.DataFrame(summ)
b1 = S[(S.method == "B1_all_channels_LDA") & (S.feature_set == "main")]["mean"].iloc[0]
S["label_perm_p"] = np.nan
S.loc[(S.method == "B1_all_channels_LDA") & (S.feature_set == "main"), "label_perm_p"] = (np.sum(perm_means >= b1) + 1) / (N_PERM_LABEL + 1)
S.to_csv(f"{HERE}/step5_summary.csv", index=False)
log(f"label-permutation null for B1 main: mean {perm_means.mean():.4f}, max {perm_means.max():.4f}")
log("done")
