"""Step 5c (job A): B2 Riemannian re-run with a lower C grid, because Step 5 chose C = 0.01 (grid edge) in all folds.
Identical to step5_baselines.py B2 except C in {1e-4, 1e-3, 1e-2}.
Outputs: step5c_per_participant.csv, step5c_summary.csv; progress: step5c_run.log"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import time, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm

HERE = os.path.dirname(os.path.abspath(__file__))
N_OUTER, N_INNER, SEED, C_GRID, N_JOBS = 10, 5, 0, [1e-4, 1e-3, 1e-2], 2
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

def oas(S, n):   # same as ClassStats._oas in step5_baselines.py
    p = S.shape[0]; alpha, mu = np.mean(S ** 2), np.trace(S) / p
    num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
    sh = 1.0 if den == 0 else min(num / den, 1.0)
    out = (1 - sh) * S; out.flat[:: p + 1] += sh * mu; return out

z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
meta = meta[sel].reset_index(drop=True)
y = (meta.window.values == "maintenance").astype(int); part = meta.participant.values
subs = np.unique(part); fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(subs)), groups=subs)):
    for s in subs[te]: fold_of[s] = f
fold = np.array([fold_of[p] for p in part])

C = np.load(f"{HERE}/cache/step4_cov.npy", mmap_mode="r")[np.where(sel)[0]].astype(np.float64)
C = np.stack([oas(c, 250) for c in C])
for p in subs:
    m = part == p; R = invsqrtm(mean_riemann(C[m])); C[m] = R @ C[m] @ R
log(f"covariances shrunk and recentred; grid {C_GRID}")
pred = np.zeros_like(y); best = {}; cvres = []
for f in range(N_OUTER):
    tr, te = fold != f, fold == f
    gs = GridSearchCV(make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(max_iter=2000)),
                      {"logisticregression__C": C_GRID}, scoring="balanced_accuracy",
                      cv=GroupKFold(N_INNER, shuffle=True, random_state=SEED), n_jobs=N_JOBS)
    gs.fit(C[tr], y[tr], groups=part[tr])
    pred[te] = gs.predict(C[te]); best[f] = gs.best_params_["logisticregression__C"]
    cvres.append(" ".join(f"{c:g}:{s:.4f}" for c, s in zip(C_GRID, gs.cv_results_["mean_test_score"])))
    log(f"fold {f + 1}/{N_OUTER}, chosen C={best[f]:g}, inner BA {cvres[-1]}")
rows = [dict(method="B2_Riemann_TS_LR_lowC", participant=p, fold=fold_of[p], ba=balanced_accuracy_score(y[part == p], pred[part == p]),
             f1=f1_score(y[part == p], pred[part == p], average="macro"), chosen_C=best[fold_of[p]]) for p in subs]
P = pd.DataFrame(rows); P.to_csv(f"{HERE}/step5c_per_participant.csv", index=False)
v = P.ba.values; n = len(v); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
pd.DataFrame([dict(method="B2_Riemann_TS_LR_lowC", n=n, mean=v.mean(), sd=v.std(ddof=1), ci_low=v.mean() - h, ci_high=v.mean() + h,
                   f1_mean=P.f1.mean(), chosen_C=" ".join(f"{best[f]:g}" for f in range(N_OUTER)))]).to_csv(f"{HERE}/step5c_summary.csv", index=False)
log(f"B2 low-C: mean BA {v.mean():.4f} [{v.mean() - h:.4f}, {v.mean() + h:.4f}]")
log("done")
