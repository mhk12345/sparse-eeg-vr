"""Step 5b: B1 (all-channel LDA(OAS), main feature set) under ocular/frontal controls, same outer folds.
  posterior_only : CP*, TP*, P*, PO*, O* (incl. CPz, Pz, POz, Oz) -> 28 channels
  no_frontal     : drop Fp*, AF*, F*, FC*, FT* -> 37 channels
  eogreg_preICA  : per outer fold, OLS of each EEG feature on [1, 18 pre-ICA EOG-proxy features]
                   fitted on training windows only; train and test residualised with the training coefficients
  eogreg_postICA : same with the 18 post-ICA proxy features
  eogreg_both    : same with all 36
Output: step5b_per_participant.csv, step5b_summary.csv"""
import os, numpy as np, pandas as pd
from scipy import stats
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); SEED, N_OUTER = 0, 10
z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
meta = meta[sel].reset_index(drop=True)
y = (meta.window.values == "maintenance").astype(int); part = meta.participant.values
names = z["feature_names"]; chan = np.array([n.split("|")[0] for n in names])
def zs(X):
    X = X.astype(np.float64).copy()
    for p in np.unique(part):
        m = part == p; mu, sd = X[m].mean(0), X[m].std(0); X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
    return X
X = zs(z["X"][sel]); E = zs(z["X_eog"][sel]); en = z["eog_feature_names"]
subs = np.unique(part); fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(subs)), groups=subs)):
    for s in subs[te]: fold_of[s] = f
fold = np.array([fold_of[p] for p in part])
lda = lambda: LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())

post = lambda c: c.startswith(("CP", "TP", "P", "O"))
front = lambda c: c.startswith(("Fp", "AF", "F"))
CH = list(dict.fromkeys(chan))
masks = {"all_channels": np.ones(len(names), bool),
         "posterior_only": np.array([post(c) for c in chan]),
         "no_frontal": np.array([not front(c) for c in chan])}
for k, m in masks.items():
    print(k, len(set(chan[m])), "channels:", " ".join(c for c in CH if c in set(chan[m])))
eogsets = {"eogreg_preICA": np.char.startswith(en.astype(str), "preICA"),
           "eogreg_postICA": np.char.startswith(en.astype(str), "postICA"),
           "eogreg_both": np.ones(len(en), bool)}

rows = []
def run(name, Xf, Ef=None):
    pred = np.zeros_like(y)
    for f in range(N_OUTER):
        tr, te = fold != f, fold == f
        Xtr, Xte = Xf[tr], Xf[te]
        if Ef is not None:
            A = np.c_[np.ones(tr.sum()), Ef[tr]]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
            Xtr = Xtr - A @ B; Xte = Xte - np.c_[np.ones(te.sum()), Ef[te]] @ B
        pred[te] = lda().fit(Xtr, y[tr]).predict(Xte)
    for p in subs:
        m = part == p
        rows.append(dict(control=name, participant=p, fold=fold_of[p], ba=balanced_accuracy_score(y[m], pred[m]),
                         f1=f1_score(y[m], pred[m], average="macro")))
for k, m in masks.items(): run(k, X[:, m])
for k, m in eogsets.items(): run(k, X, E[:, m])
P = pd.DataFrame(rows); P.to_csv(f"{HERE}/step5b_per_participant.csv", index=False)
base = P[P.control == "all_channels"].set_index("participant").ba
S = []
for c, g in P.groupby("control", sort=False):
    v = g.ba.values; n = len(v); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    d = g.set_index("participant").ba - base; hd = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    S.append(dict(control=c, n=n, mean=v.mean(), sd=v.std(ddof=1), ci_low=v.mean() - h, ci_high=v.mean() + h,
                  f1_mean=g.f1.mean(), diff_vs_B1=d.mean(), diff_ci_low=d.mean() - hd, diff_ci_high=d.mean() + hd))
S = pd.DataFrame(S); S.to_csv(f"{HERE}/step5b_summary.csv", index=False)
print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
