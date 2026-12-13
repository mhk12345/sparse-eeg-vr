"""Step 6h: calibration length for within-participant standardisation.
Per participant, mean/SD of each feature from the first N kept trials in time order (cue sample; both windows), applied
to all of that participant's windows (training and test participants alike); N = 10, 20, 50; reference = all kept
trials (Step 4/6 standardisation). Models: B1 (all 60 channels, 540 features) and default-BGWO fold subsets; LDA(OAS),
same outer folds. Evaluation for every condition on each test participant's kept trials after their first 50.
Outputs: step6h_calibration.csv, step6h_calibration_per_participant.csv
"""
import os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from stats_common import ci, wilcox
import step6_selection as S

H = S.HERE
z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
meta = meta[sel].reset_index(drop=True); X0 = z["X"][sel].astype(np.float64)
assert np.array_equal(meta.participant.values, S.part)
y, part, fold = S.y, S.part, S.fold
# trial rank in time order among kept trials, per participant
rank = np.empty(len(meta), int)
for p in np.unique(part):
    m = np.where(part == p)[0]
    cues = meta.cue_sample.values[m]; u = np.unique(cues)
    rank[m] = np.searchsorted(u, cues)
evalmask = rank >= 50
first_sess = {p: meta[(part == p)].sort_values("cue_sample").session.iloc[0] for p in np.unique(part)}

def standardise(N):
    X = X0.copy()
    for p in np.unique(part):
        m = part == p; c = m & (rank < N) if N else m
        mu, sd = X0[c].mean(0), X0[c].std(0); X[m] = (X0[m] - mu) / np.where(sd > 0, sd, 1)
    return X

runs = pd.read_csv(f"{H}/step6_runs.csv"); runs = runs[runs.config == "bgwo_default"].set_index("fold")
names = z["feature_names"]; chan = np.array([n.split("|")[0] for n in names])
rows = []
for N in [None, 10, 20, 50]:
    X = standardise(N)
    if N is None:
        assert np.allclose(X, S.X)
    for model in ["B1_all_channels", "BGWO_default"]:
        for f in range(10):
            tr, te = fold != f, (fold == f) & evalmask
            idx = np.arange(X.shape[1]) if model == "B1_all_channels" else np.where(np.isin(chan, runs.loc[f].channels.split()))[0]
            pred = S.lda().fit(X[tr][:, idx], y[tr]).predict(X[te][:, idx])
            for p in np.unique(part[te]):
                m = part[te] == p
                rows.append(dict(model=model, calibration=f"first {N} trials" if N else "all kept trials (reference)",
                                 N=N or 0, fold=f, participant=p, n_eval_trials=int(m.sum() // 2),
                                 ba=balanced_accuracy_score(y[te][m], pred[m])))
P = pd.DataFrame(rows); P.to_csv(f"{H}/step6h_calibration_per_participant.csv", index=False)
out = []
for model, g in P.groupby("model", sort=False):
    ref = g[g.N == 0].set_index("participant").ba
    for N in [0, 10, 20, 50]:
        v = g[g.N == N].set_index("participant").ba.reindex(ref.index); m, lo, hi = ci(v)
        row = dict(model=model, N=N if N else "all (ref)", n=len(v), mean_ba=m, ci_low=lo, ci_high=hi,
                   eval_trials_total=int(g[g.N == N].n_eval_trials.sum()))
        if N:
            row.update(wilcox(v, ref))
        out.append(row)
O = pd.DataFrame(out); O.to_csv(f"{H}/step6h_calibration.csv", index=False)
pd.set_option("display.width", 250)
print(O.round(4).to_string(index=False))
print(f"first session of recording: {pd.Series(first_sess).value_counts().to_dict()}; "
      f"evaluation trials per participant min {P[P.N == 0].n_eval_trials.min()}")
print("done")
