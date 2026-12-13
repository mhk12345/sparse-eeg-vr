"""Step 6g: default-BGWO fold subsets, no new searches.
(a) Feature-family ablation: drop one family at a time (alpha; theta; beta; delta+gamma; slope; 3 ratios); LDA(OAS) on
    outer-training data, tested on outer-test participants; per-participant BA vs the full subset (Wilcoxon, Holm over 6,
    rank-biserial r).
(b) Haufe activation patterns a = Sx w / (w' Sx w) per fold (Sx = covariance of the outer-training subset features,
    w = sklearn LDA(OAS) coef_). Summarised per feature type over fold x selected channel. Positive = higher in maintenance.
Outputs: step6g_ablation.csv, step6g_ablation_per_participant.csv, step6g_haufe_by_type.csv, step6g_haufe_all.csv
"""
import os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from stats_common import ci, holm, wilcox
import step6_selection as S

H = S.HERE
names = np.load(f"{H}/step4_features.npz", allow_pickle=True)["feature_names"]
ftype = np.array([n.split("|")[1] for n in names]); chan = np.array([n.split("|")[0] for n in names])
FAM = {"alpha": ["alpha"], "theta": ["theta"], "beta": ["beta"], "delta+gamma": ["delta", "gamma"], "slope": ["slope"],
       "ratios": ["theta/alpha", "theta/beta", "alpha/beta"]}
runs = pd.read_csv(f"{H}/step6_runs.csv"); runs = runs[runs.config == "bgwo_default"].sort_values("fold")

rows, haufe = [], []
for _, r in runs.iterrows():
    f = r.fold; chs = r.channels.split()
    tr, te = S.fold != f, S.fold == f
    full = np.where(np.isin(chan, chs))[0]
    for fam, drop in [("none (full subset)", [])] + list(FAM.items()):
        idx = full[~np.isin(ftype[full], drop)]
        model = S.lda().fit(S.X[tr][:, idx], S.y[tr]); pred = model.predict(S.X[te][:, idx])
        for p in np.unique(S.part[te]):
            m = S.part[te] == p
            rows.append(dict(fold=f, participant=p, dropped=fam, n_features=len(idx),
                             ba=balanced_accuracy_score(S.y[te][m], pred[m])))
        if not drop:
            w = model.coef_[0]; Sx = np.cov(S.X[tr][:, idx], rowvar=False)
            a = Sx @ w / (w @ Sx @ w)
            haufe += [dict(fold=f, channel=chan[i], feature=ftype[i], pattern=a[j], weight=w[j]) for j, i in enumerate(idx)]
P = pd.DataFrame(rows); P.to_csv(f"{H}/step6g_ablation_per_participant.csv", index=False)
full = P[P.dropped == "none (full subset)"].set_index("participant").ba
out = [dict(dropped="none (full subset)", n=len(full), mean_ba=ci(full)[0], ci_low=ci(full)[1], ci_high=ci(full)[2])]
for fam in FAM:
    v = P[P.dropped == fam].set_index("participant").ba.reindex(full.index)
    m, lo, hi = ci(v)
    out.append(dict(dropped=fam, n=len(v), mean_ba=m, ci_low=lo, ci_high=hi, **wilcox(v, full)))
A = pd.DataFrame(out)
A.loc[1:, "p_holm"] = holm(A.loc[1:, "p_wilcoxon"].values)
A.to_csv(f"{H}/step6g_ablation.csv", index=False)
Hf = pd.DataFrame(haufe); Hf.to_csv(f"{H}/step6g_haufe_all.csv", index=False)
order = ["delta", "theta", "alpha", "beta", "gamma", "theta/alpha", "theta/beta", "alpha/beta", "slope"]
HT = Hf.groupby("feature").pattern.agg(n="size", mean="mean", sd="std", frac_positive=lambda v: (v > 0).mean(),
                                       mean_abs=lambda v: v.abs().mean()).reindex(order).reset_index()
HT.to_csv(f"{H}/step6g_haufe_by_type.csv", index=False)
pd.set_option("display.width", 250)
print(A.round(4).to_string(index=False)); print(); print(HT.round(4).to_string(index=False))
print("done")
