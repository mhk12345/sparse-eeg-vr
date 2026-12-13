"""Step 5 report table from saved outputs only (no refitting).
Mean, SD and t-based 95% CI across participants (B3: per-participant mean over 100 draws first).
Output: step5_report_table.csv"""
import os, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
P = pd.read_csv(f"{HERE}/step5_per_participant.csv")
C = pd.read_csv(f"{HERE}/step5_subset_curves.csv.gz")

def s(v):
    v = np.asarray(v, float); n = len(v); h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=v.mean(), sd=v.std(ddof=1), ci_low=v.mean() - h, ci_high=v.mean() + h)

rows = []
for fs in ["main", "no_delta_gamma", "bw8"]:
    rows.append(dict(row="B1 all channels LDA", feature_set=fs, k=60, **s(P[(P.method == "B1_all_channels_LDA") & (P.feature_set == fs)].ba)))
b2 = P[P.method == "B2_Riemann_TS_LR"]
rows.append(dict(row=f"B2 Riemann TS+LR (C={sorted(b2.chosen_C.unique())})", feature_set="covariance", k=60, **s(b2.ba)))
KS = [1, 5, 10, 20, 30, 40, 50, 59]
for fs in ["main", "no_delta_gamma"]:
    for k in KS:
        g = C[(C.method == "B3_random") & (C.feature_set == fs) & (C.k == k)].groupby("participant").ba.mean()
        rows.append(dict(row="B3 random subsets", feature_set=fs, k=k, **s(g)))
for fs in ["main", "no_delta_gamma", "bw8"]:
    for k in KS + [60]:
        g = C[(C.method == "B4_MI_topk") & (C.feature_set == fs) & (C.k == k)].set_index("participant").ba
        rows.append(dict(row="B4 MI top-k", feature_set=fs, k=k, **s(g)))
for fs in ["main", "bw8"]:
    for v in ["preICA", "postICA"]:
        rows.append(dict(row=f"B5 EOG proxy {v}", feature_set=fs, k=np.nan, **s(P[(P.method == f"B5_EOG_proxy_{v}") & (P.feature_set == fs)].ba)))
b1 = P[(P.method == "B1_all_channels_LDA") & (P.feature_set == "main")]
for c in ["session_ba_within", "session_ba_across"]:
    rows.append(dict(row=f"Session BA ({c.split('_')[-1]}), B1 features", feature_set="main", k=60, **s(b1[c])))
T = pd.DataFrame(rows)
T.to_csv(f"{HERE}/step5_report_table.csv", index=False)
pd.set_option("display.width", 200)
print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
