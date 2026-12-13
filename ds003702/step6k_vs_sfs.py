"""Step 6k: BGWO, GA, BPSO (default weights) vs SFS on outer-test BA, k and outer-test F. Saved results only."""
import pandas as pd
from stats_common import wilcox, holm

A, B, G = 1.0, 0.05, 0.5
pp = pd.concat([pd.read_csv("step6_per_participant.csv"), pd.read_csv("step6f_per_participant.csv")])
runs = pd.concat([pd.read_csv("step6_runs.csv"), pd.read_csv("step6f_runs.csv")])
src = {"BGWO": "bgwo_default", "GA": "ga_default", "BPSO": "bpso_default", "SFS": "sfs_default"}
tab = {}
for m, c in src.items():
    d = pp[pp.config == c].merge(runs[runs.config == c][["fold", "k"]], on="fold")
    assert len(d) == 47 and d.participant.is_unique, (c, len(d))
    d["F"] = A * (1 - d.ba) + B * d.k / 60 + G * (d.session_ba_within - 0.5).clip(lower=0)
    tab[m] = d.set_index("participant").sort_index()
rows = []
for m in ["BGWO", "GA", "BPSO"]:
    for met, col in [("outer-test BA", "ba"), ("k", "k"), ("outer-test F", "F")]:
        a, b = tab[m][col], tab["SFS"][col]
        rows.append(dict(method=m, metric=met, method_mean=a.mean(), sfs_mean=b.mean(), **wilcox(a, b)))
out = pd.DataFrame(rows); out["p_holm_9"] = holm(out.p_wilcoxon)
out.to_csv("step6k_vs_sfs.csv", index=False)
print(out.round(4).to_string())
