"""Step 6j: add matched-pairs rank-biserial r to every earlier Wilcoxon table (recomputed from the
per-participant files; p-values are recomputed as a check against the stored ones). Originals stay unchanged.
Outputs: step6_comparisons_with_r.csv, step6c_tests_with_r.csv, step6c_ga_vs_bgwo_with_r.csv, step6e_summary_with_r.csv
(Tables of steps 6f, 6g and 6h already include r.)
"""
import os
import numpy as np, pandas as pd
from stats_common import rank_biserial, wilcox

H = os.path.dirname(os.path.abspath(__file__))
s5 = pd.read_csv(f"{H}/step5_per_participant.csv")
b1 = {fs: s5[(s5.method == "B1_all_channels_LDA") & (s5.feature_set == fs)].set_index("participant").ba
      for fs in ("main", "no_delta_gamma")}
b2 = pd.read_csv(f"{H}/step5c_per_participant.csv").set_index("participant").ba
pp6 = pd.read_csv(f"{H}/step6_per_participant.csv"); runs = pd.read_csv(f"{H}/step6_runs.csv")
mat = pd.read_csv(f"{H}/step6c_matched.csv")
maxdp = []

# 6b comparisons
C = pd.read_csv(f"{H}/step6_comparisons.csv"); r = []
for _, row in C.iterrows():
    sel = pp6[pp6.config == row.config].set_index("participant").ba
    m = mat[mat.config == row.config].set_index("participant")
    fs = runs[runs.config == row.config].feature_set.iloc[0]
    ref = {"B1_all_channels": b1[fs], "B2_Riemann_lowC": b2, "B3_random_matched_k": m.rnd_ba, "B4_MI_matched_k": m.mi_ba}[row.vs]
    a, b = sel.align(ref, join="inner"); w = wilcox(a, b); r.append(w["r_rb"]); maxdp.append(abs(w["p_wilcoxon"] - row.p_wilcoxon))
C.assign(r_rb=r).to_csv(f"{H}/step6_comparisons_with_r.csv", index=False)

# 6c tests
T = pd.read_csv(f"{H}/step6c_tests.csv"); r = []
for _, row in T.iterrows():
    g = mat[mat.config == row.config]; a_ = "session" if row.metric == "session_ba_within" else "ba"
    refc = ("rnd_" if row.vs.startswith("random") else "mi_") + a_
    w = wilcox(g[f"sel_{a_}"], g[refc]); r.append(w["r_rb"]); maxdp.append(abs(w["p_wilcoxon"] - row.p_wilcoxon))
T.assign(r_rb=r).to_csv(f"{H}/step6c_tests_with_r.csv", index=False)

# GA vs BGWO
G = pd.read_csv(f"{H}/step6c_ga_vs_bgwo.csv"); r = []
ga, bg = pp6[pp6.config == "ga_default"].set_index("participant"), pp6[pp6.config == "bgwo_default"].set_index("participant")
for _, row in G.iterrows():
    col = "ba" if row.metric == "target_ba" else "session_ba_within"
    a, b = ga[col].align(bg[col]); w = wilcox(a, b); r.append(w["r_rb"]); maxdp.append(abs(w["p_wilcoxon"] - row.p_wilcoxon))
G.assign(r_rb=r).to_csv(f"{H}/step6c_ga_vs_bgwo_with_r.csv", index=False)

# 6e
E = pd.read_csv(f"{H}/step6e_summary.csv"); P = pd.read_csv(f"{H}/step6e_per_participant.csv"); r = []
for _, row in E.iterrows():
    g = P[P.config == row.config]
    col = {"main (Step 6)": None, "main pipeline, CPz dropped": "ba_main_noCPz"}.get(row.variant, "ba_rawref")
    if col is None:
        r.append(np.nan); continue
    w = wilcox(g[col], g.ba_main); r.append(w["r_rb"]); maxdp.append(abs(w["p_wilcoxon"] - row.p_wilcoxon_vs_main))
E.assign(r_rb=r).to_csv(f"{H}/step6e_summary_with_r.csv", index=False)

print(f"recomputed p-values vs stored: max |diff| {max(maxdp):.2e} over {len(maxdp)} tests")
for f in ["step6_comparisons_with_r.csv", "step6c_tests_with_r.csv", "step6c_ga_vs_bgwo_with_r.csv", "step6e_summary_with_r.csv"]:
    d = pd.read_csv(f"{H}/{f}"); print(f"\n{f}"); print(d.round(4).to_string(index=False))
print("done")
