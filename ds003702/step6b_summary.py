"""Step 6b: summarise Step 6 (BGWO/GA) against the Step 5 baselines. No new model fitting.

Inputs : step6_runs.csv, step6_per_participant.csv, step5_per_participant.csv, step5_subset_curves.csv.gz,
         step5c_per_participant.csv
Matched-k baselines: in each outer fold, the random-subset draws (100) and the MI top-k result
at the k the configuration chose in that fold, from step5_subset_curves (same folds, same feature set).
  - random percentile: per draw, mean BA over all 47 participants (fold-wise k); percentile of the method's mean
    among the 100 draw means (share of draws with a lower mean, ties counted half).
  - per-participant random reference: mean over the 100 draws.
Statistics: mean, SD, t-based 95% CI; one-sided sign-flip test on BA - 0.5 (10,000 permutations, seed 0);
paired two-sided Wilcoxon vs B1, B2 (low-C), matched random, matched MI; Holm correction within each configuration
(4 tests). Session BA (within/across) of the final subsets is averaged over participants.
Outputs: step6_summary.csv, step6_comparisons.csv, step6_channel_counts.csv
"""
import os
import numpy as np, pandas as pd
from scipy import stats
from stats_common import pdiff, wilcox_p   # tie rule |d| < 1e-9

H = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

def describe(ba):
    ba = np.asarray(ba, float); n = len(ba); m = ba.mean(); sd = ba.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    signs = rng.choice([-1, 1], size=(10000, n))
    null = (signs * (ba - 0.5)).mean(1)
    p = (1 + np.sum(null >= m - 0.5)) / (10000 + 1)
    return dict(n=n, mean=m, sd=sd, ci_low=m - half, ci_high=m + half, p_signflip=p)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
    return adj

runs = pd.read_csv(f"{H}/step6_runs.csv")
pp = pd.read_csv(f"{H}/step6_per_participant.csv")
s5 = pd.read_csv(f"{H}/step5_per_participant.csv")
s5c = pd.read_csv(f"{H}/step5c_per_participant.csv")
cur = pd.read_csv(f"{H}/step5_subset_curves.csv.gz")

b1 = s5[(s5.method == "B1_all_channels_LDA") & (s5.feature_set == "main")].set_index("participant").ba
b1n = s5[(s5.method == "B1_all_channels_LDA") & (s5.feature_set == "no_delta_gamma")].set_index("participant").ba
b2 = s5c.set_index("participant").ba

summ, comp = [], []
for cfg, r in runs.groupby("config", sort=False):
    fs = r.feature_set.iloc[0]
    p = pp[pp.config == cfg].set_index("participant")
    kmap = dict(zip(r.fold, r.k))
    c = cur[cur.feature_set == fs]
    sel = pd.concat([c[(c.fold == f) & (c.k == k)] for f, k in kmap.items()])
    rnd = sel[sel.method == "B3_random"]
    rnd_pp = rnd.groupby("participant").ba.mean()
    rnd_draw = rnd.groupby("draw").ba.mean()
    mi = sel[sel.method == "B4_MI_topk"].set_index("participant").ba
    d = describe(p.ba)
    pct = 100 * ((rnd_draw < d["mean"]).sum() + 0.5 * (rnd_draw == d["mean"]).sum()) / len(rnd_draw)
    summ.append(dict(config=cfg, algorithm=r.algorithm.iloc[0], feature_set=fs, alpha=r.alpha.iloc[0],
                     beta=r.beta.iloc[0], gamma=r.gamma.iloc[0], k_mean=r.k.mean(), k_min=r.k.min(), k_max=r.k.max(),
                     **d, f1_mean=p.f1.mean(), session_ba_within=p.session_ba_within.mean(),
                     session_ba_across=p.session_ba_across.mean(), random_matched_mean=rnd_draw.mean(),
                     random_draw_p5=rnd_draw.quantile(.05), random_draw_p95=rnd_draw.quantile(.95),
                     random_percentile=pct, mi_matched_mean=mi.mean(),
                     inner_BA_target=r.BA_target_inner.mean(), inner_F=r.F.mean(), minutes=r.seconds.sum() / 60))
    refs = {"B1_all_channels": b1n if fs == "no_delta_gamma" else b1, "B2_Riemann_lowC": b2,
            "B3_random_matched_k": rnd_pp, "B4_MI_matched_k": mi}
    rows = []
    for name, ref in refs.items():
        a, b = p.ba.align(ref, join="inner")
        diff = a - b
        rows.append(dict(config=cfg, vs=name, n=len(diff), diff_mean=diff.mean(),
                         diff_ci_low=diff.mean() - stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)),
                         diff_ci_high=diff.mean() + stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)),
                         n_better=int((pdiff(a, b) > 0).sum()), n_tied=int((pdiff(a, b) == 0).sum()), p_wilcoxon=wilcox_p(a, b)))
    for row, ph in zip(rows, holm([x["p_wilcoxon"] for x in rows])):
        row["p_holm"] = ph
    comp += rows

summ = pd.DataFrame(summ); comp = pd.DataFrame(comp)
summ.to_csv(f"{H}/step6_summary.csv", index=False); comp.to_csv(f"{H}/step6_comparisons.csv", index=False)

ch = runs.assign(ch=runs.channels.str.split()).explode("ch")
cnt = ch.groupby(["config", "ch"]).size().unstack(0, fill_value=0)
cnt.assign(total=cnt.sum(1)).sort_values("total", ascending=False).to_csv(f"{H}/step6_channel_counts.csv")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(summ[["config", "k_mean", "k_min", "k_max", "mean", "ci_low", "ci_high", "f1_mean", "session_ba_within",
            "session_ba_across", "random_matched_mean", "random_percentile", "mi_matched_mean"]].round(4).to_string(index=False))
print(); print(comp.round(4).to_string(index=False))
print(); print(cnt.assign(total=cnt.sum(1)).sort_values("total", ascending=False).head(15).to_string())
