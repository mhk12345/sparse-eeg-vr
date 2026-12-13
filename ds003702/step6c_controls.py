"""Step 6c: post-Step-6 controls. No new searches.

1. Within-participant session BA (5 contiguous chunks, step6 session_within) of the 100 Step 5 random subsets and the
   Step 5 MI subset at the k each configuration chose in each fold, for the outer-test participants.
   Random subsets: Step 5 RNG replayed (default_rng(fold), k = 1..59 x 100 draws in order). MI: recomputed on outer-
   training data (mutual_info_classif, random_state 0, on the feature set's own columns as in Step 5). Both are checked
   against the saved Step 5 target BA (step5_subset_curves.csv.gz) before use.
   Tests: per participant, selected vs mean over random draws, and vs MI; paired Wilcoxon, Holm across the 9 configs
   separately per comparison; for session BA and (for completeness) target BA.
2. GA vs BGWO at default weights (main set): paired Wilcoxon on target BA and session BA (within); Holm over the 2.
3. Kuncheva consistency index over the 45 fold pairs (n = 60), Lustgarten et al. (2009) extension for unequal k.
Outputs: step6c_matched.csv (per config x participant), step6c_tests.csv, step6c_ga_vs_bgwo.csv, step6c_stability.csv,
         step6c_random_draws.csv (per config x draw: mean target and session BA over participants); log step6c_run.log
"""
import os, sys
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import itertools, multiprocessing as mp, time
import numpy as np, pandas as pd
from scipy import stats
from stats_common import pdiff, wilcox_p   # tie rule |d| < 1e-9
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
import step6_selection as S          # data, z-scoring, folds, ClassStats, session_within (search not run on import)

H = S.HERE; T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

runs = pd.read_csv(f"{H}/step6_runs.csv")
pp6 = pd.read_csv(f"{H}/step6_per_participant.csv")
cur = pd.read_csv(f"{H}/step5_subset_curves.csv.gz")
KEEP_DG = np.array(sorted(np.concatenate(S.CHIDX["no_delta_gamma"])))
NEED = runs.groupby(["feature_set", "fold"]).k.apply(lambda s: sorted(set(s))).to_dict()


def task(key):
    fs, f = key
    X, y, part, chidx = S.X, S.y, S.part, S.CHIDX[fs]
    tr, te = S.fold != f, S.fold == f
    cs = S.ClassStats(X[tr], y[tr]); Xte, yte, pte = X[te], y[te], S.part[te]; tparts = np.unique(pte)

    def score(chs):
        idx = np.sort(np.concatenate([chidx[c] for c in chs])); w, b = cs.fit(idx)
        pr = (Xte[:, idx] @ w + b > 0).astype(int)
        return {p: (balanced_accuracy_score(yte[pte == p], pr[pte == p]), S.session_within(p, idx)) for p in tparts}

    cols = np.arange(X.shape[1]) if fs == "main" else KEEP_DG
    mi = np.zeros(X.shape[1]); mi[cols] = mutual_info_classif(X[tr][:, cols], y[tr], random_state=S.SEED)
    order = np.argsort([-mi[ix].sum() for ix in chidx])
    out = []
    for k in NEED[key]:
        out += [(fs, f, k, -1, p, *v) for p, v in score(order[:k]).items()]
    rng = np.random.default_rng(S.SEED + f)
    for k in range(1, 60):
        for d in range(100):
            chs = rng.choice(60, k, replace=False)
            if k in NEED[key]:
                out += [(fs, f, k, d, p, *v) for p, v in score(chs).items()]
    return key, out


if __name__ == "__main__":
    keys = sorted(NEED)
    rows = []
    with mp.get_context("fork").Pool(min(len(keys), int(sys.argv[1]) if len(sys.argv) > 1 else 14)) as pool:
        for i, (key, out) in enumerate(pool.imap_unordered(task, keys)):
            rows += out; log(f"{i + 1}/{len(keys)} {key} done ({len(out)} rows)")
    M = pd.DataFrame(rows, columns=["feature_set", "fold", "k", "draw", "participant", "ba", "session_ba"])

    # reproduction check against Step 5
    ref = cur.assign(draw=cur.draw.astype(int)).merge(M, on=["feature_set", "fold", "k", "draw", "participant"],
                                                     suffixes=("_s5", ""))
    assert len(ref) == len(M), (len(ref), len(M))
    dmax = np.abs(ref.ba_s5 - ref.ba).max()
    log(f"reproduction vs step5_subset_curves: {len(ref)} rows matched, max |BA diff| {dmax:.2e} "
        f"(MI rows {int((ref.draw == -1).sum())}, random rows {int((ref.draw >= 0).sum())})")
    assert dmax < 1e-9

    per, draws = [], []
    for cfg, r in runs.groupby("config", sort=False):
        fs = r.feature_set.iloc[0]; kmap = dict(zip(r.fold, r.k))
        sub = pd.concat([M[(M.feature_set == fs) & (M.fold == f) & (M.k == k)] for f, k in kmap.items()])
        rnd, mi = sub[sub.draw >= 0], sub[sub.draw == -1].set_index("participant")
        rp = rnd.groupby("participant")[["ba", "session_ba"]].mean()
        sel = pp6[pp6.config == cfg].set_index("participant")
        per.append(pd.DataFrame(dict(config=cfg, sel_ba=sel.ba, sel_session=sel.session_ba_within,
                                     rnd_ba=rp.ba, rnd_session=rp.session_ba, mi_ba=mi.ba, mi_session=mi.session_ba)))
        draws.append(rnd.groupby("draw")[["ba", "session_ba"]].mean().reset_index().assign(config=cfg))
    per = pd.concat(per).rename_axis("participant").reset_index()
    per.to_csv(f"{H}/step6c_matched.csv", index=False)
    pd.concat(draws).to_csv(f"{H}/step6c_random_draws.csv", index=False)

    def holm(p):
        p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
        for i, j in enumerate(o):
            run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
        return adj

    tests = []
    for metric, a in [("session_ba_within", "session"), ("target_ba", "ba")]:
        for ref_name in ["rnd", "mi"]:
            block = []
            for cfg, g in per.groupby("config", sort=False):
                d = g[f"sel_{a}"] - g[f"{ref_name}_{a}"]
                block.append(dict(metric=metric, vs="random_mean_matched_k" if ref_name == "rnd" else "MI_matched_k",
                                  config=cfg, n=len(d), sel_mean=g[f"sel_{a}"].mean(), ref_mean=g[f"{ref_name}_{a}"].mean(),
                                  diff_mean=d.mean(), n_sel_lower=int((pdiff(g[f"sel_{a}"], g[f"{ref_name}_{a}"]) < 0).sum()),
                                  n_sel_higher=int((pdiff(g[f"sel_{a}"], g[f"{ref_name}_{a}"]) > 0).sum()),
                                  p_wilcoxon=wilcox_p(g[f"sel_{a}"], g[f"{ref_name}_{a}"])))
            for b, ph in zip(block, holm([x["p_wilcoxon"] for x in block])):
                b["p_holm_across_configs"] = ph
            tests += block
    tests = pd.DataFrame(tests); tests.to_csv(f"{H}/step6c_tests.csv", index=False)

    g = pp6[pp6.config == "ga_default"].set_index("participant"); b = pp6[pp6.config == "bgwo_default"].set_index("participant")
    gv = []
    for metric, col in [("target_ba", "ba"), ("session_ba_within", "session_ba_within")]:
        a_, b_ = g[col].align(b[col])
        gv.append(dict(metric=metric, ga_mean=a_.mean(), bgwo_mean=b_.mean(), diff_ga_minus_bgwo=(a_ - b_).mean(),
                       n_ga_higher=int((pdiff(a_, b_) > 0).sum()), p_wilcoxon=wilcox_p(a_, b_)))
    for x, ph in zip(gv, holm([x["p_wilcoxon"] for x in gv])):
        x["p_holm"] = ph
    gv = pd.DataFrame(gv); gv.to_csv(f"{H}/step6c_ga_vs_bgwo.csv", index=False)

    n = 60; st = []
    for cfg, r in runs.groupby("config", sort=False):
        sets = [set(c.split()) for c in r.sort_values("fold").channels]; vals = []
        for A, B in itertools.combinations(sets, 2):
            ka, kb, rr = len(A), len(B), len(A & B)
            vals.append((rr - ka * kb / n) / (min(ka, kb) - max(0, ka + kb - n)))
        st.append(dict(config=cfg, k_mean=r.k.mean(), kuncheva_mean=np.mean(vals), kuncheva_sd=np.std(vals, ddof=1),
                       kuncheva_min=np.min(vals), kuncheva_max=np.max(vals), n_pairs=len(vals)))
    st = pd.DataFrame(st); st.to_csv(f"{H}/step6c_stability.csv", index=False)

    pd.set_option("display.width", 250)
    print(tests.round(4).to_string(index=False)); print(); print(gv.round(4).to_string(index=False))
    print(); print(st.round(4).to_string(index=False)); log("done")
