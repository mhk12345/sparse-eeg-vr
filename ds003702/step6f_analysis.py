"""Step 6f analysis: seed robustness of BGWO/GA default; SFS and BPSO vs baselines.

Inputs: step6_runs.csv, step6_per_participant.csv (seed 0), step6f_runs.csv, step6f_per_participant.csv,
        step5_per_participant.csv, step5c_per_participant.csv, step5_subset_curves.csv.gz, step6c_matched.csv
Matched-k random/MI session BA for SFS/BPSO: step6c_controls.task (same replayed Step 5 subsets).
Outputs: step6f_seeds_by_fold.csv, step6f_seeds_summary.csv, step6f_methods_summary.csv,
         step6f_methods_vs_baselines.csv, step6f_session_tests_11configs.csv
"""
import os, sys
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import multiprocessing as mp
import numpy as np, pandas as pd
from stats_common import ci, holm, wilcox, kuncheva
import step6c_controls as C6

H = os.path.dirname(os.path.abspath(__file__))
r6 = pd.read_csv(f"{H}/step6_runs.csv"); p6 = pd.read_csv(f"{H}/step6_per_participant.csv")
rf = pd.read_csv(f"{H}/step6f_runs.csv"); pf = pd.read_csv(f"{H}/step6f_per_participant.csv")
rf = rf[~rf.config.str.endswith("_s0")]; pf = pf[~pf.config.str.endswith("_s0")]
pd.set_option("display.width", 250)

# ------------------------------------------------------------ seeds
seed_rows, by_fold, summ = [], [], []
for a in ("bgwo", "ga"):
    R = pd.concat([r6[r6.config == f"{a}_default"].assign(seed=0),
                   rf[rf.config.str.startswith(f"{a}_default_s")]])
    P = pd.concat([p6[p6.config == f"{a}_default"].assign(seed=0),
                   pf[pf.config.str.startswith(f"{a}_default_s")].assign(seed=lambda d: d.config.str[-1].astype(int))])
    for f, g in R.groupby("fold"):
        pg = P[P.fold == f].groupby("seed")
        ba_s, ses_s = pg.ba.mean(), pg.session_ba_within.mean()
        kun, _ = kuncheva([c.split() for c in g.channels])
        by_fold.append(dict(algorithm=a, fold=f, n_seeds=len(g), ba_mean=ba_s.mean(), ba_sd=ba_s.std(ddof=1),
                            k_mean=g.k.mean(), k_sd=g.k.std(ddof=1), session_mean=ses_s.mean(), session_sd=ses_s.std(ddof=1),
                            kuncheva_within_fold=kun, F_inner_sd=g.F.std(ddof=1)))
    bf = pd.DataFrame([r for r in by_fold if r["algorithm"] == a])
    per_seed = P.groupby("seed").ba.mean()
    pp_avg = P.groupby("participant").ba.mean()
    m, lo, hi = ci(pp_avg)
    summ.append(dict(algorithm=a, seeds=5, ba_seed0=per_seed[0], ba_over_seeds_mean=per_seed.mean(),
                     ba_over_seeds_sd=per_seed.std(ddof=1), ba_min_seed=per_seed.min(), ba_max_seed=per_seed.max(),
                     ba_participant_avg_over_seeds=m, ci_low=lo, ci_high=hi,
                     mean_within_fold_sd_ba=bf.ba_sd.mean(), k_mean=R.k.mean(), mean_within_fold_sd_k=bf.k_sd.mean(),
                     session_mean=P.groupby("seed").session_ba_within.mean().mean(),
                     mean_within_fold_sd_session=bf.session_sd.mean(),
                     kuncheva_within_fold_mean=bf.kuncheva_within_fold.mean(),
                     kuncheva_within_fold_min=bf.kuncheva_within_fold.min(),
                     kuncheva_within_fold_max=bf.kuncheva_within_fold.max()))
pd.DataFrame(by_fold).to_csv(f"{H}/step6f_seeds_by_fold.csv", index=False)
S1 = pd.DataFrame(summ); S1.to_csv(f"{H}/step6f_seeds_summary.csv", index=False)
print(S1.round(4).T.to_string()); print()

# ------------------------------------------------------------ SFS / BPSO
NEW = ["sfs_default", "bpso_default"]
s5 = pd.read_csv(f"{H}/step5_per_participant.csv")
b1 = s5[(s5.method == "B1_all_channels_LDA") & (s5.feature_set == "main")].set_index("participant").ba
b2 = pd.read_csv(f"{H}/step5c_per_participant.csv").set_index("participant").ba
cur = pd.read_csv(f"{H}/step5_subset_curves.csv.gz"); cur = cur[cur.feature_set == "main"]
C6.NEED = {("main", f): sorted(set(rf[(rf.config.isin(NEW)) & (rf.fold == f)].k)) for f in range(10)}
with mp.get_context("fork").Pool(10) as pool:
    out = pool.map(C6.task, sorted(C6.NEED))
M = pd.DataFrame([r for _, o in out for r in o], columns=["feature_set", "fold", "k", "draw", "participant", "ba", "session_ba"])
chk = cur.merge(M, on=["feature_set", "fold", "k", "draw", "participant"], suffixes=("_s5", ""))
assert len(chk) == len(M) and np.abs(chk.ba_s5 - chk.ba).max() < 1e-9
print(f"matched-k reproduction vs Step 5: {len(chk)} rows, max diff {np.abs(chk.ba_s5 - chk.ba).max():.1e}")

ms, comp, matched = [], [], []
for cfg in NEW:
    R = rf[rf.config == cfg]; P = pf[pf.config == cfg].set_index("participant")
    kmap = dict(zip(R.fold, R.k))
    sub = pd.concat([M[(M.fold == f) & (M.k == k)] for f, k in kmap.items()])
    rnd = sub[sub.draw >= 0]; mi = sub[sub.draw == -1].set_index("participant")
    rp = rnd.groupby("participant")[["ba", "session_ba"]].mean(); rd = rnd.groupby("draw").ba.mean()
    m, lo, hi = ci(P.ba)
    ms.append(dict(config=cfg, k_mean=R.k.mean(), k_min=R.k.min(), k_max=R.k.max(), mean=m, ci_low=lo, ci_high=hi,
                   f1_mean=P.f1.mean(), session_ba_within=P.session_ba_within.mean(),
                   session_ba_across=P.session_ba_across.mean(), random_matched_mean=rd.mean(),
                   random_percentile=100 * ((rd < m).sum() + .5 * (rd == m).sum()) / len(rd), mi_matched_mean=mi.ba.mean(),
                   kuncheva_across_folds=kuncheva([c.split() for c in R.channels])[0],
                   evals_mean=R.n_eval.mean(), evals_min=R.n_eval.min(), evals_max=R.n_eval.max(),
                   minutes_per_fold=R.seconds.mean() / 60))
    rows = []
    for name, ref in [("B1_all_channels", b1), ("B2_Riemann_lowC", b2), ("B3_random_matched_k", rp.ba), ("B4_MI_matched_k", mi.ba)]:
        a, b = P.ba.align(ref, join="inner"); rows.append(dict(config=cfg, vs=name, n=len(a), **wilcox(a, b)))
    for r, ph in zip(rows, holm([r["p_wilcoxon"] for r in rows])): r["p_holm"] = ph
    comp += rows
    matched.append(pd.DataFrame(dict(config=cfg, sel_ba=P.ba, sel_session=P.session_ba_within, rnd_ba=rp.ba,
                                     rnd_session=rp.session_ba, mi_ba=mi.ba, mi_session=mi.session_ba)).rename_axis("participant").reset_index())
MS = pd.DataFrame(ms); MS.to_csv(f"{H}/step6f_methods_summary.csv", index=False)
CP = pd.DataFrame(comp); CP.to_csv(f"{H}/step6f_methods_vs_baselines.csv", index=False)
print(MS.round(4).T.to_string()); print(); print(CP.round(4).to_string(index=False)); print()

allm = pd.concat([pd.read_csv(f"{H}/step6c_matched.csv")] + matched)
tests = []
for ref in ("rnd", "mi"):
    block = []
    for cfg, g in allm.groupby("config", sort=False):
        block.append(dict(metric="session_ba_within", vs="random_mean_matched_k" if ref == "rnd" else "MI_matched_k",
                          config=cfg, n=len(g), sel_mean=g.sel_session.mean(), ref_mean=g[f"{ref}_session"].mean(),
                          **wilcox(g.sel_session, g[f"{ref}_session"])))
    for b, ph in zip(block, holm([x["p_wilcoxon"] for x in block])): b["p_holm_across_11_configs"] = ph
    tests += block
T = pd.DataFrame(tests); T.to_csv(f"{H}/step6f_session_tests_11configs.csv", index=False)
print(T.round(4).to_string(index=False))
print("done")
