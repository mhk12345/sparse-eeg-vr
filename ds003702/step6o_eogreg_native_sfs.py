"""Step 6o: eye-proxy regression on the deployment-native SFS subsets (Step 6n).
post27 subsets (primary) and all59 subsets (descriptive). Trials, features and outer evaluation exactly as Step 6n
(raw CPz reference, A2/A3 on the subset's channels, within-participant z-scoring, LDA(OAS)); control (b) as in step 6m:
OLS of the subset's features on the 18 pre-ICA EOG-proxy features (+ intercept) fitted on outer-training kept windows.
all59 also gets control (a), frontal sites removed (same trial set).
Outputs: step6o_per_participant.csv, step6o_summary.csv, step6o_tests.csv
"""
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
import raw_common as RC
from stats_common import wilcox, holm, ci

H = RC.HERE
runs = pd.read_csv(f"{H}/step6n_runs.csv")
ref6n = pd.read_csv(f"{H}/step6n_per_participant.csv")
M = pd.read_csv(f"{H}/step6m_per_participant.csv")
rng = np.random.default_rng(0)


def signflip(ba, n_perm=10000):
    ba = np.asarray(ba, float); signs = rng.choice([-1, 1], size=(n_perm, len(ba)))
    null = (signs * (ba - 0.5)).mean(1)
    return (1 + np.sum(null >= ba.mean() - 0.5)) / (n_perm + 1)


rows = []
for pool in ["post27", "all59"]:
    for f in range(10):
        chs = runs[(runs.pool == pool) & (runs.fold == f)].channels.iloc[0].split()
        ci_ = [RC.CH.index(c) for c in chs]; assert RC.CPZ not in ci_
        cf = [i for i in ci_ if not RC.FRONTAL(RC.CH[i])]
        keep = RC.keep_rows(ci_)                                                  # as step6n outer_eval
        y, part, fo = RC.y_all[keep], RC.part_all[keep], RC.fold_all[keep]
        tr, te = fo != f, fo == f
        X = RC.feats(ci_, keep)
        E = RC.zs(RC.E_pre[keep], part); n_nonfinite = int((~np.isfinite(E)).any(1).sum()); E[~np.isfinite(E)] = 0.0
        variants = {"raw": (X, None), "eogreg_preICA": (X, E)}
        if pool == "all59":
            variants["no_frontal"] = (RC.feats(cf, keep), None) if cf else (None, None)
        preds = {}
        for v, (Xv, Ev) in variants.items():
            if Xv is None: continue
            Xtr, Xte = Xv[tr], Xv[te]
            if Ev is not None:
                A = np.c_[np.ones(tr.sum()), Ev[tr]]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
                Xtr = Xtr - A @ B; Xte = Xte - np.c_[np.ones(te.sum()), Ev[te]] @ B
            preds[v] = RC.lda().fit(Xtr, y[tr]).predict(Xte)
        for p in np.unique(part[te]):
            mt = part[te] == p
            d = dict(pool=pool, fold=f, participant=p, channels=" ".join(chs), k=len(ci_), k_no_frontal=len(cf),
                     frontal_removed=" ".join(RC.CH[i] for i in ci_ if i not in cf), trials_kept=int(mt.sum() // 2),
                     proxy_nonfinite_windows_fold=n_nonfinite)
            for v in ["raw", "eogreg_preICA", "no_frontal"]:
                d[f"ba_{v}"] = balanced_accuracy_score(y[te][mt], preds[v][mt]) if v in preds else np.nan
            rows.append(d)
P = pd.DataFrame(rows)

# reproduction of Step 6n outer-test BA
chk = P.merge(ref6n[["pool", "participant", "ba", "trials_kept"]], on=["pool", "participant"], suffixes=("", "_6n"))
assert len(chk) == len(P) == 94
dmax = np.abs(chk.ba_raw - chk.ba).max(); assert dmax < 1e-12, dmax
assert (chk.trials_kept == chk.trials_kept_6n).all()
print(f"reproduction of Step 6n BA: max |diff| {dmax:.2e} over {len(chk)} rows; trials kept identical")
P.to_csv(f"{H}/step6o_per_participant.csv", index=False)

S = []
for pool, g in P.groupby("pool", sort=False):
    for v in ["raw", "eogreg_preICA", "no_frontal"]:
        x = g[f"ba_{v}"].dropna()
        if len(x) == 0: continue
        mu, lo, hi = ci(x)
        S.append(dict(pool=pool, variant=v, n=len(x), mean_ba=mu, ci_low=lo, ci_high=hi, sd=x.std(ddof=1),
                      p_signflip_vs_chance=signflip(x), trials_kept=int(g.trials_kept.sum())))
for m in ["GA", "BGWO", "SFS"]:                                                   # step 6m references, for the table
    g = M[M.method == m]
    for v in ["raw", "eogreg_preICA"]:
        mu, lo, hi = ci(g[f"ba_{v}"])
        S.append(dict(pool=f"{m} transfer (§9i)", variant=v, n=len(g), mean_ba=mu, ci_low=lo, ci_high=hi,
                      sd=g[f"ba_{v}"].std(ddof=1), p_signflip_vs_chance=np.nan, trials_kept=np.nan))
S = pd.DataFrame(S); S.to_csv(f"{H}/step6o_summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

W = {pl: g.set_index("participant").sort_index() for pl, g in P.groupby("pool")}
R = {m: g.set_index("participant").sort_index() for m, g in M.groupby("method")}
post = W["post27"]
T = []
for lab, b in [("post27 raw", post.ba_raw), ("GA eogreg_preICA (§9i)", R["GA"].ba_eogreg_preICA),
               ("BGWO eogreg_preICA (§9i)", R["BGWO"].ba_eogreg_preICA),
               ("SFS transfer eogreg_preICA (§9i)", R["SFS"].ba_eogreg_preICA)]:
    a, b = post.ba_eogreg_preICA.align(b, join="inner")
    T.append(dict(family="post27 eye-proxy (Holm 4)", a="post27 eogreg_preICA", b=lab, n=len(a),
                  mean_a=a.mean(), mean_b=b.mean(), **wilcox(a, b)))
T = pd.DataFrame(T); T["p_holm"] = holm(T.p_wilcoxon)
a59 = W["all59"]; D = []
for v in ["eogreg_preICA", "no_frontal"]:
    a, b = a59[f"ba_{v}"].align(a59.ba_raw, join="inner")
    D.append(dict(family="descriptive", a=f"all59 {v}", b="all59 raw", n=len(a), mean_a=a.mean(), mean_b=b.mean(),
                  **wilcox(a, b)))
T = pd.concat([T, pd.DataFrame(D)], ignore_index=True); T.to_csv(f"{H}/step6o_tests.csv", index=False)
print(T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print(P.drop_duplicates(["pool", "fold"])[["pool", "fold", "channels", "frontal_removed", "proxy_nonfinite_windows_fold"]]
      .to_string(index=False))
print("done")
