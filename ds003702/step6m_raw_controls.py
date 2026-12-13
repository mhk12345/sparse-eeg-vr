"""Step 6m: channel counts under the raw reference, and the ocular test of the
raw-reference GA advantage: (a) frontal sites removed, (b) regression on the 18 pre-ICA EOG-proxy features.
Applied to the default BGWO / GA (Step 6) and SFS (Step 6f) fold subsets; same trial sets as the Step 6e/6l raw-reference runs.
Outputs: step6m_counts.csv, step6m_per_participant.csv, step6m_summary.csv, step6m_tests.csv
"""
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
import raw_common as RC
from stats_common import wilcox, holm, ci

H = RC.HERE
runs = pd.concat([pd.read_csv(f"{H}/step6_runs.csv"), pd.read_csv(f"{H}/step6f_runs.csv")])
METHODS = {"BGWO": "bgwo_default", "GA": "ga_default", "SFS": "sfs_default"}
ref = pd.concat([pd.read_csv(f"{H}/step6e_per_participant.csv"), pd.read_csv(f"{H}/step6l_per_participant.csv")])

# ---- 1. channel counts
cnt = []
for m, c in METHODS.items():
    r = runs[runs.config == c].set_index("fold").sort_index()
    k_used = r.channels.str.split().apply(lambda v: len([x for x in v if x != "CPz"]))
    npart = pd.Series(RC.fold_of).value_counts().sort_index()                         # participants per fold
    cnt.append(dict(method=m, folds_with_CPz=int(r.channels.str.contains("CPz").sum()),
                    k_per_fold_mean=r.k.mean(), k_used_raw_per_fold_mean=k_used.mean(),
                    k_per_participant_mean=(r.k * npart).sum() / npart.sum(),
                    k_used_raw_per_participant_mean=(k_used * npart).sum() / npart.sum(),
                    k_used_raw_min=int(k_used.min()), k_used_raw_max=int(k_used.max())))
CNT = pd.DataFrame(cnt); CNT.to_csv(f"{H}/step6m_counts.csv", index=False)
print(CNT.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ---- 2. ocular controls
rows = []
for m, c in METHODS.items():
    for f in range(10):
        chs = runs[(runs.config == c) & (runs.fold == f)].channels.iloc[0].split()
        ci_ = [RC.CH.index(x) for x in chs if x != "CPz"]
        cf = [i for i in ci_ if not RC.FRONTAL(RC.CH[i])]
        keep = RC.keep_rows(ci_)                                                       # same trials as steps 6e/6l
        y, part, fo = RC.y_all[keep], RC.part_all[keep], RC.fold_all[keep]
        tr, te = fo != f, fo == f
        X = RC.feats(ci_, keep)
        variants = {"raw": (X, None)}
        variants["no_frontal"] = (RC.feats(cf, keep), None) if cf != ci_ else (X, None)
        E = RC.zs(RC.E_pre[keep], part); E[~np.isfinite(E)] = 0.0
        variants["eogreg_preICA"] = (X, E)
        preds = {}
        for v, (Xv, Ev) in variants.items():
            Xtr, Xte = Xv[tr], Xv[te]
            if Ev is not None:
                A = np.c_[np.ones(tr.sum()), Ev[tr]]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
                Xtr = Xtr - A @ B; Xte = Xte - np.c_[np.ones(te.sum()), Ev[te]] @ B
            preds[v] = RC.lda().fit(Xtr, y[tr]).predict(Xte)
        for p in np.unique(part[te]):
            mt = part[te] == p
            d = dict(method=m, fold=f, participant=p, k_used=len(ci_), k_no_frontal=len(cf),
                     frontal_removed=" ".join(RC.CH[i] for i in ci_ if i not in cf))
            for v in preds: d[f"ba_{v}"] = balanced_accuracy_score(y[te][mt], preds[v][mt])
            rows.append(d)
P = pd.DataFrame(rows)
# reproduction of the step 6e / 6l raw-reference BA
chk = P.merge(ref[["config", "participant", "ba_rawref"]].assign(method=lambda d: d.config.map({v: k for k, v in METHODS.items()})),
              on=["method", "participant"])
assert len(chk) == len(P) == 141
print(f"reproduction of §9e/§9h raw BA: max |diff| {np.abs(chk.ba_raw - chk.ba_rawref).max():.2e} over {len(chk)} rows")
P.to_csv(f"{H}/step6m_per_participant.csv", index=False)

S = []
for m, g in P.groupby("method", sort=False):
    for v in ["raw", "no_frontal", "eogreg_preICA"]:
        mu, lo, hi = ci(g[f"ba_{v}"]); S.append(dict(method=m, variant=v, n=len(g), mean_ba=mu, ci_low=lo, ci_high=hi))
S = pd.DataFrame(S); S.to_csv(f"{H}/step6m_summary.csv", index=False)
print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

W = {m: g.set_index("participant").sort_index() for m, g in P.groupby("method")}
T = []
for v in ["no_frontal", "eogreg_preICA"]:
    for ref_m, ref_v, lab in [("GA", "raw", "GA raw"), ("SFS", "raw", "SFS raw"), ("BGWO", "raw", "BGWO raw")]:
        T.append(dict(family="GA ocular (Holm 6)", a=f"GA {v}", b=lab, **wilcox(W["GA"][f"ba_{v}"], W[ref_m][f"ba_{ref_v}"])))
T = pd.DataFrame(T); T["p_holm"] = holm(T.p_wilcoxon)
D = []
for m in ["BGWO", "SFS"]:
    for v in ["no_frontal", "eogreg_preICA"]:
        if m == "SFS" and v == "no_frontal": continue
        D.append(dict(family="descriptive", a=f"{m} {v}", b=f"{m} raw", **wilcox(W[m][f"ba_{v}"], W[m]["ba_raw"])))
T = pd.concat([T, pd.DataFrame(D)], ignore_index=True); T.to_csv(f"{H}/step6m_tests.csv", index=False)
print(T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print("done")
