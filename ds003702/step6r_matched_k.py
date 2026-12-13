"""Step 6r (ANALYSIS_PLAN.md §9l): matched comparison at k = 3 and 4, transfer vs re-selection.

Pool: 27 posterior sites (raw_common.POOL_POST: 28 posterior minus CPz), CPz excluded from both arms.
Common trial set C: A2/A3 pass on all 27 pool channels (native = raw CPz reference, §9e cache) AND Step 4 kept.
All selection and testing uses C rows only. Features z-scored within participant on C rows.
Arms: forward selection (SFS path of §9f, stopping rule removed) to k = 4 on
  transfer      = lab features (Step 4: interpolation, average reference, ICA)
  re-selection  = native features
  F = 1(1 - BA_inner) + 0.05 k/60 + 0.5 max(0, BA_session_within - 0.5); size term constant at fixed k.
  Inner folds = Step 6's; session BA as step6n (5 contiguous chunks per session over C trials); ties -> first in pool.
Test: LDA(OAS) on NATIVE features of the selected channels (k = first 3 picks and all 4), outer-training C rows ->
outer-test C rows. Transfer is also tested on lab features (descriptive).
Secondary (same C rows): 100 random k-subsets of the pool (default_rng(fold), one stream per k), MI top-k (native),
eye-proxy regression (b) on both arms, fold-level means and paired 95% intervals, unique evaluations, wall time.
Own coverage: A2/A3 on each final subset's own channels.
Outputs: cache/step6r/<task>_fold<f>.json, step6r_runs.csv, step6r_per_participant.csv, step6r_summary.csv,
         step6r_tests.csv, step6r_coverage.csv, step6r_folds.csv
Usage: python step6r_matched_k.py [n_workers]   (log: step6r_run.log)
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
import raw_common as RC
from stats_common import wilcox, holm, ci

H = RC.HERE; OUT = f"{H}/cache/step6r"
A_, B_, G_ = 1.0, 0.05, 0.5; N_INNER, N_CHUNKS, N_RAND, K_MAX, KS = 5, 5, 100, 4, (3, 4)
POOL = list(RC.POOL_POST); assert len(POOL) == 27 and RC.CPZ not in POOL
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

# ---------------------------------------------------------------- common trial set C and features (RC row order)
_z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
_names = _z["feature_names"].astype(str)
keep4 = RC.meta.keep.astype(bool).values
assert (keep4[0::2] == keep4[1::2]).all()                                    # Step 4 keep is per trial
C = RC.keep_rows(POOL) & keep4 & RC.meta.included.astype(bool).values
y, part, sess, fold, cue = RC.y_all[C], RC.part_all[C], RC.sess_all[C], RC.fold_all[C], RC.cue_all[C]
rowsC = np.where(C)[0]
# native: (nC, 27, 9); lab: Step 4 features of the same channels, same feature order as names within channel
NAT = RC.Fr[C][:, POOL, :]
X4 = _z["X"][RC._order][C].astype(np.float64)
LAB = np.stack([X4[:, [i for i, n in enumerate(_names) if n.split("|")[0] == RC.CH[c]]] for c in POOL], 1)
assert LAB.shape == NAT.shape and np.isfinite(LAB).all() and np.isfinite(NAT).all()
NAT = RC.zs(NAT.reshape(len(y), -1), part).reshape(NAT.shape)
LAB = RC.zs(LAB.reshape(len(y), -1), part).reshape(LAB.shape)
E = RC.zs(RC.E_pre[C], part); E[~np.isfinite(E)] = 0.0
FEATS = {"transfer": LAB, "reselect": NAT}


def cols(ci_pos):                       # ci_pos: positions in POOL
    return [p for p in ci_pos]


def Xof(F3, ci_pos):
    return F3[:, ci_pos, :].reshape(len(y), -1)


def inner_sets(f):
    """Step 6's inner participant folds for outer fold f (as step6n)."""
    fold_main = np.array([RC.fold_of[p] for p in RC.part_main])
    otr = np.where(fold_main != f)[0]
    return [(set(RC.part_main[otr[a]]), set(RC.part_main[otr[b]]))
            for a, b in GroupKFold(N_INNER, shuffle=True, random_state=RC.SEED).split(otr, groups=RC.part_main[otr])]


def session_within(X, rows_p):
    """As step6n: 5 contiguous chunks per session over the participant's C trials; chunks lacking a class skipped."""
    s, cu = RC.sess_all[rows_p], RC.cue_all[rows_p]; chunk = np.full(len(rows_p), -1)
    for ss in (0, 1):
        ms = np.where(s == ss)[0]
        for i, tset in enumerate(np.array_split(np.unique(cu[ms]), N_CHUNKS)):
            chunk[ms[np.isin(cu[ms], tset)]] = i
    v = []
    for i in range(N_CHUNKS):
        tr, te = chunk != i, chunk == i
        if len(np.unique(s[tr])) < 2 or len(np.unique(s[te])) < 2: continue
        w, b = RC.ClassStats(X[tr], s[tr]).fit()
        v.append(balanced_accuracy_score(s[te], (X[te] @ w + b > 0).astype(int)))
    return float(np.mean(v)) if v else np.nan


def outer_eval(F3, ci_pos, f, eog=False):
    X = Xof(F3, ci_pos); tr, te = fold != f, fold == f
    Xtr, Xte = X[tr], X[te]
    if eog:
        A = np.c_[np.ones(tr.sum()), E[tr]]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
        Xtr = Xtr - A @ B; Xte = Xte - np.c_[np.ones(te.sum()), E[te]] @ B
    pr = RC.lda().fit(Xtr, y[tr]).predict(Xte)
    spr = RC.lda().fit(X[tr], sess[tr]).predict(X[te]) if not eog else None
    out = {}
    for p in sorted(np.unique(part[te])):
        mt = part[te] == p; d = dict(ba=balanced_accuracy_score(y[te][mt], pr[mt]))
        if not eog:
            d.update(f1=f1_score(y[te][mt], pr[mt], average="macro"),
                     session_ba_within=session_within(X[part == p], rowsC[part == p]),
                     session_ba_across=balanced_accuracy_score(sess[te][mt], spr[mt]), trials_C=int(mt.sum() // 2))
        out[p] = d
    return out


def run(task):
    name, f = task
    out = f"{OUT}/{name}_fold{f}.json"
    if os.path.exists(out):
        return json.load(open(out)), True
    t0 = time.time()
    if name == "baselines":
        res = dict(task=name, fold=f, random={}, mi={})
        tr = fold != f
        mi = mutual_info_classif(NAT[tr].reshape(tr.sum(), -1), y[tr], random_state=RC.SEED).reshape(27, 9).sum(1)
        order = list(np.argsort(-mi, kind="stable"))
        for k in KS:
            res["mi"][k] = dict(channels=[RC.CH[POOL[i]] for i in order[:k]],
                                pp=outer_eval(NAT, order[:k], f))
            rng = np.random.default_rng(f)
            draws = [sorted(rng.choice(27, k, replace=False)) for _ in range(N_RAND)]
            ev = [outer_eval(NAT, d, f) for d in draws]
            res["random"][k] = {p: [e[p]["ba"] for e in ev] for p in ev[0]}
        res["seconds"] = time.time() - t0
        json.dump(res, open(out, "w"), default=float); return res, False

    F3 = FEATS[name]; inner = inner_sets(f)
    otr_subs = sorted(set().union(*[a | b for a, b in inner]))
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        for p in a: wpart[p] += 1.0 / (len(a) * N_INNER)
    memo = {}

    def fitness(ci_pos):
        key = tuple(sorted(ci_pos))
        if key in memo: return memo[key]
        X = Xof(F3, list(key)); bas = []
        for a, b in inner:
            trm = np.isin(part, list(a)); tem = np.isin(part, list(b))
            w, bb = RC.ClassStats(X[trm], y[trm]).fit(); pr = (X[tem] @ w + bb > 0).astype(int)
            bas.append(np.mean([balanced_accuracy_score(y[tem][part[tem] == q], pr[part[tem] == q])
                                for q in np.unique(part[tem])]))
        ba_s, wsum = 0.0, 0.0
        for p in otr_subs:
            m = part == p
            v = session_within(X[m], rowsC[m]) if m.any() else np.nan
            if np.isfinite(v): ba_s += wpart[p] * v; wsum += wpart[p]
        ba_s /= wsum; ba_t = float(np.mean(bas))
        memo[key] = (A_ * (1 - ba_t) + B_ * len(key) / 60 + G_ * max(0.0, ba_s - 0.5), ba_t, ba_s)
        return memo[key]

    cur, path = [], []
    while len(cur) < K_MAX:                                              # forced: no stopping rule
        cands = [c for c in range(27) if c not in cur]
        fs = [fitness(cur + [c])[0] for c in cands]; j = int(np.argmin(fs))  # ties -> first in pool order
        cur = cur + [cands[j]]; Fv, bt, bs = memo[tuple(sorted(cur))]
        path.append(dict(k=len(cur), channel=RC.CH[POOL[cands[j]]], F=Fv, BA_target_inner=bt, BA_session_within_inner=bs))
    t_search = time.time() - t0
    res = dict(task=name, fold=f, path=path, n_eval_unique=len(memo), seconds_search=t_search, test={})
    for k in KS:
        sel = cur[:k]
        res["test"][k] = dict(channels=[RC.CH[POOL[c]] for c in sel],
                              native=outer_eval(NAT, sel, f), native_eog=outer_eval(NAT, sel, f, eog=True))
        if name == "transfer":
            res["test"][k]["lab"] = outer_eval(LAB, sel, f)
    res["seconds_total"] = time.time() - t0
    json.dump(res, open(out, "w"), default=float)
    return res, False


def signflip(ba, n_perm=10000):
    rng = np.random.default_rng(0)
    ba = np.asarray(ba, float); signs = rng.choice([-1, 1], size=(n_perm, len(ba)))
    null = (signs * (ba - 0.5)).mean(1)
    return float((1 + np.sum(null >= ba.mean() - 0.5)) / (n_perm + 1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    nC = int(C.sum() // 2)
    log(f"common trial set C: {nC} trials ({int(C.sum())} windows) of {len(C) // 2}; participants {len(np.unique(part))}")
    log(f"pool (27): {' '.join(RC.CH[c] for c in POOL)}")
    tasks = [(n, f) for f in range(10) for n in ("transfer", "reselect", "baselines")]
    R = {}
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, cached) in enumerate(pool.imap_unordered(run, tasks)):
            R[(r["task"], r["fold"])] = r
            msg = (f"path {' '.join(x['channel'] for x in r['path'])} | evals {r['n_eval_unique']} "
                   f"search {r['seconds_search']:.0f} s" if r["task"] != "baselines" else f"{r['seconds']:.0f} s")
            log(f"[{i + 1}/{len(tasks)}] {r['task']} fold {r['fold']}: {msg}{' (cached)' if cached else ''}")
    js = lambda d: {str(k): v for k, v in d.items()}

    # ---------------- runs
    runs = []
    for (n, f), r in sorted(R.items()):
        if n == "baselines":
            for k in KS: runs.append(dict(arm=f"MI top-k", fold=f, k=k, channels=" ".join(r["mi"][str(k)]["channels"]
                                          if str(k) in r["mi"] else r["mi"][k]["channels"])))
            continue
        T = js(r["test"])
        for k in KS:
            pk = r["path"][k - 1]
            runs.append(dict(arm=n, fold=f, k=k, channels=" ".join(T[str(k)]["channels"]), F_inner=pk["F"],
                             BA_target_inner=pk["BA_target_inner"], BA_session_within_inner=pk["BA_session_within_inner"],
                             n_eval_unique=r["n_eval_unique"], seconds_search=r["seconds_search"]))
    RU = pd.DataFrame(runs); RU.to_csv(f"{H}/step6r_runs.csv", index=False)

    # ---------------- per participant
    rows = []
    for f in range(10):
        tr_, re_, bl = R[("transfer", f)], R[("reselect", f)], R[("baselines", f)]
        for k in KS:
            sk = str(k); Tt, Tr = js(tr_["test"])[sk], js(re_["test"])[sk]
            mi = js(bl["mi"])[sk]; rnd = js(bl["random"])[sk]
            for p in Tt["native"]:
                d = dict(fold=f, k=k, participant=p, trials_C=Tt["native"][p]["trials_C"])
                for arm, T in [("transfer", Tt), ("reselect", Tr)]:
                    for m in ["ba", "f1", "session_ba_within", "session_ba_across"]:
                        d[f"{arm}_{m}"] = T["native"][p][m]
                    d[f"{arm}_ba_eogreg"] = T["native_eog"][p]["ba"]
                d["transfer_ba_lab"] = Tt["lab"][p]["ba"]
                d["mi_ba"] = mi["pp"][p]["ba"]; rb = np.array(rnd[p], float)
                d["rnd_ba"] = rb.mean(); d["rnd_percentile_reselect"] = 100 * np.mean(rb < d["reselect_ba"])
                d["rnd_percentile_transfer"] = 100 * np.mean(rb < d["transfer_ba"])
                rows.append(d)
    P = pd.DataFrame(rows).sort_values(["k", "participant"]).reset_index(drop=True)
    assert P.groupby("k").size().eq(47).all()
    P.to_csv(f"{H}/step6r_per_participant.csv", index=False)

    # ---------------- own coverage (A2/A3 on each final subset's own channels)
    cov = []
    for _, r in RU[RU.arm.isin(["transfer", "reselect"])].iterrows():
        ci_ = [RC.CH.index(c) for c in r.channels.split()]; keep = RC.keep_rows(ci_) & RC.meta.included.astype(bool).values
        for p in sorted(pp for pp, ff in RC.fold_of.items() if ff == r.fold):
            for s_, sl in [(0, "avatar"), (1, "stick")]:
                m = (RC.part_all == p) & (RC.sess_all == s_)
                cov.append(dict(arm=r.arm, fold=r.fold, k=r.k, participant=p, session=sl, n_trials=int(m.sum() // 2),
                                kept_own=int((keep & m).sum() // 2), kept_C=int((C & m).sum() // 2)))
    CV = pd.DataFrame(cov); CV.to_csv(f"{H}/step6r_coverage.csv", index=False)

    # ---------------- summary
    S = []
    for k, g in P.groupby("k"):
        for col, lab, role in [("reselect_ba", "re-selection", "primary"), ("transfer_ba", "transfer", "primary"),
                               ("reselect_ba_eogreg", "re-selection (b)", "secondary"),
                               ("transfer_ba_eogreg", "transfer (b)", "secondary"),
                               ("transfer_ba_lab", "transfer tested on lab features", "descriptive"),
                               ("rnd_ba", "random k-subsets (mean of 100)", "secondary"), ("mi_ba", "MI top-k", "secondary")]:
            mu, lo, hi = ci(g[col])
            d = dict(k=k, model=lab, role=role, n=len(g), mean_ba=mu, sd=g[col].std(ddof=1), ci_low=lo, ci_high=hi,
                     p_signflip=signflip(g[col]) if col != "rnd_ba" else np.nan)
            arm = "reselect" if col.startswith("reselect") else ("transfer" if col.startswith("transfer") else None)
            if arm and col == f"{arm}_ba":
                d.update(f1_mean=g[f"{arm}_f1"].mean(), session_ba_within=g[f"{arm}_session_ba_within"].mean(),
                         session_ba_across=g[f"{arm}_session_ba_across"].mean(),
                         rnd_percentile_mean=g[f"rnd_percentile_{arm}"].mean())
                rk = RU[(RU.arm == arm) & (RU.k == k)]
                d.update(n_eval_unique_mean=rk.n_eval_unique.mean(), search_minutes_median=rk.seconds_search.median() / 60,
                         kuncheva_across_folds=__import__("stats_common").kuncheva([c.split() for c in rk.channels], n=27)[0])
                cv = CV[(CV.arm == arm) & (CV.k == k)]
                d.update(trials_C=int(cv.kept_C.sum()), trials_own=int(cv.kept_own.sum()),
                         participants_session_lt20_C=int(cv[cv.kept_C < 20].participant.nunique()),
                         participants_session_lt20_own=int(cv[cv.kept_own < 20].participant.nunique()))
            S.append(d)
    S = pd.DataFrame(S); S.to_csv(f"{H}/step6r_summary.csv", index=False)

    # ---------------- fold-level means and paired intervals (secondary)
    FD = []
    for (k, f), g in P.groupby(["k", "fold"]):
        FD.append(dict(k=k, fold=f, n=len(g), reselect_minus_transfer=(g.reselect_ba - g.transfer_ba).mean(),
                       reselect_minus_transfer_eogreg=(g.reselect_ba_eogreg - g.transfer_ba_eogreg).mean(),
                       channels_transfer=RU[(RU.arm == "transfer") & (RU.k == k) & (RU.fold == f)].channels.iloc[0],
                       channels_reselect=RU[(RU.arm == "reselect") & (RU.k == k) & (RU.fold == f)].channels.iloc[0]))
        FD[-1]["overlap"] = len(set(FD[-1]["channels_transfer"].split()) & set(FD[-1]["channels_reselect"].split()))
    FD = pd.DataFrame(FD); FD.to_csv(f"{H}/step6r_folds.csv", index=False)

    # ---------------- tests
    T = []
    for k, g in P.groupby("k"):
        g = g.set_index("participant").sort_index()
        dd = g.reselect_ba - g.transfer_ba; mu, lo, hi = ci(dd)
        T.append(dict(family="primary (Holm 2)", k=k, a="re-selection", b="transfer", paired_ci_low=lo, paired_ci_high=hi,
                      **wilcox(g.reselect_ba, g.transfer_ba)))
    for k, g in P.groupby("k"):
        g = g.set_index("participant").sort_index()
        for arm in ["reselect", "transfer"]:
            for col, lab in [("rnd_ba", "random k-subsets (mean of 100)"), ("mi_ba", "MI top-k")]:
                mu, lo, hi = ci(g[f"{arm}_ba"] - g[col])
                T.append(dict(family="secondary (Holm 8)", k=k, a=arm, b=lab, paired_ci_low=lo, paired_ci_high=hi,
                              **wilcox(g[f"{arm}_ba"], g[col])))
    for k, g in P.groupby("k"):
        g = g.set_index("participant").sort_index()
        mu, lo, hi = ci(g.reselect_ba_eogreg - g.transfer_ba_eogreg)
        T.append(dict(family="secondary, descriptive", k=k, a="re-selection (b)", b="transfer (b)",
                      paired_ci_low=lo, paired_ci_high=hi, **wilcox(g.reselect_ba_eogreg, g.transfer_ba_eogreg)))
        mu, lo, hi = ci(g.transfer_ba - g.transfer_ba_lab)
        T.append(dict(family="descriptive", k=k, a="transfer, native test", b="transfer, lab test",
                      paired_ci_low=lo, paired_ci_high=hi, **wilcox(g.transfer_ba, g.transfer_ba_lab)))
    T = pd.DataFrame(T); T["p_holm"] = np.nan
    for fam in ["primary (Holm 2)", "secondary (Holm 8)"]:
        m = T.family == fam; T.loc[m, "p_holm"] = holm(T.loc[m, "p_wilcoxon"])
    T.to_csv(f"{H}/step6r_tests.csv", index=False)
    pd.set_option("display.width", 250)
    log("\n" + RU[RU.arm != "MI top-k"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + FD.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
