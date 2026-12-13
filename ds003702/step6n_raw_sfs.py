"""Step 6n: deployment-native SFS on raw CPz-referenced features, CPz never a candidate.
Pools: all59 (59 sites except CPz) and post27 (Step 5b posterior mask minus CPz). For every evaluated subset the
A2/A3 trial rules use that subset's channels only and features are z-scored within participant on kept windows.
SFS on F = 1(1-BA_t) + 0.05 k/60 + 0.5 max(0, BA_s - 0.5); inner folds = Step 6's inner participant folds.
Matched baselines per fold from the same pool: 100 random subsets at k (default_rng(fold)), MI top-k, pool-all.
Outputs: cache/step6n/<pool>_fold<f>.json, step6n_runs.csv, step6n_per_participant.csv, step6n_summary.csv,
         step6n_tests.csv
Usage: python step6n_raw_sfs.py [n_workers]  (default 14); progress: step6n_run.log
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"                                   # before the numpy import
sys.argv = sys.argv[:1]
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import raw_common as RC
from stats_common import wilcox, holm, ci

H = RC.HERE; OUT = f"{H}/cache/step6n"
A_, B_, G_ = 1.0, 0.05, 0.5; N_INNER, N_CHUNKS, N_RAND = 5, 5, 100
POOLS = {"all59": RC.POOL_ALL, "post27": RC.POOL_POST}
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

y_all, part_all, sess_all, cue_all = RC.y_all, RC.part_all, RC.sess_all, RC.cue_all
fold_main = np.array([RC.fold_of[p] for p in RC.part_main])


def inner_sets(f):
    """Step 6's inner participant folds for outer fold f (GroupKFold on Step 6 rows, as step6_selection)."""
    otr = np.where(fold_main != f)[0]
    return [(set(RC.part_main[otr[a]]), set(RC.part_main[otr[b]]))
            for a, b in GroupKFold(N_INNER, shuffle=True, random_state=RC.SEED).split(otr, groups=RC.part_main[otr])]


def session_within(X, rows_p):
    """Within-participant session BA: 5 contiguous chunks per session over kept trials; chunks lacking a class skipped."""
    s, cue = sess_all[rows_p], cue_all[rows_p]; chunk = np.full(len(rows_p), -1)
    for ss in (0, 1):
        ms = np.where(s == ss)[0]
        for i, tset in enumerate(np.array_split(np.unique(cue[ms]), N_CHUNKS)):
            chunk[ms[np.isin(cue[ms], tset)]] = i
    v = []
    for i in range(N_CHUNKS):
        tr, te = chunk != i, chunk == i
        if len(np.unique(s[tr])) < 2 or len(np.unique(s[te])) < 2: continue
        w, b = RC.ClassStats(X[tr], s[tr]).fit()
        v.append(balanced_accuracy_score(s[te], (X[te] @ w + b > 0).astype(int)))
    return float(np.mean(v)) if v else np.nan


def outer_eval(ci_, f):
    """Outer-fold evaluation of subset ci_: per test participant, target BA and within-participant session BA."""
    keep = RC.keep_rows(ci_); X = RC.feats(ci_, keep)
    y, part, fo = y_all[keep], part_all[keep], RC.fold_all[keep]; tr, te = fo != f, fo == f
    w, b = RC.ClassStats(X[tr], y[tr]).fit(); pr = (X[te] @ w + b > 0).astype(int)
    rows = np.where(keep)[0]; out = {}
    for p in sorted(p for p, ff in RC.fold_of.items() if ff == f):
        mt = part[te] == p
        if mt.sum() == 0:
            out[p] = (np.nan, np.nan, 0); continue
        out[p] = (balanced_accuracy_score(y[te][mt], pr[mt]), session_within(X[part == p], rows[part == p]),
                  int(mt.sum() // 2))
    return out


def run(task):
    pool_name, f = task
    out = f"{OUT}/{pool_name}_fold{f}.json"
    if os.path.exists(out):
        return json.load(open(out)), True
    t0 = time.time(); pool = POOLS[pool_name]
    inner = inner_sets(f)
    otr_subs = sorted(set().union(*[a | b for a, b in inner]))
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        for p in a: wpart[p] += 1.0 / (len(a) * N_INNER)
    memo, curve = {}, []

    def fitness(ci_):
        key = tuple(sorted(ci_))
        if key in memo: return memo[key][0]
        keep = RC.keep_rows(key); X = RC.feats(key, keep)
        y, part = y_all[keep], part_all[keep]; rows = np.where(keep)[0]
        bas = []
        for a, b in inner:
            tr = np.isin(part, list(a)); te = np.isin(part, list(b))
            w, bb = RC.ClassStats(X[tr], y[tr]).fit(); pr = (X[te] @ w + bb > 0).astype(int)
            bas.append(np.mean([balanced_accuracy_score(y[te][part[te] == q], pr[part[te] == q])
                                for q in np.unique(part[te])]))
        ba_s = 0.0; wsum = 0.0
        for p in otr_subs:
            v = session_within(X[part == p], rows[part == p]) if (part == p).any() else np.nan
            if np.isfinite(v): ba_s += wpart[p] * v; wsum += wpart[p]
        ba_s = ba_s / wsum; ba_t = float(np.mean(bas))
        F = A_ * (1 - ba_t) + B_ * len(key) / 60 + G_ * max(0.0, ba_s - 0.5)
        memo[key] = (F, ba_t, ba_s); return F

    cur, cur_f = [], np.inf
    while True:
        cands = [c for c in pool if c not in cur]
        if not cands: break
        fs = [fitness(cur + [c]) for c in cands]; j = int(np.argmin(fs))
        if fs[j] < cur_f:
            cur = cur + [cands[j]]; cur_f = fs[j]; curve.append(cur_f)
        else:
            break
    F, ba_t, ba_s = memo[tuple(sorted(cur))]; k = len(cur); t_search = time.time() - t0

    res = dict(pool=pool_name, fold=f, channels=[RC.CH[c] for c in cur], k=k, F=F, BA_target_inner=ba_t,
               BA_session_within_inner=ba_s, n_eval=len(memo), curve=curve, seconds_search=t_search)
    pp = {p: dict(sel=v) for p, v in outer_eval(cur, f).items()}
    # random subsets at k
    rng = np.random.default_rng(f)
    rnd = [outer_eval(list(rng.choice(pool, k, replace=False)), f) for _ in range(N_RAND)]
    for p in pp: pp[p]["rnd"] = [r[p] for r in rnd]
    # MI top-k: per channel, its own kept windows, outer-training rows only
    mi = []
    for c in pool:
        keep = RC.keep_rows([c]); X = RC.feats([c], keep); tr = RC.fold_all[keep] != f
        mi.append(mutual_info_classif(X[tr], y_all[keep][tr], random_state=RC.SEED).sum())
    mi_ch = [pool[i] for i in np.argsort(-np.array(mi), kind="stable")[:k]]
    res["mi_channels"] = [RC.CH[c] for c in mi_ch]
    for p, v in outer_eval(mi_ch, f).items(): pp[p]["mi"] = v
    for p, v in outer_eval(pool, f).items(): pp[p]["pool_all"] = v
    res["per_participant"] = pp; res["seconds_total"] = time.time() - t0
    json.dump(res, open(out, "w"), default=float)
    return res, False


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = [(p, f) for p in POOLS for f in range(10)]
    log(f"{len(tasks)} tasks (2 pools x 10 folds), {N_WORKERS} workers; pools: all59 {len(RC.POOL_ALL)}, "
        f"post27 {len(RC.POOL_POST)}: {' '.join(RC.CH[c] for c in RC.POOL_POST)}")
    R = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, cached) in enumerate(pool.imap_unordered(run, tasks)):
            R.append(r)
            log(f"[{i + 1}/{len(tasks)}] {r['pool']} fold {r['fold']}: k={r['k']} {' '.join(r['channels'])} | "
                f"F={r['F']:.4f} evals={r['n_eval']} search {r['seconds_search']:.0f} s, total {r['seconds_total']:.0f} s"
                f"{' (cached)' if cached else ''} | MI: {' '.join(r['mi_channels'])}")
    R.sort(key=lambda r: (r["pool"], r["fold"]))
    pd.DataFrame([{k: (" ".join(v) if isinstance(v, list) and k != "curve" else v) for k, v in r.items()
                   if k not in ("per_participant", "curve")} for r in R]).to_csv(f"{H}/step6n_runs.csv", index=False)
    rows = []
    for r in R:
        for p, d in r["per_participant"].items():
            rb = np.array([x[0] for x in d["rnd"]], float); rs = np.array([x[1] for x in d["rnd"]], float)
            rows.append(dict(pool=r["pool"], fold=r["fold"], participant=p, k=r["k"],
                             ba=d["sel"][0], session_ba=d["sel"][1], trials_kept=d["sel"][2],
                             rnd_ba=np.nanmean(rb), rnd_session=np.nanmean(rs), rnd_percentile=np.mean(rb < d["sel"][0]) * 100,
                             mi_ba=d["mi"][0], mi_session=d["mi"][1],
                             pool_all_ba=d["pool_all"][0], pool_all_trials=d["pool_all"][2]))
    P = pd.DataFrame(rows); P.to_csv(f"{H}/step6n_per_participant.csv", index=False)
    M = pd.read_csv(f"{H}/step6m_per_participant.csv")
    ref = {m: M[M.method == m].set_index("participant").ba_raw for m in ["SFS", "GA", "BGWO"]}

    S, T = [], []
    for pn, g in P.groupby("pool", sort=False):
        g = g.set_index("participant").sort_index(); r = [x for x in R if x["pool"] == pn]

        for col, lab in [("ba", "deployment-native SFS"), ("rnd_ba", "random at matched k"), ("mi_ba", "MI top-k"),
                         ("pool_all_ba", "all pool channels")]:
            v = g[col].dropna(); mu, lo, hi = ci(v)
            S.append(dict(pool=pn, model=lab, n=len(v), mean_ba=mu, ci_low=lo, ci_high=hi,
                          k_mean=np.mean([x["k"] for x in r]) if col != "pool_all_ba" else len(POOLS[pn]),
                          trials_kept=int(g.trials_kept.sum()) if col == "ba" else (int(g.pool_all_trials.sum()) if col == "pool_all_ba" else np.nan)))
        S[-4]["session_ba_within"] = g.session_ba.mean(); S[-3]["session_ba_within"] = g.rnd_session.mean()
        S[-2]["session_ba_within"] = g.mi_session.mean()
        S[-4]["evals_mean"] = np.mean([x["n_eval"] for x in r]); S[-4]["search_min_median"] = np.median([x["seconds_search"] for x in r]) / 60
        S[-4]["participants_ge_95th_pct_of_random"] = int((g.rnd_percentile >= 95).sum())
        tt = []
        for b, lab in [(g.rnd_ba, "random at matched k"), (g.mi_ba, "MI top-k"), (g.pool_all_ba, "all pool channels"),
                       (ref["SFS"], "SFS transfer, raw (§9h)"), (ref["GA"], "GA raw (§9e)"), (ref["BGWO"], "BGWO raw (§9e)")]:
            d = pd.concat([g.ba, b.rename("b")], axis=1).dropna()
            tt.append(dict(family=f"target BA, {pn} (Holm 6)", pool=pn, vs=lab, n=len(d), sel_mean=d.ba.mean(),
                           ref_mean=d.b.mean(), **wilcox(d.ba, d.b)))
        tt = pd.DataFrame(tt); tt["p_holm"] = holm(tt.p_wilcoxon); T.append(tt)
    ss = []
    for pn, g in P.groupby("pool", sort=False):
        for col, lab in [("rnd_session", "random at matched k"), ("mi_session", "MI top-k")]:
            d = g[["session_ba", col]].dropna()
            ss.append(dict(family="session BA (Holm 4)", pool=pn, vs=lab, n=len(d), sel_mean=d.session_ba.mean(),
                           ref_mean=d[col].mean(), **wilcox(d.session_ba, d[col])))
    ss = pd.DataFrame(ss); ss["p_holm"] = holm(ss.p_wilcoxon); T.append(ss)
    S = pd.DataFrame(S); S.to_csv(f"{H}/step6n_summary.csv", index=False)
    T = pd.concat(T, ignore_index=True); T.to_csv(f"{H}/step6n_tests.csv", index=False)
    pd.set_option("display.width", 250)
    log("\n" + S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
