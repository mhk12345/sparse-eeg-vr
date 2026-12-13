"""Step 6p (ANALYSIS_PLAN.md §9n): fixed-k BGWO, GA and BPSO under headset conditions.
Everything as §9l re-selection (step6r_matched_k: posterior 27 pool without CPz, native features, common trial set C,
inner folds, session term, F with alpha 1 / beta 0.05 / gamma 0.5); only the search differs.
Budget 1,000 evaluations (20 x 50), seed default_rng(fold); exactly k of 27 bits on: random k-subset initialisation,
operators as Step 6/6f on 27 bits, uniform random repair to k after every operator output.
Outputs: cache/step6p/<algo>_k<k>_fold<f>.json, step6p_runs.csv, step6p_per_participant.csv, step6p_convergence.csv,
         step6p_summary.csv, step6p_tests.csv        log: step6p_run.log
Usage: python step6p_fixedk.py [n_workers]
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 18
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
import step6r_matched_k as R          # data (C rows, native features), inner folds, session term, outer_eval
import raw_common as RC
from stats_common import wilcox, holm, ci, kuncheva

H = R.H; NB, N_POP = 27, 20
N_ITER = int(os.environ.get("STEP6P_SMOKE_NITER", 50))          # smoke test only; the reported run uses 50
OUT = f"{H}/cache/step6p" if N_ITER == 50 else f"{H}/cache/step6p_smoke"
ALGOS, KS = ["bgwo", "ga", "bpso"], (3, 4)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)
NAT, part, y = R.NAT, R.part, R.y


def make_fitness(f):
    inner = R.inner_sets(f)
    otr_subs = sorted(set().union(*[a | b for a, b in inner]))
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        for p in a: wpart[p] += 1.0 / (len(a) * R.N_INNER)
    memo = {}

    def fitness(bits):                                   # identical computation to step6r run.fitness
        key = tuple(np.where(bits)[0])
        if key in memo: return memo[key][0]
        X = R.Xof(NAT, list(key)); bas = []
        for a, b in inner:
            trm = np.isin(part, list(a)); tem = np.isin(part, list(b))
            w, bb = RC.ClassStats(X[trm], y[trm]).fit(); pr = (X[tem] @ w + bb > 0).astype(int)
            bas.append(np.mean([balanced_accuracy_score(y[tem][part[tem] == q], pr[part[tem] == q])
                                for q in np.unique(part[tem])]))
        ba_s, wsum = 0.0, 0.0
        for p in otr_subs:
            m = part == p
            v = R.session_within(X[m], R.rowsC[m]) if m.any() else np.nan
            if np.isfinite(v): ba_s += wpart[p] * v; wsum += wpart[p]
        ba_s /= wsum; ba_t = float(np.mean(bas))
        memo[key] = (R.A_ * (1 - ba_t) + R.B_ * len(key) / 60 + R.G_ * max(0.0, ba_s - 0.5), ba_t, ba_s)
        return memo[key][0]
    return fitness, memo


def repair(b, k, rng):
    b = b.copy(); on = np.where(b)[0]
    if len(on) > k: b[rng.choice(on, len(on) - k, replace=False)] = False
    elif len(on) < k: b[rng.choice(np.where(~b)[0], k - len(on), replace=False)] = True
    return b


def run(task):
    algo, k, f = task
    out = f"{OUT}/{algo}_k{k}_fold{f}.json"
    if os.path.exists(out):
        return json.load(open(out)), True
    t0 = time.time(); fitness, memo = make_fitness(f); n_calls = [0]
    def fit_(b):
        n_calls[0] += 1; return fitness(b)
    rng = np.random.default_rng(f)
    pop = np.zeros((N_POP, NB), bool)
    for i in range(N_POP): pop[i, rng.choice(NB, k, replace=False)] = True
    curve = []
    if algo in ("bgwo", "ga"):
        fit = np.array([fit_(b) for b in pop])
        best_bits, best_f = pop[np.argmin(fit)].copy(), fit.min()
        if algo == "bgwo":
            arch = sorted(zip(fit, range(N_POP)))[:3]
            leaders = [pop[i].copy() for _, i in arch]; lf = [v for v, _ in arch]
            def update_leaders(cands):
                nonlocal leaders, lf
                allc = list(zip(lf, [l.tobytes() for l in leaders], leaders)) + cands
                seen, nl, nf = set(), [], []
                for v, key, b in sorted(allc, key=lambda t: t[0]):
                    if key in seen: continue
                    seen.add(key); nl.append(b.copy()); nf.append(v)
                    if len(nl) == 3: break
                leaders, lf = nl, nf
            curve.append(lf[0])
            for it in range(1, N_ITER):
                a = 2 - 2 * it / (N_ITER - 1); L = np.array(leaders, float)
                for i in range(N_POP):
                    xs = [L[j] - (2 * a * rng.random(NB) - a) * np.abs(2 * rng.random(NB) * L[j] - pop[i]) for j in range(len(L))]
                    pop[i] = repair(rng.random(NB) < 1 / (1 + np.exp(-10 * (np.mean(xs, 0) - 0.5))), k, rng)
                    fit[i] = fit_(pop[i])
                update_leaders([(fit[i], pop[i].tobytes(), pop[i]) for i in range(N_POP)])
                curve.append(lf[0])
            best_bits, best_f = leaders[0], lf[0]
        else:
            curve.append(best_f)
            for g in range(1, N_ITER):
                order = np.argsort(fit); new = [pop[order[0]].copy(), pop[order[1]].copy()]
                def tour():
                    c = rng.choice(N_POP, 3, replace=False); return pop[c[np.argmin(fit[c])]]
                while len(new) < N_POP:
                    p1, p2 = tour(), tour()
                    if rng.random() < 0.8:
                        m = rng.random(NB) < 0.5; c1, c2 = np.where(m, p1, p2), np.where(m, p2, p1)
                    else:
                        c1, c2 = p1.copy(), p2.copy()
                    for c in (c1, c2):
                        if len(new) < N_POP:
                            new.append(repair(c ^ (rng.random(NB) < 1 / NB), k, rng))
                pop = np.array(new); fit = np.array([fit_(b) for b in pop])
                if fit.min() < best_f: best_f, best_bits = fit.min(), pop[np.argmin(fit)].copy()
                curve.append(best_f)
    else:  # bpso
        x = pop; v = rng.uniform(-1, 1, (N_POP, NB))
        fit = np.array([fit_(b) for b in x])
        pb, pbf = x.copy(), fit.copy(); gi = np.argmin(pbf); gb, gbf = pb[gi].copy(), pbf[gi]
        curve.append(gbf)
        for it in range(1, N_ITER):
            w = 0.9 - 0.5 * (it - 1) / (N_ITER - 2)
            r1, r2 = rng.random((N_POP, NB)), rng.random((N_POP, NB))
            v = np.clip(w * v + 2 * r1 * (pb.astype(float) - x) + 2 * r2 * (gb.astype(float) - x), -6, 6)
            x = x ^ (rng.random((N_POP, NB)) < np.abs(np.tanh(v)))
            x = np.array([repair(b, k, rng) for b in x])
            fit = np.array([fit_(b) for b in x])
            better = fit < pbf; pb[better], pbf[better] = x[better], fit[better]
            gi = np.argmin(pbf)
            if pbf[gi] < gbf: gb, gbf = pb[gi].copy(), pbf[gi]
            curve.append(gbf)
        best_bits, best_f = gb, gbf
    assert best_bits.sum() == k
    sel = list(np.where(best_bits)[0]); Fv, bt, bs = memo[tuple(sel)]
    t_search = time.time() - t0
    res = dict(algo=algo, k=k, fold=f, channels=[RC.CH[R.POOL[c]] for c in sel], F=Fv, BA_target_inner=bt,
               BA_session_within_inner=bs, n_eval=n_calls[0], n_eval_unique=len(memo), curve=[float(c) for c in curve],
               seconds_search=t_search, native=R.outer_eval(NAT, sel, f), native_eog=R.outer_eval(NAT, sel, f, eog=True))
    json.dump(res, open(out, "w"), default=float)
    return res, False


def signflip(ba, n_perm=10000):
    rng = np.random.default_rng(0); ba = np.asarray(ba, float)
    null = (rng.choice([-1, 1], size=(n_perm, len(ba))) * (ba - 0.5)).mean(1)
    return float((1 + np.sum(null >= ba.mean() - 0.5)) / (n_perm + 1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = [(a, k, f) for f in range(10) for k in KS for a in ALGOS]
    log(f"{len(tasks)} runs (3 algorithms x k 3,4 x 10 folds), {N_WORKERS} workers; C = {int(R.C.sum() // 2)} trials")
    RES = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, cached) in enumerate(pool.imap_unordered(run, tasks)):
            RES.append(r)
            log(f"[{i + 1}/{len(tasks)}] {r['algo']} k={r['k']} fold {r['fold']}: {' '.join(r['channels'])} | F={r['F']:.4f} "
                f"| evals {r['n_eval']} unique {r['n_eval_unique']} | {r['seconds_search']:.0f} s{' (cached)' if cached else ''}")
    RES.sort(key=lambda r: (r["algo"], r["k"], r["fold"]))
    r6 = pd.read_csv(f"{H}/step6r_runs.csv"); p6 = pd.read_csv(f"{H}/step6r_per_participant.csv")
    runs = pd.DataFrame([{kk: (" ".join(v) if kk == "channels" else v) for kk, v in r.items()
                          if kk not in ("native", "native_eog", "curve")} for r in RES])
    sfs = r6[r6.arm == "reselect"].set_index(["k", "fold"])
    runs["F_sfs"] = [sfs.loc[(r.k, r.fold)].F_inner for r in runs.itertuples()]
    runs["channels_sfs"] = [sfs.loc[(r.k, r.fold)].channels for r in runs.itertuples()]
    runs["overlap_sfs"] = [len(set(a.split()) & set(b.split())) for a, b in zip(runs.channels, runs.channels_sfs)]
    runs.to_csv(f"{H}/step6p_runs.csv", index=False)
    pd.DataFrame([dict(algo=r["algo"], k=r["k"], fold=r["fold"], it=i, best_F=c) for r in RES for i, c in enumerate(r["curve"])]
                 ).to_csv(f"{H}/step6p_convergence.csv", index=False)
    rows = []
    for r in RES:
        for p, d in r["native"].items():
            rows.append(dict(algo=r["algo"], k=r["k"], fold=r["fold"], participant=p, ba=d["ba"], f1=d["f1"],
                             session_ba_within=d["session_ba_within"], session_ba_across=d["session_ba_across"],
                             ba_eogreg=r["native_eog"][p]["ba"]))
    P = pd.DataFrame(rows); P.to_csv(f"{H}/step6p_per_participant.csv", index=False)

    S, T = [], []
    for (a, k), g in P.groupby(["algo", "k"]):
        g = g.set_index("participant").sort_index(); rk = runs[(runs.algo == a) & (runs.k == k)]
        mu, lo, hi = ci(g.ba); mb, lb, hb = ci(g.ba_eogreg)
        S.append(dict(algo=a, k=k, n=len(g), mean_ba=mu, ci_low=lo, ci_high=hi, p_signflip=signflip(g.ba), f1=g.f1.mean(),
                      session_ba_within=g.session_ba_within.mean(), session_ba_across=g.session_ba_across.mean(),
                      mean_ba_eogreg=mb, ci_low_eogreg=lb, ci_high_eogreg=hb, F_inner_mean=rk.F.mean(),
                      F_sfs_mean=rk.F_sfs.mean(), folds_F_below_sfs=int((rk.F < rk.F_sfs - 1e-12).sum()),
                      folds_F_equal_sfs=int((np.abs(rk.F - rk.F_sfs) <= 1e-12).sum()),
                      overlap_sfs_mean=rk.overlap_sfs.mean(), kuncheva=kuncheva([c.split() for c in rk.channels], n=27)[0],
                      evals_unique_mean=rk.n_eval_unique.mean(), evals_mean=rk.n_eval.mean(),
                      minutes_median=rk.seconds_search.median() / 60))
    for k in KS:
        b = p6[p6.k == k].set_index("participant").sort_index()
        mu, lo, hi = ci(b.reselect_ba)
        S.append(dict(algo="sfs (forced, §9l)", k=k, n=len(b), mean_ba=mu, ci_low=lo, ci_high=hi, p_signflip=signflip(b.reselect_ba),
                      mean_ba_eogreg=b.reselect_ba_eogreg.mean(), F_inner_mean=sfs.loc[k].F_inner.mean(), evals_unique_mean=102))
    Sd = pd.DataFrame(S); Sd.to_csv(f"{H}/step6p_summary.csv", index=False)
    fo = lambda p: RC.fold_of[p]
    for fam, refcol, lab in [("primary (Holm 6)", "reselect_ba", "§9l re-selection SFS"),
                             ("secondary (Holm 12)", "rnd_ba", "random k-subsets (mean of 100)"),
                             ("secondary (Holm 12)", "mi_ba", "MI top-k"),
                             ("descriptive", "transfer_ba", "§9l transfer"),
                             ("descriptive (b)", "reselect_ba_eogreg", "§9l re-selection SFS (b)")]:
        for (a, k), g in P.groupby(["algo", "k"]):
            g = g.set_index("participant").sort_index(); b = p6[p6.k == k].set_index("participant").sort_index()
            av = g.ba_eogreg if fam == "descriptive (b)" else g.ba
            d = av - b[refcol]; mu, lo, hi = ci(d); fm = d.groupby(d.index.map(fo)).mean()
            T.append(dict(family=fam, k=k, a=a, b=lab, paired_ci_low=lo, paired_ci_high=hi, folds_positive=int((fm > 0).sum()),
                          **wilcox(av, b[refcol])))
    Td = pd.DataFrame(T); Td["p_holm"] = np.nan
    for fam in ["primary (Holm 6)", "secondary (Holm 12)"]:
        m = Td.family == fam; Td.loc[m, "p_holm"] = holm(Td.loc[m, "p_wilcoxon"])
    Dd = []
    for (a, k), rk in runs.groupby(["algo", "k"]):
        Dd.append(dict(family="descriptive inner F (per fold, n = 10)", k=k, a=f"{a} inner F", b="SFS inner F",
                       **wilcox(rk.F.values, rk.F_sfs.values)))
    Td = pd.concat([Td, pd.DataFrame(Dd)], ignore_index=True); Td.to_csv(f"{H}/step6p_tests.csv", index=False)
    pd.set_option("display.width", 250)
    log("\n" + runs.drop(columns=["channels_sfs"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + Sd.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + Td.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
