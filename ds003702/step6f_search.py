"""Step 6f: extra seeds for BGWO/GA at default weights, plus SFS and BPSO.

Data, z-scoring, outer/inner folds, fitness, caches and LDA come from step6_selection (imported; no search on import).
Tasks:
  bgwo_default_s{1..4}, ga_default_s{1..4}: rng = default_rng(1000*s + fold); operators identical to Step 6
  bgwo_default_s0, ga_default_s0 (fold 0 only): reproduction of Step 6 (rng = default_rng(fold))
  sfs_default: greedy forward selection on F, stop when the best addition does not strictly lower F
  bpso_default: 20 particles x 50 iterations, V-shaped |tanh(v)| bit-flip, w 0.9->0.4, c1=c2=2, |v|<=6, v0~U(-1,1)
Outputs: cache/step6f/<name>_fold<f>.json, step6f_runs.csv, step6f_per_participant.csv, step6f_convergence.csv
Usage: python step6f_search.py [n_workers]   progress: step6f_run.log
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 14
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"                  # must precede the numpy import (as in step6_selection)
sys.argv = sys.argv[:1]
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
import step6_selection as S

OUT = f"{S.HERE}/cache/step6f"; H = S.HERE
A, B, G = 1, 0.05, 0.5
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def run(task):
    name, f = task
    out = f"{OUT}/{name}_fold{f}.json"
    if os.path.exists(out):
        return name, f, json.load(open(out)), True
    algo = name.split("_")[0]; seed = int(name.split("_s")[-1]) if "_s" in name else 0
    t0 = time.time()
    X, y, part, fold = S.X, S.y, S.part, S.fold
    otr = np.where(fold != f)[0]; ote = np.where(fold == f)[0]
    otr_subs = np.unique(part[otr])
    inner = list(GroupKFold(S.N_INNER, shuffle=True, random_state=S.SEED).split(otr, groups=part[otr]))
    tgt = [(S.ClassStats(X[otr[a]], y[otr[a]]), X[otr[b]], y[otr[b]], part[otr[b]]) for a, b in inner]
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        ps = np.unique(part[otr[a]])
        for p in ps: wpart[p] += 1.0 / (len(ps) * S.N_INNER)
    chidx = S.CHIDX["main"]; memo = {}; cnt = [0]

    def fitness(bits):
        cnt[0] += 1
        key = np.packbits(bits).tobytes()
        if key not in memo:
            k = int(bits.sum())
            if k == 0:
                memo[key] = (np.inf, np.nan, np.nan)
            else:
                idx = np.sort(np.concatenate([chidx[c] for c in np.where(bits)[0]]))
                bas = []
                for cs, Xte, yte, pte in tgt:
                    w, b = cs.fit(idx); pr = (Xte[:, idx] @ w + b > 0).astype(int)
                    bas.append(np.mean([balanced_accuracy_score(yte[pte == q], pr[pte == q]) for q in np.unique(pte)]))
                ba_t = float(np.mean(bas)); ba_s = float(sum(wpart[p] * S.session_within(p, idx) for p in otr_subs))
                memo[key] = (A * (1 - ba_t) + B * k / 60 + G * max(0.0, ba_s - 0.5), ba_t, ba_s)
        return memo[key][0]

    curve = []
    if algo in ("bgwo", "ga"):
        rng = np.random.default_rng(f if seed == 0 else 1000 * seed + f)
        pop = rng.random((S.N_POP, 60)) < 0.5
        fit = np.array([fitness(b) for b in pop])
        best_bits, best_f = pop[np.argmin(fit)].copy(), fit.min()
        if algo == "bgwo":                       # identical to step6_selection.run
            arch = sorted(zip(fit, range(S.N_POP)))[:3]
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
            for it in range(1, S.N_ITER):
                a = 2 - 2 * it / (S.N_ITER - 1)
                L = np.array(leaders, float)
                for i in range(S.N_POP):
                    xs = [L[j] - (2 * a * rng.random(60) - a) * np.abs(2 * rng.random(60) * L[j] - pop[i]) for j in range(3)]
                    pop[i] = rng.random(60) < 1 / (1 + np.exp(-10 * (np.mean(xs, 0) - 0.5)))
                    fit[i] = fitness(pop[i])
                update_leaders([(fit[i], pop[i].tobytes(), pop[i]) for i in range(S.N_POP)])
                curve.append(lf[0])
            best_bits, best_f = leaders[0], lf[0]
        else:                                    # identical to step6_selection.run
            curve.append(best_f)
            for g in range(1, S.N_ITER):
                order = np.argsort(fit); new = [pop[order[0]].copy(), pop[order[1]].copy()]
                def tour():
                    c = rng.choice(S.N_POP, 3, replace=False); return pop[c[np.argmin(fit[c])]]
                while len(new) < S.N_POP:
                    p1, p2 = tour(), tour()
                    if rng.random() < 0.8:
                        m = rng.random(60) < 0.5; c1, c2 = np.where(m, p1, p2), np.where(m, p2, p1)
                    else:
                        c1, c2 = p1.copy(), p2.copy()
                    for c in (c1, c2):
                        if len(new) < S.N_POP:
                            new.append(c ^ (rng.random(60) < 1 / 60))
                pop = np.array(new); fit = np.array([fitness(b) for b in pop])
                if fit.min() < best_f: best_f, best_bits = fit.min(), pop[np.argmin(fit)].copy()
                curve.append(best_f)
    elif algo == "bpso":
        rng = np.random.default_rng(f)
        x = rng.random((S.N_POP, 60)) < 0.5; v = rng.uniform(-1, 1, (S.N_POP, 60))
        fit = np.array([fitness(b) for b in x])
        pb, pbf = x.copy(), fit.copy(); gi = np.argmin(pbf); gb, gbf = pb[gi].copy(), pbf[gi]
        curve.append(gbf)
        for it in range(1, S.N_ITER):
            w = 0.9 - 0.5 * (it - 1) / (S.N_ITER - 2)
            r1, r2 = rng.random((S.N_POP, 60)), rng.random((S.N_POP, 60))
            v = np.clip(w * v + 2 * r1 * (pb.astype(float) - x) + 2 * r2 * (gb.astype(float) - x), -6, 6)
            flip = rng.random((S.N_POP, 60)) < np.abs(np.tanh(v))
            x = x ^ flip
            fit = np.array([fitness(b) for b in x])
            better = fit < pbf; pb[better], pbf[better] = x[better], fit[better]
            gi = np.argmin(pbf)
            if pbf[gi] < gbf: gb, gbf = pb[gi].copy(), pbf[gi]
            curve.append(gbf)
        best_bits, best_f = gb, gbf
    elif algo == "sfs":
        cur, cur_f = np.zeros(60, bool), np.inf
        while True:
            cands = [c for c in range(60) if not cur[c]]
            if not cands: break
            fs = []
            for c in cands:
                b = cur.copy(); b[c] = True; fs.append(fitness(b))
            j = int(np.argmin(fs))
            if fs[j] < cur_f:
                cur[cands[j]] = True; cur_f = fs[j]; curve.append(cur_f)
            else:
                break
        best_bits, best_f = cur, cur_f
    n_eval = cnt[0]
    _, ba_t, ba_s = memo[np.packbits(best_bits).tobytes()]
    ch = np.where(best_bits)[0]; idx = np.sort(np.concatenate([chidx[c] for c in ch]))
    pred = S.lda().fit(X[otr][:, idx], y[otr]).predict(X[ote][:, idx])
    pp = {}
    for p in np.unique(part[ote]):
        m = part[ote] == p
        pp[p] = dict(ba=balanced_accuracy_score(y[ote][m], pred[m]), f1=f1_score(y[ote][m], pred[m], average="macro"),
                     session_ba_within=S.session_within(p, idx))
    spred = S.lda().fit(X[otr][:, idx], S.sess[otr]).predict(X[ote][:, idx])
    for p in pp:
        m = part[ote] == p; pp[p]["session_ba_across"] = balanced_accuracy_score(S.sess[ote][m], spred[m])
    res = dict(config=name, algorithm=algo, seed=seed, fold=f, channels=[S.CH[c] for c in ch], k=int(len(ch)),
               F=float(best_f), BA_target_inner=ba_t, BA_session_within_inner=ba_s, n_eval=n_eval,
               n_unique_eval=len(memo), curve=[float(c) for c in curve],
               test_ba_mean=float(np.mean([v["ba"] for v in pp.values()])), per_participant=pp, seconds=time.time() - t0)
    json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    return name, f, res, False


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = [f"{a}_default_s{s}" for s in range(1, 5) for a in ("bgwo", "ga")]
    tasks = [("bgwo_default_s0", 0), ("ga_default_s0", 0)] + [(n, f) for n in names for f in range(10)] \
        + [(n, f) for n in ("sfs_default", "bpso_default") for f in range(10)]
    # longest-first scheduling: SFS/BPSO first is not needed; keep the listed order (seeds, then SFS/BPSO)
    log(f"{len(tasks)} runs, {N_WORKERS} workers")
    done = 0
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for name, f, r, cached in pool.imap_unordered(run, tasks):
            done += 1
            log(f"[{done}/{len(tasks)}] {name} fold {f}{' (cached)' if cached else ''}: k={r['k']} F={r['F']:.4f} "
                f"test BA={r['test_ba_mean']:.4f} evals={r['n_eval']} unique={r['n_unique_eval']} {r['seconds']:.0f} s | "
                f"{' '.join(r['channels'])}")
    s6 = pd.read_csv(f"{H}/step6_runs.csv")
    for a in ("bgwo", "ga"):
        r = json.load(open(f"{OUT}/{a}_default_s0_fold0.json"))
        ref = s6[(s6.config == f"{a}_default") & (s6.fold == 0)].iloc[0]
        same = sorted(r["channels"]) == sorted(ref.channels.split()) and abs(r["F"] - ref.F) < 1e-12
        log(f"reproduction {a} fold 0 seed 0: channels {' '.join(r['channels'])} vs Step 6 {ref.channels}; identical: {same}")
    runs, pps, curves = [], [], []
    for name, f in tasks:
        r = json.load(open(f"{OUT}/{name}_fold{f}.json"))
        runs.append({k: (" ".join(v) if k == "channels" else v) for k, v in r.items() if k not in ("curve", "per_participant")})
        pps += [dict(config=name, fold=f, participant=p, **v) for p, v in r["per_participant"].items()]
        curves += [dict(config=name, fold=f, iteration=i, best_F=c) for i, c in enumerate(r["curve"])]
    pd.DataFrame(runs).to_csv(f"{H}/step6f_runs.csv", index=False)
    pd.DataFrame(pps).to_csv(f"{H}/step6f_per_participant.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{H}/step6f_convergence.csv", index=False)
    log("done")
