"""Step R4 (ANALYSIS_PLAN §12A R4, §12B C-R4, §12G): headset-constrained analyses, both datasets.
Headset pipeline features (recording reference, filters only, no interpolation / average reference / ICA):
ds003846 set T (64 ch x 5), LDA priors equal; VR-HAND set S (61 ch x 9), primary windows (trial dropped if either fails).
For every evaluated subset: A2/A3 on the subset's channels only; within-participant z-scoring on kept rows.
Outer folds as stepR3a/R3b. Inner: GroupKFold(5, shuffle, seed 0) participant sets on outer-training participants.
  Transfer: full-montage SFS fold subsets (stepR3b_runs.csv) minus the reference; empty -> BA 0.5 for the fold.
  Re-selection: SFS (same F; k/65 or k/62) from pools 'all' (64 / 61) and 'post' (25 / 27 matched by name).
  Per pool and fold: 100 random subsets at k (default_rng(fold)), MI top-k (each channel's own kept rows), pool-all.
Tests: R3 family (Holm 3) and R4-baselines families (Holm 4 per pool); sensitivity without the empty-transfer folds.
Outputs: cache/stepR4/<ds>_<pool>_fold<f>.json, stepR4_runs.csv, stepR4_per_participant.csv, stepR4_summary.csv,
stepR4_tests.csv. Usage: python stepR4_headset.py [n_workers]; progress in stepR4_run.log
"""
import os
import sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
sys.argv = sys.argv[:1]
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC
from stepR3b_sfs import LDA, summarise, zs, A_, B_, G_, N_CHUNKS, N_INNER, N_OUTER, N_RAND, SEED

OUT = "cache/stepR4"
THRESH_UV = 150.0
MIN_PER_CLASS = 20          # §12H: a per-subset result counts only with >= 20 kept trials per class
POST27 = ['CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8', 'POz', 'O1', 'O2', 'CP3', 'CP4', 'P5', 'P1', 'P2',
          'P6', 'PO5', 'PO3', 'PO4', 'PO6', 'TP7', 'TP8', 'PO7', 'PO8', 'Oz']
EMPTY_FOLDS = {"ds003846": [0, 3, 4], "cisir": []}
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def load(ds):
    if ds == "ds003846":
        z = np.load("stepR2_ds003846_features.npz", allow_pickle=True)
        M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        sel = (M.included.astype(str) == "True").values
        M = M[sel].reset_index(drop=True)
        F = z["T_head"][sel]
        y = (M.cls.values == "conflict").astype(int)
        nuis = (M.condition.values == "vibro").astype(int)
        trial = np.arange(len(M))
        priors, n_full, ref = [0.5, 0.5], 65, "FCz"
    else:
        z = np.load("stepR2_cisir_features.npz", allow_pickle=True)
        M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        sel = ((M.included.astype(str) == "True") & M.window.isin(["rest_p", "act_p"])).values
        M = M[sel].reset_index(drop=True)
        F = z["S_head"][sel]
        y = (M.label.values == "active").astype(int)
        nuis = (M.side.values == "Right").astype(int)
        trial = pd.factorize(M.participant + "|" + M.side + "|" + M.cue.astype(str) + "|" +
                             M.trial_in_code.astype(str))[0]
        priors, n_full, ref = None, 62, "CPz"
    names = [str(c) for c in z["names_head"]]
    up = {c.upper(): i for i, c in enumerate(names)}
    flat, ptp = z["flatch_head"][sel], z["ptpch_head"][sel]
    part = M.participant.values
    fo = dict(pd.read_csv("stepR3a_folds.csv").query("dataset == @ds")[["participant", "fold"]].values)
    pools = {"all": list(range(len(names))), "post": [up[p.upper()] for p in POST27 if p.upper() in up]}
    return dict(ds=ds, F=F, flat=flat, ptp=ptp, y=y, nuis=nuis, part=part, trial=trial,
                order=M["sample"].astype(int).values, fold=np.array([fo[p] for p in part]), fo=fo,
                names=names, up=up, pools=pools, priors=priors, n_full=n_full, ref=ref, nf=F.shape[2])


D = {}


def keep_rows(d, chs):
    chs = list(chs)
    bad = d["flat"][:, chs].any(1) | (d["ptp"][:, chs] > THRESH_UV).any(1)
    bad_trial = np.zeros(d["trial"].max() + 1, bool)
    np.logical_or.at(bad_trial, d["trial"], bad)
    return ~bad_trial[d["trial"]]


def feats(d, chs, keep):
    return zs(d["F"][keep][:, list(chs)].reshape(keep.sum(), -1), d["part"][keep])


def nuis_within(d, X, rows):
    """5 contiguous chunks per nuisance level over this participant's kept trials (both windows of a trial together)."""
    nu, tr_id, od = d["nuis"][rows], d["trial"][rows], d["order"][rows]
    chunk = np.full(len(rows), -1)
    for lv in (0, 1):
        m = np.where(nu == lv)[0]
        ids = pd.unique(tr_id[m][np.argsort(od[m], kind="stable")])
        for i, s in enumerate(np.array_split(ids, N_CHUNKS)):
            chunk[m[np.isin(tr_id[m], s)]] = i
    v = []
    for i in range(N_CHUNKS):
        a, b = chunk != i, chunk == i
        if len(np.unique(nu[a])) < 2 or len(np.unique(nu[b])) < 2:
            continue
        v.append(balanced_accuracy_score(nu[b], LDA(X[a], nu[a]).predict(X[b])))
    return float(np.mean(v)) if v else np.nan


def n_trials_per_class(d, rows):
    """Kept trials per class among rows (VR-HAND: a trial is a rest-active pair -> count windows per class)."""
    y = d["y"][rows]
    return int((y == 0).sum()), int((y == 1).sum())


def outer_eval(d, chs, f, full=True):
    """Per outer-test participant: BA, F1, nuisance within, trials kept. Empty subset -> BA 0.5 (§12G).
    §12H: BA/F1 marked missing (NaN) unless >= 20 kept trials per class."""
    test_p = sorted(p for p, ff in d["fo"].items() if ff == f)
    if len(chs) == 0:
        return {p: dict(ba=0.5, f1=np.nan, nuis_within=np.nan, kept=0, kept_c0=0, kept_c1=0, missing=False)
                for p in test_p}
    keep = keep_rows(d, chs)
    X = feats(d, chs, keep)
    y, part, fo = d["y"][keep], d["part"][keep], d["fold"][keep]
    tr, te = fo != f, fo == f
    pr = LDA(X[tr], y[tr], d["priors"]).predict(X[te])
    rows = np.where(keep)[0]
    out = {}
    for p in test_p:
        m = part[te] == p
        c0, c1 = int((y[te][m] == 0).sum()), int((y[te][m] == 1).sum())
        kept = int(m.sum()) if d["ds"] == "ds003846" else int(m.sum() // 2)
        if min(c0, c1) < MIN_PER_CLASS:
            out[p] = dict(ba=np.nan, f1=np.nan, nuis_within=np.nan, kept=kept, kept_c0=c0, kept_c1=c1, missing=True)
            continue
        out[p] = dict(ba=balanced_accuracy_score(y[te][m], pr[m]),
                      f1=f1_score(y[te][m], pr[m], average="macro"),
                      nuis_within=nuis_within(d, X[part == p], rows[part == p]) if full else np.nan,
                      kept=kept, kept_c0=c0, kept_c1=c1, missing=False)
    return out


def run(task):
    ds, pool_name, f = task
    path = f"{OUT}/{ds}_{pool_name}_fold{f}.json"
    d = D[ds]
    pool = d["pools"][pool_name]
    if os.path.exists(path):
        res = json.load(open(path))
        res.pop("per_participant", None)
        cur = [d["up"][c.upper()] for c in res["channels"]]
        mi_ch = [d["up"][c.upper()] for c in res["mi_channels"]]
        return evaluate(d, res, cur, mi_ch, pool, f), True
    t0 = time.time()
    pool = d["pools"][pool_name]
    otr_p = np.array(sorted(p for p, ff in d["fo"].items() if ff != f))
    inner = [(set(otr_p[a]), set(otr_p[b])) for a, b in
             GroupKFold(N_INNER, shuffle=True, random_state=SEED).split(otr_p, groups=otr_p)]
    wpart = {p: 0.0 for p in otr_p}
    for a, _ in inner:
        for p in a:
            wpart[p] += 1.0 / (len(a) * N_INNER)
    memo, curve = {}, []

    def fitness(chs):
        key = tuple(sorted(chs))
        if key in memo:
            return memo[key][0]
        keep = keep_rows(d, key)
        X = feats(d, key, keep)
        y, part = d["y"][keep], d["part"][keep]
        rows = np.where(keep)[0]
        bas = []
        for a, b in inner:
            tr, te = np.isin(part, list(a)), np.isin(part, list(b))
            pr = LDA(X[tr], y[tr], d["priors"]).predict(X[te])
            pb, yb = part[te], y[te]
            bas.append(np.mean([balanced_accuracy_score(yb[pb == q], pr[pb == q]) for q in np.unique(pb)
                                if len(np.unique(yb[pb == q])) == 2]))
        s = w = 0.0
        for p in otr_p:
            m = part == p
            if m.any():
                v = nuis_within(d, X[m], rows[m])
                if np.isfinite(v):
                    s += wpart[p] * v
                    w += wpart[p]
        ba_n, ba_t = s / w, float(np.mean(bas))
        F = A_ * (1 - ba_t) + B_ * len(key) / d["n_full"] + G_ * max(0.0, ba_n - 0.5)
        memo[key] = (F, ba_t, ba_n, int(keep.sum()))
        return F

    cur, cur_f = [], np.inf
    while True:
        cands = [c for c in pool if c not in cur]
        if not cands:
            break
        fs = [fitness(cur + [c]) for c in cands]
        j = int(np.argmin(fs))
        if fs[j] < cur_f:
            cur, cur_f = cur + [cands[j]], fs[j]
            curve.append(cur_f)
        else:
            break
    F, ba_t, ba_n, nk = memo[tuple(sorted(cur))]
    k = len(cur)
    res = dict(ds=ds, pool=pool_name, fold=f, channels=[d["names"][c] for c in cur], k=k, F=F, BA_target_inner=ba_t,
               BA_nuis_within_inner=ba_n, rows_kept_all=nk, n_eval=len(memo), seconds_search=time.time() - t0)
    mi = []
    for c in pool:
        keep = keep_rows(d, [c])
        X = feats(d, [c], keep)
        tr = d["fold"][keep] != f
        mi.append(mutual_info_classif(X[tr], d["y"][keep][tr], random_state=SEED).sum())
    mi_ch = [pool[i] for i in np.argsort(-np.array(mi), kind="stable")[:k]]
    res["mi_channels"] = [d["names"][c] for c in mi_ch]
    res["seconds_total"] = time.time() - t0
    json.dump(res, open(path, "w"), default=float)
    return evaluate(d, res, cur, mi_ch, pool, f), False


def evaluate(d, res, cur, mi_ch, pool, f):
    """Outer evaluation of the selected subset and its baselines (recomputed on every run; §12H rule inside)."""
    k = len(cur)
    pp = {p: dict(sel=v) for p, v in outer_eval(d, cur, f).items()}
    rng = np.random.default_rng(f)
    rnd = [outer_eval(d, sorted(rng.choice(pool, k, replace=False)), f, full=False) for _ in range(N_RAND)]
    for p in pp:
        pp[p]["rnd"] = [r[p]["ba"] for r in rnd]
        pp[p]["rnd_kept"] = [r[p]["kept"] for r in rnd]
    for p, v in outer_eval(d, mi_ch, f).items():
        pp[p]["mi"] = v
    for p, v in outer_eval(d, pool, f).items():
        pp[p]["pool_all"] = v
    res = dict(res)
    res["per_participant"] = pp
    return res


def transfer(ds):
    d = D[ds]
    runs = pd.read_csv("stepR3b_runs.csv").query("ds == @ds")
    rows, tinfo = [], []
    for f in range(N_OUTER):
        chs_full = runs[runs.fold == f].channels.iloc[0].split()
        chs = [d["up"][c.upper()] for c in chs_full if c.upper() != d["ref"].upper()]
        tinfo.append(dict(ds=ds, fold=f, full_montage=" ".join(chs_full), transferred=" ".join(d["names"][c] for c in chs),
                          k_transferred=len(chs), empty=len(chs) == 0))
        for p, v in outer_eval(d, chs, f).items():
            rows.append(dict(ds=ds, participant=p, fold=f, transfer_ba=v["ba"], transfer_f1=v["f1"],
                             transfer_nuis_within=v["nuis_within"], transfer_kept=v["kept"],
                             transfer_missing=v["missing"]))
    return pd.DataFrame(rows), pd.DataFrame(tinfo)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for ds in ["ds003846", "cisir"]:
        D[ds] = load(ds)
        d = D[ds]
        log(f"{ds}: rows {len(d['y'])}, headset channels {len(d['names'])}, post pool {len(d['pools']['post'])}: "
            f"{' '.join(d['names'][c] for c in d['pools']['post'])}")
    tasks = [(ds, pl, f) for ds in ["ds003846", "cisir"] for pl in ["all", "post"] for f in range(N_OUTER)]
    R = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, cached) in enumerate(pool.imap_unordered(run, tasks)):
            R.append(r)
            log(f"[{i + 1}/{len(tasks)}] {r['ds']} {r['pool']} fold {r['fold']}: k={r['k']} {' '.join(r['channels'])} | "
                f"F={r['F']:.4f} inner BA {r['BA_target_inner']:.4f} | {r['n_eval']} evals, "
                f"{r['seconds_total']:.0f} s{' (cached)' if cached else ''}")
    R.sort(key=lambda r: (r["ds"], r["pool"], r["fold"]))
    pd.DataFrame([{k: (" ".join(v) if isinstance(v, list) else v) for k, v in r.items() if k != "per_participant"}
                  for r in R]).to_csv("stepR4_runs.csv", index=False)

    P3 = pd.read_csv("stepR3b_per_participant.csv")[["ds", "participant", "sfs_ba"]].rename(columns={"sfs_ba": "fm_sfs_ba"})
    TR, TI = zip(*[transfer(ds) for ds in ["ds003846", "cisir"]])
    P = pd.concat(TR).merge(P3, on=["ds", "participant"])
    pd.concat(TI).to_csv("stepR4_transfer_subsets.csv", index=False)
    for r in R:
        for p, v in r["per_participant"].items():
            m = (P.ds == r["ds"]) & (P.participant == p)
            pre = r["pool"]
            P.loc[m, f"{pre}_k"] = r["k"]
            P.loc[m, f"{pre}_ba"] = v["sel"]["ba"]
            P.loc[m, f"{pre}_f1"] = v["sel"]["f1"]
            P.loc[m, f"{pre}_nuis_within"] = v["sel"]["nuis_within"]
            P.loc[m, f"{pre}_kept"] = v["sel"]["kept"]
            P.loc[m, f"{pre}_missing"] = v["sel"]["missing"]
            P.loc[m, f"{pre}_rnd_mean_ba"] = np.nanmean(v["rnd"]) if np.isfinite(v["rnd"]).any() else np.nan
            P.loc[m, f"{pre}_rnd_n_valid"] = int(np.isfinite(v["rnd"]).sum())
            P.loc[m, f"{pre}_rnd_mean_kept"] = float(np.mean(v["rnd_kept"]))
            P.loc[m, f"{pre}_mi_ba"] = v["mi"]["ba"]
            P.loc[m, f"{pre}_mi_kept"] = v["mi"]["kept"]
            P.loc[m, f"{pre}_poolall_ba"] = v["pool_all"]["ba"]
            P.loc[m, f"{pre}_poolall_kept"] = v["pool_all"]["kept"]
    P["empty_transfer_fold"] = [f in EMPTY_FOLDS[ds] for ds, f in zip(P.ds, P.fold)]
    P.to_csv("stepR4_per_participant.csv", index=False)

    S, T = [], []
    for ds, g0 in P.groupby("ds", sort=False):
        for scope, g in [("all participants", g0), ("excluding empty-transfer folds", g0[~g0.empty_transfer_fold])]:
            if scope != "all participants" and len(g) == len(g0):
                continue
            for col in ["fm_sfs_ba", "transfer_ba", "all_ba", "all_rnd_mean_ba", "all_mi_ba", "all_poolall_ba",
                        "post_ba", "post_rnd_mean_ba", "post_mi_ba", "post_poolall_ba", "transfer_nuis_within",
                        "all_nuis_within", "post_nuis_within"]:
                v = g[col].dropna()
                kc = {"fm_sfs_ba": None, "transfer_ba": "transfer_kept", "all_ba": "all_kept", "post_ba": "post_kept",
                      "all_mi_ba": "all_mi_kept", "post_mi_ba": "post_mi_kept", "all_poolall_ba": "all_poolall_kept",
                      "post_poolall_ba": "post_poolall_kept", "all_rnd_mean_ba": "all_rnd_mean_kept",
                      "post_rnd_mean_ba": "post_rnd_mean_kept"}.get(col)
                if len(v) > 1:
                    S.append(dict(ds=ds, scope=scope, model=col, n_missing=int(g[col].isna().sum()),
                                  trials_kept=float(g[kc].sum()) if kc else np.nan, **summarise(v)))
            fam = [("R3 (Holm 3)", "transfer_ba", "fm_sfs_ba"), ("R3 (Holm 3)", "all_ba", "transfer_ba"),
                   ("R3 (Holm 3)", "post_ba", "transfer_ba")]
            for pl in ["all", "post"]:
                fam += [(f"R4-baselines {pl} (Holm 4)", f"{pl}_ba", b) for b in
                        [f"{pl}_rnd_mean_ba", f"{pl}_mi_ba", f"{pl}_poolall_ba", "transfer_ba"]]
            rows = []
            for fm, a, b in fam:
                gg = g[[a, b]].dropna()
                rows.append(dict(ds=ds, scope=scope, family=fm, a=a, b=b, **SC.wilcox(gg[a], gg[b])))
            rows = pd.DataFrame(rows)
            rows["p_holm"] = rows.groupby("family").p_wilcoxon.transform(lambda p: SC.holm(p.values))
            T.append(rows)
    S, T = pd.DataFrame(S), pd.concat(T, ignore_index=True)
    S.to_csv("stepR4_summary.csv", index=False)
    T.to_csv("stepR4_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    print(pd.concat(TI).to_string(index=False))
    print(pd.read_csv("stepR4_runs.csv")[["ds", "pool", "fold", "k", "channels", "mi_channels", "F", "BA_target_inner",
                                         "BA_nuis_within_inner", "n_eval", "seconds_total"]].to_string(index=False))
    print(S.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))
