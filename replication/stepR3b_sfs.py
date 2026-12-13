"""Step R3b (ANALYSIS_PLAN §12A R3, §12B C-R3, §12F): full-montage analyses with the primary feature sets.
ds003846: set T (65 channels x 5 time bins), LDA priors equal; nuisance = feedback condition (visual vs vibro).
VR-HAND:    set S (62 channels x 9 spectral), primary windows; nuisance = hand block (Left vs Right).
Rows and folds exactly as stepR3a (B1): included participants, A2/A3-kept rows, z-scored within participant,
outer GroupKFold(10, shuffle, seed 0) over sorted participants; inner GroupKFold(5, shuffle, seed 0) on outer-training rows.

SFS: add the channel minimising F = 1*(1 - BA_target) + 0.05*k/n_ch + 0.5*max(0, BA_nuis_within - 0.5); stop when F
is not strictly lower. BA_target = mean over inner folds of the mean per-test-participant BA. BA_nuis_within: per
inner-training participant, 5 contiguous chunks per nuisance level in trial order (both windows of a VR-HAND trial in
the same chunk); chunk i tested on a model trained on the others; averaged over chunks, then participants (weighted so
each inner fold counts equally), as step6n.
Per fold: SFS subset refit on outer-training rows -> per-participant target BA / macro F1, within-participant nuisance
BA, across-participant nuisance BA (diagnostic). 100 random subsets at k from the full pool (default_rng(fold)).
MI top-k: per channel, the sum of mutual_info_classif(random_state=0) over its features on outer-training rows.
B5: LDA on the eye-proxy features (ds003846 set T, VR-HAND set S; F7-F8 and Fp2/Fp1) pre- and post-ICA.
B5b (VR-HAND): LDA on per-window FP1 and FP2 blink counts.
Outputs: cache/stepR3b/<ds>_fold<f>.json, stepR3b_runs.csv, stepR3b_per_participant.csv, stepR3b_summary.csv,
stepR3b_tests.csv. Usage: python stepR3b_sfs.py [n_workers]; progress in stepR3b_run.log
"""
import os
import sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC

SEED, N_OUTER, N_INNER, N_CHUNKS, N_RAND, N_SIGNFLIP = 0, 10, 5, 5, 100, 10_000
A_, B_, G_ = 1.0, 0.05, 0.5
OUT = "cache/stepR3b"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def zs(X, part):
    X = X.astype(np.float64).copy()
    for p in np.unique(part):
        m = part == p
        mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
    return X


class LDA:
    """Two-class LDA with OAS shrinkage per class, prior-weighted pooled covariance (sklearn lsqr/OAS equivalent,
    as raw_common.ClassStats); priors=None -> empirical."""
    def __init__(self, X, y, priors=None):
        self.n = np.array([(y == c).sum() for c in (0, 1)])
        self.pr = np.asarray(priors, float) if priors is not None else self.n / self.n.sum()
        self.M = np.stack([X[y == c].mean(0) for c in (0, 1)])
        p = X.shape[1]
        self.S = [np.cov(X[y == c], rowvar=False, bias=True).reshape(p, p) for c in (0, 1)]

    @staticmethod
    def _oas(S, n):
        p = S.shape[0]
        if p == 1:
            return S
        alpha, mu = np.mean(S ** 2), np.trace(S) / p
        num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
        sh = 1.0 if den == 0 else min(num / den, 1.0)
        out = (1 - sh) * S
        out.flat[:: p + 1] += sh * mu
        return out

    def predict(self, Xt):
        cov = sum(pr * self._oas(S, n) for pr, S, n in zip(self.pr, self.S, self.n))
        coef = np.linalg.lstsq(cov, self.M.T, rcond=None)[0].T
        icpt = -0.5 * np.diag(self.M @ coef.T) + np.log(self.pr)
        return (Xt @ (coef[1] - coef[0]) + (icpt[1] - icpt[0]) > 0).astype(int)


def load(ds):
    if ds == "ds003846":
        z = np.load("stepR2_ds003846_features.npz", allow_pickle=True)
        M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        sel = (z["keep"].astype(bool) & (M.included.astype(str) == "True")).values
        M = M[sel].reset_index(drop=True)
        F = z["T_full"][sel]                                       # (rows, 65, 5)
        y = (M.cls.values == "conflict").astype(int)
        nuis = (M.condition.values == "vibro").astype(int)
        order = M["sample"].astype(int).values                     # trial order within participant
        trial = np.arange(len(M))
        E = {"B5 preICA": z["eog_T_pre"][sel].reshape(sel.sum(), -1),
             "B5 postICA": z["eog_T_post"][sel].reshape(sel.sum(), -1)}
        names, priors, ref = list(z["names_full"]), [0.5, 0.5], "FCz"
    else:
        z = np.load("stepR2_cisir_features.npz", allow_pickle=True)
        M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        sel = ((M.included.astype(str) == "True") & M.window.isin(["rest_p", "act_p"]) &
               (M.keep_primary.astype(str) == "True")).values
        M = M[sel].reset_index(drop=True)
        F = z["S_full"][sel]                                       # (rows, 62, 9)
        y = (M.label.values == "active").astype(int)
        nuis = (M.side.values == "Right").astype(int)
        key = M.participant + "|" + M.side + "|" + M.cue.astype(str) + "|" + M.trial_in_code.astype(str)
        order = M["sample"].astype(int).values
        trial = pd.factorize(key)[0]
        E = {"B5 preICA": z["eog_S_pre"][sel].reshape(sel.sum(), -1),
             "B5 postICA": z["eog_S_post"][sel].reshape(sel.sum(), -1),
             "B5b blink counts": M[["blinks_fp1", "blinks_fp2"]].astype(float).values}
        names, priors, ref = list(z["names_full"]), None, "CPz"
    part = M.participant.values
    u = np.unique(part)
    fo = {}
    for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(u)), groups=u)):
        for s in u[te]:
            fo[s] = f
    fold = np.array([fo[p] for p in part])
    nf = F.shape[2]
    X = zs(F.reshape(len(M), -1), part)
    E = {k: zs(v, part) for k, v in E.items()}
    # chunk id per row for the within-participant nuisance: 5 contiguous chunks per participant x nuisance level
    chunk = np.full(len(M), -1)
    for p in u:
        for lv in (0, 1):
            m = np.where((part == p) & (nuis == lv))[0]
            if not len(m):
                continue
            tr_ids = pd.unique(trial[m][np.argsort(order[m], kind="stable")])
            for i, ids in enumerate(np.array_split(tr_ids, N_CHUNKS)):
                chunk[m[np.isin(trial[m], ids)]] = i
    return dict(ds=ds, X=X, y=y, nuis=nuis, part=part, fold=fold, fo=fo, chunk=chunk, nf=nf, names=names,
                n_ch=len(names), priors=priors, ref=ref, E=E)


D = {}


def cols(chs, nf):
    return np.concatenate([np.arange(c * nf, (c + 1) * nf) for c in chs])


def nuis_within(d, Xs, rows):
    """Within-participant nuisance BA for one participant's rows (Xs already column-sliced)."""
    nu, ch = d["nuis"][rows], d["chunk"][rows]
    v = []
    for i in range(N_CHUNKS):
        tr, te = ch != i, ch == i
        if len(np.unique(nu[tr])) < 2 or len(np.unique(nu[te])) < 2:
            continue
        v.append(balanced_accuracy_score(nu[te], LDA(Xs[tr], nu[tr]).predict(Xs[te])))
    return float(np.mean(v)) if v else np.nan


def per_participant_eval(d, chs, f):
    """Refit on outer-training rows, evaluate outer-test participants: target BA, F1, nuisance within, nuisance across."""
    X = d["X"][:, cols(chs, d["nf"])]
    tr, te = d["fold"] != f, d["fold"] == f
    pr = LDA(X[tr], d["y"][tr], d["priors"]).predict(X[te])
    prn = LDA(X[tr], d["nuis"][tr]).predict(X[te])
    out = {}
    for p in sorted(p for p, ff in d["fo"].items() if ff == f):
        m = d["part"][te] == p
        rows = np.where(d["part"] == p)[0]
        yt, nt = d["y"][te][m], d["nuis"][te][m]
        out[p] = dict(ba=balanced_accuracy_score(yt, pr[m]), f1=f1_score(yt, pr[m], average="macro"),
                      nuis_within=nuis_within(d, X[rows], rows),
                      nuis_across=balanced_accuracy_score(nt, prn[m]) if len(np.unique(nt)) == 2 else np.nan)
    return out


def ba_only(d, Xs, f):
    tr, te = d["fold"] != f, d["fold"] == f
    pr = LDA(Xs[tr], d["y"][tr], d["priors"]).predict(Xs[te])
    out = {}
    for p in sorted(p for p, ff in d["fo"].items() if ff == f):
        m = d["part"][te] == p
        out[p] = balanced_accuracy_score(d["y"][te][m], pr[m])
    return out


def run(task):
    ds, f = task
    path = f"{OUT}/{ds}_fold{f}.json"
    if os.path.exists(path):
        return json.load(open(path)), True
    d = D[ds]
    t0 = time.time()
    otr = np.where(d["fold"] != f)[0]
    inner = [(otr[a], otr[b]) for a, b in
             GroupKFold(N_INNER, shuffle=True, random_state=SEED).split(otr, groups=d["part"][otr])]
    otr_subs = sorted(set(d["part"][otr]))
    wpart = {p: 0.0 for p in otr_subs}
    for a, _ in inner:
        ps = set(d["part"][a])
        for p in ps:
            wpart[p] += 1.0 / (len(ps) * N_INNER)
    rows_of = {p: np.where(d["part"] == p)[0] for p in otr_subs}
    memo, curve = {}, []

    def fitness(chs):
        key = tuple(sorted(chs))
        if key in memo:
            return memo[key][0]
        X = d["X"][:, cols(key, d["nf"])]
        bas = []
        for a, b in inner:
            pr = LDA(X[a], d["y"][a], d["priors"]).predict(X[b])
            pb, yb = d["part"][b], d["y"][b]
            bas.append(np.mean([balanced_accuracy_score(yb[pb == q], pr[pb == q]) for q in np.unique(pb)]))
        s = w = 0.0
        for p in otr_subs:
            v = nuis_within(d, X[rows_of[p]], rows_of[p])
            if np.isfinite(v):
                s += wpart[p] * v
                w += wpart[p]
        ba_n, ba_t = s / w, float(np.mean(bas))
        F = A_ * (1 - ba_t) + B_ * len(key) / d["n_ch"] + G_ * max(0.0, ba_n - 0.5)
        memo[key] = (F, ba_t, ba_n)
        return F

    pool = list(range(d["n_ch"]))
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
    F, ba_t, ba_n = memo[tuple(sorted(cur))]
    k = len(cur)
    res = dict(ds=ds, fold=f, channels=[d["names"][c] for c in cur], k=k, F=F, BA_target_inner=ba_t,
               BA_nuis_within_inner=ba_n, n_eval=len(memo), curve=curve, seconds_search=time.time() - t0,
               ref_chosen=d["ref"] in [d["names"][c] for c in cur])
    pp = {p: dict(sfs=v) for p, v in per_participant_eval(d, cur, f).items()}
    rng = np.random.default_rng(f)
    rnd = [ba_only(d, d["X"][:, cols(sorted(rng.choice(pool, k, replace=False)), d["nf"])], f) for _ in range(N_RAND)]
    for p in pp:
        pp[p]["rnd"] = [r[p] for r in rnd]
    tr = d["fold"] != f
    mi = [mutual_info_classif(d["X"][tr][:, cols([c], d["nf"])], d["y"][tr], random_state=SEED).sum() for c in pool]
    mi_ch = [pool[i] for i in np.argsort(-np.array(mi), kind="stable")[:k]]
    res["mi_channels"] = [d["names"][c] for c in mi_ch]
    for p, v in per_participant_eval(d, mi_ch, f).items():
        pp[p]["mi"] = v
    res["per_participant"] = pp
    res["seconds_total"] = time.time() - t0
    json.dump(res, open(path, "w"), default=float)
    return res, False


def summarise(ba):
    ba = np.asarray(ba, float)
    n, dd = len(ba), ba - 0.5
    null = (np.random.default_rng(SEED).choice([-1, 1], size=(N_SIGNFLIP, n)) * dd).mean(1)
    h = stats.t.ppf(0.975, n - 1) * ba.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean_ba=ba.mean(), sd=ba.std(ddof=1), ci_low=ba.mean() - h, ci_high=ba.mean() + h,
                p_signflip=(np.sum(null >= dd.mean()) + 1) / (N_SIGNFLIP + 1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for ds in ["ds003846", "cisir"]:
        D[ds] = load(ds)
        d = D[ds]
        log(f"{ds}: rows {len(d['y'])}, features {d['X'].shape[1]} ({d['n_ch']} ch x {d['nf']}), participants "
            f"{len(d['fo'])}, class-1 {int(d['y'].sum())}, nuisance-1 {int(d['nuis'].sum())}")
    tasks = [(ds, f) for ds in ["ds003846", "cisir"] for f in range(N_OUTER)]
    R = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (r, cached) in enumerate(pool.imap_unordered(run, tasks)):
            R.append(r)
            log(f"[{i + 1}/{len(tasks)}] {r['ds']} fold {r['fold']}: k={r['k']} {' '.join(r['channels'])} | "
                f"ref chosen {r['ref_chosen']} | F={r['F']:.4f} inner BA {r['BA_target_inner']:.4f} | "
                f"{r['n_eval']} evals, {r['seconds_total']:.0f} s{' (cached)' if cached else ''}")
    R.sort(key=lambda r: (r["ds"], r["fold"]))
    pd.DataFrame([{k: (" ".join(v) if isinstance(v, list) and k.endswith(("channels",)) else v)
                   for k, v in r.items() if k not in ("per_participant", "curve")} for r in R]).to_csv(
        "stepR3b_runs.csv", index=False)

    rows = []
    for r in R:
        for p, v in r["per_participant"].items():
            rows.append(dict(ds=r["ds"], fold=r["fold"], participant=p, k=r["k"], sfs_ba=v["sfs"]["ba"],
                             sfs_f1=v["sfs"]["f1"], sfs_nuis_within=v["sfs"]["nuis_within"],
                             sfs_nuis_across=v["sfs"]["nuis_across"], rnd_mean_ba=float(np.mean(v["rnd"])),
                             rnd_pct_below_sfs=100 * float(np.mean(np.array(v["rnd"]) < v["sfs"]["ba"])),
                             mi_ba=v["mi"]["ba"], mi_f1=v["mi"]["f1"], mi_nuis_within=v["mi"]["nuis_within"]))
    P = pd.DataFrame(rows)
    # B5 / B5b: eye-proxy decoders on the same rows and folds
    for ds, d in D.items():
        for lab, Ex in d["E"].items():
            for f in range(N_OUTER):
                for p, v in ba_only(d, Ex, f).items():
                    P.loc[(P.ds == ds) & (P.participant == p), lab] = v
    b1 = pd.read_csv("stepR3a_b1_per_participant.csv")
    b1 = b1[b1.model.isin(["B1 set T", "B1 set S, primary windows"])].set_index("participant").ba
    P["b1_ba"] = P.participant.map(b1)
    P.to_csv("stepR3b_per_participant.csv", index=False)

    S, T = [], []
    for ds, g in P.groupby("ds", sort=False):
        for col, lab in [("b1_ba", "B1 all channels"), ("sfs_ba", "SFS"), ("rnd_mean_ba", "random at k (mean of 100)"),
                         ("mi_ba", "MI top-k"), ("B5 preICA", "B5 proxies pre-ICA"), ("B5 postICA", "B5 proxies post-ICA"),
                         ("B5b blink counts", "B5b blink counts"), ("sfs_nuis_within", "SFS nuisance BA within"),
                         ("sfs_nuis_across", "SFS nuisance BA across (diagnostic)"), ("mi_nuis_within", "MI nuisance BA within")]:
            if col in g and g[col].notna().all():
                S.append(dict(ds=ds, model=lab, **summarise(g[col])))
        fam = []
        for b, lab in [("rnd_mean_ba", "random at k (mean)"), ("mi_ba", "MI top-k")]:
            fam.append(dict(ds=ds, family="R1 (Holm 2)", a="SFS", b=lab, **SC.wilcox(g.sfs_ba, g[b])))
        ph = SC.holm([x["p_wilcoxon"] for x in fam])
        for x, h in zip(fam, ph):
            x["p_holm"] = h
        T += fam
        for b, lab in [("b1_ba", "B1 all channels")]:
            T.append(dict(ds=ds, family="descriptive", a="SFS", b=lab, **SC.wilcox(g.sfs_ba, g[b]), p_holm=np.nan))
    S, T = pd.DataFrame(S), pd.DataFrame(T)
    S.to_csv("stepR3b_summary.csv", index=False)
    T.to_csv("stepR3b_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
    print(pd.read_csv("stepR3b_runs.csv")[["ds", "fold", "k", "channels", "ref_chosen", "F", "BA_target_inner",
                                           "BA_nuis_within_inner", "mi_channels", "n_eval", "seconds_total"]].to_string(index=False))
    print(S.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))
