"""Step 6q (ANALYSIS_PLAN.md §9k-1): fixed commercial-style layouts, no selection.

Layouts (10-20 positions only): EPOC-style 14, Unicorn-style 8, DSI-7-style 7. All 9 features per channel, LDA(OAS),
same outer folds as Step 6.
  (M) main pipeline: Step 4 features (60-ch interpolation, average reference, ICA), Step 4 kept trials, z-scored within
      participant (as step6_selection).
  (R) raw reference: §9e cache (raw CPz reference, notch + 1-45 Hz); A2/A3 on the layout's own channels (raw_common).
  (b) eye-proxy regression on the 18 pre-ICA EOG-proxy features (as §9i-2 / step6m), for M and R.
Matched baselines (M only): 100 random subsets of the layout's size per fold (default_rng(fold), one stream per size),
MI top-k at the same size (mutual_info_classif, random_state 0, outer-training rows, channel score = sum over features).
Tests (stats_common tie rule; Holm within family): M 15, R 12, R(b) 12; layout vs its (b): descriptive.
Outputs: step6q_per_participant.csv, step6q_summary.csv, step6q_tests.csv, step6q_survival.csv
Usage: python step6q_layouts.py [n_workers]   (log: step6q_run.log)
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
import step6_selection as S          # Step 6 data (z-scored), folds, ClassStats, session_within; no search on import
import raw_common as RC              # §9e raw-reference cache, A2/A3 on a subset, pre-ICA proxies
from stats_common import wilcox, holm, ci

H = S.HERE; T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)

LAYOUTS = {"EPOC14": "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split(),
           "Unicorn8": "Fz C3 Cz C4 Pz PO7 Oz PO8".split(),
           "DSI7": "F3 F4 C3 C4 P3 Pz P4".split()}
for L in LAYOUTS.values():
    assert all(c in S.CH for c in L) and "CPz" not in L and len(set(L)) == len(L)
SIZES = sorted({len(v) for v in LAYOUTS.values()})
N_RAND = 100

# ---- pre-ICA proxies on the Step 6 rows (M), z-scored within participant on the same rows, non-finite -> 0
_z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
_m = pd.DataFrame({k[5:]: _z[k] for k in _z.files if k.startswith("meta_")})
_sel = (_m.keep.astype(bool) & _m.included.astype(bool)).values
_en = _z["eog_feature_names"].astype(str)
E_M = RC.zs(_z["X_eog"][_sel][:, np.char.startswith(_en, "preICA")].astype(np.float64), S.part)
E_M[~np.isfinite(E_M)] = 0.0
assert E_M.shape == (len(S.y), 18)
assert np.array_equal(_m.participant.values[_sel], S.part)


def residualise(Xtr, Xte, Etr, Ete):
    A = np.c_[np.ones(len(Etr)), Etr]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
    return Xtr - A @ B, Xte - np.c_[np.ones(len(Ete)), Ete] @ B


def idx_main(chs):
    return np.sort(np.concatenate([S.CHIDX["main"][S.CH.index(c)] for c in chs]))


def session_within_raw(X, rows_p):
    """As step6n: 5 contiguous chunks per session over kept trials; chunks lacking a class skipped."""
    s, cue = RC.sess_all[rows_p], RC.cue_all[rows_p]; chunk = np.full(len(rows_p), -1)
    for ss in (0, 1):
        ms = np.where(s == ss)[0]
        for i, tset in enumerate(np.array_split(np.unique(cue[ms]), S.N_CHUNKS)):
            chunk[ms[np.isin(cue[ms], tset)]] = i
    v = []
    for i in range(S.N_CHUNKS):
        tr, te = chunk != i, chunk == i
        if len(np.unique(s[tr])) < 2 or len(np.unique(s[te])) < 2: continue
        w, b = RC.ClassStats(X[tr], s[tr]).fit()
        v.append(balanced_accuracy_score(s[te], (X[te] @ w + b > 0).astype(int)))
    return float(np.mean(v)) if v else np.nan


def fold_task(f):
    rows, draws = [], []
    # ---------------- (M) main pipeline
    tr, te = S.fold != f, S.fold == f
    Xtr, Xte, ytr, yte, pte = S.X[tr], S.X[te], S.y[tr], S.y[te], S.part[te]
    for name, chs in LAYOUTS.items():
        idx = idx_main(chs)
        pred = S.lda().fit(Xtr[:, idx], ytr).predict(Xte[:, idx])
        a, bb = residualise(Xtr[:, idx], Xte[:, idx], E_M[tr], E_M[te])
        pred_b = S.lda().fit(a, ytr).predict(bb)
        spred = S.lda().fit(Xtr[:, idx], S.sess[tr]).predict(Xte[:, idx])
        for p in np.unique(pte):
            mt = pte == p
            rows.append(dict(layout=name, version="M", fold=f, participant=p, k=len(chs),
                             trials_kept=int(mt.sum() // 2),
                             ba=balanced_accuracy_score(yte[mt], pred[mt]),
                             f1=f1_score(yte[mt], pred[mt], average="macro"),
                             ba_eogreg=balanced_accuracy_score(yte[mt], pred_b[mt]),
                             session_ba_within=S.session_within(p, idx),
                             session_ba_across=balanced_accuracy_score(S.sess[te][mt], spred[mt])))
    # matched random (one stream per size) and MI top-k
    cs = S.ClassStats(Xtr, ytr); tparts = np.unique(pte)
    def score(chans):
        idx = np.sort(np.concatenate([S.CHIDX["main"][c] for c in chans])); w, b = cs.fit(idx)
        pr = (Xte[:, idx] @ w + b > 0).astype(int)
        return {p: balanced_accuracy_score(yte[pte == p], pr[pte == p]) for p in tparts}
    mi = mutual_info_classif(Xtr, ytr, random_state=S.SEED)
    order = np.argsort([-mi[ix].sum() for ix in S.CHIDX["main"]], kind="stable")
    for k in SIZES:
        top = order[:k]
        for p, v in score(top).items():
            draws.append(dict(fold=f, size=k, draw=-1, participant=p, ba=v, channels=" ".join(S.CH[c] for c in top)))
        rng = np.random.default_rng(f)
        for d in range(N_RAND):
            for p, v in score(rng.choice(60, k, replace=False)).items():
                draws.append(dict(fold=f, size=k, draw=d, participant=p, ba=v, channels=""))
    # ---------------- (R) raw reference
    surv = []
    for name, chs in LAYOUTS.items():
        ci_ = [RC.CH.index(c) for c in chs]
        keep = RC.keep_rows(ci_); X = RC.feats(ci_, keep)
        assert np.isfinite(X).all(), (name, f)
        y, part, fo = RC.y_all[keep], RC.part_all[keep], RC.fold_all[keep]; rtr, rte = fo != f, fo == f
        E = RC.zs(RC.E_pre[keep], part); E[~np.isfinite(E)] = 0.0
        pred = RC.lda().fit(X[rtr], y[rtr]).predict(X[rte])
        a, bb = residualise(X[rtr], X[rte], E[rtr], E[rte])
        pred_b = RC.lda().fit(a, y[rtr]).predict(bb)
        sess = RC.sess_all[keep]
        spred = RC.lda().fit(X[rtr], sess[rtr]).predict(X[rte])
        rows_idx = np.arange(len(y))
        for p in np.unique(part[rte]):
            mt = part[rte] == p
            rows.append(dict(layout=name, version="R", fold=f, participant=p, k=len(chs),
                             trials_kept=int(mt.sum() // 2),
                             ba=balanced_accuracy_score(y[rte][mt], pred[mt]),
                             f1=f1_score(y[rte][mt], pred[mt], average="macro"),
                             ba_eogreg=balanced_accuracy_score(y[rte][mt], pred_b[mt]),
                             session_ba_within=session_within_raw(X[part == p], np.where(keep)[0][part == p]),
                             session_ba_across=balanced_accuracy_score(sess[rte][mt], spred[mt])))
        if f == 0:                                                  # survival does not depend on the fold
            for p in RC.subs:
                for s_, sl in [(0, "avatar"), (1, "stick")]:
                    m = (RC.part_all == p) & (RC.sess_all == s_)
                    surv.append(dict(layout=name, participant=p, session=sl, n_trials=int(m.sum() // 2),
                                     kept_raw=int((keep & m).sum() // 2)))
    return f, rows, draws, surv


def signflip(ba, n_perm=10000):
    rng = np.random.default_rng(0)
    ba = np.asarray(ba, float); signs = rng.choice([-1, 1], size=(n_perm, len(ba)))
    null = (signs * (ba - 0.5)).mean(1)
    return float((1 + np.sum(null >= ba.mean() - 0.5)) / (n_perm + 1))


if __name__ == "__main__":
    log(f"layouts {', '.join(f'{k} ({len(v)})' for k, v in LAYOUTS.items())}; {N_WORKERS} workers")
    R, D, SV = [], [], []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for f, rows, draws, surv in pool.imap_unordered(fold_task, range(10)):
            R += rows; D += draws; SV += surv; log(f"fold {f} done")
    P = pd.DataFrame(R).sort_values(["layout", "version", "participant"]).reset_index(drop=True)
    Dr = pd.DataFrame(D)
    assert P.groupby(["layout", "version"]).size().eq(47).all()

    # matched baselines per participant (M)
    rnd = Dr[Dr.draw >= 0]; mi = Dr[Dr.draw == -1]
    for name, chs in LAYOUTS.items():
        k = len(chs); sel = (P.layout == name) & (P.version == "M")
        rp = rnd[rnd["size"] == k].groupby("participant").ba.mean()
        P.loc[sel, "rnd_ba"] = P.loc[sel, "participant"].map(rp).values
        P.loc[sel, "mi_ba"] = P.loc[sel, "participant"].map(mi[mi["size"] == k].set_index("participant").ba).values
    P.to_csv(f"{H}/step6q_per_participant.csv", index=False)
    SVd = pd.DataFrame(SV); SVd.to_csv(f"{H}/step6q_survival.csv", index=False)

    # ---- summary
    Sm = []
    for (name, ver), g in P.groupby(["layout", "version"], sort=False):
        mu, lo, hi = ci(g.ba); mb, lb, hb = ci(g.ba_eogreg)
        d = dict(layout=name, version=ver, k=len(LAYOUTS[name]), n=len(g), mean_ba=mu, sd=g.ba.std(ddof=1),
                 ci_low=lo, ci_high=hi, p_signflip=signflip(g.ba), f1_mean=g.f1.mean(),
                 mean_ba_eogreg=mb, ci_low_eogreg=lb, ci_high_eogreg=hb, p_signflip_eogreg=signflip(g.ba_eogreg),
                 session_ba_within=g.session_ba_within.mean(), session_ba_across=g.session_ba_across.mean(),
                 trials_kept=int(g.trials_kept.sum()))
        if ver == "M":
            rd = rnd[rnd["size"] == len(LAYOUTS[name])].groupby("draw").ba.mean()
            d.update(random_matched_mean=rd.mean(),
                     random_percentile=100 * ((rd < mu).sum() + .5 * (rd == mu).sum()) / len(rd),
                     mi_matched_mean=g.mi_ba.mean(),
                     mi_channels_by_fold=" | ".join(mi[(mi["size"] == len(LAYOUTS[name]))].drop_duplicates("fold")
                                                    .sort_values("fold").channels))
        else:
            sv = SVd[SVd.layout == name]
            d.update(n_participants_session_lt20=int(sv[sv.kept_raw < 20].participant.nunique()),
                     trials_total=int(sv.n_trials.sum()))
        Sm.append(d)
    Sm = pd.DataFrame(Sm); Sm.to_csv(f"{H}/step6q_summary.csv", index=False)

    # ---- comparison series (per participant)
    p6 = pd.read_csv(f"{H}/step6_per_participant.csv"); p6f = pd.read_csv(f"{H}/step6f_per_participant.csv")
    m6 = pd.read_csv(f"{H}/step6m_per_participant.csv"); n6 = pd.read_csv(f"{H}/step6n_per_participant.csv")
    o6 = pd.read_csv(f"{H}/step6o_per_participant.csv")
    ser = lambda df, col: df.set_index("participant")[col].sort_index()
    REF = {"M": {"BGWO default": ser(p6[p6.config == "bgwo_default"], "ba"),
                 "GA default": ser(p6[p6.config == "ga_default"], "ba"),
                 "SFS default": ser(p6f[p6f.config == "sfs_default"], "ba")},
           "R": {"GA raw": ser(m6[m6.method == "GA"], "ba_raw"), "BGWO raw": ser(m6[m6.method == "BGWO"], "ba_raw"),
                 "SFS-transfer raw": ser(m6[m6.method == "SFS"], "ba_raw"),
                 "post27 native SFS": ser(n6[n6.pool == "post27"], "ba")},
           "Rb": {"GA(b)": ser(m6[m6.method == "GA"], "ba_eogreg_preICA"),
                  "BGWO(b)": ser(m6[m6.method == "BGWO"], "ba_eogreg_preICA"),
                  "SFS-transfer(b)": ser(m6[m6.method == "SFS"], "ba_eogreg_preICA"),
                  "post27(b)": ser(o6[o6.pool == "post27"], "ba_eogreg_preICA")}}
    for fam in REF.values():
        for s in fam.values(): assert len(s) == 47 and s.notna().all()
    W = {(n, v): g.set_index("participant").sort_index() for (n, v), g in P.groupby(["layout", "version"])}
    T = []
    for name in LAYOUTS:
        a = W[(name, "M")]
        for lab, s in REF["M"].items():
            T.append(dict(family="M (Holm 15)", a=f"{name} M", b=lab, **wilcox(a.ba, s)))
        T.append(dict(family="M (Holm 15)", a=f"{name} M", b="random matched (mean of 100)", **wilcox(a.ba, a.rnd_ba)))
        T.append(dict(family="M (Holm 15)", a=f"{name} M", b="MI matched", **wilcox(a.ba, a.mi_ba)))
        r = W[(name, "R")]
        for lab, s in REF["R"].items():
            T.append(dict(family="R (Holm 12)", a=f"{name} R", b=lab, **wilcox(r.ba, s)))
        for lab, s in REF["Rb"].items():
            T.append(dict(family="R(b) (Holm 12)", a=f"{name} R(b)", b=lab, **wilcox(r.ba_eogreg, s)))
    T = pd.DataFrame(T); T["p_holm"] = np.nan
    for fam, g in T.groupby("family"): T.loc[g.index, "p_holm"] = holm(g.p_wilcoxon)
    D2 = []
    for name in LAYOUTS:
        for v in ["M", "R"]:
            g = W[(name, v)]
            D2.append(dict(family="descriptive", a=f"{name} {v}(b)", b=f"{name} {v}", **wilcox(g.ba_eogreg, g.ba)))
    T = pd.concat([T, pd.DataFrame(D2)], ignore_index=True); T.to_csv(f"{H}/step6q_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(Sm.drop(columns=[c for c in Sm.columns if c == "mi_channels_by_fold"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
