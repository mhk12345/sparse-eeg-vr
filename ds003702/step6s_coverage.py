"""Step 6s (ANALYSIS_PLAN.md §9m): coverage, common-trial vs own-coverage accuracy, paired intervals and fold-level
means (secondary), trial-count sensitivity. No new searches: saved CSVs, or re-scoring of fixed subsets (LDA(OAS)
refit on the same outer folds). Every row carries source = saved | rescored | recounted.
Outputs: step6s_coverage.csv, step6s_common_trials.csv, step6s_intervals.csv, step6s_fold_means.csv,
         step6s_sensitivity.csv, step6s_failures.csv     log: step6s_run.log
Usage: python step6s_coverage.py [n_workers]
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
import raw_common as RC
from stats_common import wilcox, holm, ci

H = RC.HERE; T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)
rd = lambda f: pd.read_csv(f"{H}/{f}" if os.path.exists(f"{H}/{f}") else f"{H}/../replication/{f}")  # stepR* files: ../replication
CH = RC.CH; CPZ = "CPz"
ELIG = 10446
LAYOUTS = {"EPOC14": "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split(),
           "Unicorn8": "Fz C3 Cz C4 Pz PO7 Oz PO8".split(), "DSI7": "F3 F4 C3 C4 P3 Pz P4".split()}

# ------------------------------------------------------------------ row sets (RC row order)
_z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
_names = _z["feature_names"].astype(str)
KEEP4 = RC.meta.keep.astype(bool).values
A2ALL = ~RC.flat_t[:, RC.POOL_ALL].any(1)[RC.trial_row]
CT = KEEP4 & A2ALL                                                     # §9m-B common trial set
C9L = RC.keep_rows(RC.POOL_POST) & KEEP4                               # §9l common set
X4 = _z["X"][RC._order].astype(np.float64)                             # Step 4 (lab) features, RC order
CHI4 = {c: np.array([i for i, n in enumerate(_names) if n.split("|")[0] == c]) for c in CH}
FOLDS = {f: sorted(p for p, ff in RC.fold_of.items() if ff == f) for f in range(10)}
part, y, sess, fold = RC.part_all, RC.y_all, RC.sess_all, RC.fold_all

runs6 = rd("step6_runs.csv"); runs6f = rd("step6f_runs.csv"); runs6n = rd("step6n_runs.csv"); runs6r = rd("step6r_runs.csv")
chs_of = lambda df, **kw: {int(r.fold): r.channels.split() for _, r in df.query(" & ".join(f"{k} == {v!r}" for k, v in kw.items())).iterrows()}
SUB = {  # fold-specific channel lists (CPz removed for raw-reference use)
    "GA raw": {f: [c for c in v if c != CPZ] for f, v in chs_of(runs6, config="ga_default").items()},
    "BGWO raw": {f: [c for c in v if c != CPZ] for f, v in chs_of(runs6, config="bgwo_default").items()},
    "SFS-transfer raw": {f: [c for c in v if c != CPZ] for f, v in chs_of(runs6f, config="sfs_default").items()},
    "native SFS all59": chs_of(runs6n, pool="all59"), "native SFS post27": chs_of(runs6n, pool="post27"),
    "MI top-k all59": {int(r.fold): r.mi_channels.split() for _, r in runs6n[runs6n.pool == "all59"].iterrows()},
    "MI top-k post27": {int(r.fold): r.mi_channels.split() for _, r in runs6n[runs6n.pool == "post27"].iterrows()},
    "pool-all all59": {f: [CH[i] for i in RC.POOL_ALL] for f in range(10)},
    "pool-all post27": {f: [CH[i] for i in RC.POOL_POST] for f in range(10)},
}
for L, v in LAYOUTS.items(): SUB[f"layout {L}"] = {f: v for f in range(10)}
for arm in ["reselect", "transfer"]:
    for k in (3, 4): SUB[f"§9l {arm} k={k}"] = chs_of(runs6r, arm=arm, k=k)
MAIN = {"B1 all 60": {f: CH for f in range(10)}, "BGWO default": chs_of(runs6, config="bgwo_default"),
        "GA default": chs_of(runs6, config="ga_default"), "SFS default": chs_of(runs6f, config="sfs_default"),
        "BPSO default": chs_of(runs6f, config="bpso_default")}
for L, v in LAYOUTS.items(): MAIN[f"layout {L}"] = {f: v for f in range(10)}
for _b in ["SFS default", "BGWO default", "GA default"]:                         # §9m amendment: Table 5 rows
    MAIN[f"{_b}, CPz removed"] = {f: [c for c in v if c != CPZ] for f, v in MAIN[_b].items()}
VARS = {"GA raw, frontal removed": {f: [c for c in v if not RC.FRONTAL(c)] for f, v in SUB["GA raw"].items()},
        "native SFS all59, frontal removed": {f: [c for c in v if not RC.FRONTAL(c)] for f, v in SUB["native SFS all59"].items()}}
BSUB = ["GA raw", "BGWO raw", "SFS-transfer raw", "native SFS post27", "native SFS all59"]


def random_6n(pool_name):
    """Replay step6n's random draws: default_rng(fold), 100 x choice(pool, k) after the search."""
    pool = RC.POOL_ALL if pool_name == "all59" else RC.POOL_POST
    out = {}
    for f in range(10):
        k = int(runs6n[(runs6n.pool == pool_name) & (runs6n.fold == f)].k.iloc[0]); rng = np.random.default_rng(f)
        out[f] = [[CH[c] for c in rng.choice(pool, k, replace=False)] for _ in range(100)]
    return out
RND6N = {p: random_6n(p) for p in ["all59", "post27"]}


def session_counts(keep, f):
    """Kept trials per test participant of fold f and session, under row mask keep."""
    return {(p, s): int((keep & (part == p) & (sess == s)).sum() // 2) for p in FOLDS[f] for s in (0, 1)}


# ------------------------------------------------------------------ scoring of fixed subsets
def score(F3, rows, chs, f):
    """LDA(OAS) on features of channels chs over row mask rows, z-scored within participant; per-participant BA."""
    ci_ = [CH.index(c) for c in chs]
    X = RC.zs(F3(ci_, rows), part[rows]); yy, pp, fo = y[rows], part[rows], fold[rows]
    tr, te = fo != f, fo == f
    pr = RC.lda().fit(X[tr], yy[tr]).predict(X[te])
    return {p: (balanced_accuracy_score(yy[te][pp[te] == p], pr[pp[te] == p]) if (pp[te] == p).any() else np.nan,
                int((pp[te] == p).sum() // 2)) for p in FOLDS[f]}

def score_b(rows, chs, f):
    """As score() on raw features, after OLS regression on the 18 pre-ICA proxies (z-scored within participant on rows)."""
    ci_ = [CH.index(c) for c in chs]
    X = RC.zs(RAWF(ci_, rows), part[rows]); E = RC.zs(RC.E_pre[rows], part[rows]); E[~np.isfinite(E)] = 0.0
    yy, pp, fo = y[rows], part[rows], fold[rows]; tr, te = fo != f, fo == f
    A = np.c_[np.ones(tr.sum()), E[tr]]; B = np.linalg.lstsq(A, X[tr], rcond=None)[0]
    Xtr, Xte = X[tr] - A @ B, X[te] - np.c_[np.ones(te.sum()), E[te]] @ B
    pr = RC.lda().fit(Xtr, yy[tr]).predict(Xte)
    return {p: (balanced_accuracy_score(yy[te][pp[te] == p], pr[pp[te] == p]), int((pp[te] == p).sum() // 2)) for p in FOLDS[f]}

RAWF = lambda ci_, rows: RC.Fr[:, ci_, :][rows].reshape(rows.sum(), -1)
LABF = lambda ci_, rows: X4[:, np.concatenate([CHI4[CH[c]] for c in ci_])][rows]


def task(args):
    kind, name, f = args
    out = []
    if kind == "raw_CT":
        for p, (ba, n) in score(RAWF, CT, SUB[name][f], f).items():
            out.append(dict(condition=name, features="raw", trials="CT", fold=f, participant=p, ba=ba, trials_kept=n))
    elif kind == "raw_CT_rnd":
        acc = {}
        for chs in RND6N[name][f]:
            for p, (ba, n) in score(RAWF, CT, chs, f).items(): acc.setdefault(p, []).append(ba)
        for p, v in acc.items():
            out.append(dict(condition=f"random k-subsets {name}", features="raw", trials="CT", fold=f, participant=p,
                            ba=float(np.mean(v)), trials_kept=int((CT & (part == p)).sum() // 2)))
    elif kind == "own_rnd":          # own-coverage trial counts of the 100 random draws (recounted, no labels)
        for i, chs in enumerate(RND6N[name][f]):
            keep = RC.keep_rows([CH.index(c) for c in chs])
            for (p, s), n in session_counts(keep, f).items():
                out.append(dict(pool=name, fold=f, draw=i, participant=p, session=s, kept=n))
    elif kind == "main_CT":
        for p, (ba, n) in score(LABF, CT, MAIN[name][f], f).items():
            out.append(dict(condition=name, features="main", trials="CT", fold=f, participant=p, ba=ba, trials_kept=n))
    elif kind == "var_CT":
        chs = VARS[name][f]
        res = score(RAWF, CT, chs, f) if chs else {p: (0.5, 0) for p in FOLDS[f]}
        for p, (ba, n) in res.items():
            out.append(dict(condition=name, features="raw", trials="CT", fold=f, participant=p, ba=ba, trials_kept=n))
    elif kind == "b_CT":
        for p, (ba, n) in score_b(CT, SUB[name][f], f).items():
            out.append(dict(condition=f"{name} (b)", features="raw", trials="CT", fold=f, participant=p, ba=ba, trials_kept=n))
    elif kind == "own_9l":
        chs = SUB[name][f]; keep = RC.keep_rows([CH.index(c) for c in chs])
        for p, (ba, n) in score(RAWF, keep, chs, f).items():
            out.append(dict(condition=name, features="raw", trials="own", fold=f, participant=p, ba=ba, trials_kept=n))
    return out


# ------------------------------------------------------------------ intervals helper
def interval_rows(label, family, ds, a, b, folds_of):
    d = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    diff = d.a - d.b; mu, lo, hi = ci(diff) if len(d) > 1 else (diff.mean(), np.nan, np.nan)
    row = dict(dataset=ds, family=family, contrast=label, role="secondary", n=len(d), mean_a=d.a.mean(),
               mean_b=d.b.mean(), diff_mean=mu, paired_ci_low=lo, paired_ci_high=hi)
    fm = diff.groupby(d.index.map(folds_of)).agg(["mean", "size"])
    frows = [dict(dataset=ds, family=family, contrast=label, fold=int(fo), n=int(r["size"]), diff_mean=r["mean"])
             for fo, r in fm.iterrows()]
    row["folds_positive"] = int((fm["mean"] > 0).sum()); row["folds"] = len(fm)
    return row, frows


if __name__ == "__main__":
    log(f"CT = Step 4 kept & A2 on all 59 raw channels: {int(CT.sum() // 2)} trials; "
        f"min per participant {pd.Series(CT[::2]).groupby(part[::2]).sum().min()}; §9l C {int(C9L.sum() // 2)}")
    tasks = ([("raw_CT", n, f) for n in SUB for f in range(10)] + [("raw_CT_rnd", p, f) for p in RND6N for f in range(10)]
             + [("own_rnd", p, f) for p in RND6N for f in range(10)] + [("main_CT", n, f) for n in MAIN for f in range(10)]
             + [("own_9l", n, f) for n in SUB if n.startswith("§9l") for f in range(10)]
             + [("var_CT", n, f) for n in VARS for f in range(10)] + [("b_CT", n, f) for n in BSUB for f in range(10)])
    R = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, o in enumerate(pool.imap_unordered(task, tasks, chunksize=2)):
            R.append(o)
            if (i + 1) % 50 == 0: log(f"{i + 1}/{len(tasks)} tasks")
    flat = [r for o in R for r in o]
    RS = pd.DataFrame([r for r in flat if "condition" in r])
    RO = pd.DataFrame([r for r in flat if "draw" in r])
    log(f"rescoring done: {len(RS)} participant rows, {len(RO)} random-draw count rows")

    # ================================================================== A. coverage
    cov = []
    def add_cov(ds, cond, scored, kept, elig, lt20, unit, source, note="", participants_total=None):
        cov.append(dict(dataset=ds, condition=cond, participants_scored=scored, participants_total=participants_total,
                        trials_kept=kept, trials_eligible=elig, share_eligible=kept / elig if elig else np.nan,
                        participants_lt20=lt20, lt20_unit=unit, source=source, note=note))
    # ds003702 fixed row sets
    for nm, mask, src, note in [("main pipeline (Step 4 rejection; B1-B5, BGWO, GA, BPSO, SFS, all weight configs)", KEEP4,
                                 "saved", "Step 4 metadata"),
                                ("§9l common set C (A2/A3 on 27 posterior + Step 4)", C9L, "recounted", ""),
                                ("§9m-B common set CT (Step 4 + A2 on all 59 raw)", CT, "recounted", "")]:
        sc = {(p, s): int((mask & (part == p) & (sess == s)).sum() // 2) for p in RC.subs for s in (0, 1)}
        lt = sorted({p for (p, s), n in sc.items() if n < 20})
        add_cov("ds003702", nm, 47, int(mask.sum() // 2), ELIG, len(lt), "session", src, " ".join(lt), 47)
    # ds003702 fold-specific raw subsets (own channels)
    OWN = {}
    for nm, d in SUB.items():
        sc = {}
        for f, chs in d.items():
            sc.update(session_counts(RC.keep_rows([CH.index(c) for c in chs]), f))
        OWN[nm] = sc
        lt = sorted({p for (p, s), n in sc.items() if n < 20})
        scored = len({p for (p, s), n in sc.items() if n > 0})
        src = {"GA raw": "saved (step6e_survival) / recounted", "BGWO raw": "saved (step6e_survival) / recounted",
               "SFS-transfer raw": "saved (step6l_survival) / recounted"}.get(nm, "recounted")
        add_cov("ds003702", f"{nm} (own channels, raw ref)", scored, sum(sc.values()), ELIG, len(lt), "session", src,
                " ".join(lt), 47)
    for pn in RND6N:
        g = RO[RO.pool == pn]
        per_draw = g.groupby("draw").kept.sum()
        lt = g[g.kept < 20].groupby("draw").participant.nunique().reindex(range(100), fill_value=0)
        add_cov("ds003702", f"random k-subsets {pn} (own channels; mean over 100 draws)", 47, float(per_draw.mean()),
                ELIG, float(lt.mean()), "session", "recounted", f"trials min {per_draw.min()} max {per_draw.max()}", 47)
    # check against saved survival
    sv = pd.concat([rd("step6e_survival.csv"), rd("step6l_survival.csv")])
    sv = sv[sv.apply(lambda r: RC.fold_of[r.participant] == r.fold, axis=1)]
    nm_map = {"ga_default": "GA raw", "bgwo_default": "BGWO raw", "sfs_default": "SFS-transfer raw"}
    bad = [(r.config, r.participant) for _, r in sv.iterrows()
           if OWN[nm_map[r.config]][(r.participant, int(r.session == "stick"))] != r.kept_rawref]
    log(f"own-coverage recount vs saved step6e/6l survival: {len(bad)} mismatches of {len(sv)}")
    q = rd("step6q_survival.csv")
    badq = [(r.layout, r.participant) for _, r in q.iterrows()
            if OWN[f"layout {r.layout}"][(r.participant, int(r.session == "stick"))] != r.kept_raw]
    log(f"own-coverage recount vs saved step6q survival: {len(badq)} mismatches of {len(q)}")

    # ds003846 / VR-HAND
    r2d = rd("stepR2_ds003846_survival.csv"); r2c = rd("stepR2_cisir_survival.csv"); R4 = rd("stepR4_per_participant.csv")
    R3B = rd("stepR3b_per_participant.csv"); R5 = rd("stepR5_per_participant.csv"); BF = rd("stepR5_blinkfree_per_participant.csv")
    elig = {"ds003846": int(r2d.n_trials.sum()), "cisir": int(r2c[r2c.window == "act_p"].n.sum())}
    # full montage
    fmd = r2d.groupby(["participant", "cls"]).kept.sum().unstack()
    add_cov("ds003846", "full montage (B1, SFS, random, MI; R1/R3b)", int(R3B[R3B.ds == "ds003846"].participant.nunique()),
            int(fmd.values.sum()), elig["ds003846"], int((fmd.min(axis=1) < 20).sum()), "class", "saved (stepR2 survival)",
            " ".join(fmd.index[fmd.min(axis=1) < 20]), 19)
    fmc = r2c[r2c.window == "act_p"].groupby("participant").trials_kept_primary_pair.sum()
    add_cov("cisir", "full montage, unrestricted SFS (R1/R3b)", int(R3B[R3B.ds == "cisir"].sfs_ba.notna().sum()),
            int(fmc.sum()), elig["cisir"], int((fmc < 20).sum()), "class", "saved (stepR2 survival)",
            "scored: " + " ".join(sorted(R3B[(R3B.ds == "cisir") & R3B.sfs_ba.notna()].participant)), 20)
    for ds in ["ds003846", "cisir"]:
        g = R4[R4.ds == ds]; ntot = len(g)
        for sub_, lab in [("transfer", "transfer (headset)"), ("all", "re-selected SFS, all pool"), ("post", "re-selected SFS, posterior pool")]:
            miss = g[f"{sub_}_missing"].astype(bool)
            if sub_ == "transfer":
                empty = g[g.transfer_kept == 0].participant.tolist()
                scored = int(((~miss) & (g.transfer_kept > 0)).sum())
                note = (f"acquisition failure (empty subset; SFS picked only the reference): {' '.join(empty)}" if empty else "")
            else:
                scored = int((~miss).sum()); note = ("below 20 per class (missing): " + " ".join(g[miss].participant)) if miss.any() else ""
            add_cov(ds, lab, scored, int(g[f"{sub_}_kept"].sum()), elig[ds], int(miss.sum()) if sub_ != "transfer" else int(miss.sum()),
                    "class", "saved (stepR4)", note, ntot)
            if sub_ != "transfer":
                for b, bl in [("rnd", "random k-subsets (mean kept over valid draws)"), ("mi", "MI top-k"), ("poolall", "whole pool")]:
                    kc = f"{sub_}_{b}_mean_kept" if b == "rnd" else f"{sub_}_{b}_kept"
                    bc = f"{sub_}_{b}_mean_ba" if b == "rnd" else f"{sub_}_{b}_ba"
                    sc_ = int(g[bc].notna().sum())
                    note = ""
                    if b == "poolall" and ds == "cisir" and sub_ == "all":
                        note = "scored: " + " ".join(sorted(g[g[bc].notna()].participant))
                    add_cov(ds, f"{lab}: {bl}", sc_, float(g[kc].sum()), elig[ds], ntot - sc_, "class", "saved (stepR4)", note, ntot)
    add_cov("cisir", "blink-free 2-s segments (C-E 3; B1, SFS)", int(BF.participant.nunique()),
            int(BF.kept_rest.sum() + BF.kept_active.sum()), int(r2c[r2c.window == "seg_rest"].n.sum() + r2c[r2c.window == "seg_act"].n.sum()),
            20 - int(BF.participant.nunique()), "class", "saved (stepR5 blinkfree)",
            "unit = segments (rest + active), eligible = detected segments; included: " + " ".join(sorted(BF.participant)), 20)
    COV = pd.DataFrame(cov); COV.to_csv(f"{H}/step6s_coverage.csv", index=False)
    FAIL = R4[(R4.ds == "ds003846") & (R4.transfer_kept == 0)][["ds", "participant", "fold", "transfer_ba"]]
    FAIL = FAIL.assign(reason="acquisition failure: full-montage SFS subset = FCz (recording reference) only; headset subset empty",
                       fm_channels=FAIL.fold.map(dict(rd("stepR3b_runs.csv").query("ds == 'ds003846'")[["fold", "channels"]].values)))
    FAIL.to_csv(f"{H}/step6s_failures.csv", index=False)

    # ================================================================== B. common-trial vs own-coverage
    own = {}
    e = rd("step6e_per_participant.csv"); l = rd("step6l_per_participant.csv")
    own["GA raw"] = e[e.config == "ga_default"].set_index("participant").ba_rawref
    own["BGWO raw"] = e[e.config == "bgwo_default"].set_index("participant").ba_rawref
    own["SFS-transfer raw"] = l.set_index("participant").ba_rawref
    n6 = rd("step6n_per_participant.csv")
    for pn in ["all59", "post27"]:
        g = n6[n6.pool == pn].set_index("participant")
        own[f"native SFS {pn}"] = g.ba; own[f"MI top-k {pn}"] = g.mi_ba; own[f"pool-all {pn}"] = g.pool_all_ba
        own[f"random k-subsets {pn}"] = g.rnd_ba
    q6 = rd("step6q_per_participant.csv")
    for L in LAYOUTS:
        own[f"layout {L}"] = q6[(q6.layout == L) & (q6.version == "R")].set_index("participant").ba
    m6 = rd("step6m_per_participant.csv"); o6 = rd("step6o_per_participant.csv")
    own["GA raw, frontal removed"] = m6[m6.method == "GA"].set_index("participant").ba_no_frontal
    own["native SFS all59, frontal removed"] = o6[o6.pool == "all59"].set_index("participant").ba_no_frontal
    for nm, df, key in [("GA raw", m6, ("method", "GA")), ("BGWO raw", m6, ("method", "BGWO")),
                        ("SFS-transfer raw", m6, ("method", "SFS")), ("native SFS post27", o6, ("pool", "post27")),
                        ("native SFS all59", o6, ("pool", "all59"))]:
        own[f"{nm} (b)"] = df[df[key[0]] == key[1]].set_index("participant").ba_eogreg_preICA
    for nm in [n for n in SUB if n.startswith("§9l")]:
        own[nm] = RS[(RS.condition == nm) & (RS.trials == "own")].set_index("participant").ba
    p6 = rd("step6_per_participant.csv"); p6f = rd("step6f_per_participant.csv"); p5 = rd("step5_per_participant.csv")
    own_main = {"B1 all 60": p5[(p5.method == "B1_all_channels_LDA") & (p5.feature_set == "main")].set_index("participant").ba,
                "BGWO default": p6[p6.config == "bgwo_default"].set_index("participant").ba,
                "GA default": p6[p6.config == "ga_default"].set_index("participant").ba,
                "SFS default": p6f[p6f.config == "sfs_default"].set_index("participant").ba,
                "BPSO default": p6f[p6f.config == "bpso_default"].set_index("participant").ba}
    for L in LAYOUTS: own_main[f"layout {L}"] = q6[(q6.layout == L) & (q6.version == "M")].set_index("participant").ba
    own_main["SFS default, CPz removed"] = l.set_index("participant").ba_main_noCPz
    own_main["BGWO default, CPz removed"] = e[e.config == "bgwo_default"].set_index("participant").ba_main_noCPz
    own_main["GA default, CPz removed"] = e[e.config == "ga_default"].set_index("participant").ba_main_noCPz
    c9l = rd("step6r_per_participant.csv")
    CTr = []
    def ct_row(cond, feats, own_s, own_src, ct_s, own_trials, ct_trials, extra=None):
        d = pd.concat([own_s.rename("own"), ct_s.rename("ct")], axis=1).dropna(); diff = d.ct - d.own
        mu, lo, hi = ci(diff)
        r = dict(condition=cond, features=feats, n=len(d), own_ba=d.own.mean(), own_trials=own_trials, own_source=own_src,
                 ct_ba=d.ct.mean(), ct_trials=ct_trials, ct_source="rescored", ct_minus_own=mu, paired_ci_low=lo,
                 paired_ci_high=hi, n_ct_higher=int((diff > 1e-9).sum()), n_ct_lower=int((diff < -1e-9).sum()))
        if extra: r.update(extra)
        CTr.append(r)
    for nm in own:
        ct_s = RS[(RS.condition == nm) & (RS.trials == "CT") & (RS.features == "raw")].set_index("participant").ba
        base = nm.replace(" (b)", "").replace(", frontal removed", "")
        own_trials = sum(OWN[base].values()) if base in OWN else np.nan
        src = "rescored" if nm.startswith("§9l") else "saved"
        ex = None
        if nm.startswith("§9l"):
            arm, k = nm.split()[1], int(nm[-1])
            ex = dict(c9l_ba=c9l[c9l.k == k][f"{arm}_ba"].mean(), c9l_trials=int(C9L.sum() // 2))
        ct_row(nm, "raw", own[nm], src, ct_s, own_trials, int(CT.sum() // 2), ex)
    for nm in own_main:
        ct_s = RS[(RS.condition == nm) & (RS.trials == "CT") & (RS.features == "main")].set_index("participant").ba
        ct_row(nm, "main", own_main[nm], "saved", ct_s, int(KEEP4.sum() // 2), int(CT.sum() // 2))
    CTd = pd.DataFrame(CTr); CTd.to_csv(f"{H}/step6s_common_trials.csv", index=False)
    # reproduction: own-coverage rescoring of §9l at C must equal step6r is not applicable (different rows); check CT
    # rescoring of main B1 on Step 4 rows instead: not computed. Report only.

    # ================================================================== C. paired intervals and fold-level means
    IV, FM = [], []
    fo702 = lambda p: RC.fold_of[p]
    def add(label, family, ds, a, b, fo):
        r, fr = interval_rows(label, family, ds, a, b, fo); IV.append(r); FM.extend(fr)
    cur = pd.read_csv(f"{H}/step5_subset_curves.csv.gz"); cur = cur[cur.feature_set == "main"]
    for nm, runs, cfg in [("BGWO default", runs6, "bgwo_default"), ("GA default", runs6, "ga_default"),
                          ("SFS default", runs6f, "sfs_default"), ("BPSO default", runs6f, "bpso_default")]:
        kmap = dict(zip(runs[runs.config == cfg].fold, runs[runs.config == cfg].k))
        sub = pd.concat([cur[(cur.fold == f) & (cur.k == k)] for f, k in kmap.items()])
        rnd = sub[sub.method == "B3_random"].groupby("participant").ba.mean()
        mi = sub[sub.method == "B4_MI_topk"].set_index("participant").ba
        add(f"{nm} − random at k", "1 search vs random/MI (main)", "ds003702", own_main[nm], rnd, fo702)
        add(f"{nm} − MI top-k", "1 search vs random/MI (main)", "ds003702", own_main[nm], mi, fo702)
    for pn in ["all59", "post27"]:
        add(f"native SFS {pn} − random at k", "1 search vs random/MI (native)", "ds003702", own[f"native SFS {pn}"], own[f"random k-subsets {pn}"], fo702)
        add(f"native SFS {pn} − MI top-k", "1 search vs random/MI (native)", "ds003702", own[f"native SFS {pn}"], own[f"MI top-k {pn}"], fo702)
    for k in (3, 4):
        g = c9l[c9l.k == k].set_index("participant")
        for arm in ["reselect", "transfer"]:
            add(f"§9l {arm} k={k} − random at k", "1 search vs random/MI (§9l)", "ds003702", g[f"{arm}_ba"], g.rnd_ba, fo702)
            add(f"§9l {arm} k={k} − MI top-k", "1 search vs random/MI (§9l)", "ds003702", g[f"{arm}_ba"], g.mi_ba, fo702)
        add(f"§9l reselect − transfer k={k}", "§9l primary", "ds003702", g.reselect_ba, g.transfer_ba, fo702)
    for nm in ["BGWO default", "GA default", "BPSO default"]:
        add(f"{nm} − SFS default", "2 metaheuristics vs SFS (main)", "ds003702", own_main[nm], own_main["SFS default"], fo702)
    for cfg, df, lab in [("bgwo_default", e, "BGWO"), ("ga_default", e, "GA"), ("sfs_default", l, "SFS")]:
        g = df[df.config == cfg].set_index("participant")
        add(f"{lab}: main CPz dropped − main", "3 CPz removal", "ds003702", g.ba_main_noCPz, g.ba_main, fo702)
        add(f"{lab}: raw reference − main CPz dropped", "3 CPz removal", "ds003702", g.ba_rawref, g.ba_main_noCPz, fo702)
        add(f"{lab}: raw reference − main", "3 CPz removal", "ds003702", g.ba_rawref, g.ba_main, fo702)
    # 6. Table 6 rows, ds003702 (§9m amendment)
    T6 = "6 Table 6 rows (ds003702)"
    add("post27(b) − post27", T6, "ds003702", own["native SFS post27 (b)"], own["native SFS post27"], fo702)
    add("all59(b) − all59", T6, "ds003702", own["native SFS all59 (b)"], own["native SFS all59"], fo702)
    for lab in ["SFS-transfer raw", "GA raw", "BGWO raw"]:
        add(f"post27(b) − {lab.replace(' raw', '')}(b)", T6, "ds003702", own["native SFS post27 (b)"], own[f"{lab} (b)"], fo702)
    add("post27 − SFS-transfer raw (re-selection − transfer)", T6, "ds003702", own["native SFS post27"], own["SFS-transfer raw"], fo702)
    # 4. layouts vs selected (as step6q families)
    m6 = rd("step6m_per_participant.csv"); o6 = rd("step6o_per_participant.csv")
    ser = lambda df, col: df.set_index("participant")[col]
    REF = {"M": {"BGWO default": own_main["BGWO default"], "GA default": own_main["GA default"], "SFS default": own_main["SFS default"]},
           "R": {"GA raw": ser(m6[m6.method == "GA"], "ba_raw"), "BGWO raw": ser(m6[m6.method == "BGWO"], "ba_raw"),
                 "SFS-transfer raw": ser(m6[m6.method == "SFS"], "ba_raw"), "post27 native SFS": own["native SFS post27"]},
           "Rb": {"GA(b)": ser(m6[m6.method == "GA"], "ba_eogreg_preICA"), "BGWO(b)": ser(m6[m6.method == "BGWO"], "ba_eogreg_preICA"),
                  "SFS-transfer(b)": ser(m6[m6.method == "SFS"], "ba_eogreg_preICA"), "post27(b)": ser(o6[o6.pool == "post27"], "ba_eogreg_preICA")}}
    for L in LAYOUTS:
        gm = q6[(q6.layout == L) & (q6.version == "M")].set_index("participant")
        gr = q6[(q6.layout == L) & (q6.version == "R")].set_index("participant")
        for lab, s in REF["M"].items(): add(f"{L} M − {lab}", "4 layouts vs selected (M)", "ds003702", gm.ba, s, fo702)
        add(f"{L} M − random at size", "4 layouts vs selected (M)", "ds003702", gm.ba, gm.rnd_ba, fo702)
        add(f"{L} M − MI at size", "4 layouts vs selected (M)", "ds003702", gm.ba, gm.mi_ba, fo702)
        for lab, s in REF["R"].items(): add(f"{L} R − {lab}", "4 layouts vs selected (R)", "ds003702", gr.ba, s, fo702)
        for lab, s in REF["Rb"].items(): add(f"{L} R(b) − {lab}", "4 layouts vs selected (R(b))", "ds003702", gr.ba_eogreg, s, fo702)
    # 5. replication
    rf = rd("stepR3a_folds.csv"); fo_r = {(d, p): f for d, p, f in rf[["dataset", "participant", "fold"]].values}
    for ds in ["ds003846", "cisir"]:
        fo = lambda p, ds=ds: fo_r[(ds, p)]
        g3 = R3B[R3B.ds == ds].set_index("participant"); g4 = R4[R4.ds == ds].set_index("participant")
        add("R1 SFS − random at k", "5 replication R1", ds, g3.sfs_ba, g3.rnd_mean_ba, fo)
        add("R1 SFS − MI top-k", "5 replication R1", ds, g3.sfs_ba, g3.mi_ba, fo)
        a = lambda c: g4[c].where(~g4[c.split("_")[0] + "_missing"].astype(bool)) if c.split("_")[0] in ("all", "post") else g4[c]
        add("R3 transfer − full-montage SFS", "5 replication R3", ds, g4.transfer_ba, g4.fm_sfs_ba, fo)
        add("R3 all − transfer", "5 replication R3", ds, a("all_ba"), g4.transfer_ba, fo)
        add("R3 post − transfer", "5 replication R3", ds, a("post_ba"), g4.transfer_ba, fo)
        for s_ in ["all", "post"]:
            add(f"R3 {s_} SFS − random at k", "5 replication R3 baselines", ds, a(f"{s_}_ba"), g4[f"{s_}_rnd_mean_ba"], fo)
            add(f"R3 {s_} SFS − MI top-k", "5 replication R3 baselines", ds, a(f"{s_}_ba"), g4[f"{s_}_mi_ba"], fo)
            add(f"R3 {s_} SFS − whole pool", "5 replication R3 baselines", ds, a(f"{s_}_ba"), g4[f"{s_}_poolall_ba"], fo)
        g5 = R5[(R5.ds == ds) & (~R5.missing.astype(bool))]
        v = lambda s_, var: g5[(g5.subset == s_) & (g5.variant == var)].set_index("participant").ba
        for s_ in ["transfer", "all", "post"] + (["fm_sfs"] if ds == "cisir" else []):
            if len(v(s_, "b")): add(f"R4 {s_}(b) − {s_} raw", "5 replication R4", ds, v(s_, "b"), v(s_, "raw"), fo)
        for s_ in ["all", "post"]:
            add(f"R4 {s_}(b) − transfer(b)", "5 replication R4", ds, v(s_, "b"), v("transfer", "b"), fo)
    IVd = pd.DataFrame(IV); IVd.to_csv(f"{H}/step6s_intervals.csv", index=False)
    pd.DataFrame(FM).to_csv(f"{H}/step6s_fold_means.csv", index=False)

    # ================================================================== D. trial-count sensitivity
    def lt20_set(sc, parts=None):
        return {p for (p, s), n in sc.items() if n < 20}
    LOW = {nm: lt20_set(sc) for nm, sc in OWN.items()}
    LOW_STEP4 = {p for p in RC.subs for s in (0, 1) if int((KEEP4 & (part == p) & (sess == s)).sum() // 2) < 20}
    LOW_C = {p for p in RC.subs for s in (0, 1) if int((C9L & (part == p) & (sess == s)).sum() // 2) < 20}
    low_ref = {"BGWO default": LOW_STEP4, "GA default": LOW_STEP4, "SFS default": LOW_STEP4,
               "GA raw": LOW["GA raw"], "BGWO raw": LOW["BGWO raw"], "SFS-transfer raw": LOW["SFS-transfer raw"],
               "post27 native SFS": LOW["native SFS post27"], "GA(b)": LOW["GA raw"], "BGWO(b)": LOW["BGWO raw"],
               "SFS-transfer(b)": LOW["SFS-transfer raw"], "post27(b)": LOW["native SFS post27"]}
    SE = []
    def sens(family, a_lab, b_lab, a, b, excl):
        d = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        full = wilcox(d.a, d.b); dr = d.drop(index=[p for p in excl if p in d.index])
        red = wilcox(dr.a, dr.b)
        SE.append(dict(family=family, a=a_lab, b=b_lab, excluded=" ".join(sorted(p for p in excl if p in d.index)),
                       n_full=len(d), diff_full=full["diff_mean"], p_full=full["p_wilcoxon"],
                       n_reduced=len(dr), diff_reduced=red["diff_mean"], p_reduced=red["p_wilcoxon"], r_rb_reduced=red["r_rb"],
                       higher_reduced=red["n_higher"], lower_reduced=red["n_lower"]))
    for L in LAYOUTS:
        gm = q6[(q6.layout == L) & (q6.version == "M")].set_index("participant")
        gr = q6[(q6.layout == L) & (q6.version == "R")].set_index("participant")
        for lab, s in REF["M"].items(): sens("M (Holm 15)", f"{L} M", lab, gm.ba, s, LOW_STEP4 | low_ref[lab])
        sens("M (Holm 15)", f"{L} M", "random matched (mean of 100)", gm.ba, gm.rnd_ba, LOW_STEP4)
        sens("M (Holm 15)", f"{L} M", "MI matched", gm.ba, gm.mi_ba, LOW_STEP4)
        for lab, s in REF["R"].items(): sens("R (Holm 12)", f"{L} R", lab, gr.ba, s, LOW[f"layout {L}"] | low_ref[lab])
        for lab, s in REF["Rb"].items(): sens("R(b) (Holm 12)", f"{L} R(b)", lab, gr.ba_eogreg, s, LOW[f"layout {L}"] | low_ref[lab])
    for k in (3, 4):
        g = c9l[c9l.k == k].set_index("participant")
        sens("§9l primary (Holm 2)", f"re-selection k={k}", "transfer", g.reselect_ba, g.transfer_ba, LOW_C)
        for arm in ["reselect", "transfer"]:
            sens("§9l secondary (Holm 8)", f"{arm} k={k}", "random k-subsets (mean of 100)", g[f"{arm}_ba"], g.rnd_ba, LOW_C)
            sens("§9l secondary (Holm 8)", f"{arm} k={k}", "MI top-k", g[f"{arm}_ba"], g.mi_ba, LOW_C)
    SEd = pd.DataFrame(SE)
    SEd["p_holm_full"] = np.nan; SEd["p_holm_reduced"] = np.nan
    for fam, g in SEd.groupby("family"):
        if "Holm" in fam:
            SEd.loc[g.index, "p_holm_full"] = holm(g.p_full); SEd.loc[g.index, "p_holm_reduced"] = holm(g.p_reduced)
    SEd.to_csv(f"{H}/step6s_sensitivity.csv", index=False)
    # check: full-sample Holm reproduces step6q / step6r
    q = rd("step6q_tests.csv"); rr = rd("step6r_tests.csv")
    log(f"step6q full-sample p reproduced: max |diff| "
        f"{np.abs(np.sort(SEd[SEd.family.isin(['M (Holm 15)', 'R (Holm 12)', 'R(b) (Holm 12)'])].p_holm_full.values) - np.sort(q[q.family != 'descriptive'].p_holm.values)).max():.2e}")
    log(f"step6r primary full-sample p reproduced: {np.allclose(np.sort(SEd[SEd.family == '§9l primary (Holm 2)'].p_holm_full), np.sort(rr[rr.family == 'primary (Holm 2)'].p_holm))}")

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    ff = lambda x: f"{x:.4f}"
    log("\nCOVERAGE\n" + COV.to_string(index=False, float_format=ff))
    log("\nACQUISITION FAILURES (ds003846)\n" + FAIL.to_string(index=False))
    log("\nCOMMON TRIALS vs OWN COVERAGE\n" + CTd.to_string(index=False, float_format=ff))
    log("\nINTERVALS (secondary)\n" + IVd.to_string(index=False, float_format=ff))
    log("\nSENSITIVITY\n" + SEd.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
