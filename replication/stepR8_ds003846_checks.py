"""Step R8 (ANALYSIS_PLAN.md §12M): ds003846 checks.
1. Feature set (T time bins vs S spectral) chosen inside each outer training set: SFS by lower final inner F (R3b SFS run
   on set S here; set T reused from cache/stepR3b), B1 by higher inner BA (5-fold participant-grouped, outer-training).
2. Movement-only model (5 R6 variables) on exactly the rows of each R6 subset; EEG raw BA on those rows reproduced first.
Outputs: stepR8_featureset_per_fold.csv, stepR8_featureset_per_participant.csv, stepR8_movement_per_participant.csv,
         stepR8_summary.csv, stepR8_tests.csv; cache/stepR8_setS/   log: stepR8_run.log
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import json, time, multiprocessing as mp
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import stepR3b_sfs as R3
import stepR4_headset as H
from stepR5_eye import eval_rows
from stepR6_movement import restrict, zfin, REG
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
from stats_common import wilcox, holm, ci

T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def signflip(ba, n_perm=10000):
    rng = np.random.default_rng(0); ba = np.asarray(ba, float)
    null = (rng.choice([-1, 1], size=(n_perm, len(ba))) * (ba - 0.5)).mean(1)
    return float((1 + np.sum(null >= ba.mean() - 0.5)) / (n_perm + 1))


def inner_b1(d, f):
    otr = np.where(d["fold"] != f)[0]; bas = []
    for a, b in GroupKFold(R3.N_INNER, shuffle=True, random_state=R3.SEED).split(otr, groups=d["part"][otr]):
        a, b = otr[a], otr[b]
        pr = R3.LDA(d["X"][a], d["y"][a], d["priors"]).predict(d["X"][b])
        pb, yb = d["part"][b], d["y"][b]
        bas.append(np.mean([balanced_accuracy_score(yb[pb == q], pr[pb == q]) for q in np.unique(pb)]))
    return float(np.mean(bas))


if __name__ == "__main__":
    # ================================================================ 1. feature set chosen inside training folds
    dT = R3.load("ds003846")
    z = np.load("stepR2_ds003846_features.npz", allow_pickle=True)
    M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    sel = (z["keep"].astype(bool) & (M.included.astype(str) == "True")).values
    FS = z["S_full"][sel]; assert FS.shape[1] == len(dT["names"]) == 65
    dS = dict(dT); dS["X"] = R3.zs(FS.reshape(len(FS), -1), dT["part"]); dS["nf"] = FS.shape[2]; dS["E"] = {}
    R3.D["ds003846_S"] = dS; R3.OUT = "cache/stepR8_setS"; os.makedirs(R3.OUT, exist_ok=True)
    log(f"set S SFS: {len(dS['y'])} rows, nf={dS['nf']}; {N_WORKERS} workers")
    folds = sorted(set(dT["fo"].values()))
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        RS = {r["fold"]: r for r, _ in pool.imap_unordered(R3.run, [("ds003846_S", f) for f in folds])}
    RT = {f: json.load(open(f"cache/stepR3b/ds003846_fold{f}.json")) for f in folds}
    log("set S searches done")
    PF, PP = [], []
    for f in folds:
        b1T, b1S = inner_b1(dT, f), inner_b1(dS, f)
        sfs_choice = "S" if RS[f]["F"] < RT[f]["F"] else "T"
        b1_choice = "S" if b1S > b1T else "T"
        PF.append(dict(fold=f, sfs_F_T=RT[f]["F"], sfs_F_S=RS[f]["F"], sfs_chosen=sfs_choice,
                       sfs_channels_T=" ".join(RT[f]["channels"]), sfs_channels_S=" ".join(RS[f]["channels"]),
                       sfs_inner_ba_T=RT[f]["BA_target_inner"], sfs_inner_ba_S=RS[f]["BA_target_inner"],
                       b1_inner_ba_T=b1T, b1_inner_ba_S=b1S, b1_chosen=b1_choice))
        bT, bS = R3.ba_only(dT, dT["X"], f), R3.ba_only(dS, dS["X"], f)
        for p in RT[f]["per_participant"]:
            t, s = RT[f]["per_participant"][p], RS[f]["per_participant"][p]
            ch = s if sfs_choice == "S" else t
            PP.append(dict(fold=f, participant=p, sfs_T=t["sfs"]["ba"], sfs_S=s["sfs"]["ba"], sfs_chosen=ch["sfs"]["ba"],
                           rnd_chosen=float(np.mean(ch["rnd"])), mi_chosen=ch["mi"]["ba"],
                           b1_T=bT[p], b1_S=bS[p], b1_chosen=bS[p] if b1_choice == "S" else bT[p]))
    PF = pd.DataFrame(PF); PP = pd.DataFrame(PP).set_index("participant").sort_index()
    PF.to_csv("stepR8_featureset_per_fold.csv", index=False); PP.to_csv("stepR8_featureset_per_participant.csv")
    # reproduction checks against saved R1 / R3a values
    r3 = pd.read_csv("stepR3b_per_participant.csv").query("ds == 'ds003846'").set_index("participant")
    a3 = pd.read_csv("stepR3a_b1_per_participant.csv").query("dataset == 'ds003846'")
    log(f"check: fixed-T SFS = stepR3b sfs_ba: {np.allclose(PP.sfs_T, r3.sfs_ba.reindex(PP.index))}; "
        f"B1 T = R3a 'B1 set T': {np.allclose(PP.b1_T, a3[a3.model == 'B1 set T'].set_index('participant').ba.reindex(PP.index))}; "
        f"B1 S = R3a 'B1 set S': {np.allclose(PP.b1_S, a3[a3.model == 'B1 set S'].set_index('participant').ba.reindex(PP.index))}")

    # ================================================================ 2. movement-only on R6 rows
    inc = (M.included.astype(str) == "True").values
    RG = pd.read_csv("stepR6_regressors.csv", index_col=0)
    valid = inc & RG.file_ok.fillna(False).astype(bool).values
    REGM = RG[REG].astype(float).values
    dT["ds"] = "ds003846"
    sel_full = z["keep"].astype(bool) & inc
    vf = valid[sel_full]; dF = restrict(dT, vf); Rfull = REGM[sel_full][vf]
    dh = H.load("ds003846"); vh = valid[inc]; dH = restrict(dh, vh); dH["trial"] = np.arange(len(dH["y"]))
    Rhead = REGM[inc][vh]
    runs3 = pd.read_csv("stepR3b_runs.csv").query("ds == 'ds003846'"); runs4 = pd.read_csv("stepR4_runs.csv").query("ds == 'ds003846'")
    tsub = pd.read_csv("stepR4_transfer_subsets.csv").query("ds == 'ds003846'")
    R6 = pd.read_csv("stepR6_per_participant.csv").query("variant == 'raw'")
    MV = []
    for f in range(R3.N_OUTER):
        if not any(ff == f for ff in dF["fo"].values()): continue
        allF = np.ones(len(dF["y"]), bool)
        sfs = [dT["names"].index(c) for c in runs3[runs3.fold == f].channels.iloc[0].split()]
        jobs = [("B1", dF, dF["X"], allF, Rfull), ("fm_sfs", dF, dF["X"][:, R3.cols(sfs, dF["nf"])], allF, Rfull)]
        hs = {"transfer": [dh["up"][c.upper()] for c in str(tsub[tsub.fold == f].transferred.iloc[0]).split() if c and c != "nan"]}
        for pl in ["all", "post"]:
            hs[pl] = [dh["up"][c.upper()] for c in runs4[(runs4.pool == pl) & (runs4.fold == f)].channels.iloc[0].split()]
        for name, chs in hs.items():
            if not chs:
                continue                                                   # acquisition failure: no rows (§9m-A)
            keep = H.keep_rows(dH, chs); jobs.append((name, dH, H.feats(dH, chs, keep), keep, Rhead))
        for name, dd, X, keep, Rm in jobs:
            eeg = eval_rows(dd, X, keep, f)
            mov = eval_rows(dd, zfin(Rm[keep], dd["part"][keep]), keep, f)
            for p in eeg:
                MV.append(dict(fold=f, participant=p, subset=name, eeg_ba=eeg[p]["ba"], mov_ba=mov[p]["ba"],
                               kept=eeg[p]["kept"], missing=eeg[p]["missing"]))
    MV = pd.DataFrame(MV)
    chk = MV.merge(R6[["participant", "subset", "ba"]], on=["participant", "subset"], how="left")
    ok = np.allclose(chk.eeg_ba.fillna(-1), chk.ba.fillna(-1))
    log(f"check: EEG raw BA on R6 rows reproduces stepR6_per_participant (raw): {ok} ({len(chk)} rows)")
    assert ok
    MV.to_csv("stepR8_movement_per_participant.csv", index=False)

    # ================================================================ summary and tests
    S, T = [], []
    for col, lab in [("sfs_chosen", "SFS, chosen set"), ("sfs_T", "SFS, fixed T"), ("sfs_S", "SFS, fixed S"),
                     ("rnd_chosen", "random at k, chosen set"), ("mi_chosen", "MI top-k, chosen set"),
                     ("b1_chosen", "B1, chosen set"), ("b1_T", "B1, fixed T"), ("b1_S", "B1, fixed S")]:
        mu, lo, hi = ci(PP[col]); S.append(dict(part="feature set", model=lab, n=len(PP), mean_ba=mu, ci_low=lo, ci_high=hi,
                                               p_signflip=signflip(PP[col]) if not col.startswith(("rnd", "mi")) else np.nan))
    t = [dict(family="R1 chosen set (Holm 2)", a="SFS chosen", b=b, **wilcox(PP.sfs_chosen, PP[c])) for c, b in
         [("rnd_chosen", "random at k (mean)"), ("mi_chosen", "MI top-k")]]
    t = pd.DataFrame(t); t["p_holm"] = holm(t.p_wilcoxon); T.append(t)
    dsc = []
    for a, b in [("sfs_chosen", "sfs_T"), ("sfs_chosen", "sfs_S"), ("b1_chosen", "b1_T"), ("b1_chosen", "b1_S")]:
        mu, lo, hi = ci(PP[a] - PP[b])
        dsc.append(dict(family="descriptive", a=a, b=b, paired_ci_low=lo, paired_ci_high=hi, **wilcox(PP[a], PP[b])))
    T.append(pd.DataFrame(dsc))
    mt = []
    for sub_, g in MV.groupby("subset", sort=False):
        g = g[~g.missing.astype(bool)].set_index("participant")
        for col, lab in [("mov_ba", "movement only"), ("eeg_ba", "EEG")]:
            mu, lo, hi = ci(g[col])
            S.append(dict(part="movement", model=f"{sub_}: {lab}", n=len(g), mean_ba=mu, ci_low=lo, ci_high=hi,
                          p_signflip=signflip(g[col]), trials=int(g.kept.sum())))
        mu, lo, hi = ci(g.eeg_ba - g.mov_ba)
        mt.append(dict(family="EEG − movement (Holm 5)", a=f"{sub_} EEG", b=f"{sub_} movement only",
                       paired_ci_low=lo, paired_ci_high=hi, **wilcox(g.eeg_ba, g.mov_ba)))
    mt = pd.DataFrame(mt); mt["p_holm"] = holm(mt.p_wilcoxon); T.append(mt)
    S = pd.DataFrame(S); T = pd.concat(T, ignore_index=True)
    S.to_csv("stepR8_summary.csv", index=False); T.to_csv("stepR8_tests.csv", index=False)
    pd.set_option("display.width", 250)
    log("\n" + PF.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("\n" + T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("done")
