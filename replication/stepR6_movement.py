"""Step R6 (ANALYSIS_PLAN §12A R6, §12H): movement control, ds003846.
Motion time base: sample i at t = i / SamplingFrequencyEffective + (acq_time motion - acq_time EEG) from scans.tsv;
LSL latency column used to check sample spacing. Touch time = touch sample / header rate of the EEG file.
Kinematics (no smoothing): hand speed, hand acceleration magnitude (np.gradient of position), head angular speed
(norm of derivatives of the unwrapped Euler angles). Alignment check per file (§12J): grand-mean hand speed minimum within [-0.3, +0.3] s lies in
[-0.1, +0.3] s, is < 50 % of the peak in [-0.6, 0] s, and |acq_time shift| < 0.2 s; failing files (and participants
without motion) are excluded from R6 and listed; if every file fails, R6 stops.
Regressors over [0, 0.5) s from the touch: mean hand speed, mean hand acceleration, mean hand distance to the estimated
cube (median hand position at the touch over participant x condition x cube label), reaction time, mean head angular
speed; z-scored within participant on kept rows (non-finite -> 0).
(m) regression: OLS + intercept on outer-training kept rows, train/test residualised with training coefficients:
    B1, full-montage SFS (stepR3b subsets), transfer, all64, post25 (stepR4 subsets). Holm 5 (m) vs un-regressed.
(s) matched subset: greedy nearest-neighbour on hand speed at the touch within participant x condition x block_nr,
    caliper 0.2 SD of within-participant hand speed at touch, without replacement, mismatch trials in random order
    (default_rng(0)); B1, SFS, random (100), MI re-run on the matched set (stepR3b machinery, same folds). Holm 2.
§12H: a per-participant result counts only with >= 20 kept trials per class.
Outputs: stepR6_alignment.csv, stepR6_regressors.csv, stepR6_per_participant.csv, stepR6_matched_per_participant.csv,
         stepR6_matched_runs.csv, stepR6_balance.csv, stepR6_summary.csv, stepR6_tests.csv; cache/stepR6_matched/
"""
import os
import sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import json
import time
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC
import stepR3b_sfs as R3
import stepR4_headset as H
from stepR3b_sfs import summarise, zs, N_OUTER, N_CHUNKS
from stepR5_eye import eval_rows, MIN

# Root of OpenNeuro ds003846 v2.0.2 (folders sub-02 ...). Set DS003846_ROOT or place it in ./data/ds003846.
ROOT = Path(os.environ.get("DS003846_ROOT", Path(__file__).resolve().parent / "data" / "ds003846"))
REG = ["hand_speed", "hand_acc", "hand_dist_cube", "rt", "head_ang_speed"]
CALIPER = 0.2
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def acq(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f")


def vhdr_sf(p):
    for line in open(p, encoding="latin-1"):
        if line.startswith("SamplingInterval="):
            return 1e6 / float(line.split("=")[1])
    raise ValueError(p)


def file_kinematics(task):
    """Per-trial regressors and the alignment profile for one EEG file."""
    sub, ses, trials = task
    sd = ROOT / sub / f"ses-{ses}"
    motdir = sd / "motion"
    stem = f"{sub}_ses-{ses}_task-PredictionError"
    if not motdir.exists():
        return dict(sub=sub, ses=ses, status="no motion files"), None
    sc = pd.read_csv(sd / f"{sub}_ses-{ses}_scans.tsv", sep="\t").set_index("filename")
    t_eeg = acq(sc.loc[f"eeg/{stem}_eeg.vhdr", "acq_time"])
    sf = vhdr_sf(sd / "eeg" / f"{stem}_eeg.vhdr")
    trk = {}
    info = dict(sub=sub, ses=ses, eeg_header_sf=sf)
    for name, key in [("hand", "HTCViveRightHand"), ("head", "HTCViveHead")]:
        fn = f"motion/{stem}_tracksys-{key}_motion.tsv"
        ch = pd.read_csv(sd / fn.replace("_motion.tsv", "_channels.tsv"), sep="\t")
        js = json.load(open(sd / fn.replace(".tsv", ".json")))
        A = pd.read_csv(sd / fn, sep="\t", header=None).values.astype(float)
        if A.shape[1] not in (len(ch), len(ch) + 1):
            raise SystemExit(f"STOP: {fn}: {A.shape[1]} columns vs {len(ch)} channels")
        sfe = float(js["SamplingFrequencyEffective"])
        shift = (acq(sc.loc[fn, "acq_time"]) - t_eeg).total_seconds()
        t = np.arange(len(A)) / sfe + shift
        typ = list(ch.type.str.upper())
        pos = A[:, [i for i, ty in enumerate(typ) if ty == "POS"]]
        ornt = A[:, [i for i, ty in enumerate(typ) if ty == "ORNT"]]
        lat_i = [i for i, n in enumerate(ch.name) if "lat" in str(n).lower()]
        lat = A[:, lat_i[0]] if lat_i else A[:, -1]
        dl = np.diff(lat)
        info.update({f"{name}_sfe": sfe, f"{name}_shift_s": shift, f"{name}_n": len(A),
                     f"{name}_lsl_dt_median": float(np.median(dl)), f"{name}_lsl_dt_max": float(dl.max()),
                     f"{name}_lsl_span_minus_nominal_s": float((lat[-1] - lat[0]) - (len(A) - 1) / sfe),
                     f"{name}_n_nan": int(np.isnan(A).sum())})
        trk[name] = (t, pos, ornt)
    th, P, _ = trk["hand"]
    V = np.gradient(P, th, axis=0)
    speed = np.linalg.norm(V, axis=1)
    acc = np.linalg.norm(np.gradient(V, th, axis=0), axis=1)
    tq, _, E = trk["head"]
    W = np.linalg.norm(np.gradient(np.unwrap(E, axis=0), tq, axis=0), axis=1)
    tt = trials.touch.values / sf
    grid = np.arange(-1.0, 1.0 + 1e-9, 0.01)
    prof = np.array([np.interp(x + grid, th, speed, left=np.nan, right=np.nan) for x in tt])
    gm = np.nanmean(prof, 0)
    # §12J check: deceleration minimum at the touch
    pre = (grid >= -0.6) & (grid <= 0.0)
    wide = (grid >= -0.3) & (grid <= 0.3)
    peak = float(np.nanmax(gm[pre]))
    imin = int(np.nanargmin(gm[wide]))
    t_min, v_min = float(grid[wide][imin]), float(gm[wide][imin])
    ok = (-0.1 <= t_min <= 0.3) and (v_min < 0.5 * peak) and abs(info["hand_shift_s"]) < 0.2
    info.update(status="ok" if ok else "alignment check failed (§12J)", pre_peak_speed=peak,
                pre_peak_time_s=float(grid[pre][int(np.nanargmax(gm[pre]))]), min_time_s=t_min, min_speed=v_min,
                min_over_peak=v_min / peak, n_trials=len(tt))
    pos_touch = np.c_[[np.interp(tt, th, P[:, j], left=np.nan, right=np.nan) for j in range(3)]].T
    R = []
    for i, x in enumerate(tt):
        m = (th >= x) & (th < x + 0.5)
        mq = (tq >= x) & (tq < x + 0.5)
        R.append(dict(hand_speed=speed[m].mean() if m.any() else np.nan,
                      hand_acc=acc[m].mean() if m.any() else np.nan,
                      head_ang_speed=W[mq].mean() if mq.any() else np.nan,
                      speed_at_touch=float(np.interp(x, th, speed, left=np.nan, right=np.nan)),
                      n_motion_samples=int(m.sum())))
    R = pd.DataFrame(R, index=trials.index)
    R[["px", "py", "pz"]] = pos_touch
    # cube estimate: median hand position at the touch over this file's trials with the same cube label
    for cube, g in trials.groupby("cube"):
        c = np.nanmedian(pos_touch[trials.index.get_indexer(g.index)], axis=0)
        for idx in g.index:
            x = tt[trials.index.get_loc(idx)]
            m = (th >= x) & (th < x + 0.5)
            R.loc[idx, "hand_dist_cube"] = np.linalg.norm(P[m] - c, axis=1).mean() if m.any() else np.nan
    R["rt"] = trials.rt.values.astype(float)
    R["file_ok"] = ok
    info["profile"] = gm.tolist()
    return info, R


def zfin(R, part):
    Z = zs(R, part)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def restrict(d, m):
    n = len(d["y"])
    arr = (np.ndarray, pd.api.extensions.ExtensionArray)
    out = {k: (np.asarray(v)[m] if isinstance(v, arr) and np.ndim(v) >= 1 and len(v) == n else v) for k, v in d.items()}
    ps = set(out["part"])
    out["fo"] = {p: f for p, f in d["fo"].items() if p in ps}
    out["E"] = {}
    return out


def chunks(part, nuis, order):
    chunk = np.full(len(part), -1)
    for p in np.unique(part):
        for lv in (0, 1):
            m = np.where((part == p) & (nuis == lv))[0]
            if not len(m):
                continue
            ids = m[np.argsort(order[m], kind="stable")]
            for i, ids_i in enumerate(np.array_split(ids, N_CHUNKS)):
                chunk[ids_i] = i
    return chunk


def smd(x, y):
    a, b = x[y == 1], x[y == 0]
    return (np.nanmean(a) - np.nanmean(b)) / np.sqrt((np.nanvar(a, ddof=1) + np.nanvar(b, ddof=1)) / 2)


if __name__ == "__main__":
    z = np.load("stepR2_ds003846_features.npz", allow_pickle=True)
    M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    M["file"] = M.file.astype(str)
    inc = (M.included.astype(str) == "True").values
    tasks = [(s, f, M[(M.participant == s) & (M.file == f) & inc]) for s, f in
             M[inc][["participant", "file"]].drop_duplicates().itertuples(index=False)]
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        res = pool.map(file_kinematics, tasks)
    AL = pd.DataFrame([{k: v for k, v in i.items() if k != "profile"} for i, _ in res])
    AL.to_csv("stepR6_alignment.csv", index=False)
    pd.DataFrame({f"{i['sub']}|{i['ses']}": i["profile"] for i, _ in res if "profile" in i},
                 index=np.round(np.arange(-1.0, 1.0 + 1e-9, 0.01), 2)).to_csv("stepR6_alignment_profiles.csv")
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
    log("alignment:\n" + AL[["sub", "ses", "status", "eeg_header_sf", "hand_sfe", "hand_shift_s", "head_shift_s",
                             "hand_lsl_dt_max", "hand_lsl_span_minus_nominal_s", "hand_n_nan", "pre_peak_time_s",
                             "min_time_s", "min_over_peak", "n_trials"]].to_string(index=False))
    if not (AL.status == "ok").any():
        raise SystemExit("STOP: every file fails the alignment check (§12A R6)")
    RG = pd.concat([r for _, r in res if r is not None]).reindex(M.index)
    RG["file_ok"] = RG.file_ok.fillna(False).astype(bool)
    RG = pd.concat([M[["participant", "file", "condition", "cls", "block_nr", "cube", "trial_nr"]], RG], axis=1)
    RG.to_csv("stepR6_regressors.csv")
    valid = inc & RG.file_ok.values
    excl = sorted(set(M.participant[inc]) - set(M.participant[valid]))
    log(f"R6 rows {valid.sum()} of {inc.sum()} included; participants excluded entirely: {excl}; "
        f"files failing: {AL[AL.status != 'ok'][['sub', 'ses', 'status']].values.tolist()}; "
        f"non-finite regressor values on valid rows: "
        f"{ {c: int((~np.isfinite(RG.loc[valid, c].astype(float))).sum()) for c in REG + ['speed_at_touch']} }")
    REGM = RG[REG].astype(float).values

    # ---------------- (m) regression: full montage (B1, SFS) and headset (transfer, all, post)
    d = R3.load("ds003846")
    d["ds"] = "ds003846"
    sel_full = z["keep"].astype(bool) & inc
    vf = valid[sel_full]
    dF = restrict(d, vf)
    Rfull = REGM[sel_full][vf]
    runs3 = pd.read_csv("stepR3b_runs.csv").query("ds == 'ds003846'")
    H.D["ds003846"] = H.load("ds003846")
    dh = H.D["ds003846"]
    vh = valid[inc]
    dH = restrict(dh, vh)
    dH["trial"] = np.arange(len(dH["y"]))
    Rhead = REGM[inc][vh]
    runs4 = pd.read_csv("stepR4_runs.csv").query("ds == 'ds003846'")
    tsub = pd.read_csv("stepR4_transfer_subsets.csv").query("ds == 'ds003846'")
    rows = []
    for f in range(N_OUTER):
        if not any(ff == f for ff in dF["fo"].values()):
            continue
        test_p = sorted(p for p, ff in dF["fo"].items() if ff == f)
        allF = np.ones(len(dF["y"]), bool)
        sfs = [d["names"].index(c) for c in runs3[runs3.fold == f].channels.iloc[0].split()]
        jobs = [("B1", dF, dF["X"], allF, Rfull, list(d["names"])),
                ("fm_sfs", dF, dF["X"][:, R3.cols(sfs, dF["nf"])], allF, Rfull, [d["names"][c] for c in sfs])]
        hs = {"transfer": [dh["up"][c.upper()] for c in str(tsub[tsub.fold == f].transferred.iloc[0]).split()
                           if c and c != "nan"]}
        for pl in ["all", "post"]:
            hs[pl] = [dh["up"][c.upper()] for c in runs4[(runs4.pool == pl) & (runs4.fold == f)].channels.iloc[0].split()]
        for name, chs in hs.items():
            if not chs:
                for v in ["raw", "m"]:
                    for p in test_p:
                        rows.append(dict(fold=f, participant=p, subset=name, variant=v, channels="", ba=0.5,
                                         kept=0, missing=False))
                continue
            keep = H.keep_rows(dH, chs)
            jobs.append((name, dH, H.feats(dH, chs, keep), keep, Rhead, [dh["names"][c] for c in chs]))
        for name, dd, X, keep, Rm, chn in jobs:
            for v, RR in [("raw", None), ("m", Rm)]:
                for p, r in eval_rows(dd, X, keep, f, RR).items():
                    rows.append(dict(fold=f, participant=p, subset=name, variant=v, channels=" ".join(chn) if
                                     name != "B1" else "all 65", ba=r["ba"], kept=r["kept"], missing=r["missing"]))
    O = pd.DataFrame(rows)
    O.to_csv("stepR6_per_participant.csv", index=False)
    log("(m) regression done")

    # ---------------- (s) matched subset (full-montage kept rows of valid files)
    Mf = M[sel_full].reset_index(drop=True)[vf].reset_index(drop=True)
    RGf = RG[sel_full].reset_index(drop=True)[vf].reset_index(drop=True)
    spd = RGf.speed_at_touch.astype(float).values
    sd_p = {p: np.nanstd(spd[Mf.participant.values == p], ddof=1) for p in np.unique(Mf.participant)}
    rng = np.random.default_rng(0)
    matched = np.zeros(len(Mf), bool)
    strata = []
    for (p, c, b), g in Mf.groupby(["participant", "condition", "block_nr"], sort=True):
        idx = g.index.values
        mis = idx[(dF["y"][idx] == 1) & np.isfinite(spd[idx])]
        avail = list(idx[(dF["y"][idx] == 0) & np.isfinite(spd[idx])])
        n_pair = 0
        for i in rng.permutation(mis):
            if not avail:
                break
            dif = np.abs(spd[avail] - spd[i])
            j = int(np.argmin(dif))
            if dif[j] <= CALIPER * sd_p[p]:
                matched[i] = matched[avail[j]] = True
                avail.pop(j)
                n_pair += 1
        strata.append(dict(participant=p, condition=c, block_nr=b, n_mismatch=int((dF["y"][idx] == 1).sum()),
                           n_match=int((dF["y"][idx] == 0).sum()), n_pairs=n_pair))
    pd.DataFrame(strata).to_csv("stepR6_matching_strata.csv", index=False)
    dM = restrict(dF, matched)
    dM["X"] = zs(dM["X"], dM["part"])
    dM["chunk"] = chunks(dM["part"], dM["nuis"], Mf["sample"].astype(int).values[matched])
    dM["priors"] = [0.5, 0.5]
    dM["ds"] = "ds003846_matched"
    # balance
    B = []
    Zall = {c: zs(RGf[[c]].astype(float).values, Mf.participant.values)[:, 0] for c in REG + ["speed_at_touch"]}
    for c in REG + ["speed_at_touch"]:
        for lab, m in [("before (R6 full-montage rows)", np.ones(len(Mf), bool)), ("after matching", matched)]:
            per = [smd(Zall[c][m & (Mf.participant.values == p)], dF["y"][m & (Mf.participant.values == p)])
                   for p in np.unique(Mf.participant)]
            B.append(dict(variable=c, set=lab, smd_pooled_within_z=smd(Zall[c][m], dF["y"][m]),
                          smd_mean_of_participants=float(np.nanmean(per)), smd_median_of_participants=float(np.nanmedian(per)),
                          n_mismatch=int((dF["y"][m] == 1).sum()), n_match=int((dF["y"][m] == 0).sum())))
    B = pd.DataFrame(B)
    B.to_csv("stepR6_balance.csv", index=False)
    log("balance:\n" + B.round(4).to_string(index=False))
    R3.D["ds003846_matched"] = dM
    R3.OUT = "cache/stepR6_matched"
    os.makedirs(R3.OUT, exist_ok=True)
    folds = sorted(set(dM["fo"].values()))
    RR = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for r, cached in pool.imap_unordered(R3.run, [("ds003846_matched", f) for f in folds]):
            log(f"  matched fold {r['fold']}: k={r['k']} {' '.join(r['channels'])} | {r['n_eval']} evals"
                f"{' (cached)' if cached else ''}")
            RR.append(r)
    RR.sort(key=lambda r: r["fold"])
    MR = []
    for r in RR:
        b1 = R3.ba_only(dM, dM["X"], r["fold"])
        for p, v in r["per_participant"].items():
            q = dM["part"] == p
            c0, c1 = int((q & (dM["y"] == 0)).sum()), int((q & (dM["y"] == 1)).sum())
            ok = min(c0, c1) >= MIN
            MR.append(dict(fold=r["fold"], participant=p, k=r["k"], channels=" ".join(r["channels"]),
                           mi_channels=" ".join(r["mi_channels"]), sfs_ba=v["sfs"]["ba"] if ok else np.nan,
                           rnd_mean_ba=float(np.mean(v["rnd"])) if ok else np.nan,
                           mi_ba=v["mi"]["ba"] if ok else np.nan, b1_ba=b1[p] if ok else np.nan,
                           kept_match=c0, kept_mismatch=c1, missing=not ok))
    MR = pd.DataFrame(MR)
    MR.to_csv("stepR6_matched_per_participant.csv", index=False)
    pd.DataFrame([{k: (" ".join(v) if k.endswith("channels") else v) for k, v in r.items()
                   if k not in ("per_participant", "curve")} for r in RR]).to_csv("stepR6_matched_runs.csv", index=False)

    # ---------------- summaries and tests
    S, T = [], []
    for (sub, var), g in O.groupby(["subset", "variant"], sort=False):
        v = g.ba.dropna()
        S.append(dict(analysis="R6 (m)", model=f"{sub} {var}", n_missing=int(g.ba.isna().sum()),
                      trials_kept=int(g.kept.sum()), **summarise(v)))
    W = O.pivot_table(index="participant", columns=["subset", "variant"], values="ba")
    rows = []
    for s in ["B1", "fm_sfs", "transfer", "all", "post"]:
        x = W[[(s, "m"), (s, "raw")]].dropna()
        rows.append(dict(family="R6-reg (Holm 5)", a=f"{s} (m)", b=f"{s} un-regressed", **SC.wilcox(x[(s, "m")], x[(s, "raw")])))
    for r, h in zip(rows, SC.holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = h
    T += rows
    G = MR.dropna(subset=["sfs_ba"])
    rows = [dict(family="R6-matched (Holm 2)", a="matched SFS", b=b, **SC.wilcox(G.sfs_ba, G[c]))
            for b, c in [("matched random at k (mean)", "rnd_mean_ba"), ("matched MI top-k", "mi_ba")]]
    for r, h in zip(rows, SC.holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = h
    T += rows
    P3 = pd.read_csv("stepR3b_per_participant.csv").query("ds == 'ds003846'").set_index("participant")
    for c in ["b1_ba", "sfs_ba"]:
        x = G.set_index("participant")[c]
        T.append(dict(family="descriptive", a=f"matched {c}", b=f"full-set {c} (R3)",
                      **SC.wilcox(x, P3[c].reindex(x.index)), p_holm=np.nan))
    for c in ["b1_ba", "sfs_ba", "rnd_mean_ba", "mi_ba"]:
        S.append(dict(analysis="R6 (s) matched", model=c, n_missing=int(MR[c].isna().sum()),
                      trials_kept=f"match {int(MR.kept_match.sum())} / mismatch {int(MR.kept_mismatch.sum())}",
                      **summarise(G[c])))
    S, T = pd.DataFrame(S), pd.DataFrame(T)
    S.to_csv("stepR6_summary.csv", index=False)
    T.to_csv("stepR6_tests.csv", index=False)
    print(pd.read_csv("stepR6_matched_runs.csv")[["fold", "k", "channels", "mi_channels", "F", "BA_target_inner",
                                                 "ref_chosen"]].to_string(index=False))
    print(S.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))
