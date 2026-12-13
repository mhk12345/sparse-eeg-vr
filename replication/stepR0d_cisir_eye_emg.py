"""Step R0d (ANALYSIS_PLAN §12B C-R0d) - descriptive eye/muscle check, VR-HAND, rest vs active windows. No decoding.

Continuous ConLeft/ConRight files (from ./cache/cisir, extracted by stepR0c_inventory_cisir.py), CPz reference as recorded.
Windows: rest = 10 + [1,3) s; active-primary = cue + [4,6) s; active-secondary = cue + [0.5,2.5) s.
Blinks on FP1 and FP2 (1-15 Hz; R0b peak rule); F7-F8 peak-to-peak (1-15 Hz); 30-100 Hz RMS at T7/T8/FT7/FT8
after 50/100 Hz notch. Markers 4/5 de-duplicated (same code within <= 2 samples of the previous one dropped).
Outputs: stepR0d_windows.csv, stepR0d_participants.csv, stepR0d_tests.csv, stepR0d_markers.csv, stepR0d_run.log
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import multiprocessing as mp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC

mne.set_log_level("ERROR")
OUT = Path(__file__).resolve().parent
ROOT = OUT / "cache" / "cisir" / "EEG_Data2" / "EEG_Data2"
SF = 512
CUES = ["11", "12", "13", "21", "22", "23"]
WINS = {"rest": None, "active_primary": (4.0, 6.0), "active_secondary": (0.5, 2.5)}
EMG_CH = ["T7", "T8", "FT7", "FT8"]
FLOOR, CEIL, K_MAD = 50.0, 1000.0, 5.0
N_PER_CODE = 12


def blink_peaks(x):
    med = np.median(x)
    thr = max(FLOOR, med + K_MAD * 1.4826 * np.median(np.abs(x - med)))
    pk, _ = find_peaks(x, height=thr, distance=SF // 2)
    return pk[x[pk] <= CEIL], thr


def dedupe(samples):
    samples = np.sort(samples)
    if len(samples) == 0:
        return samples
    keep = np.r_[True, np.diff(samples) > 2]
    return samples[keep]


def run_file(path):
    sub = path.parent.name
    side = "Left" if "ConLeft" in path.name else "Right"
    raw = mne.io.read_raw_eeglab(path, preload=True)
    ch = {c.upper(): c for c in raw.ch_names}
    names = ["FP1", "FP2", "F7", "F8"] + EMG_CH
    x = raw.get_data(picks=[ch[n] for n in names]) * 1e6
    n = x.shape[1]
    low = mne.filter.filter_data(x[:4], SF, 1.0, 15.0)
    fp1, fp2, heog = low[0], low[1], low[2] - low[3]
    emg = mne.filter.notch_filter(x[4:], SF, [50.0, 100.0])
    emg = mne.filter.filter_data(emg, SF, 30.0, 100.0)
    pk1, thr1 = blink_peaks(fp1)
    pk2, thr2 = blink_peaks(fp2)

    desc = np.array(raw.annotations.description)
    samp = np.round(np.array(raw.annotations.onset) * SF).astype(int)
    mrow = dict(sub=sub, side=side, fp1_thr_uv=thr1, fp2_thr_uv=thr2, n_fp1_blinks=len(pk1), n_fp2_blinks=len(pk2))
    dd = {}
    for code in ["4", "5"]:
        s = np.sort(samp[desc == code])
        d = dedupe(s)
        dd[code] = d
        mrow[f"m{code}_raw"] = len(s)
        mrow[f"m{code}_dedup"] = len(d)
        mrow[f"m{code}_pairs_3_10"] = int(((np.diff(d) >= 3) & (np.diff(d) <= 10)).sum()) if len(d) > 1 else 0
    rests = np.sort(samp[desc == "10"])

    rows = []
    seen = {c: 0 for c in CUES}
    order = np.argsort(samp, kind="stable")
    for i in order:
        code = desc[i]
        if code not in CUES:
            continue
        seen[code] += 1
        if seen[code] > N_PER_CODE:
            continue
        c = samp[i]
        r = rests[rests < c]
        if not len(r):
            continue
        r = r[-1]
        pinch = bool(((dd["5"] >= c) & (dd["5"] < c + 10 * SF)).any())
        spans = {"rest": (r + SF, r + 3 * SF)}
        for w, ab in WINS.items():
            if ab is not None:
                spans[w] = (c + int(ab[0] * SF), c + int(ab[1] * SF))
        for w, (a, b) in spans.items():
            if a < 0 or b > n:
                continue
            rows.append(dict(
                sub=sub, side=side, cue=code, trial_in_code=seen[code], window=w, start=a, pinch=pinch,
                blinks_fp1=int(((pk1 >= a) & (pk1 < b)).sum()), blinks_fp2=int(((pk2 >= a) & (pk2 < b)).sum()),
                heog_ptp_uv=float(np.ptp(heog[a:b])),
                **{f"rms30_{e}": float(np.sqrt(np.mean(emg[j, a:b] ** 2))) for j, e in enumerate(EMG_CH)}))
    return rows, mrow


if __name__ == "__main__":
    files = sorted(ROOT.glob("P*/P*RawCon*.set"))
    with mp.Pool(8) as pool:
        out = pool.map(run_file, files)
    W = pd.DataFrame([r for o in out for r in o[0]])
    M = pd.DataFrame([o[1] for o in out])
    W["rms30_mean"] = W[[f"rms30_{e}" for e in EMG_CH]].mean(1)
    W["any_blink_fp1"] = W.blinks_fp1 > 0
    W["any_blink_fp2"] = W.blinks_fp2 > 0
    W.to_csv(OUT / "stepR0d_windows.csv", index=False)
    M.to_csv(OUT / "stepR0d_markers.csv", index=False)

    logf = open(OUT / "stepR0d_run.log", "w")

    def log(*a):
        s = " ".join(str(v) for v in a)
        print(s)
        logf.write(s + "\n")

    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 40)
    log("== markers 4/5 de-duplication and blink thresholds ==")
    log(M.round(1).to_string(index=False))
    log("totals:", M[["m4_raw", "m4_dedup", "m5_raw", "m5_dedup", "m4_pairs_3_10", "m5_pairs_3_10"]].sum().to_dict())

    trials = W[W.window == "rest"]
    nop = trials.groupby("sub").pinch.agg(trials="size", with_pinch="sum")
    nop["no_pinch"] = nop.trials - nop.with_pinch
    log("\n== trials and pinch exclusion ==")
    log(nop.T.to_string())
    log("total trials", int(nop.trials.sum()), "| without pinch", int(nop.no_pinch.sum()))

    S = []
    for keep_lab, Wk in [("all", W), ("pinch_kept", W[W.pinch])]:
        g = Wk.groupby(["sub", "window"]).agg(
            n=("start", "size"), blinks_fp1=("blinks_fp1", "mean"), share_blink_fp1=("any_blink_fp1", "mean"),
            blinks_fp2=("blinks_fp2", "mean"), share_blink_fp2=("any_blink_fp2", "mean"),
            heog_ptp_med=("heog_ptp_uv", "median"), rms30_med=("rms30_mean", "median")).reset_index()
        g.insert(0, "trials", keep_lab)
        S.append(g)
    S = pd.concat(S)
    S.to_csv(OUT / "stepR0d_participants.csv", index=False)
    metrics = ["blinks_fp1", "share_blink_fp1", "blinks_fp2", "share_blink_fp2", "heog_ptp_med", "rms30_med"]
    for keep_lab in ["all", "pinch_kept"]:
        log(f"\n== per participant, trials = {keep_lab} ==")
        log(S[S.trials == keep_lab].pivot(index="sub", columns="window", values=metrics).round(3).to_string())

    T = []
    for keep_lab in ["all", "pinch_kept"]:
        P = S[S.trials == keep_lab].pivot(index="sub", columns="window", values=metrics)
        for m in metrics:
            for aw in ["active_primary", "active_secondary"]:
                a, b = P[(m, "rest")], P[(m, aw)]
                T.append(dict(trials=keep_lab, metric=m, active=aw, n=len(a),
                              rest_mean=a.mean(), rest_median=a.median(), active_mean=b.mean(),
                              active_median=b.median(), **SC.wilcox(a, b)))
    T = pd.DataFrame(T)
    T.to_csv(OUT / "stepR0d_tests.csv", index=False)
    log("\n== rest vs active, across participants (descriptive Wilcoxon, no correction) ==")
    log(T.round(4).to_string(index=False))
    logf.close()
