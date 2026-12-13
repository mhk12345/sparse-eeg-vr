"""VR-HAND EOG-labelled channel blink check (ANALYSIS_PLAN §12K; descriptive, method as R0b).
11 participants with a live EOG-labelled channel; all continuous files; as recorded (CPz ref); 1-15 Hz.
Blinks on FP1 (R0b rule); blink-locked ratio A_EOGlab / A_FP1 (and A_FP2 / A_FP1) in +-25 ms around the averaged FP1
peak, bootstrap 95 % CI (2000, seed 0); whole-recording r with FP1, FP2, F7-F8, PZ.
Outputs: check_cisir_eog_label.csv, check_cisir_eog_label_files.csv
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

mne.set_log_level("ERROR")
ROOT = Path(__file__).resolve().parent / "cache" / "cisir" / "EEG_Data2" / "EEG_Data2"
LIVE = ["P02", "P06", "P09", "P15", "P16", "P17", "P21", "P26", "P28", "P29", "P30"]
SF = 512
FLOOR, K_MAD, CEIL, MIN_BLINKS, NBOOT = 50.0, 5.0, 1000.0, 20, 2000
HALF, WIN = SF // 2, int(round(0.025 * SF))
NAMES = ["FP1", "FP2", "EOG", "F7", "F8", "PZ"]


def run(sub):
    E = {k: [] for k in ["FP1", "FP2", "EOG"]}
    rows, cat = [], {k: [] for k in ["FP1", "FP2", "EOG", "HEOG", "PZ"]}
    for f in sorted(ROOT.glob(f"{sub}/{sub}*RawCon*.set")):
        raw = mne.io.read_raw_eeglab(f, preload=True)
        ch = {c.upper(): c for c in raw.ch_names}
        x = mne.filter.filter_data(raw.get_data(picks=[ch[n] for n in NAMES]) * 1e6, SF, 1.0, 15.0)
        fp1, fp2, eog, heog, pz = x[0], x[1], x[2], x[3] - x[4], x[5]
        med = np.median(fp1)
        thr = max(FLOOR, med + K_MAD * 1.4826 * np.median(np.abs(fp1 - med)))
        pk, _ = find_peaks(fp1, height=thr, distance=HALF)
        n_all = len(pk)
        pk = pk[(fp1[pk] <= CEIL) & (pk >= HALF) & (pk < len(fp1) - HALF)]
        for p in pk:
            for k, s in [("FP1", fp1), ("FP2", fp2), ("EOG", eog)]:
                E[k].append(s[p - HALF:p + HALF + 1])
        rows.append(dict(sub=sub, file=f.name, threshold_uv=thr, n_peaks_above_thr=n_all, n_blinks_kept=len(pk),
                         r_eog_fp1=np.corrcoef(eog, fp1)[0, 1], r_eog_fp2=np.corrcoef(eog, fp2)[0, 1],
                         r_eog_heog=np.corrcoef(eog, heog)[0, 1], r_eog_pz=np.corrcoef(eog, pz)[0, 1],
                         sd_eog_uv=eog.std()))
    A = {k: np.array(v) for k, v in E.items()}
    n = len(A["FP1"])
    F = pd.DataFrame(rows)
    res = dict(participant=sub, n_files=len(F), n_blinks=n, **{c: F[c].mean() for c in
               ["r_eog_fp1", "r_eog_fp2", "r_eog_heog", "r_eog_pz", "sd_eog_uv"]})
    if n == 0:
        return res, F
    m1 = A["FP1"].mean(0)
    lat = int(np.argmax(m1[HALF - 50:HALF + 51])) + HALF - 50
    sl = slice(lat - WIN, lat + WIN + 1)
    a = {k: v[:, sl].mean(1) for k, v in A.items()}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, (NBOOT, n))
    for k in ["EOG", "FP2"]:
        r = a[k].mean() / a["FP1"].mean()
        bs = a[k][idx].mean(1) / a["FP1"][idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res.update({f"A_{k}_uv": a[k].mean(), f"ratio_{k}_over_FP1": r, f"ci_lo_{k}": lo, f"ci_hi_{k}": hi})
    r, lo, hi = res["ratio_EOG_over_FP1"], res["ci_lo_EOG"], res["ci_hi_EOG"]
    res["A_FP1_uv"] = a["FP1"].mean()
    res["share_opposite_sign"] = float(np.mean(np.sign(A["EOG"][:, HALF]) != np.sign(A["FP1"][:, HALF])))
    res["category"] = ("undetermined (<20 blinks)" if n < MIN_BLINKS else "below the eye" if (r < 0 and hi < 0)
                       else "frontal-pole-like" if (r >= 0.5 and lo >= 0.5) else "undetermined")
    return res, F


if __name__ == "__main__":
    with mp.get_context("fork").Pool(11) as p:
        out = p.map(run, LIVE)
    R = pd.DataFrame([o[0] for o in out])
    pd.concat([o[1] for o in out]).to_csv("check_cisir_eog_label_files.csv", index=False)
    R.to_csv("check_cisir_eog_label.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(R.round(3).to_string(index=False))
