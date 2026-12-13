"""Step R0e (ANALYSIS_PLAN §12B C-R0e) - counts for the blink-free-segment control (C-E 3) and early vs late rest.
Descriptive only, no decoding. Uses the R0d blink rule and marker handling (imported from stepR0d_cisir_eye_emg).
Rule: 2-s segments; rest period = fixation onset + 0.5 s .. cue; active period = cue + [4, 9) s; first start (sample
by sample) with no FP1/FP2 blink peak inside the segment or within 0.3 s of either end; pinch-kept trials only;
participant included with >= 20 trials per class.
Outputs: stepR0e_segments.csv, stepR0e_counts.csv, stepR0e_early_late.csv, stepR0e_early_late_tests.csv, stepR0e_run.log
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import multiprocessing as mp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC
from stepR0d_cisir_eye_emg import CUES, EMG_CH, N_PER_CODE, ROOT, SF, blink_peaks, dedupe

mne.set_log_level("ERROR")
OUT = Path(__file__).resolve().parent
SEG = 2 * SF
MARGIN = int(round(0.3 * SF))   # 154 samples
MIN_TRIALS = 20


ACTIVE_START_S = 4  # C-E 3 active search period cue + [4, 9) s (changed from 3)


def first_clean(a, b, peaks):
    """First start s in [a, b - SEG] with no peak in [s - MARGIN, s + SEG + MARGIN). None if none."""
    s = a
    while s + SEG <= b:
        bad = peaks[(peaks >= s - MARGIN) & (peaks < s + SEG + MARGIN)]
        if len(bad) == 0:
            return s
        s = int(bad.max()) + MARGIN + 1   # next start whose left margin clears the last offending peak
    return None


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
    pk1, _ = blink_peaks(fp1)
    pk2, _ = blink_peaks(fp2)
    pk = np.union1d(pk1, pk2)

    desc = np.array(raw.annotations.description)
    samp = np.round(np.array(raw.annotations.onset) * SF).astype(int)
    m5 = dedupe(samp[desc == "5"])
    rests = np.sort(samp[desc == "10"])

    seg_rows, el_rows = [], []
    seen = {c: 0 for c in CUES}
    for i in np.argsort(samp, kind="stable"):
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
        if not ((m5 >= c) & (m5 < c + 10 * SF)).any():
            continue   # pinch-kept trials only
        rs = first_clean(r + SF // 2, c, pk)
        as_ = first_clean(c + ACTIVE_START_S * SF, min(c + 9 * SF, n), pk)
        seg_rows.append(dict(sub=sub, side=side, cue=code, trial_in_code=seen[code],
                             rest_start_s=(rs - r) / SF if rs is not None else np.nan,
                             active_start_s=(as_ - c) / SF if as_ is not None else np.nan,
                             fix_to_cue_s=(c - r) / SF))
        for w, (a, b) in {"early": (r + SF, r + 3 * SF), "late": (r + 3 * SF, r + 5 * SF)}.items():
            el_rows.append(dict(
                sub=sub, side=side, cue=code, trial_in_code=seen[code], window=w,
                blinks_fp1=int(((pk1 >= a) & (pk1 < b)).sum()), blinks_fp2=int(((pk2 >= a) & (pk2 < b)).sum()),
                heog_ptp_uv=float(np.ptp(heog[a:b])),
                rms30_mean=float(np.mean([np.sqrt(np.mean(emg[j, a:b] ** 2)) for j in range(len(EMG_CH))]))))
    return seg_rows, el_rows


if __name__ == "__main__":
    files = sorted(ROOT.glob("P*/P*RawCon*.set"))
    with mp.Pool(8) as pool:
        out = pool.map(run_file, files)
    S = pd.DataFrame([r for o in out for r in o[0]])
    E = pd.DataFrame([r for o in out for r in o[1]])
    S.to_csv(OUT / "stepR0e_segments.csv", index=False)
    E.to_csv(OUT / "stepR0e_early_late.csv", index=False)

    logf = open(OUT / "stepR0e_run.log", "w")

    def log(*a):
        s = " ".join(str(v) for v in a)
        print(s)
        logf.write(s + "\n")

    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 40)
    C = S.groupby("sub").agg(pinch_trials=("cue", "size"),
                             rest_seg=("rest_start_s", lambda v: int(v.notna().sum())),
                             active_seg=("active_start_s", lambda v: int(v.notna().sum())))
    C["both"] = S.assign(b=S.rest_start_s.notna() & S.active_start_s.notna()).groupby("sub").b.sum()
    C["included"] = (C.rest_seg >= MIN_TRIALS) & (C.active_seg >= MIN_TRIALS)
    C.to_csv(OUT / "stepR0e_counts.csv")
    log("== blink-free segments (C-E 3), pinch-kept trials ==")
    log(C.T.to_string())
    log(f"included participants (>= {MIN_TRIALS} per class): {int(C.included.sum())}/{len(C)}",
        sorted(C.index[C.included]))
    log("totals:", C[["pinch_trials", "rest_seg", "active_seg", "both"]].sum().to_dict(),
        "| in included participants:", C[C.included][["rest_seg", "active_seg", "both"]].sum().to_dict())
    log("\nsegment start offsets (s), rest from fixation onset, active from cue:")
    log(S[["rest_start_s", "active_start_s", "fix_to_cue_s"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())
    log("rest segments starting at the earliest allowed offset (0.5 s):", int((S.rest_start_s == 0.5).sum()),
        f"| active starting at {ACTIVE_START_S} s:", int((S.active_start_s == ACTIVE_START_S).sum()))

    metrics = ["blinks_fp1", "blinks_fp2", "share_fp1", "share_fp2", "heog_ptp_med", "rms30_med"]
    P = E.assign(share_fp1=E.blinks_fp1 > 0, share_fp2=E.blinks_fp2 > 0).groupby(["sub", "window"]).agg(
        blinks_fp1=("blinks_fp1", "mean"), blinks_fp2=("blinks_fp2", "mean"), share_fp1=("share_fp1", "mean"),
        share_fp2=("share_fp2", "mean"), heog_ptp_med=("heog_ptp_uv", "median"), rms30_med=("rms30_mean", "median"))
    Pw = P.unstack("window")
    log("\n== early (fix +1..+3 s) vs late (fix +3..+5 s) rest, per participant ==")
    log(Pw.round(3).to_string())
    T = []
    for m in metrics:
        a, b = Pw[(m, "early")], Pw[(m, "late")]
        T.append(dict(metric=m, n=len(a), early_mean=a.mean(), early_median=a.median(), late_mean=b.mean(),
                      late_median=b.median(), **SC.wilcox(a, b)))
    T = pd.DataFrame(T)
    T.to_csv(OUT / "stepR0e_early_late_tests.csv", index=False)
    log("\n== early vs late (descriptive Wilcoxon, early - late, no correction) ==")
    log(T.round(4).to_string(index=False))
    logf.close()
