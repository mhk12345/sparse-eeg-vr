"""Step R0b - blink-polarity check of the EOG-typed channel 'Fp2' in ds003846.
Decision rule in stepR0b_blink_polarity_RULE.md. Descriptive only.
Reads Fp1 and Fp2(EOG) in place (BrainVision float32, multiplexed, resolution 1 = uV), FCz reference as recorded.
Outputs: stepR0b_per_participant.csv, stepR0b_per_file.csv, stepR0b_erp.csv.gz, stepR0b_run.log
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import multiprocessing as mp
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

mne.set_log_level("ERROR")
# Root of OpenNeuro ds003846 v2.0.2 (folders sub-02 ...). Set DS003846_ROOT or place it in ./data/ds003846.
ROOT = Path(os.environ.get("DS003846_ROOT", Path(__file__).resolve().parent / "data" / "ds003846"))
OUT = Path(__file__).resolve().parent
SF = 500.0
HALF = 250          # 0.5 s
WIN = 12            # +-25 ms ~ 12 samples at 500 Hz (25 samples total)
FLOOR, CEIL, K_MAD = 50.0, 1000.0, 5.0
MIN_BLINKS, NBOOT = 20, 2000


def files_for(sub):
    fs = []
    for ses in sorted((ROOT / sub).glob("ses-*")):
        if ses.name.startswith("ses-EMS"):
            continue
        fs += sorted((ses / "eeg").glob("*_eeg.vhdr"))
    return fs


def read_two(vhdr):
    txt = vhdr.read_text(errors="replace")
    nch = int(re.search(r"NumberOfChannels=(\d+)", txt).group(1))
    assert "BinaryFormat=IEEE_FLOAT_32" in txt and "DataOrientation=MULTIPLEXED" in txt
    chans = re.findall(r"^Ch(\d+)=([^,]*),[^,]*,([^,\n]*)", txt, flags=re.M)
    idx = {name: (int(i) - 1, float(res or 1)) for i, name, res in chans}
    data = np.fromfile(vhdr.with_suffix(".eeg"), dtype="<f4").reshape(-1, nch)
    out = []
    for n in ("Fp1", "Fp2"):
        i, res = idx[n]
        out.append(data[:, i].astype(np.float64) * res)
    return np.vstack(out)


def run(sub):
    rows, ep_fp1, ep_eog = [], [], []
    for vh in files_for(sub):
        x = read_two(vh)
        x = mne.filter.filter_data(x, SF, 1.0, 15.0)
        fp1, eog = x
        med = np.median(fp1)
        mad = np.median(np.abs(fp1 - med))
        thr = max(FLOOR, med + K_MAD * 1.4826 * mad)
        pk, _ = find_peaks(fp1, height=thr, distance=HALF)
        n_all = len(pk)
        pk = pk[(fp1[pk] <= CEIL) & (pk >= HALF) & (pk < len(fp1) - HALF)]
        for p in pk:
            ep_fp1.append(fp1[p - HALF:p + HALF + 1])
            ep_eog.append(eog[p - HALF:p + HALF + 1])
        rows.append(dict(sub=sub, file=vh.name, threshold_uv=thr, n_peaks_above_thr=n_all,
                         n_blinks_kept=len(pk), r_raw_fp1_eog_1_15=np.corrcoef(fp1, eog)[0, 1]))
    E1, E2 = np.array(ep_fp1), np.array(ep_eog)
    n = len(E1)
    res = dict(sub=sub, n_blinks=n)
    if n == 0:
        return res, rows, None
    m1, m2 = E1.mean(0), E2.mean(0)
    lat = int(np.argmax(m1[HALF - 50:HALF + 51])) + HALF - 50
    sl = slice(lat - WIN, lat + WIN + 1)
    a1, a2 = E1[:, sl].mean(1), E2[:, sl].mean(1)
    r = a2.mean() / a1.mean()
    rng = np.random.default_rng(0)
    bs = np.empty(NBOOT)
    for b in range(NBOOT):
        i = rng.integers(0, n, n)
        bs[b] = a2[i].mean() / a1[i].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    opp = float(np.mean(np.sign(E2[:, HALF]) != np.sign(E1[:, HALF])))
    if n < MIN_BLINKS:
        cat = "undetermined (<20 blinks)"
    elif r < 0 and hi < 0:
        cat = "below eye (vEOG)"
    elif r >= 0.5 and lo >= 0.5:
        cat = "stayed at Fp2"
    else:
        cat = "undetermined"
    res.update(peak_latency_ms=(lat - HALF) / SF * 1000, A_Fp1_uv=a1.mean(), A_EOG_uv=a2.mean(),
               ratio_r=r, ci_lo=lo, ci_hi=hi, share_opposite_sign=opp, category=cat)
    erp = pd.DataFrame(dict(sub=sub, t_ms=(np.arange(-HALF, HALF + 1)) / SF * 1000, Fp1=m1, EOG=m2))
    return res, rows, erp


if __name__ == "__main__":
    subs = sorted(p.name for p in ROOT.glob("sub-*") if p.is_dir())
    with mp.Pool(6) as pool:
        out = pool.map(run, subs)
    pp = pd.DataFrame([o[0] for o in out])
    pf = pd.DataFrame([r for o in out for r in o[1]])
    erp = pd.concat([o[2] for o in out if o[2] is not None])
    pp.to_csv(OUT / "stepR0b_per_participant.csv", index=False)
    pf.to_csv(OUT / "stepR0b_per_file.csv", index=False)
    erp.to_csv(OUT / "stepR0b_erp.csv.gz", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    with open(OUT / "stepR0b_run.log", "w") as f:
        for s in (pf.to_string(index=False), pp.to_string(index=False),
                  pp.category.value_counts().to_string()):
            print(s); f.write(s + "\n\n")
