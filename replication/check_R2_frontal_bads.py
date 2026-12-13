"""Diagnostic for R2 (descriptive): which §4 bad-channel criterion flags the frontal channels, and does it
track blink rate? Recomputes the R2 bad-channel step exactly (same data, filters, task mask, windows) and reports
the criteria for frontal sites. Output: check_R2_frontal_bads.csv
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "2"
import multiprocessing as mp
import sys

import mne
import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
import r2_common as RC
import stepR2_preproc_cisir as C
import stepR2_preproc_ds003846 as P

mne.set_log_level("ERROR")
FRONT = ["FP1", "FPZ", "FP2", "AF7", "AF3", "AF4", "AF8", "F7", "F8"]


def criteria(D, names, task, Wp):
    X = D[:, task]
    lv = np.log(X.var(1))
    z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))))
    frac = (Wp > RC.THRESH_UV).mean(0)
    return z, frac


def cisir(sub):
    raws, T, offset, spans_all = [], [], 0, []
    for side in ["Left", "Right"]:
        raw = mne.io.read_raw_eeglab(C.ROOT / sub / f"{sub}L64S512RawCon{side}.set", preload=True)
        bl = mne.filter.filter_data(raw.get_data(picks=["FP1", "FP2"]) * 1e6, C.SF, 1.0, 15.0)
        w, spans = C.windows_of(raw, bl[0], bl[1], side)
        n = raw.n_times
        spans_all.append((offset + max(spans[0][0] - 5 * C.SF, 0), offset + min(spans[-1][1] + 5 * C.SF, n)))
        w["sample"] = w.start + offset
        T.append(w)
        raw.drop_channels(["M1", "M2", "EOG"])
        raw.set_annotations(None)
        mne.add_reference_channels(raw, "CPz", copy=False)
        raw.notch_filter([50, 100])
        raw.filter(1.0, 45.0, fir_design="firwin")
        offset += n
        raws.append(raw)
    raw = mne.concatenate_raws(raws)
    T = pd.concat(T, ignore_index=True)
    names = [c.upper() for c in raw.ch_names[:61]]
    task = np.zeros(raw.n_times, bool)
    for a, b in spans_all:
        task[a:b] = True
    D = raw.get_data() * 1e6
    D -= D.mean(0)
    prim = T.window.isin(["rest_p", "act_p"]).values
    W = RC.cut(D[:61], T["sample"].values[prim], C.N)
    z, frac = criteria(D[:61], names, task, np.ptp(W, -1))
    lab = T.label.values[prim]
    out = []
    for ch in FRONT:
        i = names.index(ch)
        out.append(dict(dataset="cisir", sub=sub, ch=ch, z_logvar=z[i], frac_ptp150=frac[i],
                        frac_ptp150_rest=(np.ptp(W[lab == "rest", i], -1) > 150).mean(),
                        frac_ptp150_active=(np.ptp(W[lab == "active", i], -1) > 150).mean(),
                        bad=bool(z[i] > RC.BAD_Z or frac[i] > RC.BAD_FRAC)))
    return out


def ds(sub):
    raws, T, offset, spans = [], [], 0, []
    for ses, p in P.files_of(sub):
        raw = mne.io.read_raw_brainvision(p, preload=True)
        sf = raw.info["sfreq"]
        t = P.trials_of(pd.read_csv(str(p).replace("_eeg.vhdr", "_events.tsv"), sep="\t"), sf)
        with raw.info._unlock():
            raw.info["sfreq"] = P.FS_NOM
        mne.add_reference_channels(raw, "FCz", copy=False)
        raw.notch_filter([50, 100])
        raw.filter(1.0, 45.0, fir_design="firwin")
        sp = t.spawn.dropna().astype(int).values
        spans.append((offset + max(int(sp.min()) - 2500, 0), offset + min(int(t.touch.max()) + 2500, raw.n_times)))
        t["sample"] = t.touch + offset
        T.append(t)
        offset += raw.n_times
        raws.append(raw)
    raw = mne.concatenate_raws(raws) if len(raws) > 1 else raws[0]
    T = pd.concat(T, ignore_index=True)
    names = [c.upper() for c in raw.ch_names[:64]]
    task = np.zeros(raw.n_times, bool)
    for a, b in spans:
        task[a:b] = True
    D = raw.get_data() * 1e6
    D -= D.mean(0)
    W = RC.cut(D[:64], T["sample"].values, P.N)
    z, frac = criteria(D[:64], names, task, np.ptp(W, -1))
    return [dict(dataset="ds003846", sub=sub, ch=ch, z_logvar=z[names.index(ch)], frac_ptp150=frac[names.index(ch)],
                 bad=bool(z[names.index(ch)] > RC.BAD_Z or frac[names.index(ch)] > RC.BAD_FRAC))
            for ch in ["FP1", "FP2", "AF7", "AF8", "F7", "F8"]]


if __name__ == "__main__":
    subs_c = sorted(p.name for p in C.ROOT.glob("P*") if p.is_dir())
    subs_d = sorted(p.name for p in P.ROOT.glob("sub-*") if p.is_dir())
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pool:
        rc = pool.map(cisir, subs_c)
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        rd = pool.map(ds, subs_d)
    R = pd.DataFrame([r for o in rc + rd for r in o])
    R.to_csv("check_R2_frontal_bads.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400)
    blink = pd.read_csv("stepR0d_participants.csv")
    blink = blink[(blink.trials == "pinch_kept") & (blink.window == "rest")].set_index("sub").blinks_fp1
    c = R[R.dataset == "cisir"].pivot(index="sub", columns="ch", values=["z_logvar", "frac_ptp150"]).round(2)
    c["rest_blinks_per_window_R0d"] = blink.round(2)
    print(c.to_string())
    print(R[R.dataset == "cisir"].groupby("ch")[["frac_ptp150_rest", "frac_ptp150_active"]].mean().round(3).to_string())
    print(R[R.dataset == "ds003846"].pivot(index="sub", columns="ch", values=["z_logvar", "frac_ptp150"]).round(2).to_string())
