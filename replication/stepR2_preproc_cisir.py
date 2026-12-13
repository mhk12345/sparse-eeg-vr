"""Step R2, VR-HAND (ANALYSIS_PLAN.md §12B C-R2): two preprocessing pipelines and features, no labels used except to name
rows. Continuous ConLeft/ConRight .set files from ./cache/cisir (extracted unchanged by stepR0c_inventory_cisir.py).

Trials: pinch-kept (de-duplicated marker 5 within cue + [0, 10) s); P02 first 12 cues per code.
Windows (2 s = 1,024 samples, half-open), stored as rows:
  rest_p = fixation + [3, 5) s (primary)   rest_s = fixation + [1, 3) s (secondary)
  act_p  = cue + [4, 6) s (primary)        act_s  = cue + [0.5, 2.5) s (secondary)
  seg_rest / seg_act = blink-free segments, C-E 3 rule (stepR0e: rest fixation + 0.5 s .. cue, active cue + [4, 9) s)
Per window also: FP1 and FP2 blink counts (R0d rule; for C-E 2).
Full-montage: 61 scalp + CPz zero (M1, M2, EOG excluded) -> notch 50/100 Hz -> 1-45 Hz FIR per file -> concatenate
  -> bad channels on provisional average reference (task period; windows = rest_p + act_p) -> interpolate
  -> average reference (62) -> BAD_gap (outside first fixation - 5 s .. last cue + 15 s,
  and gaps > 5 s between cue + 10 s and the next fixation) -> FastICA 30 / proxies -> A2/A3 per window (62 ch).
Eye proxies (§12E.2): F7-F8 and FP2 after interpolation, at average reference, before ICA (as ds003702); used for
  ICA matching and the pre-ICA proxy features. Post-ICA proxies: full montage after ICA.
Headset-constrained: CPz reference as recorded, 61 channels, filters only; A2/A3 stored per channel.
EOG channel: as recorded (CPz reference), notch + 1-45 Hz, S features; live = 11 participants (R0c).
Outputs: cache/stepR2_cisir/PXX.npz, stepR2_cisir_features.npz, stepR2_cisir_log.csv, stepR2_cisir_survival.csv
Usage: python stepR2_preproc_cisir.py [n_workers]   (progress: stepR2_cisir_run.log)
"""
import os
import sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "2"
import time
import multiprocessing as mp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import r2_common as RC
from stepR0d_cisir_eye_emg import CUES, N_PER_CODE, ROOT, blink_peaks, dedupe
from stepR0e_cisir_segments import ACTIVE_START_S, first_clean

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
OUT = HERE / "cache" / "stepR2_cisir"
SF = 512
N = 2 * SF
MAX_BAD = 12
MIN_TRIALS = 20
LIVE_EOG = ["P02", "P06", "P09", "P15", "P16", "P17", "P21", "P26", "P28", "P29", "P30"]
EXCL = ["M1", "M2", "EOG"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def windows_of(raw, fp1, fp2, side):
    """Trial windows for one continuous file. fp1/fp2: 1-15 Hz filtered (uV) for blink rules."""
    desc = np.array(raw.annotations.description)
    samp = np.round(np.array(raw.annotations.onset) * SF).astype(int)
    m5 = dedupe(samp[desc == "5"])
    rests = np.sort(samp[desc == "10"])
    pk1, _ = blink_peaks(fp1)
    pk2, _ = blink_peaks(fp2)
    pk = np.union1d(pk1, pk2)
    n = raw.n_times
    rows, seen, spans, ends = [], {c: 0 for c in CUES}, [], []
    for i in np.argsort(samp, kind="stable"):
        code = desc[i]
        if code not in CUES:
            continue
        seen[code] += 1
        if seen[code] > N_PER_CODE:
            continue
        c = samp[i]
        r = rests[rests < c][-1]
        spans.append((r, c + 10 * SF))
        if not ((m5 >= c) & (m5 < c + 10 * SF)).any():
            continue
        w = {"rest_p": r + 3 * SF, "rest_s": r + SF, "act_p": c + 4 * SF, "act_s": c + SF // 2,
             "seg_rest": first_clean(r + SF // 2, c, pk),
             "seg_act": first_clean(c + ACTIVE_START_S * SF, min(c + 9 * SF, n), pk)}
        for k, s in w.items():
            if s is None or s + N > n:
                continue
            rows.append(dict(side=side, cue=code, trial_in_code=seen[code], window=k,
                             label="rest" if k.startswith(("rest", "seg_rest")) else "active", start=int(s),
                             offset_s=(s - (r if "rest" in k else c)) / SF,
                             blinks_fp1=int(((pk1 >= s) & (pk1 < s + N)).sum()),
                             blinks_fp2=int(((pk2 >= s) & (pk2 < s + N)).sum())))
    return pd.DataFrame(rows), spans


def process(sub):
    out = OUT / f"{sub}.npz"
    if out.exists():
        return sub, "cached"
    t0 = time.time()
    raws, T, offset, gaps, task_spans = [], [], 0, [], []
    for side in ["Left", "Right"]:
        raw = mne.io.read_raw_eeglab(ROOT / sub / f"{sub}L64S512RawCon{side}.set", preload=True)
        assert raw.info["sfreq"] == SF
        bl = mne.filter.filter_data(raw.get_data(picks=["FP1", "FP2"]) * 1e6, SF, 1.0, 15.0)
        w, spans = windows_of(raw, bl[0], bl[1], side)
        del bl
        n = raw.n_times
        first, last = spans[0][0] - 5 * SF, spans[-1][1] + 5 * SF
        task_spans.append((offset + max(first, 0), offset + min(last, n)))
        if first > 0:
            gaps.append((offset, first))
        if last < n:
            gaps.append((offset + last, n - last))
        for (a, e), (b, _) in zip(spans[:-1], spans[1:]):
            if b - e > RC.GAP_S * SF:
                gaps.append((offset + e, b - e))
        w["sample"] = w.start + offset
        T.append(w)
        raw.set_channel_types({"EOG": "eog"})
        raw.drop_channels(["M1", "M2"])
        raw.set_annotations(None)
        mne.add_reference_channels(raw, "CPz", copy=False)
        raw.notch_filter([50, 100], picks=["eeg", "eog"])
        raw.filter(1.0, 45.0, picks=["eeg", "eog"], fir_design="firwin")
        offset += n
        raws.append(raw)
    raw = mne.concatenate_raws(raws)
    del raws
    T = pd.concat(T, ignore_index=True)
    starts = T["sample"].values
    eog_raw = raw.get_data(picks=["EOG"]) * 1e6
    raw.drop_channels(["EOG"])
    names = raw.ch_names
    assert names[-1] == "CPz" and len(names) == 62
    raw.set_montage("standard_1005", match_case=False)
    task = np.zeros(raw.n_times, bool)
    for a, b in task_spans:
        task[a:b] = True

    data = raw.get_data() * 1e6
    Wh = RC.cut(data[:61], starts, N)
    flat_h, _, flatch_h, ptpch_h = RC.window_rules(Wh)
    S_h = RC.spectral_features(Wh, SF)
    del Wh
    S_eogch = RC.spectral_features(RC.cut(eog_raw, starts, N), SF)
    D = data - data.mean(0)
    prim = T.window.isin(["rest_p", "act_p"]).values
    Wp = np.ptp(RC.cut(D[:61], starts[prim], N), -1)
    bads, det = RC.bad_channels(D[:61], names[:61], task, Wp)
    trig = {c: RC.bad_trigger(det, names.index(c)) for c in bads}
    del D, Wp, data
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    # eye proxies as ds003702 (§12E.2): after interpolation, average reference, before ICA; ICA matching + pre-ICA
    d = raw.get_data(picks=["F7", "F8", "FP2"]) * 1e6
    heog, veog = d[0] - d[1], d[2]
    eog_pre = RC.cut(np.vstack([heog, veog]), starts, N)
    del d
    raw.set_annotations(raw.annotations + mne.Annotations(
        [raw.first_time + a / SF for a, _ in gaps], [g / SF for _, g in gaps], "BAD_gap",
        orig_time=raw.annotations.orig_time))
    ics = RC.ica_ocular(raw, heog, veog, SF)
    del heog, veog
    data = raw.get_data() * 1e6
    del raw
    W = RC.cut(data, starts, N)
    eog_post = RC.cut(np.vstack([data[names.index("F7")] - data[names.index("F8")], data[names.index("FP2")]]),
                      starts, N)
    del data
    flat, ptp, _, _ = RC.window_rules(W)
    fails = np.stack([ptp > th for th in [RC.THRESH_UV] + RC.THRESH_SENS])
    S_f = RC.spectral_features(W, SF)
    del W
    np.savez(out, S_full=S_f, S_head=S_h, flatch_head=flatch_h, ptpch_head=ptpch_h, flat_head=flat_h,
             flat=flat, fails=fails, eog_S_pre=RC.spectral_features(eog_pre, SF),
             eog_S_post=RC.spectral_features(eog_post, SF), eogch_S=S_eogch,
             windows=T.to_records(index=False), names=np.array(names), bads=np.array(bads, dtype=str),
             ics=np.array(ics), bad_trigger=np.array([f"{c}:{t}" for c, t in trig.items()], dtype=str),
             det_z=det["z"], det_frac=det["frac"], det_sd=det["sd"], n_gaps=len(gaps), gap_s=sum(g for _, g in gaps) / SF, seconds=time.time() - t0)
    ok = ~flat & ~fails[0]
    return sub, (f"{time.time() - t0:.0f} s, {len(T)} windows, bads={bads}, ocular ICs={len(ics)}, "
                 f"windows passing A2/A3 {int(ok.sum())}/{len(T)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    subs = sorted(p.name for p in ROOT.glob("P*") if p.is_dir())
    log(f"{len(subs)} participants, {N_WORKERS} workers")
    with mp.get_context("fork").Pool(N_WORKERS, maxtasksperchild=1) as pool:
        for i, (sub, msg) in enumerate(pool.imap_unordered(process, subs)):
            log(f"{i + 1}/{len(subs)} {sub}: {msg}")

    rows, surv, meta = [], [], []
    keys = ["S_full", "S_head", "flatch_head", "ptpch_head", "flat_head", "flat", "eog_S_pre", "eog_S_post", "eogch_S"]
    A = {k: [] for k in keys}
    A["fail150"] = []
    for sub in subs:
        z = np.load(OUT / f"{sub}.npz", allow_pickle=True)
        t = pd.DataFrame(z["windows"])
        t.insert(0, "participant", sub)
        ok = ~z["flat"] & ~z["fails"][0]
        t["pass_A2A3"] = ok
        # trial-level keep for paired windows: both windows of the pair must pass
        for pair, (a, b) in {"primary": ("rest_p", "act_p"), "secondary": ("rest_s", "act_s")}.items():
            k = t[t.window.isin([a, b])].groupby(["side", "cue", "trial_in_code"]).pass_A2A3.agg(["all", "size"])
            k = k[k["size"] == 2]["all"]
            t[f"keep_{pair}"] = [bool(k.get((s, c, i), False)) if w in (a, b) else False
                                 for s, c, i, w in zip(t.side, t.cue, t.trial_in_code, t.window)]
        t["keep_segment"] = t.window.isin(["seg_rest", "seg_act"]) & t.pass_A2A3
        for (side, win), g in t.groupby(["side", "window"]):
            m = g.index.values
            fl, f150 = z["flat"][m], z["fails"][0][m]
            r = dict(participant=sub, side=side, window=win, n=len(m), removed_flat=int(fl.sum()),
                     removed_ptp150=int((~fl & f150).sum()), pass_A2A3=int(ok[m].sum()))
            for j, th in enumerate(RC.THRESH_SENS, 1):
                r[f"pass_at_{th}uV"] = int((~fl & ~z["fails"][j][m]).sum())
            if win in ("rest_p", "act_p"):
                r["trials_kept_primary_pair"] = int(g.keep_primary.sum())
            surv.append(r)
        prim = t[t.keep_primary & (t.window == "rest_p")].groupby("side").size()
        bads = list(z["bads"])
        trig = dict(x.split(":", 1) for x in z["bad_trigger"])
        rows.append(dict(participant=sub, n_windows=len(t), n_bad_channels=len(bads), bad_channels=" ".join(bads),
                         FP1_bad=trig.get("FP1", ""), FPZ_bad=trig.get("FPZ", ""), FP2_bad=trig.get("FP2", ""),
                         n_ocular_ics=len(z["ics"]), n_gaps=int(z["n_gaps"]), gap_min=round(float(z["gap_s"]) / 60, 1),
                         kept_primary_left=int(prim.get("Left", 0)), kept_primary_right=int(prim.get("Right", 0)),
                         seg_rest_kept=int((t.keep_segment & (t.window == "seg_rest")).sum()),
                         seg_act_kept=int((t.keep_segment & (t.window == "seg_act")).sum()),
                         live_eog=sub in LIVE_EOG, minutes=round(float(z["seconds"]) / 60, 1)))
        meta.append(t)
        for k in keys:
            A[k].append(z[k])
        A["fail150"].append(z["fails"][0])
    names = list(z["names"])
    L, SV = pd.DataFrame(rows), pd.DataFrame(surv)
    L["included"] = (L.n_bad_channels <= MAX_BAD) & (L[["kept_primary_left", "kept_primary_right"]].min(axis=1) >= MIN_TRIALS)
    L["included_segment_control"] = L.included & (L[["seg_rest_kept", "seg_act_kept"]].min(axis=1) >= MIN_TRIALS)
    L.to_csv(HERE / "stepR2_cisir_log.csv", index=False)
    SV.to_csv(HERE / "stepR2_cisir_survival.csv", index=False)
    meta = pd.concat(meta, ignore_index=True)
    meta["included"] = meta.participant.map(dict(zip(L.participant, L.included)))
    np.savez_compressed(HERE / "stepR2_cisir_features.npz", **{k: np.concatenate(v) for k, v in A.items()},
                        names_full=np.array(names), names_head=np.array(names[:61]), feats_S=np.array(RC.FEATS),
                        eog_names=np.array(["F7-F8", "FP2"]),
                        **{f"meta_{c}": meta[c].astype(str).values if meta[c].dtype == object else meta[c].values
                           for c in meta.columns})
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(L.to_string(index=False))
    for c in ["FP1_bad", "FPZ_bad", "FP2_bad"]:
        print(c, "interpolated in", int((L[c] != "").sum()), "participants; trigger counts:",
              L[L[c] != ""][c].value_counts().to_dict())
    print(SV.groupby("window")[["n", "removed_flat", "removed_ptp150", "pass_A2A3", "pass_at_100uV",
                                "pass_at_200uV"]].sum().to_string())
