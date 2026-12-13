"""Step R2, ds003846 (ANALYSIS_PLAN.md §12A R2): two preprocessing pipelines and features. No labels used except to
name rows. Raw BIDS files are read in place (BrainVision), never modified.

Trials: Visual + Vibro files (sub-03's two Vibro files = one block); first box:touched marker per trial_nr; window
[0, 250) samples from the touch, 0-based sample = round(onset * sfreq) (events.tsv `sample` is 1-based).

Full-montage pipeline, per participant:
  per file: sfreq set to the nominal 500 Hz; 63 EEG + Fp2 (64 scalp) + FCz zero channel -> notch 50/100 Hz -> 1-45 Hz FIR; files concatenated
  -> bad channels on provisional average reference (robust z log-var > 5, SD < 0.1 uV, > 30 % windows > 150 uV),
     task period only -> spherical-spline interpolation -> average reference (65 ch)
  -> BAD_gap: file start .. first spawn - 5 s, last touch + 5 s .. file end, and every
     touch -> next spawn gap > 5 s -> FastICA 30 (seed 0, decim 2) minus BAD_*; ocular ICs |r| >= 0.4 with F7-F8 or Fp2
     or find_bads_eog z > 3 -> A2 flat/non-finite, A3 ptp > 150 uV on any of 65 channels.
Eye proxies (§12E.2): F7-F8 and Fp2 (Fp1 for sub-12, sub-14) after interpolation, at average reference, before ICA
  (as ds003702); used for ICA matching and the pre-ICA proxy features. Dead channels sub-12 Fp2, sub-14 Fp2, sub-15 Fp1
  are marked bad (one-off, R0b). Post-ICA proxies: full montage after ICA.
Headset-constrained pipeline: same filtered data before bad-channel handling, FCz reference as recorded, 64 channels;
  A2/A3 stored per channel so they can be applied per subset later.
Features: set S (9 spectral, multitaper bw 4 Hz) and set T (5 x 50-sample mean amplitude) for both pipelines;
  proxies F7-F8 and Fp2 (S and T) pre-ICA (full montage after average reference) and post-ICA.
Outputs: cache/stepR2_ds003846/sub-XX.npz, stepR2_ds003846_features.npz, stepR2_ds003846_log.csv,
         stepR2_ds003846_survival.csv
Usage: python stepR2_preproc_ds003846.py [n_workers]   (progress: stepR2_ds003846_run.log)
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

mne.set_log_level("ERROR")
# Root of OpenNeuro ds003846 v2.0.2 (folders sub-02 ...). Set DS003846_ROOT or place it in ./data/ds003846.
ROOT = Path(os.environ.get("DS003846_ROOT", Path(__file__).resolve().parent / "data" / "ds003846"))
HERE = Path(__file__).resolve().parent
OUT = HERE / "cache" / "stepR2_ds003846"
N = 250
FS_NOM = 500.0
MAX_BAD = 13
# One-off decision from R0b: dead channels (max |r| with AF neighbours < 0.3 in both files,
# check_R2_dead_fp.csv) are marked bad; the vertical proxy uses the recorded Fp1 where Fp2 is dead.
FORCED_BAD = {"sub-12": ["Fp2"], "sub-14": ["Fp2"], "sub-15": ["Fp1"]}
VEOG_FP1 = {"sub-12", "sub-14"}
MIN_MISMATCH = 20
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def parse(v):
    return dict(p.split(":", 1) for p in str(v).split(";") if ":" in p)


def trials_of(ev, sf):
    to = ev[ev["type"] == "box:touched"].copy()
    sp = ev[ev["type"] == "box:spawned"].copy()
    to["d"] = to["value"].map(parse)
    sp["d"] = sp["value"].map(parse)
    to["trial_nr"] = to.d.map(lambda d: int(d["trial_nr"]))
    sp["trial_nr"] = sp.d.map(lambda d: int(d["trial_nr"]))
    first = to.sort_values("onset").groupby("trial_nr").first()
    spawn = sp.sort_values("onset").groupby("trial_nr").first()
    bs = ev[ev["type"] == "block:start"].sort_values("onset")
    t = pd.DataFrame({
        "trial_nr": first.index.values,
        "touch": np.round(first.onset.values * sf).astype(int),
        "spawn": np.round(spawn.reindex(first.index).onset.values * sf),
        "cls": first.d.map(lambda d: d["normal_or_conflict"]).values,
        "condition": first.d.map(lambda d: d["condition"]).values,
        "cube": first.d.map(lambda d: d.get("cube", "").split(" ")[0]).values,
        "rt": first.d.map(lambda d: float(d.get("reaction_time", "nan"))).values,
        "block_nr": [parse(bs[bs.onset <= o].value.iloc[-1]).get("currentBlockNr") if (bs.onset <= o).any() else None
                     for o in first.onset.values]})
    return t.sort_values("touch").reset_index(drop=True)


def files_of(sub):
    fs = []
    for ses in ["Visual", "Vibro", "Vibroerste100", "Vibro101bis300"]:
        p = ROOT / sub / f"ses-{ses}" / "eeg" / f"{sub}_ses-{ses}_task-PredictionError_eeg.vhdr"
        if p.exists():
            fs.append((ses, p))
    return fs


def process(sub):
    out = OUT / f"{sub}.npz"
    if out.exists():
        return sub, "cached"
    t0 = time.time()
    raws, T, offset, task_spans, gaps = [], [], 0, [], []
    for ses, p in files_of(sub):
        raw = mne.io.read_raw_brainvision(p, preload=True)
        sf = raw.info["sfreq"]
        ev = pd.read_csv(str(p).replace("_eeg.vhdr", "_events.tsv"), sep="\t")
        t = trials_of(ev, sf)
        assert t.touch.max() + N <= raw.n_times
        with raw.info._unlock():          # nominal 500 Hz (header 499.9925-499.9938 Hz, rel. diff <= 1.5e-5) so files
            raw.info["sfreq"] = FS_NOM    # can be concatenated; trial samples were computed with the header rate above
        sf = FS_NOM
        mne.add_reference_channels(raw, "FCz", copy=False)
        raw.notch_filter([50, 100], picks="eeg")
        raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")
        n = raw.n_times
        sp = t.spawn.dropna().astype(int).values
        first, last = int(sp.min()) - int(5 * sf), int(t.touch.max()) + int(5 * sf)
        task_spans.append((offset + max(first, 0), offset + min(last, n)))
        if first > 0:
            gaps.append((offset, first))
        if last < n:
            gaps.append((offset + last, n - last))
        nxt = np.searchsorted(np.sort(sp), t.touch.values, side="right")
        sps = np.sort(sp)
        for touch, k in zip(t.touch.values, nxt):
            if k < len(sps) and sps[k] - touch > RC.GAP_S * sf:
                gaps.append((offset + touch, sps[k] - touch))
        t["sample"] = t.touch + offset
        t["file"] = ses
        t["condition"] = "vibro" if ses.startswith("Vibro") else "visual"
        T.append(t)
        offset += n
        raws.append(raw)
    raw = mne.concatenate_raws(raws) if len(raws) > 1 else raws[0]
    del raws
    sf = raw.info["sfreq"]
    T = pd.concat(T, ignore_index=True)
    names = raw.ch_names                         # 64 scalp + FCz (last)
    assert names[-1] == "FCz" and len(names) == 65
    raw.set_montage("standard_1005", match_case=False)
    starts = T["sample"].values
    task = np.zeros(raw.n_times, bool)
    for a, b in task_spans:
        task[a:b] = True

    data = raw.get_data() * 1e6
    vch = "Fp1" if sub in VEOG_FP1 else "Fp2"
    # --- headset-constrained: FCz reference as recorded, 64 channels (FCz not a channel)
    Wh = RC.cut(data[:64], starts, N)
    flat_h, _, flatch_h, ptpch_h = RC.window_rules(Wh)
    S_h = RC.spectral_features(Wh, sf)
    T_h = RC.time_features(Wh)
    del Wh
    # --- full montage: bad channels on provisional average reference
    D = data - data.mean(0)
    Wp = np.ptp(RC.cut(D[:64], starts, N), -1)
    bads, det = RC.bad_channels(D[:64], names[:64], task, Wp)
    forced = FORCED_BAD.get(sub, [])
    bads = [c for c in names[:64] if c in set(bads) | set(forced)]
    trig = {c: RC.bad_trigger(det, names.index(c), c in forced) for c in bads}
    del D, Wp, data
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    # --- eye proxies as ds003702 (§12E.2): after interpolation, average reference, before ICA; ICA matching + pre-ICA
    d = raw.get_data(picks=["F7", "F8", vch]) * 1e6
    heog, veog = d[0] - d[1], d[2]
    eog_pre = RC.cut(np.vstack([heog, veog]), starts, N)
    del d
    ann = mne.Annotations([raw.first_time + a / sf for a, _ in gaps], [g / sf for _, g in gaps], "BAD_gap",
                          orig_time=raw.annotations.orig_time)
    raw.set_annotations(raw.annotations + ann)
    ics = RC.ica_ocular(raw, heog, veog, sf)
    del heog, veog
    data = raw.get_data() * 1e6
    del raw
    W = RC.cut(data, starts, N)                  # (nt, 65, 250)
    eog_post = RC.cut(np.vstack([data[names.index("F7")] - data[names.index("F8")], data[names.index(vch)]]),
                      starts, N)
    del data
    flat, ptp, _, _ = RC.window_rules(W)
    fails = np.stack([ptp > th for th in [RC.THRESH_UV] + RC.THRESH_SENS])
    keep = ~flat & ~fails[0]
    S_f = RC.spectral_features(W, sf)
    T_f = RC.time_features(W)
    del W
    E = {f"eog_{k}_{v}": f(x, sf) if k == "S" else f(x)
         for v, x in [("pre", eog_pre), ("post", eog_post)]
         for k, f in [("S", RC.spectral_features), ("T", lambda x, _=None: RC.time_features(x))]}
    np.savez(out, S_full=S_f, T_full=T_f, S_head=S_h, T_head=T_h, flatch_head=flatch_h, ptpch_head=ptpch_h,
             flat_head=flat_h, keep=keep, flat=flat, fails=fails, **E,
             trials=T.to_records(index=False), names=np.array(names), bads=np.array(bads, dtype=str),
             ics=np.array(ics), veog_channel=vch, bad_trigger=np.array([f"{c}:{t}" for c, t in trig.items()], dtype=str),
             det_z=det["z"], det_frac=det["frac"], det_sd=det["sd"], n_gaps=len(gaps), gap_s=sum(g for _, g in gaps) / sf, sfreq=sf,
             seconds=time.time() - t0)
    return sub, (f"{time.time() - t0:.0f} s, {len(T)} trials, bads={bads}, ocular ICs={len(ics)}, "
                 f"kept {int(keep.sum())}/{len(T)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    subs = sorted(p.name for p in ROOT.glob("sub-*") if p.is_dir())
    log(f"{len(subs)} participants, {N_WORKERS} workers")
    with mp.get_context("fork").Pool(N_WORKERS, maxtasksperchild=1) as pool:
        for i, (sub, msg) in enumerate(pool.imap_unordered(process, subs)):
            log(f"{i + 1}/{len(subs)} {sub}: {msg}")

    # ---- combine
    rows, surv, meta = [], [], []
    keys = ["S_full", "T_full", "S_head", "T_head", "flatch_head", "ptpch_head", "flat_head", "keep",
            "eog_S_pre", "eog_T_pre", "eog_S_post", "eog_T_post"]
    A = {k: [] for k in keys}
    for sub in subs:
        z = np.load(OUT / f"{sub}.npz", allow_pickle=True)
        t = pd.DataFrame(z["trials"])
        t.insert(0, "participant", sub)
        bads = list(z["bads"])
        fails, flat, keep = z["fails"], z["flat"], z["keep"]
        for (cond, cls), g in t.groupby(["condition", "cls"]):
            m = g.index.values
            r = dict(participant=sub, condition=cond, cls=cls, n_trials=len(m), removed_flat=int(flat[m].sum()),
                     removed_ptp150=int((~flat[m] & fails[0, m]).sum()), kept=int(keep[m].sum()))
            for j, th in enumerate(RC.THRESH_SENS, 1):
                r[f"kept_at_{th}uV"] = int((~flat[m] & ~fails[j, m]).sum())
            surv.append(r)
        trig = dict(x.split(":", 1) for x in z["bad_trigger"])
        rows.append(dict(participant=sub, n_trials=len(t), n_bad_channels=len(bads), bad_channels=" ".join(bads),
                         veog_channel=str(z["veog_channel"]), Fp1_bad=trig.get("Fp1", ""), Fp2_bad=trig.get("Fp2", ""),
                         n_ocular_ics=len(z["ics"]), n_gaps=int(z["n_gaps"]), gap_min=round(float(z["gap_s"]) / 60, 1),
                         minutes=round(float(z["seconds"]) / 60, 1)))
        meta.append(t)
        for k in keys:
            A[k].append(z[k])
    names = list(z["names"])
    L, SV = pd.DataFrame(rows), pd.DataFrame(surv)
    mis = SV[SV.cls == "conflict"].groupby("participant").kept.min()
    L["min_mismatch_kept_per_condition"] = L.participant.map(mis)
    L["included"] = (L.n_bad_channels <= MAX_BAD) & (L.min_mismatch_kept_per_condition >= MIN_MISMATCH)
    L.to_csv(HERE / "stepR2_ds003846_log.csv", index=False)
    SV.to_csv(HERE / "stepR2_ds003846_survival.csv", index=False)
    meta = pd.concat(meta, ignore_index=True)
    meta["included"] = meta.participant.map(dict(zip(L.participant, L.included)))
    np.savez_compressed(HERE / "stepR2_ds003846_features.npz",
                        **{k: np.concatenate(v) for k, v in A.items()},
                        names_full=np.array(names), names_head=np.array(names[:64]),
                        feats_S=np.array(RC.FEATS), feats_T=np.array([f"bin{i}" for i in range(5)]),
                        eog_names=np.array(["F7-F8", "Fp2"]),
                        **{f"meta_{c}": meta[c].astype(str).values if meta[c].dtype == object else meta[c].values
                           for c in meta.columns})
    log(f"included {int(L.included.sum())}/{len(L)}; kept trials (included) "
        f"{int(meta[meta.included].pipe(lambda m: np.concatenate(A['keep'])[m.index]).sum())}")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(L.to_string(index=False))
    for c in ["Fp1_bad", "Fp2_bad"]:
        print(c, "interpolated in", int((L[c] != "").sum()), "participants; trigger counts:",
              L[L[c] != ""][c].value_counts().to_dict())
    print(SV.groupby(["condition", "cls"])[["n_trials", "removed_flat", "removed_ptp150", "kept", "kept_at_100uV",
                                            "kept_at_200uV"]].sum().to_string())
