"""Step 4: preprocessing + features for all 47 Social Memory participants.

No labels are used anywhere in this script except to name the window rows (encoding/maintenance).
Per participant:
  59 scalp sites + CPz (zero, online reference) -> notch 50/100 Hz -> band-pass 1-45 Hz (zero-phase FIR)
  -> bad channels on provisional average reference (robust z log-var > 5 high side, SD < 0.1 uV,
     or > 30% windows > 150 uV) -> spherical-spline interpolation -> average reference (60 ch)
  -> gaps > 5 s between a trial's last event and the next cue are annotated BAD_gap
  -> FastICA (30 comps, seed 0, task period minus BAD_gap, decim 2); ocular ICs: |r| >= 0.4 with hEOG proxy (F7-F8)
     or vEOG proxy (Fp2), or MNE adaptive z > 3 -> remove
  -> windows (s after cue onset, half-open): encoding [3.5, 4.0), maintenance [4.4, 4.9)
  -> rules: A2 flat (SD < 0.1 uV) / non-finite, A3 peak-to-peak > 150 uV on any channel in either
     window; both windows of a trial are dropped together
  -> features per window and channel: multitaper PSD (bandwidth 4 Hz), log10 band power
     delta [1,4) theta [4,8) alpha [8,13) beta [13,30) gamma [30,45) Hz, log ratios theta/alpha,
     theta/beta, alpha/beta, aperiodic slope (log-log fit 2-40 Hz excluding 7-14 Hz)
  -> the same 9 features for the EOG proxies (F7-F8, Fp2) before and after ICA (baseline 5)
  -> stored alternative: the same features with multitaper bandwidth 8 Hz (X_bw8, X_eog_bw8)
  -> empirical spatial covariance of each window (Riemannian baseline), stored in ./cache
Features are stored unstandardised; within-participant z-scoring (N1) happens at analysis time.
Participant inclusion: B1 (<= 12 bad channels) and P1 (>= 20 surviving trials in each session).

Outputs: step4_features.npz, step4_preprocessing_log.csv, cache/step4_cov.npy (+ cache/step4/sub-XX.npz)
Usage:   python step4_features.py [n_workers]
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = str(max(1, (os.cpu_count() or 4) // N_WORKERS))
import re, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, mne
from mne.time_frequency import psd_array_multitaper

# Root of OpenNeuro ds003702 v1.0.2 (folders sub-01 ... sub-50). Set DS003702_ROOT or place it in ./data/ds003702.
RAW = os.environ.get("DS003702_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ds003702"))
HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, "audit/STAGE_1_DATASET_QUALIFICATION")
CACHE = os.path.join(HERE, "cache")
FS = 500
WIN = {"encoding": (3.5, 4.0), "maintenance": (4.4, 4.9)}
THRESH_UV, THRESH_SENS = 150, [100, 200]
FLAT_SD_UV = 0.1
BAD_Z, BAD_FRAC, MAX_BAD = 5.0, 0.30, 12
ICA_NCOMP, EOG_R = 30, 0.4
MIN_TRIALS_PER_SESSION = 20
GAP_S = 5.0                 # inter-trial gaps longer than this are marked BAD_gap before ICA
END_COLS = ["cue_sample_0based", "location_probe_sample_0based", "location_response_sample_0based",
            "status_probe_sample_0based", "status_response_sample_0based"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
FEATS = list(BANDS) + ["theta/alpha", "theta/beta", "alpha/beta", "slope"]
MT_BANDWIDTH = 4.0          # with 250 samples this yields a single DPSS taper
MT_BANDWIDTH_ALT = 8.0      # stored alternative (3 low-bias tapers), pending decision
mne.set_log_level("ERROR")

chmap = pd.read_csv(f"{AUD}/EEG_CHANNEL_MAPPING.csv")
SITES = (chmap[(chmap.dataset_id == "SOCIAL_MEMORY_VR") & (chmap.signal_role == "EEG")]
         .drop_duplicates("native_label").native_label.tolist())
CH = SITES + ["CPz"]
assert len(SITES) == 59


def open_raw(sub):
    """Read in place via corrected header copies in ./cache/vhdr (raw files untouched)."""
    d = f"{CACHE}/vhdr"; os.makedirs(d, exist_ok=True)
    src = f"{RAW}/{sub}/eeg/{sub}_task-SocialMemoryCuing_eeg"
    vmrk = re.sub(r"DataFile=.*", f"DataFile={src}.eeg", open(src + ".vmrk", encoding="latin-1").read())
    open(f"{d}/{sub}.vmrk", "w", encoding="latin-1").write(vmrk)
    vhdr = open(src + ".vhdr", encoding="latin-1").read()
    vhdr = re.sub(r"MarkerFile=.*", f"MarkerFile={sub}.vmrk", re.sub(r"DataFile=.*", f"DataFile={src}.eeg", vhdr))
    open(f"{d}/{sub}.vhdr", "w", encoding="latin-1").write(vhdr)
    return mne.io.read_raw_brainvision(f"{d}/{sub}.vhdr", preload=False)


def spectral_features(x, bandwidth=None):
    """x: (n_win, n_sig, n_samp) in uV -> (n_win, n_sig, 9) features (order = FEATS)."""
    psd, f = psd_array_multitaper(x, FS, fmin=0, fmax=50, bandwidth=bandwidth or MT_BANDWIDTH, adaptive=False,
                                  normalization="full", verbose=False)
    df = f[1] - f[0]
    bp = np.stack([np.log10(psd[..., (f >= lo) & (f < hi)].sum(-1) * df) for lo, hi in BANDS.values()], -1)
    th, al, be = bp[..., 1], bp[..., 2], bp[..., 3]
    m = (f >= 2) & (f <= 40) & ((f < 7) | (f > 14))
    lf, lp = np.log10(f[m]), np.log10(psd[..., m])
    slope = ((lp - lp.mean(-1, keepdims=True)) * (lf - lf.mean())).sum(-1) / ((lf - lf.mean()) ** 2).sum()
    return np.concatenate([bp, np.stack([th - al, th - be, al - be, slope], -1)], -1).astype(np.float32)


def eog_proxies(data):
    return np.stack([data[CH.index("F7")] - data[CH.index("F8")], data[CH.index("Fp2")]])


def process(sub):
    os.makedirs(f"{CACHE}/step4", exist_ok=True)
    out = f"{CACHE}/step4/{sub}.npz"
    if os.path.exists(out):
        return sub, "cached"
    t0 = time.time()
    tr = pd.read_csv(f"{AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    tt = tr[(tr.participant_id == sub) & (tr.phase == "main") & (tr.main_timing_valid == 1)]
    cue = tt.cue_sample_0based.astype(int).values
    starts = {k: cue + int(a * FS) for k, (a, b) in WIN.items()}
    n = int((WIN["encoding"][1] - WIN["encoding"][0]) * FS)

    raw = open_raw(sub)
    assert raw.info["sfreq"] == FS
    assert starts["encoding"].min() >= 0 and starts["maintenance"].max() + n <= raw.n_times
    raw.pick(SITES).load_data()
    mne.add_reference_channels(raw, "CPz", copy=False)
    raw.set_montage("standard_1005", match_case=False)
    raw.notch_filter([50, 100], picks="eeg")
    raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")
    task = (int(cue.min()) - 5 * FS, int(tt.location_probe_sample_0based.max()) + 5 * FS)

    def windows(data):   # -> (n_trials, 2, n_ch, n) ; index 0 = encoding, 1 = maintenance
        return np.stack([np.stack([data[:, s:s + n] for s in starts[k]]) for k in WIN], 1)

    # bad channels (provisional average reference; high variance only)
    D = raw.get_data() * 1e6; D -= D.mean(0)
    X = D[:59, task[0]:task[1]]
    lv = np.log(X.var(1)); z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))))
    W = windows(D[:59])
    frac = (np.ptp(W, -1) > 150).mean((0, 1))
    bads = [SITES[i] for i in range(59) if z[i] > BAD_Z or frac[i] > BAD_FRAC or X[i].std() < FLAT_SD_UV]
    del D, X, W
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    eog_pre = windows(eog_proxies(raw.get_data() * 1e6))

    # inter-trial gaps > 5 s (session break, rest breaks) -> BAD_gap, so ICA sees task periods only
    srt = tt.sort_values("cue_sample_0based")
    ends = srt[END_COLS].max(axis=1).values.astype(int)
    cues = srt.cue_sample_0based.values.astype(int)
    g = cues[1:] - ends[:-1]; sel = g > GAP_S * FS
    raw.set_annotations(raw.annotations + mne.Annotations(ends[:-1][sel] / FS + raw.first_time, g[sel] / FS, "BAD_gap",
                                                          orig_time=raw.annotations.orig_time))
    n_gaps, gap_s = int(sel.sum()), float(g[sel].sum() / FS)

    # ICA ocular correction (label-free); fit and EOG matching on the task period minus BAD_gap
    ica = mne.preprocessing.ICA(n_components=ICA_NCOMP, method="fastica", random_state=0, max_iter=1000)
    ica.fit(raw, start=task[0] / FS, stop=task[1] / FS, decim=2, reject_by_annotation=True)
    d = raw.get_data(picks=["F7", "F8", "Fp2"])
    eog = mne.io.RawArray(np.vstack([d[0] - d[1], d[2]]), mne.create_info(["HEOG", "VEOG"], FS, "eog"))
    tmp = raw.copy().add_channels([eog], force_update_info=True)
    ics, scores = ica.find_bads_eog(tmp, ch_name=["HEOG", "VEOG"], threshold=3.0,
                                   start=task[0] / FS, stop=task[1] / FS, reject_by_annotation=True)
    del tmp, d
    ics = sorted(set(int(i) for i in ics) | set(np.where(np.abs(np.atleast_2d(scores)).max(0) >= EOG_R)[0].tolist()))
    ica.exclude = ics
    ica.apply(raw)
    data = raw.get_data() * 1e6
    del raw
    W = windows(data)                                  # (n_trials, 2, 60, n)
    eog_post = windows(eog_proxies(data))
    del data

    # rules
    flat = ~np.isfinite(W).all((1, 2, 3)) | (W.std(-1) < FLAT_SD_UV).any((1, 2))
    ptp = np.ptp(W, -1).max(-1)                        # (n_trials, 2)
    fails = {T: ptp > T for T in [THRESH_UV] + THRESH_SENS}
    keep = ~flat & ~fails[THRESH_UV].any(1)

    nt = len(tt)
    feats = spectral_features(W.reshape(nt * 2, 60, n)).reshape(nt * 2, -1)
    eogf = np.concatenate([spectral_features(e.reshape(nt * 2, 2, n)).reshape(nt * 2, -1) for e in (eog_pre, eog_post)], 1)
    feats8 = spectral_features(W.reshape(nt * 2, 60, n), MT_BANDWIDTH_ALT).reshape(nt * 2, -1)
    eogf8 = np.concatenate([spectral_features(e.reshape(nt * 2, 2, n), MT_BANDWIDTH_ALT).reshape(nt * 2, -1) for e in (eog_pre, eog_post)], 1)
    Wc = W.reshape(nt * 2, 60, n); Wc = Wc - Wc.mean(-1, keepdims=True)
    cov = (Wc @ Wc.transpose(0, 2, 1) / n).astype(np.float32)
    np.savez(out, feats=feats, eogf=eogf, feats8=feats8, eogf8=eogf8, cov=cov, keep=np.repeat(keep, 2), flat=flat,
             fail=np.stack([fails[T] for T in [THRESH_UV] + THRESH_SENS]), manifest_index=tt.index.values,
             bads=np.array(bads, dtype=str), ics=np.array(ics), n_gaps=n_gaps, gap_s=gap_s, seconds=time.time() - t0)
    return sub, f"{time.time() - t0:.0f} s, gaps>5s={n_gaps} ({gap_s / 60:.1f} min), bads={bads}, ocular ICs={len(ics)}, kept {keep.sum()}/{nt}"


if __name__ == "__main__":
    os.makedirs(f"{CACHE}/step4", exist_ok=True)
    tr = pd.read_csv(f"{AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    subs = sorted(tr[(tr.phase == "main") & (tr.main_timing_valid == 1)].participant_id.unique())
    assert len(subs) == 47
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for sub, msg in ex.map(process, subs):
            print(f"[{time.time() - t0:6.0f} s] {sub}: {msg}", flush=True)

    # ---- combine ----
    meta, F, E, F8, E8, C, log = [], [], [], [], [], [], []
    for sub in subs:
        z = np.load(f"{CACHE}/step4/{sub}.npz")
        tt = tr.loc[z["manifest_index"]]
        nt, bads, keep = len(tt), list(z["bads"]), z["keep"][::2]
        fail, flat = z["fail"], z["flat"]
        for sess in ["avatar", "stick"]:
            s = (tt.cue == sess).values
            row = dict(participant=sub, session=sess, n_trials=int(s.sum()), removed_flat=int((flat & s).sum()),
                       fail_encoding_window=int((fail[0, :, 0] & s).sum()), fail_maintenance_window=int((fail[0, :, 1] & s).sum()),
                       surviving_trials=int((keep & s).sum()))
            for j, T in enumerate(THRESH_SENS, 1):
                row[f"surviving_at_{T}uV"] = int((~flat & ~fail[j].any(1) & s).sum())
            row.update(n_bad_channels=len(bads), bad_channels=" ".join(bads), n_ocular_ics=len(z["ics"]), n_gaps_marked=int(z["n_gaps"]), gap_minutes=round(float(z["gap_s"]) / 60, 1),
                       minutes=round(float(z["seconds"]) / 60, 1))
            log.append(row)
        m = pd.DataFrame({"participant": sub, "manifest_index": np.repeat(tt.index.values, 2),
                          "session": np.repeat(tt.cue.values, 2), "trial_num": np.repeat(tt.trial_num.values, 2),
                          "cue_sample": np.repeat(tt.cue_sample_0based.astype(int).values, 2),
                          "item_side": np.repeat(tt.item_side.values, 2),
                          "window": np.tile(list(WIN), nt), "keep": z["keep"]})
        meta.append(m); F.append(z["feats"]); E.append(z["eogf"]); F8.append(z["feats8"]); E8.append(z["eogf8"]); C.append(z["cov"])
    log = pd.DataFrame(log)
    inc = log.groupby("participant").apply(lambda g: bool(g.n_bad_channels.iloc[0] <= MAX_BAD and (g.surviving_trials >= MIN_TRIALS_PER_SESSION).all()))
    log["included"] = log.participant.map(inc)
    log.to_csv(f"{HERE}/step4_preprocessing_log.csv", index=False)
    meta = pd.concat(meta, ignore_index=True)
    meta["included"] = meta.participant.map(inc)
    names = [f"{c}|{f}" for c in CH for f in FEATS]
    eog_names = [f"{v}|{p}|{f}" for v in ["preICA", "postICA"] for p in ["F7-F8", "Fp2"] for f in FEATS]
    np.savez_compressed(f"{HERE}/step4_features.npz", X=np.concatenate(F), X_eog=np.concatenate(E),
                        X_bw8=np.concatenate(F8), X_eog_bw8=np.concatenate(E8),
                        feature_names=np.array(names), eog_feature_names=np.array(eog_names),
                        **{f"meta_{k}": meta[k].values for k in meta.columns})
    np.save(f"{CACHE}/step4_cov.npy", np.concatenate(C))
    print(f"windows: {len(meta)}  features: {len(names)}  EOG features: {len(eog_names)}  "
          f"included participants: {int(inc.sum())}/47  kept trials (included): {int(meta[meta.included].keep.sum() // 2)}")
