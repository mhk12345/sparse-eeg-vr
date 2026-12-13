"""Step 3 check (no classification): on 3 Social Memory participants,
(a) verify cue-locked windows against the raw BrainVision markers,
(b) count trials surviving the draft artifact rules.

Windows (s after cue onset, half-open): encoding [3.5, 4.0), maintenance [4.4, 4.9) (Step 3 change; was [4.1, 4.6)).
Pipeline per participant: 59 scalp sites -> add CPz (online ref) -> notch 50/100 Hz ->
band-pass 1-45 Hz (zero-phase FIR, continuous data) -> bad-channel detection ->
spherical-spline interpolation -> average reference -> [ICA ocular correction] -> window extraction -> rules.
Both pipelines (threshold only; ICA + threshold) are reported.
Outputs: step3_window_alignment.csv, step3_artifact_survival.csv, step3_bad_channels.csv,
         step3_ptp_by_region.csv
Usage: python step3_check_windows.py sub-01 sub-07 sub-37
"""
import os, re, sys
import numpy as np, pandas as pd, mne
from scipy.signal import welch

# Root of OpenNeuro ds003702 v1.0.2 (folders sub-01 ... sub-50). Set DS003702_ROOT or place it in ./data/ds003702.
RAW = os.environ.get("DS003702_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ds003702"))
HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, "audit/STAGE_1_DATASET_QUALIFICATION")
CACHE = os.path.join(HERE, "cache/vhdr"); os.makedirs(CACHE, exist_ok=True)
FS = 500
WIN = {"encoding": (3.5, 4.0), "maintenance": (4.4, 4.9)}
THRESH_UV = [100, 150, 200]          # peak-to-peak candidates; 150 is the proposed default
FLAT_SD_UV = 0.1
ICA_NCOMP = 30
EOG_R = 0.4                          # ocular IC: |r| >= 0.4 with an EOG proxy, or adaptive z > 3
BAD_Z, BAD_FRAC = 5.0, 0.30          # bad channel: robust z of log-variance > 5, or >30% windows over 150 uV
mne.set_log_level("ERROR")

chmap = pd.read_csv(f"{AUD}/EEG_CHANNEL_MAPPING.csv")
SITES = (chmap[(chmap.dataset_id == "SOCIAL_MEMORY_VR") & (chmap.signal_role == "EEG")]
         .drop_duplicates("native_label").native_label.tolist())
assert len(SITES) == 59
trials = pd.read_csv(f"{AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
CODES = {"avatar": ("s3021", "s3022", "s3023", "s3024"), "stick": ("s3041", "s3042", "s3043", "s3044")}


def open_raw(sub):
    """Read in place via corrected header copies in ./cache (raw files untouched)."""
    src = f"{RAW}/{sub}/eeg/{sub}_task-SocialMemoryCuing_eeg"
    vmrk = open(src + ".vmrk", encoding="latin-1").read()
    vmrk = re.sub(r"DataFile=.*", f"DataFile={src}.eeg", vmrk)
    open(f"{CACHE}/{sub}.vmrk", "w", encoding="latin-1").write(vmrk)
    vhdr = open(src + ".vhdr", encoding="latin-1").read()
    vhdr = re.sub(r"DataFile=.*", f"DataFile={src}.eeg", vhdr)
    vhdr = re.sub(r"MarkerFile=.*", f"MarkerFile={sub}.vmrk", vhdr)
    open(f"{CACHE}/{sub}.vhdr", "w", encoding="latin-1").write(vhdr)
    markers = [(m[0], int(m[1])) for m in re.findall(r"Stimulus,(s\d+),(\d+),", vmrk)]
    return mne.io.read_raw_brainvision(f"{CACHE}/{sub}.vhdr", preload=False), markers


REGIONS = {"frontopolar": ["Fp2", "AF7", "AF3", "AF4", "AF8"], "lateral frontal": ["F7", "F8", "FT7", "FT8"],
           "central": ["C3", "C1", "Cz", "C2", "C4", "CPz"], "parieto-occipital": ["P7", "P8", "PO7", "PO8", "PO3", "PO4", "POz", "O1", "O2", "Oz"]}
align_rows, surv_rows, bad_rows, region_rows = [], [], [], []
for sub in sys.argv[1:]:
    raw, markers = open_raw(sub)
    pos = {}
    for code, p in markers:
        pos.setdefault(code, set()).add(p - 1)            # vmrk is 1-based -> 0-based
    tt = trials[(trials.participant_id == sub) & (trials.phase == "main") & (trials.main_timing_valid == 1)].copy()
    tt["session"] = tt.cue
    for c in ["cue", "encoding", "maintenance", "location_probe"]:
        tt[c] = tt[f"{c}_sample_0based"].astype(int)

    # ---- (a) marker alignment ----
    ok = {k: 0 for k in ["cue", "encoding", "maintenance", "location_probe"]}
    for _, r in tt.iterrows():
        for k, code in zip(ok, CODES[r.session]):
            ok[k] += r[k] in pos.get(code, set())
    e0 = tt.cue + int(WIN["encoding"][0] * FS); e1 = tt.cue + int(WIN["encoding"][1] * FS)
    m0 = tt.cue + int(WIN["maintenance"][0] * FS); m1 = tt.cue + int(WIN["maintenance"][1] * FS)
    ms = lambda d: d / FS * 1000
    align_rows.append(dict(
        participant=sub, n_timing_valid=len(tt), n_audit_eligible=int(tt.eligible_location.sum()),
        **{f"marker_match_{k}": v for k, v in ok.items()},
        enc_start_minus_objects_on_ms_min=ms((e0 - tt.encoding).min()), enc_start_minus_objects_on_ms_max=ms((e0 - tt.encoding).max()),
        n_enc_window_starts_before_objects=int((e0 < tt.encoding).sum()),
        objects_off_minus_enc_end_ms_min=ms((tt.maintenance - e1).min()),
        maint_start_minus_objects_off_ms_min=ms((m0 - tt.maintenance).min()), maint_start_minus_objects_off_ms_max=ms((m0 - tt.maintenance).max()),
        probe_minus_maint_end_ms_min=ms((tt.location_probe - m1).min()),
        n_windows_outside_phase=int(((e1 > tt.maintenance) | (m0 < tt.maintenance) | (m1 > tt.location_probe)).sum())))

    # ---- (b) preprocessing ----
    raw.pick(SITES).load_data()
    mne.add_reference_channels(raw, "CPz", copy=False)
    raw.set_montage("standard_1005", match_case=False)
    task = (int(tt.cue.min()) - 5 * FS, int(tt.location_probe.max()) + 5 * FS)
    f, P = welch(raw.get_data(start=task[0], stop=task[1])[:59] * 1e6, FS, nperseg=2 * FS)
    Pm = np.log10(np.median(P, 0)); base = pd.Series(Pm).rolling(9, center=True, min_periods=1).median().values
    peaks = [(float(f[i]), round(10 * (Pm[i] - base[i]), 1)) for i in np.argsort(Pm - base)[::-1][:4]]
    raw.notch_filter([50, 100], picks="eeg")
    raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")

    def windows(data):
        enc = np.stack([data[:, a:b] for a, b in zip(e0, e1)])
        mai = np.stack([data[:, a:b] for a, b in zip(m0, m1)])
        return enc, mai

    # bad channels on a provisional average reference (CPz-referenced variance is low near CPz by
    # construction, so only HIGH variance, flat signal or frequent threshold excursions are flagged)
    D = raw.get_data() * 1e6; D = D - D.mean(0)
    X = D[:, task[0]:task[1]]
    lv = np.log(X[:59].var(1)); z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))))
    enc, mai = windows(D)
    frac = ((np.ptp(enc, 2) > 150).mean(0) + (np.ptp(mai, 2) > 150).mean(0))[:59] / 2
    bads = [SITES[i] for i in range(59) if z[i] > BAD_Z or frac[i] > BAD_FRAC or X[i].std() < FLAT_SD_UV]
    del D, X
    bad_rows += [dict(participant=sub, channel=SITES[i], logvar_z=round(z[i], 2), frac_windows_over_150uV=round(frac[i], 3),
                      flagged=SITES[i] in bads) for i in np.argsort(-np.abs(z))[:5]]
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    ch = SITES + ["CPz"]

    def evaluate(pipeline, data):
        enc, mai = windows(data)                                   # 60 channels incl. CPz
        # rules: trial removed if either window fails (keeps classes paired); window-level fails kept per class
        flat = (enc.std(2) < FLAT_SD_UV).any(1) | (mai.std(2) < FLAT_SD_UV).any(1) | ~np.isfinite(enc).all((1, 2)) | ~np.isfinite(mai).all((1, 2))
        pe, pm = np.ptp(enc, 2).max(1), np.ptp(mai, 2).max(1)
        for T in THRESH_UV:
            fe, fm = pe > T, pm > T
            keep = ~flat & ~fe & ~fm
            for cue in ["avatar", "stick"]:
                s = (tt.session == cue).values
                surv_rows.append(dict(participant=sub, pipeline=pipeline, threshold_uV=T, session=cue, n_trials=int(s.sum()),
                                      removed_flat=int((flat & s).sum()), fail_encoding_window=int((fe & s).sum()),
                                      fail_maintenance_window=int((fm & s).sum()), surviving_trials=int((keep & s).sum())))
        # where do encoding vs maintenance amplitudes differ? (diagnostic for the artifact policy)
        for reg, names in REGIONS.items():
            idx = [ch.index(n) for n in names]
            for cls, W in [("encoding", enc), ("maintenance", mai)]:
                q = np.ptp(W[:, idx], 2).max(1)
                region_rows.append(dict(participant=sub, pipeline=pipeline, region=reg, window=cls, median_max_ptp_uV=round(float(np.median(q)), 1),
                                        pct_windows_over_150uV=round(float((q > 150).mean() * 100), 1)))
        for cls, W in [("encoding", enc), ("maintenance", mai)]:
            h = np.ptp(W[:, ch.index("F7")] - W[:, ch.index("F8")], 1)       # horizontal-EOG proxy
            region_rows.append(dict(participant=sub, pipeline=pipeline, region="hEOG proxy F7-F8", window=cls,
                                    median_max_ptp_uV=round(float(np.median(h)), 1), pct_windows_over_150uV=round(float((h > 150).mean() * 100), 1)))
        return np.median(pe), np.median(pm)

    pe, pm = evaluate("threshold only", raw.get_data() * 1e6)

    # ICA ocular correction: label-free, fit per participant on the task period; ocular ICs = adaptive-z
    # correlation (MNE find_bads_eog, z>3) with hEOG proxy F7-F8 and vEOG proxy Fp2 (no EOG channels exist)
    ica = mne.preprocessing.ICA(n_components=ICA_NCOMP, method="fastica", random_state=0, max_iter=1000)
    ica.fit(raw, start=task[0] / FS, stop=task[1] / FS, decim=2)
    d = raw.get_data(picks=["F7", "F8", "Fp2"])
    eog = mne.io.RawArray(np.vstack([d[0] - d[1], d[2]]), mne.create_info(["HEOG", "VEOG"], FS, "eog"))
    tmp = raw.copy().add_channels([eog], force_update_info=True)
    eog_ics, scores = ica.find_bads_eog(tmp, ch_name=["HEOG", "VEOG"], threshold=3.0)
    scores = np.abs(np.atleast_2d(scores))                     # |r| of each IC with HEOG, VEOG
    eog_ics = sorted(set(int(i) for i in eog_ics) | set(np.where(scores.max(0) >= EOG_R)[0].tolist()))
    top_r = {nm: [(int(i), round(float(sc[i]), 2)) for i in np.argsort(-sc)[:3]] for nm, sc in zip(["HEOG", "VEOG"], scores)}
    del tmp
    ica.exclude = eog_ics
    ica.apply(raw)
    pe2, pm2 = evaluate("ICA + threshold", raw.get_data() * 1e6)
    print(f"{sub}: bads={bads} | top spectral peaks (Hz, dB over local median)={peaks} | "
          f"ocular ICs removed={eog_ics} top |r|={top_r} | median max-ptp enc/maint uV: before ICA {pe:.1f}/{pm:.1f}, after {pe2:.1f}/{pm2:.1f}")

A = pd.DataFrame(align_rows); S = pd.DataFrame(surv_rows); B = pd.DataFrame(bad_rows); R = pd.DataFrame(region_rows)
A.to_csv(f"{HERE}/step3_window_alignment.csv", index=False)
S.to_csv(f"{HERE}/step3_artifact_survival.csv", index=False)
B.to_csv(f"{HERE}/step3_bad_channels.csv", index=False)
R.to_csv(f"{HERE}/step3_ptp_by_region.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(A.T.to_string()); print(S.to_string(index=False)); print(B.to_string(index=False))
print(R.pivot_table(index=["participant", "pipeline", "region"], columns="window", values=["median_max_ptp_uV", "pct_windows_over_150uV"]).to_string())
