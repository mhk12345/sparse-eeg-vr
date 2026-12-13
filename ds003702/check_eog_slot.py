"""Check of the raw 'EOG' slot in ds003702 (descriptive; not part of the pipeline).
Question: is the header slot named 'EOG' (index 32) empty, or does it carry an ocular signal?
Per participant, whole recording, raw CPz reference, notch 50 Hz + band-pass 1-15 Hz:
  - flat: SD < 0.1 uV over the recording; fraction of 1-s segments with SD < 0.1 uV
  - Pearson r of EOG with Fp2 (vertical proxy), with F7-F8 (horizontal proxy), and Pz with Fp2 (non-ocular reference)
  - median peak-to-peak (1-15 Hz) of EOG in the encoding vs maintenance windows of all timing-valid trials
Raw files are read in place (header copies in cache/vhdr). Output: check_eog_slot.csv
"""
import os, sys
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]: os.environ[v] = "1"
import multiprocessing as mp
import numpy as np, pandas as pd, mne
import step4_features as s4

mne.set_log_level("ERROR")
H = os.path.dirname(os.path.abspath(__file__))
z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
SUBS = sorted(meta.participant.unique())


def run(sub):
    raw = s4.open_raw(sub)
    names = ["EOG", "Fp2", "F7", "F8", "Pz"]
    raw.pick(names).load_data()
    x = raw.get_data() * 1e6
    sd_raw = x[0].std()
    raw.notch_filter(50).filter(1, 15)
    x = raw.get_data() * 1e6
    eog, fp2, hv, pz = x[0], x[1], x[2] - x[3], x[4]
    sf = int(raw.info["sfreq"]); nseg = len(eog) // sf
    seg_sd = eog[: nseg * sf].reshape(nseg, sf).std(1)
    cues = np.unique(meta[meta.participant == sub].cue_sample.values).astype(int)
    ptp = lambda a, b: np.median([np.ptp(eog[c + a:c + b]) for c in cues if c + b <= len(eog)])
    r = lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    return dict(participant=sub, eog_sd_raw_uv=sd_raw, eog_sd_1_15hz_uv=eog.std(),
                eog_flat_whole=bool(sd_raw < 0.1), eog_flat_segment_frac=float((seg_sd < 0.1).mean()),
                r_eog_fp2=r(eog, fp2), r_eog_f7_f8=r(eog, hv), r_pz_fp2=r(pz, fp2),
                eog_ptp_encoding_median=ptp(1750, 2000), eog_ptp_maintenance_median=ptp(2200, 2450), n_trials=len(cues))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        R = pd.DataFrame(p.map(run, SUBS))
    R.to_csv(f"{H}/check_eog_slot.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    ok = R[~R.eog_flat_whole]
    print(f"\nflat whole recording: {int(R.eog_flat_whole.sum())}/{len(R)}")
    for c in ["eog_sd_1_15hz_uv", "r_eog_fp2", "r_eog_f7_f8", "r_pz_fp2", "eog_ptp_encoding_median", "eog_ptp_maintenance_median"]:
        print(f"non-flat (n={len(ok)}) {c}: median {ok[c].median():.3f}, range {ok[c].min():.3f} to {ok[c].max():.3f}")
    print("done")
