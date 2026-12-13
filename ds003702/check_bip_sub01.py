"""Check of the BIP1-24 slots in sub-01 (the only file that has them; descriptive).
Same measures as check_eog_slot.py (raw CPz reference, 50 Hz notch, 1-15 Hz): raw SD, fraction of flat 1-s segments,
r with Fp2 and with F7-F8, median peak-to-peak in encoding vs maintenance windows. Also: whether the BIP signals
are identical to each other, and the largest |r| of each BIP with any of the 59 scalp sites.
Output: check_bip_sub01.csv
"""
import os
import numpy as np, pandas as pd, mne
import step4_features as s4

mne.set_log_level("ERROR")
H = os.path.dirname(os.path.abspath(__file__))
z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
cues = np.unique(meta[meta.participant == "sub-01"].cue_sample.values).astype(int)

raw = s4.open_raw("sub-01")
bips = [c for c in raw.ch_names if c.startswith("BIP")]; assert len(bips) == 24
raw.pick(bips + s4.SITES).load_data()
xr = raw.get_data() * 1e6
raw.notch_filter(50).filter(1, 15)
x = raw.get_data() * 1e6
ix = {c: i for i, c in enumerate(raw.ch_names)}
fp2, hv = x[ix["Fp2"]], x[ix["F7"]] - x[ix["F8"]]
scalp = x[[ix[c] for c in s4.SITES]]
sf = int(raw.info["sfreq"]); n = x.shape[1] // sf


def r(a, b):
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan


rows = []
for b in bips:
    v, vr = x[ix[b]], xr[ix[b]]
    seg = v[: n * sf].reshape(n, sf).std(1)
    rs = np.array([r(v, s) for s in scalp])
    j = int(np.nanargmax(np.abs(rs))) if np.isfinite(rs).any() else None
    rows.append(dict(slot=b, sd_raw_uv=vr.std(), min_raw_uv=vr.min(), max_raw_uv=vr.max(), n_unique_raw=len(np.unique(vr)),
                     sd_1_15hz_uv=v.std(), flat_segment_frac=float((seg < 0.1).mean()),
                     r_fp2=r(v, fp2), r_f7_f8=r(v, hv),
                     max_abs_r_scalp=np.abs(rs[j]) if j is not None else np.nan, max_r_site=s4.SITES[j] if j is not None else "",
                     ptp_enc_median=np.median([np.ptp(v[c + 1750:c + 2000]) for c in cues]),
                     ptp_maint_median=np.median([np.ptp(v[c + 2200:c + 2450]) for c in cues])))
R = pd.DataFrame(rows); R.to_csv(f"{H}/check_bip_sub01.csv", index=False)
pd.set_option("display.width", 250)
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
B = xr[[ix[b] for b in bips]]
print("all BIP slots identical to BIP1 (raw):", bool(np.all(B == B[0])))
print("recording length s:", x.shape[1] / sf, "| trials:", len(cues))
print("done")
