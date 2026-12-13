"""Shared preprocessing / feature code for the replication (ANALYSIS_PLAN.md §12, step R2).
Same algorithms as step4_features.py (§4-6), generalised to any sampling rate and window length."""
import numpy as np
import mne
from mne.time_frequency import psd_array_multitaper

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
FEATS = list(BANDS) + ["theta/alpha", "theta/beta", "alpha/beta", "slope"]
MT_BANDWIDTH = 4.0
THRESH_UV, THRESH_SENS = 150, [100, 200]
FLAT_SD_UV = 0.1
BAD_Z, BAD_FRAC = 5.0, 0.30
ICA_NCOMP, EOG_R = 30, 0.4
GAP_S = 5.0


def spectral_features(x, fs, bandwidth=MT_BANDWIDTH):
    """x: (n_win, n_sig, n_samp) in uV -> (n_win, n_sig, 9), order FEATS (as step4_features.spectral_features)."""
    psd, f = psd_array_multitaper(x, fs, fmin=0, fmax=50, bandwidth=bandwidth, adaptive=False,
                                  normalization="full", verbose=False)
    df = f[1] - f[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = np.stack([np.log10(psd[..., (f >= lo) & (f < hi)].sum(-1) * df) for lo, hi in BANDS.values()], -1)
        th, al, be = bp[..., 1], bp[..., 2], bp[..., 3]
        m = (f >= 2) & (f <= 40) & ((f < 7) | (f > 14))
        lf, lp = np.log10(f[m]), np.log10(psd[..., m])
        slope = ((lp - lp.mean(-1, keepdims=True)) * (lf - lf.mean())).sum(-1) / ((lf - lf.mean()) ** 2).sum()
    return np.concatenate([bp, np.stack([th - al, th - be, al - be, slope], -1)], -1).astype(np.float32)


def time_features(x, n_bins=5):
    """x: (n_win, n_sig, n_samp) -> (n_win, n_sig, n_bins) mean amplitude in equal consecutive bins (set T, D3)."""
    n = x.shape[-1] // n_bins
    return x[..., :n * n_bins].reshape(*x.shape[:-1], n_bins, n).mean(-1).astype(np.float32)


def bad_channels(D, names, task_mask, Wptp):
    """§4 rules on a provisional average reference. D: (n_sites, n_times) uV, average-referenced;
    task_mask: boolean over time; Wptp: (n_windows, n_sites) peak-to-peak. Returns list of bad names and details."""
    X = D[:, task_mask]
    lv = np.log(X.var(1))
    z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))))
    frac = (Wptp > THRESH_UV).mean(0)
    sd = X.std(1)
    bads = [names[i] for i in range(len(names)) if z[i] > BAD_Z or frac[i] > BAD_FRAC or sd[i] < FLAT_SD_UV]
    return bads, dict(z=z, frac=frac, sd=sd)


def ica_ocular(raw, heog, veog, fs):
    """FastICA (30, seed 0, decim 2) fit on raw minus BAD_* annotations; ocular ICs = |r| >= 0.4 with either
    proxy or MNE find_bads_eog adaptive z > 3 (§5 A1). heog/veog: proxy time series (same length as raw)."""
    ica = mne.preprocessing.ICA(n_components=ICA_NCOMP, method="fastica", random_state=0, max_iter=1000)
    ica.fit(raw, decim=2, reject_by_annotation=True)
    eog = mne.io.RawArray(np.vstack([heog, veog]) * 1e-6, mne.create_info(["HEOG", "VEOG"], fs, "eog"),
                          first_samp=raw.first_samp)
    tmp = raw.copy().add_channels([eog], force_update_info=True)
    ics, scores = ica.find_bads_eog(tmp, ch_name=["HEOG", "VEOG"], threshold=3.0, reject_by_annotation=True)
    del tmp
    ics = sorted(set(int(i) for i in ics) | set(np.where(np.abs(np.atleast_2d(scores)).max(0) >= EOG_R)[0].tolist()))
    ica.exclude = ics
    ica.apply(raw)
    return ics


def cut(data, starts, n):
    """data (n_ch, T) -> (len(starts), n_ch, n)."""
    return np.stack([data[:, s:s + n] for s in starts])


def window_rules(W):
    """W: (..., n_ch, n) -> flat flag (...), ptp max over channels (...), per-channel flat (..., n_ch) and ptp (..., n_ch)."""
    flat_ch = ~np.isfinite(W).all(-1) | (W.std(-1) < FLAT_SD_UV)
    ptp_ch = np.ptp(W, -1)
    return flat_ch.any(-1), ptp_ch.max(-1), flat_ch, ptp_ch.astype(np.float32)


def bad_trigger(det, i, forced=False):
    """Which §4 rule flagged channel i: 'forced' (one-off R0b decision), 'flat', 'variance', 'ptp150', or combos."""
    t = [k for k, hit in [("flat", det["sd"][i] < FLAT_SD_UV), ("variance", det["z"][i] > BAD_Z),
                          ("ptp150", det["frac"][i] > BAD_FRAC)] if hit]
    if forced:
        t = ["forced"] + t
    return "+".join(t) if t else ""
