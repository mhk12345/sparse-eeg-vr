"""Step 5d: posterior-only B1 control with spatial re-referencing.

The Step 4 cache holds features and covariances only, so the post-ICA continuous data are recomputed from raw with
exactly the Step 4 pipeline (code below is copied from step4_features.process up to the post-ICA data; helper
functions are imported from step4_features). Reproduction is checked: features of the recomputed average-referenced
data are compared with the cached Step 4 features.
Per window (same windows and same kept trials as Step 4), posterior channels (CP*, TP*, P*, PO*, O*; 28):
  post_avgref : posterior channels re-referenced to the average of the 28 posterior channels
  csd60_post  : surface Laplacian (mne.preprocessing.compute_current_source_density, defaults) on all 60 channels,
                then the 28 posterior channels kept
  csd28       : surface Laplacian computed on the 28 posterior channels only (no frontal data enter)
Features: the same 9 spectral features (multitaper 4 Hz), z-scored within participant; B1 LDA(OAS); same outer folds.
Outputs: cache/step5d/sub-XX.npz, step5d_per_participant.csv, step5d_summary.csv; progress: step5d_run.log
Usage:   python step5d_posterior_reref.py [n_workers]   (default 2)
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import numpy as np                      # BLAS loaded here with 1 thread (step4_features resets the env vars later)
import time, multiprocessing as mp
import pandas as pd, mne
from scipy import stats
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
sys.argv = sys.argv[:1]
import step4_features as s4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/cache/step5d"
FS, CH, WIN = s4.FS, s4.CH, s4.WIN
POST = [c for c in CH if c.startswith(("CP", "TP", "P", "O"))]
PI = [CH.index(c) for c in POST]
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def post_ica_data(sub):
    """Copied from step4_features.process (same order of operations and parameters)."""
    tr = pd.read_csv(f"{s4.AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    tt = tr[(tr.participant_id == sub) & (tr.phase == "main") & (tr.main_timing_valid == 1)]
    cue = tt.cue_sample_0based.astype(int).values
    starts = {k: cue + int(a * FS) for k, (a, b) in WIN.items()}
    n = int((WIN["encoding"][1] - WIN["encoding"][0]) * FS)
    raw = s4.open_raw(sub)
    raw.pick(s4.SITES).load_data()
    mne.add_reference_channels(raw, "CPz", copy=False)
    raw.set_montage("standard_1005", match_case=False)
    raw.notch_filter([50, 100], picks="eeg")
    raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")
    task = (int(cue.min()) - 5 * FS, int(tt.location_probe_sample_0based.max()) + 5 * FS)

    def windows(data):
        return np.stack([np.stack([data[:, s:s + n] for s in starts[k]]) for k in WIN], 1)

    D = raw.get_data() * 1e6; D -= D.mean(0)
    X = D[:59, task[0]:task[1]]
    lv = np.log(X.var(1)); z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))))
    W = windows(D[:59])
    frac = (np.ptp(W, -1) > 150).mean((0, 1))
    bads = [s4.SITES[i] for i in range(59) if z[i] > s4.BAD_Z or frac[i] > s4.BAD_FRAC or X[i].std() < s4.FLAT_SD_UV]
    del D, X, W
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    srt = tt.sort_values("cue_sample_0based")
    ends = srt[s4.END_COLS].max(axis=1).values.astype(int)
    cues = srt.cue_sample_0based.values.astype(int)
    g = cues[1:] - ends[:-1]; sel = g > s4.GAP_S * FS
    raw.set_annotations(raw.annotations + mne.Annotations(ends[:-1][sel] / FS + raw.first_time, g[sel] / FS, "BAD_gap",
                                                          orig_time=raw.annotations.orig_time))
    ica = mne.preprocessing.ICA(n_components=s4.ICA_NCOMP, method="fastica", random_state=0, max_iter=1000)
    ica.fit(raw, start=task[0] / FS, stop=task[1] / FS, decim=2, reject_by_annotation=True)
    d = raw.get_data(picks=["F7", "F8", "Fp2"])
    eog = mne.io.RawArray(np.vstack([d[0] - d[1], d[2]]), mne.create_info(["HEOG", "VEOG"], FS, "eog"))
    tmp = raw.copy().add_channels([eog], force_update_info=True)
    ics, scores = ica.find_bads_eog(tmp, ch_name=["HEOG", "VEOG"], threshold=3.0,
                                   start=task[0] / FS, stop=task[1] / FS, reject_by_annotation=True)
    del tmp, d
    ics = sorted(set(int(i) for i in ics) | set(np.where(np.abs(np.atleast_2d(scores)).max(0) >= s4.EOG_R)[0].tolist()))
    ica.exclude = ics
    ica.apply(raw)
    info = raw.info.copy()
    W = windows(raw.get_data() * 1e6)          # (n_trials, 2, 60, n) in uV
    del raw
    return W, info, ics, tt.index.values


def csd(Wf, info, picks):
    """Wf: (n_win, n_ch, n) in uV for channels `picks` -> CSD-transformed array (same shape)."""
    inf = mne.pick_info(info, [info["ch_names"].index(c) for c in picks])
    ep = mne.EpochsArray(Wf * 1e-6, inf, verbose=False)
    return mne.preprocessing.compute_current_source_density(ep, verbose=False).get_data()


def run(sub):
    out = f"{OUT}/{sub}.npz"
    if os.path.exists(out):
        return sub, "cached"
    t0 = time.time()
    W, info, ics, midx = post_ica_data(sub)
    nt, n = W.shape[0], W.shape[-1]
    Wf = W.reshape(nt * 2, 60, n)
    ref = np.load(f"{s4.CACHE}/step4/{sub}.npz")
    feats_avg = s4.spectral_features(Wf).reshape(nt * 2, -1)
    ok = np.isfinite(ref["feats"]) & np.isfinite(feats_avg)
    repro = float(np.max(np.abs(feats_avg[ok] - ref["feats"][ok])))
    same_ics = bool(np.array_equal(np.array(ics), ref["ics"])) and np.array_equal(midx, ref["manifest_index"])
    Wp = Wf[:, PI]
    f_avg = s4.spectral_features(Wp - Wp.mean(1, keepdims=True)).reshape(nt * 2, -1)
    f_c60 = s4.spectral_features(csd(Wf, info, CH)[:, PI] * 1e6).reshape(nt * 2, -1)
    f_c28 = s4.spectral_features(csd(Wp, info, POST) * 1e6).reshape(nt * 2, -1)
    np.savez(out, post_avgref=f_avg, csd60_post=f_c60, csd28=f_c28, manifest_index=midx, repro_maxdiff=repro, same_ics=same_ics)
    return sub, f"{time.time() - t0:.0f} s, ICs {ics} (same as Step 4: {same_ics}), max |feature diff| vs Step 4 cache {repro:.2e}"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
    meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    subs_all = list(dict.fromkeys(meta.participant.values))
    log(f"posterior channels ({len(POST)}): {' '.join(POST)}; workers {N_WORKERS}, BLAS 1 thread")
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for sub, msg in pool.imap(run, subs_all):
            log(f"{sub}: {msg}")
    # ---- assemble in Step 4 row order and run B1 on the same folds
    F = {k: [] for k in ["post_avgref", "csd60_post", "csd28"]}; rep = []
    for sub in subs_all:
        r = np.load(f"{OUT}/{sub}.npz")
        assert np.array_equal(r["manifest_index"], meta[meta.participant == sub].manifest_index.values[::2])
        for k in F: F[k].append(r[k])
        rep.append((float(r["repro_maxdiff"]), bool(r["same_ics"])))
    log(f"reproduction: max |feature diff| over participants {max(v for v, _ in rep):.2e}; ICs identical in {sum(s for _, s in rep)}/{len(rep)}")
    sel = (meta.keep.astype(bool) & meta.included.astype(bool)).values
    m2 = meta[sel].reset_index(drop=True)
    y = (m2.window.values == "maintenance").astype(int); part = m2.participant.values
    def zs(X):
        X = X.astype(np.float64).copy()
        for p in np.unique(part):
            m = part == p; mu, sd = X[m].mean(0), X[m].std(0); X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
        return X
    names = z["feature_names"]; chan = np.array([nm.split("|")[0] for nm in names])
    sets = {"posterior_only (avg ref, Step 5b)": zs(z["X"][sel][:, np.isin(chan, POST)])}
    sets.update({k: zs(np.concatenate(v)[sel]) for k, v in F.items()})
    subs = np.unique(part); fold_of = {}
    for f, (_, te) in enumerate(GroupKFold(10, shuffle=True, random_state=0).split(np.zeros(len(subs)), groups=subs)):
        for s in subs[te]: fold_of[s] = f
    fold = np.array([fold_of[p] for p in part])
    rows = []
    for name, X in sets.items():
        assert np.isfinite(X).all(), name
        pred = np.zeros_like(y)
        for f in range(10):
            tr, te = fold != f, fold == f
            pred[te] = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS()).fit(X[tr], y[tr]).predict(X[te])
        for p in subs:
            m = part == p
            rows.append(dict(control=name, participant=p, fold=fold_of[p], ba=balanced_accuracy_score(y[m], pred[m]),
                             f1=f1_score(y[m], pred[m], average="macro")))
    P = pd.DataFrame(rows); P.to_csv(f"{HERE}/step5d_per_participant.csv", index=False)
    b1 = pd.read_csv(f"{HERE}/step5b_per_participant.csv").query("control == 'all_channels'").set_index("participant").ba
    S = []
    for c, g in P.groupby("control", sort=False):
        v = g.ba.values; n = len(v); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        d = g.set_index("participant").ba - b1; hd = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        S.append(dict(control=c, n=n, mean=v.mean(), sd=v.std(ddof=1), ci_low=v.mean() - h, ci_high=v.mean() + h,
                      f1_mean=g.f1.mean(), diff_vs_B1=d.mean(), diff_ci_low=d.mean() - hd, diff_ci_high=d.mean() + hd))
    S = pd.DataFrame(S); S.to_csv(f"{HERE}/step5d_summary.csv", index=False)
    log("\n" + S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("done")
