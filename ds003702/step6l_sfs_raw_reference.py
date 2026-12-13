"""Step 6l: deployment-realism check for SFS; a copy of step6e with SFS subsets.

Features recomputed from raw in the original CPz reference: 59 sites + CPz (zeros), notch 50/100 Hz, band-pass 1-45 Hz
(same FIR as Step 4). No bad-channel detection, interpolation, average reference or ICA. Same windows and features.
For each fold subset of sfs_default (Step 6f; CPz dropped, undefined in this reference):
  A2 (SD < 0.1 uV / non-finite) and A3 (ptp > 150 uV) on the subset's channels only, either window -> trial dropped;
  within-participant z-scoring on surviving windows; LDA(OAS) on outer-training participants, tested on outer-test.
Companion: main-pipeline (Step 4) features, Step 4 kept trials, same CPz-dropped subsets.
Outputs: step6l_per_participant.csv, step6l_summary.csv, step6l_tests.csv, step6l_by_layout.csv, step6l_survival.csv
(reuses cache/step6e/sub-XX.npz)
Usage:   python step6l_sfs_raw_reference.py [n_workers]  (default 3); progress: step6l_run.log
"""
import os, sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "2"
import time, multiprocessing as mp
import numpy as np, pandas as pd, mne
from scipy import stats
from stats_common import pdiff, wilcox_p   # tie rule |d| < 1e-9
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
sys.argv = sys.argv[:1]
import step4_features as s4

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/cache/step6e"
FS, CH, WIN = s4.FS, s4.CH, s4.WIN
CONFIGS = ["sfs_default"]
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def process(sub):
    out = f"{OUT}/{sub}.npz"
    if os.path.exists(out):
        return sub, "cached"
    t0 = time.time()
    tr = pd.read_csv(f"{s4.AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    tt = tr[(tr.participant_id == sub) & (tr.phase == "main") & (tr.main_timing_valid == 1)]
    cue = tt.cue_sample_0based.astype(int).values
    starts = {k: cue + int(a * FS) for k, (a, b) in WIN.items()}
    n = int((WIN["encoding"][1] - WIN["encoding"][0]) * FS)
    raw = s4.open_raw(sub)
    raw.pick(s4.SITES).load_data()
    mne.add_reference_channels(raw, "CPz", copy=False)
    raw.notch_filter([50, 100], picks="eeg")
    raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")
    data = raw.get_data() * 1e6; del raw
    W = np.stack([np.stack([data[:, s:s + n] for s in starts[k]]) for k in WIN], 1)   # (nt, 2, 60, n)
    del data
    nt = len(tt)
    flat = (~np.isfinite(W).all(-1) | (W.std(-1) < s4.FLAT_SD_UV)).any(1)               # (nt, 60)
    ptp = np.ptp(W, -1).max(1)                                                            # (nt, 60), max over windows
    with np.errstate(divide="ignore", invalid="ignore"):
        feats = s4.spectral_features(W.reshape(nt * 2, 60, n)).reshape(nt * 2, 60, 9)
    np.savez(out, feats=feats, flat=flat, ptp=ptp.astype(np.float32), manifest_index=tt.index.values)
    return sub, f"{time.time() - t0:.0f} s, {nt} trials"


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
    meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    subs = sorted(meta.participant.unique()); assert len(subs) == 47
    log(f"processing {len(subs)} participants, {N_WORKERS} workers")
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, (sub, msg) in enumerate(pool.imap(process, subs)):
            log(f"{i + 1}/{len(subs)} {sub}: {msg}")

    # ---- raw-reference arrays in Step 4 row order (all timing-valid trials, 2 windows per trial)
    R = {s: np.load(f"{OUT}/{s}.npz") for s in subs}
    for s in subs:
        assert np.array_equal(R[s]["manifest_index"], meta[meta.participant == s].manifest_index.values[::2])
    Fr = np.concatenate([R[s]["feats"] for s in subs]).astype(np.float64)          # (rows, 60, 9)
    flat_t = np.concatenate([R[s]["flat"] for s in subs]); ptp_t = np.concatenate([R[s]["ptp"] for s in subs])
    meta = pd.concat([meta[meta.participant == s] for s in subs], ignore_index=True)
    y_all = (meta.window.values == "maintenance").astype(int); part_all = meta.participant.values
    sess_all = meta.session.values
    trial_row = np.arange(len(meta)) // 2                                              # trial index per window row
    keep4 = meta.keep.astype(bool).values

    import step6_selection as S                                                         # main-pipeline X (z-scored), folds
    fold_of = dict(zip(S.part, S.fold))
    runs = pd.read_csv(f"{HERE}/step6f_runs.csv"); pp6 = pd.read_csv(f"{HERE}/step6f_per_participant.csv")
    CPZ = CH.index("CPz")

    def zs(X, part):
        X = X.copy()
        for p in np.unique(part):
            m = part == p; mu, sd = X[m].mean(0), X[m].std(0); X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
        return X

    rows, surv = [], []
    for cfg in CONFIGS:
        for f in range(10):
            chs = runs[(runs.config == cfg) & (runs.fold == f)].channels.iloc[0].split()
            had_cpz = "CPz" in chs
            ci = [CH.index(c) for c in chs if c != "CPz"]
            # raw-reference, rules on subset channels only
            bad_trial = flat_t[:, ci].any(1) | (ptp_t[:, ci] > s4.THRESH_UV).any(1)
            keep = ~bad_trial[trial_row]
            Xr = zs(Fr[keep][:, ci].reshape(keep.sum(), -1), part_all[keep])
            assert np.isfinite(Xr).all(), (cfg, f)
            y, part = y_all[keep], part_all[keep]
            fo = np.array([fold_of[p] for p in part])
            pred = lda().fit(Xr[fo != f], y[fo != f]).predict(Xr[fo == f])
            # companion: main pipeline, same CPz-dropped subset
            idx = np.sort(np.concatenate([S.CHIDX["main"][c] for c in ci]))
            m_tr, m_te = S.fold != f, S.fold == f
            pred4 = lda().fit(S.X[m_tr][:, idx], S.y[m_tr]).predict(S.X[m_te][:, idx])
            for p in np.unique(part[fo == f]):
                mt = part[fo == f] == p; m4 = S.part[m_te] == p
                rows.append(dict(config=cfg, fold=f, participant=p, had_cpz=had_cpz, k_used=len(ci),
                                 layout_used=' '.join(c for c in chs if c != 'CPz'),
                                 ba_rawref=balanced_accuracy_score(y[fo == f][mt], pred[mt]),
                                 f1_rawref=f1_score(y[fo == f][mt], pred[mt], average="macro"),
                                 ba_main_noCPz=balanced_accuracy_score(S.y[m_te][m4], pred4[m4])))
            for p in subs:
                pm = part_all == p
                for s_ in ["avatar", "stick"]:
                    m = pm & (sess_all == s_)
                    surv.append(dict(config=cfg, fold=f, participant=p, session=s_, n_trials=int(m.sum() // 2),
                                     kept_rawref=int((keep & m).sum() // 2), kept_main=int((keep4 & m).sum() // 2)))
            log(f"{cfg} fold {f}: channels {' '.join(chs)}{' (CPz dropped)' if had_cpz else ''}; "
                f"windows kept {keep.sum() // 2}/{len(keep) // 2} trials")
    P = pd.DataFrame(rows).merge(pp6[["config", "participant", "ba"]].rename(columns={"ba": "ba_main"}),
                                 on=["config", "participant"])
    P.to_csv(f"{HERE}/step6l_per_participant.csv", index=False)
    SV = pd.DataFrame(surv); SV.to_csv(f"{HERE}/step6l_survival.csv", index=False)

    def desc(v):
        v = np.asarray(v); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        return v.mean(), v.mean() - h, v.mean() + h

    out = []
    for cfg, g in P.groupby("config", sort=False):
        nf = int(runs[(runs.config == cfg)].channels.str.split().apply(lambda c: "CPz" in c).sum())
        sv = SV[SV.config == cfg]
        # survival: each participant counted in the fold that tests them (their own subset)
        own = sv.merge(g[["participant", "fold"]], on=["participant", "fold"])
        for col, lab in [("ba_main", "main (Step 6)"), ("ba_main_noCPz", "main pipeline, CPz dropped"),
                         ("ba_rawref", "raw CPz reference, no ICA/avg ref/interp")]:
            m, lo, hi = desc(g[col]); d = pdiff(g[col], g.ba_main)
            out.append(dict(config=cfg, variant=lab, n=len(g), mean_ba=m, ci_low=lo, ci_high=hi,
                            diff_vs_main=d.mean() if col != "ba_main" else 0.0,
                            n_lower_than_main=int((d < 0).sum()) if col != "ba_main" else 0,
                            p_wilcoxon_vs_main=wilcox_p(g[col], g.ba_main) if col != "ba_main" else np.nan,
                            folds_with_CPz=nf,
                            trials_kept=int(own.kept_rawref.sum() if "raw" in lab else own.kept_main.sum()),
                            trials_total=int(own.n_trials.sum()),
                            participants_session_below_20=int((own.groupby("participant")[
                                "kept_rawref" if "raw" in lab else "kept_main"].min() < 20).sum())))
    O = pd.DataFrame(out); O.to_csv(f"{HERE}/step6l_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log("\n" + O.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    # tests and per-layout breakdown
    from stats_common import wilcox, holm
    T = []
    for a, b, lab in [("ba_main_noCPz", "ba_main", "CPz dropped vs main"), ("ba_rawref", "ba_main", "raw ref vs main"),
                      ("ba_rawref", "ba_main_noCPz", "raw ref vs CPz dropped (preprocessing effect)")]:
        T.append(dict(test=lab, n=len(P), mean_a=P[a].mean(), mean_b=P[b].mean(), **wilcox(P[a], P[b])))
    T = pd.DataFrame(T); T["p_holm_3"] = holm(T.p_wilcoxon); T.to_csv(f"{HERE}/step6l_tests.csv", index=False)
    L = P.groupby("layout_used").agg(folds=("fold", lambda v: " ".join(map(str, sorted(set(v))))), n=("participant", "size"),
                                     ba_main=("ba_main", "mean"), ba_main_noCPz=("ba_main_noCPz", "mean"),
                                     ba_rawref=("ba_rawref", "mean")).reset_index().sort_values("n", ascending=False)
    L.to_csv(f"{HERE}/step6l_by_layout.csv", index=False)
    log("\n" + T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("\n" + L.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log("done")
