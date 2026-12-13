"""Step R5 (ANALYSIS_PLAN §12A R5, §12B C-E / C-R5, §12F, §12H): eye-signal controls, both datasets.
(b)  proxy regression: subset features on the pre-ICA proxy features (ds003846 set T F7-F8 + Fp2/Fp1; VR-HAND set S
     F7-F8 + FP2), z-scored within participant on kept rows, non-finite -> 0; OLS + intercept on outer-training kept
     rows; train and test residualised with training coefficients; LDA. Subsets: transfer, all, post (headset) and,
     for VR-HAND, full-montage SFS (full-montage rows).
(a)  frontal sites removed (Fp*, AF*, F* incl. FC/FT) for 'all' (and transfer if frontal); same kept rows; an empty
     remainder scores 0.5 (as §12G) and is counted.
(b+) VR-HAND: (b) plus per-window FP1/FP2 blink counts.
EOG arm (VR-HAND, 11 live-EOG participants): (i) EOG channel + F7-F8 vs (ii) FP2 + F7-F8 regressors, decoder and OLS fit
     on those participants' outer-training kept rows; plus R^2 of proxies -> EOG features and feature correlations.
(f)  VR-HAND blink-free segments: R3b SFS machinery on the 11 C-E 3 participants (folds of stepR3a restricted).
Secondary windows (VR-HAND): full-montage SFS / random / MI on the secondary rows (descriptive).
§12H: a per-subset result counts only with >= 20 kept trials per class.
Outputs: stepR5_per_participant.csv, stepR5_summary.csv, stepR5_tests.csv, stepR5_eog_arm_r2.csv,
         cache/stepR5_seg/, cache/stepR5_sec/; progress in stepR5_run.log
"""
import os
import sys
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
sys.argv = sys.argv[:1]
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "ds003702"))  # stats_common
import stats_common as SC
import stepR3b_sfs as R3
import stepR4_headset as H
from stepR3b_sfs import LDA, summarise, zs, N_OUTER, N_CHUNKS

MIN = H.MIN_PER_CLASS
LIVE_EOG = ["P02", "P06", "P09", "P15", "P16", "P17", "P21", "P26", "P28", "P29", "P30"]
FRONTAL = lambda c: c.upper().startswith(("FP", "AF", "F"))
T0 = time.time()
FEATS_S = [str(c) for c in np.load("stepR2_cisir_features.npz", allow_pickle=True)["feats_S"]]


def log(m):
    print(f"[{time.time() - T0:7.0f} s] {m}", flush=True)


def regress(X, Rz, tr):
    A = np.c_[np.ones(len(Rz)), Rz]
    B = np.linalg.lstsq(A[tr], X[tr], rcond=None)[0]
    return X - A @ B


def zfin(R, part):
    Z = zs(R, part)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def eval_rows(d, X, keep, f, Rmat=None, only=None):
    """LDA on kept rows (optionally residualised on Rmat, optionally restricted to participants `only`)."""
    part, y, fo = d["part"][keep], d["y"][keep], d["fold"][keep]
    use = np.ones(len(part), bool) if only is None else np.isin(part, only)
    X, part, y, fo = X[use], part[use], y[use], fo[use]
    tr, te = fo != f, fo == f
    if Rmat is not None:
        X = regress(X, zfin(Rmat[keep][use], part), tr)
    test_p = sorted(p for p, ff in d["fo"].items() if ff == f and (only is None or p in only))
    out = {}
    if te.sum() == 0 or tr.sum() == 0:
        return {p: dict(ba=np.nan, kept=0, missing=True) for p in test_p}
    pr = LDA(X[tr], y[tr], d["priors"]).predict(X[te])
    for p in test_p:
        m = part[te] == p
        c0, c1 = int((y[te][m] == 0).sum()), int((y[te][m] == 1).sum())
        kept = int(m.sum()) if d["ds"] == "ds003846" else int(m.sum() // 2)
        if min(c0, c1) < MIN:
            out[p] = dict(ba=np.nan, kept=kept, missing=True)
        else:
            out[p] = dict(ba=balanced_accuracy_score(y[te][m], pr[m]), kept=kept, missing=False)
    return out


def headset_variants(ds):
    """(raw, b, a [, b+, EOG arm]) for transfer / all / post subsets on headset features."""
    d = H.D[ds]
    z = np.load(f"stepR2_{ds}_features.npz", allow_pickle=True)
    M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    if ds == "ds003846":
        sel = (M.included.astype(str) == "True").values
        prox = z["eog_T_pre"][sel].reshape(sel.sum(), -1)
        extra = {}
    else:
        sel = ((M.included.astype(str) == "True") & M.window.isin(["rest_p", "act_p"])).values
        prox = z["eog_S_pre"][sel].reshape(sel.sum(), -1)
        blinks = M.loc[sel, ["blinks_fp1", "blinks_fp2"]].astype(float).values
        eogch = z["eogch_S"][sel].reshape(sel.sum(), -1)
        f78 = z["eog_S_pre"][sel][:, 0, :]
        extra = {"bplus": np.c_[prox, blinks], "eog_i": np.c_[eogch, f78], "eog_ii": prox}
    runs = pd.read_csv("stepR4_runs.csv").query("ds == @ds")
    tsub = pd.read_csv("stepR4_transfer_subsets.csv").query("ds == @ds")
    rows = []
    for f in range(N_OUTER):
        subsets = {"transfer": [d["up"][c.upper()] for c in str(tsub[tsub.fold == f].transferred.iloc[0]).split()
                                if c and c != "nan"]}
        for pl in ["all", "post"]:
            subsets[pl] = [d["up"][c.upper()] for c in runs[(runs.pool == pl) & (runs.fold == f)].channels.iloc[0].split()]
        test_p = sorted(p for p, ff in d["fo"].items() if ff == f)
        for name, chs in subsets.items():
            res = {}
            if len(chs) == 0:
                for v in ["raw", "b"] + (["bplus"] if "bplus" in extra else []):   # (a) only applies to frontal sites
                    res[v] = {p: dict(ba=0.5, kept=0, missing=False) for p in test_p}
            else:
                keep = H.keep_rows(d, chs)
                X = H.feats(d, chs, keep)
                res["raw"] = eval_rows(d, X, keep, f)
                res["b"] = eval_rows(d, X, keep, f, prox)
                if "bplus" in extra:
                    res["bplus"] = eval_rows(d, X, keep, f, extra["bplus"])
                nf_ch = [c for c in chs if not FRONTAL(d["names"][c])]
                if name in ("all", "transfer") and len(nf_ch) < len(chs):
                    if nf_ch:
                        res["a"] = eval_rows(d, H.feats(d, nf_ch, keep), keep, f)
                    else:
                        res["a"] = {p: dict(ba=0.5, kept=0, missing=False, empty=True) for p in test_p}
                if "eog_i" in extra:
                    res["eog_i"] = eval_rows(d, X, keep, f, extra["eog_i"], only=LIVE_EOG)
                    res["eog_ii"] = eval_rows(d, X, keep, f, extra["eog_ii"], only=LIVE_EOG)
            for v, o in res.items():
                for p, r in o.items():
                    rows.append(dict(ds=ds, fold=f, participant=p, subset=name, variant=v,
                                     channels=" ".join(d["names"][c] for c in chs), ba=r["ba"], kept=r["kept"],
                                     missing=r["missing"], empty_after_frontal_removal=r.get("empty", False)))
    out = pd.DataFrame(rows)
    # reproduction check: un-regressed values must equal R4 exactly
    P4 = pd.read_csv("stepR4_per_participant.csv").query("ds == @ds").set_index("participant")
    for name, col in [("transfer", "transfer_ba"), ("all", "all_ba"), ("post", "post_ba")]:
        a = out[(out.subset == name) & (out.variant == "raw")].set_index("participant").ba
        b = P4[col].reindex(a.index)
        ok = np.allclose(a.values, b.values, equal_nan=True, atol=1e-12)
        log(f"{ds} {name}: un-regressed BA reproduces R4: {ok}")
        if not ok:
            raise SystemExit(f"STOP: {ds} {name} un-regressed BA does not reproduce stepR4_per_participant.csv")
    return out, (M[sel].reset_index(drop=True), prox, extra)


def eog_arm_r2(Msel, extra):
    """R^2 of the proxy features (FP2 + F7-F8) predicting each EOG-channel feature (11 participants, in-sample,
    z-scored within participant), and per-participant mean correlation between EOG-channel and FP2 features."""
    m = Msel.participant.isin(LIVE_EOG).values
    part = Msel.participant.values[m]
    E = zfin(extra["eog_i"][m][:, :9], part)
    Pz = zfin(extra["eog_ii"][m], part)
    A = np.c_[np.ones(m.sum()), Pz]
    rows = []
    for j in range(9):
        yv = E[:, j]
        res = yv - A @ np.linalg.lstsq(A, yv, rcond=None)[0]
        rows.append(dict(eog_feature=FEATS_S[j], r2=1 - res.var() / yv.var()))
    fp2 = zfin(extra["eog_ii"][m][:, 9:18], part)
    cor = []
    for p in LIVE_EOG:
        q = part == p
        cor.append(dict(participant=p, mean_r_eog_vs_fp2_features=np.nanmean(
            [np.corrcoef(E[q, j], fp2[q, j])[0, 1] for j in range(9)])))
    return pd.DataFrame(rows), pd.DataFrame(cor)


def fm_cisir_variants():
    """VR-HAND full-montage SFS (R3b subsets) under (b) and (b+) on full-montage rows."""
    d = R3.load("cisir")
    z = np.load("stepR2_cisir_features.npz", allow_pickle=True)
    M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    sel = ((M.included.astype(str) == "True") & M.window.isin(["rest_p", "act_p"]) &
           (M.keep_primary.astype(str) == "True")).values
    prox = z["eog_S_pre"][sel].reshape(sel.sum(), -1)
    bl = M.loc[sel, ["blinks_fp1", "blinks_fp2"]].astype(float).values
    runs = pd.read_csv("stepR3b_runs.csv").query("ds == 'cisir'")
    d["ds"] = "cisir"
    keep = np.ones(len(d["y"]), bool)
    rows = []
    for f in range(N_OUTER):
        chs = [d["names"].index(c) for c in runs[runs.fold == f].channels.iloc[0].split()]
        X = d["X"][:, R3.cols(chs, d["nf"])]
        for v, Rm in [("raw", None), ("b", prox), ("bplus", np.c_[prox, bl])]:
            for p, r in eval_rows(d, X, keep, f, Rm).items():
                rows.append(dict(ds="cisir", fold=f, participant=p, subset="fm_sfs", variant=v,
                                 channels=" ".join(d["names"][c] for c in chs), ba=r["ba"], kept=r["kept"],
                                 missing=r["missing"], empty_after_frontal_removal=False))
    return pd.DataFrame(rows)


def make_rows_dict(kind):
    """R3b-style data dict for the VR-HAND blink-free segments ('seg') or secondary windows ('sec')."""
    z = np.load("stepR2_cisir_features.npz", allow_pickle=True)
    M = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    L = pd.read_csv("stepR2_cisir_log.csv")
    if kind == "seg":
        inc = set(L[L.included_segment_control].participant)
        sel = (M.participant.isin(inc) & M.window.isin(["seg_rest", "seg_act"]) &
               (M.keep_segment.astype(str) == "True")).values
        trial_key = M.participant + "|" + M.window + "|" + M["sample"].astype(str)
        priors = None
    else:
        inc = set(L[L.included].participant)
        sel = (M.participant.isin(inc) & M.window.isin(["rest_s", "act_s"]) &
               (M.keep_secondary.astype(str) == "True")).values
        trial_key = M.participant + "|" + M.side + "|" + M.cue.astype(str) + "|" + M.trial_in_code.astype(str)
        priors = None
    Ms = M[sel].reset_index(drop=True)
    part = Ms.participant.values
    fo_all = dict(pd.read_csv("stepR3a_folds.csv").query("dataset == 'cisir'")[["participant", "fold"]].values)
    fo = {p: fo_all[p] for p in np.unique(part)}
    y = (Ms.label.values == "active").astype(int)
    nuis = (Ms.side.values == "Right").astype(int)
    order = Ms["sample"].astype(int).values
    trial = pd.factorize(trial_key[sel].values)[0]
    F = z["S_full"][sel]
    chunk = np.full(len(Ms), -1)
    for p in np.unique(part):
        for lv in (0, 1):
            m = np.where((part == p) & (nuis == lv))[0]
            ids = pd.unique(trial[m][np.argsort(order[m], kind="stable")])
            for i, ids_i in enumerate(np.array_split(ids, N_CHUNKS)):
                chunk[m[np.isin(trial[m], ids_i)]] = i
    return dict(ds=f"cisir_{kind}", X=zs(F.reshape(len(Ms), -1), part), y=y, nuis=nuis, part=part,
                fold=np.array([fo[p] for p in part]), fo=fo, chunk=chunk, nf=F.shape[2],
                names=list(z["names_full"]), n_ch=len(z["names_full"]), priors=priors, ref="CPz", E={})


def run_r3_machinery(kind):
    R3.D[f"cisir_{kind}"] = make_rows_dict(kind)
    R3.OUT = f"cache/stepR5_{kind}"
    os.makedirs(R3.OUT, exist_ok=True)
    d = R3.D[f"cisir_{kind}"]
    folds = sorted(set(d["fo"].values()))
    log(f"cisir_{kind}: rows {len(d['y'])}, participants {len(d['fo'])}, folds with test participants {folds}")
    out = []
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for r, cached in pool.imap_unordered(R3.run, [(f"cisir_{kind}", f) for f in folds]):
            log(f"  cisir_{kind} fold {r['fold']}: k={r['k']} {' '.join(r['channels'])} | {r['n_eval']} evals")
            out.append(r)
    rows = []
    for r in out:
        b1 = R3.ba_only(d, d["X"], r["fold"])
        for p, v in r["per_participant"].items():
            c0, c1 = int(((d["part"] == p) & (d["y"] == 0)).sum()), int(((d["part"] == p) & (d["y"] == 1)).sum())
            ok = min(c0, c1) >= MIN                                   # §12H
            rows.append(dict(ds=f"cisir_{kind}", fold=r["fold"], participant=p, k=r["k"],
                             channels=" ".join(r["channels"]),
                             sfs_ba=v["sfs"]["ba"] if ok else np.nan,
                             rnd_mean_ba=float(np.mean(v["rnd"])) if ok else np.nan,
                             mi_ba=v["mi"]["ba"] if ok else np.nan, b1_ba=b1[p] if ok else np.nan,
                             kept_rest=c0, kept_active=c1, missing=not ok))
    return pd.DataFrame(rows), pd.DataFrame([{k: (" ".join(v) if isinstance(v, list) and k.endswith("channels") else v)
                                              for k, v in r.items() if k not in ("per_participant", "curve")}
                                             for r in out])


if __name__ == "__main__":
    for ds in ["ds003846", "cisir"]:
        H.D[ds] = H.load(ds)
    O1, info1 = headset_variants("ds003846")
    O2, info2 = headset_variants("cisir")
    O3 = fm_cisir_variants()
    O = pd.concat([O1, O2, O3], ignore_index=True)
    O.to_csv("stepR5_per_participant.csv", index=False)
    r2, cor = eog_arm_r2(*info2[0:1], info2[2])
    r2.to_csv("stepR5_eog_arm_r2.csv", index=False)
    cor.to_csv("stepR5_eog_arm_corr.csv", index=False)
    log("headset/full-montage variants done")

    SEG, SEGRUNS = run_r3_machinery("seg")
    SEC, SECRUNS = run_r3_machinery("sec")
    SEG.to_csv("stepR5_blinkfree_per_participant.csv", index=False)
    SEC.to_csv("stepR5_secondary_per_participant.csv", index=False)
    pd.concat([SEGRUNS, SECRUNS]).to_csv("stepR5_r3machinery_runs.csv", index=False)

    # ---------------- summaries and tests
    W = O.pivot_table(index=["ds", "participant"], columns=["subset", "variant"], values="ba")
    K = O.pivot_table(index=["ds", "subset", "variant"], values=["kept"], aggfunc="sum")
    S, T = [], []
    for (ds, sub, var), g in O.groupby(["ds", "subset", "variant"]):
        v = g.ba.dropna()
        if len(v) > 1:
            S.append(dict(ds=ds, model=f"{sub} {var}", n_missing=int(g.ba.isna().sum()), trials_kept=int(g.kept.sum()),
                          n_empty_after_frontal_removal=int(g.empty_after_frontal_removal.sum()), **summarise(v)))

    def fam(ds, name, pairs):
        rows = []
        for a, b in pairs:
            if a not in W.columns or b not in W.columns:
                continue
            x = W.loc[ds][[a, b]].dropna()
            rows.append(dict(ds=ds, family=name, a=" ".join(a), b=" ".join(b), **SC.wilcox(x[a], x[b])))
        if rows:
            ph = SC.holm([r["p_wilcoxon"] for r in rows])
            for r, h in zip(rows, ph):
                r["p_holm"] = h if "descriptive" not in name else np.nan
        return rows

    for ds in ["ds003846", "cisir"]:
        T += fam(ds, "R4 eye (Holm 4)", [(("post", "b"), ("post", "raw")), (("all", "b"), ("all", "raw")),
                                         (("post", "b"), ("transfer", "b")), (("all", "b"), ("transfer", "b"))])
        T += fam(ds, "descriptive", [(("all", "a"), ("all", "raw")), (("transfer", "a"), ("transfer", "raw"))])
    T += fam("cisir", "C-E 2 (b+) vs (b) (Holm 4)", [((s, "bplus"), (s, "b")) for s in ["fm_sfs", "transfer", "all", "post"]])
    T += fam("cisir", "R5-EOG exploratory n=11 (Holm 3)", [((s, "eog_i"), (s, "eog_ii")) for s in ["transfer", "all", "post"]])
    T += fam("cisir", "descriptive", [(("fm_sfs", "b"), ("fm_sfs", "raw"))])
    for lab, G in [("C-E 3 blink-free (Holm 2)", SEG), ("secondary windows (descriptive)", SEC)]:
        G = G.dropna(subset=["sfs_ba"])
        rows = [dict(ds=G.ds.iloc[0], family=lab, a="SFS", b=b, **SC.wilcox(G.sfs_ba, G[c]))
                for b, c in [("random at k (mean)", "rnd_mean_ba"), ("MI top-k", "mi_ba")]]
        ph = SC.holm([r["p_wilcoxon"] for r in rows])
        for r, h in zip(rows, ph):
            r["p_holm"] = h if "Holm" in lab else np.nan
        T += rows
        for c in ["b1_ba", "sfs_ba", "rnd_mean_ba", "mi_ba"]:
            S.append(dict(ds=G.ds.iloc[0], model=c, n_missing=0,
                          trials_kept=f"rest {int(G.kept_rest.sum())} / active {int(G.kept_active.sum())}",
                          n_empty_after_frontal_removal=0, **summarise(G[c])))
    # blink-free vs primary-window B1 and SFS on the same participants (descriptive)
    P3 = pd.read_csv("stepR3b_per_participant.csv").query("ds == 'cisir'").set_index("participant")
    for c in ["b1_ba", "sfs_ba"]:
        x = SEG.dropna(subset=[c]).set_index("participant")[c]
        T.append(dict(ds="cisir_seg", family="descriptive", a=f"blink-free {c}", b=f"primary {c}",
                      **SC.wilcox(x, P3[c].reindex(x.index)), p_holm=np.nan))
    S, T = pd.DataFrame(S), pd.DataFrame(T)
    S.to_csv("stepR5_summary.csv", index=False)
    T.to_csv("stepR5_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    print(S.round(4).to_string(index=False))
    print(T.round(4).to_string(index=False))
    print(r2.round(3).to_string(index=False))
    print(cor.round(3).to_string(index=False))
