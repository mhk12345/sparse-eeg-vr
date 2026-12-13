"""Component-match diagnostic (ANALYSIS_PLAN §12E.1; descriptive, no decoding), ds003846 sub-16, sub-17, sub-20.
Replicates R2 (stepR2_preproc_ds003846.process) up to the ICA fit, which does not depend on the proxy, then scores the
components against three proxy choices:
  (i)  run 1: average-referenced, interpolated F7-F8 and Fp2 (pre-ICA)
  (ii) run 2: recorded F7-F8 and recorded Fp2 (FCz reference, filtered, before interpolation)
  (iii) candidate: recorded F7-F8 and recorded Fp1
Per choice: components with |r| >= 0.4 and find_bads_eog z > 3 for each proxy separately, the excluded set (union, as
R2), and A2/A3 (150 uV, 65 channels) survival per condition x class.
Outputs: check_R2_component_match.csv (per component x proxy), check_R2_component_match_survival.csv
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "4"
import sys

import mne
import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
import r2_common as RC
import stepR2_preproc_ds003846 as P

mne.set_log_level("ERROR")
SUBS = ["sub-16", "sub-17", "sub-20"]


def load(sub):
    raws, T, offset, gaps = [], [], 0, []
    for ses, p in P.files_of(sub):
        raw = mne.io.read_raw_brainvision(p, preload=True)
        t = P.trials_of(pd.read_csv(str(p).replace("_eeg.vhdr", "_events.tsv"), sep="\t"), raw.info["sfreq"])
        with raw.info._unlock():
            raw.info["sfreq"] = P.FS_NOM
        sf = P.FS_NOM
        mne.add_reference_channels(raw, "FCz", copy=False)
        raw.notch_filter([50, 100], picks="eeg")
        raw.filter(1.0, 45.0, picks="eeg", fir_design="firwin")
        n = raw.n_times
        sp = np.sort(t.spawn.dropna().astype(int).values)
        first, last = int(sp.min()) - int(5 * sf), int(t.touch.max()) + int(5 * sf)
        if first > 0:
            gaps.append((offset, first))
        if last < n:
            gaps.append((offset + last, n - last))
        for touch, k in zip(t.touch.values, np.searchsorted(sp, t.touch.values, side="right")):
            if k < len(sp) and sp[k] - touch > RC.GAP_S * sf:
                gaps.append((offset + touch, sp[k] - touch))
        t["sample"] = t.touch + offset
        t["condition"] = "vibro" if ses.startswith("Vibro") else "visual"
        T.append(t)
        offset += n
        raws.append(raw)
    raw = mne.concatenate_raws(raws) if len(raws) > 1 else raws[0]
    return raw, pd.concat(T, ignore_index=True), gaps


def run(sub):
    raw, T, gaps = load(sub)
    sf = raw.info["sfreq"]
    names = raw.ch_names
    raw.set_montage("standard_1005", match_case=False)
    z = np.load(P.OUT / f"{sub}.npz", allow_pickle=True)          # run-2 cache: bad channels and ICs to reproduce
    bads = list(z["bads"])
    data = raw.get_data() * 1e6
    rec = {"F7-F8": data[names.index("F7")] - data[names.index("F8")],
           "Fp2": data[names.index("Fp2")].copy(), "Fp1": data[names.index("Fp1")].copy()}
    del data
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    d = raw.get_data(picks=["F7", "F8", "Fp2"]) * 1e6
    interp = {"F7-F8": d[0] - d[1], "Fp2": d[2]}
    del d
    raw.set_annotations(raw.annotations + mne.Annotations(
        [raw.first_time + a / sf for a, _ in gaps], [g / sf for _, g in gaps], "BAD_gap",
        orig_time=raw.annotations.orig_time))
    ica = mne.preprocessing.ICA(n_components=RC.ICA_NCOMP, method="fastica", random_state=0, max_iter=1000)
    ica.fit(raw, decim=2, reject_by_annotation=True)

    proxies = {"interp F7-F8": interp["F7-F8"], "interp Fp2": interp["Fp2"],
               "rec F7-F8": rec["F7-F8"], "rec Fp2": rec["Fp2"], "rec Fp1": rec["Fp1"]}
    eog = mne.io.RawArray(np.vstack(list(proxies.values())) * 1e-6,
                          mne.create_info([k.replace(" ", "_") for k in proxies], sf, "eog"), first_samp=raw.first_samp)
    tmp = raw.copy().add_channels([eog], force_update_info=True)
    rows, sel = [], {}
    for k in proxies:
        idx, sc = ica.find_bads_eog(tmp, ch_name=k.replace(" ", "_"), threshold=3.0, reject_by_annotation=True)
        r = np.abs(np.atleast_2d(sc)).max(0)
        ica_z = set(int(i) for i in idx)
        ica_r = set(np.where(r >= RC.EOG_R)[0].tolist())
        sel[k] = ica_z | ica_r
        for c in sorted(ica_z | ica_r | set(np.argsort(-r)[:3].tolist())):
            rows.append(dict(sub=sub, proxy=k, ic=c, abs_r=float(r[c]), r_ge_0_4=c in ica_r, z_gt_3=c in ica_z))
    del tmp
    choices = {"(i) run1 interp F7-F8 + Fp2": sel["interp F7-F8"] | sel["interp Fp2"],
               "(ii) run2 rec F7-F8 + rec Fp2": sel["rec F7-F8"] | sel["rec Fp2"],
               "(iii) rec F7-F8 + rec Fp1": sel["rec F7-F8"] | sel["rec Fp1"]}
    assert sorted(choices["(ii) run2 rec F7-F8 + rec Fp2"]) == sorted(int(i) for i in z["ics"]), "run-2 ICs not reproduced"
    surv = []
    starts = T["sample"].values
    for lab, exc in choices.items():
        r2 = raw.copy()
        ica.exclude = sorted(exc)
        ica.apply(r2)
        W = RC.cut(r2.get_data() * 1e6, starts, P.N)
        del r2
        flat, ptp, _, _ = RC.window_rules(W)
        keep = ~flat & (ptp <= RC.THRESH_UV)
        del W
        for (cond, cls), g in T.groupby(["condition", "cls"]):
            surv.append(dict(sub=sub, choice=lab, excluded_ics=" ".join(map(str, sorted(exc))), condition=cond, cls=cls,
                             n=len(g), kept=int(keep[g.index.values].sum())))
    return rows, surv, dict(sub=sub, bads=" ".join(bads), n_bads=len(bads))


if __name__ == "__main__":
    R, S, B = [], [], []
    for s in SUBS:
        r, sv, b = run(s)
        R += r
        S += sv
        B.append(b)
        print(s, "done", flush=True)
    R, S = pd.DataFrame(R), pd.DataFrame(S)
    R.to_csv("check_R2_component_match.csv", index=False)
    S.to_csv("check_R2_component_match_survival.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(pd.DataFrame(B).to_string(index=False))
    print(R.round(3).to_string(index=False))
    tot = S.groupby(["sub", "choice", "excluded_ics"]).agg(n=("n", "sum"), kept=("kept", "sum")).reset_index()
    base = tot[tot.choice.str.startswith("(i) ")].set_index("sub").kept
    tot["pct_of_run1"] = (100 * tot.kept / tot["sub"].map(base)).round(1)
    print(tot.to_string(index=False))
    print(S.pivot_table(index=["sub", "choice"], columns=["condition", "cls"], values="kept").to_string())
