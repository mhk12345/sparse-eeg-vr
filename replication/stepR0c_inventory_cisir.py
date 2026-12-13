"""Step R0c - inventory of the internal VR-HAND hand-interaction data (EEG_Data2).

Source: the VR-HAND archive (path in the environment variable CISIR_ZIP), extracted unchanged into
./cache/cisir/ (the zip itself is never modified). Re-extracts if the cache is missing.
Headers, EEGLAB history and events only; the one signal statistic is the raw SD of the EOG, M1 and M2 channels
(non-flat check for the live-EOG criterion of §12B). No filtering, no classification.

Outputs: stepR0c_files.csv, stepR0c_cues.csv, stepR0c_counts.csv, stepR0c_run.log
"""
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

mne.set_log_level("ERROR")
# The VR-HAND data are not public (available from the data owners on request). Set CISIR_ZIP to the archive.
ZIP = Path(os.environ.get("CISIR_ZIP", "EEG_Data2.zip"))
OUT = Path(__file__).resolve().parent
CACHE = OUT / "cache" / "cisir"
ROOT = CACHE / "EEG_Data2" / "EEG_Data2"
CUE_CODES = ["11", "12", "13", "21", "22", "23"]
LOG = open(OUT / "stepR0c_run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


if not ROOT.exists():
    with zipfile.ZipFile(ZIP) as z:
        for i in z.infolist():
            assert ".." not in i.filename and not i.filename.startswith("/")
            z.extract(i, CACHE)

subs = sorted(p.name for p in ROOT.glob("P*") if p.is_dir())
log("participants:", len(subs), subs)

file_rows, cue_rows = [], []
ref_ch = None
for s in subs:
    for f in sorted((ROOT / s).glob("*.set")):
        m = sio.loadmat(f, squeeze_me=True, struct_as_record=False, variable_names=["EEG"])
        E = m["EEG"]
        hist = str(E.history)
        kind = "continuous" if "RawCon" in f.name else "epoched"
        if kind == "continuous":
            raw = mne.io.read_raw_eeglab(f, preload=True)
            sf, ch, n = raw.info["sfreq"], raw.ch_names, raw.n_times
            ann = raw.annotations
            desc = np.array(ann.description)
            on = np.array(ann.onset)
            x = raw.get_data(picks=["EOG", "M1", "M2"]) * 1e6
            sds = x.std(1)
            n_ep = 1
            # cue timing
            cues = np.where(np.isin(desc, CUE_CODES))[0]
            rests = on[desc == "10"]
            for i in cues:
                t = on[i]
                prev_rest = rests[rests < t]
                next_rest = rests[rests > t]
                later = on[(on > t) & ~np.isin(desc, ["4", "5"])]
                first4 = on[(on > t) & (desc == "4")]
                first5 = on[(on > t) & (desc == "5")]
                nxt_cue = on[(on > t) & np.isin(desc, CUE_CODES)]
                cue_rows.append(dict(
                    sub=s, file=f.name, side=f.name.split("RawCon")[1].replace(".set", ""), cue=desc[i], onset=t,
                    rest_to_cue_s=t - prev_rest[-1] if len(prev_rest) else np.nan,
                    cue_to_next_rest_s=next_rest[0] - t if len(next_rest) else np.nan,
                    cue_to_first4_s=first4[0] - t if len(first4) else np.nan,
                    cue_to_first5_s=first5[0] - t if len(first5) else np.nan,
                    cue_to_next_cue_s=nxt_cue[0] - t if len(nxt_cue) else np.nan,
                    cue_to_end_s=n / sf - t))
            counts = Counter(desc)
        else:
            ep = mne.read_epochs_eeglab(f)
            sf, ch, n = ep.info["sfreq"], ep.ch_names, len(ep.times)
            x = ep.get_data(picks=["EOG", "M1", "M2"]) * 1e6
            sds = x.transpose(1, 0, 2).reshape(3, -1).std(1)
            n_ep = len(ep)
            counts = Counter()
            ev = E.event if np.ndim(E.event) else [E.event]
            for e in ev:
                counts[str(e.type)] += 1
        if ref_ch is None:
            ref_ch = ch
        file_rows.append(dict(
            sub=s, file=f.name, kind=kind, sfreq=sf, n_channels=len(ch), same_channels=ch == ref_ch,
            n_epochs=n_ep, n_samples_per_epoch=n, duration_s=n / sf, eeglab_ref=str(E.ref),
            hist_highpass=bool(re.search(r"locutoff", hist)),
            hist_lowpass=bool(re.search(r"hicutoff", hist)),
            hist_reref=bool(re.search(r"pop_reref", hist)),
            hist_ica=bool(re.search(r"runica|pop_subcomp|iclabel", hist, re.I)),
            hist_interp=bool(re.search(r"interp", hist)),
            hist_resample=bool(re.search(r"resample", hist)),
            hist_select=bool(re.search(r"pop_select", hist)),
            hist_rej=bool(re.search(r"rej", hist)),
            sd_EOG_uv=sds[0], sd_M1_uv=sds[1], sd_M2_uv=sds[2],
            markers=";".join(f"{k}:{v}" for k, v in sorted(counts.items(), key=lambda kv: kv[0]))))

F = pd.DataFrame(file_rows)
C = pd.DataFrame(cue_rows)
F.to_csv(OUT / "stepR0c_files.csv", index=False)
C.to_csv(OUT / "stepR0c_cues.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)

log("\nchannels (first file):", len(ref_ch), ref_ch)
log("all files same channel list:", F.same_channels.all(), "| sfreq:", F.sfreq.unique(),
    "| EEGLAB ref field:", F.eeglab_ref.unique())
for c in ["hist_highpass", "hist_lowpass", "hist_reref", "hist_ica", "hist_interp", "hist_resample",
          "hist_select", "hist_rej"]:
    log(f"{c}: {int(F[c].sum())}/{len(F)} files")
log("\nfiles per kind:", F.kind.value_counts().to_dict())
log("epoched files: epochs per file", F[F.kind == "epoched"].n_epochs.value_counts().to_dict(),
    "| samples per epoch", F[F.kind == "epoched"].n_samples_per_epoch.unique())
log("\ncontinuous files:")
log(F[F.kind == "continuous"][["sub", "file", "duration_s", "sd_EOG_uv", "sd_M1_uv", "sd_M2_uv", "markers"]]
    .to_string(index=False))
log("\nEOG/M1/M2 raw SD (uV) over all files: min", F[["sd_EOG_uv", "sd_M1_uv", "sd_M2_uv"]].min().round(2).to_dict(),
    "max", F[["sd_EOG_uv", "sd_M1_uv", "sd_M2_uv"]].max().round(2).to_dict())
log("files with EOG SD < 0.1 uV:", int((F.sd_EOG_uv < 0.1).sum()))
F["eog_flat"] = F.sd_EOG_uv < 0.1
pe = F.groupby("sub").eog_flat.agg(["sum", "size"])
log("EOG flat files per participant (flat/total):", {k: f"{r['sum']}/{r['size']}" for k, r in pe.iterrows()})
live = sorted(pe.index[pe["sum"] == 0]); dead = sorted(pe.index[pe["sum"] == pe["size"]])
log(f"participants with live EOG in every file: {len(live)} {live}")
log(f"participants with flat EOG in every file: {len(dead)} {dead}")
log("participants with mixed EOG:", sorted(set(pe.index) - set(live) - set(dead)))
log("participants with M1 or M2 SD > 500 uV in a continuous file:",
    sorted(F[(F.kind == "continuous") & ((F.sd_M1_uv > 500) | (F.sd_M2_uv > 500))]["sub"].unique()))

cnt = C.pivot_table(index="sub", columns=["side", "cue"], values="onset", aggfunc="size", fill_value=0)
cnt.to_csv(OUT / "stepR0c_counts.csv")
log("\ncues per participant x side x cue code (continuous files):")
log(cnt.to_string())
log("total cues:", len(C))
ep = F[F.kind == "epoched"]
log("total epochs in E-files:", int(ep.n_epochs.sum()))
log("\ntiming per cue (s):")
log(C[["rest_to_cue_s", "cue_to_next_rest_s", "cue_to_first4_s", "cue_to_first5_s", "cue_to_next_cue_s",
       "cue_to_end_s"]].describe(percentiles=[0.01, 0.05, 0.5]).round(3).to_string())
log("cues with no preceding rest marker:", int(C.rest_to_cue_s.isna().sum()))
log("cues where rest->cue < 3.0 s (rest window 10+1..+3 s would reach the cue):", int((C.rest_to_cue_s < 3.0).sum()))
log("cues where first marker 4 comes before cue+2.5 s:", int((C.cue_to_first4_s < 2.5).sum()),
    "| before cue+0.5 s:", int((C.cue_to_first4_s < 0.5).sum()))
log("cue order per file (first 12):")
for (s, f), g in C.groupby(["sub", "file"]):
    log(f"  {s} {f}: {' '.join(g.cue.values[:12])} ...")
    if s != subs[0]:
        break
LOG.close()
