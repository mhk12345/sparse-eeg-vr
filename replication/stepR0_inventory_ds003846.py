"""Step R0 - inventory of OpenNeuro ds003846 v2.0.2 (Prediction Error).

Reads headers, sidecars and events.tsv only. No signal processing.
Raw data are read in place and never modified.

Outputs (project folder):
  stepR0_recordings.csv      one row per participant x session file
  stepR0_channels.csv        channel name/type per file, plus consistency flag
  stepR0_trials.csv          one row per trial (first touch per trial_nr), all sessions
  stepR0_counts.csv          trials per participant x condition x class
  stepR0_blocks.csv          block:start / block:end markers per file
  stepR0_touch_dupes.csv     how duplicate box:touched markers relate to each other
  stepR0_run.log
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Root of OpenNeuro ds003846 v2.0.2 (folders sub-02 ...). Set DS003846_ROOT or place it in ./data/ds003846.
ROOT = Path(os.environ.get("DS003846_ROOT", Path(__file__).resolve().parent / "data" / "ds003846"))
OUT = Path(__file__).resolve().parent
LOG = open(OUT / "stepR0_run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()


def parse_value(v):
    d = {}
    for part in str(v).split(";"):
        if ":" in part:
            k, val = part.split(":", 1)
            d[k.strip()] = val.strip()
    return d


def read_vhdr(p):
    txt = p.read_text(errors="replace")
    nch = int(re.search(r"NumberOfChannels=(\d+)", txt).group(1))
    si = float(re.search(r"SamplingInterval=([\d.]+)", txt).group(1))
    fmt = re.search(r"BinaryFormat=(\w+)", txt).group(1)
    return nch, si, fmt


parts = pd.read_csv(ROOT / "participants.tsv", sep="\t")
log("participants.tsv rows:", len(parts), list(parts.participant_id))
subs_on_disk = sorted(p.name for p in ROOT.glob("sub-*") if p.is_dir())
log("sub-* folders on disk:", len(subs_on_disk), subs_on_disk)
log("in tsv not on disk:", sorted(set(parts.participant_id) - set(subs_on_disk)))
log("on disk not in tsv:", sorted(set(subs_on_disk) - set(parts.participant_id)))

rec_rows, ch_rows, trial_rows, block_rows, dupe_rows = [], [], [], [], []
ref_chlist = None

for sub in subs_on_disk:
    for sesdir in sorted((ROOT / sub).glob("ses-*")):
        ses = sesdir.name.replace("ses-", "")
        eeg = sesdir / "eeg"
        stem = f"{sub}_ses-{ses}_task-PredictionError"
        js = json.loads((eeg / f"{stem}_eeg.json").read_text())
        nch, si_us, fmt = read_vhdr(eeg / f"{stem}_eeg.vhdr")
        eeg_bytes = (eeg / f"{stem}_eeg.eeg").stat().st_size
        bps = 4 if fmt == "IEEE_FLOAT_32" else 2
        n_samp = eeg_bytes // (bps * nch)
        ch = pd.read_csv(eeg / f"{stem}_channels.tsv", sep="\t")
        chlist = list(zip(ch["name"], ch["type"]))
        if ref_chlist is None:
            ref_chlist = chlist
        same = chlist == ref_chlist
        for i, (n, t) in enumerate(chlist):
            ch_rows.append(dict(sub=sub, ses=ses, idx=i + 1, name=n, type=t))
        mot = sorted(p.name for p in (sesdir / "motion").glob("*_motion.tsv")) if (sesdir / "motion").exists() else []
        mot_fs = []
        for m in mot:
            mj = json.loads((sesdir / "motion" / m.replace("_motion.tsv", "_motion.json")).read_text())
            mot_fs.append(f'{mj.get("TrackingSystemName")}:{mj.get("SamplingFrequencyEffective")}')

        ev = pd.read_csv(eeg / f"{stem}_events.tsv", sep="\t")
        # blocks
        for _, r in ev[ev["type"].isin(["block:start", "block:end"])].iterrows():
            d = parse_value(r["value"])
            block_rows.append(dict(sub=sub, ses=ses, type=r["type"], onset=r["onset"],
                                   blockNr=d.get("currentBlockNr"), condition=d.get("condition"),
                                   training=d.get("training")))
        # trials
        sp = ev[ev["type"] == "box:spawned"].copy()
        to = ev[ev["type"] == "box:touched"].copy()
        sp["d"] = sp["value"].map(parse_value)
        to["d"] = to["value"].map(parse_value)
        sp["trial_nr"] = sp["d"].map(lambda d: int(d["trial_nr"]))
        to["trial_nr"] = to["d"].map(lambda d: int(d["trial_nr"]))
        # duplicate touches per trial
        g = to.groupby("trial_nr")
        for tn, grp in g:
            if len(grp) > 1:
                dupe_rows.append(dict(sub=sub, ses=ses, trial_nr=tn, n_touch=len(grp),
                                      max_sample_diff=int(grp["sample"].max() - grp["sample"].min()),
                                      keys="|".join(sorted(set(k for d in grp["d"] for k in d)))))
        first_touch = to.sort_values("sample").groupby("trial_nr").first()
        spawn_first = sp.sort_values("sample").groupby("trial_nr").first()
        n_dup_spawn = int((sp.groupby("trial_nr").size() > 1).sum())
        # all event samples sorted, to find the next spawn after each touch
        spawn_samples = np.sort(sp["sample"].values)
        feedback_off = ev[ev["value"].astype(str).str.startswith("visualFeedback:off")]["sample"].values
        feedback_off = np.sort(feedback_off)
        # assign block number from block:start markers preceding the trial
        bs = ev[ev["type"] == "block:start"][["sample", "value"]].sort_values("sample")
        bs_samples = bs["sample"].values
        bs_nr = [parse_value(v).get("currentBlockNr") for v in bs["value"]]
        for tn, r in first_touch.iterrows():
            d = r["d"]
            s = int(r["sample"])
            nxt = spawn_samples[spawn_samples > s]
            nxt_off = feedback_off[feedback_off > s]
            k = np.searchsorted(bs_samples, s, side="right") - 1
            trial_rows.append(dict(
                sub=sub, ses=ses, trial_nr=tn,
                condition=d.get("condition"), cls=d.get("normal_or_conflict"),
                cube=d.get("cube", "").split(" ")[0],
                touch_sample=s, touch_onset=r["onset"],
                spawn_sample=int(spawn_first.loc[tn, "sample"]) if tn in spawn_first.index else np.nan,
                reaction_time=float(d["reaction_time"]) if "reaction_time" in d else np.nan,
                next_spawn_gap_s=(nxt[0] - s) / 500.0 if len(nxt) else np.nan,
                feedback_off_gap_s=(nxt_off[0] - s) / 500.0 if len(nxt_off) else np.nan,
                block_nr=bs_nr[k] if k >= 0 else None,
                samples_after_touch=n_samp - s,
            ))
        rec_rows.append(dict(
            sub=sub, ses=ses, n_channels_vhdr=nch, sampling_interval_us=si_us,
            sfreq_json=js.get("SamplingFrequency"), ref=js.get("EEGReference"),
            ground=js.get("EEGGround"), eeg_count=js.get("EEGChannelCount"),
            eog_count=js.get("EOGChannelCount"), cap=js.get("CapManufacturersModelName"),
            amp=js.get("ManufacturersModelName"), duration_s=js.get("RecordingDuration"),
            n_samples=n_samp, n_spawned=len(sp), n_touched_markers=len(to),
            n_trials=len(first_touch), n_trials_with_dup_spawn=n_dup_spawn,
            same_channels_as_first=same, motion_files=";".join(mot_fs),
        ))

rec = pd.DataFrame(rec_rows)
chs = pd.DataFrame(ch_rows)
tr = pd.DataFrame(trial_rows)
blk = pd.DataFrame(block_rows)
dup = pd.DataFrame(dupe_rows)
rec.to_csv(OUT / "stepR0_recordings.csv", index=False)
chs.to_csv(OUT / "stepR0_channels.csv", index=False)
tr.to_csv(OUT / "stepR0_trials.csv", index=False)
blk.to_csv(OUT / "stepR0_blocks.csv", index=False)
dup.to_csv(OUT / "stepR0_touch_dupes.csv", index=False)

pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
log("\n== recordings ==")
log(rec.drop(columns=["cap", "amp", "motion_files"]).to_string(index=False))
log("\nunique ref:", rec.ref.unique(), "ground:", rec.ground.unique(),
    "sfreq_json:", rec.sfreq_json.unique(), "interval_us:", rec.sampling_interval_us.unique(),
    "nch:", rec.n_channels_vhdr.unique(), "same channel list everywhere:", rec.same_channels_as_first.all())
log("motion streams (first file):", rec.motion_files.iloc[0])
log("\n== channel types (first file) ==")
first = chs[(chs["sub"] == rec["sub"].iloc[0]) & (chs.ses == rec.ses.iloc[0])]
log(first.groupby("type")["name"].apply(list).to_string())
log("FCz present as a channel:", "FCz" in set(first.name))

log("\n== duplicate touch markers ==")
if len(dup):
    log(dup.groupby(["ses", "n_touch"]).agg(n=("trial_nr", "size"),
                                             max_sample_diff=("max_sample_diff", "max")).to_string())

counts = tr.pivot_table(index=["sub"], columns=["ses", "cls"], values="trial_nr",
                        aggfunc="size", fill_value=0)
counts.to_csv(OUT / "stepR0_counts.csv")
log("\n== trials per participant x session x class (first touch per trial_nr) ==")
log(counts.to_string())
log("\ncondition label vs session folder:")
log(pd.crosstab(tr.ses, tr.condition).to_string())
log("\ntotals per session x class:")
log(pd.crosstab(tr.ses, tr.cls, margins=True).to_string())
log("\nconflict share per session:", (tr.groupby("ses")["cls"].apply(lambda s: (s == "conflict").mean())).round(4).to_dict())

log("\n== timing after touch (s) ==")
for col in ["next_spawn_gap_s", "feedback_off_gap_s", "reaction_time"]:
    log(col, tr.groupby("ses")[col].describe(percentiles=[0.001, 0.01, 0.5]).to_string())
log("trials with next spawn < 0.5 s after touch:", int((tr.next_spawn_gap_s < 0.5).sum()))
log("trials with < 250 samples left in file after touch:", int((tr.samples_after_touch < 250).sum()))

log("\n== blocks ==")
log(blk.groupby(["ses", "type", "training"]).size().to_string())
bpf = blk[blk.type == "block:start"].groupby(["sub", "ses"]).size()
log("block:start per file:", bpf.value_counts().to_dict())
log("trials per block_nr per session:")
log(pd.crosstab([tr.ses], tr.block_nr).to_string())

order = parts.set_index("participant_id")[["block_1", "block_2", "block_3"]]
log("\n== session order (participants.tsv) ==")
log(order.astype(str).agg(" -> ".join, axis=1).value_counts().to_string())
LOG.close()
