"""Export the trial masks used in the headset-constrained analyses (ds003702), one row per eligible trial.

Columns
  participant, manifest_index, session, trial_num, cue_sample : trial identity (as in the audit trial manifest)
  outer_fold        : outer test fold of the participant (GroupKFold, 10 folds, shuffled, seed 0)
  included          : participant included in the main analysis
  step4_kept        : both windows passed the full-montage artefact rules (Step 4)
  a2a3_post27       : both windows passed A2 (flat / non-finite) and A3 (peak-to-peak <= 150 uV) on all 27 posterior
                      candidate sites under headset conditions (CPz reference, filtering only)
  a2_all59          : both windows passed A2 on all 59 candidate sites under headset conditions
  shared_mask_C     : step4_kept & a2a3_post27 & included. The shared trial mask of the matched comparison
                      (step6r, step6p; Table III and Table S14): 9,267 trials
  common_set_CT     : step4_kept & a2_all59. The common trial set of the coverage analysis (step6s; Table S13)

Definitions are those of raw_common.py, step6r_matched_k.py and step6s_coverage.py. Needs step4_features.npz and the
headset-condition cache (cache/step6e/) written by steps 4 and 6e.
Output: trial_masks.csv
"""
import numpy as np, pandas as pd
import raw_common as RC

keep4 = RC.meta.keep.astype(bool).values
incl = RC.meta.included.astype(bool).values
post27 = RC.keep_rows(RC.POOL_POST)
all59 = ~RC.flat_t[:, RC.POOL_ALL].any(1)[RC.trial_row]
C = post27 & keep4 & incl                                   # as step6r_matched_k.py
CT = keep4 & all59                                          # as step6s_coverage.py
for m in (keep4, incl, post27, all59):
    assert (m[0::2] == m[1::2]).all()                       # every rule acts on whole trials (both windows)

t = RC.meta.iloc[0::2][["participant", "manifest_index", "session", "trial_num", "cue_sample"]].reset_index(drop=True)
t["outer_fold"] = RC.fold_all[0::2]
for name, m in [("included", incl), ("step4_kept", keep4), ("a2a3_post27", post27), ("a2_all59", all59),
                ("shared_mask_C", C), ("common_set_CT", CT)]:
    t[name] = m[0::2].astype(int)
assert len(t) == 10446 and t.shared_mask_C.sum() == 9267
t.to_csv(f"{RC.HERE}/trial_masks.csv", index=False)
print(f"{len(t)} eligible trials; shared mask C {t.shared_mask_C.sum()}; common set CT {t.common_set_CT.sum()}")
print(t.groupby("participant")[["shared_mask_C", "common_set_CT"]].sum().describe().loc[["min", "max"]].to_string())
