"""One-off check (decision from R0b): are ds003846 sub-12 Fp2, sub-14 Fp2 and sub-15 Fp1 dead?
Criterion: max |r| with the nearest neighbours (AF4/AF8 for Fp2, AF3/AF7 for Fp1) < 0.3
in every file. Signals as in R2: recording reference (FCz), notch 50/100 Hz, 1-45 Hz FIR, whole file.
Output: check_R2_dead_fp.csv"""
import sys
import mne
import numpy as np
import pandas as pd
sys.argv = sys.argv[:1]
import stepR2_preproc_ds003846 as P

mne.set_log_level("ERROR")
CASES = {"sub-12": ("Fp2", ["AF4", "AF8"]), "sub-14": ("Fp2", ["AF4", "AF8"]), "sub-15": ("Fp1", ["AF3", "AF7"])}
rows = []
for sub, (ch, nb) in CASES.items():
    for ses, p in P.files_of(sub):
        raw = mne.io.read_raw_brainvision(p, preload=True).pick([ch] + nb + ["Fp1" if ch == "Fp2" else "Fp2"])
        raw.notch_filter([50, 100]).filter(1.0, 45.0, fir_design="firwin")
        x = raw.get_data() * 1e6
        r = {f"r_{n}": np.corrcoef(x[0], x[i])[0, 1] for i, n in enumerate(raw.ch_names[1:], 1)}
        rows.append(dict(sub=sub, file=ses, channel=ch, sd_uv=x[0].std(), **r))
R = pd.DataFrame(rows)
R["max_abs_r_neighbours"] = R[[c for c in R if c.startswith("r_AF")]].abs().max(1)
R["dead"] = R.max_abs_r_neighbours < 0.3
R.to_csv("check_R2_dead_fp.csv", index=False)
print(R.round(3).to_string(index=False))
print(R.groupby("sub").dead.all().to_string())
