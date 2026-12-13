# Results summary

Balanced accuracy (BA) on held-out participants, in per cent. Values are the mean over participants, with the 95 % t interval in brackets. Chance is 50 %. All comparisons use the same participant-grouped split into ten folds. The last column of each table names the file in `ds003702/` that holds the values. Values here are rounded half up from the unrounded file values.

## 1. Main dataset (ds003702, 47 participants): full-montage pipeline

Pipeline: interpolation, average reference and ICA. Target: encoding vs maintenance window. Manuscript Table II and Fig. 2.

| Model | Channels (mean k) | BA | Random, same size | MI top-k, same size | Search time per fold (median, min) | File |
|---|---|---|---|---|---|---|
| B1, all 60 channels | 60 | 82.0 [79.5, 84.5] | – | – | – | `step5_summary.csv` |
| B2, Riemannian tangent space | 60 | 68.5 [65.8, 71.3] | – | – | – | `step5c_summary.csv` |
| B5, eye proxies only, before ICA | F7−F8, Fp2 | 85.2 [83.2, 87.2] | – | – | – | `step5_summary.csv` |
| B5, eye proxies only, after ICA | F7−F8, Fp2 | 64.9 [62.3, 67.5] | – | – | – | `step5_summary.csv` |
| SFS | 3.2 | 77.2 [74.5, 79.9] | 70.8 | 74.6 | 2.7 | `step6f_methods_summary.csv` |
| BGWO | 4.4 | 78.3 [75.8, 80.8] | 72.6 | 76.0 | 13.0 | `step6_per_participant.csv`, `step6c_matched.csv` |
| GA | 7.4 | 78.7 [76.0, 81.4] | 75.2 | 77.3 | 23.2 | `step6_per_participant.csv`, `step6c_matched.csv` |
| BPSO | 17.6 | 80.2 [77.5, 82.8] | 79.0 | 79.7 | 57.4 | `step6f_methods_summary.csv` |
| Layout, 14 sites (EPOC-style) | 14 | 79.1 [76.4, 81.8] | 78.2 (layout at 95th percentile) | 78.9 | – | `step6q_summary.csv` |
| Layout, 8 sites (Unicorn-style) | 8 | 79.0 [76.3, 81.7] | 75.7 (100th percentile) | 77.8 | – | `step6q_summary.csv` |
| Layout, 7 sites (DSI-7-style) | 7 | 72.2 [69.8, 74.6] | 75.0 (0th percentile) | 77.3 | – | `step6q_summary.csv` |

- **The choice of sites mattered.** SFS was above random subsets of the same size for 46 of 47 participants, and 2.7 points above MI-ranked subsets (Holm p < 10⁻⁴).
- **The searches differed mainly in subset size.** BGWO, GA and BPSO were 1.1, 1.5 and 2.9 points above SFS, with 1.2, 4.2 and 14.4 more channels. The held-out objective also charges for channels. On it, BGWO and GA did not differ detectably from SFS (Holm p = 0.26 and 0.47), and BPSO was worse (p = 0.013). `step6k_vs_sfs.csv`
- **SFS returned the most stable sites across folds:** Kuncheva index 0.55, against 0.34 for BGWO, 0.30 for GA and 0.12 for BPSO. `step6f_methods_summary.csv`, `step6c_stability.csv`
- **CPz, the dataset's recording reference, was selected by SFS in 9 of 10 folds.** `step6f_runs.csv`
- **Fixed layouts matched the searches.**
  - The 14- and 8-site layouts did not differ detectably from BGWO or GA (Holm p = 0.93).
  - Against SFS, the 14-site layout gave Holm p = 0.052 and the 8-site layout p = 0.013.
  - The 7-site layout was 2.8 points below random subsets of its size (Holm p = 1.5 × 10⁻⁵).

  `step6q_tests.csv`

## 2. Main dataset: headset recording conditions

Headset conditions: recording reference CPz and filtering only (no interpolation, average reference or ICA). CPz is never a candidate. In the eye-regressed column, every feature is regressed on the pre-ICA eye-proxy features (F7−F8, Fp2). Trials: trials kept by the subset's own artefact rules, out of 10,446 eligible. Manuscript Table III, Fig. 1c and Fig. 4.

| Subsets | Mean k | BA | Eye-regressed BA | Trials | File |
|---|---|---|---|---|---|
| SFS subsets transferred (CPz removed) | 2.3 | 75.1 [72.1, 78.0] | 61.6 [58.7, 64.6] | 10,311 | `step6l_summary.csv`, `step6o_summary.csv` |
| BGWO subsets transferred | – | 76.8 [74.1, 79.6] | 61.6 [58.7, 64.5] | 10,374 | `step6m_summary.csv` |
| GA subsets transferred | – | 80.2 [77.5, 82.9] | 62.3 [59.6, 64.9] | 9,080 | `step6m_summary.csv` |
| SFS re-selected, 27 posterior candidates | 3.9 | 79.4 [77.1, 81.7] | 59.9 [57.2, 62.6] | 10,346 | `step6n_summary.csv`, `step6o_summary.csv` |
| Random, same size, 27 posterior candidates | 3.9 | 76.6 [74.2, 79.0] | – | – | `step6n_summary.csv` |
| MI top-k, same size, 27 posterior candidates | 3.9 | 77.8 [75.5, 80.1] | – | – | `step6n_summary.csv` |
| All 27 posterior candidates | 27 | 82.2 [79.9, 84.5] | – | 9,526 | `step6n_summary.csv` |
| SFS re-selected, 59 candidates | 4.9 | 84.8 [82.7, 86.9] | 62.9 [60.4, 65.4] | 8,577 | `step6n_summary.csv`, `step6o_summary.csv` |
| All 59 candidates | 59 | 88.0 [86.0, 90.1] | – | 5,607 | `step6n_summary.csv` |
| Layout, 14 sites (EPOC-style) | 14 | 86.1 [84.0, 88.2] | 63.5 [60.5, 66.6] | 7,699 | `step6q_summary.csv` |
| Layout, 8 sites (Unicorn-style) | 8 | 83.3 [80.9, 85.7] | 62.0 [59.5, 64.4] | 9,946 | `step6q_summary.csv` |
| Layout, 7 sites (DSI-7-style) | 7 | 79.1 [76.9, 81.3] | 58.9 [56.4, 61.5] | 10,042 | `step6q_summary.csv` |

**Matched comparison.** Both conditions use SFS to select exactly k of the same 27 posterior sites. Transfer selects on full-montage features; re-selection selects on headset features. Both decoders are refitted and tested on headset features of the same 9,267 trials (the shared mask `shared_mask_C` in `ds003702/trial_masks.csv`). Files: `step6r_summary.csv`, `step6r_tests.csv`, `step6s_intervals.csv`.

| k | Re-selection | Transfer | Re-selection − transfer, points [paired 95 % CI] | Participants higher / lower | Holm p | Folds positive |
|---|---|---|---|---|---|---|
| 3 | 79.5 [77.1, 81.9] | 75.8 [72.9, 78.6] | +3.7 [1.8, 5.7] | 37 / 10 | 1.6 × 10⁻⁴ | 10 of 10 |
| 4 | 80.5 [78.1, 82.9] | 76.3 [73.5, 79.1] | +4.1 [2.1, 6.1] | 36 / 11 | 2.2 × 10⁻⁵ | 10 of 10 |

- **Re-selection beat the baselines; transfer did not.**
  - Re-selection was above random subsets of the same size by 4.0 and 3.6 points, and above MI top-k by 2.1 and 2.4 points (Holm p ≤ 0.0013).
  - Transfer was +0.3 and −0.5 points from random (Holm p = 0.61).
  - Testing the transferred subsets on headset rather than full-montage features cost 1.9 and 1.4 points (p = 0.007 and 0.068).
- **After eye-proxy regression, re-selection minus transfer was −1.3 and −0.7 points** (descriptive).
- **The two conditions selected different sites.** They share at most one channel in any fold. CP6 appears in every re-selection fold. PO6 and P1 dominate the transfer subsets. `step6r_runs.csv`
- **Fixed-size metaheuristics.** BGWO, GA and BPSO were forced to choose exactly k of the same 27 sites, with random repair after every operator (manuscript Section III-B; Table S14). `step6p_summary.csv`, `step6p_tests.csv`
  - k = 3: BA 79.8–79.9 %, +0.32 to +0.42 points from SFS (Holm p = 0.58).
  - k = 4: BA 79.3–79.7 %, −0.75 to −1.14 points from SFS (Holm p = 0.0058, 0.023 and 0.080).
  - The metaheuristics reached a lower inner objective than SFS in 6–8 of 10 folds.
  - Cost: 210–862 unique evaluations and 6.5–24.8 min per fold, against 102 evaluations and 1.7 min for SFS.
- **With 59 candidates, SFS chose FT8, F7 and Fz in every fold.** Removing the frontal sites from those subsets lowered BA to 74.8 %. `step6n_runs.csv`, `step6o_summary.csv`
- **Eye-proxy regression lowered every headset decoder to 58.9–63.5 %.**
  - Posterior re-selection fell from 79.4 to 59.9 % (−19.6 [−21.6, −17.5] points; lower in all ten folds).
  - The decoding therefore depends on variance shared with the frontal eye proxies. These data cannot separate ocular from neural sources.
  - After regression, the 14-site layout was 3.7 points above posterior re-selection (Holm p = 0.0084).
- **Calibration length.** Standardising each participant's features from their first 20 trials, instead of all trials, cost the default BGWO subsets 0.7 points and the full montage 2.2 points. `step6h_calibration.csv`
- **Coverage.** Trial counts for every condition, and accuracies re-scored on the 9,446-trial common set (`common_set_CT` in `trial_masks.csv`), are in `step6s_coverage.csv` and `step6s_common_trials.csv` (Table S13).

## 3. Replication (SFS only)

Source: `replication/REPLICATION_RESULTS.md`, which reports values as proportions to four decimals. Manuscript Table IV.

| Dataset | n | Target | All channels | SFS | Random, same size | MI top-k |
|---|---|---|---|---|---|---|
| ds003846 (reference FCz) | 19 | mismatch vs match, [0, 0.5) s after first touch | 0.7486 | 0.7498 | 0.6409 | 0.7438 |
| VR-HAND (reference CPz) | 20 | rest vs active hand interaction | 0.8919 | 0.8606 | 0.8365 | 0.8298 |

| Finding in ds003702 | ds003846 | VR-HAND |
|---|---|---|
| SFS beats random subsets of the same size | yes: +0.1088, 18 of 19 higher, Holm p 2.3 × 10⁻⁵ | no: +0.0241, 14 of 20 higher, Holm p 0.11 |
| SFS beats MI-ranked subsets | no: +0.0060, Holm p 0.80 | no: +0.0308, Holm p 0.057 |
| Full-montage selection picks the reference | partly: FCz alone in 3 of 10 folds | no: CPz in 0 of 10 folds |
| Transfer to headset conditions loses, re-selection recovers | only through the 6 participants whose transferred subset was empty | no loss, no gain |
| Large drop under eye-proxy regression | no | yes (about 0.2); the decoding depends on variance shared with the frontal eye proxies |

- **ds003846, feature set chosen inside the outer training folds** (`stepR8_summary.csv`, `stepR8_tests.csv`): the same set was chosen in every fold, and SFS was unchanged at 0.7498.
- **ds003846, movement-only control** (Table S16):
  - Five hand-movement variables decoded the target at 0.8768 [0.8505, 0.9030].
  - EEG on the same trials reached 0.7544.
  - Every EEG model was below the movement-only model (Holm p ≤ 6.6 × 10⁻⁴).

The rules changed or added after the replication protocol was declared are listed in the report with their reasons. They are §12A–§12M of [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).
