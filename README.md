# Sparse EEG montage selection for VR headsets

Code and derived results for the study *Sparse EEG Montage Selection for Virtual Reality Headsets: Sequential Forward Selection versus Binary Metaheuristics under Headset Recording Constraints*.

The study asks how few EEG channels a VR headset needs, and whether the way they are chosen matters. It compares sequential forward selection (SFS) with three binary metaheuristics: grey wolf optimisation (BGWO), a genetic algorithm (GA) and particle swarm optimisation (BPSO). Each method decodes two task phases in held-out participants. The analyses:

- compare the chosen sites with random and mutual-information (MI) subsets of the same size and with fixed commercial-style layouts;
- repeat the selection under headset recording conditions, including a matched comparison at three and four channels on a shared trial mask;
- test how much of the result survives eye-signal controls;
- replicate the SFS analyses on two further VR datasets.

A summary of every reported result is in [RESULTS.md](RESULTS.md). The analysis plan, with every analysis decision and rule, is in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Datasets

| Dataset | Use | Participants | Contrast | Access |
|---|---|---|---|---|
| OpenNeuro [ds003702](https://openneuro.org/datasets/ds003702) v1.0.2 (Social Memory Cuing) | main analysis | 47 | encoding vs maintenance window | public |
| OpenNeuro [ds003846](https://openneuro.org/datasets/ds003846/versions/2.0.2) v2.0.2 (visuo-haptic prediction error) | replication | 19 | mismatch vs match at first touch | public |
| VR-HAND (VR hand-interaction dataset) | replication | 20 | rest vs active hand interaction | not public; available from the data owners on reasonable request |

This repository contains no raw EEG. For VR-HAND, only derived results are included. In file names, code and result files, VR-HAND is identified as `cisir`.

## Repository layout

```
ANALYSIS_PLAN.md   analysis plan: windows, artefact rules, objective, statistics, and every later amendment (§9a–§9n, §12)
RESULTS.md         summary of the reported results, with the file each number comes from
ds003702/          main analysis: scripts, every result file, the trial masks and the audit tables
replication/       replication on ds003846 and VR-HAND: scripts, result files and the full report
paper_figures/     LaTeX/TikZ source of every figure (Fig1–Fig5, FigS1–FigS7), the plotted data (data/) and the PDFs (pdf/)
requirements.txt   Python packages, with the versions used
```

## Main analysis (`ds003702/`)

Run the scripts from inside `ds003702/` in the order below. Each step reads the outputs of the earlier steps from the same folder. Intermediate arrays, including the feature file `step4_features.npz`, are written to the folder or to `ds003702/cache/` and are not included. Table and figure numbers refer to the manuscript (Tables I–VI, Figs. 1–5) and its supplementary material (Tables S1–S19, Figs. S1–S7).

| Step | Script | Main outputs | Used in |
|---|---|---|---|
| 3 | `step3_check_windows.py` | `step3_*.csv` | window and artefact checks (Section S2) |
| 4 | `step4_features.py` | `step4_preprocessing_log.csv`, feature arrays | full-montage preprocessing; Table I, Table S3 |
| 5 | `step5_baselines.py`, `step5_report_table.py` | `step5_summary.csv`, `step5_per_participant.csv`, `step5_subset_curves.csv.gz` | baselines B1–B5; Table II, Fig. 2, Table S7 |
| 5b | `step5b_controls.py` | `step5b_*.csv` | all-channel ocular and frontal controls; Fig. S5, Table S8 |
| 5c | `step5c_riemann_lowC.py` | `step5c_*.csv` | B2 with the lower regularisation grid (reported B2) |
| 5d | `step5d_posterior_reref.py` | `step5d_*.csv` | posterior re-referencing controls; Fig. S5, Table S8 |
| 6 | `step6_selection.py` (`step6_timing.py` pre-check) | `step6_runs.csv`, `step6_per_participant.csv`, `step6_convergence.csv` | BGWO and GA, all weight settings; Fig. S4 |
| 6b | `step6b_summary.py` | `step6_summary.csv`, `step6_comparisons*.csv`, `step6_channel_counts.csv` | Table II, Tables S5 and S6 |
| 6c | `step6c_controls.py` | `step6c_*.csv` | same-size random and MI controls, site stability; Fig. S2, Table S9 |
| 6e | `step6e_raw_reference.py` | `step6e_*.csv` | BGWO and GA subsets under headset conditions; Table III |
| 6f | `step6f_search.py`, `step6f_analysis.py` | `step6f_*.csv` | SFS and BPSO; extra seeds for BGWO and GA; Table II, Fig. S7, Table S2, Fig. S3 |
| 6g | `step6g_ablation.py` | `step6g_*.csv` | channel ablation and activation patterns; Fig. S6 |
| 6h | `step6h_calibration.py` | `step6h_*.csv` | calibration length; Table S10 |
| 6i | `step6i_timing.py` | `step6i_*.csv` | search and inference time |
| 6j | `step6j_effect_sizes.py` | `*_with_r.csv` | rank-biserial effect sizes |
| 6k | `step6k_vs_sfs.py` | `step6k_vs_sfs.csv` | searches compared with SFS; Table S2 |
| 6l | `step6l_sfs_raw_reference.py` | `step6l_*.csv` | SFS subsets under headset conditions; Table III |
| 6m | `step6m_raw_controls.py` | `step6m_*.csv` | eye-proxy regression and frontal removal on transferred subsets; Table III |
| 6n | `step6n_raw_sfs.py` | `step6n_*.csv` | SFS re-selected under headset conditions; Table III, Fig. 3, Tables S11–S12 |
| 6o | `step6o_eogreg_native_sfs.py` | `step6o_*.csv` | eye-proxy regression on the re-selected subsets; Table III |
| 6q | `step6q_layouts.py` | `step6q_*.csv` | fixed commercial-style layouts (14, 8 and 7 sites); Tables II and III |
| 6r | `step6r_matched_k.py` | `step6r_*.csv` | matched comparison at k = 3 and 4 on the shared trial mask (transfer vs re-selection); Table III, Fig. 1c |
| 6p | `step6p_fixedk.py` | `step6p_*.csv` | BGWO, GA and BPSO forced to exactly k sites, compared with SFS; Table S14 |
| 6s | `step6s_coverage.py` | `step6s_*.csv` | coverage, common-trial accuracy, paired intervals, trial-count sensitivity; Table S13, Table S15 |
| 6t | `step6t/` (run `step6t_features.py`, `step6t_reproduce_6r.py`, `step6t_partitions.py`, `step6t_eye_amplitude.py`, `step6t_summary.py`, `step6t_benefits.py`, in this order) | `step6t/step6t_*.csv`, `step6t_eye_plus_eeg.csv.gz` | post hoc: matched comparison over 20 partitions, by preprocessing step and by eye-proxy amplitude; EEG added to eye signals; correct decisions per recorded window; Table IV, Fig. 4, Tables S17 to S19 |
| – | `export_trial_masks.py` | `trial_masks.csv` | trial masks (see below) |
| 8 | `step8_figures.py` | PNG figures | working figures (the manuscript figures are in `paper_figures/`) |

`paper_figures/make_fig1_pipeline.py` writes Fig. 1 from `paper_figures/data/fig1_data.json`: the filtered and cleaned signals, removed ICA maps, features and covariance of participant sub-01 (one trial for the signals and features), the outer folds and the sites selected in fold 0.

Step 6t was added after the results of step 6r were known and is post hoc. `step6t_features.py` downloads each recording from OpenNeuro, writes the features to `step6t/features/` (or to `STEP6T_FEATURES`) and deletes the recording. `step6t_reproduce_6r.py` checks that the same sites are selected as in step 6r.

Run step 6q before 6r, 6r before 6p, and the replication steps before 6s, which also reads the replication results. `check_eog_slot.py` and `check_bip_sub01.py` are descriptive checks of the raw EOG channel (§9j of the analysis plan).

Shared modules:

- `stats_common.py`: shared statistics (t intervals, Holm correction, Wilcoxon tests with matched-pairs rank-biserial r and a tie tolerance of 1e-9, the Kuncheva index).
- `raw_common.py`: loads the headset-condition features, the outer folds and the artefact rules used by steps 6m–6s.

### Trial masks

`ds003702/trial_masks.csv` has one row per eligible trial (10,446). Each row gives the outer test fold and a 0/1 flag for each trial rule:

- `step4_kept`: full-montage artefact rules;
- `a2a3_post27`: headset-condition flat and amplitude rules on the 27 posterior candidates;
- `a2_all59`: headset-condition flat rule on all 59 candidates.

Two masks are built from these flags:

- `shared_mask_C`: the 9,267 trials on which both conditions of the matched comparison and the fixed-size searches were selected, refitted and tested (steps 6r and 6p);
- `common_set_CT`: the 9,446-trial common set of the coverage analysis (step 6s).

The per-fold selected sites are in the `*_runs.csv` files. The per-participant paired scores are in the `*_per_participant.csv` files.

### Search settings

All searches minimise `F = (1 - BA) + 0.05·k/60 + 0.5·max(0, BA_ses - 0.5)` on the outer-training participants, using an inner participant-grouped 5-fold split.

- BGWO, GA and BPSO: population 20, 50 iterations (1,000 evaluations per outer fold; operator settings in Table S1), random generator `default_rng(fold)`.
- SFS: forward from the empty set, adding the channel that lowers F most; it stops when no addition strictly lowers F.
- Fixed-size runs (steps 6r and 6p): SFS runs without its stopping rule. The metaheuristics start from a random k-subset and repair every candidate to exactly k sites by switching uniformly random surplus sites off, or missing sites on.

The full settings are in Table S1 and in the constants at the top of each script.

### Running from raw data

1. Download ds003702 v1.0.2 from OpenNeuro.
2. Set `DS003702_ROOT` to the dataset folder (the one containing `sub-01`, `sub-02`, ...), or place the dataset in `ds003702/data/ds003702`.
3. Steps 3 and 4 also read the trial manifest and the channel mapping. Both are included in `ds003702/audit/STAGE_1_DATASET_QUALIFICATION/`.
4. Install the packages in `requirements.txt` (Python 3.12) and run the steps in the order above. The searches are the slow part. With 14 worker processes, one outer fold took a median of 2.7 min for SFS and 13–57 min for the variable-size metaheuristics.

All result files are included, so every summary can be checked without re-running the searches.

## Replication (`replication/`)

`REPLICATION_RESULTS.md` is the full replication report, written from the saved result files by `stepR7_summary.py`. It is also Section S5 of the supplementary material.

Run the scripts from inside `replication/`. They import `stats_common.py` from `../ds003702/`.

Raw data paths:

- ds003846: set `DS003846_ROOT` to the dataset folder, or place it in `replication/data/ds003846`.
- VR-HAND: set `CISIR_ZIP` to the archive obtained from the data owners.

| Step | Script | Content |
|---|---|---|
| R0, R0b | `stepR0_inventory_ds003846.py`, `stepR0b_blink_polarity.py` | ds003846 inventory; EOG-channel blink polarity (rule in `stepR0b_blink_polarity_RULE.md`) |
| R0c–R0e | `stepR0c_inventory_cisir.py`, `stepR0d_cisir_eye_emg.py`, `stepR0e_cisir_segments.py` | VR-HAND inventory, eye and muscle checks, blink-free segment counts |
| R2 | `stepR2_preproc_ds003846.py`, `stepR2_preproc_cisir.py`, `r2_common.py` | both preprocessing pipelines and features |
| R3 | `stepR3a_b1.py`, `stepR3b_sfs.py` | all channels; SFS against random and MI subsets (full montage) |
| R4 | `stepR4_headset.py` | headset conditions: transfer and re-selection |
| R5 | `stepR5_eye.py` | eye-proxy regression, frontal removal, blink-free segments |
| R6 | `stepR6_movement.py` | movement control (ds003846) |
| R7 | `stepR7_summary.py` | writes `REPLICATION_RESULTS.md` |
| R8 | `stepR8_ds003846_checks.py` | feature set chosen inside the outer folds; movement-only model; Table S16 |

`check_R2_*.py` and `check_cisir_eog_label.py` are descriptive checks cited in §12E and §12K of the analysis plan. Per-participant results are in the `stepR*_per_participant.csv` files.

## Evaluation in brief

- **Outer loop:** participant-grouped 10-fold split (`GroupKFold`, shuffled, seed 0), the same for every method. Selection ran on the training participants only, with an inner participant-grouped 5-fold split.
- **Classifier:** linear discriminant analysis with OAS shrinkage.
- **Objective:** see Search settings. `BA_ses` is the within-participant decodability of the cue block.
- **Statistics:** per-participant balanced accuracy with 95 % t intervals; sign-flip tests against chance; paired Wilcoxon tests with Holm correction and matched-pairs rank-biserial r.
- **Two pipelines:**
  - full-montage: interpolation, average reference, ICA;
  - headset-constrained: recording reference CPz, filtering only, CPz never a candidate.

## License

Code: MIT License (see [LICENSE](LICENSE)). The derived result files are released under the same terms. The datasets keep their own licences.

## Citation

Citation details for the article will be added on publication. If you use this code or these results, please also cite the datasets:

- Social Memory Cuing, OpenNeuro ds003702 v1.0.2: https://openneuro.org/datasets/ds003702
- Visuo-haptic prediction error dataset, OpenNeuro ds003846 v2.0.2: https://openneuro.org/datasets/ds003846
