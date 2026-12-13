# ANALYSIS_PLAN — Social Memory VR (ds003702 v1.0.2)

## 1. Question, target and nuisance

- **Target:** working-memory phase. Each trial gives one window per class, **encoding** and **maintenance**, so the classes are balanced by design within every participant and session.
- **Nuisance:** cue session (avatar vs stick). Each session is one recording block. From the EEG sample order, 24 participants recorded stick first and 23 avatar first, with no interleaving. (`source_session_num` in the manifest is 1 for stick and 2 for avatar for everyone; it is a Unity label, not the recording order.)
- **What the penalty does here:** the target is orthogonal to session by design. The γ-term therefore penalises features that carry block-specific (session, time or drift) information. It does not remove a label confound, and the paper describes it in those terms.

## 2. Data and trial set

- **Participants:** 47 EEG participants (`sub-08` and `sub-47` have behaviour only).
- **Trials:** main-phase trials with `main_timing_valid == 1` in `TRIAL_MANIFEST_SOCIAL_MEMORY.csv`, 10,446 in total. Practice trials are excluded. The audit's `eligible_*` flags (10,012 trials) come from a different window and are not used. The artifact screen is redone on our windows (§5).
- **Channels:** the 59 verified scalp sites from `EEG_CHANNEL_MAPPING.csv`, plus CPz reconstructed as the zero-valued online reference, giving 60 channels. Fp1, Fpz, mastoid, EOG and BIP slots are not used.
- **Reading the raw files:** BrainVision files are read in place through corrected header copies in `./cache/vhdr/`.

## 3. Windows (cue-locked, half-open, 250 samples at 500 Hz)

| Window | s after cue onset | Samples |
|---|---|---|
| Encoding | [3.5, 4.0) | cue+1750 … cue+1999 |
| Maintenance | **[4.4, 4.9)** | cue+2200 … cue+2449 |

Check on 3 participants (624 trials):

| Check | sub-01 | sub-07 | sub-37 |
|---|---|---|---|
| Timing-valid main trials | 224 | 176 | 224 |
| Raw cue / objects-on / objects-off / probe markers matching the table | 224/224/224/224 | 176/176/176/176 | 224/224/224/224 |
| Encoding-window start minus objects-on (ms), min / max | −18 / +4 | −18 / +4 | −14 / +4 |
| Encoding windows starting before objects appear | 158 | 127 | 159 |
| Gap from encoding-window end to objects-off (ms), min | 10 | 8 | 10 |
| Maintenance-window start minus objects-off (ms), min / max | 346 / 390 | 346 / 392 | 348 / 390 |
| Gap from maintenance-window end to location probe (ms), min | 110 | 112 | 112 |
| Windows crossing a phase boundary | 0 | 0 | 0 |

Across all 10,446 trials:
- cue→objects-on is 3.488–3.522 s
- the maintenance window starts 338–394 ms after objects-off
- cue→location probe is 5.008–5.072 s, so the maintenance window ends at least 108 ms before the probe

## 4. Filtering, re-referencing, bad channels

1. **Load and add the reference:** load the 59 sites and add CPz (zeros).
2. **Filter the continuous recording:** notch at 50 and 100 Hz, then band-pass 1–45 Hz with a zero-phase FIR (MNE `firwin`, default transition bands).
3. **Find bad channels** on a provisional average reference. A channel is bad if it meets any of:
   - robust z of log-variance over the task period > 5 (high side only)
   - SD < 0.1 µV
   - more than 30% of windows above 150 µV peak-to-peak
4. **Interpolate and re-reference:** spherical-spline interpolation, then average reference over the 60 channels.
5. **Exclusion (B1):** a participant is excluded if more than 12 of 59 channels are bad.

## 5. Artifact rules (in this order, after band-pass)

**A1 — ICA ocular correction**
- Before ICA, every gap longer than 5 s between one trial's last event (status response) and the next cue onset is annotated `BAD_gap`. These are the session break and rest breaks: 1–7 per participant, 3.1–19.8 min in total.
- FastICA, 30 components, random_state 0, fit on the task period minus `BAD_gap` with decimation 2, per participant and without labels. The EOG-proxy matching uses the same samples.
- An ocular component is removed if either holds:
  - |r| ≥ 0.4 with the horizontal-EOG proxy (F7−F8) or the vertical-EOG proxy (Fp2)
  - MNE `find_bads_eog` adaptive z > 3

**A2 — Flat or non-finite:** a trial is removed if any channel has SD < 0.1 µV or a non-finite sample in either window.

**A3 — Amplitude:** a trial is removed if any of the 60 channels exceeds **150 µV** peak-to-peak in either window. Both windows of a trial are removed together. The 100 and 200 µV results are reported for survival only.

**A4 — Participant inclusion (P1):** a participant is kept if at least 20 trials survive in each session.

**Why ICA is needed.** The F7−F8 horizontal eye-movement proxy (median max peak-to-peak, µV, encoding vs maintenance) shows that encoding windows carry eye movements:

| | sub-01 | sub-07 | sub-37 |
|---|---|---|---|
| Before ICA | 97.6 vs 43.2 | 174.6 vs 49.4 | 190.2 vs 42.6 |
| After ICA | 28.5 vs 26.0 | 21.6 vs 22.9 | 18.6 vs 17.4 |

**Survival in the 3-participant check:**

| Participant (trials) | Threshold only, 150 µV | ICA + 150 µV | ICA + 100 µV | ICA + 200 µV |
|---|---|---|---|---|
| sub-01 (224) | 210 | 218 | 206 | 221 |
| sub-07 (176) | 67 | 168 | 142 | 171 |
| sub-37 (224) | 125 | 221 | 214 | 222 |

Under ICA + 150 µV, window failures were 12 encoding vs 11 maintenance. The table for all 47 participants is in `step4_preprocessing_log.csv`.

## 6. Features per window and channel (60 channels)

- **Spectrum:** multitaper PSD (`psd_array_multitaper`, bandwidth 4 Hz, non-adaptive) on each 0.5-s window. The frequency grid is 2 Hz; band power is the sum over bins in [lo, hi) times 2 Hz.
- **Log10 absolute band power (5):** δ [1,4), θ [4,8), α [8,13), β [13,30), γ [30,45) Hz.
- **Ratios (3):** log θ/α, log θ/β, log α/β.
- **Aperiodic slope (1):** least-squares slope of log10 power on log10 frequency over 2–40 Hz, excluding 7–14 Hz.
- **Total:** 9 × 60 = **540 features**, stored unstandardised. Within-participant z-scoring (N1) is applied at analysis time over that participant's retained windows. The Riemannian equivalent is per-participant recentring.
- **EOG-proxy features** for baseline 5: the same 9 features from F7−F8 and Fp2, computed both **before and after ICA**, 36 features in all.
- **Covariances** for the Riemannian baseline: the empirical spatial covariance of each cleaned window (60 × 60), stored in `cache/step4_cov.npy`.
- **M1 — multitaper bandwidth:** **4 Hz is the main analysis.** With 250 samples this gives a single DPSS taper (eigenvalue 0.981), which is a limitation. **8 Hz** (3 low-bias tapers; `X_bw8` / `X_eog_bw8`) is a sensitivity analysis for the **baselines only**.
- **Pre-registered feature-set sensitivity:** θ, α, β, the 3 ratios and the slope only, with no δ or γ: 7 × 60 = 420 features. The full main comparison (baselines 1–4, BGWO and GA at the default weights) is repeated on this set.

## 7. Selection unit, classifier and fitness

- **Selection unit:** channels, 60 bits; a selected channel contributes all of its features.
- **Classifier everywhere:** LDA with OAS shrinkage, i.e. sklearn `LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())`. This is used in the fitness, the final models and baselines 1, 3, 4 and 5.
- **Fitness**, minimised and computed only on the outer-training participants:
  - F = α·(1 − BA_target) + β·(k/60) + γ·max(0, BA_session,within − 0.5), with **α = 1, β = 0.05, γ = 0.5**.
  - **BA_target:** balanced accuracy over 5-fold participant-grouped inner CV.
  - **BA_session,within (primary nuisance):** within-participant session decodability.
    - For each inner-training participant, the retained windows of each session are split, in trial order, into 5 contiguous chunks.
    - Fold i trains on the other chunks of both sessions and tests on chunk i of both sessions.
    - The balanced accuracy for avatar vs stick is averaged over the folds, then over the inner-training participants of each inner fold, then over the inner folds.
    - Contiguous chunks stop neighbouring trials from making session decoding trivially easy.
  - **Diagnostic only (not in the fitness):** across-participant session balanced accuracy under participant-grouped CV, reported for every final subset.
- **Fast implementation:**
  - For each inner fold, and for each participant's chunk folds, cache the class means and per-class empirical covariances of all 540 features.
  - For a candidate subset, slice the cached matrices, apply the OAS shrinkage per class (it depends only on the sliced empirical covariance and n), take the prior-weighted sum, and solve the lsqr LDA. This reproduces what sklearn's `_class_cov` does.
  - On one fold, check that this gives the same predictions as sklearn `LDA(OAS)` before it is used.
- **Weight sensitivity, BGWO only (one factor at a time, α = 1):** γ ∈ {0, 0.25, 1} with β = 0.05, and β ∈ {0, 0.1} with γ = 0.5. γ = 0 is the confound-unaware control.

## 8. Optimisers (equal budget: 1,000 fitness evaluations per outer fold)

- **BGWO:** 20 wolves, 50 iterations, sigmoid transfer function.
- **GA:** population 20, 50 generations, tournament size 3, uniform crossover p = 0.8, bit-flip mutation p = 1/60, elitism 2.
- Fixed seeds, one run per outer fold. The selected subset is refit on all outer-training participants and tested on the outer-test participants. Convergence curves are logged.

## 9. Evaluation, baselines, statistics

- **Outer CV:** **10-fold participant-grouped**, `GroupKFold(n_splits=10, shuffle=True, random_state=0)` over the included participants, with the same folds for every method. This replaces leave-one-subject-out; it is a deviation from the original protocol.
  - Each participant is tested exactly once, and per-participant metrics come from the fold that held them out.
  - Both sessions of a participant are always on the same side of a split.
- **Inner CV:** 5-fold participant-grouped, on the outer-training participants only.
- **Baselines** (same outer folds):
  1. All 60 channels (540 features) with LDA(OAS).
  2. Riemannian: OAS covariances of the cleaned windows, per-participant recentring, tangent space (reference = training mean), then logistic regression with C ∈ {0.01, 0.1, 1, 10} tuned in the inner CV.
  3. Random channel subsets of the same size k as the metaheuristic chose in that fold: 100 draws, reporting the distribution and the metaheuristic's percentile.
  4. Mutual-information filter: channel score = sum of its features' MI with the label (training data only); top-k channels; LDA(OAS).
  5. **Ocular control:** LDA(OAS) on the EOG-proxy features (F7−F8, Fp2), run separately **before ICA** and **after ICA**.
     - Before ICA, it measures how much phase information eye movements carry.
     - After ICA, it measures how much is left.
- **Metrics:** balanced accuracy (primary) and macro F1 per participant; mean, SD and t-based 95% CI across participants; session balanced accuracy (within and across participants) of each final subset.
- **Chance test:** participant-level sign-flip permutation test on (BA − 0.5), 10,000 permutations, one-sided. A label-permutation null (labels swapped within trial pairs, 100 permutations) is run for baseline 1.
- **Method comparisons:** paired Wilcoxon signed-rank tests on per-participant balanced accuracy, Holm-corrected. If the metaheuristic does not beat random subsets, this will be stated.

## 9a. Participant-level decisions (made after inspecting Step 4)

- **sub-21:** kept. In the first run (ICA fitted including breaks) it had 73 maintenance-window and 0 encoding-window failures. After the `BAD_gap` re-run it has 4 maintenance and 0 encoding failures, with 220/224 trials kept, so the selection concern no longer applies.
- **sub-36:** no action. Stick trials 70–122 are a continuous flat stretch (53 trials, a probable recording dropout) and are removed by A2.
- **sub-48:** post-inspection rule: exclude if more than 15 ocular ICs are removed after the `BAD_gap` re-run. The first run removed 22 of 30 ICs.

## 9b. Step 4 re-run with BAD_gap

- **sub-48:** 12 bad channels (unchanged: Fp2 C3 Cz Pz AF7 AF4 AF8 FC3 FCz CP3 CP4 P1) and **2** ocular ICs (was 22), with 223/224 trials kept. This is not above 15, so sub-48 is **included**. The post-inspection rule is logged but did not trigger.
- **Totals:** 9,820 / 10,446 trials kept (was 9,752). 27 participants changed, from −7 to +69 trials. Only **sub-21** changed by more than 10 (151 → 220).
- **Other counts:** window failures 408 encoding vs 379 maintenance; 53 flat trials (sub-36); minimum kept per session 41 (sub-44, avatar); ocular ICs per participant median 3, range 2–5. Bad channels are identical to the first run.
- **Inclusion:** all 47 participants are included.

## 10. Known confounds and limitations

1. Encoding shows objects and maintenance shows a blank, so the visual input differs. The maintenance window starts 338–394 ms after objects-off, which avoids the early offset response but not any later one.
2. Eye movements differ by phase (§5). ICA with proxy EOG channels reduces this but cannot be shown to remove it, so baseline 5 reports what remains.
3. The encoding window starts up to 18 ms before the objects appear in about 71% of checked trials.
4. 0.5-s windows give 2 Hz spectral resolution; δ is weakly resolved (see also M1).
5. The nuisance is orthogonal to the target by design; the penalty addresses session or drift robustness.
6. ICA, bad-channel detection and z-scoring are fitted per participant without labels, including on test participants.
7. The outer CV is 10-fold participant-grouped, not leave-one-subject-out.
8. The main 4 Hz multitaper estimate uses a single taper.
9. The EOG-proxy sites (F7, F8 or Fp2) were interpolated in some participants, which weakens ocular IC detection and baseline 5 for them.

## 11. Compute

- **Step 4:** about 70 s per participant (one process). See `step4_preprocessing_log.csv`.
- **Before Step 6:** time one fitness evaluation and one full outer fold (BGWO, 1,000 evaluations), and verify the cached LDA against sklearn.

## 9c. Step 5b, B2 grid extension and Step 6 run settings

- **Step 5b (B1 controls, main features, same outer folds):** posterior-only = CP*, TP*, P*, PO*, O* (28 channels); no-frontal = drop Fp*, AF*, F*, FC*, FT* (37 channels); EOG-proxy confound regression = OLS of each EEG feature on the EOG-proxy features plus an intercept, fitted on outer-training windows only, with train and test residualised by the training coefficients (pre-ICA 18, post-ICA 18, and all 36 proxy features as variants). Script: `step5b_controls.py`.
- **B2 low-C re-run (job A):** Step 5 chose C = 0.01, the grid edge, in all 10 folds. Re-run with C ∈ {1e-4, 1e-3, 1e-2}, otherwise identical. Script: `step5c_riemann_lowC.py`.
- **Step 6 (job B):** fold-0 timing gave 586 s and k ≈ 7, so the full pre-registered grid is run without compute cuts: BGWO and GA at the default weights, 5 BGWO weight-sensitivity settings, and BGWO and GA on the no-δ/γ set (9 configurations × 10 outer folds). The nuisance term uses all outer-training participants and 5 chunks. Implementation details (BGWO2 update with best-so-far leaders, GA operators, memoisation, per-participant inner BA, seeds) are in the docstring of `step6_selection.py`.
- **Step 5b masks.** Added control (`step5d_posterior_reref.py`): posterior-only (28 channels) with (a) re-reference to the posterior-channel average and (b) surface Laplacian (`mne.preprocessing.compute_current_source_density`, default spline parameters), applied per window to post-ICA data recomputed from raw with the Step 4 pipeline (reproduction against the cached Step 4 features is checked). (b) is computed two ways: on all 60 channels, then posterior kept (main); and on the 28 posterior channels only (no frontal data enter). Same windows, kept trials, features, B1 LDA(OAS) and outer folds. Run with 2 workers.

## 9d. Post-Step-6 controls and reporting decisions

- **B2 in the main table:** the low-C re-run (`step5c`, C ∈ {1e-4, 1e-3, 1e-2}, mean BA 0.6853). The original grid (C = 0.01 at the edge in all folds, 0.6885) goes in a footnote.
- **Controls added after Step 6 (no new searches; script `step6c_controls.py`):**
  1. **Session decodability at matched k.** For each configuration and outer fold, within-participant session BA (5 contiguous chunks, as in Step 6) of the 100 Step 5 random subsets and the Step 5 MI subset at that fold's k, for the outer-test participants. The random subsets are regenerated by replaying the Step 5 RNG (`default_rng(fold)`, same call order) and checked against the saved Step 5 target BA. MI is recomputed on the outer-training data (`mutual_info_classif`, random_state 0) and checked the same way.
     - Per participant: selected subset vs the mean over the 100 random draws, and vs MI. Paired Wilcoxon signed-rank tests, Holm-corrected across the 9 configurations, separately for each comparison.
  2. **GA vs BGWO at default weights:** paired Wilcoxon on per-participant target BA and on session BA (within). Holm over these 2 tests.
  3. **Selection stability:** Kuncheva consistency index over the 45 fold pairs per configuration (n = 60 channels). Because k differs between folds, the Lustgarten et al. (2009) extension is used: (r − kA·kB/n) / (min(kA, kB) − max(0, kA + kB − n)). It is 0 for chance overlap and 1 for identical subsets.
  4. Posterior-only B1 with a posterior-average reference and a surface Laplacian: already done in Step 5d (§9c). Not re-run.

## 9e. Deployment-realism check

- **Question:** do the BGWO and GA subsets keep their accuracy without the full-montage preprocessing? The main pipeline uses all 60 channels for interpolation, the average reference and ICA, which a device with only the selected electrodes could not do.
- **Subsets:** the Step 6 subsets of `bgwo_default` and `ga_default` (main feature set), fold by fold. No re-selection.
- **Features from raw, original CPz reference:** 59 sites plus CPz (zeros), notch 50/100 Hz, band-pass 1–45 Hz (identical FIR). No bad-channel detection, interpolation, average reference or ICA. Same windows and the same 9 multitaper features.
- **CPz:** identically zero in this reference, so its features are undefined. CPz is dropped from any fold subset that contains it. The number of such folds is reported.
- **Trial rules, on the subset's channels only (per fold subset):** A2 (SD < 0.1 µV or non-finite in either window) and A3 (peak-to-peak > 150 µV in either window). Both windows of a trial are dropped together. A2 is included so that flat windows cannot yield non-finite features. No participant is excluded; trial survival per participant and session is reported, including how many participants fall below 20 trials in a session.
- **Model:** within-participant z-scoring (label-free, as N1) on the surviving windows; LDA(OAS) trained on the outer-training participants and tested on the outer-test participants of the same fold.
- **Comparison (descriptive, paired by participant):** vs the main Step 6 result for the same configuration. Companion row: main-pipeline features with the same CPz-dropped subsets, which separates the effect of dropping CPz from the effect of the preprocessing. Paired Wilcoxon, no multiplicity correction (descriptive).
- Script `step6e_raw_reference.py`; outputs `step6e_*.csv`.

### Step 5d record (confirmed from code and logs, not re-run)
- Inputs: post-ICA data recomputed from raw with the Step 4 pipeline (bad channels interpolated on the 60 channels, 60-channel average reference, ICA). Same windows, same Step 4 kept trials (keep mask from Step 4, not re-screened), same features, within-participant z-scoring, LDA(OAS), same outer folds.
- Reproduction: ICs identical in 47/47. Features identical to the Step 4 cache up to 2.4e-07 except sub-36 (max 0.954), where all 102 differing windows are flat (A2-removed). Kept windows differ by 0.
- The three re-referencing transforms are applied per window, use no labels and fit nothing (the posterior average is per sample; the CSD uses fixed spline geometry from the montage). No statistic is pooled across windows, participants or folds.
- Not frontal-free: before re-referencing, the posterior signals already carry information from all 60 channels through interpolation, the 60-channel average reference and ICA back-projection. That includes `csd28`.

## 9f. Additional controls

Run in this order, in the background with logs. All use the Step 6 data, z-scoring, outer folds, inner folds, fitness and LDA(OAS), unless stated otherwise.

1. **Deployment-realism check (§9e).** Done; reported as is.
2. **Seed robustness (`step6f_search.py`, configs `*_s1`–`*_s4`):** BGWO and GA at default weights, 5 seeds per outer fold. Seed 0 is the existing Step 6 run (`default_rng(fold)`); seeds s = 1–4 use `default_rng(1000·s + fold)`. Fold 0 / seed 0 is re-run for both algorithms as a reproduction check. Reported: per fold, mean ± SD across the 5 seeds of test BA (mean over the fold's test participants), k and session BA (within); per participant, BA averaged across seeds; within-fold Kuncheva index (Lustgarten extension) over the 10 seed pairs, averaged over folds.
3. **Additional optimisers (`step6f_search.py`), same fitness and weights (α = 1, β = 0.05, γ = 0.5), main features, same folds:**
   - **SFS:** start from the empty set; at each step add the channel that minimises F; stop when the best addition does not strictly lower F. Deterministic; the evaluation count is reported (no cap).
   - **BPSO:** 20 particles, 50 iterations (1,000 evaluations), V-shaped transfer T(v) = |tanh(v)|, where a bit flips when rand < T(v). Inertia 0.9 → 0.4 linearly, c1 = c2 = 2, |v| ≤ 6, v0 ~ U(−1, 1), x0 ~ Bernoulli(0.5), seed `default_rng(fold)`.
   - Comparisons as in Steps 6b/6c: target BA vs B1, B2 (low C), random at matched k and MI at matched k (Holm within configuration, 4 tests); session BA vs random/MI at matched k (Holm across configurations). The across-configuration family is recomputed over all 11 configurations (9 Step 6 + SFS + BPSO). The Step 6c files are kept unchanged.
4. **Default-BGWO subsets, no new searches (`step6g_ablation.py`):**
   - Feature-family ablation: drop one family at a time from each fold's subset — α; θ; β; δ+γ; slope; the 3 ratios. Refit LDA(OAS) on the outer-training data; per-participant BA vs the full subset (Wilcoxon, Holm over the 6).
   - Haufe activation patterns: a = Σx·w / (wᵀΣx·w), with Σx the covariance of the outer-training features of the subset and w the LDA weights. Reported per feature type (9) over fold × selected channel: mean a, SD and the fraction positive. A positive value means the feature is higher in maintenance.
5. **Calibration length (`step6h_calibration.py`):** within-participant standardisation from that participant's first N kept trials in time order (both windows; N = 10, 20, 50), applied to all of that participant's windows, for training and test participants alike. B1 (60 channels) and default BGWO fold subsets. Evaluation (all N and the full-data reference) on each test participant's kept trials after their first 50, so the test set is identical across conditions. Sessions are blocked, so the first N trials come from the first session only; this is stated.
6. **Timing (`step6i_timing.py`):** optimiser wall time per fold (Step 6 and §9f runs; 14 parallel workers, 1 BLAS thread each). Per-window cost of feature extraction (multitaper, 9 features) plus LDA inference at k = 4 vs 60 channels: single thread, 1,000 repetitions, median and IQR. Filtering, ICA and referencing are not included.
7. **Effect sizes (`step6j_effect_sizes.py`):** matched-pairs rank-biserial correlation r = (W+ − W−)/(W+ + W−) (zero differences dropped, as in the Wilcoxon test), added to every Wilcoxon table: 6b, 6c, GA vs BGWO, 6e and all §9f tables. Rewritten as `*_with_r.csv` copies; the originals are unchanged.

## 9g. Final comparison vs SFS (from saved results only, no new fits)

- BGWO and GA default (seed 0, i.e. the main Step 6 runs, `step6_per_participant.csv` / `step6_runs.csv`) and BPSO default (`step6f_*`) each vs SFS default (`step6f_*`).
- Unit: participant (n = 47), outer-test values. Metrics: (1) outer-test BA; (2) k = size of the subset selected in that participant's outer fold (constant within a fold, so ties are common); (3) outer-test fitness with default weights, F = 1·(1 − BA) + 0.05·k/60 + 0.5·max(0, session BA within − 0.5), using the participant's outer-test BA and within-participant session BA.
- Paired Wilcoxon (two-sided, zero differences dropped), matched-pairs rank-biserial r; Holm across all 9 tests (3 methods × 3 metrics). For F, lower is better. Script `step6k_vs_sfs.py`, output `step6k_vs_sfs.csv`.

## 9h. Deployment-realism check for SFS

- Identical to §9e (raw CPz reference, notch 50/100 Hz + 1–45 Hz band-pass only; no interpolation, average reference or ICA; same windows, features, A2/A3 rules on the subset's channels only; within-participant z-scoring; LDA(OAS); same outer folds), applied to the 10 `sfs_default` fold subsets (`step6f_runs.csv`). Reuses the §9e per-participant raw-reference cache (`cache/step6e/`); no new raw reading.
- CPz (the recording reference, undefined here) is in 9/10 SFS subsets and is dropped, leaving 2 channels in 8 folds and 3 in 1 (fold 8); fold 3 (CP1 P7 C1 PO4) is unchanged. Companion row: main pipeline with the same CPz-dropped subsets.
- Reported: mean BA [95% CI] for main SFS (Step 9f), main with CPz dropped, raw reference; trials kept; participants with < 20 kept trials in a session. Paired Wilcoxon with r_rb, Holm across 3 tests: CPz-dropped vs main, raw vs main, raw vs CPz-dropped (the last isolates the preprocessing effect). Also BA by layout used (descriptive only).
- Script `step6l_sfs_raw_reference.py`; outputs `step6l_per_participant.csv`, `step6l_summary.csv`, `step6l_tests.csv`, `step6l_by_layout.csv`, `step6l_survival.csv`; log `step6l_run.log`.

## 9i. Raw-reference follow-ups: ocular test of GA, channel counts, deployment-native SFS

All use the §9e raw-reference cache (`cache/step6e/`: raw CPz reference, notch + 1–45 Hz only, no interpolation / average reference / ICA), the same outer folds, within-participant z-scoring on kept windows and LDA(OAS). CPz (the reference) is never a usable channel.

**1. Channel counts (`step6m_raw_controls.py`, descriptive).** For BGWO, GA and SFS default: k as selected and k used under the raw reference (CPz removed), each as the mean over folds and the mean over participants (each participant weighted by its test fold's k). The earlier "7.3" for GA was the participant-weighted k with CPz (7.34; per fold 7.4).

**2. Ocular test of the raw-reference GA advantage (`step6m_raw_controls.py`).** Applied to GA, BGWO and SFS raw-reference fold subsets (SFS has no frontal sites, so (a) leaves it unchanged):
- (a) **Frontal sites removed:** drop every site starting with Fp, AF or F (incl. FC, FT; as in Step 5b) from the CPz-dropped subset and refit. The trial set is held identical to the §9e/§9h raw run (rules on the full CPz-dropped subset), so only features change.
- (b) **Eye-proxy regression:** as Step 5b. The subset's raw-reference features are regressed on the 18 pre-ICA EOG-proxy features (F7−F8, Fp2; Step 4), with OLS plus an intercept fitted on outer-training kept windows; train and test are residualised with the training coefficients. Proxies are z-scored within participant on the same kept windows; non-finite proxy values (sub-36 flat windows only) are set to 0, the participant mean. Same trial set as the raw run.
- **Tests:** paired Wilcoxon with r_rb; Holm across the family of 6 tests: GA(a) vs GA raw, GA(b) vs GA raw, GA(a) vs SFS raw, GA(b) vs SFS raw, GA(a) vs BGWO raw, GA(b) vs BGWO raw. BGWO(a), BGWO(b) and SFS(b) are reported descriptively.
- **Pre-stated reading:** the GA raw advantage is called *consistent with ocular contribution* if, under a control, GA falls significantly below its raw score **and** is not significantly above SFS raw (Holm). If GA stays significantly above SFS raw under both controls, the paper concedes that these controls do not explain GA's raw-reference advantage.

**3. Deployment-native SFS (`step6n_raw_sfs.py`).** SFS selects channels under the hardware constraints, inside the nested CV.
- **Features and trials:** raw-reference features. For each evaluated subset, the A2/A3 trial rules are applied to that subset's channels only, and features are z-scored within participant on the kept windows (label-free). A fixed trial set is not possible: rules on all 59 raw channels keep 5,607/10,446 trials, with a minimum of 2 per participant.
- **Two candidate pools:** (i) all 59 sites except CPz; (ii) a posterior mount: the Step 5b posterior mask (CP*, TP*, P*, PO*, O*) minus CPz = 27 sites. The 28-channel posterior mask is used as the stand-in for the posterior headset mount.
- **Search:** same SFS rule (add the channel that minimises F; stop when F is not strictly lower), F = 1·(1 − BA_target) + 0.05·k/60 + 0.5·max(0, BA_session_within − 0.5). Inner GroupKFold(5, shuffle, seed 0) on outer-training participants. Session BA uses 5 contiguous chunks per session over kept trials; chunks lacking either class in train or test are skipped.
- **Outer test:** LDA(OAS) on outer-training kept windows of the selected subset, then per-participant BA and within-participant session BA.
- **Matched baselines per fold, from the same pool, same rules:**
  - 100 random subsets at the fold's k (`default_rng(fold)`)
  - MI top-k: per channel, the sum of `mutual_info_classif(random_state=0)` over its 9 features, on outer-training windows kept by that channel's own rule
  - all channels of the pool (rules on all pool channels)
- **Comparisons:** target BA vs random mean, MI, pool-all, transfer SFS raw (§9h), GA raw and BGWO raw (§9e), Holm within each pool (6 tests). Session BA vs random mean and vs MI, Holm across the 2 pools × 2 tests. All with r_rb.
- Also reported: k, channels, inner F, evaluations, wall time and trials kept.
- Run in the background with log `step6n_run.log`.

## 9j. Eye-proxy regression on the deployment-native SFS subsets, and the Wilcoxon tie rule

**1. Eye-proxy regression on the §9i-3 re-selected subsets (`step6o_eogreg_native_sfs.py`).**
- **Subsets:** the 10 `post27` fold subsets of `step6n_runs.csv` (primary; posterior mount, CP5/CP6-led) and the 10 `all59` fold subsets (descriptive only).
- **Trials and features:** exactly as the Step 6n outer evaluation: raw-reference features (§9e cache), A2/A3 rules on the subset's channels only, within-participant z-scoring on kept windows. The un-regressed BA must reproduce `step6n_per_participant.csv` (`ba`) exactly before anything else is reported.
- **Control (b), identical to §9i-2:** the subset's features are regressed on the 18 pre-ICA EOG-proxy features (F7−F8, Fp2; Step 4), z-scored within participant on the same kept windows, non-finite values set to 0; OLS with an intercept fitted on outer-training kept windows; train and test residualised with the training coefficients; LDA(OAS).
- **Control (a), frontal sites removed:** not applicable to `post27` (no frontal sites). For `all59` it is reported descriptively (drop Fp*, AF*, F* incl. FC/FT; same trial set as the un-regressed run).
- **Tests (paired Wilcoxon, r_rb, Holm across 4):** post27(b) vs post27 raw; post27(b) vs GA(b), vs BGWO(b), vs SFS-transfer(b) (the §9i-2 values in `step6m_per_participant.csv`). Chance: one-sided participant-level sign-flip test of post27(b) BA − 0.5 (10,000 permutations, seed 0). all59 (a) and (b) vs all59 raw: descriptive Wilcoxon, no correction.
- **Pre-stated reading:** under §9i-2 the regression also lowered SFS-transfer (posterior sites only) by 0.13, so a drop of post27 under (b) is not by itself evidence of ocular contribution. The comparisons with GA(b), BGWO(b) and SFS-transfer(b) say whether the re-selected posterior subset keeps more phase information than the transferred subsets under the same control, and the sign-flip test says whether any remains above chance.

**2. Wilcoxon tie rule (code alignment).** All paired tests now go through `stats_common.wilcox` / `wilcox_p`: a per-participant difference with |d| < 1e-9 is a tie (set to 0); before this rule, floating-point residues (e.g. −1.1e-16) were counted as non-zero. Zero differences are dropped (scipy `zero_method="wilcox"`), two-sided, no continuity correction; scipy `method="auto"` gives the exact null when n ≤ 50 and there are no zero or tied |d|, otherwise the normal approximation with tie-corrected variance. The same ties are dropped for r_rb and are reported as `n_tied`; `n_higher`/`n_lower` exclude them. Affected Step 6 tables are re-run (`rerun_tie_rule.sh`); the pre-rule outputs are kept in `cache/pre_tie_rule/`. Example: §9h CPz-dropped vs main is 37 lower, 4 higher, 6 tied (previously reported as 38 lower, because sub-04's difference was −1.1e-16).

### Record: the raw `EOG` slot (descriptive check; `check_eog_slot.py`, `check_eog_slot.csv`)
- The raw BrainVision headers of all 47 participants contain a slot named `EOG` (index 32), as well as M1, M2 and BIP1–24 (sub-01 only). The BIDS sidecar declares `EOGChannelCount: 0`, `channels.tsv` lists the 59 scalp sites only, and the authors' FieldTrip preprocessing removes the slot (`'-EOG'`). Its placement is not documented.
- Content (raw CPz reference, 50 Hz notch, 1–15 Hz):
  - Flat for the whole recording in 7/47 participants (sub-38, 40, 43, 44, 45, 46, 48).
  - In 38/47, flat (SD < 0.1 µV) in 72–99.8% of 1-s segments, with sporadic large transients (overall SD 0.85–14.6 mV); the median peak-to-peak in the encoding and maintenance windows is 0 µV in all 38.
  - Continuous signal in 2/47 (sub-18, sub-24), with r = 0.019 and 0.021 with Fp2 and 0.020 and −0.004 with F7−F8, and no encoding vs maintenance difference (median peak-to-peak 44.2 vs 43.6 µV and 58.2 vs 62.9 µV). By contrast, F7−F8 before ICA was 97.6–190.2 vs 42.6–49.4 µV in the §5 check.
  - Across the 40 non-flat recordings, r with Fp2 is −0.065 to 0.130 and r with F7−F8 is −0.116 to 0.206.
- Conclusion: the slot exists but carries no usable ocular signal in the released data. The ocular controls therefore rely on the frontal proxies (F7−F8, Fp2).
- **BIP1–24 (sub-01 only; `check_bip_sub01.py`, `check_bip_sub01.csv`):**
  - Continuous in all 24 (no flat 1-s segments), with large DC offsets (−11.1 to −3.2 mV) and small 1–15 Hz amplitude (SD 3.2–7.6 µV).
  - Strongly correlated with each other (inter-BIP r median 0.915, range 0.678–0.972), i.e. one shared common-mode signal.
  - Essentially unrelated to the scalp: r with Fp2 −0.038 to −0.028, with F7−F8 −0.015 to −0.011, max |r| with any of the 59 sites 0.064 (P7 in all 24).
  - No encoding vs maintenance difference (median peak-to-peak 3.4–16.4 µV, equal in both windows to within 0.8 µV).
  - Consistent with unconnected auxiliary inputs; no ocular or other physiological signal.

## 9k. Fixed commercial-style layouts and small-start metaheuristics

No new data. Both items use the Step 4 features (`step4_features.npz`), the §9e raw-reference cache (`cache/step6e/`), the same outer folds (GroupKFold(10, shuffle, seed 0)), inner folds, within-participant z-scoring, LDA(OAS), fitness weights (α = 1, β = 0.05, γ = 0.5) and the §9j tie rule (`stats_common.wilcox`), unless stated otherwise. All tests are paired Wilcoxon (two-sided) with r_rb; chance tests are one-sided participant-level sign-flip tests (10,000 permutations, seed 0).

### 9k-1. Fixed commercial-style layouts (`step6q_layouts.py`)

- **Question:** does searching for channels beat a fixed off-the-shelf electrode layout of similar size?
- **Layouts** (10-20 positions as published by the manufacturers; only the positions are reproduced, not the hardware, the dry or saline electrodes, or the manufacturers' references):
  - **EPOC-style (14):** AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4.
  - **Unicorn-style (8):** Fz, C3, Cz, C4, Pz, PO7, Oz, PO8.
  - **DSI-7-style (7):** F3, F4, C3, C4, P3, Pz, P4.
  - All sites exist among the 60 analysis channels, and none of these layouts contains CPz. Not included: OpenBCI Cyton default (Fp1 is not recorded in ds003702) and Muse (TP9 and TP10 are not recorded).
- **No selection.** Each layout is a fixed channel set with all 9 features per channel. LDA(OAS) is trained on the outer-training participants and tested on the outer-test participants of each fold.
- **Two feature versions:**
  - **(M) Main pipeline:** the Step 4 features (60-channel interpolation, average reference and ICA), Step 4 kept trials. This is an upper bound, because a real headset could not apply this preprocessing.
  - **(R) Raw reference:** the §9e cache (raw CPz reference; notch 50/100 Hz and band-pass 1–45 Hz only; no interpolation, average reference or ICA). The A2/A3 trial rules are applied on the layout's own channels, as in §9e. The single recording reference (CPz) stands in for the headset's own reference. Re-referencing to each layout's own average or to the manufacturer's reference is **not** done, and this is stated as a limitation.
- **Eye-proxy regression (b),** for each layout in both versions: identical to §9i-2. The layout's features are regressed on the 18 pre-ICA EOG-proxy features (F7−F8, Fp2), z-scored within participant on the same kept windows, with non-finite values set to 0. OLS with an intercept is fitted on outer-training kept windows, and train and test are residualised with the training coefficients. The EPOC-style layout contains F7, F8, AF3 and AF4, so its un-regressed score may include ocular information.
- **Matched baselines (M only):** per fold, 100 random channel subsets of the layout's size from the 60 channels (`default_rng(fold)`, one stream per layout size), and MI top-k at the same size (as baseline 4). Reported: the random mean and the layout's percentile among the draws.
- **Reported per layout and version:** mean BA [95% CI], macro F1, within- and across-participant session BA, trials kept (R), participants with < 20 kept trials in a session (R), and the sign-flip chance test (including for (b)).
- **Comparisons (Holm within each family):**
  - **Family M (15 tests):** each layout (M) vs BGWO default, GA default and SFS default (main pipeline, seed 0), and vs the random mean and MI at the layout's size.
  - **Family R (12 tests):** each layout (R) vs GA raw and BGWO raw (§9e), SFS-transfer raw (§9h) and deployment-native SFS `post27` (§9i-3).
  - **Family R(b) (12 tests):** each layout (R, b) vs GA(b), BGWO(b), SFS-transfer(b) (§9i-2) and post27(b) (§9j).
  - Layout (M) vs layout (M, b), and layout (R) vs layout (R, b): descriptive, no correction.
- **Pre-stated reading:**
  - If a fixed layout is not significantly below the metaheuristic subsets in family M **and** in family R(b), the paper states that channel search gave no advantage over an off-the-shelf layout on these data.
  - If a layout is competitive only before eye-proxy regression, its accuracy is called consistent with ocular contribution, as in §9i.
- Outputs: `step6q_per_participant.csv`, `step6q_summary.csv`, `step6q_tests.csv`, `step6q_survival.csv`; log `step6q_run.log`.

### 9k-2. Metaheuristics started from small subsets (`step6p_small_start.py`) — **superseded by §9n; not run**

- **Question:** do the half-full random starts (each bit on with p = 0.5, i.e. about 30 channels) push BGWO, GA and BPSO towards large subsets? Mean final k at default weights: BGWO 4.4 (range 3–5), GA 7.4 (5–11), BPSO 17.6 (13–24), SFS 3.2 (3–4).
- **Configurations:** `bgwo_default`, `ga_default` and `bpso_default` (main features, default weights), 10 outer folds, one run per fold, seed `default_rng(fold)`.
- **Only change, the initial population:** for each of the 20 individuals, draw k_i uniformly from {1, …, 8}, then switch on k_i channels drawn uniformly without replacement from the 60. The range 1–8 covers the SFS subset sizes (3–4) and the BGWO and GA default sizes (3–11 by fold, means 4.4 and 7.4). BPSO velocities v0 ~ U(−1, 1) as before.
- **Unchanged:** operators, transfer functions, population 20 × 50 iterations (1,000 evaluations), elitism, memoised fitness and inner folds. The operator code is imported from `step6f_search.py` and `step6_selection.py` unmodified. Check before the full run: with the half-full start option, fold 0 of `bgwo_default` reproduces the Step 6 subset and inner F exactly.
- **Reported per configuration:** k (mean, min, max over folds), outer-test BA [95% CI], macro F1, within- and across-participant session BA, final inner F, random-matched mean and percentile (100 draws at the fold's k, as Step 6c), MI at matched k, Kuncheva index across folds, convergence curves and wall time. Each small-start minus half-full difference is shown next to the across-seed SD of §9f (BGWO and GA), to show whether it is larger than seed variation.
- **Comparisons:**
  - **Family S1 (12 tests, Holm):** per algorithm, small start vs half-full start (Step 6 seed 0 for BGWO and GA; §9f for BPSO), on participants (n = 47): outer-test BA, k, session BA (within) and outer-test F (defined as in §9g).
  - **Family S2 (9 tests, Holm):** each small-start configuration vs SFS default on BA, k and outer-test F (as §9g).
  - Final inner F, small vs half-full start, per fold (n = 10): descriptive Wilcoxon, no correction. This measures search quality on the training objective.
- **Pre-stated reading:**
  - If k is significantly smaller with the small start and BA is not significantly lower, the paper states that the earlier subset sizes depended on the starting density.
  - If k and BA both fall, the paper reports a size/accuracy trade-off set by the start.
  - If neither changes significantly, the Step 6 results are robust to the starting density.
- Run in the background with progress in `step6p_run.log`. Outputs: `cache/step6p/<name>_fold<f>.json`, `step6p_runs.csv`, `step6p_per_participant.csv`, `step6p_convergence.csv`, `step6p_summary.csv`, `step6p_tests.csv`.

## 9l. Matched comparison at three and four channels: transfer vs re-selection

- **Question:** at the same size, from the same channel pool and on the same trials, does selecting channels on native-reference features beat selecting them on lab-pipeline features, when both are tested on native-reference features? The earlier comparison (§9i-3 post27 vs §9h SFS-transfer) mixed different k (2–4 vs 3.9), different pools (full montage incl. CPz vs posterior) and different per-subset trial sets.
- **Pool:** the 27-site posterior pool of §9i-3 (`raw_common.POOL_POST`): the 28 posterior sites (CP*, TP*, P*, PO*, O*) minus CPz. **CPz is excluded from both arms**, including the transfer arm, even though CPz is a valid channel in the lab features.
- **Common trial set C:** trials that pass A2/A3 on **all 27 pool channels** under the native (raw CPz) reference (§9e cache) **and** are kept in Step 4. Every arm, size, baseline and test uses C, for selection and for test. Size of C per participant and session is reported.
- **Features:** native = §9e raw-reference features; lab = Step 4 features (interpolation, 60-channel average reference, ICA). Each is z-scored within participant on the C rows (label-free).
- **Arms (identical search, different features seen by the search):**
  - **Transfer:** forward selection on the **lab** features.
  - **Re-selection:** forward selection on the **native** features.
  - **Search ("forced to k"):** the SFS forward path of §9f with the stopping rule removed, run to k = 4. At each step, add the pool channel that minimises F = α·(1 − BA_inner) + β·k/60 + γ·max(0, BA_session,within − 0.5), with α = 1, β = 0.05, γ = 0.5 as in §7. At a fixed k the size term β·k/60 is the same for every candidate, so the choice at each step depends only on the accuracy and session terms. Ties go to the first channel in pool order. The k = 3 subset is the first three picks. Inner folds are Step 6's (GroupKFold(5, shuffle, seed 0) on the outer-training participants). Session BA uses 5 contiguous chunks per session over the C trials of the inner-training participants (as step6n).
  - **Test (both arms, k = 3 and 4):** LDA(OAS) on the **native** features of the selected channels, fitted on outer-training C rows and tested on outer-test C rows. Per participant: BA, macro F1, within- and across-participant session BA.
  - **Descriptive companion:** the transfer subsets also tested on lab features, to show how much the change of features alone costs.
- **Matched baselines (native features, C rows, per fold and k):** 100 random k-subsets of the pool (`default_rng(fold)`, one stream per k), and MI top-k (sum of `mutual_info_classif(random_state=0)` over the channel's 9 features, outer-training C rows).
- **Eye-proxy regression (b), descriptive:** both arms at both k, as §9i-2. Native subset features are regressed on the 18 pre-ICA EOG-proxy features, z-scored within participant on C rows, with non-finite values set to 0. OLS with an intercept is fitted on outer-training C rows.
- **Coverage (separate result, not mixed into BA):** for each final subset, A2/A3 applied on its own channels only (native reference). Reported: trials kept per participant × session, total, and participants with < 20 kept trials in a session, against the size of C. Because each subset lies inside the pool, its own kept set always contains C, so coverage shows the trials a device with only those electrodes would keep beyond C.
- **Also reported:** channels per fold and arm, overlap between the arms per fold, Kuncheva index across folds, inner F, evaluations and wall time.
- **Secondary outputs (labelled secondary in every table; all on the common trials C):** the random and MI baselines above; both arms after eye-proxy regression (b); fold-level means of re-selection − transfer (mean over each fold's test participants); paired 95% intervals (t-based, on the per-participant differences) for re-selection − transfer at each k, also for (b); unique fitness evaluations and wall time per arm and fold.
- **Tests (stats_common tie rule, r_rb):**
  - **Primary (Holm 2):** re-selection vs transfer on outer-test BA, at k = 3 and at k = 4.
  - **Secondary (Holm 8):** each arm at each k vs the random mean and vs MI top-k.
  - **Descriptive, no correction:** re-selection(b) vs transfer(b) at each k; transfer on native vs lab features.
  - **Chance:** one-sided sign-flip test (10,000 permutations, seed 0) for each arm and k, including (b).
- **Pre-stated reading:**
  - If re-selection is significantly above transfer at both k (Holm), the paper states that native-reference re-selection helps at matched size, pool and trials, and reports the size of the difference even if it is small.
  - If not, the earlier re-selection advantage (§9i-3) is attributed to differences in k, pool and trials, and the paper says so.
  - The eye-regressed comparison is reported next to this, descriptively, with no claim attached to any uncorrected p (including k = 3, p = 0.048). Reading: the advantage depends on variance shared with the frontal eye proxies; these data cannot separate ocular from neural sources.
- **Paired in the write-up with existing results only (no new analysis):** the reference-pick failures (ds003702 SFS picks CPz in 9/10 folds; ds003846 picks FCz in 3/10, each time alone, so the transferred subset is empty) and the corrected ocular reading: the advantage depends on variance shared with the frontal eye proxies; these data cannot separate ocular from neural sources (VR-HAND: proxy regression and blink-free segments disagree).
- Script `step6r_matched_k.py`; outputs `step6r_runs.csv`, `step6r_per_participant.csv`, `step6r_summary.csv`, `step6r_tests.csv`, `step6r_coverage.csv`; log `step6r_run.log`, run in the background.

## 9m. Coverage, common-trial accuracy, paired intervals and trial-count sensitivity (step6s)

No new searches. Results come from saved CSVs, or from re-scoring fixed, already-selected subsets (refitting LDA(OAS) on the same outer folds). Each output row says which (`source = saved` or `source = rescored`). Script `step6s_coverage.py`; log `step6s_run.log`.

**Table numbering.** §9m covers **every** ds003702 condition of Steps 5–6r and every replication contrast of R1–R4. The manuscript tables use a subset of them.

**Amendment.**
- **Table mapping.** "Table 5" and "Table 6" below refer to an earlier manuscript draft: Table 5 is the headset-constrained evaluation (Table III of the submitted manuscript) and Table 6 the replication (Table IV).
- **Added to 9m-B,** so that every Table 5 row has a common-trial value. These are re-scored on CT; own values come from the saved CSVs.
  - Main features with CPz removed: SFS, BGWO and GA default.
  - GA raw with frontal sites removed (step6m (a)).
  - Native SFS all59 with frontal sites removed (step6o (a)). A fold left empty scores BA = 0.5, as §12L.
  - Eye-proxy regression (b) on CT for GA raw, BGWO raw, SFS-transfer raw, native SFS post27 and native SFS all59. Proxies are z-scored within participant on the CT rows, non-finite values set to 0, and OLS is fitted on outer-training CT rows.
- **Added to 9m-C (ds003702, Table 6 rows):**
  - post27(b) − post27;
  - all59(b) − all59;
  - post27(b) − SFS-transfer(b), − GA(b) and − BGWO(b);
  - post27 − SFS-transfer raw (re-selection − transfer).
- **Table 5 caption check (resolved):** "five participants kept fewer than 20" with all 59 channels is correct for fewer than 20 kept trials **in total** (sub-20, 29, 34, 37, 48). §9m-A counts per session and finds 8. The definitions differ; the caption should say "in total".

### 9m-A. Coverage, all three datasets (`step6s_coverage.csv`)
- **For every method, baseline, layout and whole-pool reference:**
  - participants scored;
  - trials kept on the subset's own channels, as a count and as a share of eligible trials;
  - participants below 20 kept trials, per session (ds003702: avatar or stick) or per class (ds003846: match or mismatch; VR-HAND: rest or active).
  - For a fold-specific subset, each participant is counted under the subset that tested them.
- **Eligible trials:**
  - ds003702: the 10,446 timing-valid main trials.
  - ds003846: the R2 trial table (`stepR2_ds003846_survival.csv`, `n_trials`).
  - VR-HAND: the pinch-kept trials (1,389; `stepR2_cisir_survival.csv`).
- **Sources:**
  - ds003702 main pipeline (B1, B2, B3, B4, B5, BGWO, GA, BPSO, SFS, all weight configurations) shares the Step 4 trial set. This is one coverage row, from the Step 4 metadata.
  - ds003702 raw reference:
    - saved: GA and BGWO raw (`step6e_survival`), SFS transfer (`step6l_survival`), native SFS all59 and post27 (`step6n`), layouts (`step6q_survival`), §9l arms (`step6r_coverage`).
    - recounted, labels not used: the 100 random and MI subsets and pool-all of step6n (the RNG is replayed as in step6n), and per-session counts where only totals were saved.
  - ds003846 and VR-HAND: full-montage rows (`stepR2_*_survival`), plus transfer, all, post, random, MI and whole pool (`stepR4_per_participant`), (b)/(a) (`stepR5_per_participant`) and the VR-HAND blink-free control (`stepR5_blinkfree_per_participant`).
- **Reported explicitly:**
  - The **6 ds003846 participants with an empty transferred subset** (folds 0, 3, 4, where the full-montage SFS subset is FCz alone) are reported as **acquisition failures**: the headset would record no channel. They are listed by name, are not counted as scored participants in the coverage table, and are kept as BA = 0.5 where R3/R4 already did so (§12G).
  - **VR-HAND participants scored** for unrestricted (full-montage) SFS and for the whole pool (all61 pool-all), by name.

### 9m-B. Common-trial vs own-coverage accuracy, ds003702 (`step6s_common_trials.csv`)
- **Common trial set CT:** Step 4 kept trials that are also non-flat and finite (A2) on all 59 raw channels. That is 9,446 trials, at least 34 per participant (sub-37). No amplitude rule is applied per subset, so every condition is scored on the same trials. CT is used for raw-reference and main-pipeline features alike. The §9l posterior conditions are also reported on their own common set C (9,267 trials).
- **Re-scored on CT (fixed subsets, same folds, features z-scored within participant on CT rows):**
  - raw reference: GA raw, BGWO raw, SFS transfer raw (CPz-dropped fold subsets), native SFS all59 and post27 with their 100 random subsets, MI top-k and pool-all, the §9k-1 layouts, and the §9l arms at k = 3 and 4;
  - main pipeline: B1 (all 60 channels), BGWO, GA, BPSO and SFS default, and the layouts.
  - B2 (Riemannian) is not re-scored: it needs per-fold covariance refits with C tuning, which counts as re-tuning.
- **Own-coverage accuracy:** saved values (step5, 6, 6e, 6f, 6l, 6n, 6q). The exception is the §9l arms, which were scored only on C; they are re-scored on their own-channel A2/A3 trials (`source = rescored`).
- **Reported per condition:** own-coverage BA and trials, CT BA and trials, and the paired difference CT − own with a paired 95% interval (descriptive).

### 9m-C. Paired 95% intervals and fold-level means — secondary (`step6s_intervals.csv`, `step6s_fold_means.csv`)
- **Paired 95% interval:** a t-interval on the per-participant differences, as `stats_common.ci`.
- **Fold-level mean:** the mean difference over each outer fold's test participants. Pairs with a missing value are dropped, and the n used is reported. All labelled secondary.
- **Contrasts:**
  1. Each search vs random (mean of the matched-k draws) and vs MI top-k:
     - ds003702 main BGWO, GA, BPSO and SFS (from `step5_subset_curves`, at each fold's k);
     - native SFS all59 and post27 (step6n);
     - §9l arms (step6r).
  2. BGWO, GA and BPSO vs SFS (main pipeline; step6, step6f).
  3. CPz removal:
     - main with CPz dropped vs main, for BGWO, GA and SFS;
     - raw reference vs main with CPz dropped (step6e, step6l).
  4. Layouts vs selected subsets: all step6q family comparisons (M, R, R(b)).
  5. Replication contrasts, ds003846 and VR-HAND:
     - R1 SFS vs random and vs MI (stepR3b);
     - R3 transfer vs full-montage SFS; all vs transfer; post vs transfer; all and post vs random, MI and whole pool (stepR4);
     - R4 (b) vs raw per subset, and all(b) / post(b) vs transfer(b) (stepR5).
- No new p-values are added to these families. The existing Holm results stand.

### 9m-D. Trial-count sensitivity (`step6s_sensitivity.csv`)
- Every step6q test and the step6r primary and secondary tests are recomputed **excluding** participants with fewer than 20 kept trials in a session under **either** compared condition's own trial set. Results are shown next to the full-sample values.
  - §9l (common set C): sub-34, sub-37 and sub-48.
  - Layouts, raw reference: EPOC-style sub-29, sub-34 and sub-44; Unicorn- and DSI-style sub-48; plus any participant below 20 in the comparison condition's own set (recounted).
- Exclusion is applied at test time only; the fitted models are unchanged. Holm is recomputed within each family on the reduced sample.

### 9m-E. Documentation: the VR-HAND blink-free control (C-E 3), as run (from `stepR0e_cisir_segments.py`, `stepR2_preproc_cisir.py`, `stepR5_eye.py` and their logs)
- **Segment length:** 2 s = 1,024 samples at 512 Hz, half-open. These are **not** 0.5-s windows; `REPLICATION_RESULTS.md` said "0.5-s windows" and is corrected.
- **Blink detection:** FP1 and FP2 at the recorded reference (CPz) from the continuous `.set` file, band-pass 1–15 Hz (`mne.filter.filter_data`).
  - Peaks are found with `find_peaks`: height ≥ max(50 µV, median + 5 × 1.4826 × MAD), computed per file and channel; minimum distance 0.5 s; peaks above 1,000 µV discarded.
  - FP1 and FP2 peaks are pooled.
- **Search periods and allowed start offsets:**
  - Rest: from fixation onset (marker 10) + 0.5 s up to the cue onset.
  - Active: from cue + 4 s up to min(cue + 9 s, end of file). The start was changed from cue + 3 s before the R2 run that produced the features.
  - The segment must lie wholly inside its period, so the latest allowed start is (period end − 2 s).
- **Blink margin:** no pooled peak inside the segment or within 0.3 s (154 samples) of either end. The margin may extend outside the period.
- **Start rule:** the first start that qualifies. The search starts at the period start; after a peak violation it jumps to (last offending peak + 154 + 1 samples). At most one rest and one active segment per trial.
- **Observed offsets** (stepR0e, final rule): rest segments start at fixation + 0.500–3.553 s (median 1.852); active segments start at cue + 4.000 s in 905 of 1,236 (median 4.000, 90th percentile 5.787).
- **Trials:** pinch-kept trials only (1,389), both classes under the same rule.
  - Detected segments: 507 rest and 1,236 active.
  - After full-montage A2/A3 on the segment (62 channels): `keep_segment`.
- **Preprocessing of the decoded segments:** the VR-HAND full-montage pipeline (§12B C-R2).
  - Steps: 61 scalp channels + CPz (zero) → notch 50/100 Hz → FIR 1–45 Hz per file → concatenate → bad channels on a provisional average reference → interpolation → 62-channel average reference → `BAD_gap` → FastICA (30 components) with ocular components matched to the proxies → A2/A3 per window on 62 channels.
  - Features: set S (spectral), full montage (`S_full`).
- **Eligibility:** a participant is included if it has ≥ 20 kept segments in **each** class (`stepR2_cisir_log.csv`, `included_segment_control`). Result: 11 of 20 (P01 P06 P15 P16 P17 P26 P29 P30 P31 P32 P41), with 434 rest and 713 active kept segments. Every excluded participant fails on rest.
- **Decoding run:** `stepR5_eye.py` (`run_r3_machinery("seg")`), run on `stepR2_cisir_features.npz` (written by `stepR2_preproc_cisir.py` after the active-start change).
  - Machinery: R3b SFS with the stepR3a outer folds restricted to the 11, giving 7 folds with test participants (1, 2, 3, 5, 6, 8, 9), equal priors and the §12H ≥ 20-per-class rule.
  - Selected subsets: FCZ PZ / CZ CP4 / C2 CP1 / C2 CP4 / C2 P5 PZ / C2 CP1 CPz PZ / C2 CP4.
  - **B1 (all channels) 0.8513 [0.7979, 0.9047] → 85.1 %; SFS 0.8259 [0.7525, 0.8993] → 82.6 %** (sign-flip p = 4.00e-04 for both; `stepR5_blinkfree_per_participant.csv`, `stepR5_run.log`).
- **Known caveat:** rest segments usually overlap the early rest period (median start fixation + 1.85 s), not the primary rest window [3, 5) s.

## 9n. Fixed-k BGWO, GA and BPSO under headset conditions (step6p)

- **Question:** at headset sizes (k = 3 and 4), under headset conditions, do the metaheuristics beat greedy forward selection? A fixed-size search starts at the right size, so this also answers the initialisation concern of §9k-2.
- **Identical to §9l re-selection except for the search:**
  - posterior 27-site pool (CPz excluded);
  - native (raw CPz reference) features;
  - common trial set C (9,267 trials);
  - same z-scoring, inner folds, session term and fitness, with α = 1, β = 0.05, γ = 0.5. At fixed k the size term is constant.
  - Outer test on native features with LDA(OAS) and the same outer folds.
- **Budget:** 1,000 fitness evaluations per run (population 20 × 50 iterations), as in Steps 6 and 6f. One run per algorithm, k and outer fold, seed `default_rng(fold)`. Unique evaluations (fitness is memoised) and wall time are reported.
  - At k = 3 the pool has C(27, 3) = 2,925 subsets, and at k = 4 it has 17,550. This is stated.
- **Fixed-size encoding** (27 bits, exactly k on):
  - **Initialisation:** each individual is a uniformly random k-subset.
  - **Operators:** as in Steps 6 and 6f, on 27 bits.
    - BGWO: BGWO2 update with best-so-far leaders, sigmoid transfer with slope 10.
    - GA: tournament of 3, uniform crossover with p = 0.8, bit-flip mutation with p = 1/27 (the 1/n rule of Step 6), elitism 2.
    - BPSO: V-shaped |tanh(v)|, w from 0.9 to 0.4, c1 = c2 = 2, |v| ≤ 6.
  - **Repair** after every operator output: with more than k bits on, uniformly random on-bits are switched off; with fewer, uniformly random off-bits are switched on. The same RNG stream is used.
- **Reported per algorithm and k:**
  - test BA [95% CI] with a sign-flip test, macro F1, within- and across-participant session BA, and eye-proxy regression (b);
  - final inner F and inner BA per fold next to forced SFS (§9l);
  - channels per fold and their overlap with SFS, the Kuncheva index across folds;
  - convergence curves, unique evaluations and wall time.
- **Tests (stats_common tie rule, r_rb, paired 95% intervals):**
  - **Primary (Holm 6):** each metaheuristic vs §9l re-selection SFS at the same k (BGWO, GA, BPSO × k = 3, 4).
  - **Secondary (Holm 12):** each metaheuristic vs the random mean and vs MI top-k at the same k (the step6r baselines: same C, pool and seeds).
  - **Descriptive:** each vs §9l transfer; (b) vs SFS(b); final inner F vs SFS's per fold (n = 10); fold-level means.
- **Pre-stated reading:**
  - If no metaheuristic is significantly above forced SFS at either k (Holm), the paper states that at headset sizes the metaheuristics gave no advantage over greedy forward selection, at about 10 times the evaluations.
  - If a metaheuristic reaches a lower inner F than SFS but not a higher test BA, this is reported as overfitting of the inner objective.
- Script `step6p_fixedk.py`; outputs `cache/step6p/`, `step6p_runs.csv`, `step6p_per_participant.csv`, `step6p_convergence.csv`, `step6p_summary.csv`, `step6p_tests.csv`; log `step6p_run.log`. Run in the background.

## 12. Second-dataset replication

Inventories: `stepR0_*` (ds003846), `stepR0b_*` (blink polarity, rule in `stepR0b_blink_polarity_RULE.md`), `stepR0c_*` (VR-HAND). Only SFS is run (no BGWO, GA, BPSO, weight sensitivity, calibration or latency). Classifier everywhere: LDA(OAS) as §7. Features are z-scored within participant on retained windows (N1). Scripts `stepR2_*` … `stepR7_*`, one per step, each end to end from the raw data, with logs. Jobs longer than 10 min run in the background.

### 12.0 Findings under test (from ds003702)

| ID | Finding | Test |
|---|---|---|
| R1 | Full-montage SFS beats same-size random and MI-ranked subsets. | SFS vs random mean and vs MI top-k, same folds, Holm. |
| R2 | Full-montage selection picks the recording reference (CPz 9/10 folds). | Number of the 10 outer folds whose full-montage SFS subset contains the recording reference (ds003846: FCz; VR-HAND: CPz). Descriptive. |
| R3 | Transferred subsets lose accuracy under headset-constrained data; re-selection recovers it. | Transfer vs full-montage SFS; re-selected vs transfer. |
| R4 | Under eye regression, re-selected subsets fall below transferred ones; posterior restriction does not remove eye-shared variance. | Eye regression on transfer and re-selected subsets. |

### 12A. ds003846 v2.0.2 (Prediction Error)

**A0. Verified facts (R0, R0b).**
- **Participants:** 19 (sub-02 to sub-20; sub-01 not released). The README and participants.tsv agree with the folders on disk.
- **Recording:**
  - BrainAmp DC, actiCap 64. Reference **FCz** (not a recorded channel), ground Fpz.
  - 500 Hz nominal (sample interval 2000.02–2000.04 µs). Sample indices are taken from `events.tsv`.
  - 64 channels in every file: 63 typed EEG plus 1 typed EOG and named `Fp2`.
- **Conditions:** each feedback condition is a separate recording, made of three consecutive sub-blocks of 100 trials. The Visual/Vibro order is counterbalanced (Visual first for 10 participants, Vibro first for 9). EMS was recorded for 11 participants (102–105 trials) and is not used.
- **Trials:** 300 per condition per participant (75 mismatch / 225 match). Exception: sub-03 Vibro has 299 trials, split over two files (`Vibroerste100`, `Vibro101bis300`), which are treated as one block. Visual + Vibro total 11,399.
- **Touch markers:** the first `box:touched` marker per `trial_nr` is the event. In Vibro a second marker follows within 4 samples.
- **Motion:** HTCViveHead and HTCViveRightHand, 89.44–89.47 Hz effective, position, Euler angles and an LSL latency column. No eye tracking.
- **EOG-typed `Fp2` (R0b):**
  - 14/19 participants: blink ratio EOG/Fp1 0.641–1.195, all CIs ≥ 0.593, i.e. "stayed at Fp2".
  - The other 5 have bad or absent signal, not inverted blinks:
    - sub-12: EOG blink −0.09 µV, r(Fp1, EOG) −0.024/0.012.
    - sub-14: ratio 0.125.
    - sub-17: ratio 0.124.
    - sub-20: Fp1 very noisy (threshold 728 µV in Visual).
    - sub-15: no Fp1 blinks detected.
  - **Decision:** dataset-wide the channel is **scalp channel Fp2**. There is no recorded EOG in ds003846.
  - **R5 on ds003846 is proxy-only** (F7−F8, Fp2). The planned EOG-vs-proxy comparison cannot be made on this dataset.
  - The per-participant signal problems are left to the R2 bad-channel rules (expected: Fp2 in sub-12 and sub-14, Fp1 in sub-15 and sub-20). Their outcome is reported.

**D1 — Target and trials.**
- **Target:** mismatch (`normal_or_conflict = conflict`) vs match (`normal`) at the first `box:touched` marker. This is the feedback event; in mismatch trials it is triggered prematurely.
- **Trials:** Visual and Vibro only, all 19 participants.
- **Metric:** balanced accuracy, everywhere including the inner-CV fitness.
- **Class imbalance:** LDA priors are set equal, `priors=[0.5, 0.5]`, in every LDA (fitness, final models, baselines), to offset the 75/25 imbalance. This differs from ds003702, where classes were balanced and priors were empirical.

**D2 — Window.**
- [0, 0.5) s from the touch sample: 250 samples, half-open, the same length as ds003702.
- Checked in R0:
  - The shortest touch to next-spawn gap is 2.840 s, so no window reaches the next trial.
  - The shortest touch to `visualFeedback:off` gap is 0.002 s (Vibro, rare; 1st percentile 2.400 s). Feedback offset is part of the trial and is not excluded.
  - No window runs past the end of its file.

**D3 — Features.**
- **Set S (spectral):** the 9 features of §6 per channel (multitaper, bandwidth 4 Hz, 5 log band powers, 3 ratios, aperiodic slope).
- **Set T (time-domain):** mean amplitude in five 100-ms bins, [0,50), [50,100), … [200,250) samples, per channel, after the pipeline's filters. No baseline correction, because the pre-touch interval contains the reach.
- **Selection unit:** channels; a channel brings all of its features.
- **Choice of primary set, made on B1 only:**
  - B1 (all channels, full-montage pipeline) is run with S and with T on the same outer folds.
  - The set with the higher outer-test mean BA becomes primary; on an exact tie, T.
  - I then **stop and report both B1 values** before SFS or any later step is run. The record states that the choice was made on B1 only.
  - The other set is reported for B1 only.
- **Prior expectation (stated, not used to decide):** T, because the prediction-error response is an evoked potential.

**D4 — Nuisance term.**
- Feedback condition, visual vs vibro. The conditions were recorded as separate, counterbalanced blocks.
- γ = 0.5. Within-participant condition decodability uses 5 contiguous chunks per condition in trial order, as §7.
- The diagnostic across-participant condition BA is reported for every final subset.

**D5 — Folds.**
- Outer: `GroupKFold(n_splits=10, shuffle=True, random_state=0)` over the 19 participants, giving 9 folds of 2 and 1 of 1. The same folds are used for every method and both pipelines.
- Inner: `GroupKFold(5, shuffle=True, random_state=0)` on the outer-training participants.
- Both conditions of a participant are always on the same side of a split.

**D6 — Statistics.**
- `stats_common.py` unchanged: Wilcoxon signed-rank with the 1e-9 tie rule, Holm, rank-biserial r, one-sided sign-flip test against chance (10,000 permutations, seed 0), t-based 95 % CI across participants.
- Unit: participant.

**D7 — Known confounds** (paper limitations, and the reason R6 is required):
- **Reaction time:** mismatch feedback arrives early, so spawn to touch is shorter in mismatch trials. Median Visual 0.693 vs 0.983 s; Vibro 0.715 vs 1.060 s. Hand position, velocity and movement phase at the event therefore differ between classes.
- **Muscle artefacts** from reaching.
- **Eye movements** accompany reaching. There is no eye tracker and no recorded EOG (A0), so the ocular controls rely on frontal proxies.
- **Vibro condition:** the fingertip vibration motor is on during the window, a possible electrical or somatosensory confound. It is the same in both classes and is absorbed by the nuisance term.
- **Fp2 signal quality** differs between participants (A0).

**R2 — Preprocessing (two pipelines).**
- **Full-montage pipeline (as §4–5):**
  - Channels: 63 EEG + Fp2 = 64 scalp channels, plus FCz restored as a zero channel = 65.
  - Filters: notch 50/100 Hz, then 1–45 Hz zero-phase FIR.
  - Bad channels on a provisional average reference, using the §4 rules: robust z of log-variance > 5; SD < 0.1 µV; > 30 % of windows above 150 µV peak-to-peak.
  - Spherical-spline interpolation, then average reference over 65 channels.
  - Participant exclusion: more than 13 of 64 channels bad. This is the ds003702 proportion (12/59) scaled to 64 channels.
  - `BAD_gap`: every gap > 5 s between one trial's touch and the next spawn (block breaks and IPQ questions).
  - FastICA, 30 components, `random_state=0`, fit on the task period minus `BAD_gap`, decimation 2.
  - Ocular components are matched to the proxies F7−F8 and Fp2 (|r| ≥ 0.4) or MNE `find_bads_eog` z > 3. The protocol asked for matching to the recorded EOG, but there is none (A0).
  - A2 (flat or non-finite) and A3 (150 µV peak-to-peak on any of the 65 channels).
  - P1: a participant is kept if at least 20 mismatch trials survive in each condition.
- **Headset-constrained pipeline:**
  - FCz reference as recorded; notch and 1–45 Hz only. No interpolation, average reference or ICA.
  - FCz is not a channel.
  - A2/A3 are applied per evaluated subset, on that subset's channels only (as §9i-3).
- **Eye-proxy features:** the same feature set as primary (D3), from F7−F8 and Fp2.
  - Pre-ICA: full-montage pipeline after average reference and before ICA, as §9i-2 / Step 4.
  - Post-ICA: used for B5.
- **Reported:** bad channels per participant, ICA components removed, and trials removed by each rule per participant × condition × class.

**R2 implementation notes:**
- Window samples are 0-based round(onset × header rate). The `events.tsv` `sample` column is 1-based.
- Each file's rate is then set to the nominal 500 Hz before filtering, so the files of a participant can be concatenated. Header rates are 499.9925–499.9938 Hz; the relative difference is ≤ 1.5e-5.
- Bad-channel detection and ICA see a participant's Visual and Vibro files concatenated (each file filtered separately first).

**R3 — Full-montage analyses (nested CV, primary feature set).**
- **B1:** all 65 channels.
- **SFS:** add the channel that minimises F; stop when F is not strictly lower. F = 1·(1 − BA_target) + 0.05·k/65 + 0.5·max(0, BA_condition,within − 0.5).
- **Matched baselines per fold:**
  - 100 random subsets at the fold's k (`default_rng(fold)`).
  - MI top-k: per channel, the sum of `mutual_info_classif(random_state=0)` over its features, on training data.
- **B5:** LDA on the eye-proxy features alone, pre-ICA and post-ICA.
- **Reported:** selected channels per fold, inner F, number of evaluations; **R2 = number of folds containing FCz** (ds003702: CPz in 9/10).
- **Family R1 (Holm 2):** SFS vs random mean, SFS vs MI.
- **Chance:** sign-flip test for SFS and B1.

**R4 — Headset-constrained analyses.**
- **Transfer:** the R3 SFS fold subsets with FCz removed where chosen, evaluated under the headset pipeline. Folds left with 0 channels are reported as such and score BA = 0.5 for their participants.
- **Re-selection with SFS** under the headset pipeline (same F; k/65 denominator), from two pools:
  - **all64:** 63 EEG channels + Fp2.
  - **post25:** the 27-site posterior pool of `step6n_raw_sfs.py`, matched by name. PO5 and PO6 do not exist in ds003846, leaving 25 sites: CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 POz O1 O2 CP3 CP4 P5 P1 P2 P6 PO3 PO4 TP7 TP8 PO7 PO8 Oz.
- **Per pool and fold:** 100 random subsets at k, MI top-k, and all pool channels, under the same per-subset rules.
- **Family R3 (Holm 3):** transfer (headset) vs full-montage SFS; all64 vs transfer; post25 vs transfer.
- **Family R4-baselines (Holm 4 per pool):** re-selected vs random mean, vs MI, vs pool-all, vs transfer.

**R5 — Eye-signal control (proxy-only on ds003846).**
- **(b) Proxy regression, as §9i-2 / step6o:**
  - Regressors: the subset's features on the pre-ICA proxy features (F7−F8, Fp2), z-scored within participant on the same kept windows; non-finite values set to 0.
  - OLS with an intercept, fitted on outer-training kept windows; train and test residualised with the training coefficients.
  - Same trial set as the un-regressed run, whose BA must be reproduced exactly first.
  - Applied to transfer, all64 and post25.
- **(a) Frontal sites removed** (Fp*, AF*, F* incl. FC/FT): applied to all64, and to transfer if it has frontal sites.
- **Family R4 (Holm 4):** post25(b) vs post25; all64(b) vs all64; post25(b) vs transfer(b); all64(b) vs transfer(b).
- **Descriptive:** all64(a) vs all64, sign-flip test against chance for every (b) result.
- **Pre-stated reading (as §9j):** a drop under (b) is not by itself evidence of ocular contribution. The comparisons with transfer(b) say whether re-selection keeps more task information than the transferred subset under the same control.

**R6 — Movement control (required).**
- **Motion alignment:**
  - BIDS motion is taken as starting at EEG sample 0, at the effective rate in the motion JSON; the LSL latency column is used to verify this.
  - **Check before use:** hand speed time-locked to the touch markers must show the reach deceleration at the touch, in every participant.
  - If alignment fails for a participant, R6 is reported without that participant. If it fails for all, I stop and report.
- **Regressors per window [0, 0.5) s,** z-scored within participant on kept windows:
  1. mean hand speed;
  2. mean hand acceleration magnitude;
  3. mean hand distance to the cube. The cube position is not logged, so it is estimated label-free as the median hand position at the touch sample over all trials of that participant × condition × cube label (Left/Middle/Right). This estimate is a limitation.
  4. time from spawn to touch (the trial's reaction time);
  5. mean head angular speed, as the norm of the derivatives of the unwrapped Euler angles. The rotation order is not documented, so this is an approximation.
- **(m) Regression control:** OLS fitted on outer-training kept windows, as step6o. Applied to B1, full-montage SFS, transfer, all64 and post25.
  - **Family R6-reg (Holm 5):** each regressed vs un-regressed.
  - Sign-flip test against chance for each.
- **(s) Matched-subset control:**
  - **Scope:** within each participant × condition × 100-trial sub-block (`block_nr`), using trials kept by the full-montage pipeline.
  - **Matching:** each mismatch trial is paired with one match trial by greedy nearest-neighbour matching on hand speed at the touch sample, without replacement, in random order (`default_rng(0)`). Caliper 0.2 SD of within-participant hand speed; unmatched mismatch trials are dropped. The matched classes are 50/50.
  - **Balance report:** standardised mean difference of hand speed (and of the other four regressors) before and after matching.
  - **Re-run on the matched set:** B1, SFS, random (100) and MI top-k, full-montage pipeline, same folds.
  - **Family R6-matched (Holm 2):** SFS vs random mean, vs MI.
  - **Descriptive:** matched vs full-set BA for B1 and SFS.
  - Trial selection uses labels, but it is a fixed subsampling of the data made before CV and involves no model fitting. This is stated.

**R7 — Summary.** A table beside the ds003702 numbers (§9e–9j) listing every Holm family above with its members, and the trial counts kept per class and participant, in `REPLICATION_RESULTS.md`.

### 12B. VR-HAND hand-interaction data (not public)


**B0. Verified facts (R0c and lab documentation).**
- **Participants:** 20 (P01 P02 P05 P06 P09 P10 P15 P16 P17 P21 P26 P28 P29 P30 P31 P32 P33 P36 P39 P41).
- **Hardware:** ANT eego sports, waveguard 64; Meta Quest Pro.
- **Reference and ground:** **reference CPz, ground AFz, confirmed from the lab's electrode map**, the same reference as ds003702. CPz and AFz are not recorded channels. The EEGLAB ref field says `common`.
- **Channels:** 64 = 61 scalp + M1, M2, EOG; 512 Hz.
- **Pre-applied processing:** 0.1 Hz high-pass only (EEGLAB `pop_eegfiltnew`, in all 160 files). There is no re-reference, ICA, interpolation or rejection in the history.
- **Data used:** the continuous `ConLeft`/`ConRight` files. The E11–E23 files are epochs cut from them (`pop_epoch`) and are not used. **Both rest and active windows must come from the continuous files:** the E files cover only −1 to +10 s around each cue and do not contain the rest period.
- **Markers 4 and 5 are each logged twice, 0–2 samples apart** (authors' inspection of P01). They are de-duplicated before any use: a marker of the same code within ≤ 2 samples of the previous one is dropped. Counts before and after, and any same-code pairs 3–10 samples apart, are reported in R0d.
- **Design:**
  - Cue codes 11/12/13 (left hand) and 21/22/23 (right hand) = Near / Ray / GoGo.
  - Each 10-s selection task is preceded by marker 10: **a 5-s fixation cross**. Rest-to-cue is 5.117–5.951 s.
  - Cue-to-cue is 15.24–16.14 s.
- **Trials:** 12 per cue code per participant, except P02 with 15 (1,458 in all). **P02 is restricted to the first 12 cues per code in recording order**, giving the 1,440 primary trials; the 18 extra trials are reported, not analysed.
- **EOG channel:**
  - Constant (SD ≈ 4e-15 µV) in every file of 9 participants (P01 P05 P10 P31 P32 P33 P36 P39 P41).
  - Live in every file of 11 (P02 P06 P09 P15 P16 P17 P21 P26 P28 P29 P30).
  - The protocol's criterion (≥ 15 with a live EOG) is therefore **not met**. VR-HAND is run as a **proxy-based** replication on all 20 participants, with an EOG-vs-proxy comparison on the 11.
- **Mastoids:** P32's M1 and M2 are extremely noisy (SD up to 3,632 µV). Mastoids are not used as scalp channels.
- **Behaviour:** marker 4 (taken to be first reach; meaning from the lab's behavioural report, not from the files) comes within 2.5 s of the cue in 943/1,458 trials, and within 0.5 s in 1.
- **Availability:** the data are not public; they are available from the data owners on reasonable request.

**C1 — Target, windows, features.**
- **Target:** rest vs active interaction.
  - **Rest:**
    - **Primary:** fixation (marker 10) + [3, 5) s.
    - **Secondary:** fixation + [1, 3) s, reported for B1 and full-montage SFS only, like the secondary active window.
    - Reason: the early window contains post-task recovery (R0e: more blinks and larger F7−F8 excursions) and probably the post-movement beta rebound.
    - Both come from the continuous files.
  - **Active:**
    - **Primary:** cue + [4, 6) s, steady selection.
    - **Secondary:** cue + [0.5, 2.5) s. It is reported for B1 and full-montage SFS only, on the same folds.
  - Each window is 1,024 samples at 512 Hz, half-open. Every kept trial gives one rest window and one active window, so the classes are balanced and the empirical priors are equal.
  - **Trial exclusion:** trials with no pinch (marker 5, after de-duplication) within cue + [0, 10) s are excluded, both windows together. Counts are reported per participant in R0d.
  - All six cue codes are pooled.
- **Features:** set S only (9 spectral features, §6, multitaper bandwidth 4 Hz). With 2-s windows this gives 7 low-bias tapers rather than 1. The target is not an evoked response, so set T is not used.
- **No resampling;** windows are defined in samples.

**C2 — Nuisance, folds, statistics.**
- **Nuisance:** hand block (Left vs Right file), γ = 0.5, within-participant decodability with 5 contiguous chunks per block. Whether the block order was counterbalanced is not documented, so the order is reported from the file metadata if available, otherwise stated as unknown.
- **Folds:** outer `GroupKFold(10, shuffle=True, random_state=0)` over 20 participants (2 per fold); inner 5-fold grouped.
- **Statistics:** as D6.

**C3 — Known confounds.**
- **Fixation vs visual search.** Rest is a fixation cross and active is visual search plus selection, so **rest vs active is also fixation vs eye movement**. Eye movements are a strong, systematic confound of the target itself.
- **Movement.** Reach onset falls inside the active window in most trials, so muscle and motor activity differ by class.
- **Fixed order.** Rest always precedes active within each trial.
- **Anticipation.** The primary rest window ends 0.117–0.951 s before the cue (fixation-to-cue 5.117–5.951 s), so it may contain anticipation of the upcoming task.
- **Display.** The visual input differs (fixation cross vs scene with targets).
- **EOG** is missing in 9/20 participants.
- **Hand kinematics and arm EMG** were recorded (Unity, Shimmer, in `.xdf`) but are not in the `.set` files. A movement control is not part of this section.

**C-R2 — Preprocessing.**
- **Full-montage pipeline:** as 12A R2, but with 61 scalp channels + CPz restored as a zero channel = 62. M1, M2 and EOG are excluded from the montage.
  - Exclusion: more than 12 of 61 channels bad.
  - `BAD_gap`: any gap > 5 s with no trial markers.
  - ICA ocular matching uses the proxies F7−F8 and Fp2 for all 20, so the pipeline is the same for everyone.
  - A3: 150 µV peak-to-peak over 62 channels, on both windows of a trial (removed together).
  - P1: at least 20 trials survive per hand block.
- **Headset-constrained pipeline:** CPz reference as recorded, notch 50/100 Hz and 1–45 Hz, no ICA, CPz is not a channel; A2/A3 per subset.
- **Eye features (pre-ICA):** proxies F7−F8 and Fp2 for all 20. For the 11 with a live EOG, also the EOG channel (as recorded, CPz reference) and EOG paired with F7−F8.

**C-R3 to C-R5.** As 12A R3–R5, with these substitutions:
- Recording reference: **CPz** (R2 count = folds containing CPz).
- Montage: 62 channels; k/62 in F.
- Pools: **all61** and **post27**. All 27 sites of the step6n list exist in VR-HAND.
- **R5 proxy arm:** all 20 participants, families as 12A R5.
- **R5 EOG arm (new):** on the 11 participants with a live EOG, using the same outer fold subsets.
  - Regression (b) is fitted separately with (i) the EOG features (EOG + F7−F8) and (ii) the proxy features (Fp2 + F7−F8), each OLS on outer-training kept windows **of those 11 participants only**.
  - Applied to transfer, all61 and post27.
  - **Reported:**
    - per-participant BA under (i) and (ii), and their difference;
    - Wilcoxon (i) vs (ii) per subset type, Holm 3, labelled as **n = 11, exploratory**;
    - R² of the proxy features predicting each EOG feature, and the correlation between the EOG and Fp2 channels.

**C-E — Eye controls for VR-HAND.**
1. **Proxy regression (b):** F7−F8 and Fp2, as 12A R5. Applied to full-montage SFS, transfer, all61 and post27.
2. **Proxy + blink-count regression (b+):** as (b), with the per-window FP1 and FP2 blink counts (R0d rule; peak inside the window) added as 2 further regressors, z-scored within participant on kept windows. All 20 participants. Applied to full-montage SFS, transfer, all61 and post27.
   - **Family (Holm 4):** (b+) vs (b), per subset type.
   - **Descriptive:** sign-flip test against chance for each (b+).
3. **Blink-free segments (f)** (option 1; replaces the window-dropping version, which was feasible for only 4/20 participants):
   - **Blinks:** FP1 and FP2 peaks pooled, detected by the R0d rule (1–15 Hz, per-file threshold).
   - **Search periods:**
     - rest = fixation onset (marker 10) + 0.5 s up to the cue;
     - active = cue + [4, 9) s (changed from [3, 9), so that segments align with the primary active window).
   - **Segment:** 2 s (1,024 samples). In each period, take the **first** start sample (scanning sample by sample from the period start) such that the segment lies wholly in the period and no blink peak falls inside it or within 0.3 s (154 samples) of either end. The margin may extend outside the period.
   - **Applies to:** pinch-kept trials only. The same rule is used for both classes.
   - **Outcome per period:** a trial yields at most one rest and one active segment. A period with no valid segment yields none, and windows are kept per class independently.
   - **Inclusion:** a participant is included if at least 20 trials yield a segment in **each** class.
   - **Re-run on the included participants:** B1, SFS, 100 random subsets at k and MI top-k, full-montage pipeline, same outer folds restricted to them. LDA priors equal.
   - **Family (Holm 2):** blink-free SFS vs random mean, vs MI.
   - **Descriptive:** blink-free vs primary-window BA for B1 and SFS on the same participants.
   - **Also reported (timing confound):** the distribution of segment start offsets per class.
   - **Count first (R0e, no decoding):** trials and participants meeting the rule are reported before this control is run.

**C-R0d — Descriptive check, run before the rest of 12B is finalised** (no decoding; `stepR0d_cisir_eye_emg.py`).
- **Data:** all 20 participants, continuous files, CPz reference as recorded. P02 is restricted to the first 12 cues per code. Markers 4/5 are de-duplicated as in B0.
- **Windows:**
  - rest = 10 + [1, 3) s;
  - active-primary = cue + [4, 6) s;
  - active-secondary = cue + [0.5, 2.5) s.
  - Reported for all trials and for pinch-kept trials.
- **Blinks:**
  - FP1 and FP2 separately, zero-phase FIR 1–15 Hz per file.
  - Peaks above max(50 µV, median + 5 × 1.4826 × MAD) of that file's filtered channel, at least 0.5 s apart; peaks above 1,000 µV are dropped. This is the R0b rule.
  - A blink belongs to a window if its peak sample lies inside it.
  - Reported per participant and class: mean blinks per window, and the share of windows with at least 1 blink.
- **Horizontal EOG proxy:** F7−F8, 1–15 Hz, peak-to-peak per window (median per participant and class).
- **Muscle:** notch 50 and 100 Hz, then band-pass 30–100 Hz, RMS per window at T7, T8, FT7 and FT8. Reported as the mean over the 4 channels (median per participant and class) and per channel in the CSV.
- **Also reported:**
  - marker 4/5 counts before and after de-duplication;
  - same-code pairs 3–10 samples apart;
  - trials without a pinch in cue + [0, 10) s, per participant.
- **Paired summary:** per-participant differences, rest minus each active window, with the Wilcoxon test from `stats_common` (descriptive, no correction).
- **Record (`stepR0d_*`).** Means over 20 participants, pinch-kept trials:

  | Measure | Rest | Active +4 to +6 s | Active +0.5 to +2.5 s |
  |---|---|---|---|
  | FP1 blinks per window | 1.370 | 0.311 | 0.208 |
  | Share of windows with an FP1 blink | 0.852 | 0.278 | 0.180 |
  | F7−F8 peak-to-peak (µV) | 74.8 | 35.0 | 39.4 |
  | 30–100 Hz RMS (µV) | 4.98 | 4.43 | 4.44 |

  - **Direction by participant:** blinks are higher in rest than in either active window in 20/20 participants. F7−F8 peak-to-peak is higher in rest in 20/20 (vs +4 to +6 s) and 19/20 (vs +0.5 to +2.5 s). 30–100 Hz RMS is higher in rest in 17/20 and 15/20.
  - **Pinch exclusion:** 51 of 1,440 trials (P15: 12).
  - **De-duplication:** markers 4/5 are duplicated in 34 of 40 files. In the Right files of P31, P32, P33, P36, P39 and P41 they are logged once. No same-code pairs are 3–10 samples apart.
  - **Blink-free control (f) is not feasible as specified:** only 4/20 participants (P01, P06, P15, P29) have ≥ 20 blink-free rest windows. That is 201 of 1,389 rest windows, 0 for P02. The authors chose option 1, blink-free segments (C-E 3), plus option 2, blink-count regression (C-E 2).

**C-R0e — Counts for C-E 3 and early-vs-late rest** (descriptive, no decoding; `stepR0e_cisir_segments.py`).
- **Counts:** the C-E 3 rule is applied to all 20 participants. Reported:
  - trials with a rest segment, with an active segment, and with both, per participant;
  - the participants meeting ≥ 20 per class;
  - segment start offsets (rest: from fixation onset; active: from the cue).
- **Early vs late rest (descriptive), all pinch-kept trials:**
  - early = fixation + [1, 3) s, the same as the primary rest window;
  - late = fixation + [3, 5) s, 2 s long, ending 0.117–0.951 s before the cue.
  - The R0d measures are compared: FP1/FP2 blinks per window and share with ≥ 1 blink, F7−F8 peak-to-peak, and 30–100 Hz RMS at T7/T8/FT7/FT8. Per participant, with a paired Wilcoxon (early vs late) from `stats_common`, no correction.
  - **Question:** whether the early rest window reflects post-task recovery (blink rebound, hand lowering, eyes returning to the cross).
- **Record (`stepR0e_*`).**
  - **C-E 3 counts** (pinch-kept trials, 1,389):

    | Result | Value |
    |---|---|
    | Trials with a rest segment | 507 |
    | Trials with an active segment | 1,282 |
    | Trials with both | 488 |
    | Participants meeting ≥ 20 per class | **11/20**: P01 P06 P15 P16 P17 P26 P29 P30 P31 P32 P41 (441 rest, 727 active segments) |
    | Participants failing, on rest | P02 1, P05 6, P09 13, P10 1, P21 15, P28 17, P33 8, P36 3, P39 2 |

  - **Start offsets:**
    - Rest segments start at fixation + 0.500–3.553 s (median 1.852).
    - Active segments start at cue + 3.000 s in 995/1,282 (median 3.000, 90th percentile 4.965). In practice, the blink-free active segment is mostly cue + [3, 5) s, not the primary [4, 6) s.
  - **Early vs late rest** (means over 20; early − late; descriptive Wilcoxon):

    | Measure | Early | Late | Higher in early |
    |---|---|---|---|
    | FP1 blinks per window | 1.370 | 1.023 | 17/20, p = 0.0001 |
    | FP2 blinks per window | 1.398 | 1.032 | 17/20, p = 0.0001 |
    | Share of windows with an FP1 blink | 0.852 | 0.668 | 17/20, 2 tied, p = 0.0002 |
    | F7−F8 peak-to-peak (µV) | 74.8 | 61.7 | 16/20, p = 0.0004 |
    | 30–100 Hz RMS (µV) | 4.98 | 4.79 | 12/20, p = 0.083 |

  - **Reading (descriptive):** the early rest window carries more blinks and larger horizontal-EOG excursions than the late one, which fits a post-task blink rebound and eyes returning to the cross. The temporal 30–100 Hz band shows no clear early/late difference. These temporal sites do not measure the arm, so hand lowering is not tested here.
  - The late rest window still has more blinks than either active window (1.023 vs 0.311 and 0.208 per window, R0d), so recovery does not explain the whole rest/active blink difference.
  - The rest window was later changed by the authors to fixation + [3, 5) s primary (see C1).
- **Recount under the changed active search period, cue + [4, 9) s** (`stepR0e_*` re-run; the counts above used [3, 9)):

  | Result | Value |
  |---|---|
  | Trials with a rest segment | 507 (unchanged) |
  | Trials with an active segment | 1,236 |
  | Trials with both | 475 |
  | Participants meeting ≥ 20 per class | **11/20**, the same 11: P01 P06 P15 P16 P17 P26 P29 P30 P31 P32 P41 (441 rest, 715 active segments) |

  - Active segments start at cue + 4.000 s in 905/1,236 (median 4.000, 90th percentile 5.787).
  - Rest segments start at fixation + 0.500–3.553 s (median 1.852). They therefore usually overlap the **early** rest period, not the primary rest window [3, 5). This is a timing mismatch within the control, and it is stated with its results.
  - **Coverage:** the blink-free control covers only participants with few fixation blinks (11/20; every failing participant fails on rest). Its results do not generalise to the frequent blinkers.

- **Synchronisation criterion:**
  - The marker stream in the `.xdf` must reproduce the `.set` marker sequence (codes 10, 11–13, 21–23) for each file, one-to-one.
  - A linear fit of `.set` marker times on `.xdf` LSL times must leave a median absolute residual ≤ 5 ms and a maximum ≤ 20 ms.
  - Participants failing this are excluded from C-G and listed.
- **Gaze features per window** (rest and active, the same windows as C1), from the Quest Pro combined gaze direction:
  1. Mean gaze angular speed (°/s).
  2. Saccade count: I-VT, angular speed > 30 °/s for ≥ 2 consecutive samples, events merged if < 20 ms apart.
  3. Gaze dispersion: the range of azimuth plus the range of elevation (°).
  4. Blink count, only if eye openness is available: openness < 0.2 for ≥ 50 ms. Otherwise this feature is omitted and that is stated.
- **Control (g):**
  - The subset's features are regressed on the z-scored gaze features (within participant, on kept windows), OLS with an intercept fitted on outer-training kept windows, as step6o.
  - Applied to full-montage SFS, transfer, all61 and post27.
- **Family (Holm 4):** (g) vs the proxy regression (b), per subset type.
- **Descriptive:** (g) vs un-regressed; sign-flip test against chance for each (g); per-class means of each gaze feature.
- **Sample:** C-G uses the participants with synchronised gaze. Every C-G comparison is made on that same set of participants.

### 12C. Holm families (summary)

| Family | Members | Dataset |
|---|---|---|
| R1 | SFS vs random mean; SFS vs MI (full montage) | each |
| R3 | transfer vs full-montage SFS; all-pool vs transfer; posterior-pool vs transfer | each |
| R4-baselines | per pool: re-selected vs random mean, MI, pool-all, transfer | each (×2 pools) |
| R4 (eye) | post(b) vs post; all(b) vs all; post(b) vs transfer(b); all(b) vs transfer(b) | each |
| R5-EOG (exploratory) | EOG-reg vs proxy-reg for transfer, all61, post27 (n = 11) | VR-HAND |
| C-E 2 | (b+) vs (b) for full-montage SFS, transfer, all61, post27 | VR-HAND |
| C-E 3 | blink-free SFS vs random mean; vs MI (11 participants) | VR-HAND |
| R6-reg | (m) vs un-regressed for B1, SFS, transfer, all64, post25 | ds003846 |
| R6-matched | matched SFS vs random mean; vs MI | ds003846 |
| C-G | (g) vs (b) for SFS, transfer, all61, post27 | VR-HAND, conditional |

R2 (reference chosen) is a count, not a test. Chance tests are one-sided sign-flip tests, reported per model, outside the Holm families.

### 12D. Stop points
1. After R2 preprocessing of each dataset: survival tables.
2. **ds003846, after B1 for sets S and T:** report both, fix the primary set by the D3 rule, and wait.
3. After each of R3, R4, R5, R6 (and C-G if it runs).

### 12E. R2 amendment: eye proxies and dead frontal channels

- **Why:** in the first R2 run, the unchanged §4 bad-channel rules flagged blink-heavy frontal channels and interpolated them before ICA (`check_R2_frontal_bads.py` / `.csv`):
  - VR-HAND: FP1, FPZ and FP2 were flagged in 15/20 participants.
  - ds003846: Fp1 or Fp2 was flagged in 9/19.
  - The proxies used for ICA matching and the pre-ICA proxy features were therefore partly interpolated signals.
  - ds003702 had the same issue, smaller: Fp2 was interpolated in 9/47 (`step4_preprocessing_log.csv`). This is stated in the paper.
- **Bad-channel rules:** unchanged (§4).
- **Eye proxies, both datasets:**
  - Taken from the **recorded** F7, F8 and Fp2 signals: filtered (notch 50/100 Hz, 1–45 Hz), at the recording reference (ds003846 FCz, VR-HAND CPz), **before interpolation**.
  - Used for ICA component matching (|r| ≥ 0.4 or `find_bads_eog` z > 3) and for the pre-ICA proxy features in R5 and B5.
  - F7−F8 does not depend on the reference.
  - Post-ICA proxies (B5) still come from the full montage after ICA.
- **Vertical-proxy backup:** the recorded Fp2, switching to the recorded **Fp1** only where R0b showed Fp2 to be dead (ds003846 sub-12, sub-14). §12 contained no earlier Fp1 fallback rule; this is the only one.
- **Dead channels, one-off decision from R0b (not a new rule):**
  - ds003846 sub-12 Fp2, sub-14 Fp2 and sub-15 Fp1 are marked bad and interpolated.
  - Confirmation criterion: max |r| with the nearest neighbours (AF4/AF8 for Fp2, AF3/AF7 for Fp1) < 0.3 in both files. Same filters as R2, whole file. `check_R2_dead_fp.py` / `.csv`:

    | Channel | File | SD (µV) | r with neighbour 1 | r with neighbour 2 | r with opposite Fp |
    |---|---|---|---|---|---|
    | sub-12 Fp2 | Visual | 1.067 | AF4 0.036 | AF8 0.027 | Fp1 0.013 |
    | sub-12 Fp2 | Vibro | 1.035 | AF4 −0.015 | AF8 −0.020 | Fp1 −0.019 |
    | sub-14 Fp2 | Visual | 203.558 | AF4 0.067 | AF8 0.066 | Fp1 0.051 |
    | sub-14 Fp2 | Vibro | 183.076 | AF4 0.021 | AF8 0.023 | Fp1 0.009 |
    | sub-15 Fp1 | Visual | 1.259 | AF3 −0.032 | AF7 −0.067 | Fp2 −0.083 |
    | sub-15 Fp1 | Vibro | 1.589 | AF3 −0.003 | AF7 −0.054 | Fp2 −0.056 |

  - All three are confirmed dead. sub-12 Fp2 and sub-15 Fp1 are near-flat; sub-14 Fp2 carries large, unrelated noise.
- **Reporting:** for each dataset, the number of participants with each Fp channel interpolated, and the trigger (`forced`, `variance`, `ptp150`, `flat`), from the re-run's `stepR2_*_log.csv`.

**12E.1 Vertical-proxy rule for ds003846, and the component-match diagnostic** (no decoding).
- **Rule:**
  - Every ds003846 participant's vertical proxy is the recorded Fp2, unless its R0b blink ratio (Fp2/Fp1) is below 0.5. In that case it is the recorded Fp1, unless Fp1 is dead.
  - R0b ratios below 0.5: sub-12 −0.001, sub-14 0.125, sub-17 0.124, sub-20 0.131. The rule therefore changes sub-12, sub-14, sub-17 and sub-20 only.
  - sub-15 has no R0b ratio (no Fp1 blinks detected) and a dead Fp1, so it keeps the recorded Fp2.
  - **Pending:** the rule is applied to sub-17 and sub-20 only if the diagnostic below shows recovery. sub-12 and sub-14 already use Fp1 (12E).
- **Diagnostic for sub-16, sub-17, sub-20:**
  - The ICA is fitted once, exactly as in R2. The fit does not depend on the proxy.
  - Three proxy choices are scored:
    - (i) run 1: average-referenced, interpolated F7−F8 and Fp2;
    - (ii) run 2: recorded F7−F8 and recorded Fp2;
    - (iii) candidate: recorded F7−F8 and recorded Fp1.
  - Reported per choice: the components with |r| ≥ 0.4 and with `find_bads_eog` z > 3, for each proxy separately; the excluded set; and trial survival (A2/A3, 150 µV, 65 channels) per condition × class.
- **"Recovers":** for each of sub-17 and sub-20, the candidate (iii) recovers blink-component removal if both hold:
  - (a) at least one component reaches |r| ≥ 0.4 with the recorded Fp1;
  - (b) trial survival under (iii) is ≥ 95 % of survival under (i).
  - If both participants recover, the rule is applied and R2 is re-run for ds003846. Otherwise they keep the recorded Fp2, and the weak vertical proxy is recorded as a limitation.
  - If exactly one recovers, the rule is applied to that participant only.
- **sub-16:** the cause of its drop is identified (proxy, bad-channel count at the limit of 13, or other). Nothing changes unless the cause is the proxy.
- **Result (`check_R2_component_match.py` / `.csv` / `_survival.csv`).** The ICA fit reproduces the run-2 excluded components exactly in all three participants.

  | Participant | (i) run 1 interpolated: ICs, kept | (ii) recorded Fp2: ICs, kept (% of i) | (iii) recorded Fp1: ICs, kept (% of i) |
  |---|---|---|---|
  | sub-16 | 0 1 2; 574 | 0 1; 531 (92.5) | 0 1; 531 (92.5) |
  | sub-17 | 0 1 3 5; 531 | 1 3 5 9; 380 (71.6) | 1 3 5 9; 380 (71.6) |
  | sub-20 | 0 1 3; 580 | 1 3 7; 412 (71.0) | 1 7 23; 306 (52.8) |

  - **sub-17: not recovered.** No component reaches |r| ≥ 0.4 with the recorded Fp1 (max 0.389, IC3), and survival stays at 71.6 %. The vertical proxy is not the cause: the recorded Fp2 matches IC1 and IC3, as the interpolated one did. The loss is **IC0**, matched by the interpolated F7−F8 (|r| = 0.869) but not by the recorded F7−F8. **F7 is one of sub-17's bad channels.**
  - **sub-20: not recovered.** The recorded Fp1 reaches no |r| ≥ 0.4 (max 0.132), and survival falls to 52.8 %. The loss is **IC0**, matched by the interpolated Fp2 (|r| = 0.941) but by neither the recorded Fp2 nor the recorded Fp1. IC1 is likewise lost on the horizontal side (interpolated F7−F8 0.779). **Fp1, Fp2 and F8 are all among sub-20's bad channels.**
  - **sub-16: the cause is the proxy.** Its bad channels (13) are identical in both runs, so the bad-channel limit is not the cause. IC0 (vertical, |r| = 0.974 with the recorded Fp2, 0.977 with Fp1) and IC1 (horizontal, 0.964) are matched in every choice. The difference is **IC2**, excluded in run 1 only through `find_bads_eog` z > 3 with the interpolated Fp2 (|r| = 0.198).
  - **Decision under the rule above:** sub-17 and sub-20 are not recovered, so they keep the recorded Fp2 and **R2 is not re-run**. The vertical-proxy rule in effect changes only sub-12 and sub-14 (dead Fp2), as already applied.
  - **Limitation:** in sub-17 and sub-20 the recorded proxy electrodes are themselves flagged bad (sub-17 F7; sub-20 Fp1, Fp2, F8). Their recorded proxies miss ocular components that the interpolated proxies matched, so ocular correction and the proxy regressors are weaker for these two participants.
  - **Open:** sub-16's drop is proxy-caused, but no change was made for it.

**12E.2 Final proxy definition** (replaces the recorded-signal proxies of 12E and the rule of 12E.1).
- **Definition:** the eye proxies are computed **exactly as in ds003702**: from the data after bad-channel interpolation, at average reference, before ICA. They are used for ICA component matching and for the pre-ICA R5/B5 proxy features, in both datasets. This restores the run-1 proxies.
- **Reason, with the evidence of 12E.1:** where a proxy electrode is itself faulty, the interpolated proxies recovered ocular components that the recorded electrodes missed.
  - sub-16: IC2.
  - sub-17: IC0 (|r| = 0.869 with interpolated F7−F8; F7 bad).
  - sub-20: IC0 (|r| = 0.941 with interpolated Fp2; Fp1, Fp2 and F8 bad).
  - With recorded proxies these participants kept 92.5 %, 71.6 % and 71.0 % of their run-1 trials.
- **Kept from the detour:**
  - ds003846 sub-12 Fp2, sub-14 Fp2 and sub-15 Fp1 are forced bad (dead, 12E).
  - The vertical proxy uses Fp1 for sub-12 and sub-14 (average reference, after interpolation).
- **Check:** each participant's trial survival is compared with run 1. Participants other than sub-12, sub-14 and sub-15 are expected within ±10 trials. If that holds, R3 proceeds.

**12E.3 R2 final run and the D3 choice.**
- **R2 survival vs run 1:** every participant with a run-1 value is identical (difference 0) in both datasets, except ds003846 sub-12, which has −1 (440 → 439; Fp2 forced bad, vertical proxy Fp1). sub-03 has no recorded run-1 value (now 556 of 599). All 19 + 20 participants are included.
- **ds003846 kept trials:** visual 1,278 mismatch / 3,879 match; vibro 1,277 / 3,821.
- **D3, primary feature set for ds003846, fixed on B1 only** (`stepR3a_b1.py`, outer 10-fold, LDA(OAS), equal priors, 19 participants, 10,255 trials):

  | Set | Mean BA [95 % CI] | SD | Mean macro F1 | Sign-flip p |
  |---|---|---|---|---|
  | S (9 spectral × 65) | 0.5984 [0.5701, 0.6268] | 0.0588 | 0.5695 | 0.0001 |
  | T (5 time bins × 65) | 0.7486 [0.6990, 0.7983] | 0.1030 | 0.7255 | 0.0001 |

  By the D3 rule (higher mean B1 BA), **set T is primary for ds003846**. The choice was made on B1 only. Set S is reported for B1 only.
- **VR-HAND B1** (set S, 20 participants):
  - primary windows: 0.8919 [0.8636, 0.9201];
  - secondary windows: 0.9205 [0.8890, 0.9519].

**12F. Additions before R3 SFS**
- **B5b (VR-HAND, descriptive):** LDA(OAS) on the per-window FP1 and FP2 blink counts only (2 features). The counts come from the R0d rule on the raw recording (1–15 Hz, per-file threshold; stored with the R2 windows). Same rows, within-participant z-scoring and outer folds as VR-HAND B1 primary. Reported with per-participant BA, mean [95 % CI] and the sign-flip test. Not in any Holm family.
- **Feature match (ds003846):** B5 and the R5 proxy regression use the decoder's feature set, i.e. the **set-T** time-bin features (5 bins) of F7−F8 and Fp2 (Fp1 for sub-12, sub-14): 10 proxy features, pre-ICA for R5, pre- and post-ICA for B5. VR-HAND uses set S (9 × 2 = 18 proxy features).

**12G. Additions before R4**
- **Empty transferred subsets:**
  - In ds003846 folds 0, 3 and 4 the full-montage SFS subset is FCz alone. Removing the recording reference leaves no channels.
  - The participants in those folds score **BA = 0.5** under transfer. That is 6 participants: sub-03 and sub-12 (fold 0), sub-06 and sub-08 (fold 3), sub-04 and sub-07 (fold 4).
  - **Sensitivity:** the R3 family (transfer vs full-montage SFS; all-pool vs transfer; posterior-pool vs transfer) and the transfer rows of the R4-baselines families are repeated excluding these 6 participants (n = 13).
- **Posterior pool, matched by name (case-insensitive) to each headset montage before re-selection:**
  - **ds003846: 25 of 27.** CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 POz O1 O2 CP3 CP4 P5 P1 P2 P6 PO3 PO4 TP7 TP8 PO7 PO8 Oz. PO5 and PO6 are absent.
  - **VR-HAND: 27 of 27.** CP5 CP1 CP2 CP6 P7 P3 PZ P4 P8 POZ O1 O2 CP3 CP4 P5 P1 P2 P6 PO5 PO3 PO4 PO6 TP7 TP8 PO7 PO8 OZ.
- **All-sites pool (headset):**
  - ds003846: 64 channels (63 EEG + Fp2).
  - VR-HAND: 61 channels.
  - The recording reference is not a channel in either.
- **R4 implementation (as 12A R4 / §9i-3):**
  - Headset features: set T for ds003846, set S for VR-HAND.
  - A2/A3 are applied per evaluated subset, on its channels only. In VR-HAND a trial is dropped if either primary window fails.
  - Within-participant z-scoring is done on the kept rows of each subset.
  - Inner participant folds: GroupKFold(5, shuffle, seed 0) on the outer-training participants.
  - Penalty denominator: k/65 (ds003846) or k/62 (VR-HAND).
  - MI top-k uses each channel's own kept rows (outer-training).
  - Pool-all is evaluated with the rules applied to all pool channels.

**12H. Minimum-trials rule, Discussion note, and R5–R7 implementation**
- **Minimum-trials rule (all per-subset results from R4 on):**
  - A participant's result for a subset counts only if **at least 20 trials per class** survive that subset's A2/A3 rules in the participant's outer-test data. Otherwise it is marked **missing**.
  - Missing values are dropped pairwise in the Wilcoxon tests and from the means.
  - The number of affected participants is reported per model.
  - The rule applies to every evaluated subset (selected, transferred, random, MI, pool-all, regressed variants). For random subsets, the mean is over the draws that meet it.
  - In VR-HAND a "trial" is a rest–active window pair; in the blink-free control (C-E 3) it is a window.
  - R4 tables are recomputed with the rule from the saved subsets, with no new search (`stepR4_headset.py` evaluation pass).
- **Note for the Discussion:** when a subset contains blink-heavy sites, per-subset rejection drops the trials that blink. Those subsets are therefore evaluated on low-blink trials. Examples:
  - VR-HAND all-sites re-selection with FP1/FPZ/FP2 (folds 2, 3, 5, 6, 9) kept 954–1,076 of 2,776 rows.
  - ds003846 sub-16 kept 24 of 600 trials with F7/PO10.
  - The kept-trial count of every subset is reported in the R4 and R5 tables.
- **R5 implementation:**
  - Proxy regression (b) is as §9i-2 / step6o: the subset's features on the pre-ICA proxy features of the decoder's feature set, z-scored within participant on the same kept rows, non-finite values set to 0. OLS with an intercept, fitted on outer-training kept rows; train and test residualised with the training coefficients; LDA (equal priors for ds003846).
  - (b) is applied to transfer, all and post (headset features). In VR-HAND it is also applied to full-montage SFS (full-montage features and rows).
  - (a) frontal removed (Fp*, AF*, F* incl. FC/FT) is applied to the all-pool subsets, and to transfer if it contains such sites. Trial set: the un-regressed run's.
  - VR-HAND (b+) adds the FP1/FP2 blink counts.
  - VR-HAND EOG arm: on the 11 live-EOG participants, (i) EOG-channel set-S + F7−F8 set-S features vs (ii) Fp2 + F7−F8 proxy features, each fitted on those participants' outer-training kept rows. Also reported: R² of the proxy features predicting each EOG feature, and the per-participant correlation between the EOG-channel and Fp2 features. Raw-signal correlation cannot be computed, because only features are stored.
  - VR-HAND blink-free control (f): the R3 SFS machinery on the segment rows of the 11 participants of C-E 3, with the outer folds of stepR3a restricted to them. Folds without a test participant are skipped. Equal priors.
  - VR-HAND secondary windows: full-montage SFS (and random / MI) on the secondary rows, same folds, reported descriptively.
- **R6 implementation (ds003846):**
  - **Motion time base:** sample i at t = i / SamplingFrequencyEffective (motion JSON), shifted by the `scans.tsv` acq_time difference between the motion stream and the EEG file. Motion starts 0.017–0.029 s before the EEG.
  - **Kinematics:** hand speed and acceleration from `np.gradient` of the hand position; head angular speed from the unwrapped Euler angles. No smoothing.
  - **Alignment check:**
    - Per participant and file, the grand-mean hand speed from −1 to +1 s around the touch must peak within [−0.6, 0] s.
    - The mean speed in [+0.3, +0.8] s must be < 50 % of that peak.
    - Files failing this are excluded from R6 and listed. If every file fails, R6 stops.
  - **Regressors:** values are averaged over motion samples inside [0, 0.5) s. Hand speed at the touch (for matching) is linearly interpolated.
- **R7:** `stepR7_summary.py` writes `REPLICATION_RESULTS.md` from the saved CSVs, with the ds003702 values taken from `step6f_*`, `step6l_*`, `step6n_*` and `step6o_*`.

### 12I. Status after the R4 re-run and the R6 alignment check (R6 not run)
- **§12H minimum-trials rule, effect on R4** (`stepR4_per_participant.csv`; the transfer and post subsets lose no participant):
  - ds003846: 1 participant (sub-16, all64 subset) marked missing. Full pool (all 64): 3 missing; post-pool full set: 1 missing.
  - VR-HAND: 5 participants (P10, P16, P21, P32, P36, all61 subset) marked missing. Full pool (all 61): 12 missing.
- **R5:** the un-regressed values reproduce R4 exactly for all six dataset × subset combinations.
- **R6 alignment check failed, so R6 is stopped for a new rule.**
  - 35 of 36 motion files fail the §12A check. Only sub-15 Vibro passes.
  - Per-file profiles and values were kept in a working file; they are regenerated as `stepR6_alignment.csv` when R6 runs.
  - The cause is that the hand-speed profile is two-peaked: a reach peak at about −0.3 s, a minimum at +0.1 to +0.2 s (the deceleration at the touch), and a return-movement peak at about +0.5 s.
    - Grand mean, m/s: −0.3 s 0.477, 0 s 0.299, +0.1 s 0.182, +0.2 s 0.202, +0.5 s 0.517.
    - The pre-stated check assumed that speed stays low after the touch.
  - A minimum within [+0.06, +0.30] s after the touch appears in 35 of 36 files. The exception is sub-18 Vibro, with an acq_time shift of −0.564 s (all others are within −0.021 to +0.131 s) and its minimum at −0.30 s.
  - LSL latency spacing was checked only in sub-02 Visual (uniform; maximum step 0.011176 s). It will be reported for every file when R6 runs.
- **sub-03:** has no motion files for Visual or Vibro, so it is excluded from R6. This is handled like an alignment failure.

### 12J. R6 replacement alignment check
- **Replaces** the §12A/§12H R6 check. That check required low hand speed after the touch, but every file shows a return movement (peak about +0.5 s), so 35 of 36 files failed it (§12I).
- **New check, per participant × file.** From the grand-mean hand speed in [−1, +1] s around the touch:
  1. the minimum within [−0.3, +0.3] s must lie in [−0.1, +0.3] s (the deceleration at the touch);
  2. that minimum must be < 50 % of the peak in [−0.6, 0] s;
  3. the scans.tsv acq_time shift between the hand-motion stream and the EEG must satisfy |shift| < 0.2 s.
- **Expected outcome (from the §12I probe):** 35 of 36 files pass. sub-18 Vibro fails: shift −0.564 s, minimum at −0.30 s, ratio 0.924.
- **Excluded from R6 only, not from R1–R5:**
  - sub-18 Vibro trials (sub-18 enters R6 with its Visual file only);
  - sub-03 (no motion files).
- Everything else in R6 is unchanged.

### 12K. VR-HAND "EOG-labelled channel"
- **Confirmed by the data collector:** no EOG electrode was placed. The channel named `EOG` in the VR-HAND files is therefore called the **EOG-labelled channel**. It is not presented as a real EOG.
  - The R5 "EOG arm" is reported as the EOG-labelled-channel arm: the regressors are the EOG-labelled channel + F7−F8 vs FP2 + F7−F8.
  - The arm is reported together with the blink check below and the proxy R² values, not as a real-EOG comparison.
- **Blink check (descriptive; no classification; nothing feeds a model).** Method as R0b (`stepR0b_blink_polarity_RULE.md`):
  - Data: the 11 participants with a live EOG-labelled channel (R0c), all continuous files in `cache/cisir/EEG_Data2/EEG_Data2`, as recorded (CPz reference), 1–15 Hz.
  - Blink detection on FP1: R0b threshold, peaks ≥ 0.5 s apart, ≤ 1000 µV, not within 0.5 s of a file end.
  - Blink-locked amplitude in ±25 ms around the averaged FP1 peak. Ratio r = A_EOG-labelled / A_FP1, with a 2,000-resample bootstrap CI (seed 0). The same ratio is computed for FP2 as a reference.
  - Also: whole-recording Pearson r (1–15 Hz) of the EOG-labelled channel with FP1, FP2, F7−F8 and PZ.
  - Categories as R0b: "below the eye" (r < 0, CI upper < 0); "frontal-pole-like" (r ≥ 0.5, CI lower ≥ 0.5); undetermined otherwise or with < 20 blinks.

### 12L. Empty remainder after frontal removal (R5 (a))
- §12H did not say how to score (a) when every channel of the subset is frontal. The R5 script applied the §12G rule: BA = 0.5, counted.
- This affects ds003846 'all' (a): 10 of the 18 counted participants have an all-frontal subset (e.g. F7 FC6, FC5 FC6, F7 FT8).
- REPLICATION_RESULTS.md therefore reports (a) both with the empties scored 0.5 and on the participants with a non-empty remainder only.

### 12M. ds003846 checks: feature set chosen inside the outer training folds, and a movement-only model
Script `stepR8_ds003846_checks.py`; outputs `stepR8_featureset_per_fold.csv`, `stepR8_featureset_per_participant.csv`, `stepR8_movement_per_participant.csv`, `stepR8_summary.csv`, `stepR8_tests.csv`; log `stepR8_run.log`.

**1. Feature set chosen inside each outer training set** (replaces "set T fixed in advance" as a sensitivity; set T stays the primary).
- **Candidates:** set T (65 channels × 5 time bins) and set S (65 × 9 spectral). Both use the same full-montage rows as R1/R3b, the same outer folds and the same inner folds.
- **SFS:** the R3b SFS (same F with α = 1, β = 0.05, γ = 0.5, β·k/65; same stopping rule) is run on set S in every outer fold. This is a new search; the existing set T runs are reused from `cache/stepR3b`.
  - In each fold the set whose final **inner F** is lower is chosen; ties go to T.
  - The chosen subset is then tested on the outer-test participants.
  - Its matched baselines (100 random subsets at k, MI top-k) are those of the chosen set.
- **B1 (all channels):** in each fold, the set with the higher inner BA (5-fold participant-grouped, mean per-participant BA; outer-training rows only) is chosen and tested.
- **Reported:** the chosen set per fold, with inner F and inner BA for both sets.
  - Per participant: BA of the chosen-set model, of fixed T and of fixed S.
  - Sign-flip test against chance for chosen-set SFS and chosen-set B1.
  - Tests:
    - **R1 on the chosen set (Holm 2):** chosen-set SFS vs random mean, and vs MI.
    - **Descriptive, with paired 95% intervals:** chosen − fixed T and chosen − fixed S, for SFS and for B1.
  - No held-out score is used for the choice.

**2. Movement-only model on the same held-out trials (R6 rows).**
- **Features:** the five R6 movement variables over [0, 0.5) s from the touch: hand speed, hand acceleration, hand distance to the cube, reaction time and head angular speed (`stepR6_regressors.csv`). They are z-scored within participant on the kept rows, with non-finite values set to 0 (as R6).
- **Model:** LDA with OAS shrinkage, equal priors, the same outer folds. The §12H ≥ 20-per-class rule applies.
- **Rows:** for each R6 subset (B1 and full-montage SFS on the full-montage rows; transfer, all and post on their own headset kept rows), the movement-only model is fitted and tested on **exactly** those rows. The R6 file exclusions (sub-18 Vibro, sub-03) are included.
- **Check before reporting:** the EEG un-regressed BA recomputed on these rows must reproduce `stepR6_per_participant.csv` (variant raw).
- **Reported:** movement-only BA per participant, with mean [95% CI] and a sign-flip test against chance, for each row set.
  - **Family (Holm 5):** EEG subset − movement-only, for each R6 subset (B1, full-montage SFS, transfer, all, post), with paired 95% intervals.
  - Empty transferred subsets stay as in R6 (BA = 0.5, counted). They are reported as acquisition failures (§9m-A), and the movement-only model is still scored on those participants' full-montage rows only.
