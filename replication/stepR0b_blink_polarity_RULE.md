# R0b — Blink-polarity check of the EOG-typed channel `Fp2` (ds003846)

Rule for `stepR0b_blink_polarity.py`. Descriptive check only: no classification, nothing that feeds the R3–R5 models.

## Data
- All Visual and Vibro recordings of the 19 participants (sub-03's two Vibro files are pooled). EMS files are not used.
- Channels: `Fp1` (EEG) and `Fp2` (type EOG), read in place from the BrainVision files, in µV, referenced to FCz as recorded (no re-referencing).
- Filter: zero-phase FIR band-pass 1–15 Hz (MNE `filter_data`, default design), each file separately.

## Blink detection (on Fp1 only)
- Threshold, per file: θ = max(50 µV, median(Fp1) + 5 × 1.4826 × MAD(Fp1)), computed on the filtered signal of that file.
- Blinks are positive Fp1 peaks above θ (`scipy.signal.find_peaks`, at least 0.5 s apart). Peaks above 1000 µV, and peaks less than 0.5 s from either end of the file, are dropped.
- A participant needs at least 20 blinks in total. With fewer, the participant is "undetermined".

## Measure
- Epochs from −0.5 to +0.5 s around each Fp1 peak, both channels. Average across epochs, per participant.
- A_Fp1 and A_EOG are the averaged amplitudes in ±25 ms around the latency of the peak of the averaged Fp1 waveform.
- Ratio r = A_EOG / A_Fp1. A participant-level 95 % CI for r comes from a bootstrap over blinks (2,000 resamples, seed 0).
- Also reported: the share of single blinks in which the EOG sample at the Fp1 peak has the opposite sign to Fp1.

## Decision rule (per participant, then for the dataset)
- **Below the eye (vertical EOG):** r < 0 and the upper end of the 95 % CI is < 0.
- **Stayed at Fp2:** r ≥ 0.5 and the lower end of the 95 % CI is ≥ 0.5.
- **Undetermined:** anything else, including fewer than 20 blinks.

Consequences:
- **All 19 participants are "below the eye":**
  - Exclude `Fp2`/EOG from every scalp candidate pool.
  - Real-EOG arm of R5: vertical EOG = Fp1 − EOG, horizontal EOG = F7 − F8.
  - Proxy arm of R5: F7 − F8 and Fp1.
- **All 19 participants are "stayed at Fp2":**
  - Treat the channel as scalp channel Fp2.
  - R5 becomes proxy-only, and §12 says so.
- **Participants differ, or any participant is undetermined:** report per participant and stop, without writing §12.
