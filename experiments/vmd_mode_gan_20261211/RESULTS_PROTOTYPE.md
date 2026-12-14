# First results, 11 December 2026 (CPU prototype)

These are short CPU runs to check that everything works end to end. They are **not** the paper's numbers. Each run used one seed, 1,500 steps, the 8 Klados test recordings, and no confidence intervals. The paper needs GPU runs (~20k steps, 5 folds × 3 seeds).

## Klados, EEG-only inference (test, dB)

| Model (same generator unless stated) | Frontal | Non-frontal | Whole | RRMSE-f | Clean-input change | Val whole |
|---|---:|---:|---:|---:|---:|---:|
| Raw input | −0.83 | 13.16 | 2.83 | — | 0 | 3.34 |
| Project VMD+ASR EEG-only (old best) | 6.80 | 14.90 | 9.79 | — | — | — |
| Project direct CNN-BiGRU (old) | 7.56 | 13.16 | 10.00 | — | 55% | — |
| VMD mode-gated generator, no GAN | 10.17 | 22.80 | **13.74** | 0.134 | 14.9% | 16.69 |
| VMD mode-gated **GAN** (adv 0.05) | 8.24 | 21.00 | 11.82 | 0.137 | 17.1% | 14.77 |
| Filterbank-input GAN (control) | 9.93 | 21.37 | 13.40 | 0.119 | 14.8% | 15.29 |
| Plain U-Net on raw input (yesterday) | 10.29 | 23.48 | 13.90 | — | 15.6% | 17.27 |

What this shows so far:
- The new generator works and roughly matches the U-Net on Klados (+3.7 dB over the old project models).
- **At this budget the adversarial loss hurts SNR.** The VMD-GAN's best validation checkpoint came at step 500, right after the GAN switched on, and validation SNR fell afterwards. Adversarial weight 0.05 plus feature matching 0.1 is too strong for 1,000 GAN steps. Next: adv 0.005–0.01, a longer supervised warm-up, ≥15k steps.
- **VMD has not yet beaten the filterbank control** (val 14.59 vs 15.29 at step 1,500, both with GAN). With one seed and 8 test recordings this gap is within noise, but it is exactly the comparison reviewers will ask for. It must be run properly before VMD can be claimed as the novelty.

## OSF native, ASR calibrated on ~56 s of same-session rest (30 sessions)

Values are medians over sessions with stable output. Correlations are frontal mean |corr| with HEOG (horizontal trials) or VEOG (vertical and blink trials); lower means more artifact removed. The last two columns are rest trials (preservation).

| Method | Horizontal | Vertical | Blink | Rest waveform change | Rest α change | Unstable sessions |
|---|---:|---:|---:|---:|---:|---:|
| Raw input | 0.352 | 0.652 | 0.975 | 0 | 0 dB | 0 |
| EOG regression (needs EOG, reference only) | 0.113 | 0.167 | 0.159 | 22.4% | 0.85 dB | 0 |
| ASR cutoff 30 | 0.351 | 0.619 | 0.373 | 0.0% | 0.00 dB | 1 |
| ASR cutoff 20 | 0.341 | 0.596 | 0.188 | 3.2% | 0.00 dB | 3 |
| ASR cutoff 10 | 0.313 | 0.536 | 0.057 | 16.7% | 0.02 dB | 11 |
| ASR cutoff 5 | 0.195 | 0.390 | 0.048 | 32.4% | 0.16 dB | 21 |

What this shows:
- **ASR removes blinks well but barely touches lateral (horizontal) eye movements** at usable cutoffs: 0.352 → 0.341 at cutoff 20. That is a clean, publishable finding, and it is the gap a VMD-based model has to fill.
- At low cutoffs the mne-denoise 0.0.3 backend **blows up** in many sessions (huge outputs). Confirm with a second ASR implementation, such as EEGLAB clean_rawdata or meegkit, before reporting cutoffs 5–10.
- Two sessions (study04_p08, study04_p28) can't be read: their .fdt files are missing locally.
- EOG regression changes rest EEG by 22%. Even the traditional method damages neural signal, which is a fair point to make in the paper.

## Next

1. GPU runs: VMD-GAN vs filterbank-GAN vs no-GAN, with adv ∈ {0.005, 0.01}, 15–20k steps, 5 folds × 3 seeds.
2. Add the channel-availability mask and electrode dropout to the generator; build the OSF semi-synthetic training set (rest EEG + real OSF saccade EOG).
3. Run the GAN on the same OSF table as ASR.
