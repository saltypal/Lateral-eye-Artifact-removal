# Plan: proving VMD against a matched filterbank (and the GAN against no GAN)

Fixed before any GPU result is seen (11 December 2026), so the paper can say the comparison was pre-specified.

## The question

Does the **adaptive** decomposition (VMD) help the mode-gated generator remove ocular artifacts, compared with splitting the same signal into the same number of **fixed** frequency bands? If a filterbank does just as well, a reviewer will say "VMD" is a label on a band-split network. This comparison is what makes VMD a defensible novelty.

## What is held identical across arms

| Item | Value |
|---|---|
| Generator | `ModeGatedGenerator`, width 32, 5 input streams (4 components + remainder), same masks/delta/FiLM |
| Discriminators | conditional multi-scale waveform + log-STFT, spectral norm, hinge loss |
| Data | the same fold caches (`vmd_stage.py`): the same 3,000 synthetic + original training windows, same val/test windows |
| Budget | 8,000 steps, batch 64 (32 per T4 via DataParallel), crop 768, OneCycle LR 1e-3, GAN from 30% of steps, adv 0.01, feature matching 0.02 |
| Losses | L1 + multi-resolution STFT + 0.5 target-relative EOG correlation + 0.2 clean identity + 0.01 delta |
| Selection | best validation whole-head SNR on the fold's 5 validation recordings; test scored once |
| Seeds | seed 0 first for all folds; seeds 1–2 added for the main pair if the budget allows |

## The filterbank control is matched to VMD, not hand-picked

For each fold, `vmd_stage.py` stores the median VMD centre frequency of each mode over that fold's training windows. Example from fold 0: 1.4, 9.4, 16.0, 24.9 Hz. The filterbank uses contiguous 4th-order zero-phase Butterworth bands with edges at the midpoints between those centres, from 0.5 to 40 Hz. The remainder stream is `x − sum(bands)`. Both arms see the same frequency layout on average. **The only difference is that VMD adapts its components to each window and electrode, while the filterbank does not.** That isolates the claim being made.

## Arms

| Arm | Input | GAN | Role |
|---|---|---|---|
| `vmd_gan` | VMD | yes | proposed model |
| `fb_gan` | matched filterbank | yes | **main control for the VMD claim** |
| `vmd_sup` | VMD | no (adv = 0) | GAN ablation |
| `fb_sup` | matched filterbank | no | completes the 2×2 |
| `raw_gan` | raw EEG, 1 stream | yes | decomposition ablation |

Run order (priority queue): `vmd_gan` + `fb_gan` on all 5 folds first, then `vmd_sup` + `fb_sup`, then `raw_gan`. If the 11-hour session budget runs out, the main comparison is complete first.

## Analysis (`aggregate.py`)

- Every Klados recording is a test recording in exactly one fold. That gives ~53 paired per-recording scores per arm.
- **Primary endpoint:** per-recording whole-head SNR, `vmd_gan − fb_gan`. Report the mean Δ, a 95% bootstrap CI, and a Wilcoxon signed-rank test.
- **Secondary endpoints:** frontal SNR, RRMSE-f (spectral fidelity), clean-input change (preservation), and the same comparison without the GAN.
- **GAN claim:** `vmd_gan − vmd_sup` on SNR and RRMSE-f. A GAN that adds no SNR can still be worth reporting if it lowers RRMSE-f without hurting SNR or preservation.
- Also report VMD's extra runtime cost (VMD ~20 ms per electrode per window vs ~0.1 ms for the filterbank).

## Decision rules (fixed now)

- **VMD supported:** the bootstrap CI of the primary Δ is above 0, and clean-input change is not worse by more than 2 percentage points.
- **VMD not separated:** the CI includes 0. The paper then reports equivalence honestly, and VMD's contribution is framed as interpretable, per-window adaptive components (mode masks you can show) rather than accuracy. Next step: K = 5/6 and alpha sweeps on the validation recordings only.
- **VMD worse:** the CI is below 0. Report it, and do not claim VMD superiority.
- The same rules apply to OSF (next stage): frontal horizontal-trial |corr| and rest preservation, with sessions as the units.

## Limitations to state

Klados subject identity is unknown, so recordings from one subject may sit on both sides of a fold. This affects all arms equally but limits generalisation claims, which is why OSF is the real-data test. The data are semi-simulated (linear mixing with jittered topography). Fold count and seeds are limited by GPU quota.

## Stages on Kaggle account A

1. `vmd-mode-gan-vmd-stage` (CPU): 5-fold VMD caches, ~1–1.5 h.
2. `vmd-mode-gan-osf-asr` (CPU, internet for pip): ASR on 30 OSF sessions, two backends, all-channel vs non-frontal (regional).
3. `vmd-mode-gan-ablation` (GPU T4×2, DataParallel): arms above, uses stage 1 output, ≤11 h budget, then `aggregate.py`.
