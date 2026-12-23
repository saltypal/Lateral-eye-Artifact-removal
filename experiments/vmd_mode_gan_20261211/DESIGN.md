# VMD mode-gated GAN for EEG-only ocular artifact removal

Working name: **Salty Eye GAN**. The paper name is still open.
11 December 2026. Code in this folder: `prepare_klados.py`, `model.py`, `train.py`.

## 1. What the model must do

- **Inference input:** contaminated EEG only. No EOG channel, no EOG estimate, no EOG head anywhere in the network.
- **VMD is part of the model**, not a preprocessing step that can be removed. The generator acts on VMD modes and outputs them re-weighted. Without VMD there is nothing for it to gate.
- **EOG and clean EEG are used only in training:** to synthesise training pairs, and inside one loss term.
- **Offline first.** Streaming simulation is later work. VMD costs about 20 ms per electrode per 7.7 s window (K=4, project solver), so a sliding-window streaming version is feasible on a CPU.

```mermaid
flowchart LR
  X[Contaminated EEG, 19 ch] --> V[VMD per electrode: K=4 modes + remainder]
  V --> E[Mode-wise spatial encoder, shared weights, FiLM on centre frequency]
  E --> F[Cross-mode fusion + long dilated temporal context]
  F --> D[Per-mode decoder]
  D --> M[Soft mask per electrode x mode x sample]
  D --> R[Small per-mode correction delta]
  M --> S[Clean = sum of mask x mode + remainder terms - delta]
  R --> S
  S --> Y[Cleaned EEG, 19 ch]
  Y -. training only .-> DW[Conditional multi-scale waveform discriminator]
  Y -. training only .-> DS[Conditional log-STFT discriminator]
```

## 2. Why this architecture targets ocular artifacts specifically

1. **Mode-wise spatial encoder.** Each VMD mode passes through one shared convolution that mixes all 19 electrodes. Ocular fields have a fixed, frontal-dominant topography that falls off towards the back of the head, while neural sources have many different topographies. The encoder can learn that ocular signature for each mode.
2. **Soft, time-varying mode masks** replace the classic hard rule of "delete the low-frequency mode". In the classic frontal-VMD method a whole mode is thrown away, which also removes neural delta/theta during eye-free periods. Here a mode is attenuated only where and when it is ocular. Masks start at 0.98, so the default behaviour is to keep the signal.
3. **Long temporal context across modes.** Saccade steps and blinks last 0.1–1 s and spread across the two lowest modes and the remainder. Fusion happens at T/4 with dilations up to 16.
4. **Delta term** (zero-initialised, L1-penalised) handles ocular content that shares a mode with neural content at the same moment, which masking alone cannot separate.

## 3. Losses (generator)

| Term | Weight | Purpose |
|---|---:|---|
| Normalised L1 waveform | 1 | Reconstruction |
| Multi-resolution STFT (64/128/256) | 1 | Spectral fidelity |
| Target-relative EOG correlation `relu(|corr(ŷ,EOG)| − |corr(clean,EOG)|)` | 0.5 | Uses EOG in the loss only; never an input |
| Clean identity: G(VMD(clean)) ≈ clean | 0.2 | Preservation, replacing the old 1% hard gate |
| L1 on delta | 0.01 | Keeps the model interpretable as mode gating |
| Hinge adversarial (waveform + STFT discriminators) | 0.05 | GAN: realism of temporal and spectral structure |
| Discriminator feature matching | 0.1 | Stabilises the GAN |

The first 30% of steps are supervised only; the GAN switches on after that. The checkpoint is chosen on validation whole-head SNR. The test set is scored once.

## 4. Training data

- **Klados:** the training set re-mixes training-recording clean EEG with training-recording EOG at random offsets, gains (0.5–1.5), horizontal sign flips (left/right symmetry), and ±25% topography jitter. B is fitted on training recordings without clean labels. The pool is 2,400 synthetic windows plus the 111 original windows, each stored with its own VMD. Val/test are the project's original fixed windows.
- **Next: OSF semi-synthetic.** OSF rest trials from training participants serve as near-clean EEG. Mix in OSF horizontal/vertical/blink EOG, which contains the real lateral step-saccades, through a topography regressed on training participants. This gives the model real lateral saccade waveforms and the OSF montage.
- **Montage:** OSF has 58 channels and no FP1/FP2 (FPz, AF3/AF4/AF7/AF8 instead). T3/T4/T5/T6 map to T7/T8/P7/P8. Add a channel-availability mask to the generator and train with random electrode dropout (FP1/FP2 dropped often), so one model runs on both montages.

## 5. Experiments the paper needs

All on the same windows and the same evaluator. Report SNR (frontal, non-frontal, whole-head), RRMSE-t, RRMSE-f, CC and clean-input change. Use 5 recording folds × 3 seeds on GPU, with per-recording bootstrap CIs and Wilcoxon tests.

| Comparison | What it proves |
|---|---|
| VMD input vs **filterbank** input (same generator, same 5 streams) | That VMD's adaptive modes matter, not just band splitting. **A reviewer will ask for this first.** |
| VMD input vs raw input (M=1) | That decomposition helps at all |
| adv = 0.05 vs adv = 0 | That the GAN adds something over the same generator trained without it |
| soft mask vs no mask (delta only) | That mode gating is the mechanism |
| K = 3 / 4 / 5 | Sensitivity |
| Traditional EEG-only baselines: VMD+ASR regional (existing), ASR alone, ICA + ICLabel, existing CNN-BiGRU | "As good as traditional, plus a neural upgrade" |
| EOG regression with measured EOG | **Reference ceiling only.** On Klados it is exact (147 dB) because of the fixed linear mix, so it cannot be a competitor there. On OSF it is the classic method to compare against. |

## 6. ASR on OSF (the protocol)

ASR failed on Klados because it was calibrated on 4 s of contaminated data. OSF lets it be tested properly:

1. **Calibration:** block-1 rest trials (label 1) of the same session, concatenated as contiguous 8 s trials. That gives ≥60 s of clean same-session reference. There are 18 rest trials × 8 s per session.
2. **Scoring:** block-2 trials. Eye trials (labels 2/3/4, with sample classes 1–5 marking left/right/up/down/blink) measure **attenuation**: residual |corr| with HEOG/VEOG and the ratio of EEG power in eye epochs before and after. Rest trials measure **preservation**: band-power change (δ, θ, α, β) and waveform change.
3. **Grid:** cutoff {5, 10, 20, 30}, window 0.5 s, applied to (a) all channels, (b) regional: VMD frontal + ASR non-frontal (the existing approach), (c) after the GAN as a post-stage for leftover blink bursts.
4. **Units:** all sessions available locally (32 here; the dataset readme lists 45), with participant-level statistics.

ASR earns its place in the final pipeline only if it improves attenuation without breaking rest preservation. Otherwise it is reported as a negative result.

## 7. Two-day schedule

- **Day 1:** run the Klados ablation table on Kaggle GPU (folds × seeds, ~20k steps); write the OSF ASR evaluation script and run it on CPU in parallel.
- **Day 2:** OSF semi-synthetic fine-tune plus the channel mask; OSF native evaluation of all methods; figures (saccade waveforms before/after, PSDs, mode masks over time, topography of the removed component); write-up.
