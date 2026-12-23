# Project review: EEG-only ocular artifact removal (VMD / ASR / GAN)

10 December 2026. The constraint is now fixed: **no EOG at inference.** EOG and clean EEG may be used during training only.

Everything in this folder can be rerun (CPU, scratch env with numpy/scipy/torch):
`klados_check.py`, `baselines.py` (output in `baselines_output.txt`), `eegonly_unet.py aug|fixed <steps> <threads>`.
Test windows are the project's own: 8 test recordings, 3 × 1024-sample windows starting at 2000/3024/4048, 0.5–40 Hz.
Check: my raw non-frontal SNR is 13.16 dB, the same as the project's 13.158 dB, so the windowing matches.

## 1. Verdict

The engineering is careful: hashes, provenance, tests, explicit failure states. The scientific core has three problems, and each would get the paper rejected:

1. **The headline model needs measured EOG, and Klados is exactly solvable when you have EOG.** That model is the "Super Frontal" frontal VMD teacher: 17.57 dB frontal, 14.46 dB whole-head. It breaks your deployment rule, and it is also beaten by a linear regression you could write in a few lines.
2. **The EEG-only models (CNN-BiGRU, VMD+ASR, the GAN) are weak and badly set up.** Their best whole-head test score is about 10 dB. A plain 19×19 linear spatial matrix reaches 10.4 dB. A standard U-Net trained for 22 minutes on CPU reached **13.9 dB**.
3. **The GAN was never actually trained**, and **ASR was used where it can't work.**

The good news: a correctly set-up EEG-only model already beats every EEG-only number in the project. Two days is enough to rebuild the study on solid ground.

## 2. Critical findings, with evidence

### F1. Klados contamination is one fixed linear mixing matrix, shared by all 53 recordings
`klados_check.py`: `contaminated − pure = B · [HEOG; VEOG]` with R² = 1 − 4e-15. The coefficients are **identical across all 53 recordings** (standard deviation ~1e-9; FP1 = 0.05·HEOG + 0.47·VEOG).

| Method on TEST, measured EOG at inference (not allowed for you) | Frontal | Non-frontal | Whole |
|---|---:|---:|---:|
| Raw input | −0.83 | 13.16 | 2.83 |
| Project "Super Frontal" VMD teacher | 17.57 | 13.16 | 14.46 |
| Plain per-window EOG regression (no training, no clean data) | 14.94 | 16.60 | 15.85 |
| Train-pooled EOG regression, **no clean labels** | 35.13 | 45.14 | **38.45** |
| Train-supervised 19×2 linear map | 144.4 | 150.2 | **146.9** |

The archived "39 dB teacher" is simply the train-pooled regression row. **Every EOG-assisted Klados number is circular.** A reviewer who knows the dataset will spot this immediately. Use these numbers only as an "oracle with reference" upper bound, never as a contribution.

### F2. The "Frontal VMD model" is EOG regression; VMD does not shape the correction
`regional_teacher_v2/model.py`: `artifact = gate · Σ_axis gain·β·EOG_axis`. Here β is the per-window least-squares regression coefficient. VMD only supplies descriptors to a small gain MLP, so the correction always lies in the span of the two EOG channels. The project's own archived ablation shows the version **without modes** scored higher: 39.63 vs 39.16 dB. The model also mean-centres the references, which leaves the per-window DC artifact in the output. That alone caps a perfect regression near 23 dB (my centred vs uncentred rows: 26.4 vs 38.5 dB).

### F3. The "estimated-EOG" CNN-BiGRU is circular
`student_retention/regional_bigru.py`: the student predicts EOG from EEG. That prediction goes into the frozen regression teacher, which regresses the same EEG window on it. So you regress EEG on a linear function of itself, and neural activity correlated with the estimate is removed too. Test result: 7.15 dB frontal. The "direct" variant is a 1-layer, 64-unit BiGRU behind a kernel-5 convolution (7.56 dB frontal).

### F4. Non-frontal channels are never cleaned by the EEG-only models
Twelve of the 19 channels are passed through unchanged. Klados contaminates all 19 channels, and raw non-frontal SNR is only 13.2 dB. Even a perfect frontal cleaner is capped near 15.4 dB whole-head. My U-Net cleans all 19 channels and lifts non-frontal from 13.2 to **23.5 dB**.

### F5. ASR is applied where it cannot work
ASR is calibrated on a 4 s span picked from a *contaminated* 10 s prefix, on 12 posterior/central channels. The algorithm expects at least 30–60 s of clean reference. On those channels the residual ocular signal is a slow, persistent low-frequency component, not a short high-variance burst, so it is outside what ASR models. Results: −0.63 dB on test. The EEG-only grids give non-frontal 11.9–14.9 dB against 13.0 dB for bypass. A 27 s Klados record cannot support honest ASR calibration. **ASR belongs on OSF**, where block-1 rest trials give a clean same-session calibration.

### F6. Training data starvation
Training uses 37 recordings × 3 fixed windows = **111 windows**, even though each record is 27 s long. There is no augmentation, although Klados's linear construction lets you re-mix training-set clean EEG with training-set EOG at random offsets and gains, with no test leakage.

### F7. The GAN was effectively not trained
Config: 50 "epochs" × 16 steps = **800 optimizer steps**, width 32, learning rate 1e-4, and 9 loss terms each weighted 1.0, including *identity* and *probe* terms that pull towards doing nothing. The adversarial stage was 160 steps at weight 0.05. The selection gate requires ≤1% change on clean input, which only a near-identity network can meet. So the "best" checkpoint is **step 16, at −0.70 dB**, i.e. the identity. The last checkpoint (9.3 dB validation) fails that gate. This says nothing about GANs in either direction.

### F8. The preservation gates force selection towards doing nothing
A ≤1% clean-input waveform change is not met by any published learned denoiser. Report preservation as a trade-off curve instead, using the standard RRMSE-t, RRMSE-f and CC on clean input, plus rest-trial spectral change on OSF. Don't use it as a hard selection gate.

### F9. Evaluation validity
- The test set is 8 recordings / 24 windows, with no confidence intervals, and the validation set has been reused many times.
- **Klados has 54 recordings from 27 subjects, and subject IDs are unknown here.** The random 37/8/8 split very likely puts the same subject in both train and test. Say this in the paper, or cluster recordings by clean-EEG similarity to recover likely subject pairs, then split by pair.
- Only **2 of the 39 OSF participants** were evaluated natively.
- The SNR definition is fine (pooled energies), but papers in this area report **RRMSE-t, RRMSE-f and CC** (the EEGdenoiseNet convention). Add them so reviewers can compare.

### F10. Codebase sprawl
`src/` alone is ~36k lines, plus 102 tool scripts, ~40 result campaigns, and heavily hedged documentation. None of it can go into a paper as is. You need one ~600-line pipeline: data → mixer → models → metrics.

## 3. EEG-only results (the setting that matters)

TEST split, pooled SNR in dB. Nothing below uses EOG at inference.

| Method | Frontal | Non-frontal | Whole | Clean-input change |
|---|---:|---:|---:|---:|
| Raw input | −0.83 | 13.16 | 2.83 | 0% |
| Project VMD+ASR EEG-only, best refinement | 6.80 | 14.90 | 9.79 | — |
| Project estimated-EOG CNN-BiGRU | 7.15 | 13.16 | 9.71 | 32.5% |
| Project direct CNN-BiGRU | 7.56 | 13.16 | 10.00 | 55.0% |
| Static 19×19 linear spatial filter (361 weights, supervised) | 6.83 | 19.68 | 10.43 | — |
| **New: 19-ch residual U-Net, 111 fixed windows** (1,200 steps) | 9.89 | 22.79 | 13.48 | 14.5% |
| **New: same U-Net, synthetic re-mixing + topography jitter** (1,600 steps, still improving) | **10.29** | **23.48** | **13.90** | 15.6% |

The validation scores for the two U-Nets are 16.8 and 17.3 dB whole-head. The project's EEG-only models sit at roughly the level of a linear matrix. A plain U-Net with 22 minutes of CPU training adds about +3.9 dB whole-head and +2.7 dB frontal, and changes clean input about half as much as the BiGRUs. On a GPU with ~20k steps, 5 folds and 3 seeds, expect more. The re-mixing pipeline is the right base for a GAN.

## 4. Recommended method (what to publish)

**Task:** reference-free ocular and lateral-saccade artifact removal. EOG and VMD are *training-time privileged information* only.

1. **Generator:** a 19-channel residual U-Net that predicts the artifact and subtracts it, correcting every channel (the `eegonly_unet.py` architecture, made larger on GPU).
2. **Privileged EOG:** an auxiliary head predicts HEOG/VEOG from EEG (multi-task loss). Optionally, constrain the artifact to the learned ocular topography: `artifact = B̂ · ê`, plus a small residual. This is how EOG legitimately helps without being needed at inference.
3. **Training data:** re-mix training-set clean EEG with training-set EOG (random crops, gains, topography jitter). Add **OSF training participants' real HEOG/VEOG**, which contain the actual lateral step-saccades that are the paper's theme, and optionally EEGdenoiseNet EOG epochs.
4. **GAN:** the same generator plus a discriminator on two views, time domain and STFT magnitude (multi-scale, spectral norm, LSGAN or hinge loss). Loss: L1/MSE + 0.1·spectral + λ_adv with λ_adv ∈ {0, 0.01, 0.05}, for ≥15–20k steps. **The key ablation is λ_adv = 0 against λ_adv > 0 with everything else fixed.** Expect gains mostly in RRMSE-f and spectral realism, maybe not in SNR. Report it honestly either way.
5. **VMD:** as an optional input view (frontal modes stacked as extra channels) or a mode-wise spectral loss, **kept only if the ablation shows a gain**. VMD+ASR (the existing EEG-only pipeline) is a *classical baseline*.
6. **ASR:** a classical baseline and an optional post-stage for residual blink bursts, evaluated **on OSF with block-1 rest calibration**. Report its negative result on Klados as a limitation.

**Datasets.**
- **Klados:** semi-simulated benchmark with SNR, RRMSE-t/f and CC, split by subject pair if you can recover the pairs.
- **OSF (Kobler et al.):** the real-data benchmark, all 39 participants. On horizontal/vertical/blink trials, report residual |corr| with HEOG/VEOG (labels give left/right saccade epochs). On rest trials, report band-power change (preservation). This mirrors Kobler's own protocol.
- **EEGdenoiseNet** (optional but valuable): makes your numbers comparable with published GAN/DL papers.
- **EEGEyeNet subject (EyeTrack):** optional gaze-position sanity check.

## 5. Two-day plan

**Day 1**
- (2 h) One clean package: loaders (Klados, OSF), mixer, metrics (SNR, RRMSE-t, RRMSE-f, CC, clean-input change), per-recording bootstrap CIs.
- (1 h) Baselines on the same windows: raw, linear spatial filter, existing VMD+ASR EEG-only, existing BiGRU (reuse saved outputs), and ICA + ICLabel without EOG if time allows.
- (4 h GPU, Kaggle) U-Net, 5 recording-folds × 3 seeds, with an EOG auxiliary head on and off.
- (overnight GPU) GAN with λ_adv ∈ {0.01, 0.05}, same folds and seeds.

**Day 2**
- (3 h) OSF native evaluation for all methods: eye-trial residual correlation and rest preservation, with ASR calibrated on block-1 rest.
- (2 h) Ablations: augmentation, topography jitter, VMD input, GAN on/off, ASR post-stage. Statistics: Wilcoxon on per-recording scores, 95% CIs.
- (3 h) Figures (waveforms during left/right saccades, PSDs, topographies of the removed component) and the paper draft. Put the EOG-regression oracle in an appendix that explains why Klados + EOG is not a valid benchmark.

## 6. What to keep and what to drop

**Keep:** data provenance and hashing, the pooled-SNR evaluator, the OSF reader, the VMD solver (as a baseline), the negative ASR results, and the honest-reporting culture.

**Drop from the paper:** every measured-EOG number as a contribution, the "Super Frontal" framing, the estimated-EOG student, and the 1% hard gate as a selection rule.
