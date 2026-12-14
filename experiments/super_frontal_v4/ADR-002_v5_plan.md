# ADR-002: Super Frontal v5 — three regions, full metric set, epoch-based training

**Status:** Superseded in part by ADR-003 (`experiments/super_frontal_v5/`): §5–7 replaced; §2–4 (data roles, regions, metrics) still apply
**Builds on:** ADR-001 (v4). Everything not listed here stays as in v4.

## 1. Why v5
- v4 splits the head into frontal vs "non-frontal". The faculty work used frontal / middle / posterior, and found the untouched middle caused ~88% of the error.
- v4 metrics miss several from the faculty report (MSE, R², channel-first SNR, covariance, all bands, PSNR) and report Higuchi and band errors only partly.
- v4 training was 3000 steps ≈ 30 epochs of the ground-truth pool (4026 windows, 40 per step); every run's best checkpoint was at or near the last step → under-trained.
- Losses do not target the reported score (SNR) or neural preservation directly.

## 2. Data roles

| Data | Role | Split | Ground truth |
|---|---|---|---|
| Klados (53 rec, 19 ch, 200 Hz) | main training + test | 5 subject-grouped folds (24 groups, pairs kept together); + 3000 re-mixed training windows per fold, half lateralised | authors' clean EEG |
| OSF-SemiSim (1359 windows, our v3 construction) | main training + test | by participant 17 / 3 / 7 | rest trial with the participant's own linear EOG mixing removed |
| OSF real (1411 trials, 30 sessions) | **separate real-data validation and test** | same participants as SemiSim: train participants only for teacher targets; val/test participants only for scoring | none |

- EOG: used to build Klados/SemiSim contamination, to fit the teacher (OSF train participants only), and as the scoring reference on OSF real. **Never a student input.**
- OSF-SemiSim is labelled in the paper as our construction, with its linear-mixing limitation.
- Known Klados limit: validation is only 6 recordings (18 windows) per fold → validation selection is noisy; use the sum of Klados-val and SemiSim-val SNR for checkpoint selection.

## 3. Electrode regions (faculty definition, `src/eog_clean/campaign_contracts.py`)

| Region | Electrodes (Klados rows) | OSF availability |
|---|---|---|
| Frontal (7) | FP1, FP2, F3, F4, F7, F8, Fz (0,1,2,3,10,11,16) | FP1/FP2 missing in all 30 sessions → 5 |
| Middle (7) = central + temporal | C3, C4, Cz, T3/T7, T4/T8, T5/P7, T6/P8 (4,5,17,12,13,14,15) | all |
| Posterior (5) | P3, P4, Pz, O1, O2 (6,7,8,9,18) | all |

- Every metric is reported per region and whole head; region dB values are never added.
- OSF scoring adds a second frontal variant with FPz standing in for FP1/FP2 (reported separately; model input stays 19 channels).
- Regional output: frontal = full correction; middle and posterior = their own learned correction heads (no pass-through), each with its own preservation weight. ASR-back from v4 is kept only as a baseline.

## 4. Metrics

**A. Ground truth (Klados, SemiSim):** SNR pooled-window and channel-first, SNR gain over raw, PSNR (peak = clean max |x| per window; secondary), MSE, RRMSE-t, RRMSE-f, Pearson CC vs clean, R² vs clean.

**B. Neural preservation (GT data and OSF rest trials):** band-power error dB for δ (0.5–4), θ (4–8), α (8–12), β (12–30), γ (30–40); covariance error; Higuchi FD deviation; clean-input change (clean in → change out); rest relative RMS change. Faculty thresholds reported as pass/fail: 1% modification, 0.5 dB α/β, 0.02 covariance, 0.005 CC drop.

**C. Eye removal on OSF real:** |Pearson| of output with HEOG and with VEOG in every condition (rest, horizontal, vertical, blink); R² of lagged EOG regression on the output (eye variance left); per-VMD-mode correlation; saccade spike residual (20–40 Hz after HEOG-velocity onsets).

**Statistics:** per-recording (Klados) / per-participant (OSF) values; Wilcoxon signed-rank vs each baseline with Holm correction; bootstrap 95% CI over recordings/participants; 3 seeds per fold.

## 5. Model and losses
- Input: VMD K=4/α=2000 streams (5 per channel), EEG only. Width 32 → test 64.
- Losses (weights tuned on validation only):
  1. GT reconstruction: L1 + multi-resolution STFT (v4)
  2. **Negative SNR loss** (pooled per window, per region)
  3. **Neural preservation:** band-power (δ–γ) log error, covariance error, Higuchi curve-length error (differentiable), identity loss on clean input
  4. EOG teacher (real OSF train participants, per-stream, gated) + rest-referenced decorrelation (v4)
  5. GAN (Dc + Da, adv 0.003, warm-up 30%) — kept unless the v4 no-GAN ablation shows it costs SNR
  6. EMA consistency (v4)

## 6. Training schedule
- Epoch = one pass over the ground-truth pool (~100 steps at 40 windows/step). Max 150 epochs, early stopping on validation (patience 20 epochs), best checkpoint kept.
- Cost: ~0.55 GPU-h per 30 epochs → 150 epochs ≈ 4.6 h per run; early stopping should cut this.
- Kaggle: 12 h per session → runs save checkpoints and resume across sessions. GPU quota ~30 h/week per account → A for main runs; B only 1 GPU slot (shared with the scheduler-review session).

## 7. Run order

| # | Job | Account | Cost |
|---|---|---|---|
| 0 | Wait for v4 ablation (no-GAN, filterbank) → decides GAN and VMD claims | A | queued |
| 1 | Code: regions, metrics library, losses, epoch loop with resume; local smoke | local, seconds | — |
| 2 | Pilot: folds 1 (worst) + 3 (best), 4 arms {L1 / +SNR+preservation} × {width 32 / 64}, 150 epochs max | A GPU | ~8–10 h |
| 3 | Main: chosen setting, 5 folds × 3 seeds | A (+B 1 slot) | ~35–45 GPU-h, ~2 weeks of quota |
| 4 | Ablations on the chosen setting: no teacher, no GAN, filterbank, whole-head output, no preservation loss (5 folds, 1 seed) | A/B | ~20 h |
| 5 | Re-score all baselines (raw, ASR ×3, SVMD-FCM, VME-GMETV) with the v5 metrics and regions | B CPU | ~2 h |
| 6 | Optional: oracle student with EOG at inference (upper bound, not a competitor) | A | ~5 h |
| 7 | Merge + statistics (local, from JSON) | local | — |
| 8 | Paper tables, figures, draft | local | — |

## 8. Comparisons (scope unchanged)
Raw; ASR cutoff 10 / 20 / back-only 10; SVMD-FCM (frontal); VME-GMETV (frontal). No ICA, deep denoisers, SGEYESUB or EOG regression as competitors.

## 9. Risks
- Klados val set is tiny (18 windows/fold) → combined val score, seeds.
- GPU quota may stretch the main run over 2 weeks.
- Preservation losses trade against SNR; the pilot measures that trade-off before the main run.
- OSF frontal has 5 electrodes, not 7; region comparisons across datasets must say so.
