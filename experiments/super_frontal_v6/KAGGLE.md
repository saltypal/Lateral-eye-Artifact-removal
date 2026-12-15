# Super Frontal v6 — Kaggle run log

## Decisions taken while building (15 Dec 2026)
- **λ_adv = 0.05, no D_dom.** v5.1 results (all 3 accounts complete): pre-registered rule = mean validation score over
  folds × seeds: adv .05 → 7.84, adv .2 → 7.48. DANN-only arm ≈ no-GAN on OSF (H .313 vs .320, blink .577 vs .639;
  full GAN .207 / .385), so the domain judge does not come back.
- **No re-referencing** (ADR-005 §2 said average reference): a 17-channel average would copy frontal eye activity into
  every back channel and break comparability with v4/v5. Pre-processing = v5 (0.5–40 Hz band-pass only).
- **OSF event labels = the authors' expert `ARTIFACTCLASSES`** (present in all 30 sessions; 1–5 eye events, 0 inside
  a rest trial = blink, 6 = rest). The EOG 3×MAD rule flagged 86–100 % of eye trials (κ .18–.44 vs expert); even 20×MAD
  flags > 80 % of blink trials (expert: 19–31 %) because band-passed EOG keeps long post-blink tails. OSF-EOG physics
  mixtures carry the expert labels of their source trials; the amplitude rule is kept only for Klados-EOG mixtures.
- **asrpy output lags its input by the 0.25 s look-ahead** (50 samples; with cutoff 1000 the shifted output equals the
  input exactly). v6 wrapper shifts it back. *v5's `asr_score` used `y[:, :T]`, i.e. 0.25 s late.* asrpy also needs the
  calibration length to be a multiple of its block size (100), else `block_covariance` crashes.
- pysdkit SVMD/VME need even lengths (Klados 5401 samples): run on 5400, last sample kept raw.
- Streams/templates are not cached: the vmdpy filters at the cached centres are applied on the GPU.
- vmdpy unit test (OSF p01, 150 windows): filters at vmdpy's centres reproduce vmdpy's `u`, median rel. error 1.4e-5,
  100 % < 1e-3 on converged windows; 17 % of windows hit vmdpy's 500-iteration cap (counted per session in cache.json).
  Σ streams = x to 1e-15. Generator unit tests: ρ ≡ 1 = SF-Gate exactly; g = 0 → output = input exactly.
- Swin-1D width 56 → 1.44 M params vs U-Net 1.52 M (within 10 %).
- Folds (`osf_folds_v6.json`): test participants per fold 6/6/5/5/5; Klados test recordings 12/10/11/10/10.

## Jobs
| Kernel | Account | What | Status |
|---|---|---|---|
| sf6-stage0-a/b/c | A/B/C GPU | caches + detector/θ/gates/asrpy, folds 0–4 (A: + cheap baseline rows) | pushed |
| sf6-train-a | A GPU T4×2 | main (U-Net) × seeds 0,1 × 5 folds (+ Stage-1 row) | after stage0-a |
| sf6-train-b | B GPU T4×2 | Swin arm, fixed filterbank (H-VMD), gate off | after stage0-b |
| sf6-train-c | C GPU T4×2 | GAN off, teacher off, CNN-LSTM plain, CNN-LSTM + OSF recipe | after stage0-c |
| sf6-baselines-a1/a2 | A CPU | SVMD-FCM, VME-GMETV, gated VME (folds 0–2 / 3–4) | after stage0-a |
