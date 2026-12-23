> **Superseded on 11 December 2026 by `../super_frontal_v3/SUPER_FRONTAL_V3.md`** (VMD + regional ASR teacher, GAN student; MVMD and VMD-as-option arms dropped). Kept for the record.

# Super Frontal GAN v2: architecture derived from the survey

11 December 2026. Inputs: the literature survey (`docs/survey/GAN_ARCHITECTURES.md`), the CPU prototype results, and the project constraints (EEG-only inference, VMD central, multichannel, lateral saccades, small data).

## What changes from the prototype (v1 → v2), and why

| # | Change | Evidence it comes from | Status |
|---|---|---|---|
| 1 | Adversarial weight sweep {0.001, 0.003, 0.01} chosen on validation (was 0.05 → 0.01) | Gated-MDS chose 0.001 on validation; AnEEG 5e-4; our CPU run showed 0.05 hurts | config change |
| 2 | **Multi-scale kernels** in the mode encoder: parallel 3/7/15 convolutions per block | Gated-MDS multi-scale gain; blinks fast vs saccades slow | small code change |
| 3 | **Explicit artifact branch + artifact discriminator**: the dimmed part `A = Σ(1−mask)·mode + δ` is judged against the true artifact (dirty − clean) | DHCT-GAN's clean/artifact/fused discriminators | small code change; ablate |
| 4 | **Windowed self-attention** at the T/4 bottleneck (window 64 steps ≈ 1.3 s) | DHCT/GCTNet local-global context; saccade context ~1 s | small code change |
| 5 | **Multivariate VMD (MVMD)** as an input option: one set of centre frequencies shared by all electrodes, so "mode k" means the same band everywhere and the spatial encoder learns a true ocular topography | VMD gap in the literature; fixes the per-electrode mode mismatch | new solver (small modification of our VMD code), ablate vs per-electrode VMD |
| 6 | **Channel-availability mask + electrode dropout** in training | Needed to run on OSF (no FP1/FP2, different montage) | small code change; required for OSF evaluation |
| 7 | Keep: masks start at "keep", reconstruction-dominant loss, STFT loss, target-relative EOG decorrelation (training only), clean identity loss, spectral discriminator | Survey items 1–2 + our design | unchanged |
| 8 | Not adopted: a clean-segment bypass gate with zero-error credit (the survey flags it as inflating scores); LSTM generators; pseudo-clean targets from ICA/wavelets | Survey failure modes | — |

VMD replaces the fixed FFT branch of the best-performing GAN (Gated-MDS): it is the same idea, a frequency view, made adaptive per window and electrode. That is the paper's argument for VMD inside a GAN.

## Architecture

```mermaid
flowchart LR
  X[EEG only + channel mask] --> V[VMD or MVMD: K=4 + remainder]
  V --> E[Mode encoder: shared weights per mode, multi-scale 3/7/15, FiLM on centre freq, spatial mixing]
  E --> B[Bottleneck T/4: cross-mode fusion + windowed self-attention + dilated context]
  B --> Dc[Per-mode decoder]
  Dc --> M[mask per electrode x mode x sample]
  Dc --> R[delta correction]
  M --> C[Clean = sum mask x mode - delta]
  M --> A[Artifact = sum 1-mask x mode + delta]
  C -. train .-> Dw[Conditional multi-scale waveform D]
  C -. train .-> Ds[Conditional log-STFT D]
  A -. train .-> Da[Artifact D vs true artifact]
```

Loss: `L1 + STFT + 0.5·EOG-decorrelation + 0.2·identity + 0.01·|δ| + λ·(hinge_w + hinge_s + hinge_a) + 2λ·feature-matching`, λ ∈ {0.001, 0.003, 0.01}, supervised warm-up 30%.

## Arms for the Q3 paper (Klados 5-fold, seed 0; seeds 1–2 for the final two if quota allows)

| Arm | Purpose |
|---|---|
| **SF-GAN (VMD)** | proposed |
| SF-GAN (MVMD) | VMD variant; the better of the two becomes "Super Frontal" |
| SF-sup (VMD), λ = 0 | does the GAN help? |
| SF-GAN (matched filterbank) | is it VMD, or just band splitting? |
| SF-GAN (raw input) | does decomposition help at all? |
| SF-GAN without artifact D | is the DHCT-style artifact discriminator useful? |

6 arms × 5 folds = 30 runs. At ~20–25 min each on T4×2 DataParallel that is about 11–13 GPU-hours: one long account-A session plus a short follow-up.

## Code reuse
Reused from the prototype (`model.py`, `gan_stage.py`, `vmd_stage.py`): masks/δ formulation, FiLM, discriminators, losses, fold caches (stage 1 output is reused as is for the VMD, filterbank and raw arms). New: multi-scale blocks, windowed attention, artifact D, channel mask, and an MVMD cache stage (CPU kernel). From the old codebase: `eog_clean/vmd.py` (solver, extended for MVMD), `data.py`/`osf_reader.py` (OSF loading), `paper_methods.py` (SVMD-FCM, VME-GMETV EEG-only adaptations as baselines).
