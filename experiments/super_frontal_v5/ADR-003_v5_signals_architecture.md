# ADR-003: Super Frontal v5 — ocular artifacts as a low-rank, structured signal

**Status:** Proposed (14 Dec 2026), awaiting user approval
**Deciders:** project lead (user)
**Supersedes:** ADR-002 §5–7 (model, losses, schedule). **Keeps:** ADR-002 §2–4 (data roles, three regions, metric set) and ADR-001's scope (EEG-only inference; VMD-family + ASR comparisons; Klados + OSF).

---

## 1. Context: the problem as a signal model

Every channel is a sum of brain activity and a few eye sources seen through a fixed lead field:

```
x(t) = s(t) + A · o(t)          x, s ∈ R^19,  A ∈ R^(19×r),  o ∈ R^r
```

| Term | What it is | Signal properties |
|---|---|---|
| s | neural EEG | broadband (1/f + rhythms), spatially near full rank, locally stationary |
| o | eye sources, r ≈ 2–4: horizontal and vertical corneo-retinal dipole, eyelid (blink), saccadic spike potential (Plöchl 2012, PMID 23087632; Keren 2010, PMID 19874901) | **steps** (saccade → fixation), **bumps** (blinks, 150–400 ms), **onset-locked bursts** (spike potential, 20–90 Hz, ~20–30 ms) |
| A | lead field of the eyes | **instantaneous** (volume conduction has no lag), fixed per head, decays front → back, F7/F8 opposite sign for horizontal |

### Evidence from our data (Klados, 53 recordings; scripts in `checks/`)

| Check | Result | Meaning |
|---|---|---|
| Spatial rank of the artifact field x − s | top-2 components hold **100%** of its energy (raw and 0.5–40 Hz) | Klados artifact is exactly rank 2 |
| Instantaneous fit x − s = B·[HEOG, VEOG] | R² = **1.000** | no lags needed; v4's ±5-lag teacher regression fits nothing physical |
| EOG regression with true EOG | ~145–150 dB | any EOG-at-inference result on Klados is circular |
| Klados EOG spectrum | HEOG 99.9%, VEOG 99.7% of energy < 4 Hz | the artifact is low-frequency; it overlaps neural delta |
| Neural leakage inside the 2-D ocular subspace (0.5–40 Hz) | leakage / artifact energy = **0.91** | the hard part is separating the eye sources from brain activity that falls in the same 2 spatial directions |

**Linear, non-learned pipelines** (test 13 recordings, trained on 40, whole recordings, 0.5–40 Hz; whole / frontal SNR dB):

| Pipeline | Whole | Frontal |
|---|---|---|
| Raw | 4.16 | 0.85 |
| Project onto the eye subspace and remove it | 4.47 | 1.28 |
| + cancel brain leakage using the 17 artifact-free complement channels (linear, ±100 ms) | 10.65 | 7.44 |
| + 4 Hz low-pass on the eye sources | **11.85** | **8.62** |
| v4 deep student (for scale; different test protocol: windows, 5 folds) | 12.8 | 10.2 |

A ~1,400-weight linear signals pipeline gets within about 1 dB of the v4 network. The structure carries most of the gain; v4's network was mostly relearning it from 95 per-channel VMD streams. (Caveat: the eye subspace here comes from training recordings; Klados uses one fixed B, so it transfers trivially. OSF needs per-recording estimation, §3.4.)

### What follows for the design
1. **Space:** the artifact lives in r ≪ 19 dimensions. A correction confined to that subspace **cannot change the other 19 − r dimensions of brain activity** → preservation by construction, not by penalty.
2. **Complement as a brain reference:** on Klados the 17-D complement is exactly artifact-free, and it predicts ~64% of the brain leakage in the eye subspace (linear). This is adaptive noise cancellation with the roles reversed: the brain is the "noise" to cancel from the eye channels.
3. **Time:** what is left is a 2–4-channel separation problem (eye sources vs residual brain leakage, ~0 dB input SNR) where morphology (steps, bumps, bursts vs oscillations) decides.
4. **Output SNR = input SNR + source-estimation gain.** If Â spans the field, ŝ = s + Â(o − ô), so every dB of source-estimation SDR is a dB of output SNR on every region. 18 dB whole-head ≈ 14 dB of source-estimation gain. This gives the network one clear, measurable job.

### What v4 does wrong in this view
- Per-channel VMD: mode k means different bands on different channels; no spatial structure; 95 input streams.
- VMD assumes narrowband modes; saccade steps are broadband and leak across all modes (v4 vertical leftover only 0.59 → 0.51).
- Free 19-channel output can alter brain activity anywhere; preservation only through penalties.
- Regions as hard masks + back ASR; middle under-corrected (faculty report: middle caused ~88% of error).
- GAN adds no SNR and hurts real-data removal (v4 ablation).
- CPU VMD caches (2 h/job), iteration-cap hits, not differentiable.

---

## 2. Decision: sense at the front, separate by morphology, correct through the lead field

```
x (19 ch, whole recording)
 │
 ├─[1] Eye-subspace estimator (EEG-only, per recording) ───────────► Â (19×r), Wᵀ (r×19)
 │       GEVD: covariance in eye-active vs quiet segments, found from frontal
 │       low-frequency energy; robust (Riemannian) averaging; learned refinement;
 │       falls back to a population prior Â₀ when a recording has little eye activity
 │
 ├─[2] Split:  y = Wᵀx  (r virtual eye channels: "Super Frontal sensing")
 │             c = U⊥ᵀx (19−r complement channels: brain reference)
 │
 ├─[3] Source separator (small, differentiable, interpretable):
 │       a. leakage canceller   ν̂ = TCN(c)           brain leakage predicted from the complement
 │       b. decomposition of  y − ν̂  into
 │            steps   (unrolled GMETV, learned λ per layer)
 │            bumps   (convolutional sparse coding, learned blink atoms 150–400 ms)
 │            bursts  (20–90 Hz atoms gated at step onsets; real data only)
 │            rhythms (unrolled VMD, learned α_k, ω_k init) → kept OUT of the eye estimate
 │       c. bounded residual corrector (small CNN, output clipped to ±10% of ô)
 │       → ô  (r eye-source waveforms)
 │
 ├─[4] Lead-field correction with regional reliability shrinkage:
 │       ŝ = x − G ⊙ (Â ô),   g_c = learned per-region scale × â_c² σ̂_o² / (â_c² σ̂_o² + σ̂²_err,c)
 │
 └─[5] Residual guard: ocular-subspace ASR (OS-ASR), low band only, soft; on only if ablation shows gain
```

EOG is used **only during training** (LUPI): it supervises ô and Â. Inference uses EEG alone.

---

## 3. Component design

### 3.1 VMD, enhanced
| Change | Why |
|---|---|
| **Unrolled VMD**: VMD is ADMM in the Fourier domain; each mode update is a Wiener filter centred at ω_k. Run a fixed 30 iterations as layers on GPU, with learnable α_k and ω_k initialisation (init K=4, α=2000) | differentiable, batched, no 2-h CPU cache, no iteration-cap failures; losses can tune α. Must match `src/eog_clean/vmd.py` on reference windows (mode correlation > 0.99 with learning off) |
| Applied to the r virtual eye channels, not 19 raw channels | modes now mean the same thing across inputs; ~5× less compute |
| VMD models only narrowband parts (brain rhythms, slow drift); steps and bumps are explicit components | stops saccade edges leaking across modes |
| Optional: multivariate VMD (Rehman & Aftab 2019, IEEE TSP — verify) over frontal sensing channels for shared centre frequencies | ablation only |

AutoVMD becomes learned α per mode with the 4/2000 prior; K=3 stays a sensitivity row.

### 3.2 ASR, enhanced → ocular-subspace ASR (OS-ASR)
| Change | Why |
|---|---|
| Calibrate on automatically found quiet segments (lowest frontal low-frequency energy), not a contaminated prefix | v4's ASR-10 changed rest EEG by 27% |
| Riemannian covariance processing (rASR: Blum et al. 2019, [doi:10.3389/fnhum.2019.00141](https://doi.org/10.3389/fnhum.2019.00141)) | more robust calibration; rASR reported better blink reduction and VEP preservation than ASR |
| Reject only within the estimated eye subspace Â and only in the low band (< 8 Hz) | posterior alpha bursts can never be rejected |
| Soft shrinkage of excess variance instead of hard zeroing | no reconstruction discontinuities |

Roles: (i) eye-activity detector for [1] on real data, (ii) optional residual guard [5], (iii) an ablation row "OS-ASR vs standard ASR".

### 3.3 Regional, enhanced → lead-field regions
- **Frontal is the sensing region** (FP1, FP2, F7, F8, F3, F4, Fz; OSF: F3, F4, F7, F8, Fz, optionally FPz, AF7, AF8 via montage-aware Â). That is the "Super Frontal" idea made precise.
- **Every channel is corrected**, by its own lead-field gain â_c: middle (C3, C4, Cz, T3–T6) gets a moderate correction automatically, posterior a small one. On Klados (oracle subspace, unfiltered whole recordings) subspace methods lift middle from 7.3 to 10–15 dB and posterior from 13.7 to 17–22 dB with no regional rule.
- **Regions (frontal / middle / posterior, ADR-002) become shrinkage groups and reporting units**: a learned per-region scale on a Wiener-type reliability gain. Back channels have small â_c, so estimation error dominates and the gain shrinks.
- Montage-aware: Â is estimated from each recording's data, so OSF's missing FP1/FP2 needs no special model.

### 3.4 Eye-subspace estimator
- Detect eye-active segments from EEG only: frontal virtual HEOG (F8 − F7) and VEOG (mean of FP1/FP2 or Fz, minus a posterior mean), < 4 Hz energy above median + k·MAD.
- GEVD of R_active vs R_quiet → top-r generalized eigenvectors W; patterns Â = R_active W (filters vs patterns).
- This is the GEVD multichannel Wiener filter of Somers, Francart & Bertrand 2018 ([doi:10.1088/1741-2552/aaac92](https://doi.org/10.1088/1741-2552/aaac92)). With an identity temporal model, v5 reduces to that method → the classical method is nested as an ablation.
- r: Klados r = 2 (measured). OSF: measure on the teacher fields (expected 3–4); choose by explained-variance elbow.
- Klados caution: B is identical in all 53 recordings, so a learned Â memorises it. Report both "Â learned from training recordings" and "Â estimated per recording from its own EEG" (the generalisable number), plus the principal angle to the true B.

---

## 4. Loss design

Notation: ŝ output, s clean, f = x − s true field, f̂ = G ⊙ Âô, regions R ∈ {frontal, middle, posterior}.

| # | Loss | Data | Formula / idea | Targets which metric |
|---|---|---|---|---|
| 1 | Field loss, region-balanced | Klados, SemiSim | mean_R ‖f̂_R − f_R‖² / ‖f_R‖² | SNR per region (pooled SNR is dominated by frontal energy; equal region weight stops middle/posterior being ignored) |
| 2 | Negative SNR | Klados, SemiSim | −mean_R SNR_dB(ŝ_R, s_R), each clipped at 40 dB | the headline SNR |
| 3 | Source SI-SDR (LUPI) | Klados, SemiSim, OSF-train | −SI-SDR(ô_k, o_k), sign/scale invariant, EOG as o | source-estimation gain (= output SNR gain) |
| 4 | Subspace angle | all with EOG | ‖P⊥_Â A_true‖² / ‖A_true‖² | correct eye directions |
| 5 | Band-power | GT + OSF rest | Σ_{δ,θ,α,β,γ} |log P_b(ŝ) − log P_b(s)| per region + multi-resolution log-STFT | band-power error |
| 6 | Higuchi curve length | GT + OSF rest | Σ_{k=1..10} |log L_k(ŝ) − log L_k(s)| (differentiable; matching L_k matches the HFD slope) | Higuchi FD |
| 7 | Covariance | GT + OSF rest | ‖C(ŝ) − C(s)‖_F / ‖C(s)‖_F | spatial preservation |
| 8 | Identity / rest | clean input; OSF rest | ‖f̂(s)‖² / ‖s‖² on clean input; on rest, hinge above the teacher's rest field | clean-input change, rest change |
| 9 | Residual-EOG R² | OSF-train eye trials | closed-form least-squares R² of ŝ on [HEOG, VEOG, dHEOG, dVEOG], hinge at the rest floor (train mean + 2 SD) | the real-data correlation metrics, used directly as a loss |
| 10 | Spike residual | OSF-train horizontal | 20–40 Hz energy 50 ms after saccade onsets ÷ rest level, hinge at 1 | spike residual |
| 11 | Structural priors | all | TV / sparsity inside the unrolled layers (implicit) | morphology |

- Weights: each term normalised to ≈1 at initialisation; then tuned on validation only. Option: homoscedastic uncertainty weighting (Kendall et al. 2018 — verify).
- **Removed:** GAN (no gain in v4; real-data removal better without), EMA consistency (replaced by the explicit real-data losses 8–10). GAN kept as one continuity ablation.
- Lags: the teacher field on OSF is fitted **instantaneous** (+ derivative terms only if OSF shows they matter; to measure, §8 step 1).

---

## 5. Training

- **Epochs**, max 150, early stopping (patience 20) on mean(Klados-val SNR, SemiSim-val SNR), gated by real-val preservation passing the faculty thresholds.
- Curriculum: (A) epochs 1–30: losses 1–4 on Klados + SemiSim (structure learns from ground truth); (B) then all losses, adding OSF real train.
- Â per recording uses all of that recording's data (offline cleaning). ô per 5.12 s window with 2.56 s context (as v4).
- Model size ~50–200 k parameters (estimate). No VMD caches: the Klados cache job (2 h) and per-channel VMD in OSF prep disappear; OSF prep keeps trial extraction only.
- Kaggle A for GPU; B for CPU checks and baselines (B GPU: 1 slot, shared).

---

## 6. Options considered

| | A. ADR-002 (v4 + epochs + losses) | B. Bigger 19-ch deep denoiser | C. Classical only (GEVD-MWF + TV + complement cancel) | **D. Structured hybrid (chosen)** | E. v4 with MVMD |
|---|---|---|---|---|---|
| Complexity | Low | Medium | Low | Medium–high | Low |
| Compute | ~5 GPU-h/run + caches | high | CPU minutes | small model, GPU minutes–hours | as v4 |
| Expected Klados gain | +1–3 dB | unclear; risks memorising fixed B | ≈ 11–12 dB total (measured, §1) | ≥ linear 11.9 dB + learned source gain; target ≥ 16 dB | small |
| Preservation | penalty only | none built in | by construction | by construction + losses | penalty only |
| Story (signals) | weak | off-scope (deep denoisers excluded) | strong but not novel | strong and novel | weak |
| Risk | low | medium | low | medium (new code) | low |

Rejected sub-options: lagged teacher regression (Klados mixing is instantaneous, R² = 1.0); per-channel VMD as the main front end; hard regional masks; keeping the GAN in the main method.

---

## 7. Trade-offs and risks

| Risk | Mitigation |
|---|---|
| Real artifacts not low-rank (electrode pops, head movement) | scope is ocular; residual corrector + OS-ASR guard; report rank found on OSF |
| Â needs enough eye activity per recording | population prior Â₀ with shrinkage; OSF sessions contain eye tasks by design |
| Complement not artifact-free on real data if Â is wrong → canceller removes eye signal | train canceller only on Klados/SemiSim complement (exact) + subspace-angle loss; check on OSF that the complement's EOG correlation is near rest level |
| Klados fixed B is memorisable | per-recording Â as the headline generalisation number; lateralised re-mix kept; principal-angle reporting |
| Unrolled VMD ≠ reference VMD | equivalence test vs `vmd.py` before training |
| More new code | build and unit-test each block standalone; linear pipeline (option C) is the first deliverable and a fallback result |

---

## 8. Action items

1. [ ] **Approve** this ADR, including: drop GAN from the main method (scope note in memory changes), r = 2 on Klados / measured on OSF, per-recording Â.
2. [ ] OSF signal checks (local, seconds per session): rank of the EOG-explained field; instantaneous vs lagged R²; complement EOG correlation.
3. [ ] Build blocks with unit tests: GEVD estimator, complement canceller, unrolled GMETV (from `super_frontal_v3/tv.py`), unrolled VMD (+ equivalence test), blink atoms, OS-ASR, losses 1–10 (+ gradient checks).
4. [ ] Deliverable 1: **SF-Linear** (option C) on all folds and OSF — classical core, CPU, B.
5. [ ] Pilot SF5 on folds 1 and 3 (A GPU), loss-group and component on/off.
6. [ ] Main: 5 folds × 3 seeds.
7. [ ] Ablations: temporal model off (= GEVD-MWF), VMD off / fixed / unrolled, steps off, bumps off, bursts off, complement canceller off, Â learned vs per recording, shrinkage off (hard masks), OS-ASR on/off, LUPI losses off, preservation losses off, + GAN.
8. [ ] Re-score baselines (raw, ASR ×3, SVMD-FCM, VME-GMETV) with ADR-002 metrics and regions.
9. [ ] Statistics (Wilcoxon-Holm, bootstrap CI) and paper.

## 9. Consequences
- **Easier:** explaining every dB (subspace → cancellation → morphology); plotting each component; preservation argument; compute (no caches); a nested classical baseline.
- **Harder:** new code (unrolled VMD/GMETV, sparse coding); reviewers need the signal-model section.
- **Revisit:** r on OSF; whether OS-ASR adds anything; whether bursts matter (OSF only); GAN removal.

## 10. Success criterion: cross-dataset validation on OSF (user requirement, 14 Dec)
The method wins only if it wins on OSF participants it never saw, including when trained without OSF.

| Setting | Train | Select (val) | Test | Primary metrics |
|---|---|---|---|---|
| **X1 cross-dataset (headline)** | Klados only | Klados val | OSF test participants (real + SemiSim) | real: residual HEOG/VEOG corr & R², rest preservation (faculty thresholds), spike, HFD; SemiSim: SNR per region |
| X2 within-OSF | Klados + OSF train participants (SemiSim GT, real with teacher) | OSF val participants | OSF test participants | same |
| X3 Klados | Klados folds | Klados val | Klados test folds | SNR per region etc. |

Design consequences:
- Â must be estimated per recording from its own EEG; a Klados-learned Â (one fixed B, symmetric HEOG) cannot be used for X1. Klados has rank 2 and no spike potential, OSF likely 3–4 → r and the burst branch must adapt per recording.
- Montage: OSF has 17 of the 19 channels (no FP1/FP2); every block must run with missing rows.
- Baselines are scored the same way in X1–X3; the method must beat each on OSF test participants with Wilcoxon-Holm at participant level.
- All checkpoint and hyper-parameter choices are made on validation only; OSF test participants are touched once.

## References (verified unless marked)
- Somers, Francart, Bertrand (2018) J Neural Eng 15:036007, doi:10.1088/1741-2552/aaac92 (PubMed 29393057)
- Blum, Jacobsen, Bleichner, Debener (2019) Front Hum Neurosci 13:141, doi:10.3389/fnhum.2019.00141 (PubMed 31105543)
- Plöchl et al. (2012) PubMed 23087632; Keren et al. (2010) PubMed 19874901 (verified in v4 survey)
- To verify before citing (not in PubMed): Dragomiretskiy & Zosso 2014 (VMD, IEEE TSP); Rehman & Aftab 2019 (MVMD, IEEE TSP); Selesnick et al. 2020 (GMETV); Monga, Li & Eldar 2021 (algorithm unrolling, IEEE SPM); Starck, Elad & Donoho 2005 (morphological component analysis); Kendall et al. 2018 (uncertainty weighting); Haufe et al. 2014 (filters vs patterns)
