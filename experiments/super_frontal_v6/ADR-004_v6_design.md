# ADR-004: Super Frontal v6 — regional, gated, VMD-mode eye removal

**Status:** FINAL DRAFT (15 Dec 2026), revised after two fresh-context critic rounds (§17, §18). Proposed: waiting for the
user decisions in §16.
**Builds on:** `../../STUDY_GUIDE_V5_15DEC.md`, `../super_frontal_v4/ADR-001_v4_architecture.md`,
`../super_frontal_v5/ADR-003_v5_signals_architecture.md`, `../super_frontal_v5/checks/RESULTS.md`,
`../super_frontal_v5/VMD_ROLE.md`, `../super_frontal_v4/KAGGLE.md`, `../super_frontal_v5/KAGGLE.md`.

---

## 0. User constraints (fixed)

1. **EEG only at inference.** EOG and clean EEG only during training.
2. **Regional.** Frontal: VMD + learned mode correction. Back (middle + posterior): **asrpy ASR only**. One model for both.
3. **The GAN stays** (Super Frontal GAN). One judge uses **HEOG/VEOG correlation**.
4. **VMD is central.** The paper sells VMD.
5. **No OSF-SemiSim** anywhere.
6. Must win on **OSF**. Metrics include **SNR, neural preservation, Higuchi FD**.
7. Encoder–decoder generator; **CNN U-Net and Swin-1D** both run. No Mamba.
8. **CNN-LSTM** used as detector, as a judge architecture, and as a plain denoiser baseline.
9. Kaggle only, JSON-only downloads, asrpy for every ASR, later ONNX + MATLAB VMD export.

## 1. Lessons carried in (each maps to a design element)

| # | Lesson | Source | Response |
|---|---|---|---|
| L1 | EOG at run time breaks deployment | faculty | EOG only as labels, teacher, D_corr input |
| L2 | Klados subject pairs leaked | v4 G1 | grouped folds |
| L3 | Klados lateral mixing symmetric; real heads antisymmetric (10/10) | v4, v5 E2 | physics mixtures train lateral; detector never trained on original Klados |
| L4 | ASR teacher missed saccades | v3 | no ASR on the front |
| L5 | Always-on subtraction removes brain (52 % frontal rest; real-EOG regression 27 %) | v5 E1/E4 | removal only inside a dead-zoned gate (§6) |
| L6 | Hand envelope gate missed eye activity | v5 E1 | learned detector on band-passed EOG labels (§6.1) |
| L7 | Per-mode linear regression = broadband regression | v4 | per-mode, per-moment, nonlinear gains |
| L8 | Mode 1 follows EOG at rest (R² 0.42) | v4 | covariance-based floor, not correlation floor (§11.2) |
| L9 | Blinks use modes 2–3 | v4 teacher | allowed-mode prior from the atlas |
| L10 | GAN useless where answers exist | v4 | judges only on real OSF |
| L11 | v5 judges weak, rest unjudged, late ramp, Klados-only selection | v5 | v5.1 fixes + cleaned rest as fakes + new selection |
| L12 | VMD never ablated in v5 | v5 | filterbank and VMD-off rows mandatory |
| L13 | VMD > matched filterbank on real OSF in mask mode (blink .26 vs .36) | v4 | mask vs template pilot decides the main mode (§5.5) |
| L14 | Fixed ASR at back never helped Klados | v4 (meegkit BlockASR, not asrpy) | ASR repair only inside the gate, learned per-region trust |
| L15 | Brain energy in the eye subspace ≈ 0.91× artifact | v5 checks | time- and band-selective removal |
| L16 | Eye estimate already good (VEOG R² .96, HEOG .80) | v5 E4 | effort goes to when/how much |
| L17 | Unfair v4 vs v5 scoring | VMD_ROLE | one scorer, cross-fitted |
| L18 | OSF lacks FP1/FP2 | data | FP1/FP2 dropped p = 0.5 in training, masks |
| L19 | Kaggle RAM crash | v3 | memory-mapped caches |
| L20 | No OSF supervision → v5-level results (.20/.41/.32); teacher halves blink leftover (.48 → .26) | v4/v5 | **EOG teacher is core** |

## 2. Signal model

```
x_c(t) = s_c(t) + Σ_{d∈{H,V}} A_{c,d} o_d(t) + n_c(t)      instantaneous, rank 2 in the low band (v5 checks)
```
200 Hz, 0.5–40 Hz zero-phase band-pass, average reference, applied identically to EEG, training EOG and evaluation EOG.

## 3. Region system

| Region | Klados | OSF | Correction | Reported |
|---|---|---|---|---|
| **Frontal F** | FP1 FP2 F3 F4 F7 F8 Fz | F3 F4 F7 F8 Fz | VMD + gated template/mode removal (§5) | yes |
| **Middle M** | C3 C4 Cz T3 T4 T5 T6 | same | asrpy, gated trust (§7) | yes, T3/T4 horizontal leftover reported separately |
| **Posterior P** | P3 P4 Pz O1 O2 | same | asrpy, gated trust (§7) | yes |

- Lateral pairs (F7,F8), (F3,F4), (FP1,FP2): horizontal = opposite signs, vertical/blink = same sign + front–back gradient.
- Losses and reports per region, equal region weights.
- Back channels are inputs to the encoder and detector (front–back contrast) even though they are only ASR-corrected.

## 4. Inference data flow (EEG only)

```
recording (17 ch on OSF / 19 on Klados)
├─ [P]  0.5–40 Hz, average reference
├─ [V]  Frontal VMD per channel per window (K = 4, α = 2000) → solver centres ω_{c,k};
│        streams m_{c,k} = exact operator outputs at those centres (§5.2)
├─ [D]  Detector (CNN-LSTM, frozen; input = VMD streams + F8−F7, F4−F3, front−back)
│        → γ_H(t), γ_V(t), γ_B(t)  (3 sigmoids: horizontal, vertical, blink)
│        dead-zone γ'_d = clip((γ_d − θ_lo)/(0.7 − θ_lo), 0, 1), θ_lo = 0.3 unless raised per fold (§6.3);
│        γ'_any = max_d γ'_d
├─ [S]  Spatial estimate (closed form; v5 sf_linear.py), d ∈ {H, V, B}
│        V: GEVD V-active vs quiet; H: GEVD H-active vs quiet after deflating V; B: GEVD blink-active vs quiet
│        after deflating H and V (weak → B uses Â_V with its own scale b^B)
│        quiet = all γ < 0.1; brain-leakage canceller on quiet segments; weak 2nd direction (eigenvalue ≤ 3)
│        → physiological horizontal template.  → patterns Â (C×3), virtual eye signals ê_H, ê_V, ê_B
├─ [T]  Exact mode-matched templates T^d_{c,k} = H_k(ω_c) * (Â_{c,d} ê_d)     (§5.2)
├─ [A]  asrpy on all channels (cutoff 10), keep back outputs ASR(x)_b
├─ [G]  Generator (U-Net or Swin-1D) → a^d_k(t), b^d_{c,k} (per window), δ_{c,k}(t) (k ≤ 2), w_R (per back region)
└─ [R]  Fixed removal formulas (§5.3, §7) → ŝ
```
**Cross-fitting.** Everything in [S] (filters V, patterns Â, fallback decision, canceller) and [A] (asrpy calibration)
is fitted on one half of a session and applied to the other half, then swapped: OSF block 1 ↔ block 2; sessions without
block labels (stored −1) use chronological halves. The **same split is used when building training caches**, so training
and test templates have the same quality. asrpy calibration uses all detector-quiet samples of the calibration half
(rest trials + quiet stretches of eye trials, target ≥ 60 s); below 60 s → population calibration from fold-training
participants. Klados (27 s recordings) always uses population calibration.

## 5. Frontal path: VMD, modes, mode correction

### 5.1 VMD
Project solver (`src/eog_clean/vmd.py`, vmdpy 0.2 contract, τ = 0, mirrored signal), K = 4, α = 2000 (v4 AutoVMD with
brain-cost check; K = 3/α = 500 sensitivity row). One window = one 8 s OSF trial (Klados: 8 s windows, centre-scored as v4).
Streams: modes 1–4 sorted by centre + remainder `m_{c,5} = x_c − Σ_k m_{c,k}`; Σ streams = x_c exactly.

### 5.2 What VMD is, exactly, and the mode-matched template
With τ = 0 the solver's fixed point is linear in the signal once the centres are fixed. On the solver's mirrored,
normalised frequency grid, applied as a function of |f|, with `q_j(f) = α (f − f_j)²`, `P = Π_j q_j`,
`P_{¬i} = Π_{j≠i} q_j` and `Z = P + Σ_i P_{¬i}`:
```
H_k(f)   = P_{¬k} / Z      modes 1..4        (= g_k/(1+G) with g_k = 1/q_k, written without division by zero at f = f_k)
H_rem(f) = P      / Z      remainder          (Σ_k H_k + H_rem = 1)
```
Critic check: this reproduces the project solver's modes and remainder at 0.000 relative error on a synthetic frontal trace.
**Definition used everywhere:** the streams are the operator outputs at the solver's centres (not the solver's own
outputs), so windows that hit the iteration cap stay exact by construction. Unit test: ‖operator − solver‖ / ‖x‖ < 1e-3
on converged windows; capped windows counted and reported.
So **VMD = an adaptive Wiener filterbank whose centre frequencies are chosen per channel and per window** (the only
nonlinear step). Consequences:
- `T^d_{c,k} = H_k(ω_c) * (Â_{c,d} ê_d)` puts the eye template into exactly the band that produced each EEG mode.
- **Exact per-mode ground truth** on GT data: `m_k(s + a) = H_k * s + H_k * a`, so the mode loss target `a_{c,k} = H_k * a_c` is exact.
- The matched filterbank control = the same H with centres frozen at their training medians (no band tuning).
- Unit test: operator vs solver relative error < 1e-3 per window, every window in the cache job.

### 5.3 Removal formula (front)
```
r_{c,k}(t) = Σ_{d∈{H,V,B}} γ'_d(t) · M^d_k · a^d_k(t) · b^d_{c,k} · T^d_{c,k}(t)   +   γ'_any(t) · δ_{c,k}(t)·[k ≤ 2]
ŝ_c(t)    = x_c(t) − Σ_k r_{c,k}(t)
```
| Term | Range | Decided by | Meaning |
|---|---|---|---|
| γ'_d | 0–1, dead-zoned | frozen detector | **gate**: no event → exactly zero removal |
| M^d_k | {0, 1} | Stage-0 atlas, per fold, fixed | allowed modes per direction |
| a^d_k(t) | 0–1.5 | generator | how much eye in mode k now (shared across channels: low-rank physics) |
| b^d_{c,k} | 0.5–1.5 | generator, one value per 8 s window | per-channel scale correction of Â |
| δ_{c,k}(t) | ±0.05 σ(m_{c,k}), k ≤ 2 | generator | small residual outside the 3 directions |

Blinks are their own direction B (own pattern Â_B from blink-active GEVD, own gains and scales), because the eyelid field
differs from a vertical saccade's (blink complement energy 1.26× rest) and a bounded δ is too small to cover it.
v5 is the special case γ = a = b = M = 1, δ = 0, no B. Spike-potential removal is not claimed (mostly above 40 Hz); the
20–40 Hz onset ratio is descriptive only.

### 5.4 Mask alternative (v4 style)
`r_{c,k} = γ'_any · M^any_k · (1 − μ_{c,k}(t)) · m_{c,k}(t)`, μ ∈ [0, 1].

### 5.5 Template vs mask pilot (pre-registered)
One pilot on fold 0 (validation participants, both seeds): the winner on the selection score (§12) becomes the main
removal; the other becomes an ablation row. Decided before any main run. This is the only global choice not made on the
mean over folds (cost); disclosed in the paper, together with the fact that fold-0 validation participants are test
participants in other folds. Pre-registered hypothesis H-VMD: **VMD ≥ matched filterbank**
on P1 at equal rest change. Expected: a large gap in mask mode (v4), a small gap in template mode (88 % of template energy
lands in mode 1 at α = 2000); both are reported.

## 6. Detector (CNN-LSTM) and labels

### 6.1 Labeller (training only)
- Band-pass EOG 0.5–40 Hz (same as EEG, so a held eye position appears as the same decaying transient it causes in EEG).
- `H-active` where |BP(HEOG)| > 3 × MAD_rest, `V-active` likewise on VEOG, `blink` = VEOG peaks 100–400 ms wide above
  5 × MAD_rest; all dilated ±100 ms. Multi-label (an oblique saccade is H and V).
- Validated against the authors' sample-level `ARTIFACTCLASSES` (1 right, 2 left, 3 up, 4 down, 5 blink, 6 rest; cached as
  `artifact_classes`): Cohen's κ per class reported. Direction (left/right, up/down) is carried by the template sign, so
  the gate needs only H/V/blink.

### 6.2 Model
CNN (3 blocks, 32 filters) → BiLSTM (64) → 3 sigmoids. Inputs: frontal VMD streams + F8−F7, F4−F3, front−back.
Trained per fold on OSF training participants + physics mixtures (never original Klados: L3), BCE, then **frozen**.
Strict-row detector: physics mixtures only.
Input variants for the VMD figure: raw | matched filterbank | VMD streams (same model). Report AUROC and event-F1.

### 6.3 Gate safety
- Dead-zone (§4) so small rest probabilities give exactly zero.
- Why a sample-fraction budget is not enough: gate-induced rest change ≈ √p · c · a (c ≈ 0.3–0.5 from E1's 52 % ungated
  change), so p = 2 % of open rest samples already costs ≈ 4–7 %; meeting 1 % needs p ≲ 0.06 %.
- **Pre-registered budget in rest-change units:** gate-induced rest change (SF-Gate with a = b = 1, cross-fitted,
  validation participants) ≤ 0.5 % frontal. If missed, θ_lo is raised in steps of 0.05 per fold until it holds; the final
  θ_lo per fold is reported.
- Probe sensitivity: how much each probe (§13) moves γ.

## 7. Back path: asrpy with gated trust
```
ŝ_b(t) = x_b(t) + γ'_any(t) · w_R · (ASR(x)_b(t) − x_b(t)),      w_R ∈ [0,1], one scalar per region (M, P)
```
- asrpy run on all channels (17 OSF / 19 Klados) so eye activity is in its covariance; back outputs only. Cutoff 10
  (5, 20 sensitivity). Calibration cross-fitted as in §4.
- Plain-ASR-everywhere-in-time (γ' ≡ 1, w = 1) is an ablation row; non-eye bursts are out of scope and stated so.
- Known limit: slow propagated eye drift at the back; T3/T4 horizontal residual fraction reported honestly.

## 8. Generator (one encoder–decoder for the whole head)

### 8.1 Inputs
- Frontal stream tokens (C_F × 5): [m_{c,k}, T^H_{c,k}, T^V_{c,k}, T^B_{c,k}] + FiLM on (ω_{c,k}, k, channel id, pair id, presence).
- Back tokens (C_B): [x_b, ASR(x)_b].
- Global: ê_H, ê_V, ê_B, γ'_H, γ'_V, γ'_B, F8−F7, F4−F3, front−back.

### 8.2 Encoders
- **A (primary): 1-D CNN U-Net**, v5 width 32, 3 downsamplings, dilated bottleneck, weights shared over tokens,
  a cross-token attention block per scale (lets F7 mode 1 see F8 mode 1; front sees back).
- **B (secondary): Swin-1D U-Net**, patch 8 samples (40 ms), window 32 patches (≈ 1.3 s), shifted windows every second
  block, 3 stages × 2 blocks, patch merging ×2, same cross-token block; parameters matched to A within 10 %. Run on all
  folds, 1 seed; promoted to primary only if it beats A on the pooled validation score.

### 8.3 Heads
a^d_k(t) (time series per direction × mode), b^d_{c,k} (pooled over time within each 8 s window), δ_{c,k}(t) for k ≤ 2, w_M, w_P.

## 9. Stage 0 — VMD mode atlas (per fold, CPU)
On fold-training participants (OSF) and physics mixtures, with the labeller:
- Per class × frontal channel × stream: energy ratio vs quiet, centre-frequency shift, |corr| with band-passed EOG,
  Higuchi FD, F7 vs F8 sign of mode 1; same for the matched filterbank.
- `M^d_k = 1` if median eye/quiet energy ratio > 2 in ≥ 75 % of sessions.
- K check: does K = 4 keep eye energy and alpha in different modes in ≥ 90 % of quiet/event windows?
- Detector variants (raw / filterbank / VMD) → the "VMD carries the eye" figure.
- JSON out; figures drawn locally; a separate cheap agent checks every figure against its JSON.

## 10. The Super Frontal GAN: 3 judges

| Judge | Architecture | Real | Fake | Question |
|---|---|---|---|---|
| **D_corr** (user-mandated EOG-correlation judge) | ridge branch (closed form) + small CNN regressor | — (adversary that predicts EOG) | cleaned frontal ŝ_F on event samples | "Can HEOG/VEOG still be predicted from the cleaned EEG beyond what calm EEG allows?" |
| **D_quiet** (the CNN-LSTM judge) | CNN-LSTM real/fake; spectral norm on conv/linear layers + R1 penalty (not on LSTM recurrent weights) | same person's quiet frontal segments from one half of their quiet pool | cleaned eye-event segments **and cleaned rest segments from the other, disjoint half** | "Does this look like this person's calm EEG?" Three views: waveform, log-STFT, and VMD bands with the person's **frozen quiet centres** (a person-specific fixed filterbank, so centre shifts during events are not punished) |
| **D_dom** | MLP on encoder features, gradient reversal | Klados/physics features | OSF features | dataset-invariant features (hypothesis from v5 fold 1; unverified until the v5.1 domain-only arm returns) |

Cut after round 1: D_res (duplicated D_quiet; same family as an evaluator), D_shape (its "real" EOG examples carry brain;
replaced by a TV penalty), per-stream D_mode (punished VMD centre shifts).

## 11. Losses

Notation: `a = x − s` true artifact, `â = x − ŝ`, `a_{c,k} = H_k * a_c` (exact), regions R ∈ {F, M, P}.

### 11.1 Ground-truth data (Klados grouped folds + physics mixtures)
| Loss | Formula |
|---|---|
| Exact mode | Σ_{c∈F,k} ‖r_{c,k} − a_{c,k}‖² / Σ ‖a_{c,k}‖² |
| Region SNR | −mean_R min(SNR_R(ŝ, s), 40) / 40 |
| Band power | Σ_R Σ_b \|log P_b(ŝ_R) − log P_b(s_R)\|, b ∈ δ θ α β γ(≤ 40) |
| Silence | ‖ŝ − x‖² / ‖x‖² on clean-only inputs |

### 11.2 Real OSF training participants (EOG used only here)
| Loss | Formula |
|---|---|
| **Teacher (core)** | on samples labelled d: Σ_{c∈F} Σ_k ‖r^d_{c,k} − β^teach_{c,k,d} · H_k(ω_c) * BP(EOG_d)‖², with r^d the d-part of r |
| Rest hinge | max(0, ‖ŝ − x‖/‖x‖ − 0.01) on labeller-quiet samples |
| Covariance leftover | for the event's own direction d only, pooled over channels: Σ_{c∈F} max(0, \|cov(ŝ_c, EOG_d)\|_ev − \|cov(x_c, EOG_d)\|_quiet) / Σ_{c∈F} \|cov(x_c, EOG_d)\|_ev |

- **Teacher refit in v6 form** (not v4's 44-coefficient lagged regression with its own 99th-percentile gate): one scalar
  β per (channel, stream, direction), least squares of m_{c,k} on H_k(ω_c) * BP(EOG_d) over samples the v6 labeller marks
  as d, only for streams where the fit exceeds the fold's quiet floor. Fitted per fold, per participant.
- The covariance floor replaces the draft's correlation floor (correlation floors .16/.37/.37 sat above the targets and
  gave zero gradient where it mattered). Pooling over channels avoids division by near-zero loadings (Fz for horizontal);
  the floor uses labeller-quiet samples, not rest trials (rest trials contain blinks).

### 11.3 Adversarial and regularisers
- D_corr in absolute units: explained EOG power `EP = var(EOG_d) − MSE_Dcorr`;
  `L_corr = max(0, EP(ŝ, event) − EP(x, quiet)) / var(EOG_d, event)` (no R² floor, same reason as §11.2). GAN-off keeps
  only the ridge branch.
- D_quiet: hinge (generator side `−D(fake)`), feature matching.
- D_dom: gradient reversal, weight 0.1.
- Total variation on a(t) and δ(t); weak pull b → 1.
- λ_adv ∈ {0.05, 0.2} chosen on validation; ramp epochs 5–15; 2 judge steps per generator step; min 40 epochs.

### 11.4 Judge losses
D_quiet hinge; D_corr MSE of EOG prediction (trained on cleaned events and on real rest); D_dom cross-entropy.

### 11.5 Not trained on (kept as untrained endpoints)
Higuchi FD, neural gain / SDR-SIR-SAR, covariance structure. Preserving them without optimising for them is the stronger claim.

## 12. Training protocol

| Stage | Data | Trains | Judges | Output |
|---|---|---|---|---|
| 0 | per fold: OSF fold-train + physics | labeller check, detector (OSF+physics) and strict detector (physics only), atlas, teacher | — | frozen detectors, M, teacher targets |
| 1-strict | Klados grouped folds + 15 physics mixtures/recording, strict detector | generator | off | **strict row** (no OSF at all) |
| 1-main | same data, OSF+physics detector | generator | off | starting point for Stage 2 |
| 2 | + OSF fold-train participants | generator continues from 1-main (detector frozen) | on | **main model** |

- 5-fold participant CV; per fold 3 validation participants (selection only); all 27 tested once.
- Selection score: physics-mixture validation SNR (normalised) − OSF-validation absolute residual fraction RF (§13) −
  10·max(0, cross-fitted rest change − 0.01). EMA weights. Global choices (λ, encoder) on the mean over folds; the
  template/mask pilot is the one disclosed exception (§5.5).
- 2 seeds for the main arm.
- Hashed pre-registration file committed before any test scoring.

## 13. Evaluation (one scorer, cross-fitted)

- **Residual fraction** RF_d = Σ_{c∈F} |cov(ŝ_c, EOG_d)| / Σ_{c∈F} |cov(x_c, EOG_d)| on events of type d (absolute per
  channel, so over-subtraction is not rewarded and F7/F8 cannot cancel; 0 = removed, 1 = untouched). Each participant's
  **perfect-cleaning floor** Σ_c |cov(x_c, EOG_d)|_quiet / Σ_c |cov(x_c, EOG_d)|_event is reported beside it. The signed
  version is reported descriptively (sign shows over-subtraction). |corr| also reported. EOG_eval = HEOG_LPF/VEOG_LPF,
  band-passed 0.5–40 Hz.
  Honest note: these are the same electrodes as the training EOG (low-passed), so RF is valid across participants but
  not independent of the training signal → co-primary measures below.
- **Neural preservation**: cross-fitted rest change (frontal, whole, per band); **probe retention** on real OSF:
  (i) frontal slow ERP 1–4 Hz with Â_V-like topography, (ii) frontal theta burst, (iii) alpha burst; placed in rest and
  overlapping eye events (the in-subspace-at-event cell reported descriptively); retention gain and NRMSE.
- **LDA eye-decodability** (`metrics.eye_decodability`, GroupKFold by participant, never trained against).
- **SNR** on Klados original and physics mixtures (F/M/P/whole), RRMSE time/spectral, neural gain, SDR/SIR/SAR.
- **Higuchi FD** (kmax 8): GT data |HFD(ŝ) − HFD(s)|; OSF: cleaned 2 s event windows vs the person's quiet HFD
  distribution, and HFD change on rest.
- Per-session diagnostics: GEVD angle (training sessions), fallback flag, gate false-alarm rate.

**Primary endpoints:** P1 = mean RF over H/V/blink; P2 = cross-fitted frontal rest change (one-sided non-inferiority
against the fixed 1 % margin); P3 = probe retention. Holm over m = 7 tests: P1 and P3 each against asrpy-10, gated
VME-GMETV and the CNN-LSTM trained with the same OSF recipe (6), plus P2's non-inferiority test (1). Secondary: SNR, HFD,
LDA decodability, spike ratio, per-region results; bootstrap CIs and Cliff's δ. With n = 27, about 21/27 consistent
per-participant wins are needed.
**Targets (pre-registered in RF):** RF_H, RF_V, RF_B each below v4 re-scored with this scorer on the same participants,
and P2 ≤ 1 %. The |corr| values of v4 (.09 / .34 / .19) are kept as descriptive reference points only.

### Comparison rows
raw · asrpy 5/10/20 · gated asrpy · SVMD-FCM · VME-GMETV · gated VME-GMETV · **SF-Gate** (templates + detector gate,
no generator) · v4 · v5.1 · plain CNN-LSTM denoiser (Klados + physics) · CNN-LSTM with the same OSF recipe · open-weight
models unchanged (EEGANet, EEGOAR-Net flagged as likely trained on OSF).

### Ablations (8)
matched filterbank instead of VMD · mask (or template) · gate off · GAN off · D_corr off · teacher off · strict (Stage 2 off) · K3/α500.

### Robustness (secondary)
noise (white, EMG-like), 1–3 dropped channels, amplitude ×0.5–×2, 50 Hz line, reference change.

## 14. Build order and budget
1. CPU: exact VMD operator + unit test → labeller + κ → Stage 0 per fold → **SF-Gate and gated baselines** (an early,
   publishable floor).
2. GPU: generator without GAN → add judges → template/mask pilot → Swin arm → ablations.
3. CPU: scoring, statistics.

GPU budget (runs = folds × seeds × arms): main 2 λ × 2 seeds × 5 = 20 · Stage 1-strict 5 · Stage 1-main 5 · Swin 5 ·
pilot 4 · ablations 8 × 5 = 40 · CNN-LSTM baselines 10 → **≈ 89 runs × 0.9 GPU-h ≈ 80 GPU-h**, about 1–1.5 weeks over
accounts A/B/C (v4: 10 runs in 4.4 h on T4×2).

## 15. Risks
| Risk | Mitigation |
|---|---|
| Template mode gives a small VMD gain over filterbank | mask pilot; VMD also central in detector, exact mode targets, D_quiet view; H-VMD pre-registered either way |
| Detector misses events → leftover | SF-Gate and gate-off rows quantify it |
| Detector false alarms → rest damage | dead-zone + ≤ 0.5 % gate-induced rest-change budget + rest hinge |
| D_corr removes brain shared with EOG | covariance floor at rest; probe retention every epoch |
| Teacher inherits EOG-borne brain | event-gated, above rest; teacher-off ablation |
| Back leaves slow propagated eye | reported per region (T3/T4) |

## 16. Open user decisions
1. **Physics mixtures with OSF training participants' EOG segments as eye sources** on Klados clean EEG (exact ground
   truth; not SemiSim, which used OSF rest EEG as the clean signal). Klados EOG is 99.8 % < 4 Hz vs 83–94 % on OSF, so
   OSF waveforms add realistic saccade edges. Recommended: allow.
2. Protocol as §12 (strict row + main row). Recommended: accept.

## 17. Changes from draft 1 (critic round 1)
| Critic point | Change |
|---|---|
| VMD filter formula wrong (12–44 % error, no remainder) | exact operator §5.2 + unit test |
| VMD gain small in template mode | mask pilot, H-VMD pre-registered, filterbank built from same H |
| Stage-0 leakage under CV | Stage 0 per fold |
| Strict row used OSF detector | physics-only detector for strict |
| Evaluation EOG = same electrodes | claim reworded; probe retention + LDA co-measures; eval EOG band-passed |
| Correlation floor too lenient | covariance floor + residual fraction |
| Soft-gate rest leak | dead-zone + false-alarm budget; δ limited to k ≤ 2, ±0.05σ |
| Softmax gates, wrong held-position labels | 3 sigmoids, band-passed labeller, κ vs ARTIFACTCLASSES |
| Detector fine-tuning breaks caches | detector frozen |
| In-sample calibration | cross-fitting |
| No real-data signal without SemiSim | teacher core; OSF-EOG physics mixtures (user decision) |
| Too many judges | 3 judges; CNN-LSTM kept as D_quiet's architecture |
| Real-data Higuchi loss gameable | Higuchi only as endpoint |
| Back trust → 0; asrpy calibration | gated trust per region, whole-head asrpy, cross-fitted / population calibration |
| Too many gain tracks | factorised a_k(t)·b_{c,k} |
| Noisy selection | physics SNR + OSF RF + rest penalty, EMA, fold-mean choices |
| Gate might be the whole story | SF-Gate, gated baselines, CNN-LSTM with OSF recipe |

## 18. Changes from critic round 2
| Critic point | Change |
|---|---|
| Operator: division by zero at f_k; capped windows; per-stream relative error | product form (§5.2); streams defined as operator outputs; error relative to ‖x‖ |
| Covariance floor unstable per channel; floor from rest trials | own direction only, pooled over channels, floor from labeller-quiet samples |
| 2 % false-alarm budget ⇒ 4–7 % rest change | budget in rest-change units (≤ 0.5 %), pre-registered θ_lo raise |
| D_quiet real and fake pools overlap; SN on LSTM | disjoint halves; SN on conv/linear + R1 |
| Factorised gains force blink = vertical topography | blink is its own direction B with Â_B; b per 8 s window |
| GEVD not cross-fitted; train/test template quality differ; no-block sessions; short asrpy calibration | all of [S] cross-fitted, same split in training caches, chronological halves, ≥ 60 s or population |
| Signed RF rewards over-subtraction; F7/F8 cancel | absolute pooled RF + per-participant floor |
| D_corr kept R² floor | explained-power form |
| Teacher formula ≠ v4 teacher | refit in v6 form, per fold |
| [V] after [D]; pilot vs fold-mean rule; strict needs its own Stage 1; targets in |corr|; Holm count; index bug; budget; 17 vs 19; D_dom claim | all fixed in §4, §5.5, §12, §13, §11.2, §14, §7, §10 |
