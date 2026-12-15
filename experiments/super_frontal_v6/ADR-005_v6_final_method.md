# ADR-005: Super Frontal v6 — final method (end to end)

**Status:** ACCEPTED by the user, 15 Dec 2026 ("ok now finalise the entire methodology"). Supersedes ADR-004.
**Build checklist:** `CHECKLIST_V6.md` (same folder). **Background:** `../../STUDY_GUIDE_V5_15DEC.md`, ADR-004 (lessons L1–L20 still apply).

One sentence: *frontal EEG is split into modes by vmdpy; the eye signal estimated from the EEG is split into the same
modes with vmdpy's own filters; a CNN-LSTM decides when an eye event is happening; inside each event a GAN-trained
generator decides how strongly to subtract each mode's eye template; the back of the head is repaired by asrpy during
the same events.*

---

## 0. Fixed constraints

1. **EEG only at inference.** EOG and clean EEG are used only for training and scoring.
2. **Regional.** Frontal: VMD + per-mode eye templates. Middle and posterior: **asrpy only**. One model for the whole head.
3. **Packages, not home-made algorithms.** VMD = `vmdpy` (pip). ASR = `asrpy`. Linear algebra = numpy/scipy/sklearn. Networks = PyTorch.
4. **The GAN stays.** One judge is the **HEOG/VEOG judge**, one is the **CNN-LSTM judge**.
5. **No OSF-SemiSim.** Ground truth comes from Klados and physics mixtures only.
6. Must work on **real OSF**. Report **SNR, neural preservation, Higuchi FD**.
7. Kaggle-only compute; download JSON/logs only; code reaches Kaggle by git commit (public repo, no Claude attribution).

## 1. Data

| Set | What | Use |
|---|---|---|
| **Klados** | 53 recordings, 19 ch, 200 Hz, 27 s; clean EEG + fixed symmetric eye mix (F7 = F8 = +0.22, unphysiological) | ground-truth training; SNR reporting; never used to train the detector |
| **Physics mixtures** | Klados clean EEG + random physiological lead field (`physio_lead_field`, v5) × eye source. Eye sources: Klados HEOG/VEOG **and band-passed HEOG/VEOG segments of the fold's OSF training participants** (decided 15 Dec). FP1/FP2 dropped with p = 0.5. 10 per recording (5 Klados-EOG, 5 OSF-EOG) | main ground-truth training data; exact answers with realistic lateral signs and saccade edges |
| **OSF (Kobler 2020)** | 30 sessions, 27 participants, 17 ch (no FP1/FP2), 8 s trials: rest / horizontal / vertical / blink; HEOG, VEOG, HEOG_LPF, VEOG_LPF; sample labels `ARTIFACTCLASSES`; block numbers | real-data training (EOG as teacher and judge target only) and the main test |

**Splits.** 5-fold cross-validation **by participant** on OSF (every one of the 27 tested once; sessions of one person stay
together). Klados uses the existing grouped folds (`klados_folds.py`, subject pairs kept together); Klados fold *i* is
paired with OSF fold *i*. Inside each fold: 3 OSF training participants and one Klados group are held out for validation
(model selection only). Physics mixtures inherit the fold of their Klados recording, and their OSF eye sources come only
from that fold's OSF training participants.

## 2. Pre-processing (identical for EEG, training EOG and evaluation EOG)

- 200 Hz; 0.5–40 Hz zero-phase Butterworth (order 4, `scipy.signal.sosfiltfilt`); average reference over present channels.
- **Window** = 8 s (1600 samples). OSF: one trial = one window. Klados / continuous data: 8 s windows, 50 % overlap,
  the central 4 s of each window kept (overlap-add).

## 3. Regions

| Region | Klados | OSF | Correction |
|---|---|---|---|
| **Frontal F** | FP1 FP2 F3 F4 F7 F8 Fz | F3 F4 F7 F8 Fz | VMD modes − gated eye templates (§5) |
| **Middle M** | C3 C4 Cz T3 T4 T5 T6 | same | asrpy, gated, learned trust w_M (§6) |
| **Posterior P** | P3 P4 Pz O1 O2 | same | asrpy, gated, learned trust w_P (§6) |

Back channels are also *inputs* (front–back contrast helps recognise vertical movements and blinks). Losses and reports
are per region with equal region weights.

## 4. Inference flow (EEG only)

```
EEG window (17 ch OSF / 19 ch Klados)
 │
 ├─[1] pre-process (§2)
 ├─[2] VMD (vmdpy) per frontal channel ─→ centres ω_c  ─→ 5 streams per channel (4 modes + remainder)      §5.1
 ├─[3] eye estimate (v5 SF-Linear, EEG only) ─→ virtual eye signals ê_H, ê_V and head patterns Â            §5.2
 ├─[4] templates: Â·ê passed through each mode's own VMD filter ─→ T_{c,k,d}                               §5.3
 ├─[5] detector (CNN-LSTM, frozen) ─→ p(t) ─→ gate g(t): 0 = calm, 1 = eye event, soft 50 ms edges           §7
 ├─[6] asrpy on all channels ─→ ASR(x) used on back channels only                                         §6
 ├─[7] generator (CNN U-Net; Swin-1D arm) ─→ strengths ρ_{c,k,d} (one per eye event), trusts w_M, w_P       §8
 └─[8] fixed formulas ─→ clean EEG ŝ
        front:  ŝ_c = x_c − g(t) · Σ_k Σ_d ρ_{c,k,d} · T_{c,k,d}(t)
        back:   ŝ_b = x_b + g(t) · w_R · (ASR(x)_b − x_b)
```

## 5. Frontal path

### 5.1 VMD with vmdpy
```python
from vmdpy import VMD
z = x_c / rms(x_c)                                      # unit RMS so vmdpy's absolute tolerance means the same everywhere
u, u_hat, omega = VMD(z, alpha=2000, tau=0., K=4, DC=0, init=1, tol=1e-7)
centres = omega[-1]                                     # vmdpy's final centre frequencies (cycles/sample, 0–0.5)
```
- K = 4, α = 2000 (v4 AutoVMD choice). vmdpy caps iterations at 500: windows that hit the cap are counted and reported.
- **Streams.** vmdpy chooses the centres; the streams are vmdpy's own mode filters (its update line
  `1/(1 + α(f − ω_k)²)`, solved at the fixed point) applied at those centres. Written stably:
  `q_j = α(f − ω_j)²`, `P = Π_j q_j`, `P_¬k = Π_{j≠k} q_j`, `Z = P + Σ_j P_¬j`,
  `H_k = P_¬k / Z` (modes 1–4, sorted by centre) and `H_rem = P / Z` (remainder). Σ H = 1, so the 5 streams add up to x_c exactly.
  Same mirroring and frequency grid as vmdpy (mirror half a window on each side, `freqs = (1..T)/T − 0.5 − 1/T`, filter on |f|).
- **Check (unit test):** these filters applied to z reproduce vmdpy's returned modes `u`, relative error < 1e-3 of ‖z‖ on
  converged windows. Using the filter outputs as the streams means the EEG modes and the templates (§5.3) come from
  *exactly* the same filters.
- **Why this is VMD's selling point:** at fixed centres VMD is a Wiener filterbank (Dragomiretskiy & Zosso 2014); the only
  adaptive step is that centres follow each channel and window. Eye-to-scalp transfer depends on frequency, and blinks and
  eye movements transfer differently (Gasser 1985; Kenemans 1991). Per-mode templates with per-mode strengths are a
  data-adaptive form of frequency-domain regression. Tested against a fixed filterbank with the same filter shapes
  (centres frozen at the training medians): pre-registered hypothesis **H-VMD: VMD ≥ fixed filterbank on P1 at equal rest change**.

### 5.2 Eye estimate (EEG only)
v5 `sf_linear.SFLinear`, unchanged: per session, 1 s segments are scored for lateral and vertical eye activity from the
EEG itself; GEVD of the < 4 Hz covariance (active vs quiet) gives eye filters, patterns Â (C × 2) and virtual eye
signals ê_H, ê_V; a weak second direction falls back to a physiological horizontal pattern. v5 quality: R² vs real
HEOG 0.80, VEOG 0.96.
- **Cross-fitting:** fitted on one half of a session, applied to the other half, then swapped (OSF block 1 ↔ 2; sessions
  without block labels: chronological halves). The same split is used in the training caches.
  Klados (27 s) is fitted per recording.

### 5.3 Eye templates
```
T_{c,k,d}(t) = H_k(ω_c) applied to ( Â_{c,d} · ê_d(t) )        c ∈ frontal, k ∈ 4 modes + remainder, d ∈ {H, V}
```
The template is the estimated eye signal, scaled to channel c, cut into exactly the band that produced mode k of that
channel in that window. Because Σ_k H_k = 1, Σ_k T_{c,k,d} = Â_{c,d}·ê_d (v5's estimate).

### 5.4 Removal
```
ŝ_c(t) = x_c(t) − g(t) · Σ_k Σ_{d∈{H,V}} ρ_{c,k,d} · T_{c,k,d}(t)
```
| Term | Range | Set by | Meaning |
|---|---|---|---|
| g(t) | 0 or 1, 50 ms soft edges | frozen detector (§7) | **when**: calm → exactly 0 → EEG untouched |
| ρ_{c,k,d} | 0–2, **constant within each eye event** | generator (§8) | **how strongly** to subtract mode k's eye template on channel c |
| T_{c,k,d}(t) | — | §5.3 | **what shape** to subtract |

- ρ ≡ 1 is **SF-Gate**: v5's subtraction, but only inside eye events. The generator learns per-mode, per-event departures
  from it (e.g. ρ ≈ 0 where a mode carries no eye, ρ > 1 where the estimate is too small).
- Constant per event follows physics: volume conduction is instantaneous and the eye-to-scalp factor is stable within a
  session (Gratton 1983), but differs by frequency (hence per mode) and by event type (hence per event).
  An event = one connected run of g > 0; ρ(t) from the network is averaged over that run.
- Blinks use the V template; their different topography is absorbed by their own per-event ρ.

## 6. Back path (asrpy)
```
ŝ_b(t) = x_b(t) + g(t) · w_R · (ASR(x)_b(t) − x_b(t)),     w_R ∈ [0, 1], one per region (M, P), per window
```
- asrpy (`asr_calibrate`, `asr_process`) on **all** channels so the eye is inside its covariance; only back outputs used.
  Cutoff 10 (v4 choice; 5 and 20 as sensitivity rows).
- Calibration: detector-quiet samples of the *other* half of the session (cross-fitted), ≥ 60 s; if less, population
  calibration from the fold's training participants. Klados: always population calibration.
- Non-eye artifacts (muscle, pops) are out of scope and stated so.

## 7. Detector (CNN-LSTM) and the gate

**Labels (training only, from EOG):** band-pass HEOG/VEOG 0.5–40 Hz; eye event where |BP(HEOG)| or |BP(VEOG)| exceeds
3 × MAD of the person's rest trials; drop runs < 50 ms; pad ±100 ms. Physics mixtures: same rule on the injected eye
source, with the MAD taken over its own calmest 30 % of samples. Event *type* for scoring comes from the OSF trial condition (horizontal / vertical / blink). Agreement with the
authors' `ARTIFACTCLASSES` is reported as Cohen's κ.

**Model:** input = frontal VMD streams (5 ch × 5, FP1/FP2 zero + presence flag when absent) + F8−F7, F4−F3,
mean(F) − mean(P). CNN (3 blocks, 32 filters, kernel 7) → BiLSTM (64) → 1 sigmoid per sample p(t). Binary cross-entropy.
Trained per fold on OSF training participants + physics mixtures (never original Klados: its symmetric mix would teach a
wrong lateral sign), then **frozen**.

**Gate:** g = 1 where p > θ; runs < 50 ms removed; gaps < 100 ms merged; ±100 ms padding; 50 ms raised-cosine edges;
exactly 0 elsewhere.
**Threshold θ (pre-registered rule):** on the fold's validation participants, the smallest θ for which SF-Gate (ρ ≡ 1)
changes rest EEG by ≤ 0.5 % (rest change defined in §11). θ per fold is reported with AUROC and event-F1.

## 8. Generator (one encoder–decoder for the whole head)

**Inputs (tokens):**
- each frontal channel: its 5 streams + 10 templates (5 × H, 5 × V), with FiLM on (centre frequencies, channel id,
  lateral-pair id, presence flag);
- each back channel: x_b and ASR(x)_b;
- global: ê_H, ê_V, g(t), F8−F7, F4−F3, mean(F) − mean(P).

**Encoders:**
- **A (main): 1-D CNN U-Net** (v5 width 32, 3 down-samplings, dilated bottleneck), weights shared over tokens, one
  cross-token attention block per scale (F7 sees F8, front sees back).
- **B (arm): Swin-1D U-Net**, patch 8 samples (40 ms), window 32 patches (≈ 1.3 s), shifted windows every second block,
  3 stages × 2 blocks, same cross-token block; parameter count within 10 % of A. All folds, 1 seed; becomes main only if it
  wins on the mean validation score.

**Heads:** ρ_{c,k,d}(t) = 2·sigmoid(·) (then averaged per event, §5.4); w_M, w_P = sigmoid(·) pooled over the window.

## 9. The Super Frontal GAN: two judges

| Judge | Architecture | Trained to | Generator is punished when |
|---|---|---|---|
| **D_eog** (HEOG/VEOG judge) | small 1-D CNN regressor on the 5 cleaned frontal channels, 2 s crops | predict band-passed HEOG and VEOG (OSF) or the true injected eye source (physics), MSE; trained on cleaned event crops *and* raw calm crops | it can still predict the EOG from cleaned eye-event EEG better than it can from calm EEG |
| **D_calm** (CNN-LSTM judge) | CNN (3 blocks) → BiLSTM → real/fake; input = candidate + one calm reference crop of the same person; two views: waveform and log-spectrogram; spectral norm on conv/linear layers + R1 penalty | real = the person's calm frontal crops (half A of their calm pool); fake = cleaned eye-event crops and cleaned rest crops (half B, disjoint) | cleaned EEG does not look like that person's calm EEG |

- D_eog in explained-power units: `EP = var(EOG) − MSE_judge`;
  `L_eog = max(0, EP(ŝ, events) − EP(x, calm)) / var(EOG, events)`. The calm floor stops the generator from deleting
  brain activity that the EOG electrodes also pick up.
- Judges see only data with an eye answer (OSF training participants, physics mixtures); Klados original is never judged.

## 10. Losses

`a = x − s` (true artifact), `a_{c,k} = H_k(ω_c)` applied to `a_c` (exact, because the streams are linear filters at fixed
centres), removal `r_{c,k} = g · Σ_d ρ_{c,k,d} T_{c,k,d}`.

| Group | Loss | Formula | Weight |
|---|---|---|---|
| Ground truth (Klados + physics) | mode | Σ_{c∈F,k} ‖r_{c,k} − a_{c,k}‖² / Σ ‖a_{c,k}‖² | 1 |
| | region SNR | −mean_{R∈F,M,P} min(SNR_R(ŝ, s), 40 dB) / 40 | 1 |
| | band power | Σ_R Σ_b \|log P_b(ŝ_R) − log P_b(s_R)\|, b = δ θ α β γ(≤ 40 Hz) | 0.1 |
| | silence | ‖ŝ − s‖² / ‖s‖² when the input is clean EEG only | 1 |
| Real OSF (EOG used only here) | **teacher** | on event samples: Σ_{c,k} ‖r_{c,k} − Σ_d β_{c,k,d} · H_k(ω_c)(BP(EOG_d))‖² / Σ ‖teacher‖² | 1 |
| | rest hinge | max(0, rest change − 0.01) on OSF rest trials (§11) | 10 |
| Adversarial | D_eog, D_calm | L_eog; hinge −D_calm(fake) | λ_adv each |
| Regulariser | pull to SF-Gate | mean (ρ − 1)² | 0.01 |

- **Teacher β:** for each (participant, channel, stream), a joint least-squares fit of the EEG stream m_{c,k} on
  [H_k(BP(HEOG)), H_k(BP(VEOG))] over that participant's labelled events (fold training participants only) gives
  β_{c,k,H}, β_{c,k,V}; used only where the fit beats the participant's calm floor. In v4 the teacher halved blink leftover (.48 → .26), so it is a core part.
- λ_adv = 0.1 by default; if the running v5.1 comparison (.05 vs .2) settles it first, use its winner. GAN ramp epochs
  5–15, 2 judge steps per generator step, at least 40 epochs, EMA of generator weights.
- **Not trained on, only measured:** Higuchi FD, probe retention, neural gain. Keeping them intact without optimising for
  them is the stronger claim.

## 11. Definitions used in training and scoring

- **Rest change** = ‖ŝ − x‖ / ‖x‖ (RMS ratio, `metrics.clean_input_change`) on OSF **rest-trial samples that the EOG
  labeller marks calm** (rest trials contain occasional blinks; removing those is correct and is not counted).
  Frontal is primary; whole head and per band are reported.
- **Residual fraction** RF_d = Σ_{c∈F} |cov(ŝ_c, EOG_d)| / Σ_{c∈F} |cov(x_c, EOG_d)| on events of type d (0 = removed,
  1 = untouched); each participant's calm floor is printed next to it. EOG_d for scoring = HEOG_LPF/VEOG_LPF band-passed.
  These are the same electrodes as the training EOG (low-passed), so RF is backed by the EOG-free measures below.
- **Probe retention** = gain of a known small signal p added to real OSF EEG: (F(x+p) − F(x))·p / p·p
  (`metrics.probe_retention`). Probes: slow 1–4 Hz frontal wave with a vertical-like topography, 6 Hz theta burst, 10 Hz
  alpha burst; placed in calm stretches and overlapping eye events. 1.0 = fully kept.
- **Eye decodability** = LDA accuracy for the eye-movement class from cleaned frontal EEG (`metrics.eye_decodability`,
  GroupKFold by participant). Chance = fully removed.

## 12. Training protocol

| Stage | Where | Data | Trains | Output |
|---|---|---|---|---|
| **0** | Kaggle CPU (+ small GPU for the detector) | per fold | caches (§4 steps 1–4, 6), labels, teacher β, detector + θ, VMD mode study | frozen detector, caches, mode-study JSON |
| **1** | GPU | Klados + physics | generator, GT losses only, judges off | checkpoint; reported as "no OSF in the generator" row |
| **2** | GPU | + OSF training participants | generator continues from Stage 1; teacher, rest hinge and both judges on | **main model** |

- **Selection score** (validation only, EMA weights): physics-validation SNR/40 − OSF-validation mean RF
  − 10 · max(0, rest change − 0.01). Global choices (encoder A vs B) on the mean over folds.
- 2 seeds for the main arm; 1 seed for arms and ablations.
- **Pre-registration:** `PREREG_V6.json` (θ rule, λ_adv, selection score, endpoints, H-VMD, targets) committed and
  its SHA-256 recorded before any test scoring.

**VMD mode study (Stage 0, the user's idea):** per class (rest / H / V / blink) × frontal channel × stream: energy vs calm,
centre-frequency shift, |corr| with band-passed EOG, Higuchi FD, F7-vs-F8 sign of mode 1. Plus the detector trained on raw
EEG vs fixed filterbank vs VMD streams (same model, fold-wise AUROC). Output JSON → figures drawn locally, each checked
against its JSON.

## 13. Evaluation

**Test material:** every OSF participant once (its fold's model); every Klados recording once (grouped folds); physics
mixtures of test Klados recordings.

| Aspect | Metric |
|---|---|
| eye left (OSF) | RF_H, RF_V, RF_blink with floors; frontal \|corr\| with EOG_eval (comparable to v4/v5 numbers) |
| neural preservation | rest change (frontal / whole / per band); probe retention; band-power error on GT data |
| eye information left | LDA eye decodability |
| SNR (GT data) | SNR whole / F / M / P, RRMSE time and spectral, CC, neural gain |
| structure | Higuchi FD (kmax 8): GT \|HFD(ŝ) − HFD(s)\|; OSF cleaned event windows vs the person's calm HFD, and HFD change on rest |
| diagnostics | gate AUROC / event-F1 / κ, θ per fold, vmdpy cap count, SF-Linear fallback flag, spike-band residual |

**Primary endpoints:** P1 = mean RF over H/V/blink; P2 = frontal rest change, one-sided non-inferiority against 1 %;
P3 = probe retention. Wilcoxon signed-rank per participant (n = 27); Holm over m = 7 (P1 and P3 each against asrpy-10,
gated VME-GMETV and the CNN-LSTM with the same OSF recipe, plus P2). Cliff's δ and bootstrap CIs.
**Targets:** P2 ≤ 1 %; RF_H, RF_V, RF_B each below v4's on the same participants (re-scored with this scorer where its
outputs exist; otherwise its \|corr\| .09/.34/.19 shown as reference only).

**Comparison rows:** raw · asrpy 5 / 10 / 20 · gated asrpy · SVMD-FCM · VME-GMETV · gated VME-GMETV · **SF-Gate** (ρ ≡ 1, no
generator) · Stage-1 model (no OSF in the generator) · v4 and v5.1 (reported, older VMD solver) · plain CNN-LSTM denoiser
(Klados + physics) · CNN-LSTM with the same OSF recipe (teacher + rest hinge) · open-weight models run unchanged
(EEGANet, EEGOAR-Net flagged: likely trained on OSF).

**Ablations (4, all folds):** fixed filterbank instead of VMD (H-VMD) · gate off (g ≡ 1) · GAN off (λ_adv = 0) · teacher off.
**Robustness (secondary, no training):** white and EMG-like noise, 1–3 dropped channels, amplitude ×0.5–×2, 50 Hz line.

## 14. Budget

| Runs | Count |
|---|---|
| detector, per fold | 5 (small) |
| main (Stage 1 → 2 in one job), 2 seeds | 10 |
| Swin-1D arm | 5 |
| ablations 4 × 5 folds | 20 |
| CNN-LSTM baselines 2 × 5 folds | 10 |
| **total** | **50 GPU runs ≈ 45 GPU-h** (v4: 10 runs in 4.4 h on T4×2) |

CPU jobs (caches, baselines, scoring) run on accounts A/B/C in parallel.

## 15. Risks

| Risk | Mitigation / what we report |
|---|---|
| VMD vs fixed filterbank gap is small with templates | H-VMD pre-registered and reported either way; VMD also used by the detector (mode-study figure) |
| Estimated HEOG weaker (R² 0.80) → constant ρ can't fix a wrong shape | per-mode ρ partly compensates; if RF_H stays above v4, add a per-sample correction for H only (one extra run set) |
| Detector misses events → leftover | SF-Gate and gate-off rows show it; event-F1 reported |
| Detector false alarms → rest damage | θ rule (≤ 0.5 % rest change), rest hinge, P2 |
| D_eog deletes brain shared with EOG | calm floor; probe retention measured every epoch |
| "VMD + gate" is not new (Shaikh et al. 2026) | novelty = multichannel regional cleaning, per-mode EOG templates, GAN with HEOG/VEOG and calm judges, real OSF validation; cite it |

## 16. What changed from ADR-004 (and why)

| ADR-004 | ADR-005 | Why |
|---|---|---|
| in-house solver `rolling_decompose` | **vmdpy** package; filters at vmdpy's centres | user: use proper packages |
| 3 gates (H, V, blink), dead-zone | **1 gate**, on/off with soft edges | simpler; literature uses a thresholded detector |
| a(t) per sample × b per window × atlas M × residual δ | **one ρ per channel, mode, direction and event** | fewer outputs, physical, cannot invent shapes |
| blink as a third direction B | V template, own per-event ρ | simpler; same effect |
| 3 judges (with D_dom) | **2 judges** (D_eog, D_calm) | D_dom unverified; add back only if v5.1's domain-only arm shows a clear gain |
| separate covariance-leftover loss | merged into D_eog | one piece instead of two |
| strict detector, strict row, template/mask pilot | Stage-1 row instead; templates fixed (user) | fewer runs |
| 8 ablations, ≈ 89 runs | 4 ablations, ≈ 50 runs | budget |

## 17. References for the method

- Dragomiretskiy & Zosso 2014, Variational Mode Decomposition, IEEE TSP — doi:10.1109/TSP.2013.2288675
- vmdpy (Carvalho et al., pip `vmdpy`), port of the original `VMD.m`
- Gratton, Coles & Donchin 1983 (EMCP; separate blink / movement factors) — doi:10.1016/0013-4694(83)90135-9
- Gasser, Sroka & Möcks 1985 (frequency-dependent EOG transfer) — doi:10.1016/0013-4694(85)91058-2
- Kenemans et al. 1991 (time vs frequency-domain regression) — doi:10.1111/j.1469-8986.1991.tb03397.x
- Nyanney et al. 2026, detection-guided artifact removal (selective beats global, 18/18) — alphaXiv 10.64898/2026.02.12.26346128
- Shaikh et al. 2026, VMD + noise-aware gate (closest prior work) — doi:10.1007/s11517-026-03717-7
- Shahbakhti et al. 2021, VME-DWT (correct only detected blink intervals) — doi:10.1109/TNSRE.2021.3054733
- Silpa & Hota 2024, OVME-REG — doi:10.1007/s11517-023-02976-y
- Lam 2026, BandRouteNet (per-band routing) — arXiv 2604.24428
- Kobler et al. 2020 (OSF dataset), Klados & Bamidis 2016 (Klados dataset), asrpy (ASR, Mullen/Kothe)
