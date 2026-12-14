# Super Frontal v3: VMD + Regional ASR teacher, GAN student

11 December 2026. Supersedes `experiments/vmd_mode_gan_20261211/SUPER_FRONTAL_GAN.md` (v2). Design only: nothing in this file has been trained yet. Numbers marked *measured* come from finished runs; the rest are hypotheses with pass/fail rules.

## 0. Decisions this design follows
- **The novelty is VMD + regional ASR.** VMD is not an optional input arm: every Super Frontal variant runs on VMD. One "no-VMD" ablation row stays in the paper only because reviewers will ask for it; it is not a deployable variant. Multivariate VMD is dropped as a separate arm.
- **Teacher–student.** VMD + regional ASR is the teacher. The Super Frontal GAN is the student. It learns how the teacher removes artifacts, learns from ground truth wherever ground truth exists, and learns what clean EEG looks like from a discriminator.
- **EEG only at inference.** EOG is used only to build training data and to score results. VMD and ASR are EEG-only, so they may run at inference.
- Scope stays a minimum solid Q3 paper: Klados + OSF, VMD-family baselines + ASR, Kaggle compute, MATLAB/EEGLAB export.

---

## 1. How SVMD-FCM and VME-GMETV actually remove artifacts

### 1.1 SVMD-FCM
Sravanthi & Sharma, *Biomed. Signal Process. Control* 115:109434 (2026), [doi:10.1016/j.bspc.2025.109434](https://doi.org/10.1016/j.bspc.2025.109434). The publisher page was blocked for us; this description combines the indexed abstract with our own adaptation in `src/eog_clean/paper_methods.py`.

1. **Successive VMD** (Nazari & Sakhaei 2020, [doi:10.1016/j.sigpro.2020.107610](https://doi.org/10.1016/j.sigpro.2020.107610)) pulls modes out one at a time until the signal is explained. So K is not fixed in advance.
2. Each mode is cut into short moving windows (ours: 1 s, 50% overlap). Each window gets simple features: mean absolute amplitude (MA), standard deviation (SD) and Higuchi fractal dimension (HFD). Our adaptation adds kurtosis.
3. **Fuzzy c-means** splits all (mode, window) pieces into two clusters. The cluster with the large, smooth, peaky pieces is called "blink".
4. Pieces in the blink cluster with high membership (ours: ≥ 0.8) in low-frequency modes (ours: centre ≤ 8 Hz) are **deleted**. The rest are summed back.

Why it works: K adapts to the signal, decisions are local in time, and it needs no labels.
Where it breaks for us:
- **Deletion destroys brain signal in the same band.** Our check (§5) shows that deleting the 0.5–4 Hz band removes **93% of the true delta activity** on Klados.
- It works on one channel at a time. It cannot use the strongest clue there is: the ocular field has a fixed frontal-to-posterior gradient, and a horizontal saccade flips sign between F7 and F8.
- The features are tuned to blinks. A lateral saccade is a low-amplitude step with low kurtosis and a small SD at FP1/FP2, so it lands in the "brain" cluster.
- The thresholds (membership 0.8, 8 Hz) are arbitrary, and the reported evaluation is blink-only (synthetic, BCI IV, SP300).

### 1.2 VME-GMETV
Noorbasha et al., *Biomed. Signal Process. Control* 88:105622 (2024), [doi:10.1016/j.bspc.2023.105622](https://doi.org/10.1016/j.bspc.2023.105622). The publisher page was blocked. The GMETV filter is described in full in the same group's open-access follow-up: Yedukondalu et al., *Sci. Rep.* 15:38671 (2025), [doi:10.1038/s41598-025-10276-8](https://doi.org/10.1038/s41598-025-10276-8), read through PubMed Central.

1. **Variational mode extraction** (Nazari & Sakhaei 2018, [doi:10.1109/JBHI.2017.2734074](https://doi.org/10.1109/JBHI.2017.2734074)) pulls out one narrow mode around a chosen centre frequency. Starting near 0 Hz with a large α gives the ocular band.
2. **The artifact is not the whole mode.** GMETV denoising estimates the artifact *inside* that mode as its piecewise-smooth part, solving:

   `â = argmin_z ½‖y_mode − z‖² + λ [ ‖Dz‖₁ − inf_v ( ‖Dv‖₁ + ½‖A(z − v)‖² ) ]`

   Here D is the first difference, so `‖Dz‖₁` is total variation (TV). It prefers flat pieces joined by sharp jumps, which is exactly what blinks (pulses) and saccades (steps) look like. The subtracted Moreau-envelope term is the "generalised" part (Selesnick et al. 2020, [doi:10.1007/s10851-019-00937-5](https://doi.org/10.1007/s10851-019-00937-5); Selesnick 2017, [doi:10.1109/TSP.2017.2711501](https://doi.org/10.1109/TSP.2017.2711501)). It makes the penalty non-convex while the whole problem stays convex (when `AᵀA ⪯ I/λ`). That removes plain TV's habit of shrinking jump heights, so blink peaks and saccade steps keep their full amplitude.
   - A = 0 gives plain TV.
   - A = √a·D gives a minimax-concave penalty.
   - A = √a·I gives the Moreau envelope.
3. Output = original − â. The oscillatory remainder of the mode (`y_mode − â`, which is brain delta/theta) **stays in the signal**.

Why it works: a shape prior separates artifact from brain signal *within the same frequency band*, so less brain activity is lost than with deletion. This is the most important idea we borrow.
Where it breaks for us:
- **Single channel.** It cannot tell a saccade step from a slow brain drift, because there is no spatial evidence.
- **No detection step.** TV runs on every sample, so slow brain fluctuations during clean periods are also "flattened out" as artifact.
- **Hand-tuned parameters.** The 2025 paper picked A = 40 and λ = 80 on one synthetic set, and λ depends on signal amplitude.
- Blink-only evaluation, and on real data only SAR/MAE are reported. Those two metrics reward over-cleaning.

### 1.3 Nearby work to cite and differentiate
| Work | What it does | How we differ |
|---|---|---|
| VME-EFD, Noorbasha & Kumar 2024, [doi:10.1088/2057-1976/ad9bb6](https://doi.org/10.1088/2057-1976/ad9bb6) | VME splits EEG/EOG; empirical Fourier decomposition drops the highest-energy, highest-skewness level | multichannel, regional, no deletion |
| FF-EWT + GMETV, Yedukondalu et al. 2025 (above) | fixed bands (0–4, 4–8, …); kurtosis, dispersion entropy and PSD thresholds; GMETV on the flagged bands | adaptive VMD bands; ASR detection; spatial evidence |
| VMD + noise-aware gate, Shaikh et al. 2026, *Med. Biol. Eng. Comput.*, [doi:10.1007/s11517-026-03717-7](https://doi.org/10.1007/s11517-026-03717-7) | single channel; one regressor learns mode weights, another learns a contamination-load gate; evaluated with ERP retention and P300 accuracy | **closest to our mode gating.** We are multichannel, use an ASR teacher and a GAN, and target lateral saccades. We adopt their idea of a contamination gate and of functional preservation tests |
| MEMD-ASR, Arpaia et al. 2023, *IEEE Sensors J.* 23, [doi:10.1109/JSEN.2023.3307444](https://doi.org/10.1109/JSEN.2023.3307444) | multivariate EMD, then ASR, for low-density EEG | **nearest decomposition + ASR precedent.** Ours uses VMD (narrow, non-recursive modes), a separate ASR per region and per low mode, GMETV refinement, and a learned student. Ocular, not general |
| ART, Chuang et al. 2025, *NeuroImage* 310, [doi:10.1016/j.neuroimage.2025.121123](https://doi.org/10.1016/j.neuroimage.2025.121123) | transformer trained on ICA-made noisy/clean pairs | a precedent for learning from a classical pipeline. Its ceiling is ICA; ours adds ground truth and a realism critic, so the student can beat its teacher |

### 1.4 What Super Frontal takes, and what it fixes
| Idea | From | In Super Frontal |
|---|---|---|
| Work in a decomposed domain where the artifact concentrates | both | VMD front end (K = 4); the ocular energy sits in mode 1 (≈ 1.3 Hz median centre on Klados) and leaks into mode 2 (blink edges) |
| Decide locally in time | SVMD-FCM | ASR's sliding 0.5 s windows decide *when* to act; nothing happens in clean stretches |
| Estimate the artifact inside the mode; don't delete the mode | VME-GMETV | GMETV refines what ASR proposes to remove; the brain residue goes back |
| Data-driven artifact/brain separation | SVMD-FCM (clustering) | ASR's statistical subspace test + a learned ocular topography + the student |
| **Spatial evidence** | neither (both single channel) | separate ASR subspaces for the frontal and non-frontal regions; a learned ocular-topography plausibility score |
| **Lateral saccades** | neither (blink-only) | mode-domain ASR (hypothesis H1); OSF-SemiSim training data with real saccades; OSF real evaluation per direction |
| Parameter robustness | neither | λ scaled by each recording's calibration noise; cutoffs and strengths chosen on validation folds; the student absorbs residual mismatch |

---

## 2. Architecture

```mermaid
flowchart LR
  X[EEG only, any montage + channel mask] --> V[VMD per channel: K=4, alpha=2000 -> u1..u4 + remainder]
  subgraph Teacher [Teacher: VMD-RASR, EEG only]
    V --> A1[Frontal region: own ASR on u1, u2; own calibration and cutoff]
    V --> A2[Non-frontal region: own ASR on u1, u2; own calibration and cutoff]
    A1 --> G[GMETV refinement of the removed part]
    A2 --> G
    G --> K[Teacher removal d1,d2 + confidence kappa]
  end
  V --> S[Student: Super Frontal GAN, mode-gated generator]
  K --> S
  S --> Y[Clean EEG = x - g * (sum (1-M_k) u_k + delta)]
  Y -. training .-> Dc[D_clean: real clean EEG bank]
  S -. training .-> Da[D_artifact: real ocular artifact bank]
```

### 2.1 Front end: VMD (always on)
- Per channel, K = 4, α = 2000, project solver `eog_clean/vmd.py`. The 5-fold Klados caches are **already built** on Kaggle (*measured*: about 1,500–1,630 s per fold; the 1,000-iteration cap was hit 439–726 times out of about 59k decompositions per fold).
- Output for each channel c: modes u_{c,1..4}, centre frequencies ω_{c,k} (sorted), and remainder r_c = x_c − Σ_k u_{c,k}.

### 2.2 Teacher: VMD-RASR (VMD + Regional ASR in the mode domain)
This is the classical half of the novelty. It is a full EEG-only method of its own and gets its own row in every table.

**T1. Regional mode-domain ASR.** The montage is split into two regions: frontal R_F (FP/AF/F rows; on Klados FP1, FP2, F3, F4, F7, F8, Fz) and non-frontal R_P (the rest). For each region R and each low mode k ∈ {1, 2}, stack mode k of that region's channels into a |R|×T matrix U_{R,k}. Fit and apply **a separate ASR** to each: four ASR models per recording (frontal-u₁, frontal-u₂, non-frontal-u₁, non-frontal-u₂), each with its own calibration and cutoff k_{R,k} (k_{R,2} > k_{R,1}). An optional strength s_R ∈ (0,1] scales each region's correction. Modes 3–4 and the remainder are never touched. Alpha and beta are protected by construction.
- **Calibration:** use the cleanest windows of the same recording, selected automatically by robust z-score of mode-1 RMS (EEGLAB `clean_windows` style; ≥ 15 s, ideally ≥ 30 s). If too little is clean, use a population prior (covariance of clean training EEG). No labels and no EOG are involved.
- **Library:** use **meegkit** for the teacher. It ports the EEGLAB `clean_rawdata` ASR, so EEGLAB's native `clean_asr` reproduces the teacher in MATLAB. This is the MATLAB parity argument.
- **Why it should catch lateral saccades** (H1). *Measured* on OSF, 30 sessions, broadband ASR on all channels (mne-denoise):
  - at cutoff 20, frontal |corr(EEG, HEOG)| on horizontal trials only drops from 0.352 to 0.346, while blinks drop from 0.975 to 0.158 with 0.5% rest change;
  - catching saccades needs cutoff 5 (0.352 → 0.220), but then rest-trial waveforms change by 32%: brain signal is lost.

  In broadband 0.5 s windows, a saccade's sustained, low-amplitude step is buried under alpha/beta variance. In mode 1 that variance is gone, so the same statistical test should flag the step at a mild cutoff while the high bands stay untouched.

**T2. Why regional, and why in the mode domain.**

   `ũ_{c,k} = u_{c,k} − s_R · (u_{c,k} − ASR_{R,k}(U_{R,k})_c)` for every channel c in region R.

- The two regions see very different artifact sizes. Frontal channels carry the full ocular field; non-frontal channels carry a weak propagated copy. One cutoff cannot suit both, so each region gets its own calibration statistics and cutoff.
- Regions never mix. A frontal blink cannot make ASR rewrite posterior channels, and posterior alpha never enters the frontal decision.
- This also repairs the old regional pipeline. Its non-frontal ASR ran on **broadband** EEG, where alpha dominates the variance and the weak propagated artifact is invisible. It either did nothing or removed brain signal (*measured*: −0.63 dB non-frontal SNR on the Klados test split). In mode 1 the alpha is gone, so the non-frontal ASR has something to see. Its old frontal branch was an EOG regression; that is now replaced by the frontal ASR.

**T3. GMETV refinement.** d_c = u_{c,1} − ũ_{c,1} is what ASR proposes to remove. Compute â_c = GMETV(d_c; λ = λ₀·σ_c, γ = 0.8), where σ_c is the robust noise level of channel c in its calibration windows (amplitude-invariant). Final teacher mode: u*_{c,1} = u_{c,1} − â_c. Mode 2 is treated the same way with a smaller λ₀. The oscillatory part of ASR's proposal, d − â, is returned to the signal. That is brain activity ASR's projection took along with the artifact.

**T4. Teacher confidence κ_{c,t} ∈ [0,1]**, the product of three scores:
- (a) **Activity:** ASR acted here (smoothed |d| above the calibration noise).
- (b) **Ocular plausibility:** cos² between the spatial pattern of the removed part in each 0.5 s window and a learned 3-D ocular subspace (top singular vectors of true artifact topographies in the *training* data: Klados + OSF-SemiSim). This is a fixed vector at inference, so it stays EEG-only.
- (c) **Shape plausibility:** ‖â‖²/‖d‖², the fraction of ASR's proposal that is pulse- or step-shaped.

Removals with a non-ocular topography or shape (brain signal, muscle) get low κ, and the student does not copy them.

Teacher output: T(x) = u*₁ + u*₂ + u₃ + u₄ + r. Teacher artifact estimate: A_T = x − T(x).

### 2.3 Student: Super Frontal GAN
**Input per channel and sample:** [u₁, u₂, u₃, u₄, r] + teacher removals [d₁*, d₂*] + κ + channel mask (9 streams), with FiLM conditioning on the centre frequencies ω_{c,k}.

**Backbone** (reused from v2):
- shared per-mode encoder with parallel 3/7/15 kernels;
- spatial mixing across channels that respects the mask;
- bottleneck at T/4 with cross-mode fusion and windowed self-attention (64 steps ≈ 1.3 s);
- dilated context.

**Heads:**
- soft masks M_{c,k,t} ∈ [0,1] for the 5 streams, initialised at "keep";
- a small correction δ;
- a **contamination gate** g_t ∈ [0,1] (idea from Shaikh et al. 2026).

**Output:** ŷ = x − g ⊙ Â, with Â = Σ_k (1 − M_k) ⊙ u_k + δ. When g → 0 the output equals the input exactly, so a clean stretch loses no brain signal. The gate is a soft scale, not a bypass. Every sample is scored, and we report the gate's false-positive and false-negative rates (the survey's warning about gated-MDS's "zero-error credit").

**Teacher dropout:** with p = 0.3, the teacher streams are zeroed during training. The same network then runs with ASR ("full mode") or without it ("lite mode": if ASR calibration fails, or for a lighter deployment).

### 2.4 Discriminators (the generative part)
- **D_clean:** multi-scale waveform + log-STFT patch discriminator, spectral norm, hinge loss, **unconditional**. Real examples come from a bank of clean EEG (Klados clean, OSF-SemiSim bases). Because it needs no pairs, it can also judge outputs on *real unlabelled* OSF data. That is how the student learns where the teacher's output looks unnatural.
- **D_artifact:** judges the removed part Â against a bank of true ocular artifacts (B·EOG from Klados and OSF-SemiSim). If the student removes brain signal, the removed part stops looking ocular and D_artifact penalises it. This lowers neural loss directly.

### 2.5 Supervision hierarchy (what the student learns from)
| Batch type | Data | Losses |
|---|---|---|
| **Ground truth** | Klados (5-fold train part), OSF-SemiSim train subjects, synthetic re-mixes with topography jitter | L1 + multi-resolution STFT to the true clean EEG; band-normalised waveform loss (each band 0.5–4/4–8/8–13/13–30/30–40 Hz weighted by its own energy, so low-energy alpha/beta count); target-relative EOG decorrelation; gate BCE on true contamination |
| **Teacher** (no ground truth) | OSF real, train subjects | distillation on the low modes only, weighted by κ: `Σ κ·|Â_{1,2} − A_{T,1,2}|`; identity on modes 3–4 and remainder (keep what is neural-dominated); rest-referenced EOG decorrelation (penalise \|corr(ŷ, EOG)\| only above the level seen in the same subject's rest trials; EOG used in training only) |
| **All batches** | — | λ·(hinge D_clean + hinge D_artifact) + 2λ·feature matching, λ ∈ {0.001, 0.003, 0.01} chosen on validation; clean-input identity (feed true clean EEG, demand an unchanged output, band-normalised); mean-teacher consistency against an EMA copy of the student under amplitude scaling ×0.5–2 and 1–3 dropped electrodes |

Two survey facts are built in:
- The reconstruction terms dominate, and the adversarial weight stays small.
- No reported number ever compares the student against its own teacher's output as if it were truth. Every claim is checked against ground truth (Klados, OSF-SemiSim), or against EOG-based scores on OSF real.

**Schedule:** the first 30% of steps are supervised only (GT + teacher). Then the discriminators and consistency loss switch on. EMA decay 0.999.

**Why the student can beat the teacher:**
1. Ground truth corrects the teacher wherever it exists.
2. Distillation is masked by κ, so the teacher's mistakes (low κ) are not copied.
3. D_clean and D_artifact add a realism prior the teacher does not have.
4. The student sees context the teacher does not: all modes, all channels, 7.7 s windows.

H4 tests this directly.

### 2.6 Robustness training ("works in any situation")
- **Scale and montage are free.** VMD is linear in signal amplitude, and per-channel VMD commutes with dropping a channel. So amplitude scaling and electrode dropout need no new VMD runs.
- **Topography library.** Klados uses one identical mixing matrix for all 53 recordings (*measured*: coefficient SD about 1e-9). OSF-SemiSim adds about 18 real subject-specific propagation patterns. Synthetic re-mixes add jitter on top.
- **No calibration?** Lite mode. **Wrong calibration?** κ drops and the student relies on itself.
- **Safety fallback:** if the output amplifies the input more than 3× or is non-finite, return the teacher output.

### 2.7 Inference and MATLAB/EEGLAB
- **Full:** VMD → VMD-RASR teacher (self-calibrated) → student. **Lite:** VMD → student.
- **EEGLAB plug-in** `pop_superfrontal(EEG)`:
  - exact MATLAB port of `eog_clean/vmd.py` (not MATLAB's built-in `vmd()`, whose stopping rule and initialisation differ);
  - EEGLAB `clean_asr` (via meegkit parity);
  - a short MATLAB GMETV (Condat TV + GME iterations);
  - the student as ONNX through `importNetworkFromONNX`.
- **Parity test:** max absolute difference and SNR between the Python and MATLAB outputs on the test windows. Streaming via LSL stays later work.

---

## 3. Data
| Set | Ground truth | Role |
|---|---|---|
| Klados semi-simulated, 53 recordings, 19 ch, 200 Hz ([doi:10.1016/j.dib.2016.06.032](https://doi.org/10.1016/j.dib.2016.06.032)) | yes | 5-fold recording-level CV (seed 2026), primary GT benchmark |
| **OSF-SemiSim (new)** built from Kobler OSF ([doi:10.17605/OSF.IO/2QGRD](https://doi.org/10.17605/OSF.IO/2QGRD)) | yes | **Clean base:** a subject's fixation rest trials, residual ocular removed by EOG regression (offline data generation only). **Artifact:** that subject's EOG from eye-movement trials × that subject's regression topography. Mapped to the 19-ch 10–20 subset; FP1/FP2 absent and masked. Gives real lateral saccades and many topographies |
| OSF real (Kobler), 30 readable sessions (2 lack their FDT file), 58 EEG ch | no | Teacher-supervised training (train subjects); real evaluation (test subjects): residual EOG correlation per direction, rest preservation, decodability |

**OSF split by participant, fixed (seed 2026):** participant IDs repeat across studies (p02 and p03 appear in more than one study), so the unit is the participant, not the session: 27 participants → 17 train / 3 validation / 7 test. The split is written by E2 to `split.json`. OSF-SemiSim inherits the split. Klados and OSF results are reported separately.

---

## 4. Why it should be superior: claims and pass/fail rules
| # | Claim | Test | Pass if |
|---|---|---|---|
| H1 | Mode-domain ASR removes lateral saccades that broadband ASR misses, at equal rest preservation | OSF test subjects; frontal \|corr(·,HEOG)\| on left/right trials at matched rest-change (≤ 5%) | lower HEOG correlation than broadband ASR at every matched rest-change level (Wilcoxon over subjects, Holm) |
| H2 | GMETV refinement cuts neural loss without giving back artifact | Klados 5-fold; teacher with vs without T3 | NL_δ lower, SIR not worse by > 1 dB |
| H3 | VMD-RASR beats SVMD-FCM and VME-GMETV (EEG-only adaptations) and VMD low-mode deletion | Klados + OSF-SemiSim + OSF real | higher SDR on GT sets; lower HEOG/VEOG residual on OSF real at ≤ equal rest change |
| H4 | **Student beats its teacher** | same | higher SDR **and** lower NL% than VMD-RASR on both GT sets (per-recording / per-subject Wilcoxon) |
| H5 | Robust | stress tests: unseen topographies (Klados → OSF-SemiSim and back), amplitude ×0.25–4, 1–4 missing channels, lite mode | SDR drop ≤ 3 dB from nominal; never below the teacher |
| H6 | VMD is necessary | same student, matched-filterbank front end | VMD better on primary endpoints (pre-registered rules in `COMPARISON_PLAN.md`) |
| H7 | The GAN and D_artifact help | λ = 0; no D_artifact | lower NL% and/or better RRMSE-f with them |

A claim that fails is reported as failed. H1 is the riskiest, because saccades might still be too weak in mode 1. If it fails, the student's GT and OSF-SemiSim supervision still covers saccades, and the paper says ASR, even in the mode domain, is not enough on its own.

---

## 5. Neural loss: measuring it, and why it was high

### 5.1 How it is measured (`metrics.py`)
On ground-truth data, each output channel is split BSS-Eval style (Vincent et al. 2006, [doi:10.1109/TSA.2005.858005](https://doi.org/10.1109/TSA.2005.858005)):

`ŷ = g·y + e_interf + e_artif`
- **g = ⟨ŷ, y⟩/‖y‖²:** how much of the true brain signal survives. **Neural loss NL% = 100·(1 − g).** Computed broadband *and per band* (δ θ α β γ), so we can say "keeps 99% of alpha, loses 8% of delta".
- **e_interf:** what lagged EOG (±25 ms) explains beyond the clean part, i.e. the residual artifact → **SIR**.
- **e_artif:** everything else, i.e. distortion the method added → **SAR**. SDR combines both.

EOG is used only for this scoring. Three more preservation tests:
- **clean-input change:** feed true clean EEG and measure the change, overall and per band;
- **probe retention:** add a known small alpha burst, theta burst or ERP-like wave to the input; the output change should equal the probe (gain ≈ 1);
- **spatial covariance distance:** Riemannian distance on clean input.

On OSF real: rest-trial waveform and band-power change, plus α/β power change on non-frontal channels during eye trials. Ocular energy is low-frequency, so any α/β change there is neural loss.

Fractal dimension and entropy (used in the old report) describe waveform structure. They cannot say how much brain signal was lost, so they move to the supplement.

### 5.2 Check on real data (*measured*, `neural_loss_check.py`, Klados test split, 8 recordings)
| Method (EEG-only at inference unless marked) | SNR all (dB) | SIR | SAR | NL% | NL δ | NL θ | NL α | NL β | Clean-input change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 2.83 | 2.8 | 148.8 | 0.6 | 0.4 | 0.5 | 0.0 | 0.0 | 0% |
| Delete < 4 Hz, all channels (≈ mode deletion) | 5.72 | 15.0 | 5.7 | 26.2 | **93.0** | 7.1 | 0.0 | 0.0 | 48.7% |
| Delete < 4 Hz, frontal only | 7.73 | 12.8 | 10.1 | 12.6 | 44.7 | 3.6 | 0.0 | 0.0 | 33.4% |
| SSP of a train-learned ocular topography | 4.60 | 19.9 | 7.5 | **34.6** | 39.3 | 40.4 | 34.2 | 30.7 | 58.8% |
| Supervised static 19×19 spatial filter | 10.43 | 15.2 | 13.2 | 4.7 | 11.5 | 4.0 | 1.1 | 3.4 | 26.2% |
| [needs EOG] train-pooled EOG regression | 38.45 | 38.5 | 147.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0% |

What it shows:
- **Deletion** (what SVMD-FCM and VMD low-mode deletion do) removes the artifact but also nearly all brain delta (93%).
- **Spatial projection** (SSP, and the old EEG-only branches in effect) removes about a third of the brain signal in *every* band, because the ocular topography overlaps brain topographies.
- Even a supervised linear filter changes clean input by 26%.
- The EOG-regression row is perfect only because Klados used one mixing matrix for everyone (circular). It is a reference, not a competitor.
- On the synthetic self-test, the decomposition behaves as intended:
  - "70% of brain signal kept" → NL = 30.0% with SIR → ∞;
  - deleting < 4 Hz → NL δ = 99%, NL α = 0%;
  - artifact left in → low SIR with NL ≈ 0.

Earlier project numbers tell the same story: the EOG-assisted Super Frontal changed clean input by up to 38% (49% worst channel), the BiGRUs by 33–55%, and the review U-Net by 15.6%.

### 5.3 Why v3 loses less brain signal (each fix is measurable)
| Mechanism of loss | Fix in v3 | Measured by |
|---|---|---|
| Whole-band deletion | GMETV keeps the oscillatory residue; masks are soft and start at "keep" | NL δ, NL θ |
| Global spatial projection | ASR acts only in flagged windows and only inside each region; separate non-frontal cutoff | NL% in clean stretches, clean-input change |
| Touching alpha/beta at all | teacher never touches modes 3–4; identity loss on those modes for real data | NL α, NL β, probe gain (alpha probes) |
| Copying teacher mistakes | κ-weighted distillation; ground truth wins when present | H4: student NL% < teacher NL% |
| Removing brain signal that "looks" like artifact | D_artifact: what is removed must look ocular | NL%, ablation H7 |
| Changing clean EEG | contamination gate + clean-input identity loss | clean-input change, gate false-positive rate |

---

## 6. Metric suite (all in `metrics.py`)
- **A. Reconstruction (GT):** pooled SNR and ΔSNR (frontal / non-frontal / whole head), RRMSE-t, RRMSE-f, CC, MAE.
- **B. Decomposition (GT):** SDR, SIR, SAR, neural retention g and NL% broadband and per band; residual \|corr\| with HEOG/VEOG (target-relative).
- **C. Preservation:** clean-input change (overall and per band), probe gain and NRMSE (alpha, theta and ERP-like probes at 2/5/10% RMS), covariance distance.
- **D. Spectral:** band-power error (dB) per band, log-spectral distance, magnitude-squared coherence per band.
- **E. OSF real:**
  - frontal and non-frontal \|corr\| with HEOG on left and right trials separately, with VEOG on up/down and blink trials;
  - eye-epoch δ-power change;
  - rest-trial waveform and α/β change;
  - **eye-movement decodability** (6-class LDA on cleaned EEG; lower is better, chance 16.7%);
  - instability counts.
- **F. Interpretability:** AUROC of the gate/masks against OSF event labels; removed topography vs the ocular template; saccade-locked averages.
- **G. Deployment:** parameters, latency per 1 s on CPU, VMD cost, Python-vs-MATLAB parity.
- **H. Statistics:** per-recording (Klados) or per-subject (OSF) paired Wilcoxon with Holm correction, bootstrap 95% CI, Cliff's δ; Friedman test + critical-difference diagram across methods.
- **Primary endpoints, fixed now:**
  1. Klados whole-head SDR;
  2. OSF real frontal HEOG \|corr\| on left/right trials;
  3. Klados NL% in the α band and the δ band.

  Everything else is secondary.

---

## 7. Experiments and compute (all on Kaggle)
| # | Job | Machine | Status |
|---|---|---|---|
| E0 | VMD caches, Klados 5 folds | CPU A | **done** |
| E1 | Broadband ASR on OSF (30 sessions, 2 libraries) | CPU A | **done** |
| E2 | VMD of OSF trials (30 sessions) + OSF-SemiSim build | CPU A | **done** (1,411 trials, 1,359 SemiSim windows) |
| E3 | Teacher development: broadband ASR vs regional mode-domain ASR (u₁, u₁+u₂) vs + GMETV (and one whole-head mode-domain ASR as a control), on Klados folds and OSF; choose the four cutoffs, s_F, s_P and λ₀ on validation; cache teacher outputs and κ | CPU | to build (H1, H2) |
| E4 | VMD-family baselines on all three sets: VMD low-mode deletion, SVMD-FCM, VME-GMETV (`paper_methods.py`), broadband ASR | CPU | to build (H3) |
| E5 | Student training, GPU account A (T4×2 DataParallel) | GPU | after E2–E3 |
| E6 | Scoring with the full metric suite, stress tests, statistics | CPU | after E5 (H4–H7) |
| E7 | Interpretability figures | CPU | after E5 |
| E8 | MATLAB/EEGLAB export + parity | local MATLAB if available | after E5 |

**Student arms, in priority order** (5 Klados folds each; about 20–25 min per run on T4×2):
1. Super Frontal (full)
2. No GT: teacher-only distillation (the classic pseudo-label student). Shows why GT matters
3. No GAN (λ = 0)
4. Matched filterbank instead of VMD (the single no-VMD ablation)
5. Lite (no teacher streams at train or test)
6. No D_artifact

That is 30 runs, about 11–13 GPU-hours. Arms 1–4 come first (about 8 GPU-hours) if quota is short. Teacher-level ablations (broadband vs mode-domain ASR, regional vs one ASR over the whole head, with/without GMETV) run on CPU in E3.

---

## 8. Risks
| Risk | Mitigation |
|---|---|
| The student inherits teacher bias | GT anchor, κ masks, evaluation only against GT or EOG-based scores; arm 2 measures the effect |
| H1 fails (saccades still missed) | the student's GT/OSF-SemiSim training covers saccades; report H1 honestly |
| OSF-SemiSim clean base carries regression bias | Klados is the independent GT check; state the limitation |
| Klados's identical mixing matrix | OSF-SemiSim topographies; cross-set tests (H5) |
| ASR calibration too short (Klados records are 27 s) | clean-window selection over the whole record (offline) + population prior; lite mode |
| GPU quota | priority order above; teacher work is CPU-only |
