# Super Frontal v4 — replan: regional hybrid (VMD at the front, ASR at the back), with the EOG correlation used properly

13 December 2026. Replaces the plan in `../super_frontal_v3/SUPER_FRONTAL_V3.md`. Nothing has been built yet; this file is the plan. Numbers marked **[measured]** come from runs already done; everything else is a design decision or a hypothesis with a pass/fail rule.

> **13 Dec 2026, later: decisions recorded in `ADR-001_v4_architecture.md`.** Changes to this plan, all inside the same three jobs:
> - **Klados folds are regrouped by subject pair.** 14 of 17 confident subject pairs were split across train/test, so the Klados caches are rebuilt in the prep job.
> - **Klados HEOG weights are left/right symmetric** (F7 = F8 = +0.22), unlike real OSF, where the signs are opposite in 8/8 sessions. So:
>   - OSF-SemiSim and OSF real carry the lateral claims;
>   - Klados is the comparability benchmark;
>   - Klados training windows get a lateralised re-mix.
> - **Klados channel order verified.**
> - **AutoVMD grid gains K 10 and 12**, and the selection rule is coded into the kernel.
> - **New scoring metric:** saccade-onset spike residual (20–40 Hz).

---

## 0. The decisions this plan follows (from you)
1. **Build on Codex's regional work**, keep what was good, fix what was not proper.
2. **Regional hybrid:** VMD on the frontal electrodes (where eye movements dominate), ASR on the back of the head. Prove it is better than doing one method everywhere.
3. **Use the HEOG/VEOG correlation** — but in a proper way, and also use it to show that the artifact is truly removed.
4. **AutoVMD** (choosing K and α) stays; finish it properly, on Kaggle CPU.
5. EEG only at inference (unchanged). Kaggle only. Cache everything. Fewer tasks.

---

## 1. What Codex actually built (read from the code and reports)

**The frontal model (`src/eog_clean/regional_teacher_v2/model.py`).**
- VMD (K = 3, α = 2000) on the 7 frontal channels.
- For every mode it computes 11 features: correlation with HEOG and VEOG, the regression coefficient on HEOG and VEOG, relative energy, centre frequency and 5 band-energy fractions. A small network pools these into **two gains per channel**.
- The correction is `gain × β × measured EOG`, where β is the regression of the **raw channel** (not the modes) on HEOG/VEOG, plus an on/off gate based on the strongest EEG–EOG correlation in the window.
- So the modes only *advise* how much of a broadband EOG regression to subtract. The subtraction itself is not done per mode.

**What was good.**
- On Klados it brought the frontal channels from −0.8 to **17.6 dB** (test) **[measured, journal]**.
- Frontal Higuchi fractal dimension and entropies came very close to the clean EEG: Higuchi deviation from clean fell from 0.024 to **0.0007** **[measured, Fractal_Entropy report]**. This is the "lateral-eye damage removed" trend you noticed.
- The idea itself — *look at how strongly each VMD mode follows HEOG/VEOG* — is physically right: it is how you know which part of the signal is the eye.

**What was not proper (and why it matters for a paper).**
1. **It needs measured EOG at run time.** Every correction is a multiple of the EOG channel. Without EOG it cannot run.
2. **On Klados it is circular.** Klados was built as clean + one fixed mixing of HEOG/VEOG (identical for all 53 recordings). Any method that regresses on EOG solves it by construction — a plain EOG regression fitted on training files gets **38.4 dB** **[measured]**, so 17.6 dB is actually *below* what the EOG alone gives.
3. **VMD was not doing the work.** The correction is broadband; Codex's own archived ablation without modes scored slightly higher (39.63 vs 39.16 dB).
4. **Its EEG-only replacements failed** (8.6 dB frontal): the network estimated EOG from the EEG and then regressed the same EEG on that estimate — the brain signal inside the estimate gets removed too (clean-input change 33–55%).
5. **The 0.95 mode-correlation threshold** flagged only 11% of labelled eye windows on OSF — far too conservative to be a detector.
6. **On real OSF it removed little:** frontal |corr| with HEOG 0.40 → 0.34 and 0.66 → 0.58 for the two participants tested.
7. **Non-frontal ASR made the back worse:** 13.16 → 12.53 dB **[measured]**.
8. **AutoVMD never finished:** the grid kernels stopped with errors (`execution_complete: false`); K = 3 was a fixed choice, not a selected optimum.

**Conclusion:** Codex's *direction* is right (regional; VMD at the front; judge modes by their EOG correlation). The *mechanism* must change: EOG must teach the method during training, not be an input at run time; the correction must happen inside the modes; and the back needs a method that actually helps.

---

## 2. What our data says (checked today, seconds of local compute; scripts in `checks/`)

**A. The eye artifact lives in VMD mode 1 — the cleanest possible argument for VMD at the front.**

Share of each VMD mode explained by (lagged) HEOG/VEOG, median R² **[measured]**:

| | mode 1 (~1–2 Hz) | mode 2 (~9 Hz) | mode 3 | mode 4 | remainder |
|---|---:|---:|---:|---:|---:|
| Klados, frontal | **0.76** | 0.02 | 0.01 | 0.01 | 0.05 |
| Klados, non-frontal | **0.29** | 0.01 | 0.00 | 0.01 | 0.03 |
| OSF real, horizontal saccades, frontal | **0.33** | 0.04 | 0.04 | 0.03 | 0.04 |
| OSF real, vertical, frontal | **0.46** | 0.17 | 0.12 | 0.05 | 0.08 |
| OSF real, blinks, frontal | **0.71** | **0.44** | **0.36** | 0.16 | 0.16 |
| OSF real, **rest** (no eye task), frontal* | 0.42 | 0.25 | 0.19 | 0.09 | 0.12 |

Small sample (Klados: 8 test recordings; OSF: 4 sessions × 4 trials per condition). *Rest rows regress on both HEOG and VEOG (eye rows on one channel), which inflates R² somewhat; the full prep job recomputes this properly on all participants.

What it means:
- On Klados the artifact is almost only in mode 1; alpha/beta modes carry none of it → correct mode 1, leave the rest alone, and alpha/beta are safe by construction.
- On real data, **lateral saccades sit in mode 1**; **blinks spread into modes 2–3** (they are sharper). So "mode 1 only" is not enough for blinks — the correction must be allowed per mode, guided by how much each mode follows the EOG.
- **Even at rest, frontal mode 1 correlates with EOG (R² 0.42).** The EOG channels also record frontal brain activity and tiny eye movements. Any method that removes *all* EOG-correlated signal also removes brain delta. This is exactly why plain EOG regression changed OSF rest EEG by 22% **[measured, E1]**. The correlation must be judged **relative to the rest level**, not against zero — this is the precise fix to "how Codex took the EOG correlation".

**B. A per-mode linear EOG regression is mathematically the same as a broadband one.** Regressing each mode on the same EOG and summing gives exactly the broadband regression (projection is linear) — we got identical numbers (11.38 dB frontal both ways) **[measured]**. So "use VMD with EOG correlation" only adds something if each mode gets its **own** decision (its own coefficient, its own on/off, its own time gating). That is what v4 does.

**C. ASR at the back never helps on Klados.** Non-frontal SNR: raw 13.73 dB; with any back ASR 9.8–13.2 dB (cutoffs 3–30, broadband or in modes) **[measured, E3 grid]**. Reasons: Klados contains only ocular artifacts; at the back they are small (mode-1 R² 0.29) and mixed with brain signal, so ASR cannot separate them. ASR's real job at the back is **non-ocular bursts** (muscle, movement, electrode pops), which Klados does not contain but real recordings do.

**D. The learned student works.** Before the crash, the v3 student reached **15.4 dB** whole-head on Klados validation and 11.3 dB on OSF-SemiSim validation, against the ASR teacher's 7.8 / 4.7 dB (test) **[measured]**.

---

## 3. What the literature adds (full report: `docs/survey/REGIONAL_OCULAR_LITERATURE.md`)
1. **EOG as a teacher, not an input** is an established, accepted pattern: SGEYESUB (Kobler et al., NeuroImage 2020 — the same group and the same OSF dataset we use) calibrates with EOG for ~5 min and then corrects EEG only; EEGOAR-Net distils that into an EEG-only network.
2. **Never regress EEG on a reference made from the same EEG** (Wallstrom/Kass 2004; ARMBR 2025 uses an Fp1/Fp2 reference only for blinks) — the brain signal inside the reference gets subtracted. This is why Codex's estimated-EOG branch failed.
3. **One regression coefficient per channel over- or under-corrects** because blinks, saccades and the saccadic spike are different sources with different topographies (Plöchl et al. 2012; Lins et al. 1993). → coefficients **per mode** (i.e. per frequency band = per source type) are the principled improvement, and they make VMD necessary rather than decorative.
4. **The saccadic spike potential** (~22 ms biphasic, 20–90 Hz, at saccade onset; Keren et al. 2010) is not in mode 1. With our 0.5–40 Hz band only its lower part survives (mode 4 / remainder); the method must be allowed to act there briefly at saccade onsets.
5. **Propagation falls from frontal to posterior, more for saccades than blinks** (Gratton 1983; Lins 1993) — supports the regional split; no paper reports a frontal-VMD + posterior-ASR hybrid, and none quantifies ASR's failure on saccades → both are open, publishable points.
6. No published method selects VMD K/α for ocular removal by an EOG criterion; a recent single-channel study suggests large K (11–13) — our multichannel, mode-gated setting differs, so we select by our own pre-registered criterion (§4.4).

---

## 4. The v4 method — "Super Frontal" regional hybrid

```mermaid
flowchart LR
  X[EEG only] --> R{Region}
  R -->|frontal 7 ch| V[AutoVMD-chosen VMD per channel]
  V --> S[Front corrector: removes the ocular part of each mode]
  R -->|non-frontal 12 ch| B[Back: light ocular correction in mode 1 + conservative ASR for bursts]
  S --> Y[Clean EEG]
  B --> Y
  T[EOG mode teacher - training only] -.teaches.-> S
  T -.teaches.-> B
  GT[Ground truth where it exists] -.teaches.-> S
```

### 4.1 Front: VMD + an EEG-only "mode corrector" taught by the EOG
For each frontal channel and each VMD mode, the corrector outputs how much of that mode is eye at each moment (a soft mask between 0 and 1) and removes exactly that part. It sees the VMD modes of **all** 19 channels (posterior channels tell it what brain activity looks like at that moment), but changes only the frontal ones.

It learns from two teachers, both used **only in training**:
1. **Ground truth** (Klados, OSF-SemiSim): the true clean EEG.
2. **The EOG mode teacher** (real OSF training participants) — Codex's idea, made proper:
   - per participant, per frontal channel, **per VMD mode**: fit the mode on lagged HEOG and VEOG (and, for the high modes, the EOG's rate of change, which marks saccade onsets and the spike potential). Fit once per participant on their eye-movement trials, not per window (per-window fits soak up brain signal);
   - a mode is corrected only where its EOG-explained share is **clearly above that participant's rest-trial level** (the rest R² from §2A) — the proper version of Codex's 0.95 threshold;
   - the correction is applied only during **EOG-detected eye events** (velocity/amplitude of HEOG/VEOG above the rest distribution) — the proper version of Codex's gate;
   - output: "the eye part of mode k of channel c" → the corrector's training target on real recordings.

At inference: EEG → VMD → corrector → clean. No EOG, no ASR in the front.

The corrector is the v3 student network (mode-gated generator, multi-scale, windowed attention), kept as is, with three changes: (a) the EOG mode teacher replaces the ASR teacher; (b) outputs are split into a front head and a back head (§4.2); (c) the gate is supervised by EOG-detected events on real data. The GAN discriminators stay with a small weight (they are one ablation).

### 4.2 Back: ASR, used for what it is good at, plus a light ocular correction
- **ASR (conservative):** cutoff chosen on validation so that clean EEG changes by ≤ 2%. Its job is non-ocular bursts. On Klados it should then be neutral; on real OSF it removes the occasional burst.
- **Light ocular correction in mode 1 only:** the same network's back head removes the propagated eye signal from mode 1 of the back channels, taught by the same EOG mode teacher / ground truth. Data §2C says ASR alone cannot reach this part (the U-Net got the back from 13.2 to 23.5 dB; ASR only lowers it).
- If you want the back to be **ASR only**, that is one switch — and it is one of the comparisons, so the paper shows the cost either way.

### 4.3 What leaves the method
- **ASR inside the frontal modes** (the v3 teacher): removed from the method. Its results stay in the paper as a comparison (it lost 23% of brain delta on Klados).
- The ASR-teacher streams and the "lite" / "no artifact discriminator" variants are dropped.

### 4.4 AutoVMD, finished properly (Kaggle CPU, cached)
Grid K ∈ {3, 4, 5, 6, 8} × α ∈ {500, 1000, 2000, 4000} on frontal channels of Klados training recordings and OSF training participants. Score each setting with EOG (design time only):
- **ocular concentration:** EOG-explained energy in the best mode ÷ EOG-explained energy over all modes (high = the eye sits in one place);
- **brain cleanliness:** mean rest-level-corrected EOG R² of the other modes (low = alpha/beta modes are eye-free);
- **reconstruction residual** and **iteration-cap hits** (low = stable).

Pre-registered rule: keep K = 4, α = 2000 (all our caches) unless another setting improves concentration by ≥ 0.05 **and** is not worse on the other two; if so, rebuild the caches (CPU, ~3 h on Kaggle, cached).

---

## 5. How we prove it (each claim has a test)
| # | Claim | Test | Pass if |
|---|---|---|---|
| R1 | **Regional beats one-method-everywhere** | same trained model applied regionally vs whole-head; ASR everywhere; corrector everywhere | regional best on whole-head SDR **and** non-frontal neural loss |
| R2 | **Frontal correction removes most of the damage** | front-only vs full | ≥ 80% of the whole-head SNR gain comes from the front |
| R3 | **VMD is needed** | same corrector on a matched filterbank | VMD better on frontal SDR and per-mode EOG correlation |
| R4 | **The EOG teacher helps on real data** | corrector with vs without the EOG teacher (ground truth only) | lower frontal HEOG/VEOG correlation on OSF test at equal rest change |
| R5 | **The GAN helps** | adversarial weight 0 | better spectral fidelity / lower neural loss |
| R6 | **EEG-only gets close to EOG-assisted** | Codex's measured-EOG model as an upper reference | report the gap honestly |

**"Is the artifact truly removed?"** — the HEOG/VEOG correlation check you asked for, reported for every method:
- per **region** (frontal / non-frontal) and per **mode** (1–4, remainder): |corr| with HEOG on left/right saccade trials, with VEOG on vertical and blink trials, **before → after**, and the same at **rest** as the floor (a perfect method brings eye trials down to the rest level, not to zero);
- on Klados the same with the true EOG, plus SIR from the error decomposition.

**Brain signal kept:** neural loss per band (δ θ α β γ), clean-input change, small-signal probes, OSF rest-trial change, and Codex's complexity measures (Higuchi FD, spectral/permutation/sample entropy: distance to clean on Klados, change on OSF) as supporting evidence.

---

## 6. What is left to do (reduced) and what it costs
| # | Job | Where | Reuses | Status |
|---|---|---|---|---|
| 1 | **Prep job** (one CPU kernel): AutoVMD grid; EOG mode teacher targets for OSF train participants; per-mode/per-region EOG-correlation tables for raw; conservative back-ASR outputs | Kaggle CPU, A | OSF prep, Klados caches | to build |
| 2 | **Corrector training**: 4 variants (full, no EOG teacher, no GAN, filterbank) × 5 folds | Kaggle GPU, A | v3 student code (fixed) | to build |
| 3 | **Scoring**: all comparisons incl. regional vs whole-head, ASR everywhere, SVMD-FCM / VME-GMETV on the front, Codex's model as reference; statistics; figures | Kaggle CPU | metrics.py, existing grids | to build |
| 4 | Writing: fill the journal | local | draft exists | after 3 |

GPU: with mixed precision, discriminator updates every other step and 3,000 steps, I expect ~1–1.5 h per run → ~20–30 GPU hours for 20 runs (about one week of Kaggle quota). Two variants (no GAN, filterbank) can drop to 3 folds if quota is short.

**Caching rules (all jobs):**
- every output is written once, with the build hash in its name; a rerun skips anything already finished;
- the corrector saves its model and test scores at every validation check, so a crash loses ≤ 500 steps;
- the big caches are unpacked once into memory-mapped files at the start of the GPU job (fixes the RAM growth that most likely killed the last run, and makes loading fast);
- downloads to the laptop: JSON and logs only.

---

## 7. Risks and honest caveats
- **Klados cannot test EOG teaching** (every recording shares one mixing) — R4 is decided on real OSF only.
- **EOG channels contain brain signal**, so the EOG teacher still carries some brain delta; the rest-level relative threshold and event gating limit it, and the student never sees EOG at inference.
- **SGEYESUB** comes from the same lab and dataset as OSF and uses EOG only for calibration, like our teacher. You asked to leave it out of the comparisons; reviewers may ask for it. Recommendation: cite it as the closest related work; add it as a comparison only if a reviewer insists.
- **Saccadic spike:** our 0.5–40 Hz band keeps only part of it; we state this limit.
- **Blinks reach modes 2–3 on real data**, so the corrector must be allowed to act there during blinks; alpha protection is then measured, not assumed.
