# ADR-001: Super Frontal v4 — how EOG knowledge reaches an EEG-only regional cleaner

**Status:** Proposed (waiting for your yes)
**Date:** 13 December 2026
**Deciders:** you (scope, method), me (implementation)
**Builds on:** `REPLAN_V4.md` (the plan), `docs/survey/REGIONAL_OCULAR_LITERATURE.md` (the literature pass), `experiments/review_20261210/REVIEW.md`, `docs/PAPERS.md`, `FINAL_PLAN_Q3.md`.

---

## Context

**Goal.** A solid Q3 paper on removing lateral eye movements and blinks from EEG. The method:
- must run on **EEG only** at inference;
- may use EOG and clean EEG **only during training**;
- uses a regional design: VMD at the front, ASR at the back;
- is compared only against VMD-family methods and ASR;
- uses the Klados and OSF datasets;
- runs only on Kaggle, with metered Wi-Fi.

**What the docs and data already settled.** Details are in `REPLAN_V4.md`.
- Codex's frontal model needs measured EOG at run time, and the modes only advise a broadband regression.
- Per-mode linear regression on the same EOG equals broadband regression, so VMD helps only if each mode gets its own decision.
- The eye artifact sits in VMD mode 1 (Klados frontal R² 0.76). On real data, blinks spread into modes 2–3.
- Frontal mode 1 follows EOG even at rest (R² 0.42), so EOG correlation must be judged relative to the rest level.
- ASR at the back never improves Klados (raw 13.73 dB; any ASR 9.8–13.2 dB).
- The v3 student reached 15.4 dB on Klados validation before the RAM crash.

**New gaps found today** (checked against the docs and the data, a few seconds of compute):

| # | Gap | Evidence | Why it matters |
|---|---|---|---|
| G1 | **Klados subject leakage.** Klados has 54 recordings from 27 subjects, so every subject contributes two recordings. Our 5 folds split by recording. | Clean-EEG covariance gives 17 confident mutual-nearest-neighbour pairs; 14 of them are adjacent indices, and alpha peaks match within each pair. **14 of the 17 pairs sit on both sides of a train/test split** in the current folds. | The student's Klados scores are inflated. A reviewer who knows the dataset will catch it, as the Dec 10 review warned (F9). Classical methods are unaffected. |
| G2 | **Klados has no lateral topography.** Its HEOG weights are identical on the left and the right (F7 +0.22, F8 +0.22). | On real OSF horizontal trials, F7 and F8 have **opposite** HEOG signs in **8 of 8 sessions** (F7 −0.42 to −1.09, F8 +0.22 to +0.51). | Klados cannot test any *lateral* claim, which is the paper's theme. A model trained only on Klados would learn the wrong left/right pattern. |
| G3 | The Klados channel order was marked "unverified" in `docs/PAPERS.md`. | **Verified today.** Ranking channels by contamination size gives exactly FP1, FP2, F7, F8, F3, F4, Fz; occipital channels are smallest. | Closes the open item: the frontal rows `[0,1,2,3,10,11,16]` are correct. |
| G4 | No published frontal-VMD + posterior-ASR hybrid. No study of ASR on saccades or on channel subsets. | Literature pass and today's searches. | Open ground for the paper; we have to measure these ourselves. |
| G5 | The saccadic spike potential (20–90 Hz, Keren 2010) lies mostly above our 0.5–40 Hz band. | OPTICAT (Dimigen 2020) is the standard way to handle it, but it is ICA (out of scope). | Must be stated, and measured where we can (20–40 Hz). |
| G6 | Reconstruction metrics do not predict usefulness. | arXiv 2606.08594: denoising cost 4.7 points of motor-imagery accuracy. arXiv 2611.21781 (TriX-EEG) splits error into residual artifact vs brain attenuation. | Our SDR/SIR/SAR + neural-loss breakdown is the right answer; cite these two as support. |
| G7 | No precedent for fractal dimension or entropy as evidence that ocular correction preserved the brain signal; FD results depend on the algorithm. | Today's searches. | Keep Higuchi FD as supporting evidence only, with its settings fixed in advance. |
| G8 | Several citations were unverified. | **Now verified** (PubMed IDs): Kobler 2020 SGEYESUB 32497788; Keren 2010 19874901; Plöchl 2012 23087632; Dimigen 2020 31689537; Chang 2020 31329105; Alkhoury 2025 ARMBR 40527334; Gratton 1983 6187540; Klados 2016 27508255. EEGOAR-Net = Marcos-Martínez et al., *Biomed Signal Process Control* 110 (2025) 108147. | Safe to cite. |
| G9 | "EOG at training only" needs a named framework. | Learning Using Privileged Information (LUPI; Vapnik & Vashist 2009) and its link to distillation (Lopez-Paz et al. 2016). Applied precedent: EEGOAR-Net, distilled from SGEYESUB. No paper applies LUPI to *mode-level* EEG artifact removal. | Gives the teacher–student design a recognised theory and a clear novelty line. |

---

## Decision

**Adopt Option C: the regional hybrid with a privileged EOG mode teacher.**

- **Front (7 channels).** VMD, then an EEG-only mode corrector. For each frontal channel, each mode and each moment, the corrector removes the eye part. It is taught by:
  - ground truth (Klados, OSF-SemiSim);
  - an EOG mode teacher on real OSF training participants. The teacher fits once per participant and per mode, acts only on modes clearly above that participant's rest level, and only during eye events detected from EOG.
- **Back (12 channels).** Conservative ASR for non-eye bursts (clean-EEG change ≤ 2%), plus a light learned correction of mode 1 for the propagated eye signal.
- **At inference.** EEG → VMD → corrector (front and back heads) → ASR on the back → clean EEG. No EOG, no calibration session.

Fixes for G1–G9 come with this decision. They cost no extra job; they fit into the three Kaggle jobs already planned:
1. **Grouped Klados folds (G1).** Subject groups = connected components of {mutual-nearest-neighbour pairs} ∪ {adjacent index pairs}. Five folds split by group. The Klados VMD caches are rebuilt inside the prep job. The student has not finished training, so this is the cheapest moment to fix it.
2. **Lateralised re-mix for training (G2).** In the rebuilt Klados training windows, half the synthetic windows use the original symmetric weights and half use a left/right sign-flipped HEOG pattern, as measured on OSF. Klados **test** windows stay exactly as published.
3. **Evidence roles (G2).**
   - Klados is the comparability benchmark: ground truth, but symmetric eye topography.
   - OSF-SemiSim is the primary ground-truth benchmark for lateral claims: real per-participant topography.
   - OSF real is the primary real-world benchmark.
4. **Spike residual metric (G5).** On OSF horizontal trials, 20–40 Hz power in the 50 ms after each saccade onset (from HEOG velocity), before vs after, relative to rest. Added to the scoring job.
5. **AutoVMD grid (literature).** Add K = 10 and 12 at α = 2000 to the grid, because Shaikh 2026 suggests K 11–13. The rule is coded into the prep kernel, so K and α are chosen mechanically. If the choice is not K = 4 / α = 2000, the same kernel rebuilds the caches.

---

## Options considered

### Option A: Codex's model, with EOG as an input at run time
| Dimension | Assessment |
|---|---|
| EEG-only at inference | **No.** The correction is gain × β × measured EOG. |
| Complexity | Low |
| Compute cost | Already built |
| Evidence | 17.6 dB frontal on Klados, but plain EOG regression gets 38.4 dB (circular). On OSF, \|corr\| only drops 0.40 → 0.34. |

**Pros:** physically sensible mode features; good Higuchi recovery (0.024 → 0.0007).
**Cons:** breaks the deployment rule; VMD does not shape the correction (the no-mode ablation is slightly better); circular on Klados.
**Role kept:** EOG-assisted upper reference (R6).

### Option B: v3 — VMD + regional ASR teacher → GAN student
| Dimension | Assessment |
|---|---|
| EEG-only at inference | Yes |
| Complexity | High: ASR inside modes, GMETV, confidence weights |
| Compute cost | Built; the student crashed at step 4000 |
| Evidence | Teacher reaches 7.8 dB (Klados) and 4.7 dB (OSF-SemiSim), losing 23% of brain delta. ASR misses saccades (0.352 → 0.346). |

**Pros:** fully classical teacher; nothing privileged.
**Cons:** on real data the student cannot learn more than an ASR teacher that misses lateral saccades, the paper's subject. The teacher's brain loss is distilled into the student.
**Role kept:** VMD-RASR as a comparison row.

### Option C: regional hybrid with a privileged EOG mode teacher (chosen)
| Dimension | Assessment |
|---|---|
| EEG-only at inference | Yes |
| Complexity | Medium. Reuses the v3 student, `metrics.py`, OSF prep and the v3 Kaggle builder. New code: EOG mode teacher, grouped folds, front/back heads. |
| Compute cost | Prep ~5–6 CPU-h; 20 GPU runs at ~1–1.5 h each; scoring ~2 CPU-h. Account A only. |
| Evidence for | Mode 1 concentrates the eye signal. The rest-relative threshold addresses the 0.42 rest R². The student already beat the ASR teacher. LUPI and EEGOAR-Net precedents. |
| Novelty | Mode-level privileged teaching, plus regional VMD/ASR. No published equivalent was found (G4, G9). |

**Pros:** honest about Klados; real-data supervision targets lateral saccades directly; VMD is needed by design (per-mode decisions); "truly removed" is measured against the rest floor.
**Cons:** the teacher inherits some brain signal from the EOG channels (Wallstrom/Kass 2004). Mitigated by session-level fits, event gating and the rest-relative threshold, and measured through rest-trial change and neural loss.

### Option D: SGEYESUB-style frozen spatial filter, calibrated per user with EOG
| Dimension | Assessment |
|---|---|
| EEG-only at inference | Only after a ~5 min EOG calibration session **for every new user** |
| Complexity | Low |
| Evidence | Strong (69 participants; residual correlation < 0.1) |

**Pros:** proven, the same lab as OSF.
**Cons:** you excluded it as a competitor, and it needs EOG from each new user. That difference is our selling point: **Super Frontal needs no EOG from a new user, ever.**
**Role kept:** cited as the closest related work.

### Option E: whole-head U-Net, no VMD (the Dec 10 review recommendation)
| Dimension | Assessment |
|---|---|
| EEG-only at inference | Yes |
| Complexity | Low |
| Evidence | 13.9 dB whole-head in 22 CPU minutes (review) |

**Pros:** simple and strong.
**Cons:** drops the VMD + regional novelty you chose.
**Role kept:** the matched-filterbank (no VMD) ablation tests exactly this (R3).

### Rejected sub-options (recorded so they are not reopened)
- **Multivariate VMD:** you dropped it in the v3 scope. Per-channel VMD already puts the eye signal in mode 1. The corrector sees centre frequencies (FiLM) and all channels' modes, so mode alignment across channels is learned.
- **Virtual-EOG regression from Fp1/Fp2 or F7–F8 at inference (ARMBR-style):** this regresses EEG on itself, which removes brain signal (Wallstrom/Kass 2004; the failure of Codex's estimated-EOG branch). Virtual-EOG patterns may be *inputs* to the corrector, never a regression reference.
- **ASR inside the frontal modes:** removed. It lost 23% of brain delta on Klados and is kept only as a comparison.

---

## Trade-off analysis

1. **Where EOG enters is the main trade-off.**
   - Codex (A) used EOG at run time: highest scores, but it breaks the rule.
   - v3 (B) uses no EOG at all, so on real data it is capped by ASR, which misses saccades.
   - C uses EOG exactly where LUPI says it belongs: as training-time privileged information. A new user needs nothing but EEG.

   The cost is that the teacher is only as good as EOG regression, and EOG carries some frontal brain signal. We accept that cost and measure it, rather than hide it.
2. **Regional split.** The literature (Gratton 1983; Lins 1993) and our R² (0.76 frontal vs 0.29 non-frontal in mode 1) support doing the heavy correction at the front. ASR at the back is kept because you chose it, and because real recordings contain bursts that Klados lacks. It is set to "do no harm" (≤ 2% clean change), so it cannot cost the back channels what it cost on Klados.
3. **Fix leakage now or report it.** Fixing G1 costs one cache rebuild (~2.3 CPU-h, inside the prep job) and nothing else, because no student result exists yet. Reporting it instead would weaken every Klados number in the paper. Fix it.
4. **Klados vs OSF as primary evidence.** Klados is what reviewers know, but it cannot speak to lateral topography (G2). Putting OSF-SemiSim and OSF real first matches the paper's title claim. Klados stays for comparability.

---

## Consequences

**Easier:**
- A clean story for reviewers: EEG-only, privileged EOG teaching, regional, VMD needed by design.
- Klados numbers that survive a subject-leakage question.
- Lateral claims backed by real topography.
- Every citation checked.

**Harder:**
- The prep kernel does more: AutoVMD + Klados rebuild + EOG teacher + back ASR, about 5–6 h. It must cache each part so a timeout loses nothing.
- Klados scores for learned models will probably drop a little once leakage is removed. That is expected and honest.

**Revisit later:**
- Saccadic spike above 40 Hz, which needs a wider band than the data allows.
- MATLAB/EEGLAB export.
- Adding SGEYESUB only if a reviewer insists.

---

## Action items

Three Kaggle jobs, account A only, JSON/log downloads only.

1. [ ] **Prep job (CPU)**, each part cached:
   - AutoVMD grid (K 3–8, plus 10 and 12 at α 2000) with the coded selection rule;
   - grouped Klados folds and the Klados cache rebuild with the lateralised re-mix;
   - OSF VMD rebuild only if K or α changes;
   - EOG mode teacher targets for OSF training participants;
   - per-mode/per-region EOG correlation tables for raw data;
   - conservative back-ASR outputs.
2. [ ] **Corrector training (GPU).** Fixes: memory-mapped caches, mixed precision, discriminator every other step, ~3000 steps, checkpoint and test scores at every validation. Front and back heads. Variants:
   - full;
   - no EOG teacher;
   - no GAN;
   - filterbank instead of VMD.

   Each variant runs on 5 grouped folds.
3. [ ] **Scoring (CPU).** Comparisons:
   - regional vs whole-head (same model);
   - ASR everywhere;
   - SVMD-FCM and VME-GMETV on the front;
   - VMD-RASR;
   - Codex's model as the EOG-assisted reference.

   Measures:
   - rest-floor-relative HEOG/VEOG correlation per region and per mode;
   - spike residual;
   - neural loss and SDR/SIR/SAR;
   - Higuchi FD and entropies;
   - Wilcoxon + Holm, bootstrap CIs.
4. [ ] **Paper:**
   - state the Klados limits (subject pairs, symmetric topography);
   - cite SGEYESUB, EEGOAR-Net, LUPI, TriX-EEG and the denoising-utility gap;
   - update the related-work references with the verified PubMed IDs.

Checks behind G1–G3 (re-runnable, a few seconds each): `checks/klados_pairs_rows.py` (Klados channel order and subject pairs), `checks/osf_heog_topography.py` (OSF left/right topography).

Sources for today's literature checks:
- [EEGOAR-Net (UVaDOC)](https://uvadoc.uva.es/handle/10324/78224)
- [arXiv 2606.08594](https://arxiv.org/pdf/2606.08594)
- [arXiv 2611.21781 TriX-EEG](https://arxiv.org/pdf/2611.21781)
- [LUPI and distillation](https://arxiv.org/html/2408.14319v1)
- PubMed records by the IDs listed under G8.
- 14 Dec: AutoVMD rule amended with a brain-cost check (eye mode's resting-EEG energy share must not exceed K=4/α=2000's); K=4/α=2000 kept; K=3/α=500 reported as sensitivity. EOG teacher threshold = training-averaged rest floor + 2 SD. Details: KAGGLE.md.
