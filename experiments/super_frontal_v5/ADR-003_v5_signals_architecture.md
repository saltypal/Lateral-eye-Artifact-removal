# ADR-003: Super Frontal v5 — self-calibrating eye-subspace separation with a learned source-space model

**Status:** Accepted (14 Dec 2026). The user delegated the decision ("think properly and decide"); taken after a fresh-context red-team review and the checks in `checks/RESULTS.md`. The first draft is in git (commit 64930e0).
**Supersedes:** ADR-002 §5–7 and the first draft of this ADR. **Keeps:** ADR-002 §2–4 (data roles, three regions, metric set); EEG-only inference; comparisons = raw, ASR ×3, SVMD-FCM, VME-GMETV; datasets Klados + OSF.

---

## 1. Signal model and what the data say

```
x(t) = s(t) + A · o(t)        x, s ∈ R^C,  A ∈ R^(C×r),  o ∈ R^r      (C = 17 on OSF, 19 on Klados)
```
s = brain, o = eye sources (corneo-retinal dipole, eyelid, saccadic spike), A = eye lead field (instantaneous, per head).

| Fact | Evidence (`checks/RESULTS.md`) | Consequence |
|---|---|---|
| Mixing is instantaneous on real data | OSF: ±5 lags add only 0.005–0.026 R²; derivatives +0.001 | no lagged regression anywhere |
| Low-band (< 4 Hz) eye field is rank 2 on real data | OSF GEVD: 1 dominant + 1 moderate eigenvalue, third at the noise floor (10/10 sessions) | r = 2; spike potential (20–90 Hz) handled separately |
| Eye subspace can be found from EEG alone on real data | per-direction detection (lateral F8 − F7, vertical frontal − posterior): ≤ 19° to the EOG-derived pattern in 8/10 sessions; naive detection fails in 4/10 | per-recording estimation is viable; needs a fallback for weak second directions |
| Only a small eyelid field escapes the 2-D subspace | complement low-band energy in blink trials 1.26× rest, vertical 1.09×, horizontal 0.94× | premise holds; blink residual is the known weak spot |
| Brain energy inside the eye subspace is large | ungated removal changes rest EEG by 52% frontal / 32% whole | **removal must be time-selective**; preservation is not automatic |
| A hand-made time gate is too blunt | gated: rest change 0%, blink 0.96 → 0.18, but horizontal 0.35 → 0.32, vertical 0.52 → 0.49 | the time decision is the learning problem |
| Eye energy is not all < 4 Hz on real data | OSF 83–94% (Klados 99.8%); a 4 Hz low-pass hurts on OSF-SemiSim | no fixed filter priors; learn them |
| **Klados's horizontal topography is not physiological** | Klados B symmetric (HEOG F7 = F8 = 0.22; FP1 = FP2); OSF F7/F8 opposite in 10/10. EEG-only spatial estimation on Klados loses the horizontal direction (75°) | Klados cannot validate EEG-only spatial estimation or lateral claims; OSF is the primary evidence |
| A self-calibrating linear core already works on OSF-SemiSim | per session, EEG-only, nothing trained: 3.1 → 9.9 dB whole, −1.3 → 5.5 dB frontal (ungated) | the core transfers across datasets by construction |

The first draft's Klados linear numbers (11.9 dB) were **oracle upper bounds** (true subspace incl. test recordings, supervised canceller, random split). They are withdrawn as evidence, and so is the ≥ 16 dB target.

## 2. Decision

```
x (17/19 ch, one recording)
 │
 ├─[S] Spatial stage — per recording, EEG-only, closed form, nothing learned across recordings
 │      • 1 s segments scored for lateral (LP(F8−F7)) and vertical (LP(frontal−posterior)) eye activity
 │      • GEVD of < 4 Hz covariance, active vs quiet → r = 2 filters V, patterns Â
 │      • weak 2nd eigenvalue (≤ 3) → fall back to a physiological horizontal template (F7/F8 antisymmetric)
 │      • brain-leakage canceller fitted on the recording's own quiet segments:
 │        virtual eye channels y = Vᵀx minus a lagged prediction from the complement U⊥ᵀx
 │
 ├─[T] Temporal stage — learned, small, basis-free (sees only normalised 2-channel virtual sources)
 │      input : y (2 ch, unit-variance per recording) + fixed VMD (K=4, α=2000) of each y channel
 │              + OS-ASR activity score (below)
 │      model : 1-D TCN/U-Net, ~50–150 k parameters
 │      output: eye sources ô (2 ch) as a soft, time-varying estimate (the learned replacement of the gate)
 │
 └─[C] Correction through the lead field:  ŝ = x − Â ô
        every channel corrected by its own eye gain; stays inside span(Â); regions only for reporting
```

**OS-ASR (ocular-subspace ASR)** is the ASR part of the method: ASR's sliding-covariance-versus-calibration test, run only on the 2 virtual eye channels, calibrated on the recording's own quiet segments (Riemannian averaging, Blum et al. 2019, [doi](https://doi.org/10.3389/fnhum.2019.00141)), low band, soft. It provides the activity score for [T] and is the no-learning variant of the method (SF-Linear-gated). Standard ASR stays a baseline.

**VMD** stays in every variant, moved to where it means something: on the 2 virtual eye channels instead of 19 raw channels (≈10× cheaper; mode k means the same band everywhere). Unrolled/learnable VMD is deferred until results show a VMD-specific leftover.

**Regional**: frontal electrodes are the sensors (they define Â); correction reaches middle and posterior through Â, so the "missing middle" is handled by physics, not rules. Frontal / middle / posterior are reporting units. No per-channel shrinkage (it would leave span(Â)).

**Teacher–student (LUPI)**: EOG is the teacher at training time only — it labels the true eye sources for [T]. No EOG at inference.

**GAN: kept, as the Super Frontal GAN** (user decision, 14 Dec: the GAN is part of the method, for robustness). The temporal stage [T] is the generator. v4's GAN added nothing because its discriminator judged outputs on data that already had ground truth; in v5 the adversarial losses act **where there is no ground truth** — real recordings and the synthetic-to-real gap. Design in §3a.

## 3. Training data for [T]: physics-randomised mixtures
[T] never sees a dataset-specific basis, so it can be trained on synthetic mixtures and applied anywhere:
1. Clean EEG s: Klados clean recordings (X1); + OSF-SemiSim clean bases of train participants (X2).
2. Eye sources o: Klados HEOG/VEOG (X1); + OSF train participants' EOG, with sharper edges and spike content (X2).
3. Lead field A: **randomised physiological fields** — horizontal antisymmetric (F7/F8 opposite, random gains), vertical/blink frontal-dominant with random FP/AF weight, random amplitude ratio; FP1/FP2 randomly dropped (to cover OSF's 17 channels).
4. x = s + A o → run the real spatial stage [S] on x → targets: the true sources expressed in [S]'s virtual channels.

This answers the reviewer's main objection: nothing learned depends on Klados's single symmetric B.

## 3a. The Super Frontal GAN

Generator G = the temporal stage [T] (virtual eye channels → eye sources ô → ŝ = x − Âô). Three discriminators, all small 1-D CNNs with spectral normalisation, hinge loss, adversarial weight warmed up after the supervised losses converge:

| Discriminator | Real samples | Fake samples | What it buys |
|---|---|---|---|
| **D_quiet** (quiet-referenced, per recording) | virtual eye channels in the recording's own **quiet** segments (brain leakage only) | cleaned virtual channels y − ô in its **eye-active** segments | a ground-truth-free removal signal that works on any recording, including real OSF: after cleaning, eye periods must look like that person's quiet brain activity. Pairs are drawn from the same recording, so D cannot cheat on subject differences |
| **D_spec** (spectral) | log-STFT of quiet-segment virtual channels | log-STFT of cleaned eye-active virtual channels | phase-free version of D_quiet; targets leftover low-frequency eye power and the saccadic spike band |
| **D_dom** (domain, gradient reversal) | encoder features of [T] on synthetic mixtures | encoder features on real recordings | domain-invariant features → the synthetic-trained [T] transfers to real data and across datasets |

Guards: D_quiet/D_spec alone could reward removing brain activity to make eye periods look "quiet"; the silence loss (4), band-power/Higuchi/covariance losses (5) and the supervised source loss (1) on synthetic data hold G to the truth. Feature-matching on D_quiet's intermediate layers stabilises training.

**Unlabeled real data for the GAN without breaking the OSF test.** The GAN needs real EEG (no EOG needed). X1 uses a **participant swap**: OSF participants are split into two halves; the GAN adapts on half A's EEG only (no EOG, no labels) and is tested on half B, then swapped. All 27 participants are still tested once, each by a model that never saw their data. X1-strict (no OSF data at all; D_quiet/D_spec on Klados only) is reported alongside.

**Testing the robustness claim directly** (pre-registered, §5): the same model with and without the GAN on stress tests — additive white and EMG-like noise at several SNRs, 1–3 random channels dropped, amplitude ×0.5–×2, 50 Hz line noise, average vs common reference, unseen dataset (X1). The claim "GAN improves robustness" is accepted only if GAN ≥ no-GAN on the primary endpoints across the stress conditions.

## 4. Losses

| # | Loss | Where | Purpose |
|---|---|---|---|
| 1 | Source loss: L1 + SI-SDR of ô vs true sources (EOG-labelled) | synthetic, SemiSim | the LUPI teacher signal; output SNR gain = source-estimation gain |
| 2 | Field loss, region-balanced: mean over regions of ‖Âô − Ao‖² / ‖Ao‖² | synthetic, SemiSim | regions weighted equally, so middle/posterior are not drowned by frontal energy |
| 3 | Negative SNR of ŝ vs s, per region, clipped at 40 dB | synthetic, SemiSim, Klados | the headline metric |
| 4 | Silence loss: ‖Âô‖² / ‖x‖² on clean input and on quiet segments | all | rest preservation (the gate's job, learned) |
| 5 | Band-power (δ θ α β γ) log error + Higuchi curve-length (k = 1..10) log error + covariance error, ŝ vs s | synthetic, SemiSim | neural-preservation metrics as losses |
| 6 | Residual-EOG R² hinge (closed-form LS of ŝ on HEOG, VEOG; hinge at the rest floor) | OSF real train (X2 only) | the real-data removal metric as a loss |
| 7 | Rest-change hinge at 1% | OSF real rest (X2 only) | faculty preservation threshold |
| 8 | Adversarial: D_quiet + D_spec (hinge, feature matching) + D_dom (gradient reversal) | real recordings (unlabeled) + synthetic | robustness and synthetic-to-real transfer (§3a) |

Weights normalised to ≈1 at initialisation, then tuned on validation only (X1: Klados val + synthetic val; X2: OSF val participants).

## 5. Evaluation (pre-registered before any test run)

| Setting | Train | Select | Test | n |
|---|---|---|---|---|
| **X1 cross-dataset (headline)** | Klados + randomised mixtures (+ unlabeled EEG of the other OSF half, for the GAN only; X1-strict without) | Klados val + synthetic val | **all 27 OSF participants** (real + SemiSim) | 27 |
| X2 within-OSF | X1 data + OSF train participants | OSF val participants | OSF held-out participants, participant-level 5-fold CV | 27 |
| X3 Klados | Klados folds (grouped) | Klados val | Klados test folds | 53 |

- **Primary endpoints (OSF, participant level):** (P1) frontal residual-EOG R² on eye trials; (P2) rest change (frontal, relative RMS); (P3) OSF-SemiSim whole-head SNR.
- **Success rule:** v5 beats ASR-10 and VME-GMETV on P1 or P3, and stays within the 1% faculty threshold on P2 (those baselines change rest by 27–30%). Wilcoxon signed-rank, Holm over 3 endpoints × 2 baselines (m = 6); with n = 27 this is passable. Other baselines and all secondary metrics (ADR-002 §4) are reported descriptively with bootstrap CIs.
- **Fairness:** every method gets the same 17 channels on OSF.
- **Robustness (secondary, pre-registered):** GAN vs no-GAN on the stress tests in §3a, same endpoints.
- **X3 caveat (in the paper):** Klados's symmetric horizontal field is unphysiological; on Klados, [S] may use a population Â learned from training recordings (allowed within-dataset, EEG-only at inference). Klados supports SNR claims, not lateral claims.

## 6. Options considered (final round)

| Option | Verdict |
|---|---|
| First draft of this ADR (learned spatial parts, complement TCN, unrolled VMD, blink atoms, burst branch) | rejected: spatial parts tied to Klados's basis cannot transfer to OSF; too much unproven machinery |
| Reviewer's per-recording unsupervised GEVD-MWF + hand gate | adopted as the base and as SF-Linear-gated; its hand gate fails on saccades (E1), so not enough alone |
| v4 + more epochs (ADR-002) | rejected: per-channel VMD, no preservation mechanism, memorises Klados B |
| Large 19-channel deep denoiser | rejected: off-scope and memorises Klados B |
| **Self-calibrating spatial stage + learned basis-free temporal stage as the generator of the Super Frontal GAN (this ADR)** | **chosen** |

Novelty, stated honestly: with [T] off this is a GEVD multichannel Wiener approach (Somers et al. 2018, [doi](https://doi.org/10.1088/1741-2552/aaac92)), and SGEYESUB (Kobler et al. 2020) uses a related subspace idea on the same OSF data. Our contributions: (i) per-recording self-calibration with a quiet-segment brain-leakage canceller; (ii) VMD and OS-ASR in the eye-source space; (iii) a learned temporal model trained on physics-randomised lead fields with EOG as a training-only teacher; (iv) cross-dataset evaluation on all OSF participants with removal and preservation endpoints. SGEYESUB is cited and discussed, not run (scope).

## 7. Risks
| Risk | Mitigation |
|---|---|
| Weak second eye direction in some sessions (p07: 66°) | physiological template fallback; report per-session angle |
| Blink eyelid field partly outside the 2-D subspace | report blink residual separately; r = 3 as a sensitivity row |
| [T] learns synthetic statistics that don't match OSF | X2 adds OSF train EOG; real-data losses 6–7 |
| GAN rewards removing brain activity (eye periods made to look quiet) | silence + preservation + supervised losses; monitor rest change and band power every epoch; GAN-off ablation |
| Klados numbers lower than v4's 12.8 dB | expected and explained (§1); X1/X2 on OSF decide success |
| GEVD needs enough eye activity per recording | OSF sessions contain eye tasks; for short recordings fall back to physiological templates only |

## 8. Action items
1. [x] Signal checks (Klados + 10 OSF train sessions) and red-team review — `checks/RESULTS.md`.
2. [ ] E3: SF-Linear (ungated, gated) on **all 27 OSF participants** with the full OSF metric set vs ASR-10 and VME-GMETV (B CPU, < 1 h). Gate threshold fixed a priori (3× quiet envelope); a sweep is reported, not used for selection.
3. [ ] Build [S] with the template fallback + OS-ASR score; unit tests.
4. [ ] Randomised-mixture generator; [T] model, the three discriminators and losses 1–8 with gradient checks; local smoke.
5. [ ] X1 training (A GPU, small model; 150 epochs max, early stop on validation).
6. [ ] X2 participant-level CV; X3 Klados folds.
7. [ ] Ablations: [T] off (SF-Linear gated/ungated), VMD inputs off, OS-ASR score off, canceller off, r = 3, template fallback off, randomised fields off (Klados B only), real-data losses off, **GAN off / each discriminator off**.
8. [ ] Re-score all baselines with ADR-002 metrics on the same channels and participants.
9. [ ] Statistics per §5, then the paper.

## References
Verified (PubMed): Somers, Francart, Bertrand 2018, J Neural Eng 15:036007, doi:10.1088/1741-2552/aaac92; Blum, Jacobsen, Bleichner, Debener 2019, Front Hum Neurosci 13:141, doi:10.3389/fnhum.2019.00141; Plöchl et al. 2012 (PMID 23087632); Keren et al. 2010 (PMID 19874901).
To verify before citing: Kobler et al. 2020 (SGEYESUB / OSF dataset paper); Dragomiretskiy & Zosso 2014 (VMD); Haufe et al. 2014 (filters vs patterns).

## 11. Final decision: option B (user, 14 Dec)
After E4 (`checks/RESULTS.md`), the user chose **option B** and no other:
1. **EEG-estimated EOG** per recording (the spatial stage [S]: per-direction GEVD filters + quiet-segment brain-leakage canceller; this is "EOG estimated from EEG by regression", R² vs real EOG 0.80 HEOG / 0.96 VEOG on OSF train sessions).
2. **Removal-amount network = the Super Frontal GAN generator**: per sample and per eye channel, g(t) ∈ [0, 1], plus a small bounded correction δ: ô = g ⊙ ŷ + δ. Inputs: ŷ (2 ch), VMD (K=4, α=2000) of each ŷ channel, and an **asrpy** activity score.
3. **Subtraction by regression weights**: ŝ = x − Â ô.
- ASR everywhere is **asrpy** (Python port of EEGLAB clean_rawdata ASR: `asr_calibrate`/`asr_process`), replacing meegkit, for continuity with the faculty-submitted work. The custom "ocular-subspace ASR" is dropped.
- GAN discriminators as §3a (D_quiet, D_spec, D_dom). Evaluation as §5 (X1 headline on all 27 OSF participants).
