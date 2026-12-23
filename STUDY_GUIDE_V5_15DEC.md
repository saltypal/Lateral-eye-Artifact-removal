# Super Frontal: study guide and full findings (state on 15 Dec 2026)

Written so a fresh chat can study the project from this one file. Plain words first, details after.
Every number here comes from files in this repo; the source file is named next to each table.

---

## 0. One-paragraph summary

We remove eye artifacts (lateral movements, vertical movements, blinks) from EEG **without an EOG channel at
use time** (EOG is allowed only during training). We train on **Klados** (has clean ground truth) and must win on
**OSF** (real eye-movement EEG from other people, no clean ground truth). The current version (v5) estimates the eye
signals from the EEG, and a U-Net trained as a GAN decides at each moment how much of them to subtract.
The GAN version beats the same network without the GAN on every OSF eye metric. But an older version (v4), which
ran **VMD on every channel** and had more ground-truth-style training on OSF, beats v5 on the same OSF test people.
So the next version (v6) should probably bring per-channel VMD and more ground truth back, keeping v5's GAN fixes.
Open-weight models from other papers are being collected to compare on OSF.

---

## 1. The problem and the rules

| Rule | Detail |
|---|---|
| Task | remove lateral, vertical and blink eye artifacts from EEG, keep brain activity |
| At use time | **EEG only**. No EOG channel. |
| During training | EOG may be used (to build targets, teachers, simulated data) |
| Success rule (user, 14 Dec) | must win the **cross-dataset** test on OSF |
| Model name | Super Frontal; the GAN is "the Super Frontal GAN". The GAN stays (user decision). |
| Comparison methods (until 15 Dec) | raw, ASR (asrpy), SVMD-FCM, VME-GMETV |
| New on 15 Dec | also compare every **open-weight** published deep model, run unchanged on OSF (section 9) |
| Compute | Kaggle only (accounts A, B, C); code goes through GitHub `saltypal/Lateral-eye-Artifact-removal`, branch `super-frontal-v4` |
| ASR implementation | `asrpy` (Python port of EEGLAB clean_rawdata ASR) |
| Target | solid Q3 journal paper |

---

## 2. Data

### Klados (training, has ground truth)
- 53 recordings, 19 channels, 200 Hz, filtered 0.5–40 Hz.
- Each has clean EEG, contaminated EEG, HEOG and VEOG.
- Contaminated = clean + B·[HEOG, VEOG] with **one fixed mixing matrix B** for everyone.
- B is left/right **symmetric** (F7 = F8 = 0.22). In a real head a lateral eye movement shows **opposite** signs on
  F7 and F8. So Klados's lateral mixing is unphysiological.
- Recordings come in subject pairs, so folds are grouped by pair (`klados_folds.py`).
- We also make **physics mixtures**: Klados clean EEG + real-head-like eye fields (antisymmetric horizontal,
  FP1/FP2 sometimes missing, eye/brain ratio 0.3–3). 4 per recording.

### OSF (Kobler et al. 2020, real eye movements, no ground truth)
- 30 readable sessions (2 of 32 have missing .fdt files), 27 participants, 58 EEG channels mapped to our 19;
  **17 present (no FP1/FP2)**.
- 8-second trials labelled rest / horizontal / vertical / blink (1 411 trials).
- Has HEOG/VEOG and separate "evaluation EOG" channels.
- Split (v3): 17 train / 3 val / 7 test participants (`split.json`).

### OSF-SemiSim (our construction, approximate ground truth on real heads)
- Take a rest trial, remove the participant's own EOG-regression part → "clean base".
- Add the participant's own eye field (B·EOG) from one horizontal, one vertical and one blink trial → contaminated.
- 1 359 windows. The "clean" is only as good as EOG regression, so it is approximate.

### Regions (from the faculty report)
- Frontal: FP1, FP2, F3, F4, F7, F8, Fz (on OSF only F3, F4, F7, F8, Fz).
- Middle: C3, C4, Cz, T3–T6. Posterior: P3, P4, O1, O2, Pz.
- Region dB values are reported separately, never added.

---

## 3. History of the method (what each version did)

| Version | Core idea | VMD used on | EOG at use time | Status |
|---|---|---|---|---|
| Faculty report (Oct) | VMD per frontal channel; 2 499-parameter MLP predicts a correction gain per mode | each frontal channel (K3, α2000) | **yes** | research candidate; fails rest preservation |
| v3 | VMD + regional ASR "teacher" → GAN "student" | each channel | no | teacher missed saccades |
| v4 | **VMD on all 19 channels**, network removes the eye part of each mode at each moment; EOG "mode teacher" on OSF training people; ASR at the back | each channel (K4, α2000) | no | best numbers so far (section 7) |
| v5 | estimate 2 eye signals from EEG; U-Net (GAN) decides how much to subtract; VMD only describes the 2 eye signals | 2 estimated eye signals | no | current |
| v5.1 | v5 with fixed GAN training (section 6) | same | no | running on Kaggle now |

Files: `docs/mentor/`, `experiments/super_frontal_v3/`, `experiments/super_frontal_v4/ADR-001_v4_architecture.md`,
`experiments/super_frontal_v5/ADR-003_v5_signals_architecture.md`, `experiments/super_frontal_v5/VMD_ROLE.md`.

---

## 4. v5 workflow, step by step

Input: one EEG window, 19 electrodes (17 on OSF).

**Step 1. Estimate the eye signals from EEG (no EOG).** Once per recording, linear maths (`sf_linear.py`):
1. Find moments that look like eye movements: F8 − F7 difference for left/right; front minus back for up/down and blinks.
2. From those moments, learn two spatial filters (GEVD). Applied to the EEG they give a **virtual HEOG** and a **virtual VEOG**.
3. Learn **Â**: how strongly each eye signal appears on each electrode (big at the front, small at the back).
4. Clean leaked brain signal out of the virtual eye signals, using calm stretches of the same recording.
5. If the second eye direction is too weak, use a fixed physiological horizontal pattern instead (needed in 2/30 OSF sessions).

**Step 2. Describe the eye signals.**
- **VMD** (K = 4, α = 2000) splits each of the 2 virtual eye signals into 4 modes + leftover = 10 signals.
  They are inputs only; nothing is removed per mode.
- **ASR (asrpy)** gives 1 signal: how unusual each moment is compared with this person's calm EEG. It cleans nothing.
- Total: 13 inputs = 2 eye signals + 10 VMD modes + 1 ASR score.

**Step 3. The U-Net decides how much to remove.** For each moment and each eye signal: an amount g between 0 and 1,
plus a small correction (at most 0.1 of the signal's spread).

**Step 4. Subtract.** Clean EEG = EEG − Â × (g × virtual eye + correction). One formula for all electrodes; the
front gets most because Â is largest there.

**Regions** only weight the losses (each region counts equally) and the report.

**Honest gap:** v5 has never been run with the VMD inputs switched off, so VMD's value in v5 is unproven.

---

## 5. How the model learns (losses and the GAN)

### On Klados and physics mixtures (exact answers known)
- Field loss: removed part should match the true eye part, region-balanced.
- SNR loss per region (capped at 40 dB).
- Band-power error (5 bands), Higuchi curve-length error (k = 1..10), covariance error: "keep brain features".

### On real OSF EEG (no answers)
| Rule | Uses | Teaches |
|---|---|---|
| Silence loss | rest trials | no eye movement here, so output must equal input: **don't touch brain** |
| Judges D_quiet + D_spec (the GAN) | eye trials vs the same person's calm EEG | a cleaned eye trial should look like this person's calm EEG: **remove the eye** |
| Domain judge D_dom (gradient reversal) | OSF and Klados together | OSF should look like Klados inside the network, so Klados learning transfers |

Why judges and not just more fixed losses: a normal loss needs the correct answer for each trial, and OSF has none.
A judge only needs examples of what "clean" looks like (any calm stretch). Fixed losses check what we chose in
advance; a judge learns what to check and keeps finding new differences. Three judges look at different views:
time shape, frequency content, and the network's internal features (transfer).

The generator is a U-Net (13 inputs, width 32, 3 downsamples, dilated middle). "GAN" means the U-Net is trained
against the judges. The no-GAN run is the same U-Net without judges.

---

## 6. v5 results and the GAN vs no-GAN question

### Runs (X1 protocol: train on Klados fold; GAN adapts on unlabeled EEG of one OSF half; test on the other half)
| Account | Run | What it tests |
|---|---|---|
| A | GAN (main) | full method |
| C | no-GAN | same U-Net, judges off (silence loss kept) |
| B | strict | no OSF data at all, no GAN |

All 15 folds trained with no crash; every fold stopped by early stopping (B fold 0 ran the full 150 epochs);
2–4.5 minutes per fold. Files: `experiments/super_frontal_v5/results/sf5_train_{a,b,c}/`.

### Paired over the same 73 OSF test session-folds (lower |corr| = better)
| Metric | Raw | GAN | no-GAN | strict | GAN better in | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Horizontal leftover | .354 | **.203** | .338 | .320 | 95 % | 1e-11 |
| Vertical leftover | .458 | **.411** | .425 | .376 | 75 % | 1e-4 |
| Blink leftover | .930 | **.320** | .789 | .630 | 96 % | 2e-13 |
| Rest changed (median) | – | 5.6 % | **5.4 %** | 8.8 % | 19 % | 9e-7 |
| SemiSim SNR whole (dB) | 1.7 | **8.4** | 4.9 | 6.5 | 99 % | 2e-13 |
| SemiSim SNR frontal (dB) | −2.5 | **4.3** | 1.0 | 2.4 | 99 % | 2e-13 |

Klados test SNR whole (original mixture / physics mixtures), folds 0–4:
GAN 5.5/8.5, 6.5/7.2, 6.9/9.3, 9.0/9.3, 8.7/7.8 · no-GAN 6.2/8.9, 7.1/7.0, 7.3/9.0, 9.7/9.2, 9.3/8.2.

**No-GAN wins only:** original-Klados SNR by ~0.5 dB (physics mixtures: a tie) and rest change.

### Why (found in code and training history)
1. Best epoch picked by Klados score only: the GAN's benefit (OSF) was invisible to the picker, its cost was visible.
2. GAN switched on at epoch 30–45; early stopping often stopped around 50 (fold 1 kept epoch 32, GAN 13 % on).
3. Judges barely learned (hinge loss 3.2–3.4 out of 4 = near guessing).
4. Judges never checked rest trials, so nothing in the GAN punished touching calm EEG.
5. Klados mixing is unphysiological; the GAN learns real-head patterns from OSF and pays a small price on Klados.
Fold 1 (GAN almost off) still beat no-GAN on OSF, so the domain judge carries much of the gain.

### v5.1 fixes (running now on all 3 accounts, 2 seeds each)
- Best epoch chosen on ½ Klados validation + ½ SemiSim of 3 OSF participants held out from everything else.
- GAN ramps in over epochs 5–15; no run stops before epoch 40.
- Judges also see cleaned rest trials; 2 judge updates per generator update.
- Arms: A = GAN with judge weight 0.05 and 0.2 (pre-registered: choose by validation, not test); C = no-GAN;
  B = domain-judge-only and strict.
- Code: `experiments/super_frontal_v5/sf5_train_stage.py`; log: `experiments/super_frontal_v5/KAGGLE.md`.

---

## 7. The key finding: v4 beats v5 on the same OSF people

Same 7 OSF test participants (v3 split "test"), frontal |corr| with evaluation EOG, lower = better.
Source: `experiments/super_frontal_v5/VMD_ROLE.md`.

| | Horizontal | Vertical | Blink | Rest changed |
|---|---|---|---|---|
| Raw | .386 | .462 | .923 | 0 |
| v4 full (per-channel VMD + EOG teacher + GAN) | .141 | .354 | .252 | 1.2 % |
| **v4 no-GAN** | **.090** | **.343** | **.185** | 1.4 % |
| v4 filterbank instead of VMD | .201 | .394 | .349 | 0.8 % |
| v5 GAN | .218 | .423 | .328 | 3.4 % |
| v5 no-GAN | .361 | .431 | .784 | 4.3 % |

Klados SNR: v4 ≈ 12.8 dB whole vs v5 ≈ 7.3 dB. SemiSim: v4 8.6 dB vs v5 8.0–8.4 dB.

Caveats: v4 scored block-2 trials only and its rest change is whole-head (v5: frontal). v4 also had OSF supervision
(SemiSim training + EOG teacher on 17 OSF training people); v5 X1 had none.
Meaning: per-channel VMD with ground-truth-style supervision did better; VMD beat a plain filterbank on real data;
in v4 the GAN did **not** help (its judges looked at data that already had answers).

---

## 8. Real EOG instead of the estimated eye signal (oracle test, done)

Mean over 5 folds, OSF test half. Source: `experiments/super_frontal_v5/results/oracle/`.

| Setup | Leftover H / V / blink | Rest changed | SemiSim |
|---|---|---|---|
| Our model, estimated eye signal | .200 / .405 / .307 | 6.0 % | 8.1 dB |
| Same trained model fed real EOG | .228 / .324 / .537 | 4.8 % | 8.0 dB |
| Plain real-EOG regression | .108 / .120 / .097 | **27.1 %** | (circular) |

- The estimated eye signal is already close to the real one (earlier check: VEOG R² 0.96, HEOG 0.80).
- Feeding real EOG to our trained model helps vertical, hurts blink (it was trained on estimated signals).
- Real-EOG regression removes the most eye, but changes 27 % of calm EEG: EOG electrodes carry brain signal.
- So the hard part is **when and how much to subtract**, not estimating the eye.

---

## 9. Other people's models (open weights) — to run on OSF

Source: `experiments/super_frontal_v5/OPEN_MODELS.md`. A Kaggle probe (`padmajapaladugu/sf5-open-models-probe`)
is downloading them and recording each one's expected input.

| Model | Type | Artifacts | Trained on (how "clean" was made) | Licence | Note |
|---|---|---|---|---|---|
| EEGANet | GAN | eye | **OSF itself** (Kobler), BCI IV-2b, GigaDB | none | may have seen our test people |
| EEGOAR-Net | U-Net, any montage | eye | copies SGEYESUB (OSF authors' method), likely OSF | MIT | likely seen OSF |
| ART | transformer | all | ICA-made pairs, 30 ch, 256 Hz | none | needs 30-ch mapping |
| IC-U-Net (+ ++, attention) | U-Net | all | same ICA pairs | none | same |
| GCTNet | GAN-guided CNN-transformer | all | same lab, ICA pairs | none | same |
| DuoCL, 1D-ResCNN | CNN-LSTM / residual CNN | all | same lab | none | same |
| CLEEGN | CNN | all | ASR-cleaned, one dataset | GPL-3 | montage-specific |
| CLEAN | transformer, any montage/fs | all | hospital EEG (TUH), ICA targets | MIT | |
| FemtoEOGClean | tiny CNNs | eye | not yet identified | Apache-2.0 | |

Lesson: **no published model has true ground truth on real data**; they all build targets with ICA, ASR or EOG
methods ("different ground truths"). We can do the same with OSF SemiSim and the EOG teacher.

Literature on learning without paired ground truth (from PubMed): most EEG GANs train on semi-synthetic pairs
(AR-WGAN [doi](https://doi.org/10.1109/TNSRE.2023.3309815), MSCGRU [doi](https://doi.org/10.1016/j.neuroscience.2025.02.035),
nested GAN [doi](https://doi.org/10.1088/2057-1976/ae1a8c), GAN vs WGAN-GP [doi](https://doi.org/10.3389/fnhum.2025.1583342));
an unpaired GAN for heartbeat artifacts in EEG-fMRI ([doi](https://doi.org/10.1016/j.jneumeth.2022.109498));
an unsupervised β-VAE ([doi](https://doi.org/10.1109/EMBC53108.2024.10782962)). Outside EEG: domain-adversarial
training (DANN, Ganin 2016) and CycleGAN (Zhu 2017) — from memory, not this search. No paper found doing exactly
ours (supervised on one dataset, label-free adaptation to another, for eye artifacts).

---

## 10. VMD: what it does here, VMD vs ICA, VME-GMETV

- **VMD** splits one signal into a few modes, each around its own centre frequency. Per channel, per short window.
- **It does not tell which eye movement it is.** Direction comes from the spatial pattern
  (lateral: F7 and F8 opposite signs; vertical/blink: front vs back).
- **It tells where in frequency the eye is.** Eye energy sits mostly in mode 1; blinks spread into modes 2–3
  (v4 teacher statistics). So correction can be band- and moment-specific.
- **ICA** needs many channels and minutes of data, a component picker (human or ICLabel), assumes fixed mixing,
  and removes whole components, including any brain signal inside them.
- **VME-GMETV** (single channel, [doi](https://doi.org/10.1016/j.bspc.2023.105622)): VME pulls one mode centred at
  0 Hz (the eye band); GMETV (total-variation denoising) estimates the step/bump-shaped eye waveform inside it; only
  that is subtracted, the rest of the band (brain delta) stays. Lesson: VMD finds the band; a **shape rule** separates
  eye from brain inside the band.
- On OSF real, VME-GMETV removes eye well (.04/.13/.35) but changes 30 % of rest EEG.

### Baselines measured in v4 (`experiments/super_frontal_v4/KAGGLE.md`)
| Method | Klados whole/frontal dB | OSF real H/V/blink | Rest changed |
|---|---|---|---|
| raw | 3.5 / −0.1 | .35/.46/.93 | 0 |
| ASR cutoff 10 | 6.0 / 2.8 | .26/.33/.28 | 27 % |
| SVMD-FCM | – | .17/.32/.33 | 31 % |
| VME-GMETV | 7.4 / 4.2 | .04/.13/.35 | 30 % |

---

## 11. Proposal on the table: v6 (not decided)

1. **Core = v4's per-channel VMD:** for each frontal channel, each mode, each moment, remove only the eye part.
2. **Shape term (from GMETV):** the removed part must look like an eye waveform (steps, bumps).
3. **Spatial input from v5:** the virtual HEOG/VEOG tell the network which movement it is.
4. **Ground truth:** Klados + physics mixtures + OSF SemiSim + EOG teacher on OSF training people (EOG at training only).
5. **The v5.1 GAN** (judges on real OSF, rest checks, fair epoch choice) instead of v4's GAN.
6. **Network options:** U-Net or TCN with an attention block in the middle; Swin-style 1-D transformer possible but
   data is small; most novel: unrolling the VMD/GMETV maths into learnable layers. Mamba ruled out (custom CUDA).

Ablations the paper needs regardless: VMD off, GAN off, each judge off, SemiSim training off, teacher off.

---

## 12. Open questions to settle in the study chat

1. Protocol: strict cross-dataset (train Klados only) or allow OSF training people's EOG/SemiSim as supervision
   (v4 style)? v4's numbers say supervision helps a lot.
2. v6 core: per-channel VMD (v4) vs eye-signal VMD (v5) vs both.
3. How to treat EEGANet/EEGOAR-Net, which were likely trained on OSF.
4. Whether to merge D_quiet and D_spec into one judge (test it).
5. The 1 % rest-change target: v4 met it, v5 does not yet.

---

## 13. What is running right now (15 Dec)

| Kaggle kernel | Account | What |
|---|---|---|
| `satyapaladugu/sf5-train` v3 | A GPU | v5.1 GAN, judge weight .05 and .2, seeds 0/1 |
| `padmajapaladugu/sf5-train-c` v3 | C GPU | v5.1 no-GAN, seeds 0/1 |
| `satyapaladuguplus/sf5-train-b` v3 | B GPU | v5.1 domain-judge-only and strict, seeds 0/1 |
| `padmajapaladugu/sf5-open-models-probe` v1 | C CPU | fetches open models, records their inputs |
| `satyapaladugu/sf5-oracle-eog` v1 | A CPU | done (section 8) |

---

## 14. File map

| What | Where (under `Lateral Eye Dataset/VMD_EOG_Removal/`) |
|---|---|
| v5 design decisions | `experiments/super_frontal_v5/ADR-003_v5_signals_architecture.md` |
| v5 code | `experiments/super_frontal_v5/` (`sf_linear.py`, `sf5_prep_stage.py`, `sf5_train_stage.py`, `sf5_oracle_eval.py`, `open_models_probe.py`, `build_kaggle_v5.py`) |
| v5 run log and results | `experiments/super_frontal_v5/KAGGLE.md`, `results/` |
| v5 signal checks | `experiments/super_frontal_v5/checks/RESULTS.md` |
| VMD across versions, v4 vs v5 | `experiments/super_frontal_v5/VMD_ROLE.md` |
| Open models | `experiments/super_frontal_v5/OPEN_MODELS.md` |
| v4 design, log, results | `experiments/super_frontal_v4/` (`ADR-001_v4_architecture.md`, `KAGGLE.md`, `results/`) |
| Faculty report | `docs/mentor/` |
| Earlier six-method comparison (EEGOAR-Net, BandRouteNet adapted on Klados) | `docs/FRONTAL_SIX_METHODS.md` |

## 15. Glossary
- **EOG**: electrodes around the eyes; HEOG = horizontal, VEOG = vertical.
- **Virtual / estimated EOG**: eye signals computed from EEG only (step 1).
- **Â (lead field)**: how much of each eye signal appears on each electrode.
- **VMD**: variational mode decomposition; splits a signal into a few frequency-centred modes (K modes, α = bandwidth control).
- **ASR**: artifact subspace reconstruction; flags/cleans unusual bursts against calm calibration data.
- **GAN**: generator (the cleaner) trained against discriminators (judges).
- **SemiSim**: real rest EEG + the person's own eye field, so the clean answer is approximately known.
- **Rest change**: how much a method changes rest trials (should be ~0).
- **|corr| with EOG**: how much eye signal is left in frontal channels (lower = better).
- **X1**: train on Klados, GAN adapts on unlabeled EEG of one OSF half, test on the other half.
