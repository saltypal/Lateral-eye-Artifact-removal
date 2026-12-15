# Super Frontal v6 — build checklist

Method: `ADR-005_v6_final_method.md` (accepted 15 Dec 2026). Tick items as they land; each item says **where it runs**
and **when it is done**. Rules for every step: Kaggle-only compute; commit + push before building notebooks (they
`git clone` the commit); download only JSON/logs; no Claude attribution in commits.

---

## Phase 0 — Decisions (all settled)

- [x] Regional design: frontal VMD + templates, back asrpy only, one model
- [x] VMD = `vmdpy` package; templates from vmdpy's own filters at vmdpy's centres (ADR-005 §5.1, §5.3)
- [x] Templates kept (not masks); one ρ per channel × mode × direction × event (§5.4)
- [x] One gate from a frozen CNN-LSTM; θ chosen so SF-Gate rest change ≤ 0.5 % (§7)
- [x] Two judges: D_eog (HEOG/VEOG) and D_calm (CNN-LSTM) (§9)
- [x] Physics mixtures also use OSF training participants' EOG (§1)
- [x] Stage 1 (ground truth only) → Stage 2 (+ OSF, judges) (§12)
- [x] Higuchi FD, probe retention, neural gain = measured only, never trained on
- [ ] **Waiting on v5.1** (already running on Kaggle; see `../super_frontal_v5/KAGGLE.md`): λ_adv winner (.05 vs .2) and
      whether the domain-only arm shows a real gain (if yes, D_dom may come back as a 3rd judge). Default if not back
      in time: λ_adv = 0.1, no D_dom.

## Phase 1 — Repo and environment

- [ ] `experiments/super_frontal_v6/` holds all new code; copy-free reuse via `sys.path` like v5.
- [ ] `requirements_v6.txt`: `vmdpy==0.2`, `pysdkit` (baselines SVMD/VME only), `pymatreader` (OSF .mat v7.3; v5 crashed
      without it), torch, scipy, sklearn, numpy. asrpy = the vendored asrpy 0.0.8 in `../super_frontal_v5/asrpy/`
      (unchanged numerics, numpy-2 fix only). Kaggle cell: `pip install` from the file; if a kernel has no internet,
      vendor vmdpy's single file unmodified with its licence, like asrpy.
- [ ] `build_kaggle_v6.py` from `build_kaggle_v5.py` (same git-clone setup, accounts A/B/C, dataset
      `satyapaladugu/lateral-eye-complete-dataset`).
- [ ] `KAGGLE.md` run log started.

## Phase 2 — Core modules (CPU; unit tests run in a Kaggle CPU kernel)

| # | File | What | Reuse | Done when |
|---|---|---|---|---|
| 2.1 | `common6.py` | channel names, regions F/M/P, pre-processing (0.5–40 Hz sosfiltfilt order 4, average ref), 8 s windows, overlap-add | v5 `NAMES19`, `BP` | pre-processing of one OSF session and one Klados recording matches v5 caches (rel. diff < 1e-6) |
| 2.2 | `folds_v6.py` → `osf_folds_v6.json` | 5 participant folds for OSF (27 people; same person's sessions together; seed 2026), 3 validation participants per fold; Klados grouped folds paired by index | `../super_frontal_v5/klados_folds.py` | every participant tested exactly once; no participant in two roles within a fold (asserted) |
| 2.3 | `vmd_templates.py` | `run_vmd(x)` → vmdpy on unit-RMS window, centres `omega[-1]`, sorted; `mode_filters(centres, alpha, n)` product form H_k = P_¬k/Z, H_rem = P/Z on vmdpy's mirrored grid; `apply_filters(sig, H)` (mirror, FFT, filter on \|f\|, crop); `templates(A, e_hat, H)` | `vmdpy.VMD` | **test 1:** filters on the window reproduce vmdpy's `u` (rel. err < 1e-3 of ‖x‖) on ≥ 99 % of converged windows; **test 2:** Σ streams = x (< 1e-10); **test 3:** Σ_k templates = Â·ê; count of windows at vmdpy's 500-iteration cap reported |
| 2.4 | `eye_estimate.py` | SF-Linear fit/apply with cross-fitting halves (OSF block 1↔2, else chronological halves; Klados per recording) | `../super_frontal_v5/sf_linear.py` unchanged | R² of ê vs real EOG on OSF ≈ v5 (HEOG ~0.80, VEOG ~0.96) |
| 2.5 | `labels_v6.py` | EOG event labeller (band-pass, 3 × MAD of rest, drop < 50 ms, pad ±100 ms); κ vs `ARTIFACTCLASSES` | `src/eog_clean/data.py` (`artifact_classes`) | κ per class written to JSON; label fraction on rest trials < 10 % |
| 2.6 | `physics_v6.py` | physics mixtures: Klados clean + `physio_lead_field` × eye source (Klados EOG or fold-train OSF EOG segments); FP1/FP2 dropped p = 0.5; 10 per recording (5 + 5) | `physio_lead_field` in `sf5_prep_stage.py` | OSF EOG segments drawn only from the fold's training participants (asserted) |
| 2.7 | `teacher_v6.py` | per participant × channel × stream × direction least-squares β of mode on H_k(BP(EOG_d)) over labelled events; keep where above calm floor | idea of `../super_frontal_v4/eog_teacher_stage.py` | β table JSON per fold; teacher-target SNR on physics mixtures reported |
| 2.8 | `asr_v6.py` | asrpy on all channels, cutoff 10 (5, 20 rows); cross-fitted calibration from detector-quiet samples ≥ 60 s, else population; Klados population | `asr_calibrate/asr_process` as in `sf5_prep_stage.asr_score` | calibration source (cross-fitted / population) logged per session; back rest change of plain asrpy-10 reported (v4 saw ~0.8 % with a different ASR) |

## Phase 3 — Stage 0 on Kaggle (per fold)

- [ ] 3.1 `cache_stage.py` (CPU, A/B/C in parallel): per session / recording → memory-mapped npz: pre-processed x, streams,
      centres, templates, ê, Â, ASR(x), labels; EOG and clean EEG stored for training/scoring only. Physics mixtures for
      each fold. *Done:* all 30 OSF sessions + 53 Klados recordings + mixtures cached; size and timing logged.
- [ ] 3.2 `mode_study.py` (CPU): per class × frontal channel × stream: energy vs calm, centre shift, \|corr\| with BP(EOG),
      Higuchi FD, F7/F8 sign of mode 1 → `mode_study.json`. *Done:* JSON downloaded; figures drawn locally; one cheap
      agent checks each figure against its JSON.
- [ ] 3.3 `detector_v6.py` (small GPU): CNN-LSTM per fold on OSF-train + physics; gate post-processing; θ rule
      (smallest θ with SF-Gate rest change ≤ 0.5 % on validation participants). Also the raw / fixed-filterbank / VMD
      input variants for the VMD figure. *Done:* per fold AUROC, event-F1, κ, θ in JSON; detectors frozen and saved.

## Phase 4 — First results without any GAN (milestone; a publishable floor)

- [ ] 4.1 `baselines_v6.py` (CPU): raw · asrpy 5/10/20 (**asrpy, not v4's meegkit BlockASR**) · gated asrpy · SVMD-FCM ·
      VME-GMETV · gated VME-GMETV (`src/eog_clean/paper_methods.py`, pysdkit) · **SF-Gate** (ρ ≡ 1).
- [ ] 4.2 `score_v6.py` (CPU): every metric in ADR-005 §11/§13, one scorer for all rows; reuse
      `../super_frontal_v3/metrics.py` (`clean_input_change`, `probe_retention`, `eye_decodability`, `snr_db`,
      `neural_loss_report`, `cliffs_delta`, `bootstrap_ci`) and `paper_methods.higuchi_dimension` (kmax 8).
      *Done:* table of all rows on all 27 OSF participants + Klados + physics; SF-Gate rest change ≤ 1 %.
- [ ] 4.3 Look at SF-Gate vs baselines before building the generator (if SF-Gate already beats v4 on RF, the paper has a floor).

## Phase 5 — Generator, judges, training code

- [ ] 5.1 `model_v6.py`: token inputs (frontal 5 streams + 10 templates + FiLM; back x_b + ASR(x)_b; globals), encoder A
      (CNN U-Net, width 32, 3 down-samplings, cross-token attention per scale), encoder B (Swin-1D: patch 8, window 32,
      shifted, 3 stages × 2 blocks, params within 10 % of A), heads ρ = 2·sigmoid, w_M, w_P; per-event averaging of ρ;
      fixed removal formulas. *Done:* ρ ≡ 1 reproduces SF-Gate exactly; gate = 0 → output = input exactly (tests).
- [ ] 5.2 `judges_v6.py`: D_eog (1-D CNN regressor, explained-power loss with calm floor), D_calm (CNN-LSTM, candidate +
      same-person calm reference, waveform + log-spectrogram views, spectral norm on conv/linear, R1). Disjoint calm
      halves for real vs fake (asserted).
- [ ] 5.3 `train_v6.py`: Stage 1 (GT losses) → Stage 2 (+ teacher, rest hinge, judges; ramp epochs 5–15, 2 judge steps,
      ≥ 40 epochs, EMA); selection score on validation only; flags for arms: `--encoder swin`, `--filterbank`,
      `--gate off`, `--adv 0`, `--teacher 0`; saves test outputs for the scorer (not the model in the scorer's loop).
- [ ] 5.4 `cnnlstm_baseline.py`: plain CNN-LSTM denoiser (Klados + physics) and the same with the OSF recipe (teacher +
      rest hinge).
- [ ] 5.5 Smoke run on Kaggle: fold 0, 3 epochs, both stages. *Done:* losses finite, judges' losses move off chance,
      outputs scored by `score_v6.py`.

## Phase 6 — Pre-registration, then the runs

- [ ] 6.1 `PREREG_V6.json`: θ rule, λ_adv, selection score, primary endpoints P1–P3, Holm m = 7, H-VMD, targets;
      commit and record its SHA-256 in `KAGGLE.md` **before any test scoring of a trained model**.
- [ ] 6.2 Runs (≈ 50 GPU runs ≈ 45 GPU-h; accounts A/B/C; T4×2):

| Arm | Folds × seeds | Runs |
|---|---|---|
| detector | 5 × 1 | 5 (small) |
| main CNN U-Net (Stage 1 → 2) | 5 × 2 | 10 |
| Swin-1D arm | 5 × 1 | 5 |
| ablation: fixed filterbank (H-VMD) | 5 × 1 | 5 |
| ablation: gate off | 5 × 1 | 5 |
| ablation: GAN off | 5 × 1 | 5 |
| ablation: teacher off | 5 × 1 | 5 |
| CNN-LSTM plain / OSF recipe | 5 × 1 × 2 | 10 |

- [ ] 6.3 Open-weight models run unchanged (`../super_frontal_v5/open_models_probe.py`), EEGANet / EEGOAR-Net flagged.
- [ ] 6.4 Encoder choice (A vs B) by mean validation score over folds (pre-registered), not by test.

## Phase 7 — Scoring and statistics (CPU)

- [ ] 7.1 Score every row with `score_v6.py`; JSON only downloaded.
- [ ] 7.2 Statistics: Wilcoxon per participant (n = 27), Holm m = 7, Cliff's δ, bootstrap CIs; H-VMD test.
- [ ] 7.3 Robustness (no training): noise, dropped channels, amplitude ×0.5–×2, 50 Hz line.
- [ ] 7.4 Honest checks written down: RF floors per participant; θ per fold; vmdpy cap count; SF-Linear fallbacks; T3/T4
      horizontal leftover at the back.

## Phase 8 — Paper assets

- [ ] 8.1 Figures from JSON: method diagram, VMD mode study, detector raw-vs-VMD, example cleanings (blink, saccade, rest),
      main table, ablation table, HFD and probe plots.
- [ ] 8.2 Related work from ADR-005 §17 (state clearly how we differ from Shaikh et al. 2026).
- [ ] 8.3 Later: ONNX export of detector + generator; MATLAB uses the original `VMD.m` (vmdpy is its port) + the filter
      formula; check MATLAB vs Python outputs on 10 windows.

---

## Hand-off prompt for the implementation chat

> Implement Super Frontal v6 in `Lateral Eye Dataset/VMD_EOG_Removal/experiments/super_frontal_v6/`, following
> `ADR-005_v6_final_method.md` exactly and ticking `CHECKLIST_V6.md` phase by phase (start at Phase 1). Constraints:
> EEG only at inference; VMD only via the `vmdpy` package (templates = vmdpy's own filters at vmdpy's centres, verified by
> the unit test in 2.3); asrpy for all ASR; Kaggle-only compute (commit + push first, notebooks clone the commit; download
> JSON/logs only, the connection is metered); no Claude co-author or attribution lines in commits. Stop and report after
> Phase 4 (first results without a GAN) before building the generator.
