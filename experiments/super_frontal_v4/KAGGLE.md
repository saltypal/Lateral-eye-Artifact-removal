# Super Frontal v4 — Kaggle run log

Build: `python build_kaggle_v4.py` (hashed source snapshot in each notebook; receipts in `kaggle/build_*.json`).
The background chain `chain_v4.sh` (log `results/chain_v4.log`) polls every 15 min, downloads JSON/log only.

| Kernel | Account | Machine | Inputs | Status |
|---|---|---|---|---|
| sf4-eog-teacher | A | CPU | sf3-osf-prep | **COMPLETE** (250 s), 13 Dec |
| sf4-klados-cache | A | CPU | dataset | **COMPLETE** (~2 h; 24 subject groups; folds 35–37 train / 6 val / 10–12 test; 50 % lateralised windows) |
| sf4-autovmd | A (moved: B still gets 403 on the dataset, push on B failed) | CPU | dataset | running (pushed 13 Dec 22:49 IST) |
| sf4-train-main (full, no_teacher × 5 folds) | A | GPU T4×2, one process per GPU | klados cache, osf prep, eog teacher | pushed by chain after the cache |
| sf4-train-ablate (no_gan, filterbank × 5 folds) | A | GPU | same | pushed by chain after train-main |

## EOG teacher results (sf4-eog-teacher, medians over sessions)
- Back ASR cutoff (rest change ≤ 2 %, train+val): **10** (rest change 0.8 %; cutoff 5 = 7.1 %; ≥ 20 does nothing).
- Teacher rest-trial change: 0.0 (the event gate is off at rest).
- Train sessions, frontal |corr| raw → teacher (rest floor): horizontal/HEOG 0.30 → 0.09 (0.16); vertical/VEOG 0.44 → 0.23 (0.37); blink/VEOG 0.94 → 0.18 (0.37).
- Active frontal streams (train, 20 sessions × ≤5 channels): mode 1: 95, mode 2: 67, mode 3: 68, mode 4: 16, remainder: 16 → blinks/vertical need modes 2–3, as predicted.
- Caveat: on test sessions the teacher removes less of the blink (0.92 → 0.65); the teacher is only used on train/val sessions, but this is to be checked.
- OSF-SemiSim (sanity): frontal −8.3 → 5.7 dB (train).

## Local smoke tests (13 Dec, seconds each)
OSF prep (2 sessions, 3 trials/condition), teacher, AutoVMD (2-setting grid), Klados cache (2 recordings/split), student (6 steps, both arms, two-worker path): all pass; flat Kaggle layout imports checked.

Chain restarted 13 Dec 22:51 IST (detached, `nohup setsid`): waits for AutoVMD → stops if K/α change, else pushes sf4-train-main, then sf4-train-ablate.
- 13 Dec 23:00 IST: account B can now read the dataset (share worked). sf4-autovmd v2 pushed on B and running: an independent replicate of A's AutoVMD (same code, deterministic); the chain uses A's result.
- 14 Dec 00:15 IST: AutoVMD (A) chose K=3, alpha=500 under the pre-registered rule (concentration 0.954 vs 0.900). Chain stopped before GPU by design. Caches must be rebuilt for K=3 (needs student N_STREAMS 5→4 change); awaiting user decision. Baselines (B) failed: eog_clean/paper_methods.py was not in the kernel source; fixed and re-pushed.

## Decision 14 Dec (user approved): keep K=4, alpha=2000; averaged EOG threshold
- AutoVMD's coded rule picked K=3/α=500 (concentration 0.954 vs 0.900). That score favours fewer, wider modes: the eye mode at 3/500 also carries 51 % of resting-EEG energy, against 42 % at 4/2000.
- Adding the brain-cost check that REPLAN §4.4 intended ("best eye/brain separation with no more brain cost, still stable") keeps 4/2000:
  - 3/4000 fails on residual (0.073);
  - K 8–12 fail on non-convergence (20–37 % of runs).
- **Post-hoc change:** the paper must disclose it and report 3/500 as a sensitivity row.
- EOG teacher threshold, old → new:
  - old: per-session R2_eye − R2_rest ≥ 0.05;
  - new: R2_eye > mean + 2 SD of the rest R2 **averaged over the 20 training sessions**, per channel × stream (`rest_floor.json`).
  - This corrects 354 of 851 channel-streams on train + val, against 552 before.
  - The same floor is the "truly removed" line in evaluation.
- Teacher rerun on A; the chain then pushes GPU training.

### sf4-train-main (A, COMPLETE 14 Dec, ~4.4 h)
Klados test SNR (dB, whole / frontal), full vs no_teacher, folds 0-4:
full 12.54/9.40, 6.90/4.69, 13.50/11.00, 16.83/14.27, 14.38/11.47 (mean whole 12.83)
no_teacher 12.44/9.27, 6.74/4.57, 13.55/11.07, 16.76/14.17, 14.11/11.12 (mean whole 12.72)
Teacher adds ~+0.1 dB on Klados (expected small: teacher targets real OSF data); OSF-real effect judged in job 7. Logs in results/train_main/.

### sf4-baselines v2 (B, COMPLETE) — results/baselines/
Klados SNR whole/frontal: raw 3.5/-0.1, ASR10 6.0/2.8, ASR20 4.7/1.2, ASR-back10 3.4/-0.1 (student ~12.8/10.2).
OSF-SemiSim whole/frontal: raw -3.4/-7.4, ASR10 4.6/1.5; SVMD-FCM 1.5/0.9.
OSF real frontal |corr| H/V/blink: raw .35/.46/.93, ASR10 .26/.33/.28 (rest change .27), SVMD-FCM .17/.32/.33 (rest change .31).
vme_gmetv_front FAILED: missing module condat_tv -> needs pip pkg + rerun of that method only.
### sf4-student-extra pushed (A CPU, 14 Dec 09:59) — job 7; inputs sf3-osf-prep + sf4-train-main.

### sf4-student-extra (A, COMPLETE 14 Dec) — results/student_extra/
OSF real test, frontal, median |corr| of VMD streams [m1..m4, rem] with EOG, input -> full / no_teacher:
blink-VEOG mode1 0.83 -> 0.37 / 0.68 (teacher halves blink residual); mode2 0.52 -> 0.02 / 0.03
horizontal-HEOG mode1 0.43 -> 0.22 / 0.22; vertical-VEOG mode1 0.59 -> 0.51 / 0.50 (vertical barely removed)
rest mode1 VEOG 0.57 -> 0.51; spike ratio 1.07 -> 1.03; Higuchi rest change 0.0016 / 0.0021 (tiny).
### sf4-baselines-vme pushed (B CPU, 14 Dec) — VME-GMETV only; condat_tv replaced by in-repo exact Condat TV (max diff 4e-15). First job built from git (commit 7ec538c).
### sf4-baselines-vme (B, COMPLETE, git 7ec538c — git build works) — results/baselines_vme/
VME-GMETV front: Klados SNR whole/frontal 7.4/4.2 (best baseline; student ~12.8/10.2); SemiSim 0.5/-1.4.
OSF real frontal |corr| H/V/blink .04/.13/.35 but rest waveform change .30 (removes brain too).

### sf4-train-ablate (A, COMPLETE 14 Dec) — results/train_ablate/
Mean over 5 folds, Klados whole/frontal | SemiSim whole/frontal | OSF real frontal |corr| blink/horizontal:
full 12.83/10.17 | 8.60/7.06 | .26/.13 ; no_teacher 12.72/10.04 | 8.66/7.23 | .48/.14
no_gan 12.79/10.11 | 8.66/7.31 | .19/.10  -> GAN adds nothing; no-GAN is better on real data
filterbank 12.37/9.67 | 9.16/7.09 | .36/.19 -> VMD +0.5 dB on Klados and clearly better on real data, but -0.6 dB on SemiSim
