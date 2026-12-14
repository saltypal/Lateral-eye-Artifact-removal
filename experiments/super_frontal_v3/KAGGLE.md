# Super Frontal v3: Kaggle run log (account A)

Every kernel embeds a hashed source snapshot built by `build_kaggle_v3.py`. `kaggle/build.json` describes the latest build; earlier pushed builds are kept as `kaggle/build_<build>_pushed.json`.

| Date | Kernel | Stage | Build / source sha | Inputs | Status |
|---|---|---|---|---|---|
| 11 Dec 2026 | `satyapaladugu/sf3-osf-prep` v1 | E2: OSF 19-ch contract, VMD of every trial, OSF-SemiSim, participant split | 20261211T180202Z / 78bbef03… | dataset `lateral-eye-complete-dataset` (Dataset1_OSF) | **complete** (1,644 s). 30 sessions readable (2 lack FDT files); 1,411 real trials; 1,359 OSF-SemiSim windows; VMD cap hits 507 of ≈ 70k decompositions (0.7%). Split by participant 17/3/7 (sessions 20/3/7); test participants p01, p04, p12, p18, p21, p23, p24. Logs and JSON in `results/osf_prep/` |
| 11 Dec 2026 | `satyapaladugu/sf3-teacher-klados` v1 | E3 Klados: regional VMD-ASR grid, per-fold selection, teacher streams | 20261211T180202Z / 78bbef03… | dataset (klados) + kernel `vmd-mode-gan-vmd-stage` (fold caches) | pushed, running |
| 12 Dec 2026 | `satyapaladugu/sf3-teacher-osf` v1 | E3 OSF: grid on real OSF + OSF-SemiSim, H1, OSF teacher streams | 20261211T181003Z / 61844633… | kernel `sf3-osf-prep` | pushed after E2 finished, running |

## Local smoke tests (laptop, a few minutes in total)
All three stages passed end to end on tiny inputs: 1–2 recordings or sessions, 2 trials per condition, a reduced grid, coarse calibration steps.
- `tv.py`: matches a reference TV solver to 3e-15.
- Klados stage: the synthetic-window replay check passed, and teacher streams are non-zero with κ in [0, 0.98].
- OSF prep: the FP1/FP2 mask is correct. The horizontal topography has opposite signs at F7 and F8.
- OSF teacher stage: writes metrics and streams.

The tiny-run numbers (1 recording, 3 windows) are not results.

## Implementation notes
- meegkit computes one covariance per `transform()` call. The teacher therefore feeds each window in 32-sample chunks, with a covariance memory equal to the ASR window. Before each window it primes the filter state and memory on the time-reversed start of that window.
- The ASR window is 1.0 s for mode 1 (about 1 Hz, so one window must hold at least one cycle) and 0.5 s for the broadband signal and mode 2.
- Each (recording or session, region, stream) is calibrated once (EEGLAB `clean_windows` + `asr_calibrate` maths). Thresholds for each cutoff are derived from that single calibration.
- The E1 meegkit rows in the journal passed whole 8 s trials as single blocks. They are not comparable with E3, which uses chunked processing.

## Overnight chain (started 12 Dec 2026, 00:25)
`overnight_chain.sh` runs on the laptop in the background and only polls status every 10 minutes. It does three things in order:
1. Waits for both teacher kernels.
2. Pushes `sf3-eval-inputs` (CPU: teacher on clean inputs + probe inputs for the neural-loss tests) and waits for it.
3. Pushes `sf3-student-gan` (GPU T4×2, build 20261211T185443Z).

The student kernel runs 6,000 steps per run with an 11 h budget. Arm order: full, no_gt, no_gan, filterbank × 5 folds, then lite and no_dart. Runs not finished in the budget need a second push.

Any ERROR stops the chain without retrying. Downloads are JSON and logs only (metered connection). Progress is in `results/overnight_chain.log`.

The student code passed a CPU smoke test for all 6 arms on tiny data: training, validation, Klados and OSF test metrics, clean-input change, and probes.
