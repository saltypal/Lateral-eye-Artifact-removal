# v5 signal-model checks (14 Dec 2026)

All local, seconds to minutes. OSF checks use **train participants only** (osf_split.json); val/test untouched.

## Klados (53 recordings) — `klados_signal_check.py`, `klados_complement_check.py`, `klados_combo_check.py`
- Artifact field x − s: top-2 spatial components = 100% of energy (raw and 0.5–40 Hz). Instantaneous fit to [HEOG, VEOG]: R² = 1.000.
- EOG < 4 Hz: HEOG 99.9%, VEOG 99.7% of energy.
- Brain leakage inside the 2-D eye subspace (0.5–40 Hz): 0.91 × artifact energy.
- Linear, train 40 / test 13, whole/frontal dB: raw 4.16/0.85; projection 4.47/1.28; + complement canceller (±100 ms) 10.65/7.44; + 4 Hz low-pass 11.85/8.62.

## OSF real, 10 train sessions — `osf_signal_check.py`
| | Finding |
|---|---|
| Instantaneous [HEOG, VEOG] explains EEG in eye trials | R² 0.26–0.82 (median ~0.67) |
| + derivatives / ±5 lags | +0.001 / +0.005–0.026 → **mixing is instantaneous; lags unnecessary** |
| GEVD eigenvalues (low band, eye vs rest trials) | 1 dominant (14–97) + 1 moderate (2–14), third at noise floor (~1.5–2.7) → **r = 2 in the low band** |
| EEG-only eye subspace vs EOG-derived B, largest principal angle | naive frontal-energy detection: fails (66–88°) in 4/10; **per-direction detection (F8−F7 lateral, frontal−posterior vertical): ≤ 19° in 8/10**, fails in p07 (66°, weak second eigenvalue 2.1) and p08 (25°) |
| F7/F8 HEOG weights | opposite signs in 10/10 (F7 −0.41…−0.52, F8 +0.21…+0.30); Klados is symmetric |

## OSF-SemiSim, same 10 train sessions — `osf_semisim_linear_check.py`
Fully per-recording, EEG-only, **no training data at all** (subspace from the session's own EEG; leakage canceller fitted on the session's own quiet trials). Whole / frontal / middle / posterior SNR dB, mean of 10 sessions:

| Pipeline | Whole | Frontal | Middle | Posterior |
|---|---|---|---|---|
| Raw | 3.05 | −1.33 | 5.55 | 11.26 |
| Projection | 8.63 | 4.12 | 11.47 | 16.91 |
| **+ self-calibrated canceller** | **9.94** | **5.53** | **12.56** | **17.68** |
| + 4 Hz low-pass | 9.30 | 5.02 | 11.62 | 16.79 |

- The core transfers across datasets by construction (nothing is learned from another dataset): +6.9 dB whole, +6.9 dB frontal.
- A fixed 4 Hz low-pass **hurts** on OSF (helps on Klados): real eye sources have sharper edges → the temporal prior must be learned, not a fixed filter.
- Context only (different participants/protocol): v4 on OSF-SemiSim test participants 8.6 / 7.1 dB from raw −3.4 / −7.4.

## Red-team review (fresh-context reviewer, 14 Dec)
Verdict: adopt the signal model, reject the first X1 architecture. Main points accepted: Klados-trained spatial parts cannot
transfer (one fixed, symmetric B); "preservation by construction" fails without a time gate (brain energy inside the
eye subspace); the Klados linear numbers above are oracle upper bounds (true subspace incl. test, supervised canceller,
random split); n = 7 test participants cannot pass Holm against 6 baselines.

## E2: SF-Linear on Klados, per recording, EEG-only — `e2_klados_sflinear.py`
| | Whole | Frontal | Middle | Posterior |
|---|---|---|---|---|
| 17 ch raw | 8.30 | 4.31 | 11.60 | 17.14 |
| 17 ch SF-Linear gated | 7.63 | 4.39 | 9.91 | 13.18 |
| 19 ch raw | 3.83 | 0.35 | 11.60 | 17.14 |
| 19 ch SF-Linear gated | 5.92 | 2.96 | 10.64 | 13.94 |
- **Fails on Klados.** Eye-subspace angle to the true B: median 75° (one direction found at 4°, the other lost).
- Cause (`e2_diag`): Klados B is left/right symmetric for both columns (HEOG F7 = F8 = 0.22, FP1 = FP2 = 0.05; VEOG FP1 = FP2 = 0.47). A real horizontal movement gives opposite F7/F8 polarity (OSF: 10/10 sessions). Physiology-based detection (F8 − F7) therefore sees no horizontal signal on Klados; even oracle EOG segmentation leaves 25°.
- Without FP1/FP2, raw Klados is already 8.3 dB: most Klados artifact energy sits on FP1/FP2.

## E1: SF-Linear on OSF real, 10 train sessions — `e1_osf_sflinear.py` (medians)
| | Horizontal–HEOG | Vertical–VEOG | Blink–VEOG | Rest change frontal / whole |
|---|---|---|---|---|
| Raw | 0.351 | 0.523 | 0.962 | 0 / 0 |
| Ungated | 0.112 | 0.283 | 0.063 | **0.523 / 0.322** |
| Gated (3× quiet envelope) | 0.315 | 0.491 | 0.179 | **0.000 / 0.000** |
- Confirms the reviewer: ungated projection removes eyes well but also half of frontal rest EEG. The hand-made gate preserves rest perfectly but misses sustained saccade offsets → the time decision must be learned.
- Complement low-band energy during eye trials vs rest: horizontal 0.94×, vertical 1.09×, blink 1.26× → only a small eyelid field escapes the 2-D subspace; the premise holds.
- OSF EOG energy < 4 Hz: 83–94% in eye trials (Klados 99.8%) → no fixed low-pass prior.
- Context (OSF test participants, other protocol): VME-GMETV .04/.13/.35 with 30% rest change; ASR-10 .26/.33/.28 with 27%; v4 full horizontal .13, blink .26 with 1.3%.

## E4: virtual eye vs real EOG, OSF 10 train sessions — `e4_virtual_vs_real_eog.py` (medians)
| | R² vs real HEOG | R² vs real VEOG |
|---|---|---|
| Virtual eye (EEG-only, unsupervised, per session) | 0.80 | 0.96 |
| Best linear EEG→EOG estimate (fitted WITH EOG, in-sample: upper bound) | 0.87 | 0.96 |

| Removal method (frontal) | Horizontal–HEOG | Vertical–VEOG | Blink–VEOG | Rest change |
|---|---|---|---|---|
| Raw | 0.351 | 0.523 | 0.962 | 0 |
| Real EOG at runtime, regression (corr measured against the same EOG: flattered) | 0.085 | 0.158 | 0.096 | **0.269** |
| EEG-estimated EOG, then regression | 0.084 | 0.206 | 0.072 | **0.617** |
| Virtual eye, ungated | 0.112 | 0.283 | 0.063 | **0.523** |
- The eye waveform is recoverable from EEG almost as well as any linear method can (gap ~7% of HEOG variance, ~0 for VEOG).
- Every always-on subtraction damages rest EEG, **including real-EOG regression (27%)**: EOG channels carry brain activity too. The open problem is when/how much to subtract, not estimating the eye.
- ASR implementations: v3/v4 used meegkit; earlier faculty-submitted work used asrpy (Python port of EEGLAB clean_rawdata).
