# Baseline comparison protocol (Super Frontal / SF-GAN)

Every external method is scored exactly like SF-GAN: same data, same windows, same channels, same test sets,
same scorer. A number that does not follow this protocol does not go in the paper's tables.

## 1. Data (do not rebuild your own split)
Build the windows once with our prep script (no VMD needed for baselines):
```
python prep_v1g.py --klados <complete_dataset>/klados --osf <complete_dataset>/Dataset1_OSF --out prep --no_vmd
```
This writes `prep/klados.npz`, `prep/osf.npz` and `prep/prep.json`.

| | Klados (semi-simulated, has clean truth) | OSF (real EEG, no clean truth) |
|---|---|---|
| Sampling rate | 200 Hz | 200 Hz |
| Window | 1024 samples (5.12 s) | 1024 samples |
| Scored channels | frontal 7: Fp1 Fp2 F3 F4 F7 F8 Fz (`x`, `s`) | same 7 (`x`, `mask`; Fp1/Fp2 are missing, mask = 0) |
| Other channels | 12 back channels in `xb` (input only, never scored) | `xb`, `mask_b` |
| Contaminated / clean | `x` / `s` | `x` / none |
| Test set | 5 grouped folds, `prep.json -> klados_folds[f]["test"]` (recording ids in `rec`); every recording tested once | participants with `split == "test"`: p01 p04 p12 p18 p21 p23 p24 |
| Tuning set | `klados_folds[f]["val"]` only | participants with `split == "val"` only |
| Trial labels | — | `cond`: 1 rest, 2 horizontal, 3 vertical, 4 blink; `eev` = evaluation EOG (H, V) |

Multichannel methods (ICA, SOBI, wICA, ASR, ART, IC-U-Net) may use all 19 channels (`x` + `xb`, rows `FRONT`/`BACK`
in `common_v1g.py`), but only the frontal 7 are scored. Single-channel methods run on each frontal channel separately.

## 2. Rules
1. **No EOG at the input.** `e` and `eev` are for scoring only. (EOG regression is reported as an upper bound only.)
2. **No tuning on test.** Use the paper's default settings, or tune on the val recordings/participants above.
3. **Training-free methods:** run each Klados fold's test recordings (results are averaged over all 53 recordings).
   **Pretrained models:** use the published weights as-is (no fine-tuning); resample/reorder channels if needed and say so.
4. Output must have the **same shape and units as the input** (W, 7, 1024); untouched channels stay equal to the input.
5. Record: package + version, settings used, deviations from the paper, runtime per window (CPU).

## 3. Scoring (call our scorer, do not re-implement metrics)
```python
from score_v1g import klados, osf
rk = klados(cleaned, s, x, mask, rec)                     # Klados test windows of one fold
ro = osf(cleaned, x, eev, cond, mask, part)               # OSF test windows
```

### Klados metrics (`klados()`), mean over the 53 recordings
| Metric | Definition | Better |
|---|---|---|
| SNR (dB) | 10 log10( Σ s² / Σ (ŝ − s)² ) per channel, mean over channels, then recordings | higher |
| SNR in | same with the contaminated input (reference row) | — |
| RRMSE | RMS(ŝ − s) / RMS(s) | lower |
| CC | Pearson r(ŝ, s) | → 1 |
| Band error δ θ α β γ | \|10 log10(P_ŝ / P_s)\| per band (dB) and their mean | → 0 |
| HFD deviation | \|Higuchi(ŝ) − Higuchi(s)\|, kmax 10 | → 0 |
| Physics-mixture SNR | SNR on the extra physics mixtures (`phys == 1` windows) | higher |
| Clean-input change | feed `s` in; RMS(out − s)/RMS(s), mean and worst window | → 0 |

### OSF metrics (`osf()`), mean over the 7 test participants
| Metric | Definition | Better |
|---|---|---|
| H / V / B leftover | \|r\| of output with evaluation EOG on horizontal / vertical / blink trials (HEOG for H, VEOG for V and B) | lower |
| Rest change | RMS(out − in) / RMS(in) on rest trials | lower |
| Rest eye-correlation | max \|r\| with HEOG/VEOG on rest trials (raw ≈ .459) | lower |
| Rest Higuchi change | \|Higuchi(out) − Higuchi(in)\| on rest trials | → 0 |
| 8–30 Hz change | \|Δ dB\| of alpha+beta power on rest trials | → 0 |
| RF | eye covariance left / eye covariance in, eye trials | lower |

Also report: parameter count (if any), runtime per window, EOG used at runtime (yes/no).

## 4. What to hand back
One JSON per method: `{"method": ..., "paper": ..., "settings": ..., "klados": {fold: rk, ...}, "osf": ro, "runtime_ms": ...}`.
Tables are built from these with the raw-input row always included.

## 5. Methods and owners (3 : 7)
| Owner | Method | Paper | Type |
|---|---|---|---|
| Satya | ICA + ICLabel | Pion-Tonachini et al., NeuroImage 2019 | training-free (+ pretrained ICLabel) |
| Satya | ART | Chuang et al., arXiv:2409.07326 | pretrained (drop if no weights; swap in SOBI) |
| Satya | IC-U-Net | Chuang et al., NeuroImage 2022 | pretrained (drop if no weights) |
| Teammate | ASR | Mullen et al., IEEE TBME 2015 | training-free (`asrpy`) |
| Teammate | wICA | Castellanos & Makarov, J Neurosci Methods 2006 | training-free |
| Teammate | SOBI | Belouchrani et al., IEEE TSP 1997; Joyce et al., Psychophysiology 2004 | training-free |
| Teammate | DWT thresholding | Krishnaveni et al., J Neural Eng 2006 | training-free (`pywt`) |
| Teammate | FSWT | frequency-slice wavelet EOG removal (PMC13519815) | training-free |
| Teammate | EEMD-ICA | Mijović et al., IEEE TBME 2010 | training-free |
| Teammate | k-means + SSA | Maddirala & Veluvolu 2021 (PMC8155082) | training-free |

Already done in this repo (not reassigned): raw, VME-GMETV, EOG regression, the 21/10 model, SF-GAN v2/v3.
