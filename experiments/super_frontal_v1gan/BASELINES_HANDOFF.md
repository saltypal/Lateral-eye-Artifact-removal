# Baselines handoff: external methods vs Super Frontal (SF-GAN)

Read this whole file before starting. Implement **only** the methods assigned to you in section 6, and score
them **only** the way described here. Any number produced another way cannot go in the paper.

## 1. What we are comparing against
Super Frontal (SF-GAN v3) removes eye artifacts (blinks, horizontal and vertical eye movements) from the
**7 frontal channels** (Fp1, Fp2, F3, F4, F7, F8, Fz). The 12 other channels are not corrected (eye artifact
there is ~-17 dB, as your ASR Part 2 showed). EOG is optional for SF-GAN; the paper's main claim is **without EOG**.

Our current reference numbers (your methods go in the same tables):

| Method | EOG at runtime | Klados SNR (dB) | OSF H / V / B left | OSF rest change |
|---|---|---|---|---|
| raw input | – | -0.4 | .40 / .49 / .91 | 0 |
| VME-GMETV | no | 3.5 | .07 / .15 / .40 | .51 |
| 21/10 model (estimated EOG) | no | 4.8 | .18 / .35 / .29 | .20 |
| SF-GAN v3 (no EOG) | no | 7.6 | .05 / .20 / .24 | .12 |
| SF-GAN v3 (estimated EOG) | no | 8.1 | .07 / .20 / .09 | .13 |
| EOG regression (upper bound) | **yes** | 16.3 | .05 / .08 / .03 | .70 |

## 2. Data: use our windows and splits, never your own
```bash
git clone https://github.com/saltypal/Lateral-eye-Artifact-removal && cd Lateral-eye-Artifact-removal
git checkout super-frontal-v1-gan && cd experiments/super_frontal_v1gan
python prep_v1g.py --klados <complete_dataset>/klados --osf <complete_dataset>/Dataset1_OSF --out prep --no_vmd
```
This writes `prep/klados.npz`, `prep/osf.npz`, `prep/prep.json`.

| | Klados (semi-simulated, clean truth known) | OSF (real EEG, no clean truth) |
|---|---|---|
| Sampling rate / window | 200 Hz / 1024 samples (5.12 s) | same |
| Frontal 7 (scored) | `x` contaminated, `s` clean, shape (W, 7, 1024) | `x` (W, 7, 1024), `mask` (W, 7): Fp1/Fp2 missing = 0 |
| Back 12 (input only) | `xb`, `sb` | `xb`, `mask_b` |
| Labels | `rec` recording id, `phys` 0 = original mixture, 1 = physics mixture | `cond` 1 rest, 2 horizontal, 3 vertical, 4 blink; `part` participant; `split` train/val/test |
| Eye signals (scoring only) | `e` | `eev` (H, V) evaluation EOG |
| **Test set** | 5 grouped folds: `prep.json["klados_folds"][f]["test"]`; recordings of one subject stay together; every recording is tested once | `split == "test"`: p01 p04 p12 p18 p21 p23 p24 |
| **Tuning set** | `klados_folds[f]["val"]` | `split == "val"` |

Single-channel methods: run each frontal channel on its own. Multichannel methods: you may stack all 19 channels
(`FRONT`/`BACK` row order in `common_v1g.py`), but only the frontal 7 are scored.

## 3. Rules
1. **No EOG at the input.** `e` / `eev` are only for scoring.
2. **No tuning on test.** Use the paper's default settings; if a setting must be chosen, choose it on the tuning set.
3. **Training-free methods** run per Klados fold on that fold's test recordings; results are averaged over all 53.
4. **Pretrained models:** published weights only, no fine-tuning, no retraining. If weights cannot be downloaded,
   drop the method and write down that it was excluded and why. Resample / reorder channels if the model needs it and say so.
5. Output = same shape and units as the input; anything you do not change stays equal to the input.
6. Do not report a single random split, or any score that includes training recordings.

## 4. Metrics: call our scorer, do not re-implement
```python
import numpy as np, json
from score_v1g import klados, osf
K = np.load("prep/klados.npz"); O = np.load("prep/osf.npz"); meta = json.load(open("prep/prep.json"))

for f, fold in enumerate(meta["klados_folds"]):
    i = np.where(np.isin(K["rec"], fold["test"]) & (K["phys"] == 0))[0]           # original mixtures
    rk = klados(clean_fn(K["x"][i]), K["s"][i], K["x"][i], K["mask"][i], K["rec"][i])
    j = np.where(np.isin(K["rec"], fold["test"]) & (K["phys"] == 1))[0]           # physics mixtures
    rp = klados(clean_fn(K["x"][j]), K["s"][j], K["x"][j], K["mask"][j], K["rec"][j])
    out_clean = clean_fn(K["s"][i])                                                 # clean-input test
    ci = np.sqrt(((out_clean - K["s"][i]) ** 2).sum((1, 2)) / (K["s"][i] ** 2).sum((1, 2)))

t = np.where(O["split"] == "test")[0]
ro = osf(clean_fn(O["x"][t]), O["x"][t], O["eev"][t], O["cond"][t], O["mask"][t], O["part"][t])
```
`clean_fn` is your method: (W, 7, 1024) in, (W, 7, 1024) out (pass `xb` too if it is multichannel).

### Klados (has clean truth), mean over the 53 recordings
| Metric | Definition | Better |
|---|---|---|
| SNR (dB) | 10·log10(Σ s² / Σ (ŝ − s)²) per channel → mean over channels → recordings | higher |
| ΔSNR | SNR − SNR of the raw input (`snr_in`) | higher |
| RRMSE | RMS(ŝ − s) / RMS(s) | lower |
| CC | Pearson r(ŝ, s) | → 1 |
| Band error δ θ α β γ | \|10·log10(P_ŝ / P_s)\| per band (dB), and the mean | → 0 |
| Higuchi FD deviation | \|HFD(ŝ) − HFD(s)\|, kmax 10 | → 0 |
| Physics-mixture SNR | SNR on the `phys == 1` windows | higher |
| Clean-input change | feed the clean `s`: RMS(out − s)/RMS(s), mean and worst window | → 0 |

### OSF (real EEG), mean over the 7 test participants
| Metric | Definition | Better |
|---|---|---|
| H / V / B leftover | \|r\| between output and evaluation EOG on horizontal / vertical / blink trials | lower |
| RF | eye covariance left / eye covariance in, eye trials | lower |
| Rest change | RMS(out − in)/RMS(in) on rest trials | lower |
| Rest eye-correlation | max \|r\| with HEOG/VEOG on rest trials (raw ≈ .459) | lower |
| Rest Higuchi change | \|HFD(out) − HFD(in)\| on rest trials | → 0 |
| 8–30 Hz change | \|Δ dB\| of alpha+beta power on rest trials | → 0 |

Also record: runtime per window (CPU, ms), parameter count (pretrained models), EOG used at runtime (must be "no").

## 5. What to hand back
One JSON per method in `baselines_out/<method>.json`:
```json
{"method": "...", "paper": "authors, venue, year, doi", "code_or_weights": "url",
 "settings": {...}, "deviations": "anything changed from the paper",
 "klados": {"0": rk, ..., "4": rk}, "klados_phys": {"0": rp, ...}, "clean_input": {"mean": ..., "max": ...},
 "osf": ro, "runtime_ms_per_window": ..., "params": ..., "eog_at_runtime": false}
```
Plus one short note per method: what it does in 2–3 lines and any problems you hit.
We build the paper tables from these files (raw-input row always included, SF-GAN rows added from our runs).

## 6. Methods (papers from 2021 onward, training-free or open weights) and owners
| Owner | Method | Paper | Type | Weights |
|---|---|---|---|---|
| Satya | ART (multichannel transformer) | Chuang et al., NeuroImage 2025 | pretrained | verify |
| Satya | IC-U-Net (multichannel) | Chuang et al., NeuroImage 2022 | pretrained | verify |
| Satya | EEGOAR-Net (montage-independent) | github.com/dmarcos97/EEGOAR-Net | pretrained | yes (.h5) |
| Teammate | k-means + SSA (single-channel blinks) | Maddirala & Veluvolu, Sci Rep 2021 | training-free | – |
| Teammate | FSWT (frequency-slice wavelet) | PMC13519815, 2025 | training-free | – |
| Teammate | ARMBR (multivariate backward regression) | J Neural Eng 2025, doi:10.1088/1741-2552/ade566 | training-free | – |
| Teammate | DeepSeparator | Yu et al., J Neural Eng 2022 | pretrained | verify |
| Teammate | EDGeNet | EMBC 2025, doi:10.1109/embc58623.2025.11253564 | pretrained | verify |
| Teammate | D4PM (diffusion) | arXiv:2509.14302, 2025 | pretrained | verify |
| Teammate | ICA + ICLabel (mne-icalabel) | Li et al., JOSS 2022 (ICLabel 2019) | training-free + pretrained classifier | yes |

Notes:
- ICA + ICLabel is kept as the field-standard reference even though the classifier dates from 2019.
- ARMBR builds its blink reference from the EEG itself; do **not** give it the EOG channel.
- ICA methods: fit per recording (Klados) or per session (OSF) on all 19 channels; remove components labelled "eye".
- Out of scope (older than 5 years): ASR, wICA, SOBI, DWT, EEMD-ICA. Your ASR back-channel analysis stays as a separate section.
- Already done by us, do not redo: raw, VME-GMETV, EOG regression, the 21/10 model, SF-GAN.

## 7. Your existing ASR notebook (`ASRFinalpakka_12ch.ipynb`): what to change
Your notebook has two parts. Part 2 is useful as it is; Part 1 needs to be redone under this protocol.

### What it currently shows
- **Part 1 (19 channels, random 31/11/11 split):** input 12.53 dB → ASR (k = 20) 13.11 → residual CNN (25,395 params) 22.45 dB
  on 11 test recordings; 14.55 dB over "all 53"; covariance distance 48.1 % → 8.2 % (ASR) → 3.9 % (CNN).
- **Part 2 (12 non-frontal channels, 10 ASR variants):** input 17.14 dB; standard ASR 17.18 (+0.04), all others equal or
  worse (GEV 3.39); EOG is about −17 dB relative to EEG at those sites.

### Why Part 1 cannot be used as is
1. **Leaky split.** Klados recordings come in pairs from the same subject; a random split puts one of a pair in train and
   the other in test, so the CNN can partly recognise the subject.
2. **Unrepresentative test set.** Raw input is 12.53 dB on your 11 test recordings vs 5.90 dB over all 53, so the test set is
   much easier than average and 22.45 dB is not comparable to 5-fold results.
3. **"All 53" includes training recordings,** so 14.55 dB is not a test score.
4. **Klados only.** Klados uses one fixed eye-mixing pattern that a 19-channel CNN can learn; there is no real-data (OSF) test.
5. **No preservation checks** (band power, Higuchi, clean-input, rest trials).
6. **ASR calibration data** is not documented. It must never be the ground-truth clean signal `s`.
7. **GEV at 3.39 dB** is far below the input; check it for a bug before reporting.

### What to do
**A. Part 2 (non-frontal ASR): keep it, re-run it on our split.** It is the evidence that the back channels need no correction.
1. Use the same windows (`xb` contaminated, `sb` clean, 12 back channels) and the 5 grouped folds.
2. Calibrate ASR per recording on the **contaminated** data only (asrpy's own clean-segment search), never on `sb`.
3. Choose k on the tuning folds only (try 5, 10, 20, 30); report the chosen k.
4. Score with `klados()` called on the back channels (pass `xb`/`sb` and a mask of ones, shape (W, 12)), per region if you like
   (central, temporal, parietal, occipital).
5. Report standard ASR plus at most 2–3 variants (rASR and the best one); drop GEV unless the bug is found and fixed.
6. Hand back as `baselines_out/asr_back.json` in the section 5 format (`osf` may be omitted for this part).

**B. Part 1 (frontal ASR and your residual CNN): redo under the protocol, as extra rows.**
1. **ASR on the frontal 7:** run on all 19 channels (ASR needs several channels), score only the frontal 7 with `klados()` and
   `osf()`. Same calibration rule as above. File: `baselines_out/asr_frontal.json`.
2. **Your residual CNN:** retrain it on **our 5 grouped folds** (train on 4, test on the 5th, rotate), using only the train
   recordings of each fold, with early stopping on the tuning (val) recordings. Score the frontal 7 with `klados()`, and
   apply the fold-0 model to the OSF test participants with `osf()` (OSF lacks Fp1/Fp2: fill them with zeros and keep
   `mask` so they are not scored; note this). File: `baselines_out/rescnn.json`, with params and runtime.
3. Drop the "all 53" number and the random-split numbers from anything that goes in the paper.

ASR and your CNN are older than 5 years / unpublished, so they appear as **our-lab baselines**, not literature baselines.

## 8. Implementation guide for each of your 7 methods
General: follow the paper's defaults; put every choice in `settings`; anything you had to guess goes in `deviations`.
Run per window (1024 samples, 200 Hz) unless the method needs the whole recording; then run on the whole recording
(Klados: the 5401-sample recording; OSF: the session) and cut out the same windows afterwards.

**1. k-means + SSA (Maddirala & Veluvolu, Sci Rep 2021): single channel, blinks.**
- Per frontal channel: embed the signal in a trajectory (Hankel) matrix; take features per window (per the paper);
  k-means splits components into artifact vs EEG; reconstruct the artifact with SSA from the artifact cluster; subtract.
- Use the paper's embedding dimension and features; scale any sample-count settings from the paper's sampling rate to 200 Hz.

**2. FSWT (frequency-slice wavelet transform, 2025): single channel.**
- Follow the paper's transform parameters and its rule for which slices are ocular (low-frequency, high-energy).
  Reconstruct with those slices removed or attenuated.
- The paper reports ΔSNR +2.81 dB on Klados; if you are far from that on our split, check your settings first.

**3. ARMBR (J Neural Eng 2025): multichannel, blinks.**
- It builds a blink reference from the EEG itself (frontal channels), then fits a backward regression to remove it.
- **Do not give it the EOG channel**: that would make it EOG regression. Build the reference from Fp1/Fp2 (Klados) or
  the most frontal channels present (OSF lacks Fp1/Fp2; use F7/F8/Fz, and note it).
- Use the authors' code if released; otherwise implement from the paper.

**4. DeepSeparator (Yu et al., J Neural Eng 2022): pretrained, single channel.**
- Check the GitHub repo for released weights. If none: exclude it and say so (do not train it).
- If weights exist: resample our 200 Hz windows to the model's rate and segment length, run per channel, resample back.

**5. EDGeNet (EMBC 2025): pretrained, single channel.** Same procedure as DeepSeparator.

**6. D4PM (arXiv 2025): pretrained diffusion model.** Same procedure. Diffusion sampling is slow; record runtime, and
use the authors' default number of sampling steps.

**7. ICA + ICLabel (mne-icalabel, JOSS 2022).**
- Per recording (Klados) or session (OSF): build an `mne.io.RawArray` of all 19 channels with standard 10-20 positions,
  average reference, 1–100 Hz band-pass for fitting (ICLabel requires it), `mne.preprocessing.ICA(method="infomax",
  fit_params=dict(extended=True))`, then `mne_icalabel.label_components(raw, ica, method="iclabel")`.
- Remove components labelled "eye blink" with probability > 0.5 (report this threshold); apply to the unfiltered data.
- Klados recordings are short (27 s); if ICA fails to converge, record it rather than changing the data.

## 9. Order of work
1. Run `prep_v1g.py` and the identity check: `clean_fn = lambda x: x` must give raw SNR ≈ −0.4 dB on Klados (all folds)
   and rest change 0 on OSF. If not, stop and ask.
2. Part 2 ASR re-run (quick, reuses your code).
3. Training-free methods: ICA + ICLabel, k-means + SSA, FSWT, ARMBR.
4. Pretrained models: check weights first; run those that have them.
5. Part 1 ASR frontal and the residual CNN on our folds.
6. Fill the checklist and send `baselines_out/`.

## 10. Checklist before handing back
- [ ] Used `prep_v1g.py` windows and `klados_folds` / OSF `split`, no own split
- [ ] No EOG input; no tuning on test
- [ ] All 5 Klados folds + physics mixtures + clean-input test + OSF test scored with `score_v1g.py`
- [ ] JSON + note per method; excluded methods listed with the reason
- [ ] ASR Part 2 re-run on grouped folds, calibrated on contaminated data only; k chosen on val
- [ ] Residual CNN retrained on the 5 grouped folds; random-split and "all 53" numbers removed
- [ ] Identity check passed (raw SNR ≈ −0.4 dB)
