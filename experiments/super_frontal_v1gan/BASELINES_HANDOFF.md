# Baselines handoff: external methods vs Super Frontal (SF-GAN)

Read this whole file before starting. Implement **only** the methods assigned to you in section 6, and score
them **only** the way described here. Any number produced another way cannot go in the paper.

## 0. Read this first: do not break the paper
The paper ("Regional approach for Lateral Eye Artifact Removal", `docs/ieee_report/`) is finished and consistent:
every number in it is read by a script from saved JSON files. Your work **extends** it (baselines, ASR, whole-head
result). It must not damage what is already there. Seriously: one wrong number, one invented citation or one
leaked test set and a reviewer will reject the whole paper, not just your section. So:

1. **Never type a number into the paper by hand.** Numbers come only from JSON files through
   `docs/ieee_report/final_results.py` and `build_final_report.py`. If a number is not in a JSON, it is not in the paper.
2. **Never edit the `.docx`/`.pdf` in Word.** They are rebuilt from `build_final_report.py`; hand edits are lost and
   break consistency. Change text only in the builder script.
3. **Do not touch SF-GAN.** Do not retrain it, change its weights, its code (`train_v3.py`, `models_v3.py`), the scorer
   (`score_v1g.py`), the folds, or its numbers and method sections. You only *add* rows, sections and figures.
4. **No test leakage.** Never choose k, thresholds or any setting by looking at test recordings or test participants.
   Never use a random window split. Never calibrate anything on Klados clean EEG (`s`, `sb`): it is the answer key.
5. **Klados numbers of the final SF-GAN are in-sample** (it was trained on all Klados). Keep that label everywhere it
   appears. Never present them as held-out.
6. **No "we tried X, then Y" story.** The paper presents our method and baselines, nothing else.
7. **Citations must be real.** Every reference needs a DOI or URL that you opened yourself. If ChatGPT gives you a
   reference, check it exists and says what we cite it for. Invented references end the paper.
8. **Do not let ChatGPT rewrite results, claims or limitations.** It may help with code. Text that states a result
   must match the JSON exactly; claims must not become stronger than the numbers.
9. **Figures** keep the paper style (white, greyscale, Liberation Sans, built by script, sources in
   `docs/ieee_report/figure_sources/`). No screenshots, no colour unless it carries meaning.
10. **Work on your own branch** (e.g. `baselines-asr`) and open a pull request. Never push to `super-frontal-v1-gan`.
    Satya reviews and merges. Authors and title are decided by Satya; do not change them.
11. **When in doubt, stop and ask Satya.** A missing row is fine. A wrong row is not.

## 1. What we are comparing against
Super Frontal (SF-GAN v3) removes eye artifacts (blinks, horizontal and vertical eye movements) from the
**7 frontal channels** (Fp1, Fp2, F3, F4, F7, F8, Fz). The 12 other channels are not corrected (eye artifact
there is ~-17 dB). EOG is optional for SF-GAN; the paper's main claim is **without EOG**.

Our current reference numbers (your methods go in the same tables):

| Method | EOG at runtime | Klados SNR (dB) | OSF H / V / B left | OSF rest change |
|---|---|---|---|---|
| raw input | – | -0.4 | .40 / .49 / .91 | 0 |
| VME-GMETV | no | 3.5 | .07 / .15 / .40 | .51 |
| 21/10 model (estimated EOG) | no | 4.8 | .18 / .35 / .29 | .20 |
| SF-GAN v3, 2-fold held-out (no EOG) | no | 7.6 | .05 / .20 / .24 | .12 |
| SF-GAN v3, 2-fold held-out (estimated EOG) | no | 8.1 | .07 / .20 / .09 | .13 |
| **SF-GAN 5-fold, held-out (no EOG): use this one** | no | **8.20** | .06 / .19 / .18 | .12 |
| **SF-GAN 5-fold, held-out (estimated EOG)** | no | **8.57** | .07 / .21 / .09 | .12 |
| SF-GAN final model (no EOG), Klados in-sample | no | 10.1* | .07 / .19 / .06 | .21 |
| SF-GAN final model (estimated EOG), Klados in-sample | no | 12.0* | .07 / .20 / .07 | .20 |

\* in-sample on Klados (final model trained on all recordings); OSF columns are held-out participants. The final-model
rows may be updated once the last training run finishes; always take them from the weights package (section 11).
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
- Out of scope (older than 5 years): wICA, SOBI, DWT, EEMD-ICA. ASR is the one exception, run as its own study in section 7.
- Already done by us, do not redo: raw, VME-GMETV, EOG regression, the 21/10 model, SF-GAN.

## 7. ASR study: redo from scratch
Do not reuse the old notebook's splits, numbers or CNN. Start again from our windows and follow this section exactly.
The question this study answers: **how well does ASR remove eye artifacts on the frontal channels, and does it help
or hurt the non-frontal channels?** ASR is reported as a classical reference, next to SF-GAN.

### 7.1 Algorithms (run all three)
| Name | What it is | Paper | Code |
|---|---|---|---|
| ASR | Artifact Subspace Reconstruction: PCA on sliding windows, components whose variance exceeds k standard deviations of the calibration data are reconstructed | Mullen et al., IEEE TBME 2015; Chang et al., IEEE TBME 2020 | `asrpy` |
| rASR | Riemannian ASR: same idea with Riemannian geometry for the covariance estimate | Blum et al., Front. Hum. Neurosci. 2019 | `asrpy` option or small port |
| ASR-calib-free | ASR with calibration taken automatically from the cleanest parts of the same recording (asrpy default) — this is the default run; a run calibrated on a separate clean segment is **not** allowed because Klados clean data is the ground truth | as above | `asrpy` |

Fixed settings for all: window 0.5 s, step = asrpy default, high-pass 0.5 Hz before ASR (asrpy expects it; compare against
the identically high-passed clean signal), all 19 channels as input (ASR needs many channels).

### 7.2 What to run
For every Klados fold `f` (test recordings of `klados_folds[f]["test"]`) and for the OSF test participants:
1. Build the full 19-channel recording (Klados: `x` + `xb` stacked in `FRONT`/`BACK` order over the whole 5401-sample
   recording; OSF: the full session). Run ASR on the whole recording, then cut out our 1024-sample windows.
2. **Cutoff k:** try k ∈ {5, 10, 15, 20, 30}. Pick one k per algorithm on the **tuning** recordings / val participants
   (score: mean of frontal Klados SNR and 1 − OSF blink leftover on val), then use that k on test. Also keep the full
   k-sweep on test as a figure (not for picking).
3. **Frontal result:** score the frontal 7 with `klados()` and `osf()` exactly as in section 4.
4. **Non-frontal result:** score the 12 back channels with `klados(out_b, sb, xb, mask_b, rec)` on Klados, and per region:
   central (C3, C4, Cz), temporal (T3, T4, T5, T6), parietal (P3, P4, Pz), occipital (O1, O2). Row indices inside the
   12 back channels (`BACK` order: C3 C4 P3 P4 O1 O2 T3 T4 T5 T6 CZ PZ): central [0, 1, 10], parietal [2, 3, 11],
   occipital [4, 5], temporal [6, 7, 8, 9].
5. **Clean-input test:** run ASR on the clean recording (`s` + `sb`); report how much it changes clean EEG, frontal and
   back separately.
6. **OSF rest trials:** report rest change and 8–30 Hz change on the back channels too (pass `xb`/`mask_b` to `osf()`).

### 7.3 What to hand back
- `baselines_out/asr.json`, `rasr.json`, `asr_calibfree.json` in the section 5 format, plus `"k": chosen k`,
  `"k_sweep": {k: {"frontal_snr", "back_snr", "osf_B", "rest_change"}}`, and `"back": {...}` / `"regions": {...}`.
- One figure per algorithm: SNR (frontal and back) and OSF blink leftover vs k.
- A short note: which k was chosen and why, runtime, any convergence or calibration problems.

### 7.4 What we expect (so you can sanity-check)
- Back channels: eye artifact is ~−17 dB there, so a good result is **ΔSNR ≈ 0** (ASR leaves them alone). Large changes
  mean ASR is removing brain signal.
- Frontal channels: ASR should remove some blink, but less than SF-GAN; check rest change carefully (ASR can distort
  calm EEG at low k).
- Identity check first (section 9): a do-nothing method must give raw numbers.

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
2. ASR study (section 7): ASR, rASR, calibration-free ASR, frontal and non-frontal.
3. Training-free methods: ICA + ICLabel, k-means + SSA, FSWT, ARMBR.
4. Pretrained models: check weights first; run those that have them.
5. Fill the checklist and send `baselines_out/`.

## 10. Checklist before handing back
- [ ] Used `prep_v1g.py` windows and `klados_folds` / OSF `split`, no own split
- [ ] No EOG input; no tuning on test
- [ ] All 5 Klados folds + physics mixtures + clean-input test + OSF test scored with `score_v1g.py`
- [ ] JSON + note per method; excluded methods listed with the reason
- [ ] ASR study redone from scratch: 3 algorithms, k chosen on val, frontal + back + regions + clean-input + OSF
- [ ] Identity check passed (raw SNR ≈ −0.4 dB)

## 11. Weights package and combining everything into the paper
Satya will send you a zip with the trained SF-GAN. Unzip it so you have:
```
sfgan_weights/
  final/
    gan3_snrbest.pt   generator weights (the checkpoint used in the paper)
    gan3_last.pt      generator at the last epoch (not used in the paper)
    eognet.pt         EOG estimator (lets SF-GAN run without EOG)
    detector.pt       eye-artifact detector (for the gated mode)
    gan3.json, eognet.json, detector.json   the saved scores and the detector threshold theta
  COMMIT.txt          the git commit the weights belong to: check it out, do not use other code
```
These are frozen. Do not fine-tune or retrain them.

He will also send **`sfgan_fold_weights.zip`**: five more SF-GAN models, one per Klados fold (`fold0/` ... `fold4/`,
each with `gan3_snrbest.pt`, `eognet.pt`, `detector.pt`).
- `final/` was trained on all 53 Klados recordings. Use it for OSF or new data. Its Klados scores are in-sample.
- `fold<f>/` never saw the test recordings of fold f. **Use these for every Klados number in the paper.**

### 11.1 Whole-head ASR comparison, step by step (do exactly this)

**What the comparison is.** The paper's claim: cleaning the head *by region* (SF-GAN on the 7 frontal channels,
ASR on the 12 back channels) beats running one method on the whole head. `wholehead_v3.py` scores every
combination below on all 19 channels, region by region (frontal, central, temporal, parietal, occipital,
non-frontal, whole), with SNR, RRMSE and CC. You do NOT write any scoring code.

| Row name in the JSON | What it means |
|---|---|
| `raw` | nothing cleaned (the floor) |
| `<ASR> whole head (all 19 ch)` | traditional: your ASR on all 19 channels, front included |
| `raw front + <ASR> back` | your ASR on the back only, front left dirty |
| `SF-GAN [none] + back unchanged` | our GAN on the front, back left as is |
| `SF-GAN [none] + <ASR> back` | **the regional method** (headline) |
| `SF-GAN [est] / [real] + ...` | same with estimated / true EOG (secondary; `real` is an oracle, never the headline) |

It also writes `clean_input_change` (how much each ASR damages already-clean EEG, front and back; smaller is
better), `seconds` (run time) and `k_val` (the asrpy k picked on validation).

**Step 1. Add your ASR as one function.** Copy `asr_plugin_example.py` to e.g. `my_asr.py` and change only the
body of `clean(x, fs)`. Read the contract at the top of that file: input is ONE whole recording, 19 channels,
microvolts, our channel order; output is the same shape. Do not look at clean EEG or EOG inside it. One file per
variant (or one file with several functions).

**Step 2. Test it on one recording first** (seconds, on your laptop):
```bash
cd experiments/super_frontal_v1gan
python -c "
import numpy as np, wholehead_v3 as w; w.patch_asrpy()
from my_asr import clean
x = np.load('<klados_dir>/klados_contaminated_eeg.npy')[0].astype('float32')
y = np.asarray(clean(x, 200)); print(x.shape, y.shape, np.isfinite(y).all(), float(np.abs(y - x).mean()))"
```
It must print `(19, T) (19, T) True` and a change that is not 0 and not huge (tens of uV at most). If not, fix it
before going further.

**Step 3. Run the full comparison.** Prep is heavy: run it on Kaggle (CPU notebook is fine, about 30 min).
```bash
git checkout super-frontal-v1-gan && git pull     # branch tip: same model code, plus the fold results
cd experiments/super_frontal_v1gan
python prep_v1g.py --klados <klados_dir> --osf <osf_dir>/Dataset1_OSF --out prep --configs 3_500 --workers 4
for f in 0 1 2 3 4; do      # held-out: fold f's model on the recordings it never saw
  python wholehead_v3.py --prep prep --klados <klados_dir> --run ../../sfgan_fold_weights/fold$f --fold $f \
         --method "rASR=my_asr.py:clean" --method "riemannASR=my_asr.py:clean_riemann" \
         --out results/wholehead_asr_variants_fold$f.json
done
```
- `--method "Label=file.py:function"` can be repeated, one per variant. The Label becomes the row name, so keep
  it short and the same as in your write-up (e.g. `rASR`, `ASR-Riemann`).
- The built-in asrpy rows (k = 10, 15, 20, 30) are always included, so your variants sit next to plain ASR.
- The fold number and the weights folder must match (`--fold 2` with `fold2/`). A mismatch gives no error, only
  scores that are too good, because that model has seen those recordings.
- Average the five files weighted by their `windows` count (99, 108, 90, 90, 90). `cv5_summary.py` shows how.
- Do not use `--fold -1` (the final model) for the paper's Klados table: it is **in-sample** and covers only the 11
  recordings of fold 0.
- Reference (held-out, all 53 recordings, whole-head SNR, k from validation): raw 7.06, plain ASR on the whole head
  7.68, SF-GAN [none] + ASR back 10.23, SF-GAN [none] + back unchanged 10.25 dB. So plain ASR on the back adds
  nothing on average (it helps fold 0 and hurts fold 2). Whether your variants do better there is the open question.
- Any setting inside your variant (cutoffs, windows) must be chosen on the `val` block of the JSON, never on
  the test rows. Write down what you chose and why.

**Step 4. Sanity checks (stop and ask Satya if any fails).**
- `raw` must be identical to the `raw` row in `results/kaggle_cv5/wholehead_fold<f>.json` for the same fold.
- Every `SF-GAN [...] + back unchanged` row must be identical to the same row there (you did not touch the GAN).
- Back-only ASR should move non-frontal SNR by a few dB at most; whole-head ASR should be clearly worse than
  SF-GAN on the frontal region. If your ASR beats SF-GAN on the front by a lot, something leaked: check you never
  read the pure EEG inside `clean()`.
- `clean_input_change` for your variant should be small (plain ASR k=20 is about 0.1 on the back).

**Step 5. Hand back** the five `results/wholehead_asr_variants_fold<f>.json`, your `my_asr.py`, and a 5-line note: what each
variant is (with citation), the settings and how they were chosen on validation. Then follow 11.2.

### 11.2 Put your results into the paper
1. Copy your baseline JSONs (section 5 format) to `experiments/super_frontal_v1gan/results/baselines_out/`.
   The report builder picks them up automatically.
2. Copy `wholehead.json` to `docs/ieee_report/wholehead.json`.
3. Rebuild figures and report (same arguments for both):
```bash
cd docs/ieee_report
python make_figures_final.py --final ../../sfgan_weights/final --wholehead wholehead.json
python build_final_report.py --final ../../sfgan_weights/final --wholehead wholehead.json
```
4. Open the PDF and check: every table has your rows, no "TODO"/missing tokens, SF-GAN numbers unchanged from
   before your change (compare with the PDF on `super-frontal-v1-gan`).
5. To add text (your baselines' description, the ASR study), edit the section text inside `build_final_report.py`,
   short and factual, numbers only through the results object. Then open the pull request (rule 10).

### 11.3 Before you open the pull request
- [ ] Section 0 rules followed, one by one
- [ ] SF-GAN numbers in the rebuilt PDF are identical to the current paper
- [ ] Every new number traceable to a JSON file in the PR
- [ ] Every new reference opened and checked
- [ ] k and every other setting chosen on validation only, written in the note

