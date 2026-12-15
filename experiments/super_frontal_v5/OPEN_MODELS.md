# Open-weight EEG / EOG artifact-removal models (15 Dec 2026)

User request (15 Dec): collect every open model with released weights, run each unchanged on OSF, compare with
ours (trained on Klados, tested on OSF). This widens the earlier comparison scope (raw, ASR, SVMD-FCM, VME-GMETV).
Weights are fetched on Kaggle by `open_models_probe.py` (stage `probe`, account C); nothing is redistributed.

## Models with released weights

| Model | Kind | Artifacts | Trained on (clean target from) | Input | Weights / licence | OSF caveat |
|---|---|---|---|---|---|---|
| **EEGANet** (Sawangjai et al. 2021, IEEE JBHI) | GAN (SRGAN-style generator) | ocular | **Kobler eye-artifact dataset = our OSF** (studies 01–05), BCI IV-2b, GigaDB multimodal; EOG-based targets | Keras, shape from `X_samples.npy` (probe) | `model.h5` 86 MB in repo; no licence file | **trained on OSF itself**: in-distribution, possibly on our test people |
| **EEGOAR-Net** (Marcos-Martínez et al. 2025, BSPC, [doi](https://doi.org/10.1016/j.bspc.2025.108147)) | U-Net, montage-independent (channel mask) | ocular | distilled from **SGEYESUB**, the OSF authors' method (so very likely OSF data); extra validation set | 64-ch slots + mask, 128 Hz, 1 s | `.pt` 2.4 MB, MIT | likely trained on OSF; check paper before claiming "unseen" |
| **ART** (Chuang et al. 2024, [arXiv 2409.07326](https://arxiv.org/abs/2409.07326)) | transformer | all (eye, muscle, heart, line, channel) | CNElab ICA-derived noisy/clean pairs | 30 ch fixed montage, 256 Hz | HF space `CNElab/ArtifactRemovalTransformer`; no licence | needs 30-ch mapping; OSF has 17 of our 19 |
| **IC-U-Net**, IC-U-Net++, IC-U-Net-Attn (Chuang et al. 2022, NeuroImage) | U-Net | all | same ICA-derived pairs | 30 ch, 256 Hz | git `roseDwayane/AIEEG` + HF space; no licence | same |
| **GCTNet** (Yin et al. 2023) | GAN-guided CNN-Transformer | all | CNElab retrained, ICA pairs ("Hybrid") | per CNElab space | HF space | same |
| **DuoCL** (Gao et al. 2023) | CNN-LSTM | all | CNElab retrained | per CNElab space | HF space | same |
| **1D-ResCNN** (Sun et al. 2020) | residual CNN | EOG/EMG | CNElab retrained | per CNElab space | HF space | same |
| **CLEEGN** (Lai et al. 2023, ICLR-W) | CNN | all | ASR-cleaned reference per dataset (BCI-ERN) | dataset montage (56 ch) | `weight-0.pth` 0.9 MB, GPL-3.0 | montage-specific; expect weak transfer |
| **CLEAN** (gutey, thesis) | perceiver transformer, channel/frequency-independent | all | TUH EEG, ICA+ICLabel targets | any montage / fs | 43 MB, MIT | clinical data, no OSF overlap |
| **FemtoEOGClean** (Lahiri et al.) | tiny CNNs (41–66k params) | ocular | dataset at osf.io/d8xeq (not yet identified) | single channel | `.pth` KB-size, Apache-2.0 | check training data |

Code only (no weights): EEGdenoiseNet benchmark nets (MIT), DeepSeparator, EEGDiR, BandRouteNet (we already
adapted BandRouteNet and EEGOAR-Net on Klados in Oct; see docs/FRONTAL_SIX_METHODS.md).

## Plan
1. Probe (running): fetch, hash, record each checkpoint's expected input.
2. Adapters: map OSF's 17 of our 19 channels into each model's montage. Missing slots are zero or masked where the
   model supports masks (EEGOAR-Net, CLEAN), resample 200 Hz → model fs → 200 Hz, model's own normalisation.
   Frozen weights, no fine-tuning (a separate, labelled "fine-tuned" row only if the user asks).
3. Score on the same OSF trials and metrics as Super Frontal: frontal |corr| with evaluation EOG (H/V/blink),
   rest-trial change, SemiSim SNR by region. EEGANet/EEGOAR-Net rows are flagged "trained on OSF data".

Sources: [EEGANet](https://github.com/IoBT-VISTEC/EEGANet), [EEGOAR-Net](https://github.com/dmarcos97/EEGOAR-Net),
[ART](https://github.com/CNElab-Plus/ArtifactRemovalTransformer), [IC-U-Net](https://github.com/roseDwayane/AIEEG),
[CLEEGN](https://github.com/CECNL/CLEEGN), [CLEAN](https://github.com/gutey/CLEAN),
[FemtoEOGClean](https://github.com/jeetblahiri/femtoeogclean), [EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet).
