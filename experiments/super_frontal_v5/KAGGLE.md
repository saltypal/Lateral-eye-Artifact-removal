# Super Frontal v5 — Kaggle run log

| Job | Account | What | Status (15 Dec, ~08:20 IST) |
|---|---|---|---|
| sf5-prep | A CPU | EEG-estimated EOG + VMD + asrpy score; 53 Klados × 5 variants, 30 OSF sessions | COMPLETE (30 min). OSF 2nd-direction template fallback in 2/30 sessions; Klados 0/265 |
| sf5-train v1 | A GPU | X1 main (GAN, OSF half-swap), folds 0–4 | ERROR: klados_folds.py missing from that build; fixed |
| sf5-train v2 | A GPU (T4×2) | X1 main, folds 0–4 | running |
| sf5-train-c v1 | C GPU | GAN-off ablation | ERROR: pymatreader not installed (OSF .mat v7.3 reader) |
| sf5-train-c v2 | C GPU (T4×2) | own OSF+SF5 prep, then GAN-off ablation (adv 0, dom 0; silence kept) | running (cf6415e) |
| sf5-train-b v1 | B CPU | X1-strict | ERROR: pymatreader not installed |
| sf5-train-b v2 | B GPU (T4×2) | own prep, then X1-strict (no OSF data at all, no GAN) | running (cf6415e) |

Account C = padmajapaladugu (reads the shared dataset). B GPU stays free for the scheduler session (agreed).
