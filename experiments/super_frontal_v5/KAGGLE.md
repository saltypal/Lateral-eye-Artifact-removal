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

## Oracle-EOG test (diagnostic, queued after sf5-train finishes)
`sf5_oracle_eval.py`, notebook `satyapaladugu/sf5-oracle` (A CPU, inputs sf5-prep + sf5-train). For every trained fold and
its never-seen OSF test sessions, on the same trials: **est** (Super Frontal as trained, EEG-only), **gan_eog** (same trained
generator, eye input = real EOG, subtraction matrix = per-session EOG regression B), **reg_eog** (plain x − B·EOG).
Metrics: frontal |corr| with evaluation EOG (H/V/blink), rest-trial change, SemiSim SNR. Regression uses `eyes`, evaluation
uses `evaluation_eyes` (different signals, checked). SemiSim with real EOG is circular (smoke test: ~145 dB), report as upper bound only.
Local smoke test (1 session, untrained G) ran end to end.
