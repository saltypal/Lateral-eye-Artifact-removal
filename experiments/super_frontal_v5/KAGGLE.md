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

## Oracle-EOG test (diagnostic; v1 pushed 15 Dec, uses whichever sf5-train output Kaggle mounts: check fold names in its log)
`sf5_oracle_eval.py`, notebook `satyapaladugu/sf5-oracle-eog` (A CPU, inputs sf5-prep + sf5-train). For every trained fold and
its never-seen OSF test sessions, on the same trials: **est** (Super Frontal as trained, EEG-only), **gan_eog** (same trained
generator, eye input = real EOG, subtraction matrix = per-session EOG regression B), **reg_eog** (plain x − B·EOG).
Metrics: frontal |corr| with evaluation EOG (H/V/blink), rest-trial change, SemiSim SNR. Regression uses `eyes`, evaluation
uses `evaluation_eyes` (different signals, checked). SemiSim with real EOG is circular (smoke test: ~145 dB), report as upper bound only.
Local smoke test (1 session, untrained G) ran end to end.

## X1 v2 results (first full runs, 15 Dec) and why no-GAN looked better
Paired over the same 73 OSF test session-folds (30 sessions; Wilcoxon), frontal |corr| with evaluation EOG (lower = better):

| metric | raw | GAN (A) | no-GAN (C) | strict (B) | GAN better in | p |
|---|---|---|---|---|---|---|
| horizontal | .354 | **.203** | .338 | .320 | 95 % | 1e-11 |
| vertical | .458 | **.411** | .425 | .376 (median) | 75 % | 1e-4 |
| blink | .930 | **.320** | .789 | .630 | 96 % | 2e-13 |
| rest change (median) | – | .056 | **.054** | .088 | 19 % | 9e-7 (mean .091 vs .071) |
| SemiSim whole dB | 1.7 | **8.4** | 4.9 | 6.5 | 99 % | 2e-13 |
| SemiSim frontal dB | −2.5 | **4.3** | 1.0 | 2.4 | 99 % | 2e-13 |

Klados test whole dB, original mixture (klad) / physics mixtures (phys), folds 0–4:
GAN 5.5/8.5, 6.5/7.2, 6.9/9.3, 9.0/9.3, 8.7/7.8 · no-GAN 6.2/8.9, 7.1/7.0, 7.3/9.0, 9.7/9.2, 9.3/8.2.
No-GAN wins only (a) original-Klados SNR by ~0.5 dB in 5/5 folds (physics mixtures: a tie) and (b) rest change.

Causes found in the code/history:
1. **Selection was Klados-only.** best_G = max Klados-val SNR. The GAN only acts on OSF, so selection could only ever
   see its cost (pull away from Klados' unphysiological symmetric mixing), never its benefit.
2. **The GAN switched on too late for the stopper.** ramp = epochs 30→45 of 150; patience 20 stopped folds at 53–111
   epochs; fold 1 kept epoch 32 (GAN at 13 %).
3. **Judges barely learned.** D hinge loss stayed 3.2–3.4 of 4 (chance) with one D step per G step, so the adversarial
   gradient was mostly noise to the supervised fit.
4. **Rest trials were never judged.** Only cleaned eye trials were fakes, so nothing adversarial punished touching
   quiet EEG; the GAN's push to remove more leaked into rest (silence loss alone).
Fold 1 at 13 % GAN still beat no-GAN on OSF, so the domain term (D_dom) carries much of the OSF gain; v5.1 runs a
DANN-only arm to separate it.

## v5.1 runs (same rule for every arm; pre-registered before results)
Changes (sf5_train_stage.py): OSF val participants (study02_p10, study03_p19, study03_p26) held out of GAN pool and
test, used for selection (score = ½ Klados-val SNR + ½ held-out OSF SemiSim SNR; strict arm: Klados-only);
min_epochs 40; GAN ramp epochs 5–15; judges also see cleaned rest trials; 2 D steps per G step.
Arms × seeds 0,1: A GAN adv .05 and adv .2 · C no-GAN · B DANN-only and strict.
**Pre-registered:** the GAN weight (.05 vs .2) is chosen by mean validation score over folds and seeds, not by test.

### sf5-oracle-eog v1 (A CPU, COMPLETE 15 Dec) — results/oracle/ — used the X1-v2 models (folds x1_fold*_s0)
Mean over 5 folds, OSF test half, frontal |corr| H/V/blink, rest change, SemiSim whole dB:
- est (Super Frontal, EEG-only): .200/.405/.307, rest .060, semi 8.1
- gan_eog (same trained model fed the REAL EOG): .228/.324/.537, rest .048, semi 8.0 — better vertical, worse blink: the model was trained on estimated eye signals, so real EOG is a mismatch
- reg_eog (plain real-EOG regression): .108/.120/.097, rest **.271**, semi 145 (circular) — removes more eye but changes 27 % of rest EEG (the EOG electrodes carry brain signal)
