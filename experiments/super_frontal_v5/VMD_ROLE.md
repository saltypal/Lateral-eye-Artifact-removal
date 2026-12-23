# How VMD is used: faculty report → v3 → v4 → v5, and v4 vs v5 on the same OSF people (15 Dec 2026)

## Where VMD sits in each version

| Version | VMD on | What happens to the modes | EOG at inference |
|---|---|---|---|
| Faculty report (Oct) | each frontal channel, K3/α2000 | 2 499-parameter MLP predicts a correction gain per mode from mode/EOG features; artifact subtracted | **yes** (HEOG/VEOG) |
| v3 | each channel | VMD + regional ASR teacher, GAN student | no |
| v4 | each of 19 channels, K4/α2000 (5 streams/channel) | network removes the eye part of each mode at each moment; EOG mode teacher on OSF training people says which mode parts are eye | no |
| v5 | only the 2 EEG-estimated eye signals | modes are input features to the gate network; nothing is removed per mode | no |

VME-GMETV ([doi](https://doi.org/10.1016/j.bspc.2023.105622)): VME pulls one mode centred at 0 Hz (the eye band) out
of a single channel; GMETV (total-variation denoising) estimates the step/bump-shaped eye waveform inside that mode;
only that estimate is subtracted, the rest of the mode (brain delta) is kept. VMD finds *where in frequency* the eye
is; the shape prior decides *which part of that band* is eye.

## Same 7 OSF test participants (v3 split "test"), frontal |corr| with evaluation EOG, lower is better

| | horizontal | vertical | blink | rest change |
|---|---|---|---|---|
| raw | .386 | .462 | .923 | 0 |
| v4 full (per-channel VMD + EOG teacher + GAN) | .141 | .354 | .252 | .012 |
| v4 no-GAN | **.090** | **.343** | **.185** | .014 |
| v4 filterbank instead of VMD | .201 | .394 | .349 | .008 |
| v5 GAN (X1) | .218 | .423 | .328 | .034 |
| v5 no-GAN | .361 | .431 | .784 | .043 |

Klados test SNR: v4 ≈ 12.8 dB whole vs v5 ≈ 7.3 dB.

Not exactly like for like: v4 scored block-2 trials and its rest change is a whole-head norm (v5: frontal);
v4 also had OSF supervision (SemiSim + EOG teacher on the 17 OSF training people), v5 X1 had none.
Still, on unseen OSF people the per-channel VMD design with ground-truth-style supervision beats v5 on every
eye metric, and the VMD vs filterbank ablation in v4 favours VMD on real data.

## Consequence
v5 moved VMD to a side role and dropped OSF supervision to make a stricter cross-dataset claim; both moves cost
performance. Proposed v6 (to discuss): v4's per-channel VMD mode correction as the core, OSF SemiSim + EOG teacher as
ground truth, a GMETV-style shape term on the removed part, the v5 spatial eye estimate as an extra input, and the
v5.1 GAN (judges on real OSF incl. rest trials, fair selection) instead of v4's GAN.
