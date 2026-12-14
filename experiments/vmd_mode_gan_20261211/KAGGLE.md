# Kaggle runs (account A, `kaggle-a`)

Build the notebooks with `python build_kaggle.py`, which embeds a hashed source snapshot (`kaggle/build.json`). Each push uses the same kernel identity; do not create new identities for retries.

| Stage | Kernel | Machine | Inputs | Output |
|---|---|---|---|---|
| 1 VMD | `satyapaladugu/vmd-mode-gan-vmd-stage` | CPU, no internet | `lateral-eye-complete-dataset` (Klados extracted and checksum-verified) | `vmd_cache/fold{0-4}.npz/.json`, `logs/` |
| 2 ASR | `satyapaladugu/vmd-mode-gan-osf-asr` | CPU, internet (pip: mne-denoise 0.0.3, meegkit 0.2.0, pymatreader) | same dataset (Dataset1_OSF extracted) | `osf_asr.json`, `logs/` |
| 3 GAN | `satyapaladugu/vmd-mode-gan-ablation` | GPU T4×2, DataParallel, no internet | dataset + stage 1 kernel output | `gan_runs/<fold_arm_seed>/{result.json,generator.pt,test_outputs.npz,train_log.jsonl}`, `summary.md/json` |

Commands:

```bash
kaggle-a kernels push -p kaggle/vmd
kaggle-a kernels push -p kaggle/asr
kaggle-a kernels push -p kaggle/gan        # only after stage 1 has finished successfully
kaggle-a kernels status satyapaladugu/vmd-mode-gan-ablation
kaggle-a kernels output satyapaladugu/vmd-mode-gan-ablation -p results/kaggle/gan
```

## Log

- 2026-12-11, build `20261211T075004Z`, source `a54826a4…`: stage 1 v1 and stage 2 v1 pushed and confirmed RUNNING. Stage 3 waits for stage 1's output.
- Local checks before the push: a mini-bundle simulation of the stage 1 notebook (5 folds, 10 synthetic windows each); a stage 3 notebook simulation on CPU (6 runs, aggregation); a one-session OSF ASR run with both backends. The DataParallel path itself could only be checked on Kaggle (no local GPU).
