# v4 — final job list (13 Dec 23:30 IST)

| # | Job | Where | Depends on | Status |
|---|---|---|---|---|
| 1 | sf4-eog-teacher | A CPU | — | done |
| 2 | sf4-klados-cache | A CPU | — | done |
| 3 | sf4-autovmd | A CPU (+ replicate on B) | — | done → K=4/α=2000 kept (see KAGGLE.md) |
| 4 | sf4-baselines (raw, ASR ×3, SVMD-FCM, VME-GMETV + v4 metrics) | B CPU | — | running (~3–6 h) | — DONE (vme_gmetv rerun pushed as sf4-baselines-vme)
| 5 | sf4-train-main (full, no_teacher × 5 folds) | A GPU | 2, 3 (chain pushes) | queued by chain | — DONE 14 Dec
| 6 | sf4-train-ablate (no_gan, filterbank × 5 folds) | A GPU | 5 (chain pushes) | queued by chain |
| 7 | sf4-student-extra: per-mode corr / spike / Higuchi on the corrector's saved OSF test outputs | A CPU | 5 | to write when 5 ends | — DONE 14 Dec
| 8 | Merge + statistics (Wilcoxon-Holm, bootstrap CI on per-record/per-session scores; R1–R6 table) | laptop, seconds (JSON only) | 4, 5, 6, 7 | after |
| 9 | Fill the journal draft (results, figures list, limitations G1/G2/G5) | laptop | 8 | after |

Rules: account A for GPU; B for CPU; JSON/log downloads only; check every 1.5 h; if AutoVMD changes K/α → rebuild caches (job 2, osf prep) before 5.
- [x] 14 Dec: K=4/α=2000 kept (brain-cost check; 3/500 = sensitivity row). Teacher threshold → averaged rest floor + 2 SD; teacher rerun.
