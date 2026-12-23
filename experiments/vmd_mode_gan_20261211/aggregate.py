"""Aggregate gan_stage results: fold table + paired per-recording statistics.

Every Klados recording is a test recording in exactly one fold, so per-recording scores
from the 5 folds form one paired sample (~53 recordings) per arm.

  python aggregate.py RUNS_DIR [OUT_PREFIX]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PAIRS = [("vmd_gan", "fb_gan", "VMD vs matched filterbank (GAN)"),
         ("vmd_sup", "fb_sup", "VMD vs matched filterbank (no GAN)"),
         ("vmd_gan", "vmd_sup", "GAN vs no GAN (VMD)"),
         ("fb_gan", "fb_sup", "GAN vs no GAN (filterbank)"),
         ("vmd_gan", "raw_gan", "VMD vs raw input (GAN)")]
METRICS = ["snr_whole", "snr_frontal", "snr_nonfrontal", "rrmse_t", "rrmse_f", "cc", "clean_input_change"]


def bootstrap_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(runs, prefix):
    results = [json.loads(p.read_text()) for p in Path(runs).glob("*/result.json")]
    by_arm = defaultdict(list)
    for r in results:
        by_arm[(r["arm"], r["seed"])].append(r)
    lines = ["# VMD mode-gated GAN: 5-fold Klados results", "",
             "Fold-level mean ± SD of test metrics (EEG-only inference).", "",
             "| Arm | Seed | Folds | " + " | ".join(METRICS) + " |",
             "|---|---:|---:|" + "---:|" * len(METRICS)]
    table = {}
    for (arm, seed), rs in sorted(by_arm.items()):
        row = {m: (float(np.mean([r["test"][m] for r in rs])), float(np.std([r["test"][m] for r in rs])))
               for m in METRICS}
        table[f"{arm}_s{seed}"] = dict(folds=sorted(r["fold"] for r in rs), **row)
        lines.append(f"| {arm} | {seed} | {len(rs)} | " +
                     " | ".join(f"{v[0]:.3f} ± {v[1]:.3f}" for v in row.values()) + " |")

    def per_record(arm, seed, metric):
        out = {}
        for r in by_arm.get((arm, seed), []):
            for rec, m in r["test"]["per_record"].items():
                out[int(rec)] = m[metric]
        return out

    lines += ["", "Paired per-recording comparisons (positive Δ favours the first arm for SNR/CC;",
              "for RRMSE and clean-input change, negative Δ favours the first arm).", "",
              "| Comparison | Metric | n | mean Δ | 95% bootstrap CI | Wilcoxon p | first arm wins |",
              "|---|---|---:|---:|---|---:|---:|"]
    stats = []
    seeds = sorted({s for _, s in by_arm})
    for a_, b_, label in PAIRS:
        for seed in seeds:
            for metric in ("snr_whole", "snr_frontal", "rrmse_f", "clean_input_change"):
                pa, pb = per_record(a_, seed, metric), per_record(b_, seed, metric)
                common = sorted(set(pa) & set(pb))
                if len(common) < 6:
                    continue
                d = np.array([pa[k] - pb[k] for k in common])
                lo, hi = bootstrap_ci(d)
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                better = (d > 0) if metric.startswith("snr") else (d < 0)
                stats.append(dict(comparison=label, seed=seed, metric=metric, n=len(common),
                                  mean_delta=float(d.mean()), ci=[lo, hi], p=p, wins=int(better.sum())))
                lines.append(f"| {label} (seed {seed}) | {metric} | {len(common)} | {d.mean():+.3f} | "
                             f"[{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {int(better.sum())}/{len(common)} |")
    Path(prefix + ".md").write_text("\n".join(lines) + "\n")
    Path(prefix + ".json").write_text(json.dumps(dict(table=table, paired=stats), indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(Path(sys.argv[1]) / "summary"))
