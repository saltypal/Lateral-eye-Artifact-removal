"""Combine the five held-out folds (results/kaggle_cv5) into one summary, paired by recording with every baseline.

Each of the 53 Klados recordings is scored once, by the fold model that never saw it.
Usage: python cv5_summary.py   ->  results/kaggle_cv5/cv5_summary.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CV, BASE, CNN = Path("results/kaggle_cv5"), Path("results/baselines_out"), Path("results/kaggle/main/runs")
MODES = ("none", "est", "real")
load = lambda p: json.loads(Path(p).read_text())  # noqa: E731


def by_recording(blocks):
    """Five per-fold score blocks -> SNR of recordings 0..52 in order."""
    d = {}
    for b in blocks:
        d.update(zip(b["per_recording"]["recs"], b["per_recording"]["snr"]))
    assert sorted(d) == list(range(53)), "every recording must be tested exactly once"
    return np.array([d[r] for r in range(53)])


def paired(a, b):
    return dict(mean_gain_db=float((a - b).mean()), recordings_won=int((a > b).sum()), n=len(a),
                wilcoxon_p=float(wilcoxon(a - b).pvalue))


def main():
    G = [load(CV / f"runs/fold{f}/gan3.json")["modes_snrbest"] for f in range(5)]
    W = [load(CV / f"wholehead_fold{f}.json") for f in range(5)]
    n = np.array([w["windows"] for w in W], float)
    avg = lambda x: float(np.dot(n, x) / n.sum())  # noqa: E731  window-weighted over folds
    out = dict(note="held-out 5-fold CV, 53 recordings, 477 windows; averages are window-weighted, sd is over recordings",
               sfgan={}, baselines={}, wholehead={})
    snr = {}
    for m in MODES:
        snr[m] = by_recording([g[m]["klados_always"] for g in G])
        out["sfgan"][m] = dict(snr=float(snr[m].mean()), snr_sd=float(snr[m].std(ddof=1)), snr_min=float(snr[m].min()),
                               snr_per_fold=[g[m]["klados_always"]["snr"] for g in G],
                               snr_gated=avg([g[m]["klados_gated"]["snr"] for g in G]),
                               snr_physics=avg([g[m]["kphys_always"]["snr"] for g in G]),
                               rrmse=avg([g[m]["klados_always"]["rrmse"] for g in G]),
                               cc=avg([g[m]["klados_always"]["cc"] for g in G]),
                               clean_change=avg([g[m]["clean_input_always"]["mean"] for g in G]),
                               clean_change_max=max(g[m]["clean_input_always"]["max"] for g in G),
                               clean_change_gated=avg([g[m]["clean_input_gated"]["mean"] for g in G]),
                               osf={k: float(np.mean([g[m]["osf_always"][k] for g in G]))
                                    for k in ("corr_H", "corr_V", "corr_B", "rest_change")})
    cnn = [load(CNN / f"fold{f}/cnnlstm2.json")["modes"]["none"] for f in range(5)]
    base = {p.stem: ([load(p)["klados"][str(f)] for f in range(5)], load(p)["clean_input"]["mean"])
            for p in sorted(BASE.glob("*.json"))}
    base["cnn_lstm"] = ([c["klados_always"] for c in cnn], avg([c["clean_input_always"]["mean"] for c in cnn]))
    for name, (blocks, clean) in base.items():
        for b, g in zip(blocks, G):  # same windows in, or the pairing means nothing
            assert abs(b["snr_in"] - g["none"]["klados_always"]["snr_in"]) < 1e-3, name
        s = by_recording(blocks)
        out["baselines"][name] = dict(snr=float(s.mean()), clean_change=clean,
                                      sfgan_none_vs_it=paired(snr["none"], s), sfgan_est_vs_it=paired(snr["est"], s))
    for r in W[0]["rows"]:
        out["wholehead"][r] = {g: avg([w["rows"][r][g]["snr"] for w in W]) for g in ("frontal", "non-frontal", "whole")}
    pick = lambda t: avg([w["rows"][t.format(f"{w['k_val']:g}")]["whole"]["snr"] for w in W])  # noqa: E731
    out["wholehead_k_from_validation"] = dict(
        k_per_fold=[w["k_val"] for w in W], asr_whole_head=pick("ASR k={} whole head (all 19 ch)"),
        **{f"sfgan_{m}_asr_back": pick(f"SF-GAN [{m}] + ASR k={{}} back") for m in MODES},
        **{f"sfgan_{m}_back_unchanged": out["wholehead"][f"SF-GAN [{m}] + back unchanged"]["whole"] for m in MODES})
    out["asr_clean_change"] = {k: avg([w["clean_input_change"][k] for w in W]) for k in W[0]["clean_input_change"]}
    (CV / "cv5_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("sfgan", "baselines", "wholehead_k_from_validation")}, indent=1))


if __name__ == "__main__":
    main()
