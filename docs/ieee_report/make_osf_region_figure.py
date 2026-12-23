"""Raw OSF waveforms from the front to the back of the head, and eye-signal strength per region.

(a) one blink trial and (b) one horizontal trial of a test participant, same microvolt scale for every electrode;
(c) amplitude and (d) |r| with the EOG per region, mean and SD over the 27 participants (osf_region_stats.json).
  python make_osf_region_figure.py --osf DIR/Dataset1_OSF
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import make_figures_final as mf  # rcParams, savefig
from osf_region_stats import HERE, NAMES19, map_to_19, osf_trials

plt = mf.plt
SESSION = "study03/study03_p21_prep.set"
CH = [("F7", "frontal"), ("F8", "frontal"), ("FZ", "frontal"), ("CZ", "central"), ("T5", "temporal"), ("PZ", "parietal"),
      ("O1", "occipital"), ("O2", "occipital")]
COL = {"frontal": "#4E79A7", "central": "#59A14F", "temporal": "#F28E2B", "parietal": "#B07AA1", "occipital": "#E15759"}


def median_trial(trials, cond, rows):
    """The trial whose frontal amplitude is the median of its condition, so the example is typical, not picked."""
    idx = [i for i, t in enumerate(trials) if t["condition"] == cond]
    amp = [np.mean([trials[i]["eeg"][rows[c]].std() for c, g in CH if g == "frontal"]) for i in idx]
    return trials[idx[int(np.argsort(amp)[len(amp) // 2])]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--osf", required=True); a = ap.parse_args()
    warnings.simplefilter("ignore")
    trials, meta = osf_trials(Path(a.osf) / SESSION)
    rows = dict(zip(NAMES19, map_to_19(meta["channel_names"])))
    st = json.loads((HERE / "osf_region_stats.json").read_text())["region"]
    fig = plt.figure(figsize=(7.16, 3.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1], wspace=0.36, hspace=0.62)
    for j, (cond, title, e) in enumerate(((4, "(a) Blinks", 1), (2, "(b) Horizontal eye movements", 0))):
        ax = fig.add_subplot(gs[:, j]); t = median_trial(trials, cond, rows)
        n = 1024; tt = np.arange(n) / 200; step = 75
        eog = t["eyes"][e][:n]; eog = eog / np.abs(eog).max() * 32
        ax.plot(tt, eog, color="#222222", lw=0.9)
        labs = ["VEOG" if e else "HEOG"]
        for i, (c, g) in enumerate(CH, 1):
            ax.plot(tt, t["eeg"][rows[c]][:n] - i * step, color=COL[g], lw=0.7); labs.append(c.title() if c[0] != "T" else c)
        ax.set_yticks([-i * step for i in range(len(CH) + 1)]); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False); ax.set_xlabel("Time (s)"); ax.set_title(title, loc="left")
        ax.set_ylim(-len(CH) * step - 45, 75)
        ax.plot([5.3, 5.3], [-len(CH) * step - 20, -len(CH) * step + 30], color="black", lw=1.4, clip_on=False)
        ax.text(5.2, -len(CH) * step - 40, "50 µV", fontsize=6.3, va="center", ha="right")
        ax.set_xlim(0, 5.3)
    regs = list(COL); xs = np.arange(len(regs))
    names = ["F", "C", "T", "P", "O"]
    ax = fig.add_subplot(gs[0, 2])
    for k, (c, lab, h) in enumerate((("rest", "rest", "#BAB0AC"), ("blink", "blink", "#4E79A7"))):
        m, s = zip(*[st[f"{c}|{g}|sd"][:2] for g in regs])
        ax.bar(xs + (k - 0.5) * 0.38, m, 0.36, yerr=s, color=h, error_kw=dict(lw=0.6), label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylabel("SD (µV)"); ax.set_title("(c) Amplitude", loc="left")
    ax.legend(fontsize=6.3)
    ax = fig.add_subplot(gs[1, 2])
    for k, (c, lab, h) in enumerate((("blink", "blink", "#4E79A7"), ("horizontal", "horizontal", "#F28E2B"))):
        m, s = zip(*[st[f"{c}|{g}|r"][:2] for g in regs])
        ax.bar(xs + (k - 0.5) * 0.38, m, 0.36, yerr=s, color=h, error_kw=dict(lw=0.6), label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("|r| with EOG"); ax.set_title("(d) Correlation", loc="left"); ax.legend(fontsize=6.3, ncol=2, loc="upper right")
    mf.savefig(fig, "rf_osf_regions")


if __name__ == "__main__":
    main()
