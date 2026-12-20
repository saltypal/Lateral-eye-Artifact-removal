"""Before/after signal figures for the final report (colour).

Source: the example windows saved by the held-out 2-fold pilot (fold-0 model) and by the CNN-LSTM (fold 0) in their
result JSON files. These models never saw the OSF test participants or the fold-0 Klados test recordings, so every
trace here is held out. Per condition the saved window is the middle eye/rest window of the OSF test set.

Figures (figures/final/*.png, figure_sources/final/*.svg):
  rf_sig_osf        horizontal, vertical, blink and rest windows on F7 and F8: before, after (no EOG, estimated EOG),
                    shaded where SuperFrontalGAN removed signal, EOG trace underneath
  rf_sig_rest       resting EEG before/after on F7/F8, its spectrum, and per-participant rest change (always/gated)
  rf_sig_klados     a held-out Klados window on Fp1 and F8 with the clean truth
  rf_sig_compare    SuperFrontalGAN against the CNN-LSTM on the same horizontal and blink windows
  rf_participants   per-participant eye signal left on OSF (uncorrected -> final model, no EOG)
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import welch  # noqa: E402

from final_results import EXP, REPO, Results  # noqa: E402

FINAL_EX = REPO / "results" / "kaggle_examples_r3c" / "examples.json"   # final-model windows (pushed by the parent run)


def final_examples_available():
    return FINAL_EX.exists()

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "final"; SRC = HERE / "figure_sources" / "final"
FS = 200
NAMES = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"]
F7, F8, FP1 = 4, 5, 0
# palette (shared with make_figures_final)
C = dict(before="#E15759", none="#4E79A7", est="#B07AA1", real="#59A14F", clean="#222222", eog="#59A14F",
         cnn="#F28E2B", shade="#F1CE63", grey="#9C9C9C")
COND = [("osf_H", "Horizontal eye movement", 0), ("osf_V", "Vertical eye movement", 1), ("osf_B", "Blink", 1),
        ("osf_rest", "Rest (no task)", 1)]


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(SRC / f"{name}.svg"); plt.close(fig)


def load():
    """Example windows: the final SuperFrontalGAN when examples.json exists, else the earlier fold-0 model.
    Returns (examples per mode, CNN-LSTM examples, extra windows per mode or None)."""
    c = json.loads((EXP / "kaggle/main/runs/fold0/cnnlstm2.json").read_text())["modes"]
    if final_examples_available():
        g = json.loads(FINAL_EX.read_text())["modes"]
        return ({md: g[md]["examples"] for md in ("none", "est", "real")}, c["none"]["examples"],
                {md: g[md].get("extra") for md in ("none", "est", "real")})
    g = json.loads((EXP / "kaggle_v3pilot/runs/fold0/gan3.json").read_text())["modes"]
    return {md: g[md]["examples"] for md in ("none", "est", "real")}, c["none"]["examples"], None


def fig_more(extra):
    """Extra windows: two more per OSF eye condition (F7 or F8, whichever carries more artifact) and two more Klados
    windows on Fp1 with the clean truth."""
    t = np.arange(1024) / FS
    rows = [("osf_H", "Sideways", 0), ("osf_V", "Vertical", 1), ("osf_B", "Blink", 1), ("klados", "Klados †", None)]
    fig, ax = plt.subplots(len(rows), 2, figsize=(7.16, 5.4), sharex=True)
    for i, (key, title, ei) in enumerate(rows):
        for j, w in enumerate(extra["none"][key][:2]):
            a = ax[i, j]; x = np.array(w["x"]); y = np.array(w["y"])
            if key == "klados":
                ch = FP1; a.plot(t, np.array(w["s"])[ch], color=C["grey"], lw=0.7, label="clean truth")
                lab = f"{title}, recording {w.get('rec', '')}, Fp1"
            else:
                ch = F7 if np.abs(x[F7] - y[F7]).max() >= np.abs(x[F8] - y[F8]).max() else F8
                eog = np.array(w["eog"])[ei]
                r0 = abs(np.corrcoef(x[ch], eog)[0, 1]); r1 = abs(np.corrcoef(y[ch], eog)[0, 1])
                a.text(0.99, 0.95, f"|r| with EOG {r0:.2f} → {r1:.2f}", transform=a.transAxes, ha="right", va="top",
                       fontsize=6.2, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
                lab = f"{title}, window {j + 1}, {NAMES[ch]}"
            for s0, s1 in removal_spans(x[ch], y[ch]):
                a.axvspan(s0, s1, color=C["shade"], alpha=0.35, lw=0)
            a.plot(t, x[ch], color=C["before"], lw=0.8, label="before")
            a.plot(t, y[ch], color=C["none"], lw=0.9, label="after, no EOG")
            a.set_title(lab, loc="left", fontsize=7.2, fontweight="bold"); a.tick_params(labelsize=6.3)
            if j == 0:
                a.set_ylabel("µV")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    h, l = ax[-1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    savefig(fig, "rf_sig_more")


def removal_spans(x, y, min_uv=5.0, frac=0.2, smooth=0.25):
    """Sample spans where SuperFrontalGAN removed signal: smoothed |x - y| above max(min_uv, frac * its max)."""
    d = np.abs(np.asarray(x) - np.asarray(y))
    k = max(1, int(smooth * FS)); env = np.convolve(d, np.ones(k) / k, mode="same")
    on = env > max(min_uv, frac * env.max())
    spans, start = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > 0.1 * FS:
                spans.append((start / FS, i / FS))
            start = None
    return spans


def fig_osf(ex):
    t = np.arange(1024) / FS
    fig = plt.figure(figsize=(7.16, 6.0))
    gs = fig.add_gridspec(len(COND) * 3, 2, height_ratios=[3, 1, 0.5] * len(COND), hspace=0.08, wspace=0.12)
    for r, (key, title, eog_i) in enumerate(COND):
        e0 = ex["none"][key]
        x = np.array(e0["x"]); eog = np.array(e0["eog"])[eog_i]
        for col, ch in enumerate((F7, F8)):
            ax = fig.add_subplot(gs[3 * r, col]); axe = fig.add_subplot(gs[3 * r + 1, col], sharex=ax)
            yn = np.array(ex["none"][key]["y"])[ch]; ye = np.array(ex["est"][key]["y"])[ch]
            for a, b in removal_spans(x[ch], yn):
                ax.axvspan(a, b, color=C["shade"], alpha=0.35, lw=0)
            ax.plot(t, x[ch], color=C["before"], lw=0.8, label="before (input)")
            ax.plot(t, ye, color=C["est"], lw=0.7, alpha=0.9, label="after, estimated EOG")
            ax.plot(t, yn, color=C["none"], lw=0.9, label="after, no EOG")
            axe.plot(t, eog, color=C["eog"], lw=0.8)
            axe.set_yticks([]); axe.spines["left"].set_visible(False)
            axe.text(0.005, 0.85, "HEOG" if eog_i == 0 else "VEOG", transform=axe.transAxes, fontsize=6.5, color=C["eog"],
                     va="top")
            r_b = abs(np.corrcoef(x[ch], eog)[0, 1]); r_n = abs(np.corrcoef(yn, eog)[0, 1])
            r_e = abs(np.corrcoef(ye, eog)[0, 1])
            ax.text(0.99, 0.96, f"|r| with EOG: {r_b:.2f} → {r_n:.2f} (no EOG), {r_e:.2f} (est.)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            ax.set_title(f"{title}, {NAMES[ch]}", loc="left", fontsize=7.5, fontweight="bold")
            if np.abs(x[ch] - yn).max() < 0.5:
                ax.text(0.01, 0.04, "output = input (nothing removed)", transform=ax.transAxes, fontsize=6.5,
                        color=C["none"], bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            plt.setp(ax.get_xticklabels(), visible=False)
            axe.tick_params(labelsize=6.3)
            if r == len(COND) - 1:
                axe.set_xlabel("Time (s)")
            else:
                plt.setp(axe.get_xticklabels(), visible=False)
            if col == 0:
                ax.set_ylabel("µV")
    h, l = fig.axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=C["shade"], alpha=0.35)); l.append("removal active (no EOG)")
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.995), fontsize=7)
    fig.subplots_adjust(top=0.92)
    savefig(fig, "rf_sig_osf")


def fig_rest(ex, r):
    e = ex["none"]["osf_rest"]; x = np.array(e["x"]); y = np.array(e["y"]); m = np.array(e["mask"])
    t = np.arange(1024) / FS
    fig = plt.figure(figsize=(7.16, 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1.15], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    for k, (ch, off) in enumerate(((F7, 0), (F8, -30))):
        ax.plot(t, x[ch] + off, color=C["before"], lw=1.6, alpha=0.55, label="before" if k == 0 else None)
        ax.plot(t, y[ch] + off, color=C["none"], lw=0.7, label="after (no EOG)" if k == 0 else None)
        ax.text(5.15, off, NAMES[ch], va="center", fontsize=7)
    d = np.abs(x - y)[m].max()
    ax.set_title(f"(a) Rest window, max |change| = {d:.2f} µV", loc="left")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("µV (F8 offset −30)"); ax.legend(loc="lower left", fontsize=6.5, ncol=2)
    ax2 = fig.add_subplot(gs[1])
    f, px = welch(x[m], FS, nperseg=256); _, py = welch(y[m], FS, nperseg=256)
    sel = (f >= 0.5) & (f <= 40)
    ax2.semilogy(f[sel], px.mean(0)[sel], color=C["before"], lw=2.2, alpha=0.55, label="before")
    ax2.semilogy(f[sel], py.mean(0)[sel], color=C["none"], lw=0.8, label="after")
    for lo, hi, nm in ((8, 13, "α"), (13, 30, "β")):
        ax2.axvspan(lo, hi, color="#BAB0AC", alpha=0.18, lw=0); ax2.text((lo + hi) / 2, ax2.get_ylim()[1] * 0.6, nm,
                                                                        ha="center", fontsize=7)
    ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("PSD (µV²/Hz)"); ax2.set_title("(b) Rest spectrum, 5 channels",
                                                                                     loc="left")
    ax2.legend(fontsize=6.5, loc="lower left")
    ax3 = fig.add_subplot(gs[2])
    pa = r.osf_part("final", "rest_change", "none"); pg = r.osf_part("final", "rest_change", "none", "gated")
    parts = sorted(pa); xs = np.arange(len(parts))
    ax3.bar(xs - 0.2, [100 * pa[p] for p in parts], 0.4, color=C["none"], label="always")
    ax3.bar(xs + 0.2, [100 * pg[p] for p in parts], 0.4, color=C["real"], label="gated")
    ax3.set_xticks(xs); ax3.set_xticklabels(parts, rotation=45, fontsize=6.3)
    ax3.set_ylabel("Rest change (%)"); ax3.set_title("(c) Final model, per participant", loc="left")
    ax3.legend(fontsize=6.5)
    savefig(fig, "rf_sig_rest")


def fig_klados(ex):
    e = ex["none"]["klados"]; x = np.array(e["x"]); s = np.array(e["s"]); yn = np.array(e["y"])
    ye = np.array(ex["est"]["klados"]["y"]); yr = np.array(ex["real"]["klados"]["y"])
    t = np.arange(1024) / FS
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 3.3), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for col, ch in enumerate((FP1, F8)):
        a = ax[0, col]
        a.plot(t, x[ch], color=C["before"], lw=0.8, label="contaminated x")
        a.plot(t, s[ch], color=C["clean"], lw=1.6, alpha=0.45, label="clean truth s")
        a.plot(t, yn[ch], color=C["none"], lw=0.8, label="SuperFrontalGAN, no EOG")
        a.plot(t, yr[ch], color=C["real"], lw=0.7, ls="--", label="SuperFrontalGAN, real EOG")
        snr = lambda y: 10 * np.log10((s[ch] ** 2).sum() / ((y - s[ch]) ** 2).sum())  # noqa: E731
        a.set_title(f"{NAMES[ch]}: SNR {snr(x[ch]):.1f} → {snr(yn[ch]):.1f} dB (no EOG), {snr(ye[ch]):.1f} (est.), "
                    f"{snr(yr[ch]):.1f} (real)", loc="left", fontsize=7)
        b = ax[1, col]
        b.plot(t, yn[ch] - s[ch], color=C["none"], lw=0.7, label="error, no EOG")
        b.plot(t, yr[ch] - s[ch], color=C["real"], lw=0.7, label="error, real EOG")
        b.set_xlabel("Time (s)")
        if col == 0:
            a.set_ylabel("µV"); b.set_ylabel("ŝ − s (µV)")
    ax[0, 0].legend(fontsize=6.3, ncol=2, loc="upper left"); ax[1, 0].legend(fontsize=6.3, ncol=2, loc="upper left")
    fig.tight_layout(h_pad=0.4)
    savefig(fig, "rf_sig_klados")


def fig_compare(ex, cn):
    t = np.arange(1024) / FS
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.1), sharey=False)
    for a, (key, ch, title, eog_i) in zip(ax, (("osf_H", F8, "Horizontal, F8", 0), ("osf_B", F7, "Blink, F7", 1))):
        x = np.array(ex["none"][key]["x"])[ch]; y = np.array(ex["none"][key]["y"])[ch]
        yc = np.array(cn[key]["y"])[ch]; eog = np.array(ex["none"][key]["eog"])[eog_i]
        r_ = lambda v: abs(np.corrcoef(v, eog)[0, 1])  # noqa: E731
        a.plot(t, x, color=C["before"], lw=0.8, label=f"before (|r| {r_(x):.2f})")
        a.plot(t, yc, color=C["cnn"], lw=0.8, label=f"CNN-LSTM (|r| {r_(yc):.2f})")
        a.plot(t, y, color=C["none"], lw=0.9, label=f"SuperFrontalGAN (|r| {r_(y):.2f})")
        a.set_title(f"{title}, no EOG at inference", loc="left"); a.set_xlabel("Time (s)")
        a.legend(fontsize=6.3, loc="upper right")
    ax[0].set_ylabel("µV")
    fig.tight_layout(w_pad=1.5)
    savefig(fig, "rf_sig_compare")


def fig_participants(r):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for a, (k, title) in zip(ax, (("H", "Horizontal"), ("V", "Vertical"), ("B", "Blink"))):
        raw = r.osf_part("final", f"raw_{k}"); fin = r.osf_part("final", f"corr_{k}")
        cnn = r.osf_part("cnn", f"corr_{k}")
        parts = sorted(raw); ys = np.arange(len(parts))
        for yv, p in zip(ys, parts):
            a.plot([raw[p], fin[p]], [yv, yv], color="#BAB0AC", lw=1.2, zorder=1)
        a.scatter([raw[p] for p in parts], ys, color=C["before"], s=16, zorder=2, label="uncorrected")
        a.scatter([cnn[p] for p in parts], ys, color=C["cnn"], s=14, marker="D", zorder=2, label="CNN-LSTM")
        a.scatter([fin[p] for p in parts], ys, color=C["none"], s=18, zorder=3, label="SuperFrontalGAN")
        a.set_title(title, loc="left"); a.set_xlabel("|r| with EOG (no EOG input)"); a.set_xlim(0, 1)
        a.set_yticks(ys); a.set_yticklabels(parts, fontsize=6.5)
    ax[0].legend(fontsize=6.3, loc="lower right")
    fig.tight_layout(w_pad=1.0)
    savefig(fig, "rf_participants")


def main(r=None):
    r = r or Results()
    FIG.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    ex, cn, extra = load()
    fig_osf(ex); fig_rest(ex, r); fig_klados(ex); fig_compare(ex, cn); fig_participants(r)
    if extra and extra.get("none"):
        fig_more(extra)
    print("signal figures written")


if __name__ == "__main__":
    import make_figures_final  # noqa: F401  (rcParams)
    main()
