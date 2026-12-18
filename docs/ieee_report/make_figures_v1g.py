"""Figures for the IEEE-format Super Frontal report (clean black/grey style, Liberation Sans).

  python make_figures_v1g.py --results ../../experiments/super_frontal_v1gan/results --klados DIR
Writes figures/*.png (300 dpi) and figure_sources/*.{drawio,svg} for the pipeline diagram.
Result figures are skipped (with a note) when the Kaggle results are not there yet.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; SRC = HERE / "figure_sources"
sys.path.insert(0, str(SRC))
from paper_fig_lib import Box, Fig, Line, Text, arrow, write_drawio, write_png, write_svg  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": "#222222",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "svg.fonttype": "none"})
COL, WIDE = 3.45, 7.16          # IEEE column and page widths (in)
GREYS = ["#000000", "#555555", "#8C8C8C", "#BDBDBD", "#DDDDDD"]
HATCH = ["", "////", "....", "xxx", "\\\\\\\\", "---"]

ARMS = ["sf21_k3a500", "mlp2_k3a2000", "mlp2", "cnnlstm2", "gan2_noeog", "gan2_nopair", "gan2_k3a2000", "gan2"]
MAIN = "gan2"
LABEL = {"raw": "Raw", "vme_gmetv": "VME-GMETV", "eog_reg": "EOG regr.*", "sf21_k3a500": "21/10 K3/α500*",
         "sf21_k3a2000": "21/10 K3/α2000*", "mlp2_k3a2000": "MLP K3/α2000", "mlp2": "MLP K3/α500", "cnnlstm2": "CNN-BiLSTM",
         "gan2_noeog": "GAN no-EOG", "gan2_nopair": "GAN no D-pair", "gan2_k3a2000": "GAN K3/α2000", "gan2": "SF-GAN (ours)"}
MODE_LABEL = {"real": "real EOG", "est": "estimated EOG", "none": "no EOG"}


# ------------------------------------------------------------------------------------------- pipeline diagram
def pipeline():
    f = Fig("fig1_pipeline", 1190, 400)
    y, h = 112, 74
    boxes = [(5, 150, "Frontal EEG\n(7 channels,\n5.12 s window)"), (190, 140, "Detector\n(CNN-LSTM)"),
             (378, 165, "VMD per channel\n(Auto-VMD:\nK = 3, α = 500)"), (580, 190, "Mode-gate generator\n(CNN-BiLSTM)\ngates m{_:k}(t) ∈ [0, 1]"),
             (808, 165, "Artifact estimate\nΣ{_:k} m{_:k}(t) u{_:k}(t)\nsubtracted once"), (1010, 175, "Clean frontal EEG")]
    for x, w, t in boxes:
        f.add(Box(x, y, w, h, sw=1.4), Text(x, y, w, h, t, size=13))
    for i in range(5):
        a = boxes[i][0] + boxes[i][1]; b = boxes[i + 1][0]
        f.add(arrow((a, y + h / 2), (b, y + h / 2)))
    f.add(Text(320, y - 26, 68, 22, "p ≥ θ", size=12, italic=True))
    # optional eye reference (inference, if available)
    f.add(Box(560, 8, 230, 66, sw=1.4), Text(560, 8, 230, 66, "Eye reference (optional)\nreal EOG · EEG estimate · none", size=12))
    f.add(arrow((675, 74), (675, y)))
    f.add(Text(690, 80, 120, 22, "+ source flag", size=12, italic=True, align="left"))
    # bypass: detector says no eye artifact -> window returned unchanged
    bx = 190 + 70; by = y + h + 32
    f.add(arrow((bx, y + h), (bx, by), (1097, by), (1097, y + h)))
    f.add(Text(280, by + 4, 280, 22, "p < θ: window returned unchanged", size=12, italic=True))
    # training-only parts
    ty, th = 285, 70
    f.add(Box(560, ty, 230, th, dashed=True, sw=1.3),
          Text(560, ty, 230, th, "Four judges (training)\nwaveform · slow · spectrogram\n· clean reference", size=12))
    f.add(arrow((675, ty), (675, y + h), dashed=True))
    f.add(Box(808, ty, 365, th, dashed=True, sw=1.3),
          Text(808, ty, 365, th, "Training targets: Klados clean EEG and\nphysics mixtures; neural preservation,\nidentity, Higuchi; OSF EOG (training only)", size=12))
    f.add(arrow((890, ty), (890, y + h), dashed=True))
    f.add(Box(5, ty, 530, th, dashed=True, sw=1.3),
          Text(5, ty, 530, th, "Non-frontal channels: ASR family (companion study)\nRegional design: VMD front, ASR back", size=12))
    # legend
    f.add(Line([(5, 385), (45, 385)], arrow_end=False), Text(50, 376, 120, 18, "inference", size=11, align="left"),
          Line([(160, 385), (200, 385)], arrow_end=False, dashed=True), Text(205, 376, 160, 18, "training only / context", size=11, align="left"))
    warn = []
    write_drawio(f, SRC / f"{f.name}.drawio"); write_svg(f, SRC / f"{f.name}.svg"); write_png(f, FIG / f"{f.name}.png", warn.append)
    for w in warn:
        print("WARNING", w)


def architecture():
    f = Fig("fig_arch", 1190, 290)
    h = 66
    def row(y, label, items, gap=18):
        f.add(Text(0, y, 130, h, label, size=13, bold=True, align="left"))
        x = 135
        total = sum(w for w, _ in items) + gap * (len(items) - 1)
        scale = (1185 - 135) / total
        prev = None
        for w, t in items:
            w = w * scale
            f.add(Box(x, y, w, h, sw=1.3), Text(x, y, w, h, t, size=11.5))
            if prev is not None:
                f.add(arrow((prev, y + h / 2), (x, y + h / 2)))
            prev = x + w; x = x + w + gap * scale
    row(8, "(a) Detector", [(170, "7 frontal slots,\nmask, context\n(16 × 1024)"), (190, "3 × Conv1d (k 7, stride 2)\n+ BatchNorm + GELU"),
                            (120, "BiLSTM\n(64 per side)"), (120, "mean ‖ max\npooling"), (120, "p(eye artifact)\n130 k params")])
    row(110, "(b) Mode-gate\ngenerator", [(160, "u{_:1}, u{_:2}, u{_:3}, r, x,\ncontext, slot, eye\nref. + flag (19 × 1024)"), (105, "2 × Conv1d\n(k 9, 48)"),
                                           (105, "↓2 Conv1d\n(64)"), (105, "↓2 Conv1d\n(96)"), (110, "BiLSTM\n(64 per side)"),
                                           (115, "↑2 + skip\n↑2 + skip"), (140, "sigmoid gates\nm{_:k}(t), 4 × 1024\n393 k params")])
    row(212, "(c) Four\njudges", [(150, "output or clean\nwaveform\n(1 × 1024)"),
                                   (470, "D{_:wave}: SN-Conv1d at 200 Hz  ·  D{_:slow}: SN-Conv1d after ↓4\n"
                                         "D{_:spec}: SN-Conv2d on the log-STFT (all data)\n"
                                         "D{_:pair}: (input, candidate) pairs, only where clean EEG exists"),
                                   (150, "hinge loss:\nclean vs. output")])
    warn = []
    write_drawio(f, SRC / f"{f.name}.drawio"); write_svg(f, SRC / f"{f.name}.svg"); write_png(f, FIG / f"{f.name}.png", warn.append)
    for w in warn:
        print("WARNING", w)


# ----------------------------------------------------------------------------------------- VMD mode example
def modes_example(klados_dir):
    from vmdpy import VMD
    X = np.load(Path(klados_dir) / "klados_contaminated_eeg.npy", mmap_mode="r")
    S = np.load(Path(klados_dir) / "klados_pure_eeg.npy", mmap_mode="r")
    r, c, t0 = 0, 0, 2048
    x = np.asarray(X[r, c, t0:t0 + 1024], float); s = np.asarray(S[r, c, t0:t0 + 1024], float)
    t = np.arange(1024) / 200
    fig, axes = plt.subplots(5, 2, figsize=(WIDE, 4.6), sharex=True)
    for j, (K, a) in enumerate([(3, 2000), (3, 500)]):
        rms = np.sqrt(np.mean(x ** 2)); u, _, om = VMD(x / rms, a, 0, K, 0, 1, 1e-6); u = u * rms
        o = np.argsort(om[-1]); u = u[o]; cen = np.sort(om[-1]) * 200
        rows = [("EEG (Fp1)", x)] + [(f"Mode {k + 1} ({cen[k]:.1f} Hz)", u[k]) for k in range(K)] + [("Remainder", x - u.sum(0))]
        for i, (name, v) in enumerate(rows):
            ax = axes[i, j]
            ax.plot(t, v, color="#000000", lw=0.6)
            if i == 1:
                ax.plot(t, x - s, color="#8C8C8C", lw=0.9, ls="--", label="true eye artifact")
                if j == 0:
                    ax.legend(loc="upper right", fontsize=7)
            ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
            ax.tick_params(labelsize=7)
        axes[0, j].set_title(f"K = {K}, α = {a}" + (" (faculty V1)" if a == 2000 else " (Auto-VMD v2)"), fontsize=8)
        axes[-1, j].set_xlabel("Time (s)")
    fig.align_ylabels()
    fig.savefig(FIG / "fig2_modes.png"); plt.close(fig)


# --------------------------------------------------------------------------------------------- Auto-VMD
def autovmd(res_dir):
    d = json.loads((Path(res_dir) / "autovmd_v2.json").read_text())
    tab = d["table"]
    Ks = [3, 4, 5, 6, 8]; As = [500, 1000, 2000, 4000]
    J = np.array([[tab.get(f"{k}_{a}", {}).get("J", np.nan) for a in As] for k in Ks])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    im = a1.imshow(J, cmap="Greys", vmin=np.nanmin(J[J > 0]) - 0.05, vmax=np.nanmax(J) + 0.02, aspect="auto")
    for i in range(len(Ks)):
        for j in range(len(As)):
            v = J[i, j]; ok = tab[f"{Ks[i]}_{As[j]}"]["cap_rate"] <= 0.05 and tab[f"{Ks[i]}_{As[j]}"]["residual"] <= 0.05
            a1.text(j, i, f"{v:.2f}" + ("" if ok else "†"), ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmean(J) else "black", fontweight="bold" if (Ks[i], As[j]) == (3, 500) else "normal")
    a1.set_xticks(range(len(As)), As); a1.set_yticks(range(len(Ks)), Ks)
    a1.set_xlabel("α (bandwidth penalty)"); a1.set_ylabel("K (modes)")
    a1.set_title("(a) Selection score J", fontsize=8)
    for s in ("top", "right"):
        a1.spines[s].set_visible(True)
    for k, v in tab.items():
        if v["capture"] <= 0:
            continue
        ok = v["cap_rate"] <= 0.05 and v["residual"] <= 0.05
        a2.scatter(v["false_rest"], v["capture"], s=18, marker="o" if ok else "x", color="#000000" if ok else "#8C8C8C", lw=0.8)
        if k in ("3_500", "3_2000", "4_2000", "5_2000", "6_2000", "3_4000"):
            a2.annotate(f"K{v['K']}/α{v['alpha']}", (v["false_rest"], v["capture"]), xytext=(4, -3), textcoords="offset points", fontsize=6.5)
    a2.set_xlabel("Calm-EEG energy flagged as eye (rest trials)"); a2.set_ylabel("EOG energy captured by eye modes")
    a2.set_title("(b) Eye capture vs. brain cost", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig3_autovmd.png"); plt.close(fig)


# ------------------------------------------------------------------------------------------------ results
def load_runs(res_dir):
    """v2 runs, detector and baselines from results/kaggle; v1 runs (different arm names) from results/kaggle_v1."""
    runs = {}
    for p in sorted(Path(res_dir).glob("kaggle/*/runs/fold*/*.json")) + sorted(Path(res_dir).glob("kaggle_v1/*/runs/fold*/*.json")):
        if p.name in ("detector.json",):
            continue
        r = json.loads(p.read_text()); runs.setdefault(r["arm"], {})[int(p.parent.name[4:])] = r
    det = {}
    for p in sorted(Path(res_dir).glob("kaggle/*/runs/fold*/detector.json")):
        det.setdefault(int(p.parent.name[4:]), []).append(json.loads(p.read_text()))
    base = None
    bp = list(Path(res_dir).glob("kaggle/*/baselines.json"))
    if bp:
        base = json.loads(bp[0].read_text())
    return runs, det, base


def results(res_dir):
    runs, det, base = load_runs(res_dir)
    if not runs:
        print("no Kaggle results yet; result figures skipped"); return
    order = (["raw", "vme_gmetv"] if base else []) + [a for a in ARMS if a in runs]
    def kl(m, key="snr", tag="always"):
        if m in runs:
            return [runs[m][f]["test"][f"klados_{tag}"][key] for f in sorted(runs[m])]
        return [base["klados"][str(f)][m][key] for f in sorted(base["klados"], key=int)]
    def osf(m, key, tag="always"):
        if m in runs:
            return float(np.mean([runs[m][f]["test"][f"osf_{tag}"][key] for f in runs[m]]))
        return base["osf"][m][key]
    # Fig. 4 Klados SNR and band error
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.3))
    for i, m in enumerate(order):
        v = kl(m); a1.bar(i, np.mean(v), color="white", edgecolor="black", hatch=HATCH[i % len(HATCH)], lw=0.8)
        a1.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, s=6, color="#555555", zorder=3)
        b = kl(m, "band_mean"); a2.bar(i, np.mean(b), color="white", edgecolor="black", hatch=HATCH[i % len(HATCH)], lw=0.8)
    for a, yl, t in ((a1, "Output SNR (dB)", "(a) Klados test, frontal channels"), (a2, "Band-power error (dB)", "(b) Neural preservation (5 bands)")):
        a.set_xticks(range(len(order)), [LABEL[m] for m in order], rotation=35, ha="right", fontsize=7); a.set_ylabel(yl); a.set_title(t, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig4_klados.png"); plt.close(fig)
    # Fig. 5 OSF leftover eye and rest change, always-on and detector-gated
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.4))
    w = 0.8 / 3
    for i, m in enumerate(order):
        for j, c in enumerate("HVB"):
            axes[0].bar(i + (j - 1) * w, osf(m, f"corr_{c}"), w, color=GREYS[j + 1] if j else "white", edgecolor="black", lw=0.6,
                        label=["Horizontal", "Vertical", "Blink"][j] if i == 0 else None)
        rc = osf(m, "rest_change") if m != "raw" else 0
        axes[1].bar(i - 0.18, rc, 0.36, color="white", edgecolor="black", lw=0.6, label="always on" if i == 0 else None)
        if m in runs:
            axes[1].bar(i + 0.18, osf(m, "rest_change", "gated"), 0.36, color="#8C8C8C", edgecolor="black", lw=0.6,
                        label="Detector-gated" if i == len(order) - 1 else None)
    axes[0].set_ylabel("|corr| with EOG (frontal)"); axes[0].set_title("(a) Eye signal left on OSF test", fontsize=8)
    axes[1].set_ylabel("Rest-trial change (RMS ratio)"); axes[1].set_title("(b) Change to calm EEG", fontsize=8)
    for a in axes:
        a.set_xticks(range(len(order)), [LABEL[m] for m in order], rotation=35, ha="right", fontsize=7); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig5_osf.png"); plt.close(fig)
    # Fig. 6 example traces from the main arm, fold 0
    r0 = runs.get(MAIN, {}).get(0, {})
    ex = r0.get("examples") or r0.get("test", {}).get("examples")
    if ex:
        fig, axes = plt.subplots(3, 1, figsize=(COL, 3.6), sharex=True)
        t = np.arange(1024) / 200
        k = ex["klados"]; ax = axes[0]
        ax.plot(t, k["x"][0], color="#BDBDBD", lw=0.8, label="contaminated"); ax.plot(t, k["s"][0], color="#000000", lw=0.6, label="clean truth")
        ax.plot(t, k["y"][0], color="#555555", lw=0.8, ls="--", label="SF-GAN"); ax.set_title("(a) Klados, Fp1", fontsize=8); ax.legend(fontsize=6, ncol=3, loc="upper right")
        for ax, key, ch, title in ((axes[1], "osf_B", 2, "(b) OSF blink trial, F3"), (axes[2], "osf_H", 5, "(c) OSF horizontal trial, F8")):
            o = ex.get(key)
            if not o:
                continue
            ax.plot(t, o["x"][ch], color="#BDBDBD", lw=0.8, label="recorded"); ax.plot(t, o["y"][ch], color="#000000", lw=0.6, label="SF-GAN")
            e = np.array(o["eog"][1 if key == "osf_B" else 0]); xs = np.array(o["x"][ch])
            ax.plot(t, e / (np.std(e) + 1e-9) * np.std(xs) * 0.5 - 3 * np.std(xs), color="#8C8C8C", lw=0.6, ls=":", label="EOG (scaled, offset)")
            ax.set_title(title, fontsize=8); ax.legend(fontsize=6, ncol=3, loc="upper right")
        for ax in axes:
            ax.set_ylabel("µV", fontsize=7); ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout(); fig.savefig(FIG / "fig6_examples.png"); plt.close(fig)
    # Fig. 7 mean gate per stream and condition (main arm)
    if MAIN in runs:
        G = np.mean([[runs[MAIN][f]["test"]["mean_gate_osf"][c] for c in ("rest", "H", "V", "B")] for f in runs[MAIN]], 0)
        fig, ax = plt.subplots(figsize=(COL, 1.9))
        names = ["Mode 1", "Mode 2", "Mode 3", "Remainder"]
        for j in range(G.shape[1]):
            ax.bar(np.arange(4) + (j - 1.5) * 0.2, G[:, j], 0.2, color=GREYS[j] if j else "black", edgecolor="black", lw=0.5, label=names[j])
        ax.set_xticks(range(4), ["Rest", "Horizontal", "Vertical", "Blink"]); ax.set_ylabel("Mean gate m_k")
        ax.legend(fontsize=6.5, ncol=4, loc="upper left"); ax.set_title("What SF-GAN removes on OSF test (mean gate)", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "fig7_gates.png"); plt.close(fig)
    # Fig. 8 one model, three eye-reference sources
    arms = [m for m in ("gan2", "cnnlstm2", "gan2_k3a2000", "gan2_nopair", "sf21_k3a500") if m in runs]
    if arms:
        fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.3))
        w = 0.8 / 3
        for i, m in enumerate(arms):
            for j, md in enumerate(("real", "est", "none")):
                fs = [f for f in runs[m] if md in runs[m][f].get("modes", {})]
                if not fs:
                    continue
                snr = np.mean([runs[m][f]["modes"][md]["klados_always"]["snr"] for f in fs])
                cb = np.mean([runs[m][f]["modes"][md]["osf_always"]["corr_B"] for f in fs])
                kw = dict(color=["black", "#8C8C8C", "white"][j], edgecolor="black", lw=0.6, label=MODE_LABEL[md] if i == 0 else None)
                axes[0].bar(i + (j - 1) * w, snr, w, **kw); axes[1].bar(i + (j - 1) * w, cb, w, **kw)
        axes[0].set_ylabel("Klados SNR (dB)"); axes[0].set_title("(a) Klados test, frontal", fontsize=8)
        axes[1].set_ylabel("|corr| with VEOG, blinks"); axes[1].set_title("(b) Blink signal left on OSF test", fontsize=8)
        for a in axes:
            a.set_xticks(range(len(arms)), [LABEL[m] for m in arms], rotation=25, ha="right", fontsize=7); a.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "fig8_eogmodes.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parents[1] / "experiments/super_frontal_v1gan/results"))
    ap.add_argument("--klados", default=str(HERE.parents[2] / "complete_dataset/klados"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True); SRC.mkdir(exist_ok=True)
    todo = a.only.split(",") if a.only else ["pipeline", "modes", "autovmd", "results"]
    if "pipeline" in todo:
        pipeline(); architecture()
    if "modes" in todo:
        modes_example(a.klados)
    if "autovmd" in todo:
        autovmd(a.results)
    if "results" in todo:
        results(a.results)


if __name__ == "__main__":
    main()
