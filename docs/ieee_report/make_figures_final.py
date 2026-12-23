"""Figures for the final report "Regional approach for EOG Artifact Removal".

  python make_figures_final.py [--final DIR] [--wholehead wholehead.json] [--klados DIR]

Diagrams are drawn with figure_sources/paper_fig_lib.py (white, black lines, Liberation Sans) and written as
figure_sources/final/<name>.drawio + .svg and figures/final/<name>.png (300 dpi).
Result plots are matplotlib (greyscale, Liberation Sans) and written as figures/final/<name>.png and
figure_sources/final/<name>.svg. All numbers come from final_results.Results.
"""
import argparse
import sys
from pathlib import Path

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from final_results import MODES, PILOT_FOLDS, Results  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "final"; SRC = HERE / "figure_sources" / "final"
sys.path.insert(0, str(HERE / "figure_sources"))
from paper_fig_lib import Box, Fig, Line, Text, arrow, hline, write_drawio, write_png, write_svg  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": "#222222",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "svg.fonttype": "none",
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7})
COL, WIDE = 3.45, 7.16
GREY = {"none": "#4E79A7", "est": "#B07AA1", "real": "#59A14F"}   # mode colours (kept name for history)
PAL = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#B07AA1", "#EDC948"]
MODE_LABEL = {"none": "no EOG", "est": "estimated EOG", "real": "real EOG"}
WARN = []

T_SIZE, S_SIZE, B_SIZE = 16, 13.5, 13.5          # title / subtitle / body text sizes (diagram units)


# ============================================================================================ diagram helpers
def save_diagram(f):
    write_drawio(f, SRC / f"{f.name}.drawio"); write_svg(f, SRC / f"{f.name}.svg")
    write_png(f, FIG / f"{f.name}.png", WARN.append)


def card(f, x, y, w, h, title, sub=None, body=(), dashed=False, body_size=B_SIZE, align="center"):
    """Rounded box: bold title, optional (subtitle), thin rule, body lines."""
    f.add(Box(x, y, w, h, dashed=dashed, sw=1.5))
    f.add(Text(x + 6, y + 7, w - 12, 20, title, size=T_SIZE, bold=True))
    ry = y + 32
    if sub:
        f.add(Text(x + 6, y + 28, w - 12, 18, sub, size=S_SIZE)); ry = y + 52
    if body:
        f.add(hline(x + 12, x + w - 12, ry, sw=1.0))
        lh = body_size * 1.3
        for k, ln in enumerate(body):
            f.add(Text(x + 12, ry + 8 + k * lh, w - 24, lh, ln, size=body_size, align=align))


def legend(f, x, y, items):
    """items: [(dashed, label)] drawn left to right."""
    for dashed, lab in items:
        f.add(Line([(x, y), (x + 40, y)], arrow_end=True, dashed=dashed))
        f.add(Text(x + 48, y - 9, 260, 18, lab, size=12.5, align="left"))
        x += 60 + 7.0 * len(lab)


# ================================================================================================ diagrams
def fig_regional():
    f = Fig("rf_regional", 1040, 375)
    card(f, 10, 105, 170, 150, "Scalp EEG", "(19 channels)", ["200 Hz", "5.12 s windows"])
    card(f, 230, 15, 210, 150, "Frontal region", "(7 channels)", ["Fp1 Fp2 F3 F4 F7 F8 Fz", "eye artifact ≥ EEG", "(input SNR ≈ −4 to 0 dB)"])
    card(f, 230, 195, 210, 150, "Non-frontal region", "(12 channels)", ["C3 C4 Cz T3 T4 T5 T6", "P3 P4 Pz O1 O2", "eye activity weak"])
    card(f, 490, 15, 290, 150, "SuperFrontal-GAN", "(VMD + GAN generator)", ["Detector gate, VMD (K = 3, α = 500)",
                                                                   "gated modes + EOG path + residual",
                                                                   "EOG optional: real / estimated / none"])
    card(f, 490, 195, 290, 150, "ASR", "(asrpy, cutoff k per fold)", ["PCA on 0.5 s sliding windows",
                                                                 "calibrated on the same recording",
                                                                 "near-identity where eyes are weak"])
    card(f, 830, 105, 200, 150, "Clean EEG", "(19 channels)", ["front: SuperFrontal-GAN", "back: ASR output"])
    f.add(arrow((180, 180), (205, 180), (205, 90), (230, 90)), arrow((180, 180), (205, 180), (205, 270), (230, 270)))
    f.add(arrow((440, 90), (490, 90)), arrow((440, 270), (490, 270)))
    f.add(arrow((780, 90), (805, 90), (805, 180), (830, 180)), Line([(780, 270), (805, 270), (805, 180)], arrow_end=False))
    f.add(arrow((335, 195), (335, 180), (560, 180), (560, 165), dashed=True))
    f.add(Text(570, 170, 210, 18, "12-ch context, read only", size=12.5, italic=True, align="left"))
    legend(f, 10, 362, [(False, "signal path"), (True, "context only (not corrected)")])
    save_diagram(f)


def fig_frontal():
    f = Fig("rf_frontal", 1040, 345)
    y, h = 150, 125
    xs = [(10, 135), (175, 140), (345, 150), (525, 170), (725, 170), (925, 105)]
    C = lambda i, *a, **k: card(f, xs[i][0], y, xs[i][1], h, *a, **k)  # noqa: E731
    C(0, "Frontal x", "(7 × 1024)", ["+ 12 non-frontal", "ch. as context"])
    C(1, "Detector", "(CNN-BiLSTM)", ["p(eye artifact)", "continue if p ≥ θ"])
    C(2, "VMD", "(each channel)", ["K = 3, α = 500", "u{_:1}, u{_:2}, u{_:3} + rest r"])
    C(3, "Generator", "(U-Net + BiLSTM)", ["gates m{_:k}(t) ∈ [0, 1]", "EOG gains k{_:a}(t)", "residual h{_:r}(t)"])
    C(4, "Artifact â", "(per channel)", ["Σ{_:k} m{_:k} u{_:k}", "+ Σ{_:a} β{_:a} k{_:a} e{_:a}", "+ 0.1 rms(x) tanh h{_:r}"])
    C(5, "Output", "(ŝ = x − â)", ["7 frontal", "channels"])
    for (a, wa), (b, _) in zip(xs, xs[1:]):
        f.add(arrow((a + wa, y + h / 2), (b, y + h / 2)))
    card(f, 325, 15, 175, 100, "EOGNet", "(CNN-BiLSTM)", ["EEG → HEOG, VEOG"])
    card(f, 525, 15, 170, 100, "Eye reference e", "(optional)", ["real · estimate · none"])
    f.add(arrow((77, 150), (77, 65), (325, 65)), arrow((500, 65), (525, 65)))
    f.add(arrow((610, 115), (610, 150)), arrow((695, 65), (810, 65), (810, 150)))
    f.add(Text(615, 122, 90, 18, "+ source flag", size=12.5, italic=True, align="left"))
    f.add(Text(818, 92, 60, 18, "e{_:a}", size=12.5, italic=True, align="left"))
    by = 305
    f.add(arrow((245, y + h), (245, by), (977, by), (977, y + h)))
    f.add(Text(255, by + 6, 600, 18, "gated mode, p < θ: the window is returned unchanged", size=12.5, italic=True, align="left"))
    save_diagram(f)


def fig_networks():
    f = Fig("rf_networks", 1040, 400)
    h = 70

    def row(y, label, items, gap=16):
        f.add(Text(0, y, 120, h, label, size=14, bold=True, align="left"))
        x = 125
        total = sum(w for w, _ in items) + gap * (len(items) - 1)
        sc = (1035 - 125) / total
        prev = None
        for w, t in items:
            w = w * sc
            f.add(Box(x, y, w, h, sw=1.4), Text(x + 4, y, w - 8, h, t, size=12.5))
            if prev is not None:
                f.add(arrow((prev, y + h / 2), (x, y + h / 2)))
            prev = x + w; x = x + w + gap * sc

    row(8, "(a) EOGNet", [(170, "frontal + mask, context,\n12 back + mask\n(40 × 1024)"), (110, "2 × Conv1d\nk 9 (64)"),
                          (120, "↓2 Conv1d (96)\n↓2 Conv1d (128)"), (105, "BiLSTM\n(96 per side)"),
                          (110, "↑2 + skip\n↑2 + skip"), (140, "HEOG, VEOG\nshapes (2 × 1024)\n644 k params")])
    row(106, "(b) Generator\n(shared over\n7 channels)", [(170, "u{_:1–3}, r, x, context,\nslot, e + flag, spatial\n(27 × 1024)"),
                                                  (110, "2 × Conv1d\nk 9 (64)"), (120, "↓2 Conv1d (96)\n↓2 Conv1d (128)"),
                                                  (105, "BiLSTM\n(96 per side)"), (110, "↑2 + skip\n↑2 + skip"),
                                                  (140, "gates (4), EOG\ngains (2), residual\n965 k params")])
    row(204, "(c) Detector", [(170, "frontal + mask,\ncontext (16 × 1024)"), (170, "3 × Conv1d k 7, ↓2\n+ BatchNorm + GELU"),
                              (120, "BiLSTM\n(64 per side)"), (130, "mean + max pool\n+ MLP"), (150, "p(eye artifact)\n130 k params")])
    row(302, "(d) Discrimi-\nnators", [(150, "one channel:\noutput or clean\n(1 × 1024)"),
                                            (430, "D{_:wave}: SN-Conv1d at 200, 100 and 50 Hz (3 scales)\n"
                                                  "D{_:spec}: SN-Conv2d on the log-STFT (128-point Hann)\n"
                                                  "D{_:art}: (x, x − ŝ) against (x, x − s), Klados only"),
                                            (150, "hinge loss +\nfeature matching\n557 k params")])
    save_diagram(f)


def fig_training(r):
    hist, starts = r.history()
    f = Fig("rf_training", 1040, 470)
    w, g, y, h = 245, 13.33, 10, 165
    cards = [("Supervised", "(Klados, clean known)", ["L1 + multi-res. STFT", "SNR loss (−SNR / 10)", "artifact STFT loss",
                                                        "band power δ–γ", "Higuchi FD"]),
             ("Preservation", "(leave clean EEG alone)", ["identity on clean EEG (×5)", "OSF rest: ŝ = x (×1.5)",
                                                           "keep α, β, γ on eye trials", "Higuchi FD on rest"]),
             ("Real eye removal", "(OSF, EOG in training)", ["EOG covariance ratio", "HEOG: horizontal trials",
                                                              "VEOG: vertical, blink", "vertical trials ×2"]),
             ("Adversarial", "(5 discriminators)", ["λ = 0.05, ramp ep 2–12", "hinge, spectral norm", "feature matching (×1)",
                                            "real: clean, OSF rest"])]
    for k, (t, s, b) in enumerate(cards):
        card(f, 10 + k * (w + g), y, w, h, t, s, b)
    # timeline: epochs 0..total(+r3b) mapped to x
    total = r.final_epochs
    x0, x1 = 230, 1020
    X = lambda e: x0 + (x1 - x0) * e / total  # noqa: E731
    ay = 245
    f.add(Text(10, ay - 12, 200, 24, "Epoch", size=14, bold=True, align="left"))
    f.add(Line([(x0, ay), (x1 + 15, ay)], arrow_end=True, sw=1.3))
    ticks = [s[0] for s in starts] + [r.final_epochs] + ([total] if total > r.final_epochs else [])
    for e in ticks:
        f.add(Line([(X(e), ay - 6), (X(e), ay + 6)], arrow_end=False, sw=1.3))
        f.add(Text(X(e) - 25, ay - 30, 50, 18, str(e), size=12.5))
    rows = [("Generator", 270), ("EOGNet, Detector", 320), ("Peak LR (cosine)", 370)]
    for lab, yy in rows:
        f.add(Text(10, yy, 215, 38, lab, size=14, bold=True, align="left"))
    cells = []
    for (e0, name, be, bs), (_, gj) in zip(starts, r.stages):
        e1 = e0 + len(gj["history"])
        lab = name if e1 - e0 < 100 else f"{name}: best score ep {be}"
        cells.append((e0, e1, lab, False))
    if total > r.final_epochs:
        cells.append((r.final_epochs, total, "r3b (+150, 2 GPUs)", True))
    for e0, e1, lab, dashed in cells:
        f.add(Box(X(e0), 270, X(e1) - X(e0), 38, rounded=False, dashed=dashed, sw=1.3),
              Text(X(e0) + 3, 270, X(e1) - X(e0) - 6, 38, lab, size=12.5))
    f.add(Box(X(0), 320, X(150) - X(0), 38, rounded=False, sw=1.3),
          Text(X(0) + 3, 320, X(150) - X(0) - 6, 38, "trained first, then frozen", size=12.5),
          Box(X(150), 320, X(total) - X(150), 38, rounded=False, sw=1.3),
          Text(X(150) + 3, 320, X(total) - X(150) - 6, 38, "reused unchanged in every later stage", size=12.5))
    for e0, e1, lr in [(0, 150, "1e−3 → 1e−5")] + [(c[0], c[1], "2e−4") for c in cells[1:]]:
        f.add(Box(X(e0), 370, X(e1) - X(e0), 38, rounded=False, sw=1.3), Text(X(e0) + 3, 370, X(e1) - X(e0) - 6, 38, lr, size=12.5))
    f.add(Text(10, 420, 1020, 20, "Evaluation uses EMA weights (decay 0.998). Each stage keeps two checkpoints (best pre-registered "
                                  "score, best validation SNR)", size=12.5, align="left"))
    f.add(Text(10, 440, 1020, 20, "and the next stage resumes from the best-SNR weights. The final model is the best-SNR checkpoint of stage 4.",
               size=12.5, align="left"))
    save_diagram(f)


def fig_protocol():
    f = Fig("rf_protocol", 1040, 300)
    card(f, 10, 10, 330, 125, "Klados", "(semi-simulated, 53 recordings)", ["19 channels, 200 Hz, 27 s each",
                                                                            "clean EEG and EOG known",
                                                                            "5 folds, grouped by similarity"])
    card(f, 355, 10, 330, 125, "OSF", "(real EEG, 27 participants)", ["sideways, vertical, blink, rest",
                                                                      "EOG recorded; no Fp1, Fp2",
                                                                      "train 17 / tune 3 / test 7"])
    card(f, 700, 10, 330, 125, "Clean-input test", "(Klados clean EEG s)", ["clean Klados EEG fed in",
                                                                            "measure how much it changes"])
    card(f, 10, 170, 330, 120, "Klados test", "(5-fold, all 53 recordings)", ["SNR against the clean truth",
                                                                              "each recording held out once"])
    card(f, 355, 170, 330, 120, "OSF test", "(7 unseen people)", ["eye signal left: |r| with EOG",
                                                                  "change to resting EEG"])
    card(f, 700, 170, 330, 120, "Pass criterion", "(protect clean EEG)", ["small change for clean input"])
    f.add(arrow((175, 135), (175, 170)), arrow((520, 135), (520, 170)), arrow((865, 135), (865, 170)))
    save_diagram(f)


# ================================================================================================ plots
def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(SRC / f"{name}.svg"); plt.close(fig)


def fig_vmd_example(klados_dir):
    from vmdpy import VMD
    d = Path(klados_dir)
    X = np.load(d / "klados_contaminated_eeg.npy"); S = np.load(d / "klados_pure_eeg.npy")
    rec, ch, W = 8, 0, 1024
    art = X[rec, ch] - S[rec, ch]
    starts = range(0, X.shape[-1] - W + 1, W // 2)
    t0 = max(starts, key=lambda t: np.sum(art[t:t + W] ** 2))
    x = X[rec, ch, t0:t0 + W].astype(np.float64); s = S[rec, ch, t0:t0 + W]
    rms = np.sqrt(np.mean(x ** 2))
    u, _, om = VMD(x / rms, 500, 0.0, 3, 0, 1, 1e-6)
    o = np.argsort(om[-1]); u = u[o] * rms; r = x - u.sum(0); fc = om[-1][o] * 200
    t = np.arange(W) / 200
    tr = [("x (input)", x, s), ("x − s (artifact)", x - s, None)] + \
         [(f"u{k + 1} ({fc[k]:.1f} Hz)", u[k], None) for k in range(3)] + [("r (rest)", r, None)]
    fig, ax = plt.subplots(len(tr), 1, figsize=(COL, 3.6), sharex=True)
    cols = ["#E15759", "#E15759", "#4E79A7", "#B07AA1", "#59A14F", "#9C9C9C"]
    for a, (lab, y, ref), cl in zip(ax, tr, cols):
        if ref is not None:
            a.plot(t, ref, color="#222222", lw=0.6, alpha=0.6)
        a.plot(t, y, color=cl, lw=0.7)
        a.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=7)
        a.set_yticks([]); a.spines["left"].set_visible(False)
        a.set_ylim(-np.abs(x).max() * 1.05, np.abs(x).max() * 1.05)
    ax[0].text(1.0, 1.04, "red: contaminated x, grey: clean s", transform=ax[0].transAxes, ha="right", va="bottom", fontsize=6.5)
    ax[-1].set_xlabel("Time (s)")
    fig.subplots_adjust(hspace=0.15)
    savefig(fig, "rf_vmd_example")
    return dict(rec=rec, t0=int(t0), fc=[float(v) for v in fc])


def fig_autovmd(r):
    tab = r.av["table"]; win = r.av["winner"]
    Ks = sorted({v["K"] for v in tab.values()}); al = sorted({v["alpha"] for v in tab.values()})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.2))
    marks = ["o", "s", "^", "D", "v", "P", "*"]
    lone = []; last = 9.0
    for i, K in enumerate(Ks):
        pts = sorted((v["alpha"], v["J"], v["cap_rate"] <= .05 and v["residual"] <= .05) for v in tab.values() if v["K"] == K)
        col = plt.cm.viridis(i / max(len(Ks) - 1, 1))
        a1.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.9)
        for a_, j, ok in pts:
            a1.plot(a_, j, marks[i % 7], ms=4, mfc=col if ok else "white", mec=col, mew=0.9)
        if len(pts) > 1 and pts[-1][0] == max(al):
            ylab = min(pts[-1][1] + 0.03, last - 0.075); last = ylab              # keep the labels apart
            a1.text(pts[-1][0] * 1.12, ylab, f"K = {K}", va="center", fontsize=6.5, color=col)
        else:
            lone.append(K)
    a1.annotate("selected: K = 3, α = 500", (win["alpha"], win["J"]), (win["alpha"] * 1.25, 0.8),
                fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
    a1.set_xscale("log"); a1.set_xlabel("Bandwidth penalty α"); a1.set_ylabel("Score J")
    if lone:
        a1.text(1650, -0.02, "K = " + ", ".join(map(str, lone)), ha="right", va="center", fontsize=6.5)
    a1.set_xticks(al); a1.set_xticklabels([f"{a:g}" for a in al]); a1.minorticks_off()
    a1.set_ylim(-0.08, 0.88); a1.set_xlim(None, max(al) * 1.6); a1.set_title("(a) autoVMD score per setting (open: excluded)", loc="left")
    for v in tab.values():
        ok = v["cap_rate"] <= .05 and v["residual"] <= .05
        a2.plot(v["false_rest"], v["capture"], "o" if ok else "x", ms=4, mfc="#4E79A7" if ok else "none",
                mec="#4E79A7" if ok else "#E15759", mew=0.8, color="#E15759")
    a2.plot(win["false_rest"], win["capture"], "o", ms=9, mfc="none", mec="#E15759", mew=1.4)
    a2.set_xlabel("False: calm EEG energy flagged (rest trials)"); a2.set_ylabel("Capture: eye energy found")
    a2.set_title("(b) Eye capture against brain cost (x: excluded)", loc="left")
    fig.tight_layout(w_pad=2)
    savefig(fig, "rf_autovmd")


def _bars(ax, groups, series, values, hatches=None, ylabel="", fmt="{:.1f}", label_rot=0, colors=None, show_na=True):
    """groups on x; series as side-by-side bars. values[s][g] may be None (drawn as 'n/a')."""
    n = len(series); wdt = 0.8 / n; xs = np.arange(len(groups))
    fills = colors or PAL
    hat = [""] * 8
    seen = set()
    for i, s in enumerate(series):
        for j, g in enumerate(groups):
            v = values[s][j]
            xx = xs[j] - 0.4 + wdt * (i + 0.5)
            if v is None:
                if not show_na:
                    continue
                ax.text(xx, 0, "n/a", ha="center", va="bottom", fontsize=5.5, rotation=90)
                continue
            ax.bar(xx, v, wdt * 0.92, color=fills[i % len(fills)], edgecolor="white", lw=0.4,
                   hatch=(hatches or {}).get(s, hat[i % len(hat)]), label=s if s not in seen else None)
            seen.add(s)
    ax.set_xticks(xs); ax.set_xticklabels(groups, rotation=label_rot, ha="right" if label_rot else "center", rotation_mode="anchor"); ax.set_ylabel(ylabel)
    ax.axhline(0, color="black", lw=0.6)


def fig_klados(r):
    """Held-out comparison on folds 0-1 (same 23 recordings for every method): dSNR and band error."""
    meth = [("ICA+ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"),
            ("SVMD+FCM", "svmd_fcm"), ("CNN-LSTM", "cnn"), ("SuperFrontal-GAN", "pilot")]
    free = {"ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.6))
    for ax, key, lab in ((a1, "dsnr", "ΔSNR (dB, higher is better)"), (a2, "band_mean", "Band-power error (dB, lower is better)")):
        vals = {}
        for md in MODES:
            vals[MODE_LABEL[md]] = [None if (m in free and md != "none") else r.kl(m, key, md) for _, m in meth]
        _bars(ax, [n for n, _ in meth], [MODE_LABEL[m] for m in MODES], vals, ylabel=lab, colors=[GREY[m] for m in MODES],
              label_rot=25, show_na=False)
        ref = r.kl("eog_reg", key)
        ax.axhline(ref, color="#333333", lw=0.8, ls="--", label="EOG regression (oracle)")
        if key == "band_mean":
            raw = r.kl("raw", key); ax.axhline(raw, color="#E15759", lw=0.9, ls=":", label="uncorrected")
            ax.set_ylim(0, max(v for vv in vals.values() for v in vv if v is not None) * 1.75)
            ax.legend(loc="upper right", ncol=2, fontsize=6.0)
    a1.set_ylim(0, r.kl("eog_reg", "dsnr") * 1.25)
    a1.legend(loc="upper left", ncol=2)
    a1.set_title("(a) SNR improvement", loc="left"); a2.set_title("(b) Neural preservation (δ–γ)", loc="left")
    fig.tight_layout(w_pad=2)
    savefig(fig, "rf_klados")


def fig_osf(r):
    meth = [("Uncorr.", "raw", "none"), ("ICA+ICLabel", "ica_iclabel", "none"), ("VME-GMETV", "vme_gmetv", "none"),
            ("Plain VMD", "vmd_plain", "none"), ("SVMD+FCM", "svmd_fcm", "none"),
            *[(MN[m], m, "none") for m in NEW], ("SuperFrontal-GAN", "final", "none")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    vals = {c: [r.osf(m, f"corr_{k}", md) for _, m, md in meth] for c, k in (("horizontal", "H"), ("vertical", "V"), ("blink", "B"))}
    _bars(a1, [n for n, _, _ in meth], list(vals), vals, ylabel="|r| with EOG (lower is better)", label_rot=35,
          colors=["#4E79A7", "#F28E2B", "#E15759"])
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=3, columnspacing=1.0, handlelength=1.4)
    a1.set_title("(a) Eye signal left", loc="left")
    vals = {"rest change": [r.osf(m, "rest_change", md) for _, m, md in meth],
            "rest |r| with EOG": [r.osf(m, "rest_corr_max", md) for _, m, md in meth]}
    _bars(a2, [n for n, _, _ in meth], list(vals), vals, ylabel="Rest change, rest |r|", label_rot=50, colors=["#76B7B2", "#B07AA1"])
    a2.set_ylim(0, 1.0); a2.legend(loc="upper left", ncol=2, fontsize=6.0); a2.set_title("(b) Rest trials (preservation)", loc="left")
    fig.tight_layout(w_pad=1.5)
    savefig(fig, "rf_osf")


def fig_gating(r):
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    mk = {"none": "o", "est": "s", "real": "^"}
    for md in MODES:
        xa, ya = r.osf("final", "rest_change", md), r.osf("final", "rf", md)
        xg, yg = r.osf("final", "rest_change", md, "gated"), r.osf("final", "rf", md, "gated")
        ax.annotate("", (xg, yg), (xa, ya), arrowprops=dict(arrowstyle="->", lw=0.7, color="#444444"))
        ax.plot(xa, ya, mk[md], ms=5, mfc=GREY[md], mec=GREY[md], label=f"{MODE_LABEL[md]}, always")
        ax.plot(xg, yg, mk[md], ms=5, mfc="white", mec=GREY[md], mew=1.2, label=f"{MODE_LABEL[md]}, gated")
    xv, yv = r.osf("vme_gmetv", "rest_change"), r.osf("vme_gmetv", "rf")
    ax.plot(xv, yv, "+", ms=7, color="#E15759", mew=1.4, label="VME-GMETV")
    ax.set_xlabel("Rest-trial change (lower = better preservation)"); ax.set_ylabel("Eye covariance left, RF (lower better)")
    ax.legend(fontsize=5.8, loc="upper right", ncol=1)
    ax.set_xlim(0, max(xv, 0.3) * 1.08)
    savefig(fig, "rf_gating")


def fig_curves(r):
    hist, starts = r.history()
    ep = np.array([h["ep"] for h in hist])
    ls = {"real": ":", "est": "--", "none": "-"}
    fig, ax = plt.subplots(1, 3, figsize=(WIDE, 2.1))
    for md in ("none",):
        ax[0].plot(ep, [h[f"{md}_snr"] for h in hist], color=GREY[md], lw=1.0, label=MODE_LABEL[md])
        ax[1].plot(ep, [h[f"{md}_rf"] for h in hist], "-", color=GREY[md], lw=1.0)
        ax[1].plot(ep, [h[f"{md}_rest"] for h in hist], ":", color=GREY[md], lw=1.0)
    ax[2].plot(ep, [h["lr"] for h in hist], color="#4E79A7", lw=1.0); ax[2].set_yscale("log")
    for a in ax:
        for e0, name, _, _ in starts[1:]:
            a.axvline(e0, color="#9A9A9A", lw=0.6, ls="-.")
        a.set_xlabel("Epoch")
    ax[0].set_ylabel("Klados validation SNR (dB)")
    ax[0].set_title("(a) Klados validation (in-sample)", loc="left")
    ax[1].set_ylabel("OSF validation"); ax[1].set_title("(b) RF (solid), rest change (dotted)", loc="left")
    ax[2].set_ylabel("Generator learning rate"); ax[2].set_title("(c) Learning rate", loc="left")
    fig.tight_layout(w_pad=1.5)
    savefig(fig, "rf_curves")


def fig_regions(r):
    fig, ax = plt.subplots(figsize=(WIDE, 2.2))
    if r.wh:
        regs = ["frontal", "central", "temporal", "parietal", "occipital", "non-frontal", "whole"]
        rows = r.wh["rows"]
        pick = [("uncorrected", "raw"), ("ASR on the whole head", "ASR k=val whole head (all 19 ch)"),
                ("SuperFrontal-GAN front, back unchanged", "SF-GAN [none] + back unchanged"),
                ("SuperFrontal-GAN front + ASR back", "SF-GAN [none] + ASR k=val back")]
        vals = {lab: [rows[k][g]["snr"] if k in rows else None for g in regs] for lab, k in pick}
        _bars(ax, [g.capitalize() for g in regs], list(vals), vals, ylabel="SNR (dB)")
        ax.set_title("All 53 Klados recordings, held out, all 19 channels (ASR k chosen per fold)", loc="left")
    else:
        rs = r.asr["part2_12ch"]["region_snr"]
        keep = ["Contaminated input", "ASR (standard)", "rASR", "E-ASR", "ASR-DBSCAN"]
        vals = {k: rs[k] for k in keep}
        _bars(ax, rs["regions"], keep, vals, ylabel="SNR (dB)")
        lo = min(min(v) for v in vals.values()); ax.set_ylim(lo - 3, None)
        ax.set_title("Non-frontal regions, companion ASR study (11 Klados test recordings)", loc="left")
    ax.set_ylim(None, ax.get_ylim()[1] * 1.4)
    ax.legend(ncol=2, loc="upper left", fontsize=6.3)
    savefig(fig, "rf_regions")


def fig_main(r):
    """(a) Klados SNR (fold-0 test recordings) against change to clean EEG for every EEG-only method;
    (b) whole-head SNR of whole-head ASR against the regional pipeline."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    pts = [("ICA+ICLabel", "ica_iclabel", "always", "#9C755F", "D"), ("VME-GMETV", "vme_gmetv", "always", "#E15759", "P"),
           ("Plain VMD", "vmd_plain", "always", "#F28E2B", "s"), ("SVMD+FCM", "svmd_fcm", "always", "#EDC948", "^"),
           ("ARMBR", "armbr", "always", MC["armbr"], "v"), ("k-means+SSA", "kmeans_ssa", "always", MC["kmeans_ssa"], "<"),
           ("EEGOAR-Net", "eegoarnet", "always", MC["eegoarnet"], ">"), ("IC-U-Net", "icunet", "always", MC["icunet"], "h"),
           ("SuperFrontal-GAN", "cv", "always", "#4E79A7", "o")]
    for lab, m, tag, col, mk in pts:
        y = r.kl(m, tag=tag)
        x = 100 * r.clean_input(m, "none", tag)[0]
        a1.plot(x, y, mk, ms=6.5, mfc="white" if tag == "gated" else col, mec=col, mew=1.4, label=lab, ls="none")
    a1.axhline(r.kl("raw"), color="#9A9A9A", lw=0.8, ls=":", label="uncorrected")
    a1.set_xlabel("Change to clean EEG (%, lower is better)"); a1.set_ylabel("Klados SNR (dB, higher is better)")
    a1.set_xlim(-4, 92); a1.set_ylim(-3, 14.5); a1.legend(fontsize=5.0, loc="upper right", ncol=3)
    a1.set_title("(a) Removal against damage (Klados, held out)", loc="left")
    if r.wh:
        W = r.wh["rows"]
        bars = [("Uncorrected", "raw", "#BAB0AC"), ("ASR, whole head", "ASR k=val whole head (all 19 ch)", "#E15759"),
                ("SuperFrontal-GAN front, back unchanged", "SF-GAN [none] + back unchanged", "#A0CBE8"),
                ("SuperFrontal-GAN front + ASR back", "SF-GAN [none] + ASR k=val back", "#4E79A7")]
        xs = np.arange(2); wd = 0.2
        for i, (lab, k, col) in enumerate(bars):
            v = [W[k]["frontal"]["snr"], W[k]["whole"]["snr"]]
            a2.bar(xs - 0.4 + wd * (i + 0.5) + 0.0, v, wd * 0.92, color=col, edgecolor="white", lw=0.4, label=lab)
            for xx, vv in zip(xs - 0.4 + wd * (i + 0.5), v):
                a2.text(xx, max(vv, 0) + 0.3, f"{vv:.1f}", ha="center", va="bottom", fontsize=5.2)
        a2.set_xticks(xs); a2.set_xticklabels(["Frontal (7 ch)", "Whole head (19 ch)"]); a2.axhline(0, color="black", lw=0.6)
        a2.set_ylabel("SNR (dB)"); a2.legend(fontsize=5.6, loc="upper left", ncol=1)
        a2.set_ylim(min(-5, W["raw"]["frontal"]["snr"] - 1), max(W["SF-GAN [none] + ASR k=val back"]["whole"]["snr"], 1) * 1.6)
        a2.set_title("(b) Regional design against whole-head ASR", loc="left")
    fig.tight_layout(w_pad=1.5)
    savefig(fig, "rf_main")


def fig_gates(r):
    g = r.gates("none")
    conds = [("rest", "rest"), ("H", "horizontal"), ("V", "vertical"), ("B", "blink")]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    vals = {s: [g[c][i] for c, _ in conds] for i, s in enumerate(["u1 (slowest)", "u2", "u3", "rest r"])}
    _bars(ax, [n for _, n in conds], list(vals), vals, ylabel="Mean gate $m_k$")
    ax.legend(ncol=2, loc="upper left", fontsize=6.3); ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.35)
    savefig(fig, "rf_gates")



# ------------------------------------------------------------------------------------------ extra result plots
MC = {"raw": "#BAB0AC", "ica_iclabel": "#9C755F", "vme_gmetv": "#E15759", "vmd_plain": "#F28E2B", "svmd_fcm": "#EDC948",
      "cnn": "#76B7B2", "final": "#4E79A7", "cv": "#4E79A7", "armbr": "#D37295", "kmeans_ssa": "#59A14F",
      "eegoarnet": "#B07AA1", "icunet": "#79706E"}
MN = {"raw": "Uncorrected", "ica_iclabel": "ICA+ICLabel", "vme_gmetv": "VME-GMETV", "vmd_plain": "Plain VMD",
      "svmd_fcm": "SVMD+FCM", "cnn": "No-GAN variant", "final": "SuperFrontal-GAN", "cv": "SuperFrontal-GAN",
      "armbr": "ARMBR", "kmeans_ssa": "k-means+SSA", "eegoarnet": "EEGOAR-Net", "icunet": "IC-U-Net"}
NEW = ["armbr", "kmeans_ssa", "eegoarnet", "icunet"]     # further baselines (frontal channels, held-out folds)


def fig_recs(r):
    """SNR per Klados recording for every EEG-only method (all 53, each scored by a model that never saw it)."""
    ms = ["raw", "ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm", *NEW, "cnn", "cv"]
    fig, ax = plt.subplots(figsize=(WIDE, 2.3))
    rng = np.random.default_rng(0)
    for i, m in enumerate(ms):
        v = list(r.kl_rec(m).values())
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=6, color=MC[m], alpha=0.85, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color="black", lw=1.2)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([MN[m] for m in ms],
                                                      rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Klados SNR per recording (dB)"); ax.axhline(0, color="#9A9A9A", lw=0.6, ls=":")
    savefig(fig, "rf_recs")


def fig_bands(r):
    """Band-power error per frequency band on the Klados test recordings."""
    ms = ["ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm", *NEW, "cv"]
    bands = [("band_delta", "δ"), ("band_theta", "θ"), ("band_alpha", "α"), ("band_beta", "β"), ("band_gamma", "γ")]
    fig, ax = plt.subplots(figsize=(WIDE, 2.3))
    xs = np.arange(len(bands)); w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        v = [r.kl(m, b) for b, _ in bands]
        ax.bar(xs - 0.4 + w * (i + 0.5), v, w * 0.92, color=MC[m], label=MN[m])
    ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels([n for _, n in bands])
    ax.set_ylabel("Band-power error (dB, lower better)"); ax.legend(fontsize=5.6, ncol=4, loc="upper right")
    ax.set_ylim(None, ax.get_ylim()[1] * 8)
    savefig(fig, "rf_bands")


def fig_cost(r):
    """Run time per window against change to clean EEG."""
    rows = [(m, r.ms(m), 100 * r.clean_input(m)[0]) for m in ("ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm", *NEW)]
    if r.wh:
        sf = 1000 * r.wh["seconds"]["sfgan_none_per_window"] + r.ms("vmd_plain")
        rows.append(("cv", sf, 100 * r.clean_input("cv")[0]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.7), sharey=True)
    ys = np.arange(len(rows))
    for y, (m, t, c) in zip(ys, rows):
        a1.barh(y, t, color=MC[m]); a2.barh(y, max(c, 0.05), color=MC[m])
        a1.text(t * 1.08, y, f"{t:.0f}", va="center", fontsize=5.8); a2.text(max(c, 0.05) * 1.15, y, f"{c:.2g}", va="center", fontsize=5.8)
    a1.set_yticks(ys); a1.set_yticklabels([MN[m] for m, _, _ in rows]); a1.set_xscale("log"); a2.set_xscale("log")
    a1.set_xlim(50, 12000); a2.set_xlim(0.02, 400)
    a1.set_xlabel("ms per window"); a2.set_xlabel("Change (%)")
    a1.set_title("(a) Run time", loc="left"); a2.set_title("(b) Clean EEG", loc="left")
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "rf_cost")


def fig_detector(r):
    """Detector firing rate per condition."""
    d = r.final_det; fr = d["osf_test"]["fire_rate"]; kt = d["klados_test"]
    if r.cvdet:                     # Klados: the fold detectors on recordings they never saw (window-weighted)
        w = r.wh["windows_per_fold"]
        kt = {k: float(np.dot(w, [r.cvdet[f]["klados_test"][k] for f in sorted(r.cvdet)]) / sum(w))
              for k in ("fire_clean", "fire_contaminated")}
    items = [("OSF rest", fr["rest"], "#76B7B2"), ("OSF sideways", fr["H"], "#4E79A7"), ("OSF vertical", fr["V"], "#F28E2B"),
             ("OSF blink", fr["B"], "#E15759"), ("Klados clean", kt["fire_clean"], "#59A14F"),
             ("Klados with artifact", kt["fire_contaminated"], "#B07AA1")]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for i, (n, v, c) in enumerate(items):
        ax.bar(i, 100 * v, 0.7, color=c); ax.text(i, 100 * v + 2, f"{100 * v:.0f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for n, _, _ in items], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Windows corrected (%)"); ax.set_ylim(0, 112)
    savefig(fig, "rf_detector")


def fig_asr_k(r):
    """Whole-head SNR and clean-EEG change against the ASR cutoff k."""
    if not r.wh:
        return
    W = r.wh["rows"]; ks = [10, 15, 20, 30]; ci = r.wh["clean_input_change"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.5))
    a1.plot(ks, [W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"] for k in ks], "o-", color="#E15759", ms=4, label="ASR, whole head")
    for md, col, lab in (("none", "#4E79A7", "regional, no EOG"), ("est", "#B07AA1", "regional, est. EOG")):
        a1.plot(ks, [W[f"SF-GAN [{md}] + ASR k={k} back"]["whole"]["snr"] for k in ks], "o-", color=col, ms=4, label=lab)
    a1.set_xlabel("ASR cutoff k"); a1.set_ylabel("Whole-head SNR (dB)"); a1.set_ylim(5, 12)
    a1.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.3))
    a1.set_title("(a) SNR", loc="left")
    a2.plot(ks, [100 * ci[f"ASR k={k} front"] for k in ks], "o-", color="#E15759", ms=4, label="ASR, front")
    a2.plot(ks, [100 * ci[f"ASR k={k} back"] for k in ks], "s--", color="#F28E2B", ms=4, label="ASR, back")
    a2.axhline(100 * r.clean_input("cv")[0], color="#4E79A7", lw=1.2, label="SuperFrontal-GAN, front")
    a2.set_xlabel("ASR cutoff k"); a2.set_ylabel("Clean EEG change (%)"); a2.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.3))
    a2.set_title("(b) Clean EEG", loc="left"); a1.set_xticks(ks); a2.set_xticks(ks); a2.set_ylim(0, None)
    fig.tight_layout(w_pad=0.8)
    savefig(fig, "rf_asr_k")


ASR_STUDY = [("asrpy", "asr_calibfree", "#4E79A7", "o-"), ("clean_rawdata port", "asr", "#E15759", "s-"),
             ("rASR", "rasr", "#59A14F", "^-"), ("rASR, windowed", "rasr_windowed", "#F28E2B", "v--"),
             ("Adaptive ASR", "adaptive_asr", "#B07AA1", "D-"), ("Juggler ASR", "juggler_asr", "#9C755F", "P-"),
             ("E-ASR (k = 17)", "easr", "#222222", "*")]


def fig_asr_study(r):
    """Cutoff sweep of the seven ASR variants under the standard protocol (0.5 Hz high-pass first)."""
    tb = getattr(r, "tb", {})
    if not all(m in tb for _, m, _, _ in ASR_STUDY):
        return
    ref = tb["asr_calibfree"]["reference_rows"]["identity_hp"]
    panels = [("frontal_snr", "(a) Front SNR (dB)", 1, ref["frontal_snr"]),
              ("back_snr", "(b) Back SNR (dB)", 1, ref["back_snr"]),
              ("osf_B", "(c) OSF blink |r| left, front", 1, ref["osf_B"]),
              ("clean_change_front", "(d) Clean EEG change, front (%)", 100, 0.0)]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.05))
    for ax, (key, title, sc, rv) in zip(axs, panels):
        for lab, m, col, st in ASR_STUDY:
            sw = tb[m]["k_sweep"]; ks = sorted(sw, key=float)
            xs = [float(k) for k in ks]; ys = [sc * sw[k][key] for k in ks]
            ax.plot(xs, ys, st, color=col, ms=3.2 if st != "*" else 7, lw=1.0, label=lab)
            kc = float(tb[m]["k"]); kk = [k for k in ks if float(k) == kc][0]
            ax.plot([kc], [sc * sw[kk][key]], "o", ms=7, mfc="none", mec=col, mew=0.9)
        ax.axhline(sc * rv, color="#888888", lw=0.9, ls=":", label="input after high-pass" if key != "clean_change_front" else None)
        ax.set_title(title, loc="left", fontsize=7.2); ax.set_xlabel("ASR cutoff k"); ax.set_xticks([5, 10, 15, 20, 30])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.8, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    savefig(fig, "rf_asr_study")


ABL = [("mlp2", "c", "Perceptron\ngates"), ("cnnlstm2", "main", "No\ndiscr."),
       ("gan2_nopair", "b", "+ 3 un-\npaired"), ("gan2", "main", "+ 1\npaired"),
       ("gan2_noeog", "c", "No EOG in\ntraining")]


def ablation_runs():
    """Five-fold runs of the earlier generator: {arm: dict(snr per recording, clean change, OSF means over fold models)}."""
    from final_results import EXP
    out = {}
    for arm, grp, _ in ABL:
        js = [json.loads((EXP / f"kaggle/{grp}/runs/fold{f}/{arm}.json").read_text()) for f in range(5)]
        nd = [j["modes"]["none"] for j in js]; n = [len(m["klados_always"]["per_recording"]["snr"]) for m in nd]
        out[arm] = dict(snr=np.concatenate([m["klados_always"]["per_recording"]["snr"] for m in nd]),
                        clean=float(np.dot(n, [m["clean_input_always"]["mean"] for m in nd]) / sum(n)), params=js[0]["params"],
                        **{k: float(np.mean([m["osf_always"][k] for m in nd])) for k in ("corr_H", "corr_V", "corr_B", "rf",
                                                                                           "rest_change")})
    return out


def fig_ablation():
    A = ablation_runs(); names = [n for _, _, n in ABL]; xs = np.arange(len(ABL))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.4), gridspec_kw=dict(width_ratios=[1, 1.35]))
    cols = ["#BAB0AC", "#76B7B2", "#F28E2B", "#4E79A7", "#E15759"]
    for x, (arm, _, _), c in zip(xs, ABL, cols):
        v = A[arm]["snr"].mean(); a1.bar(x, v, 0.7, color=c); a1.text(x, v + 0.12, f"{v:.2f}", ha="center", fontsize=6.3)
    a1.set_ylabel("Held-out Klados SNR (dB)"); a1.set_ylim(0, 8.2); a1.set_title("(a) Accuracy on Klados", loc="left")
    for i, (k, lab, c) in enumerate((("corr_H", "horizontal", "#4E79A7"), ("corr_V", "vertical", "#F28E2B"), ("corr_B", "blink", "#E15759"))):
        v = [A[a][k] for a, _, _ in ABL]; a2.bar(xs + (i - 1) * 0.26, v, 0.24, color=c, label=lab)
        for x, y in zip(xs + (i - 1) * 0.26, v):
            a2.text(x, y + 0.012, f"{y:.2f}", ha="center", fontsize=5.4)
    a2.set_ylabel("Residual |r| with EOG, OSF"); a2.set_ylim(0, 1.0); a2.set_title("(b) Eye activity left in real EEG", loc="left")
    a2.legend(fontsize=6.3, ncol=3, loc="upper left")
    for a in (a1, a2):
        a.set_xticks(xs); a.set_xticklabels(names, fontsize=6.6)
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "rf_ablation")


def fig_cv5(r):
    """Held-out five-fold test on all 53 Klados recordings: paired per-recording comparison and per-fold SNR."""
    if not r.cvg:
        return
    sf = r.kl_rec("cv")
    base = [("ica_iclabel", "ICA+ICLabel"), ("vme_gmetv", "VME-GMETV"), ("vmd_plain", "Plain VMD"),
            ("svmd_fcm", "SVMD+FCM"), *[(m, MN[m]) for m in NEW]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 3.0), gridspec_kw=dict(width_ratios=[1, 1.5]))
    # (a) same recording, two methods: every point under the diagonal is a recording SuperFrontal-GAN wins
    lo, hi = -4, 15
    a1.fill_between([lo, hi], [lo, hi], hi, color="#F2F2F2", lw=0)
    a1.plot([lo, hi], [lo, hi], color="#555555", lw=0.8, ls="--")
    for m, col, mk in (("ica_iclabel", MC["ica_iclabel"], "D"), ("eegoarnet", MC["eegoarnet"], "o")):
        b = r.kl_rec(m); k = sorted(sf)
        a1.scatter([sf[i] for i in k], [b[i] for i in k], s=12, marker=mk, color=col, edgecolor="white", lw=0.3,
                   label=f"{MN[m]}: {sum(sf[i] > b[i] for i in k)}/{len(k)} below", zorder=3)
    a1.text(lo + 0.6, hi - 0.8, "other method better", fontsize=5.8, color="#777777", va="top")
    a1.text(hi - 0.6, lo + 0.8, "SuperFrontal-GAN better", fontsize=5.8, color="#4E79A7", ha="right", fontweight="bold")
    a1.set_xlim(lo, hi); a1.set_ylim(lo, hi); a1.set_aspect("equal")
    a1.set_xlabel("SuperFrontal-GAN SNR (dB)"); a1.set_ylabel("Other method, same recording (dB)")
    a1.legend(fontsize=5.4, loc="upper left", bbox_to_anchor=(0.0, 0.92), handletextpad=0.2, borderaxespad=0.2)
    a1.set_title("(a) Recording by recording", loc="left")
    # (b) per-recording gain over each method
    rng = np.random.default_rng(1)
    for i, (m, lab) in enumerate(base):
        b = r.kl_rec(m); d = np.array([sf[k] - b[k] for k in sorted(sf)])
        a2.scatter(d, i + rng.uniform(-0.2, 0.2, len(d)), s=5, color=MC[m], alpha=0.9, lw=0)
        a2.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color="black", lw=1.3)
        a2.text(d.max() + 0.4, i, f"+{d.mean():.1f} dB, {int((d > 0).sum())}/{len(d)}", va="center", fontsize=5.6)
    a2.axvline(0, color="#E15759", lw=0.9, ls=":")
    a2.set_yticks(range(len(base))); a2.set_yticklabels([lab for _, lab in base], fontsize=6.3)
    a2.set_xlim(-2.5, 19); a2.set_xlabel("SNR gain of SuperFrontal-GAN (dB)")
    a2.set_title("(b) Gain per recording (no EOG)", loc="left")
    fig.tight_layout(w_pad=1.0)
    savefig(fig, "rf_cv5")


REGIONS = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"], "central": ["C3", "C4", "Cz"],
           "temporal": ["T3", "T4", "T5", "T6"], "parietal": ["P3", "P4", "Pz"], "occipital": ["O1", "O2"]}
RCOL = {"frontal": "#4E79A7", "central": "#59A14F", "temporal": "#F28E2B", "parietal": "#B07AA1", "occipital": "#E15759"}


def fig_electrodes(r):
    """10-20 layout: regions and the method used in each; input and output SNR per region (whole-head result)."""
    import mne
    names = [c for g in REGIONS.values() for c in g]
    info = mne.create_info(names, 200, "eeg"); info.set_montage("standard_1020")
    pos = np.array([info["chs"][i]["loc"][:2] for i in range(len(names))])
    from mne.viz.topomap import _get_pos_outlines  # noqa: F401  (layout helper, used below via plot_topomap)
    fig, ax = plt.subplots(1, 4, figsize=(WIDE, 2.3))
    # (a) regions
    mne.viz.plot_topomap(np.zeros(len(names)), info, axes=ax[0], show=False, cmap="Greys", vlim=(0, 1), contours=0,
                         sensors=False)
    xy = {n: p for n, p in zip(names, mne.viz.topomap._prepare_topomap_3d(info, "eeg")[0] if False else [None] * 0)}
    im_pos = mne.channels.layout._find_topomap_coords(info, picks=list(range(len(names))))
    for reg, chs in REGIONS.items():
        for c in chs:
            x, y = im_pos[names.index(c)]
            ax[0].scatter(x, y, s=80, color=RCOL[reg], edgecolor="white", lw=0.8, zorder=5)
            ax[0].text(x, y, c, ha="center", va="center", fontsize=4.0, color="white", fontweight="bold", zorder=6)
    from matplotlib.patches import Patch
    hd = [Patch(color=RCOL["frontal"], label="frontal: SuperFrontal-GAN")] + \
         [Patch(color=RCOL[g], label=f"{g}: ASR") for g in ("central", "temporal", "parietal", "occipital")]
    ax[0].legend(handles=hd, fontsize=4.6, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    ax[0].set_title("(a) Regions", loc="left")
    if r.wh:
        W = r.wh["rows"]
        for a, key, ttl in ((ax[1], "raw", "(b) Input"), (ax[2], "ASR k=val whole head (all 19 ch)", "(c) ASR, whole head"),
                            (ax[3], "SF-GAN [none] + ASR k=val back", "(d) Regional, no EOG")):
            v = np.array([W[key][g]["snr"] for g, chs in REGIONS.items() for _ in chs])
            im, _ = mne.viz.plot_topomap(v, info, axes=a, show=False, cmap="viridis", vlim=(-4, 14), contours=0,
                                         sensors=False, names=names)
            for t in a.texts:
                t.set_fontsize(4.2)
            a.set_title(ttl, loc="left")
        cb = fig.colorbar(im, ax=list(ax[1:]), shrink=0.7, pad=0.02); cb.ax.tick_params(labelsize=6); cb.set_label("SNR (dB)", fontsize=6.5)
    savefig(fig, "rf_electrodes")


def fig_generator():
    f = Fig("rf_generator", 1040, 450)
    y, h = 95, 170
    card(f, 10, y, 210, h, "Inputs", "(27 rows × 1024)", ["VMD u{_:1}, u{_:2}, u{_:3}, rest r", "channel x, 2 helpers",
                                                        "electrode code (7)", "eye ref. e + flag (5)", "spatial (8 of 19 ch)"],
         body_size=12.5)
    card(f, 260, y, 150, h, "Encoder", "(Conv1d, k 9)", ["64 filters", "↓2 → 96 filters", "↓2 → 128 filters"])
    card(f, 450, y, 140, h, "BiLSTM", "(at 50 Hz)", ["96 units", "per direction", "sees all 5.1 s"])
    card(f, 630, y, 140, h, "Decoder", "(↑2 twice)", ["skips from", "the encoder", "1024 samples"])
    for a, b in ((220, 260), (410, 450), (590, 630)):
        f.add(arrow((a, y + h / 2), (b, y + h / 2)))
    f.add(arrow((335, y), (335, 62), (700, 62), (700, y), dashed=True))
    f.add(Text(345, 40, 300, 18, "skip connections", size=12.5, italic=True, align="left"))
    hy = [(10, "Mode gates", "m{_:k}(t) = sigmoid(·)", "start closed (bias −4)"),
          (130, "EOG gains", "k{_:a}(t) = 2 sigmoid(·)", "start at 1 = regression"),
          (250, "Residual", "0.1 rms(x) tanh h(t)", "at most 10 % of x")]
    for yy, t, a, b in hy:
        card(f, 820, yy, 210, 100, t, None, [a, b], body_size=12.5)
        f.add(arrow((770, y + h / 2), (795, y + h / 2), (795, yy + 50), (820, yy + 50)))
    f.add(Box(10, 385, 1020, 55, sw=1.5))
    f.add(Text(20, 385, 1000, 55, "â = Σ{_:k} m{_:k} u{_:k} + Σ{_:a} β{_:a} k{_:a} e{_:a} + 0.1 rms(x) tanh h      "
                                  "→      cleaned channel ŝ = x − â", size=14))
    f.add(arrow((925, 350), (925, 385)))
    save_diagram(f)


def fig_inference():
    f = Fig("rf_inference", 1040, 300)
    y, h = 110, 120
    card(f, 10, y, 140, h, "Window x", "(19 channels)", ["5.1 s"])
    card(f, 190, y, 260, h, "Eye reference e", None, ["EOG recorded → real", "EEG only → EOGNet (est)", "or no reference (none)"],
         body_size=12.5)
    card(f, 490, y, 220, h, "Run mode", None, ["always: correct all", "gated: ask detector"], body_size=12.5)
    card(f, 750, y, 120, h, "Detector", None, ["p ≥ θ ?"], body_size=12.5)
    card(f, 910, 20, 120, 90, "Correct", None, ["ŝ = x − â"], body_size=12.5)
    card(f, 910, 200, 120, 90, "Pass", None, ["ŝ = x"], body_size=12.5)
    f.add(arrow((150, y + h / 2), (190, y + h / 2)), arrow((450, y + h / 2), (490, y + h / 2)),
          arrow((710, y + h / 2), (750, y + h / 2)))
    f.add(arrow((870, y + 35), (890, y + 35), (890, 65), (910, 65)), arrow((870, y + 85), (890, y + 85), (890, 245), (910, 245)))
    f.add(Text(840, 70, 45, 18, "yes", size=12.5, italic=True, align="left"))
    f.add(Text(840, 250, 45, 18, "no", size=12.5, italic=True, align="left"))
    f.add(arrow((600, y), (600, 40), (910, 40)))
    f.add(Text(610, 18, 200, 18, "always mode", size=12.5, italic=True, align="left"))
    save_diagram(f)


BLM = [("ICA+ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"), ("SVMD+FCM", "svmd_fcm"),
       *[(MN[m], m) for m in NEW]]


def _metric_rows(r):
    """(label, kl, osf, clean) getters per method, SuperFrontal-GAN always and gated last."""
    rows = []
    for lab, m in BLM:
        rows.append((lab, lambda k, m=m: r.kl(m, k, "none"), lambda k, m=m: r.osf(m, k, "none", "always", folds=(0,)),
                     r.clean_input(m, "none")[0]))
    for tag, lab in (("always", "SuperFrontal-GAN"),):   # Klados held out, OSF final; gated mode is an ablation
        rows.append((lab, lambda k, t=tag: r.kl("cv", k, "none", tag=t), lambda k, t=tag: r.osf("final", k, "none", t),
                     r.clean_input("cv", "none", tag)[0]))
    return rows


def fig_preserve(r):
    rows = _metric_rows(r)
    panels = [("(a) Klados HFD deviation", lambda kl, o, c: kl("hfd_dev"), "{:.3f}"),
              ("(b) Klados correlation with clean", lambda kl, o, c: kl("cc"), "{:.2f}"),
              ("(c) OSF rest: HFD change", lambda kl, o, c: o("rest_hfd"), "{:.3f}"),
              ("(d) OSF rest: α+β change (dB)", lambda kl, o, c: o("rest_ab_db"), "{:.2f}")]
    fig, ax = plt.subplots(1, 4, figsize=(WIDE, 3.0))
    cols = [MC[m] for _, m in BLM] + [MC["cv"]]
    for a, (t, g, fmt) in zip(ax, panels):
        v = [g(kl, o, c) for _, kl, o, c in rows]
        a.barh(range(len(rows)), v, color=cols)
        for i, x in enumerate(v):
            a.text(x, i, " " + fmt.format(x), va="center", fontsize=5.8)
        a.set_yticks(range(len(rows))); a.set_yticklabels([n for n, *_ in rows] if a is ax[0] else [], fontsize=6.3)
        a.invert_yaxis(); a.set_title(t, loc="left", fontsize=7); a.set_xlim(0, max(v) * 1.35)
        a.tick_params(axis="x", labelsize=6)
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "rf_preserve")


def scorecard(r):
    """-> (method names, measure names, values V, ranks R) for the twelve-measure scorecard (rank 1 = best)."""
    rows = _metric_rows(r)
    V = np.array([[g(kl, o, c) for _, g, _, _ in SC_M] for _, kl, o, c in rows])
    R = np.zeros_like(V)
    for j, (_, _, sgn, _) in enumerate(SC_M):
        order = np.argsort(-sgn * V[:, j]); R[order, j] = np.arange(1, len(rows) + 1)
    return [n for n, *_ in rows], [m[0] for m in SC_M], V, R


SC_M = [("Klados SNR", lambda kl, o, c: kl("snr"), 1, "{:.1f}"), ("CC", lambda kl, o, c: kl("cc"), 1, "{:.2f}"),
         ("RRMSE", lambda kl, o, c: kl("rrmse"), -1, "{:.2f}"), ("HFD dev.", lambda kl, o, c: kl("hfd_dev"), -1, "{:.3f}"),
         ("Band dB", lambda kl, o, c: kl("band_mean"), -1, "{:.2f}"), ("Clean chg %", lambda kl, o, c: 100 * c, -1, "{:.1f}"),
         ("H left", lambda kl, o, c: o("corr_H"), -1, "{:.2f}"), ("V left", lambda kl, o, c: o("corr_V"), -1, "{:.2f}"),
         ("B left", lambda kl, o, c: o("corr_B"), -1, "{:.2f}"), ("Rest chg", lambda kl, o, c: o("rest_change"), -1, "{:.2f}"),
         ("Rest HFD", lambda kl, o, c: o("rest_hfd"), -1, "{:.3f}"), ("Rest α+β", lambda kl, o, c: o("rest_ab_db"), -1, "{:.2f}")]


def fig_scorecard(r):
    M = SC_M; rows = _metric_rows(r)
    _, _, V, R = scorecard(r)
    fig, ax = plt.subplots(figsize=(WIDE, 3.4))
    ax.imshow(R, cmap="RdYlGn_r", vmin=1, vmax=len(rows), aspect="auto")
    for i in range(V.shape[0]):
        for j, (_, _, _, fmt) in enumerate(M):
            txt = "{:.2f}".format(V[i, j]) if (M[j][0] == "Clean chg %" and V[i, j] < 1) else fmt.format(V[i, j])
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.2, color="white" if R[i, j] in (1, len(rows)) else "black",
                    fontweight="bold" if R[i, j] == 1 else "normal")
    ax.set_xticks(range(len(M))); ax.set_xticklabels([m[0] for m in M], fontsize=6.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, *_ in rows], fontsize=6.8)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(5.5, color="white", lw=2)
    ax.text(2.5, len(rows) - 0.25, "Klados (53 recordings, held out)", ha="center", va="top", fontsize=6.5)
    ax.text(8.5, len(rows) - 0.25, "OSF (7 unseen people)", ha="center", va="top", fontsize=6.5)
    fig.tight_layout()
    savefig(fig, "rf_scorecard")
    return R


def fig_modes(r):
    fig, ax = plt.subplots(1, 6, figsize=(WIDE, 2.1))
    P = [("(a) Klados SNR dB", lambda md, t: r.kl("cv", "snr", md, tag=t)),
         ("(b) Clean chg %", lambda md, t: 100 * r.clean_input("cv", md, t)[0]),
         ("(c) |r| HEOG, H", lambda md, t: r.osf("final", "corr_H", md, t)),
         ("(d) |r| VEOG, V", lambda md, t: r.osf("final", "corr_V", md, t)),
         ("(e) |r| VEOG, B", lambda md, t: r.osf("final", "corr_B", md, t)),
         ("(f) Rest change", lambda md, t: r.osf("final", "rest_change", md, t))]
    raw = [None, None, r.osf("raw", "corr_H"), r.osf("raw", "corr_V"), r.osf("raw", "corr_B"), None]
    for i, (a, (t, g)) in enumerate(zip(ax, P)):
        for j, md in enumerate(("real", "est", "none")):
            for k, tag in enumerate(("always", "gated")):
                v = g(md, tag)
                a.bar(j * 2.6 + k, v, 0.9, color=GREY[md] if tag == "always" else "white", edgecolor=GREY[md],
                      hatch="////" if tag == "gated" else None, lw=0.8)
        if raw[i] is not None:
            a.axhline(raw[i], color="#E15759", lw=0.8, ls="--")
            a.text(5.6, raw[i], "input", color="#E15759", fontsize=5.5, ha="right", va="bottom")
        a.set_xticks([0.5, 3.1, 5.7]); a.set_xticklabels(["real", "est.", "none"], fontsize=6)
        a.set_title(t, loc="left", fontsize=6.6); a.tick_params(axis="y", labelsize=5.8)
    fig.tight_layout(w_pad=0.4)
    savefig(fig, "rf_modes")


KLCORR = Path(__file__).resolve().parents[2] / "results" / "kaggle_v3final_r3c" / "klados_eogcorr.json"
KLC_ROWS = [("Uncorrected", "raw", "-"), ("VME-GMETV", "vme_gmetv", "-"),
            ("Plain VMD", "vmd_plain", "-"), ("SVMD+FCM", "svmd_fcm", "-"),
            ("SuperFrontal-GAN, no EOG", "sfgan_r3c", "none_always")]


def fig_klcorr():
    """(a) HEOG/VEOG map with the clean floor as the target; (b) signed distance to the floor per method."""
    if not KLCORR.exists():
        return
    from matplotlib.patches import Rectangle
    M = json.loads(KLCORR.read_text())["methods"]; fl = M["clean"]["-"]; fh, fv = fl["corr_H"], fl["corr_V"]
    rows = KLC_ROWS
    OURS, CNN, BASE, RAW = "#1F5FA8", "#F28E2B", "#8C8C8C", "#E15759"
    col = lambda n: OURS if "SuperFrontal" in n else CNN if "CNN" in n else RAW if "Uncorr" in n else BASE  # noqa: E731
    mk = {"no EOG": "o"}
    fig = plt.figure(figsize=(WIDE, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.55)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
    # ---- (a) map, log axes so the floor region is readable
    a.add_patch(Rectangle((0.005, 0.005), fh - 0.005, fv - 0.005, color="#E9E9E9", zorder=0))
    a.text(0.0062, 0.0075, "brain signal\nremoved", fontsize=5.8, color="#666666", va="bottom")
    a.axvline(fh, color="#444444", ls=":", lw=0.7); a.axhline(fv, color="#444444", ls=":", lw=0.7)
    a.plot(fh, fv, "*", ms=9, color="#2CA02C", mec="white", mew=0.6, zorder=8)
    a.annotate("clean EEG\n(target)", (fh, fv), (fh * 1.35, fv * 0.45), fontsize=6, color="#2CA02C",
               arrowprops=dict(arrowstyle="-", color="#2CA02C", lw=0.6))
    rx, ry = M["raw"]["-"]["corr_H"], M["raw"]["-"]["corr_V"]
    for n, m, t in rows:
        h, v = M[m][t]["corr_H"], M[m][t]["corr_V"]
        shape = next((mk[k] for k in mk if k in n), "D")
        big = "SuperFrontal" in n
        a.plot(h, v, shape, ms=6.5 if big else 5, color=col(n), mec="white", mew=0.5, zorder=6 if big else 4)
        if m in ("raw", "ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm") or (m == "cnnlstm" and t == "none"):
            lab = n.replace(", no EOG", "")
            off, ha = {"raw": ((6, -2), "left"), "ica_iclabel": ((-6, -3), "right"), "vme_gmetv": ((-6, 2), "right"),
                       "vmd_plain": ((5, 3), "left"), "svmd_fcm": ((5, -7), "left"), "cnnlstm": ((6, -2), "left")}[m]
            a.annotate(lab, (h, v), xytext=off, textcoords="offset points", fontsize=5.8, color=col(n), ha=ha)
    a.annotate("SuperFrontal-GAN", (M["sfgan_r3c"]["none_always"]["corr_H"], M["sfgan_r3c"]["none_always"]["corr_V"]),
               xytext=(7, -3), textcoords="offset points", fontsize=6.2, color=OURS, fontweight="bold")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.005, 2.5); a.set_ylim(0.005, 1.0)
    a.set_xlabel("|r| with HEOG"); a.set_ylabel("|r| with VEOG")
    a.set_title("(a) Eye correlation left (log scale)", loc="left")
    from matplotlib.lines import Line2D
    # ---- (b) HEOG and VEOG gap to the floor per method (dumbbell), sorted by mean |gap|
    d = []
    for n, m, t in rows:
        if m == "raw":
            continue
        h, v = M[m][t]["corr_H"] - fh, M[m][t]["corr_V"] - fv
        d.append((n, (abs(h) + abs(v)) / 2, h, v))
    d.sort(key=lambda z: z[1])
    y = np.arange(len(d))[::-1]
    lim = max(max(abs(z[2]), abs(z[3])) for z in d) * 1.12
    b.axvspan(-lim, 0, color="#F1F1F1", zorder=0); b.axvline(0, color="#2CA02C", lw=1.2)
    for yy, (n, g, gh, gv) in zip(y, d):
        c = col(n); big = "SuperFrontal" in n
        b.plot([gh, gv], [yy, yy], color=c, lw=1.0, alpha=0.6)
        b.plot(gh, yy, "o", ms=5 if big else 4, color=c, mec="white", mew=0.5)
        b.plot(gv, yy, "s", ms=4.6 if big else 3.8, mfc="white", mec=c, mew=1.1)
        b.text(lim * 1.02, yy, f"{g:.3f}", va="center", ha="left", fontsize=5.8, color=c,
               fontweight="bold" if big else "normal", clip_on=False)
    b.text(lim * 1.02, y[0] + 0.8, "mean |gap|", ha="left", fontsize=5.6, color="#444444", clip_on=False)
    b.set_yticks(y); b.set_yticklabels([z[0] for z in d], fontsize=6.2)
    for lab in b.get_yticklabels():
        if "SuperFrontal" in lab.get_text():
            lab.set_fontweight("bold"); lab.set_color(OURS)
    b.set_xlim(-lim, lim); b.tick_params(axis="x", labelsize=6)
    b.set_xlabel("|r| minus clean floor (0 = ideal)")
    b.text(-lim * 0.97, y[-1] - 1.0, "brain signal removed", fontsize=6, color="#666666", ha="left")
    b.text(lim * 0.97, y[-1] - 1.0, "eye signal left", fontsize=6, color="#666666", ha="right")
    b.set_ylim(y[-1] - 1.5, y[0] + 1.2)
    b.legend(handles=[Line2D([], [], ls="", marker="o", color="#555555", label="HEOG"),
                      Line2D([], [], ls="", marker="s", mfc="white", mec="#555555", label="VEOG")],
             fontsize=5.6, loc="upper right", ncol=2, handletextpad=0.2, borderaxespad=0.1)
    b.set_title("(b) Gap to the clean floor, closest first", loc="left")
    savefig(fig, "rf_klcorr")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=None); ap.add_argument("--wholehead", default=None)
    ap.add_argument("--klados", default=str(Path(HERE).parents[2] / "complete_dataset" / "klados"))
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    r = Results(a.final, wholehead=a.wholehead)
    fig_regional(); fig_frontal(); fig_networks(); fig_training(r); fig_protocol()
    fig_autovmd(r); fig_electrodes(r); fig_generator(); fig_inference(); fig_preserve(r); fig_scorecard(r); fig_modes(r); fig_klcorr(); fig_cv5(r); fig_main(r); fig_recs(r); fig_bands(r); fig_cost(r); fig_detector(r); fig_asr_k(r); fig_asr_study(r); fig_ablation(); fig_osf(r); fig_gating(r); fig_curves(r); fig_regions(r); fig_gates(r)
    import make_signal_figures
    make_signal_figures.main(r)
    if Path(a.klados).exists():
        print("vmd example", fig_vmd_example(a.klados))
    else:
        print("Klados folder not found; VMD example figure skipped")
    for w in WARN:
        print("WARNING", w)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
