"""Evidence figures generated from saved arrays, never illustrative results."""

from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np


def export_baseline(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    summary = json.loads((output / "historical_baseline.json").read_text())
    rows = []
    for record in summary["records"]:
        for channel in record["correlations"]["channels"]:
            rows.append(
                dict(
                    record=record["record"],
                    **channel,
                    frontal_record_snr_db=record["reconstruction"]["pooled_snr_db"],
                    **record["preservation"],
                )
            )
    if rows:
        with (output / "historical_per_channel.csv").open(
            "w", newline="", encoding="utf8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    files = sorted((output / "baseline_waveforms").glob("*.npz"))
    if not files:
        return []
    # Show every scored frontal channel in one reproducible example. All other
    # waveforms remain in the saved NPZ bank, not silently selected by best SNR.
    names = ["FP1", "FP2", "F3", "F4", "F7", "F8", "Fz"]
    with np.load(files[0], allow_pickle=False) as z:
        t = np.arange(z["raw"].shape[-1]) / 200
        fig, axes = plt.subplots(7, 1, figsize=(13, 13), sharex=True, layout="constrained")
        for c, ax in enumerate(axes):
            for key, label, color in [
                ("raw", "Contaminated EEG", "#9b6464"),
                ("clean", "Paired clean reference", "black"),
                ("prediction", "Historical output", "#197aa3"),
            ]:
                ax.plot(t, z[key][c], label=label, color=color, lw=0.7, alpha=0.85)
            ax.set_ylabel(names[c] + "\nstored units")
        axes[0].legend(ncol=3)
        axes[-1].set_xlabel("Seconds")
        fig.suptitle(
            "Matched historical frontal baseline — "
            + files[0].stem
            + "\nPaper-listed channel mapping assumed; not independently verified"
        )
        path = figures / "historical_frontal_waveforms.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        power = {
            key: np.abs(np.fft.rfft(z[key] - z[key].mean(-1, keepdims=True), axis=-1)) ** 2
            for key in ("raw", "clean", "prediction")
        }
        hz = np.fft.rfftfreq(len(t), 1 / 200)
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        for key, label in [
            ("raw", "Contaminated"),
            ("clean", "Paired clean"),
            ("prediction", "Historical output"),
        ]:
            ax.plot(hz, 10 * np.log10(power[key].mean(0).clip(1e-20)), label=label)
        ax.set(
            xlim=(0.5, 40),
            xlabel="Hz",
            ylabel="Mean frontal FFT power (dB, common normalization)",
            title="Saved baseline example: spectral comparison",
        )
        ax.legend()
        spectral = figures / "historical_frontal_spectrum.png"
        fig.savefig(spectral, dpi=150)
        plt.close(fig)
    return [str(path), str(spectral)]
