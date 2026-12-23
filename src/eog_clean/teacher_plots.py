"""Plots and result tables from saved context experiment arrays only."""

from pathlib import Path
import json
import numpy as np


def export(output):
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    validation = pd.read_csv(output / "validation_candidates.csv")
    selected = pd.read_csv(output / "selected_test_results.csv")
    recipes = [json.loads(s) for s in validation.recipe]
    validation["frontal_family"] = [r.get("fit", r["family"]) for r in recipes]
    validation["nonfrontal_family"] = [r.get("gains", "baseline") for r in recipes]
    valid = validation[validation.failed_records.eq(0) & validation.defined]
    fig, ax = plt.subplots(figsize=(10, 6))
    for (front, back), group in valid.groupby(["frontal_family", "nonfrontal_family"]):
        ax.scatter(
            group.relative_change * 100, group.snr_db, label=front + " / " + back, s=35, alpha=0.7
        )
    ax.axvline(
        1, color="black", ls="--", label="1% mean RMS reference; qualification is per recording"
    )
    ax.set(
        xlabel="Mean clean-input RMS change (%)",
        ylabel="Validation whole19 SNR (dB)",
        title="EOG-assisted teacher validation comparisons",
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(output / "validation_tradeoff.png", dpi=160)
    figures = [fig]
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    x = np.arange(len(selected))
    width = 0.25
    for offset, (column, label, color) in enumerate(
        [
            ("frontal_snr_db", "Frontal", "#4678ad"),
            ("nonfrontal_snr_db", "Nonfrontal", "#4c995e"),
            ("snr_db", "Whole19", "#d58637"),
        ]
    ):
        bars = ax2.bar(x + (offset - 1) * width, selected[column], width, label=label, color=color)
        ax2.bar_label(bars, fmt="%.2f", fontsize=7, padding=3)
    ax2.set_xticks(x, [str(i) + ": " + s for i, s in enumerate(selected.config_id)])
    ax2.tick_params(axis="x", labelsize=7, rotation=20)
    ax2.set(
        ylabel="Test SNR (dB)",
        title="Frozen finalists: each region is scored separately; regional dB values are never added",
    )
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(output / "test_region_scores.png", dpi=160)
    figures.append(fig2)
    choice = json.loads((output / "selection.json").read_text())["candidates"]
    gallery = [
        key
        for key, item in choice.items()
        if any(
            role.startswith("best_qualified") or role == "best_traditional_vmd_teacher"
            for role in item["roles"]
        )
    ]
    if not gallery:
        gallery = [
            key
            for key, item in choice.items()
            if any(role.startswith("experimental") for role in item["roles"])
        ]
    with PdfPages(output / "selected_waveforms.pdf") as pdf:
        for key in gallery:
            with np.load(output / "selected" / f"{key}-test.npz", allow_pickle=False) as archive:
                for index, record in enumerate(archive["keys"]):
                    fig3, axes = plt.subplots(20, 1, figsize=(14, 23), sharex=True)
                    t = np.arange(archive["raw"].shape[-1]) / 200
                    for channel, axis in enumerate(axes[:19]):
                        axis.plot(
                            t,
                            archive["raw"][index, channel],
                            color="#bd6046",
                            lw=0.6,
                            label="Contaminated EEG",
                        )
                        axis.plot(
                            t,
                            archive["clean"][index, channel],
                            color="#32834b",
                            lw=0.8,
                            label="Paired-clean EEG (evaluation only)",
                        )
                        axis.plot(
                            t,
                            archive["prediction"][index, channel],
                            color="#315ba5",
                            lw=0.7,
                            label="EOG-assisted teacher output",
                        )
                        axis.set_ylabel("Row " + str(channel + 1), fontsize=8)
                        axis.tick_params(labelsize=7)
                    axes[0].legend(ncol=3, fontsize=8)
                    axes[-1].plot(
                        t, archive["eyes"][index, 0], label="HEOG teacher reference", lw=0.7
                    )
                    axes[-1].plot(
                        t, archive["eyes"][index, 1], label="VEOG teacher reference", lw=0.7
                    )
                    axes[-1].legend(fontsize=8, ncol=2)
                    axes[-1].set_xlabel("Time (seconds)")
                    fig3.suptitle(
                        key
                        + " | recording "
                        + str(int(record[0]))
                        + " | start "
                        + str(int(record[1]))
                        + "\nAssumed row map; all19 channels; Measured EOG enters teacher inference; student training is deferred",
                        fontsize=11,
                    )
                    fig3.tight_layout(rect=[0, 0, 1, 0.97])
                    pdf.savefig(fig3)
                    if index == 0:
                        fig3.savefig(output / "selected_waveform_preview.png", dpi=100)
                        figures.append(fig3)
                    else:
                        plt.close(fig3)
    html = '<html><meta charset="utf-8"><body><h1>EOG-assisted teacher results</h1>'
    html += "<p>Previously exposed recording split. Calibration fits dirty EEG and measured EOG; paired clean EEG enters evaluation only. Historical gains are frozen. Failed preservation and fidelity qualifications remain visible.</p>"
    html += "<h2>Frozen test comparisons</h2>" + selected.to_html(index=False, escape=True)
    html += '<img src="test_region_scores.png"><img src="validation_tradeoff.png">'
    html += '<p><a href="selected_waveforms.pdf">All19-channel waveform gallery</a> | <a href="mode_associations_val.csv">Validation mode associations</a></p>'
    html += (
        "<h2>All validation candidates</h2>"
        + validation.to_html(index=False, escape=True)
        + "</body></html>"
    )
    (output / "index.html").write_text(html, encoding="utf-8")
    return figures
