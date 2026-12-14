"""Plots for all pair scores and all19 traces of frozen finalists."""

from pathlib import Path
import json

import numpy as np


def export(output, inference_label="EEG-only"):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    table = pd.read_csv(output / "validation_pairs.csv")
    selection = json.loads((output / "selection.json").read_text())
    front = list(dict.fromkeys(table.front_id))
    back = list(dict.fromkeys(table.back_id))
    grid = table.pivot(index="back_id", columns="front_id", values="snr_db").reindex(
        index=back, columns=front
    )
    valid = (
        table.pivot(index="back_id", columns="front_id", values="failed_records")
        .reindex(index=back, columns=front)
        .eq(0)
    )
    values = np.ma.masked_where(~valid.to_numpy(), grid.to_numpy())
    fig, ax = plt.subplots(figsize=(14, 11))
    im = ax.imshow(values, aspect="auto", cmap="viridis")
    ax.set_xticks(
        range(len(front)),
        [str(i) + ": " + s[-12:] for i, s in enumerate(front)],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(range(len(back)), [str(i) + ": " + s[-12:] for i, s in enumerate(back)])
    ax.set(
        xlabel="Frontal component (full recipes in val_components.json)",
        ylabel="Nonfrontal component",
        title=inference_label
        + " validation shortlist: whole19 SNR dB\nBlank = unavailable/failed; x = preservation or fidelity qualification failed",
    )
    for _, row in table.iterrows():
        if row.failed_records == 0 and not row.eligible:
            ax.text(
                front.index(row.front_id),
                back.index(row.back_id),
                "x",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
    fig.colorbar(
        im, ax=ax, label="Window SNR, averaged within recording then across recordings (dB)"
    )
    fig.tight_layout()
    fig.savefig(output / "all_pair_snr.png", dpi=150)
    fig.savefig(output / "all_pair_snr.pdf")
    figures = [fig]
    with PdfPages(output / "selected_waveforms.pdf") as pdf:
        for pair_id, choice in selection["pairs"].items():
            if choice["front_id"] == choice["back_id"] == "identity":
                continue
            with np.load(output / "selected" / f"{pair_id}-test.npz", allow_pickle=False) as arrays:
                for index, key in enumerate(arrays["keys"]):
                    fig2, axes = plt.subplots(20, 1, figsize=(14, 23), sharex=True)
                    time = np.arange(1024) / 200
                    for channel, ax2 in enumerate(axes[:19]):
                        ax2.plot(
                            time,
                            arrays["raw"][index, channel],
                            color="#c55b45",
                            lw=0.7,
                            label="Contaminated input",
                        )
                        ax2.plot(
                            time,
                            arrays["clean"][index, channel],
                            color="#238443",
                            lw=0.9,
                            label="Paired-clean reference (evaluation only)",
                        )
                        ax2.plot(
                            time,
                            arrays["prediction"][index, channel],
                            color="#2156a5",
                            lw=0.8,
                            label=inference_label + " output",
                        )
                        ax2.set_ylabel(f"Row {channel+1}", fontsize=8)
                        ax2.tick_params(labelsize=7)
                    axes[-1].plot(time, arrays["eyes"][index, 0], label="HEOG", lw=0.8)
                    axes[-1].plot(time, arrays["eyes"][index, 1], label="VEOG", lw=0.8)
                    axes[-1].set(xlabel="Time within scoring window (s)", ylabel="EOG")
                    axes[0].legend(loc="upper right", fontsize=7, ncol=3)
                    axes[-1].legend(loc="upper right", fontsize=7, ncol=2)
                    fig2.suptitle(
                        f"{pair_id} | Record {key[0]} | source start {key[1]} | "
                        + ", ".join(choice["roles"])
                        + "\nAll19 channels; stored amplitude units; electrode row names unverified. Test split development-exposed.",
                        fontsize=11,
                    )
                    fig2.tight_layout(rect=(0, 0, 1, 0.972))
                    pdf.savefig(fig2)
                    if len(figures) < 2:
                        fig2.savefig(output / "selected_waveform_preview.png", dpi=100)
                        figures.append(fig2)
                    else:
                        plt.close(fig2)
    if not any(
        c["front_id"] != c["back_id"] or c["front_id"] != "identity"
        for c in selection["pairs"].values()
    ):
        # Keep a valid, explicit negative-result gallery when no active method
        # is technically valid; never emit a misleading empty PDF.
        with PdfPages(output / "selected_waveforms.pdf") as pdf:
            fig2, ax = plt.subplots(figsize=(10, 4))
            ax.axis("off")
            ax.text(
                0.05,
                0.6,
                "No active method selected. See failure and preservation tables.",
                fontsize=13,
            )
            pdf.savefig(fig2)
            plt.close(fig2)
    return figures
