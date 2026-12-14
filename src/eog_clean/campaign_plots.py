"""Bounded vector PDF galleries and small inline examples from exact stored predictions."""

import json
import zipfile
from pathlib import Path
import numpy as np
from .campaign_contracts import REGIONS, records

PALETTE = {"raw": "#8a8a8a", "target": "#0072B2", "output": "#E69F00"}


def full_prediction(raw, prediction, indices):
    result = raw.copy()
    result[:, indices] = prediction
    return result


def waveform_figure(raw, target, prediction, eyes, names, caption, extents=None):
    import matplotlib.pyplot as plt

    time = np.arange(1024) / 200
    figure, axes = plt.subplots(21, 1, figsize=(12, 24), sharex=True, layout="constrained")
    for channel, axis in enumerate(axes[:19]):
        for key, wave in [
            ("raw", raw[channel]),
            ("target", target[channel]),
            ("output", prediction[channel]),
        ]:
            axis.plot(
                time,
                wave,
                color=PALETTE[key],
                lw=0.6,
                label={
                    "raw": "Contaminated EEG",
                    "target": "Paired clean EEG",
                    "output": "Cleaned output",
                }[key],
            )
        axis.set_ylabel(names[channel], rotation=0, labelpad=22)
        limits = np.concatenate([raw[channel], target[channel], prediction[channel]])
        extent = max(
            float(extents[channel]) if extents is not None else float(np.max(np.abs(limits))), 1e-10
        )
        axis.set_ylim(-extent * 1.05, extent * 1.05)
    axes[0].legend(ncol=3, loc="upper right")
    axes[19].plot(
        time,
        np.sqrt(np.mean((raw - prediction) ** 2, axis=0)),
        color=PALETTE["output"],
        label="removed RMS",
    )
    axes[19].plot(
        time,
        np.sqrt(np.mean((prediction - target) ** 2, axis=0)),
        color=PALETTE["target"],
        label="error RMS",
    )
    axes[19].legend(ncol=2)
    axes[19].set_ylabel("RMS")
    axes[20].plot(time, eyes[0], label="HEOG", lw=0.7, color="#009E73")
    axes[20].plot(time, eyes[1], label="VEOG", lw=0.7, color="#CC79A7")
    axes[20].legend(ncol=2)
    axes[20].set_xlabel("Seconds within scoring window")
    axes[20].set_ylabel("EOG")
    figure.suptitle(
        caption
        + "\nSource amplitude units; paper-list row binding assumed. Uncorrected rows retain identity.",
        fontsize=10,
    )
    return figure


def export(output, source_root, inline_limit=2):
    """One paginated PDF/config; every test window included, no PNG explosion."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = Path(output)
    source_root = Path(source_root)
    names = json.loads((source_root / "docs/provenance/klados_montage.json").read_text())[
        "channel_names_in_paper_list_order"
    ]
    with np.load(output / "inputs.npz", allow_pickle=False) as z:
        cache = {k: z["test_" + k] for k in ["raw", "clean", "eyes", "keys"]}
    figures = []
    index = []
    inline_families = set()
    extents = np.maximum(np.abs(cache["raw"]).max(axis=-1), np.abs(cache["clean"]).max(axis=-1))
    for directory in sorted((output / "configs").glob("*")):
        if not (directory / "artifacts.npz").exists():
            continue
        with np.load(directory / "artifacts.npz", allow_pickle=False) as z:
            for record, positions in records(cache):
                prefix = f"test-record-{record:02d}/"
                if prefix + "dirty_output" in z:
                    indices = z[prefix + "domain_indices"].astype(int)
                    extents[np.ix_(positions, indices)] = np.maximum(
                        extents[np.ix_(positions, indices)],
                        np.abs(z[prefix + "dirty_output"]).max(axis=-1),
                    )
    for directory in sorted((output / "configs").glob("*")):
        if not (directory / "artifacts.npz").exists():
            continue
        config = json.loads((directory / "config.json").read_text())
        with np.load(directory / "artifacts.npz", allow_pickle=False) as preview:
            if not any(k.startswith("test-record-") for k in preview.files):
                continue
        recipe = config.get("recipe", config)
        readable = (
            " ".join(
                f"{k}={recipe[k]}"
                for k in ["family", "K", "alpha", "cutoff", "window_length", "max_dims"]
                if k in recipe
            )
            + " "
            + config.get("domain", "whole")
        )
        pdf = directory / "test_gallery.pdf"
        pages = 0
        with np.load(directory / "artifacts.npz", allow_pickle=False) as z, PdfPages(pdf) as writer:
            for record, positions in records(cache):
                prefix = f"test-record-{record:02d}/"
                if prefix + "dirty_output" not in z:
                    continue
                indices = z[prefix + "domain_indices"].astype(int)
                prediction = full_prediction(
                    cache["raw"][positions], z[prefix + "dirty_output"], indices
                )
                for window, position in enumerate(positions):
                    status_path = directory / f"test-record-{record:02d}.json"
                    status = "see parent status"
                    if status_path.exists():
                        status = json.loads(status_path.read_text()).get("status")
                    elif (directory / "checkpoints.zip").exists():
                        with zipfile.ZipFile(directory / "checkpoints.zip") as archive:
                            name = status_path.name
                            if name in archive.namelist():
                                status = json.loads(archive.read(name)).get("status")
                    caption = f'{output.name}; {readable}; test record {record}; source start {cache["keys"][position,1]/200:g}s; status={status}; all19 dirty-output'
                    figure = waveform_figure(
                        cache["raw"][position],
                        cache["clean"][position],
                        prediction[window],
                        cache["eyes"][position],
                        names,
                        caption,
                        extents[position],
                    )
                    writer.savefig(figure)
                    pages += 1
                    if (
                        len(figures) < inline_limit
                        and window == 0
                        and recipe.get("family") in ["historical", "standard"]
                        and recipe.get("family") not in inline_families
                        and (recipe.get("family") == "historical" or recipe.get("cutoff") == 20)
                    ):
                        figures.append(figure)
                        inline_families.add(recipe["family"])
                    else:
                        plt.close(figure)
        index.append(
            dict(
                config_id=directory.name,
                pdf=pdf.relative_to(output).as_posix(),
                pages=pages,
                config=config,
            )
        )
    (output / "gallery_index.json").write_text(json.dumps(index, indent=2))
    # Reproducible validation tradeoffs and runtime; complete grids remain in CSV.
    import pandas as pd

    table = pd.read_csv(output / "metrics.csv")
    val = (
        table[table.split == "val"]
        .groupby("config_id", as_index=False)
        .agg(
            snr_db=("snr_db", "mean"),
            preservation=("relative_change", "max"),
            runtime_s=("runtime_s", "sum"),
        )
    )
    if len(val):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        axes[0].scatter(val.preservation, val.snr_db, color=PALETTE["output"])
        axes[0].axvline(0.01, color="gray", ls="--")
        axes[0].set(
            xlabel="Worst record clean-input relative RMS modification",
            ylabel="Validation record-macro SNR (dB)",
        )
        axes[1].scatter(val.runtime_s, val.snr_db, color=PALETTE["target"])
        axes[1].set(
            xlabel="Measured configuration runtime (s)", ylabel="Validation record-macro SNR (dB)"
        )
        figure.savefig(output / "validation_tradeoffs.pdf")
        plt.close(figure)
    grid_summaries(output, table)
    return figures


def grid_summaries(output, table):
    import matplotlib.pyplot as plt
    import pandas as pd

    records = []
    modes = []
    for directory in sorted((output / "configs").glob("*")):
        config = json.loads((directory / "config.json").read_text())
        recipe = config.get("recipe", {})
        selected = table[(table.config_id == directory.name) & (table.split == "val")]
        if selected.empty:
            continue
        records.append(
            dict(
                config_id=directory.name,
                **recipe,
                snr_db=selected.snr_db.mean(),
                runtime_s=selected.runtime_s.sum(),
            )
        )
        if recipe.get("family") == "autovmd" and (directory / "artifacts.npz").exists():
            with np.load(directory / "artifacts.npz", allow_pickle=False) as z:
                associations = []
                for key in z.files:
                    if key.startswith("val-record-") and key.endswith("/diagnostics_json"):
                        detail = json.loads(str(z[key]))
                        associations.extend(
                            [d for d in detail if d.get("branch") == "dirty" and "heog_cc" in d]
                        )
                for mode in range(recipe["K"]):
                    values = [d for d in associations if d["mode"] == mode]
                    for axis in ["heog", "veog"]:
                        valid = [
                            abs(d[axis + "_cc"]) for d in values if d.get(axis + "_cc") is not None
                        ]
                        modes.append(
                            dict(
                                config_id=directory.name,
                                mode=mode + 1,
                                axis=axis,
                                absolute_cc=float(np.mean(valid)) if valid else np.nan,
                            )
                        )
    if not records:
        return
    summary = pd.DataFrame(records)
    summary.to_csv(output / "grid_summary.csv", index=False)
    with __import__("matplotlib.backends.backend_pdf", fromlist=["PdfPages"]).PdfPages(
        output / "grid_summaries.pdf"
    ) as writer:
        vmd = summary[summary.family == "autovmd"]
        if len(vmd):
            pivot = vmd.pivot_table(index="K", columns="alpha", values="snr_db")
            fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
            im = ax.imshow(pivot, aspect="auto", origin="lower", cmap="viridis")
            ax.set(
                xticks=range(len(pivot.columns)),
                xticklabels=pivot.columns,
                yticks=range(len(pivot.index)),
                yticklabels=pivot.index,
                xlabel="alpha",
                ylabel="K",
                title="Validation record-macro SNR (dB), all configurations",
            )
            fig.colorbar(im, ax=ax)
            writer.savefig(fig)
            plt.close(fig)
        for family in ["standard", "riemannian_windowed", "dbscan", "gev"]:
            rows = summary[summary.family == family]
            if rows.empty:
                continue
            pivot = rows.pivot_table(
                index="window_length", columns="cutoff", values="snr_db", aggfunc="mean"
            )
            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            im = ax.imshow(pivot, aspect="auto", origin="lower")
            ax.set(
                xticks=range(len(pivot.columns)),
                xticklabels=pivot.columns,
                yticks=range(len(pivot.index)),
                yticklabels=pivot.index,
                xlabel="Cutoff",
                ylabel="Window (s)",
                title=family + " validation SNR averaged over max_dims; full rows in CSV",
            )
            fig.colorbar(im, ax=ax)
            writer.savefig(fig)
            plt.close(fig)
        if modes:
            mode_table = pd.DataFrame(modes)
            mode_table.to_csv(output / "mode_association_summary.csv", index=False)
            for axis in ["heog", "veog"]:
                pivot = mode_table[mode_table.axis == axis].pivot(
                    index="config_id", columns="mode", values="absolute_cc"
                )
                fig, ax = plt.subplots(
                    figsize=(10, max(6, len(pivot) * 0.22)), layout="constrained"
                )
                im = ax.imshow(pivot, aspect="auto", vmin=0, vmax=1, cmap="viridis")
                ax.set(
                    xticks=range(len(pivot.columns)),
                    xticklabels=pivot.columns,
                    yticks=range(len(pivot.index)),
                    yticklabels=pivot.index,
                    xlabel="Frequency-sorted mode (no dirty/clean physiological correspondence)",
                    title="Validation mean absolute "
                    + axis.upper()
                    + " Pearson (invalid modes omitted with flags retained)",
                )
                fig.colorbar(im, ax=ax)
                writer.savefig(fig)
                plt.close(fig)
