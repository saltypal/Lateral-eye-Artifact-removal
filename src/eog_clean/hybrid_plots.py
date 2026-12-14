"""Small, explicit galleries for the validation-selected regional hybrids."""

import json
from pathlib import Path

import numpy as np

from .campaign_plots import waveform_figure
from .metrics import correlations, paired


def export(campaign):
    """Show all19 metrics, then best/worst records; avoid a PDF per grid point."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import pandas as pd

    root = Path(campaign.output) / "hybrid_search"
    selection = json.loads((root / "selection.json").read_text())
    selected = selection["selected"]
    paths = [("Historical frontal + unchanged nonfrontal", root / "baseline-historical-test.npz")]
    paths += [(row["config_id"], root / (row["config_id"] + "-test.npz")) for row in selected]
    entries = []
    names = campaign.inputs["montage"]["channel_names_in_paper_list_order"]
    extents = {}
    for label, path in paths:
        if not path.exists():
            print("HYBRID_PLOT_SKIPPED", label, "no test artifact", flush=True)
            continue
        with np.load(path, allow_pickle=False) as source:
            data = {
                key: source[key].copy()
                for key in ["raw", "clean", "prediction", "clean_output", "eyes", "keys"]
            }
        if data["prediction"].shape != data["raw"].shape or data["raw"].shape[1:] != (19, 1024):
            raise ValueError("Plot inputs must be windows x19 x1024")
        scores = np.array(
            [
                paired(p, t)["pooled_window_snr_db"]
                for p, t in zip(data["prediction"], data["clean"])
            ]
        )
        ids = sorted(set(data["keys"][:, 0].tolist()))
        record_scores = {
            record: float(scores[data["keys"][:, 0] == record].mean()) for record in ids
        }
        data["record_scores"] = record_scores
        data["snr_db"] = float(np.mean(list(record_scores.values())))
        for raw, clean, predicted, key in zip(
            data["raw"], data["clean"], data["prediction"], data["keys"]
        ):
            token = tuple(key.tolist())
            maximum = np.maximum.reduce(
                [np.abs(raw).max(-1), np.abs(clean).max(-1), np.abs(predicted).max(-1)]
            )
            extents[token] = np.maximum(extents.get(token, np.zeros(19)), maximum)
        entries.append((label, data))
    if not entries:
        raise ValueError("No selected test arrays available for presentation")

    rows = [
        dict(
            configuration=label,
            test_record_macro_snr_db=data["snr_db"],
            records=len(data["record_scores"]),
        )
        for label, data in entries
    ]
    table = pd.DataFrame(rows)
    try:
        from IPython.display import display
    except ImportError:
        print(table.to_string(index=False), flush=True)
    else:
        display(table)
    figure, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    axis.barh(range(len(rows)), table.test_record_macro_snr_db, color="#0072B2")
    axis.set(
        yticks=range(len(rows)),
        yticklabels=[
            ("Historical baseline" if i == 0 else label) for i, (label, _) in enumerate(entries)
        ],
        xlabel="Complete 19-channel paired reconstruction SNR (dB)",
        title="Exposed comparison records: parameters selected on validation only",
    )
    for i, value in enumerate(table.test_record_macro_snr_db):
        axis.text(value, i, f"  {value:.3f}", va="center")
    figure.savefig(root / "selected_snr.pdf")
    inline = [figure]
    pages = 0
    with PdfPages(root / "selected_waveforms.pdf") as pdf:
        for label, data in entries:
            # Equal windows per record; all records remain in the numerical table.
            before = np.mean(
                [np.abs(correlations(x, e)) for x, e in zip(data["raw"], data["eyes"])], axis=0
            )
            after = np.mean(
                [np.abs(correlations(x, e)) for x, e in zip(data["prediction"], data["eyes"])],
                axis=0,
            )
            heatmap, axes = plt.subplots(1, 2, figsize=(9, 8), layout="constrained")
            for axis, values, title in zip(
                axes, [before, after], ["Contaminated input", "Cleaned output"]
            ):
                artist = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
                axis.set(
                    xticks=[0, 1],
                    xticklabels=["HEOG", "VEOG"],
                    yticks=range(19),
                    yticklabels=names,
                    title=title,
                )
                for channel in range(19):
                    for ocular in range(2):
                        axis.text(
                            ocular,
                            channel,
                            f"{values[channel, ocular]:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if values[channel, ocular] < 0.5 else "black",
                        )
            heatmap.colorbar(artist, ax=axes, label="Mean absolute Pearson correlation")
            heatmap.suptitle(label + "\nAll19 channels, exposed comparison records")
            pdf.savefig(heatmap)
            plt.close(heatmap)
            pages += 1
            ordered = sorted(data["record_scores"], key=data["record_scores"].get)
            cases = list(dict.fromkeys([ordered[0], ordered[-1]]))
            for record in cases:
                positions = np.flatnonzero(data["keys"][:, 0] == record)
                for position in positions:
                    key = data["keys"][position]
                    caption = f'{label}; record {record}; source start {key[1]/200:g}s; record SNR {data["record_scores"][record]:.3f} dB'
                    wave = waveform_figure(
                        data["raw"][position],
                        data["clean"][position],
                        data["prediction"][position],
                        data["eyes"][position],
                        names,
                        caption,
                        extents[tuple(key.tolist())],
                    )
                    pdf.savefig(wave)
                    pages += 1
                    if len(inline) < 2 and label != entries[0][0]:
                        inline.append(wave)
                    else:
                        plt.close(wave)
            print("HYBRID_GALLERY_CONFIG_COMPLETE", label, "pages", pages, flush=True)
    (root / "gallery_index.json").write_text(
        json.dumps(
            dict(
                pages=pages,
                configurations=len(entries),
                selection="Validation-frozen shortlist plus historical baseline",
                waveform_cases="Lowest and highest record SNR per configuration; all three windows per selected record",
                all_records_metrics="summary files and per-channel table",
                pdf="selected_waveforms.pdf",
            ),
            indent=2,
        )
    )
    print("HYBRID_PRESENTATION_COMPLETE", json.dumps(rows), flush=True)
    return inline
