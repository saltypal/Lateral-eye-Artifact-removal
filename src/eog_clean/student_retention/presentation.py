"""Export inspectable record tables, loss ablations and measured waveform figures."""

import csv, json
from pathlib import Path
import numpy as np
from .preparation import NAMES


def export(output):
    output = Path(output)
    rows = []
    configurations = []
    for path in sorted(output.glob("screens/*/summary.json")) + sorted(
        output.glob("finalists/*/summary.json")
    ):
        raw = json.loads(path.read_text())
        result = (
            raw
            if "pools" in raw
            else raw.get("selected_validation") or (raw.get("validation_milestones") or [None])[-1]
        )
        if result is None:
            continue
        paired = result["pools"].get("klados:paired", {})
        configurations.append(
            dict(
                run=path.parent.relative_to(output).as_posix(),
                **result["config"],
                updates=result["updates"],
                total_training_updates=raw.get("updates", result["updates"]),
                matched_updates_completed=raw.get(
                    "complete", result.get("matched_updates_completed", False)
                ),
                preservation_passed=result["preservation_passed"],
                klados_pooled_snr_db=paired.get("snr_db"),
                frontal_pooled_snr_db=paired.get("regions", {}).get("frontal", {}).get("snr_db"),
                nonfrontal_pooled_snr_db=paired.get("regions", {})
                .get("nonfrontal", {})
                .get("snr_db"),
                osf_controlled_snr_db=result["pools"].get("osf:controlled", {}).get("snr_db"),
                lemon_controlled_snr_db=result["pools"].get("lemon:controlled", {}).get("snr_db"),
                measured_cpu_packet_latency_ms=result["cpu_packet_latency_ms"],
                parameters=result["parameters"],
                seconds=result["seconds"],
            )
        )
    if configurations:
        with (output / "configuration_comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(configurations[0]))
            writer.writeheader()
            writer.writerows(configurations)
    for path in sorted(output.rglob("validation*.json")) + sorted(output.glob("test*.json")):
        summary = json.loads(path.read_text())
        if not isinstance(summary, dict) or "records" not in summary:
            continue
        for record in summary["records"]:
            p = record["preservation"]
            probes = record["probes"]
            rows.append(
                dict(
                    run=path.parent.relative_to(output).as_posix(),
                    split=summary["label"],
                    domain=record["domain"],
                    record=record["record"],
                    kind=record["kind"],
                    snr_db=(record["reconstruction"] or {}).get("snr_db"),
                    clean_input_relative_rms=p["relative_rms_modification"],
                    covariance_error=p["covariance_error"],
                    frontal_snr_db=record["regions"].get("frontal", {}).get("snr_db"),
                    nonfrontal_snr_db=record["regions"].get("nonfrontal", {}).get("snr_db"),
                    alpha_worst_abs_db=p["bands"][2]["worst_abs_db"],
                    beta_worst_abs_db=p["bands"][3]["worst_abs_db"],
                    probe_worst_nrmse=max(
                        (r["nrmse"] for r in probes if r["nrmse"] is not None), default=None
                    ),
                    probe_gain_min=min(
                        (r["gain"] for r in probes if r["gain"] is not None), default=None
                    ),
                    probe_gain_max=max(
                        (r["gain"] for r in probes if r["gain"] is not None), default=None
                    ),
                    run_preservation_passed=summary["preservation_passed"],
                )
            )
    if rows:
        with (output / "record_comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib.pyplot as plt

    figures = []
    histories = []
    for path in sorted(output.glob("screens/*/events.jsonl")):
        saved = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        steps = [row for row in saved if row.get("event") == "student_update"]
        if steps:
            histories.append((path.parent.name, steps))
    if histories:
        figure, axis = plt.subplots(figsize=(11, 4))
        for name, steps in histories:
            axis.plot(
                [r["step"] for r in steps], [r["total"] for r in steps], label=name, alpha=0.8
            )
        axis.set_xlabel("Optimizer updates")
        axis.set_ylabel("Logged batch total loss (different ablations have different objectives)")
        axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        figure.savefig(output / "screen_loss_history.png", dpi=160)
        figures.append(figure)
    if rows:
        fig, ax = plt.subplots(figsize=(11, 4))
        labels = [r["run"] + " / " + r["domain"] for r in rows]
        ax.scatter(
            range(len(rows)),
            [r["snr_db"] if r["snr_db"] is not None else np.nan for r in rows],
            s=8,
        )
        ax.axhline(20, color="black", ls="--", label="20 dB goal (paired/controlled only)")
        ax.set_ylabel("Record energy-pooled SNR (dB)")
        ax.set_xlabel("Record/candidate row in record_comparison.csv")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "record_snr.png", dpi=160)
        figures.append(fig)
    paths = sorted(output.glob("test*-waveforms/*.npz"))
    if not paths:
        paths = [
            next(folder.glob("validation*-waveforms/*.npz"))
            for folder in sorted(output.glob("screens/*"))
            if list(folder.glob("validation*-waveforms/*.npz"))
        ]
    if paths:
        for position, path in enumerate(
            paths[:6] if not (output / "test.json").exists() else paths[:1]
        ):
            with np.load(path, allow_pickle=False) as z:
                raw = z["x"][:, -1024:]
                target = z["target"][:, -1024:]
                prediction = z["prediction"]
                fig, axes = plt.subplots(19, 1, figsize=(14, 24), sharex=True)
                t = np.arange(1024) / 200
                for channel, axis in enumerate(axes):
                    axis.plot(t, raw[channel], color="gray", alpha=0.6, label="Contaminated EEG")
                    axis.plot(t, target[channel], color="black", lw=0.7, label="Reference EEG")
                    axis.plot(
                        t, prediction[channel], color="tab:blue", lw=0.7, label="Student output"
                    )
                    axis.set_ylabel(NAMES[channel])
                axes[0].legend(ncol=3)
                axes[-1].set_xlabel("Time (s), prepared 200 Hz")
                fig.suptitle(
                    "19 channels: "
                    + path.parent.parent.relative_to(output).as_posix()
                    + "; paired/controlled reference"
                )
                fig.tight_layout()
                fig.savefig(output / f"all19_waveforms_{position}.png", dpi=130)
                figures.append(fig)
    return rows, figures
