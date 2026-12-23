"""Development-only OSF VMD association thresholds, using weak condition labels.

An intervention is any valid frontal mode with max(|r_HEOG|, |r_VEOG|) >= tau.
Condition coverage is not artifact sensitivity: LABEL describes an instructed
condition, not artifact onset, a clean target, or ground truth for a VMD mode.
"""

import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

from .data import calibration_split, osf_sessions, osf_trials, prepare_sources, save_json, sha256
from .vmd import rolling_decompose


CONDITIONS = {1: "rest", 2: "lateral", 3: "vertical", 4: "blink"}
FRONTAL_NAMES = ("F3", "F4", "F7", "F8", "Fz")
THRESHOLDS = tuple(round(value / 20, 2) for value in range(1, 21))
LABEL_LIMITATION = (
    "LABEL 1=rest, 2=lateral, 3=vertical, 4=blink denotes "
    "instructed conditions, not artifact onset or mode truth. "
    "Rest intervention is an activity proxy, not a false-positive rate."
)


def participant_fold(participant, partition):
    """Use the existing participant identity, never a study/session split."""
    key = participant if participant.startswith("osf:") else "osf:" + participant
    entry = partition[key]
    if entry["role"] != "development" or entry["fold"] not in range(5):
        raise ValueError("Threshold selection requires a development participant in folds 0..4")
    return int(entry["fold"])


def association_statistics(values, eyes):
    """Sample covariance (ddof=1) and Pearson r; undefined r stays NaN."""
    values, eyes = np.asarray(values, float), np.asarray(eyes, float)
    if values.ndim != 2 or eyes.shape != (2, values.shape[-1]):
        raise ValueError("Expected signals M x T and named H/V EOG 2 x T")
    if values.shape[-1] < 2 or not np.isfinite(values).all() or not np.isfinite(eyes).all():
        raise ValueError("Association needs at least two finite paired samples")
    centered = values - values.mean(axis=-1, keepdims=True)
    centered_eyes = eyes - eyes.mean(axis=-1, keepdims=True)
    covariance = centered @ centered_eyes.T / (values.shape[-1] - 1)
    denominator = np.sqrt(
        np.mean(centered**2, axis=-1)[:, None] * np.mean(centered_eyes**2, axis=-1)[None, :]
    )
    correlation = np.full(covariance.shape, np.nan)
    np.divide(
        covariance * (values.shape[-1] - 1) / values.shape[-1],
        denominator,
        out=correlation,
        where=denominator > 0,
    )
    return covariance, np.clip(correlation, -1, 1)


def threshold_flags(scores, threshold):
    """Apply the approved inclusive, dimensionless correlation threshold."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Correlation thresholds are dimensionless and must lie in [0,1]")
    scores = np.asarray(scores, float)
    if np.any(np.isfinite(scores) & ((scores < 0) | (scores > 1))):
        raise ValueError("Scores must be absolute correlations in [0,1]")
    return np.isfinite(scores) & (scores >= threshold)


def operating_table(windows, thresholds=THRESHOLDS):
    """Balance windows within participant/condition, then participants/conditions."""
    required = {"participant", "condition", "score", "raw_score"}
    if not required.issubset(windows.columns):
        raise ValueError("Window table lacks participant, condition or association scores")
    details, summary = [], []
    for threshold in thresholds:
        rates = windows[["participant", "condition"]].copy()
        rates["mode_flag"] = threshold_flags(windows.score, threshold).astype(float)
        rates["raw_flag"] = threshold_flags(windows.raw_score, threshold).astype(float)
        grouped = rates.groupby(["participant", "condition"], as_index=False).agg(
            mode_flag=("mode_flag", "mean"),
            raw_flag=("raw_flag", "mean"),
            windows=("mode_flag", "size"),
        )
        grouped["threshold"] = threshold
        details.extend(grouped.to_dict("records"))
        means = grouped.groupby("condition")[["mode_flag", "raw_flag"]].mean()
        complete = all(condition in means.index for condition in CONDITIONS.values())
        if not complete:
            continue
        ocular = ["lateral", "vertical", "blink"]
        summary.append(
            {
                "threshold": threshold,
                "rest_intervention": float(means.loc["rest", "mode_flag"]),
                "ocular_condition_macro_coverage": float(means.loc[ocular, "mode_flag"].mean()),
                "raw_rest_intervention": float(means.loc["rest", "raw_flag"]),
                "raw_ocular_condition_macro_coverage": float(means.loc[ocular, "raw_flag"].mean()),
            }
        )
    return pd.DataFrame(summary), pd.DataFrame(details)


def select_threshold(windows, rest_limit=0.05, minimum_coverage_gain=0.0):
    """Maximize condition coverage under the resting activity constraint."""
    curve, _ = operating_table(windows)
    if curve.empty:
        return {"status": "inconclusive", "threshold": None, "reason": "missing conditions"}
    candidates = curve[curve.rest_intervention <= rest_limit + 1e-12]
    candidates = candidates.sort_values(
        ["ocular_condition_macro_coverage", "rest_intervention", "threshold"],
        ascending=[False, True, False],
    )
    if candidates.empty:
        return {"status": "inconclusive", "threshold": None, "reason": "no qualifying threshold"}
    selected = candidates.iloc[0].to_dict()
    gain = selected["ocular_condition_macro_coverage"] - selected["rest_intervention"]
    if gain <= minimum_coverage_gain + 1e-12:
        return {
            "status": "inconclusive",
            "threshold": None,
            "reason": "no meaningful ocular/rest condition separation",
            "best_candidate": selected,
        }
    return {"status": "qualified_development", **selected, "coverage_gain": gain}


def crossvalidate(windows, rest_limit=0.05, minimum_coverage_gain=0.0):
    if not windows.empty and windows.groupby("participant").fold.nunique().max() != 1:
        raise ValueError("A participant occurs in multiple folds")
    folds = []
    for fold in range(5):
        train, heldout = windows[windows.fold != fold], windows[windows.fold == fold]
        choice = select_threshold(train, rest_limit, minimum_coverage_gain)
        result = {
            "fold": fold,
            "training_selection": choice,
            "heldout_participants": sorted(heldout.participant.unique().tolist()),
        }
        if choice["threshold"] is not None and not heldout.empty:
            estimate, _ = operating_table(heldout, [choice["threshold"]])
            result["heldout_estimate"] = estimate.to_dict("records")
        else:
            result["heldout_estimate"] = []
        folds.append(result)
    return folds


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_array(archive, name, array):
    with archive.open(name + ".npy", "w", force_zip64=True) as stream:
        np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)


def _decompose_window(raw, eyes, names, max_iterations=2000):
    modes = np.zeros((len(names), 3, raw.shape[-1]), dtype=np.float32)
    residual = raw.copy()
    valid = np.zeros(len(names), dtype=bool)
    rows, diagnostics = [], []
    raw_covariance, raw_correlation = association_statistics(raw, eyes)
    scores = []
    for channel, name in enumerate(names):
        began = time.perf_counter()
        try:
            vectors, remainder, detail = rolling_decompose(
                raw[channel],
                modes=3,
                alpha=2000,
                fs=200,
                tolerance=1e-6,
                max_iterations=max_iterations,
            )
            if (
                vectors.shape != (3, raw.shape[-1])
                or not np.isfinite(vectors).all()
                or remainder.shape != raw[channel].shape
                or not np.isfinite(remainder).all()
            ):
                raise ValueError("Invalid VMD mode output")
            modes[channel], residual[channel] = vectors, remainder
            valid[channel] = not detail["hit_iteration_limit"]
            status = "converged" if valid[channel] else "iteration_limit_pass_through"
        except Exception as error:
            modes[channel] = 0
            residual[channel] = raw[channel]
            valid[channel] = False
            detail = {
                "error": repr(error),
                "iterations": 0,
                "centers_hz": [None] * 3,
                "runtime_s": time.perf_counter() - began,
            }
            status = "failed_pass_through"
        covariance, correlation = association_statistics(modes[channel], eyes)
        if valid[channel] and np.isfinite(correlation).any():
            scores.append(float(np.nanmax(np.abs(correlation))))
        diagnostics.append({"channel": name, "status": status, **detail})
        for mode in range(3):
            row = {
                "channel": name,
                "mode": mode + 1,
                "solver_status": status,
                "valid": bool(valid[channel]),
                "iterations": detail["iterations"],
                "mode_power": float(np.mean(modes[channel, mode].astype(float) ** 2)),
                "center_hz": detail["centers_hz"][mode],
                "residual_energy": float(np.sum(residual[channel].astype(float) ** 2)),
                "raw_energy": float(np.sum(raw[channel].astype(float) ** 2)),
                "solver_runtime_s": detail["runtime_s"],
                "error": detail.get("error", ""),
            }
            for axis, label in enumerate(("heog", "veog")):
                row.update(
                    {
                        label + "_covariance": float(covariance[mode, axis]),
                        label + "_correlation": float(correlation[mode, axis]),
                        label + "_abs_correlation": float(abs(correlation[mode, axis])),
                        "raw_" + label + "_covariance": float(raw_covariance[channel, axis]),
                        "raw_" + label + "_correlation": float(raw_correlation[channel, axis]),
                        "raw_"
                        + label
                        + "_abs_correlation": float(abs(raw_correlation[channel, axis])),
                    }
                )
            rows.append(row)
    raw_score = (
        float(np.nanmax(np.abs(raw_correlation))) if np.isfinite(raw_correlation).any() else np.nan
    )
    # Failed channels contribute no intervention; their complete raw window remains cached.
    score = max(scores, default=0.0 if not valid.all() else np.nan)
    return modes, residual, valid, rows, diagnostics, score, raw_score


def _sample_class_rows(raw, modes, eyes, classes, names, valid):
    """Descriptive within-window subsets; these are not independent events."""
    rows = []
    class_names = {
        0: "none",
        1: "rightwards",
        2: "leftwards",
        3: "upwards",
        4: "downwards",
        5: "blink",
        6: "resting_activity",
        -1: "unknown",
    }
    for sample_class in range(7) if np.all(classes >= 0) else [-1]:
        mask = classes == sample_class
        count = int(mask.sum())
        eligible = sample_class >= 0 and count >= 32
        for channel, name in enumerate(names):
            if eligible:
                covariance, correlation = association_statistics(
                    modes[channel][:, mask], eyes[:, mask]
                )
                raw_covariance, raw_correlation = association_statistics(
                    raw[channel : channel + 1, mask], eyes[:, mask]
                )
            else:
                covariance = correlation = np.full((3, 2), np.nan)
                raw_covariance = raw_correlation = np.full((1, 2), np.nan)
            for mode in range(3):
                row = {
                    "channel": name,
                    "mode": mode + 1,
                    "artifact_class": sample_class,
                    "artifact_class_name": class_names[sample_class],
                    "sample_count": count,
                    "sample_fraction": count / len(classes),
                    "subset_eligible": eligible,
                    "valid_solver": bool(valid[channel]),
                    "subset_status": (
                        "within_window_subset"
                        if eligible
                        else ("unknown_labels" if sample_class < 0 else "fewer_than_32_samples")
                    ),
                }
                for axis, label in enumerate(("heog", "veog")):
                    row.update(
                        {
                            label + "_covariance": float(covariance[mode, axis]),
                            label + "_correlation": float(correlation[mode, axis]),
                            label + "_abs_correlation": float(abs(correlation[mode, axis])),
                            "raw_" + label + "_covariance": float(raw_covariance[0, axis]),
                            "raw_" + label + "_correlation": float(raw_correlation[0, axis]),
                        }
                    )
                rows.append(row)
    return rows


def _figures(output, windows, curve):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for condition in CONDITIONS.values():
        values = windows.loc[windows.condition == condition, "score"].dropna()
        if len(values):
            axis.hist(
                values, bins=np.linspace(0, 1, 21), histtype="step", density=True, label=condition
            )
    axis.set(
        xlabel="Maximum valid frontal mode |Pearson r| with H/V EOG",
        ylabel="Window density",
        title="Instructed-condition association distributions",
    )
    if not windows.empty:
        axis.legend()
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output / ("association_distribution." + extension))
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 4))
    if not curve.empty:
        axis.plot(curve.threshold, curve.rest_intervention, label="Rest intervention")
        axis.plot(
            curve.threshold,
            curve.ocular_condition_macro_coverage,
            label="Ocular condition macro coverage",
        )
        axis.plot(curve.threshold, curve.raw_rest_intervention, "--", label="Raw EEG rest control")
        axis.plot(
            curve.threshold,
            curve.raw_ocular_condition_macro_coverage,
            "--",
            label="Raw EEG ocular control",
        )
        axis.legend()
    axis.axhline(0.05, color="black", linestyle=":")
    axis.set(
        xlabel="Dimensionless |r| threshold (>=)",
        ylabel="Participant-balanced window fraction",
        ylim=(-0.02, 1.02),
        title="Development operating curve; weak condition labels",
    )
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output / ("threshold_operating_curve." + extension))
    plt.close(figure)


def run(source_root, input_root, output, config):
    """Prepare verified sources and run on Kaggle only; synthetic helpers run locally.

    The versioned ``condition_provenance_path`` carries the inspected source
    identity and trial-label mapping. Its evidence is retained for review, not
    inferred from correlations. ``osf_max_sessions`` and ``max_trials_per_condition``
    default to zero (all); any intentional restriction makes coverage incomplete.
    """
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Real EEG numerical work is Kaggle only")
    source_root, output = Path(source_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    budget = float(config.get("budget_seconds", 7200))
    max_iterations = config.get("vmd", {}).get("max_iterations", 2000)
    if not isinstance(max_iterations, int) or not 2000 <= max_iterations <= 10000:
        raise ValueError("VMD iteration allowance must be an integer in [2000,10000]")
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("budget_seconds must be finite and positive")
    provenance_path = source_root / config.get(
        "condition_provenance_path", "docs/provenance/osf_condition_labels_20261019.json"
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected_mapping = {
        "1": "rest",
        "2": "horizontal eye movement",
        "3": "vertical eye movement",
        "4": "blink",
    }
    if (
        provenance.get("verified_mappings", {}).get("trial_condition", {}).get("values")
        != expected_mapping
        or not provenance.get("evidence_records")
        or not provenance.get("dataset", {}).get("osf_readme", {}).get("osf_sha256")
    ):
        raise ValueError("Versioned inspected OSF condition evidence or trial mapping is absent")
    if "condition_provenance" in config and config["condition_provenance"] != provenance:
        raise ValueError("Injected condition evidence differs from the versioned provenance file")
    if (
        tuple(config.get("thresholds", THRESHOLDS)) != THRESHOLDS
        or config.get("maximum_resting_intervention", 0.05) != 0.05
        or tuple(config.get("common_frontal_names", FRONTAL_NAMES)) != FRONTAL_NAMES
    ):
        raise ValueError(
            "This study requires its approved thresholds, rest constraint and frontal names"
        )
    partition_path = source_root / "docs/provenance/osf_partition.json"
    partition = json.loads(partition_path.read_text(encoding="utf-8"))["partitions"]
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = "unavailable"
    versions = {}
    for package in ("numpy", "scipy", "pandas", "matplotlib", "pymatreader"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    save_json(
        output / "configuration.json",
        {
            "requested": config,
            "fs": 200,
            "window": 1024,
            "hop": 1024,
            "modes": 3,
            "alpha": 2000,
            "tolerance": 1e-6,
            "max_iterations": max_iterations,
            "thresholds": list(THRESHOLDS),
            "comparison": "greater-than-or-equal",
            "rest_limit": 0.05,
            "minimum_coverage_gain": float(config.get("minimum_coverage_gain", 0)),
            "selection_references": "matched 0.5–40 Hz preprocessed HEOG and VEOG",
            "condition_provenance": provenance,
            "condition_provenance_sha256": sha256(provenance_path),
            "covariance_ddof": 1,
            "label_limitation": LABEL_LIMITATION,
            "sample_class_subsets": "Within original VMD windows; >=32 samples, potentially discontiguous; not independent events",
            "partition_sha256": sha256(partition_path),
            "git_sha": git_sha,
            "source_code_sha256": sha256(Path(__file__)),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": versions,
            "started_utc": _utc(),
        },
    )
    events = (output / "events.jsonl").open("a", encoding="utf-8", buffering=1)

    def event(kind, **details):
        payload = json.dumps(
            {
                "utc": _utc(),
                "elapsed_seconds": time.perf_counter() - began,
                "event": kind,
                **details,
            },
            allow_nan=False,
        )
        events.write(payload + "\n")
        print("OSF_THRESHOLD " + payload, flush=True)

    work = Path(tempfile.mkdtemp(prefix="osf-threshold-originals-"))
    windows, sessions, issues = [], [], []
    timed_out = False
    processed_sessions = 0
    eligible_windows = 0
    try:
        event("source_preparation_started")
        root = prepare_sources(
            input_root, work / "originals", output, config["source_supplement_sha256"]
        )
        available = osf_sessions(root, partition, 0)
        limit = int(config.get("osf_max_sessions", 0))
        trial_limit = int(config.get("max_trials_per_condition", 0))
        if limit < 0 or trial_limit < 0:
            raise ValueError("Session/trial limits must be nonnegative; zero means all")
        selected = available[:limit] if limit else available
        common = set(name.upper() for name in FRONTAL_NAMES)
        # Preflight fixes one named intersection before any window is selected.
        for path in selected:
            if time.perf_counter() - began >= budget:
                timed_out = True
                break
            try:
                trials, metadata = osf_trials(path)
                participant_fold(metadata["participant"], partition)
                _, scoring, policy = calibration_split(trials)
                if any(trial["condition"] not in CONDITIONS for trial in trials):
                    raise ValueError("Unexpected LABEL code")
                names = [name.upper() for name in metadata["channel_names"]]
                present = set(names)
                common &= present
                missing = [name for name in FRONTAL_NAMES if name.upper() not in present]
                sessions.append(
                    {
                        "path": path,
                        "metadata": metadata,
                        "policy": policy,
                        "missing_requested_names": missing,
                        "eligible_windows": sum(
                            trial["eeg"].shape[-1] // 1024 for trial in scoring
                        ),
                    }
                )
                eligible_windows += sessions[-1]["eligible_windows"]
                event("session_preflight", record=metadata["record"], missing_names=missing)
                del trials, scoring
            except Exception as error:
                issues.append({"session": path.name, "stage": "preflight", "error": repr(error)})
                event("session_failed", **issues[-1])
        names = [name for name in FRONTAL_NAMES if name.upper() in common]
        if not sessions or not names:
            issues.append(
                {
                    "stage": "preflight",
                    "error": "No eligible sessions or shared named frontal channels",
                }
            )
        association_path = output / "per_window_mode_associations.csv"
        with (
            association_path.open("w", newline="", encoding="utf-8") as stream,
            (output / "per_sample_class_mode_associations.csv").open(
                "w", newline="", encoding="utf-8"
            ) as class_stream,
        ):
            writer = None
            class_writer = None
            for session in sessions if names else []:
                if time.perf_counter() - began >= budget:
                    timed_out = True
                    break
                metadata = session["metadata"]
                try:
                    trials, fresh = osf_trials(session["path"])
                    calibration, scoring, policy = calibration_split(trials)
                    indices = [
                        fresh["channel_names"].index(
                            next(
                                value
                                for value in fresh["channel_names"]
                                if value.upper() == name.upper()
                            )
                        )
                        for name in names
                    ]
                    session_dir = output / "sessions" / metadata["record"]
                    session_dir.mkdir(parents=True, exist_ok=True)
                    save_json(
                        session_dir / "metadata.json",
                        {
                            **metadata,
                            "selected_frontal_names": names,
                            "source_row_indices": indices,
                            "missing_requested_names": session["missing_requested_names"],
                            "fold": participant_fold(metadata["participant"], partition),
                            "calibration_policy": policy,
                            "calibration_trial_ids": [trial["index"] for trial in calibration],
                            "scoring_trial_ids": [trial["index"] for trial in scoring],
                            "calibration_used_for_threshold_selection": False,
                            "source_companion_hashes": {
                                path.name: sha256(path)
                                for path in session["path"].parent.glob(
                                    session["path"].stem + ".fdt"
                                )
                            },
                            "condition_provenance": provenance,
                            "label_limitation": LABEL_LIMITATION,
                        },
                    )
                    counts = {condition: 0 for condition in CONDITIONS}
                    with zipfile.ZipFile(
                        session_dir / "mode_windows.npz",
                        "w",
                        compression=zipfile.ZIP_DEFLATED,
                        allowZip64=True,
                    ) as cache:
                        _write_array(cache, "channel_names", names)
                        _write_array(cache, "source_row_indices", indices)
                        _write_array(cache, "sampling_rate", 200)
                        session_window = 0
                        for trial in scoring:
                            condition = trial["condition"]
                            if trial_limit and counts[condition] >= trial_limit:
                                continue
                            counts[condition] += 1
                            for start in range(0, trial["eeg"].shape[-1] - 1024 + 1, 1024):
                                if time.perf_counter() - began >= budget:
                                    timed_out = True
                                    break
                                raw = trial["eeg"][indices, start : start + 1024]
                                eyes = trial["eyes"][:, start : start + 1024]
                                labels = trial.get("artifact_classes")
                                if labels is None:
                                    classes = np.full(1024, -1, dtype=np.int16)
                                    issue = {
                                        "session": metadata["record"],
                                        "trial": trial["index"],
                                        "stage": "sample_labels",
                                        "error": "Sample artifact classes absent; retained as unknown",
                                    }
                                    if issue not in issues:
                                        issues.append(issue)
                                else:
                                    classes = np.asarray(labels)[start : start + 1024]
                                    if (
                                        classes.shape != (1024,)
                                        or not np.isin(classes, range(7)).all()
                                    ):
                                        raise ValueError(
                                            "Sample classes must be aligned integer codes 0..6"
                                        )
                                modes, residual, valid, rows, diagnostics, score, raw_score = (
                                    _decompose_window(raw, eyes, names, max_iterations)
                                )
                                key = {
                                    "record": metadata["record"],
                                    "participant": metadata["participant"],
                                    "study": metadata["study"],
                                    "fold": participant_fold(metadata["participant"], partition),
                                    "trial": trial["index"],
                                    "start": start,
                                    "condition": CONDITIONS[condition],
                                }
                                prefix = f"window_{session_window:06d}_"
                                for label, array in {
                                    "raw": raw,
                                    "eyes": eyes,
                                    "modes": modes,
                                    "residual": residual,
                                    "valid": valid,
                                    "artifact_classes": classes,
                                    "pass_through": np.where(valid[:, None], 0, raw),
                                    "metadata_json": json.dumps({**key, "solver": diagnostics}),
                                }.items():
                                    _write_array(cache, prefix + label, array)
                                for detail in rows:
                                    row = {**key, **detail}
                                    if writer is None:
                                        writer = csv.DictWriter(stream, fieldnames=list(row))
                                        writer.writeheader()
                                    writer.writerow(row)
                                for detail in _sample_class_rows(
                                    raw, modes, eyes, classes, names, valid
                                ):
                                    row = {**key, **detail}
                                    if class_writer is None:
                                        class_writer = csv.DictWriter(
                                            class_stream, fieldnames=list(row)
                                        )
                                        class_writer.writeheader()
                                    class_writer.writerow(row)
                                stream.flush()
                                class_stream.flush()
                                windows.append(
                                    {
                                        **key,
                                        "score": score,
                                        "raw_score": raw_score,
                                        "failed_channels": int((~valid).sum()),
                                        "undefined_mode_associations": sum(
                                            not np.isfinite(row[axis + "_correlation"])
                                            for row in rows
                                            if row["valid"]
                                            for axis in ("heog", "veog")
                                        ),
                                        "undefined_raw_associations": sum(
                                            not np.isfinite(row["raw_" + axis + "_correlation"])
                                            for row in rows
                                            if row["mode"] == 1
                                            for axis in ("heog", "veog")
                                        ),
                                        **{
                                            f"class_{code}_count": int((classes == code).sum())
                                            for code in range(7)
                                        },
                                        "unknown_class_count": int((classes < 0).sum()),
                                    }
                                )
                                session_window += 1
                                if session_window % 10 == 0:
                                    event(
                                        "window_heartbeat",
                                        record=metadata["record"],
                                        session_windows=session_window,
                                        total_saved_windows=len(windows),
                                    )
                            if timed_out:
                                break
                    processed_sessions += 1
                    event("session_cached", record=metadata["record"], windows=session_window)
                    if timed_out:
                        break
                except Exception as error:
                    issues.append(
                        {"session": metadata["record"], "stage": "processing", "error": repr(error)}
                    )
                    event("session_failed", **issues[-1])
    except Exception as error:
        issues.append({"stage": "run", "error": repr(error)})
        event("run_failed", **issues[-1])
    finally:
        columns = [
            "record",
            "participant",
            "study",
            "fold",
            "trial",
            "start",
            "condition",
            "score",
            "raw_score",
            "failed_channels",
            "undefined_mode_associations",
            "undefined_raw_associations",
            *[f"class_{code}_count" for code in range(7)],
            "unknown_class_count",
        ]
        frame = pd.DataFrame(windows, columns=columns)
        frame.to_csv(output / "per_window.csv", index=False)
        curve, participant_rates = operating_table(frame)
        curve.to_csv(output / "threshold_operating_curve.csv", index=False)
        valid_curve, _ = operating_table(frame[frame.failed_channels == 0])
        valid_curve.to_csv(output / "valid_solver_threshold_operating_curve.csv", index=False)
        participant_rates.to_csv(output / "participant_condition_threshold_rates.csv", index=False)
        frame.groupby(
            ["participant", "condition", "failed_channels"], as_index=False
        ).size().to_csv(output / "participant_condition_failure_strata.csv", index=False)
        if not participant_rates.empty:
            participant_rates.groupby(["threshold", "condition"], as_index=False)[
                ["mode_flag", "raw_flag"]
            ].mean().to_csv(output / "condition_threshold_rates.csv", index=False)
        coverage_complete = (
            not timed_out
            and not issues
            and len(selected) == len(available)
            and not trial_limit
            and len(frame) == eligible_windows
            and tuple(names) == FRONTAL_NAMES
        )
        expected_participants = {
            key.removeprefix("osf:")
            for key, value in partition.items()
            if value["role"] == "development"
        }
        observed_participants = set(frame.participant)
        condition_complete = bool(len(frame)) and all(
            set(group.condition) == set(CONDITIONS.values())
            for _, group in frame.groupby("participant")
        )
        coverage_complete = (
            coverage_complete
            and expected_participants == observed_participants
            and condition_complete
        )
        minimum_gain = float(config.get("minimum_coverage_gain", 0))
        choice = select_threshold(frame, minimum_coverage_gain=minimum_gain)
        folds = crossvalidate(frame, minimum_coverage_gain=minimum_gain)
        folds_complete = all(bool(fold["heldout_estimate"]) for fold in folds)
        status = "complete" if coverage_complete else "incomplete"
        solver_failures = int(frame.failed_channels.sum())
        undefined_windows = int(
            (
                (frame.undefined_mode_associations > 0)
                | (frame.undefined_raw_associations > 0)
                | frame.score.isna()
            ).sum()
        )
        qualified = (
            coverage_complete
            and folds_complete
            and solver_failures == 0
            and undefined_windows == 0
            and choice["status"] == "qualified_development"
        )
        save_json(
            output / "threshold_selection.json",
            {
                "status": (
                    "qualified_development"
                    if qualified
                    else ("incomplete" if not coverage_complete else "inconclusive")
                ),
                "execution_complete": True,
                "final_development_threshold": choice["threshold"] if qualified else None,
                "candidate_selection": choice,
                "five_fold_results": folds,
                "qualified": bool(qualified),
                "folds_complete": folds_complete,
                "solver_failures_prevent_qualification": solver_failures > 0,
                "undefined_association_windows": undefined_windows,
                "undefined_mode_associations_valid_solvers": int(
                    frame.undefined_mode_associations.sum()
                ),
                "undefined_raw_associations": int(frame.undefined_raw_associations.sum()),
                "confirmation_participants_used": False,
                "label_limitation": LABEL_LIMITATION,
            },
        )
        save_json(
            output / "coverage.json",
            {
                "status": status,
                "coverage_complete": coverage_complete,
                "execution_complete": True,
                "timed_out": timed_out,
                "budget_seconds": budget,
                "available_development_sessions": len(available) if "available" in locals() else 0,
                "preflight_sessions": len(sessions),
                "processed_sessions": processed_sessions,
                "eligible_windows_preflight": eligible_windows,
                "saved_windows": len(frame),
                "failed_channel_windows": solver_failures,
                "undefined_association_windows": undefined_windows,
                "session_window_coverage": [
                    {
                        "record": item["metadata"]["record"],
                        "eligible_windows": item["eligible_windows"],
                        "saved_windows": int((frame.record == item["metadata"]["record"]).sum()),
                    }
                    for item in sessions
                ],
                "limits": {
                    "osf_max_sessions": int(config.get("osf_max_sessions", 0)),
                    "max_trials_per_condition": int(config.get("max_trials_per_condition", 0)),
                    "zero_means_all": True,
                    "budget_enforcement": "cooperative between source sessions and VMD windows",
                },
                "common_frontal_names": names if "names" in locals() else [],
                "approved_five_channel_montage_complete": (
                    tuple(names) == FRONTAL_NAMES if "names" in locals() else False
                ),
                "missing_names_by_session": {
                    item["metadata"]["record"]: item["missing_requested_names"] for item in sessions
                },
                "expected_development_participants": sorted(expected_participants),
                "observed_development_participants": sorted(observed_participants),
                "all_participants_have_all_conditions": condition_complete,
                "issues": issues,
                "finished_utc": _utc(),
                "runtime_seconds": time.perf_counter() - began,
            },
        )
        _figures(output, frame, curve)
        event("finished", status=status, final_threshold=choice["threshold"] if qualified else None)
        events.close()
    return json.loads((output / "threshold_selection.json").read_text())
