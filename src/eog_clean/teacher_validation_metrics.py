"""Waveform-derived paired evaluation and strict comparator-based qualification."""

import numpy as np
from scipy.signal import periodogram

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 30)}
REQUIRED = (
    "pooled_snr_db",
    "snr_db",
    "worst_window_snr_db",
    "worst_record_snr_db",
    "nrmse",
    "target_cc",
    "mean_band_error_db",
    "worst_record_band_error_db",
    "mean_covariance_error",
    "worst_record_covariance_error",
)
REQUIRED += tuple(
    prefix + band + "_error_db" for band in BANDS for prefix in ("mean_", "worst_record_")
)


def ratio(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide(numerator, denominator))


def snr(signal_energy, error_energy):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(10 * np.log10(ratio(signal_energy, error_energy)))


def pearson(first, second):
    first = np.asarray(first, float) - np.mean(first)
    second = np.asarray(second, float) - np.mean(second)
    return float(
        np.clip(
            ratio(np.sum(first * second), np.linalg.norm(first) * np.linalg.norm(second)), -1, 1
        )
    )


def compose_disjoint(raw, components):
    """Assemble channel waveforms, rejecting overlap rather than combining dB."""
    result = np.asarray(raw, float).copy()
    if result.ndim != 3:
        raise ValueError("Expected windows x channels x samples")
    occupied = set()
    for channels, output in components:
        channels = list(channels)
        if (
            len(set(channels)) != len(channels)
            or occupied.intersection(channels)
            or any(index < 0 or index >= result.shape[1] for index in channels)
        ):
            raise ValueError("Regional channel assignments overlap or leave the montage")
        if np.shape(output) != result[:, channels].shape:
            raise ValueError("Regional component shape differs")
        occupied.update(channels)
        result[:, channels] = output
    return result


def _window(prediction, counterfactual, target, raw, eyes):
    signal = float(np.sum(target**2))
    error = float(np.sum((prediction - target) ** 2))
    frequency, predicted_power = periodogram(prediction, fs=200, axis=-1)
    _, target_power = periodogram(target, fs=200, axis=-1)
    bands, channel_bands = {}, {}
    for name, (low, high) in BANDS.items():
        mask = (frequency >= low) & (frequency < high)
        with np.errstate(divide="ignore", invalid="ignore"):
            channel_bands[name + "_error_db"] = np.abs(
                10
                * np.log10(
                    predicted_power[:, mask].sum(axis=-1) / target_power[:, mask].sum(axis=-1)
                )
            )
            bands[name + "_error_db"] = float(np.mean(channel_bands[name + "_error_db"]))
    target_covariance = np.atleast_2d(np.cov(target))
    predicted_covariance = np.atleast_2d(np.cov(prediction))
    result = {
        "signal_energy": signal,
        "error_energy": error,
        "snr_db": snr(signal, error),
        "nrmse": np.sqrt(ratio(error, signal)),
        "target_cc": float(np.mean([pearson(a, b) for a, b in zip(prediction, target)])),
        "covariance_error": ratio(
            np.linalg.norm(predicted_covariance - target_covariance),
            np.linalg.norm(target_covariance),
        ),
        "clean_input_change": np.sqrt(ratio(np.sum((counterfactual - target) ** 2), signal)),
        **bands,
    }
    result["band_error_db"] = float(np.mean(list(bands.values())))
    channels = []
    for channel in range(len(target)):
        truth, output = target[channel], prediction[channel]
        row = {
            "channel": channel,
            "signal_energy": float(np.sum(truth**2)),
            "error_energy": float(np.sum((output - truth) ** 2)),
            "target_cc": pearson(output, truth),
            "clean_input_change": float(
                np.sqrt(ratio(np.sum((counterfactual[channel] - truth) ** 2), np.sum(truth**2)))
            ),
            **{key: float(value[channel]) for key, value in channel_bands.items()},
        }
        row["snr_db"] = snr(row["signal_energy"], row["error_energy"])
        row["nrmse"] = np.sqrt(ratio(row["error_energy"], row["signal_energy"]))
        for axis, label in enumerate(("heog", "veog")):
            for branch, values in (
                ("raw", raw[channel]),
                ("prediction", output),
                ("target", truth),
            ):
                correlation = pearson(values, eyes[axis])
                row[label + "_" + branch + "_cc"] = correlation
                row[label + "_" + branch + "_abs_cc"] = abs(correlation)
        channels.append(row)
    for label in ("heog", "veog"):
        for branch in ("raw", "prediction", "target"):
            for metric in ("cc", "abs_cc"):
                key = label + "_" + branch + "_" + metric
                result[key] = float(np.mean([row[key] for row in channels]))
    return result, channels


def evaluate(
    prediction,
    counterfactual,
    target,
    raw,
    eyes,
    keys,
    *,
    failed_records=0,
    dirty_gates=None,
    clean_gates=None,
):
    """Return summary, record/window/channel rows; no fitting or target leakage."""
    prediction, counterfactual, target, raw, eyes = [
        np.asarray(value, float) for value in (prediction, counterfactual, target, raw, eyes)
    ]
    keys = np.asarray(keys)
    if (
        target.ndim != 3
        or len(target) == 0
        or any(value.shape != target.shape for value in (prediction, counterfactual, raw))
        or eyes.shape != (len(target), 2, target.shape[-1])
        or keys.shape != (len(target), 2)
    ):
        raise ValueError("Paired waveform, EOG and key axes differ or are empty")
    if not all(
        np.isfinite(value).all() for value in (prediction, counterfactual, target, raw, eyes)
    ):
        raise ValueError("Saved evaluation waveforms must remain finite")
    window_rows, channel_rows = [], []
    for index in range(len(target)):
        row, channels = _window(
            prediction[index], counterfactual[index], target[index], raw[index], eyes[index]
        )
        key = {"record": int(keys[index, 0]), "start": int(keys[index, 1]), "window": index}
        row.update(key)
        row["dirty_gate_active"] = (
            float(dirty_gates[index])
            if dirty_gates is not None
            else float(np.any(prediction[index] != raw[index]))
        )
        row["clean_gate_active"] = (
            float(clean_gates[index])
            if clean_gates is not None
            else float(np.any(counterfactual[index] != target[index]))
        )
        window_rows.append(row)
        channel_rows.extend({**key, **channel} for channel in channels)
    record_rows = []
    averaged = [
        key
        for key in window_rows[0]
        if key not in ("record", "start", "window", "signal_energy", "error_energy", "snr_db")
    ]
    for record in sorted(set(keys[:, 0])):
        rows = [row for row in window_rows if row["record"] == record]
        row = {
            "record": int(record),
            "windows": len(rows),
            **{key: float(np.mean([item[key] for item in rows])) for key in averaged},
        }
        row.update(
            signal_energy=sum(item["signal_energy"] for item in rows),
            error_energy=sum(item["error_energy"] for item in rows),
            mean_window_snr_db=float(np.mean([item["snr_db"] for item in rows])),
        )
        row["snr_db"] = snr(row["signal_energy"], row["error_energy"])
        record_rows.append(row)
    signal = sum(row["signal_energy"] for row in record_rows)
    error = sum(row["error_energy"] for row in record_rows)
    summary = {
        "pooled_snr_db": snr(signal, error),
        "snr_db": float(np.mean([row["mean_window_snr_db"] for row in record_rows])),
        "worst_window_snr_db": float(min(row["snr_db"] for row in window_rows)),
        "worst_record_snr_db": float(min(row["snr_db"] for row in record_rows)),
        "nrmse": float(np.sqrt(ratio(error, signal))),
        "target_cc": float(np.mean([row["target_cc"] for row in record_rows])),
        "mean_band_error_db": float(np.mean([row["band_error_db"] for row in record_rows])),
        "worst_record_band_error_db": float(max(row["band_error_db"] for row in record_rows)),
        "mean_covariance_error": float(np.mean([row["covariance_error"] for row in record_rows])),
        "worst_record_covariance_error": float(max(row["covariance_error"] for row in record_rows)),
        "records": len(record_rows),
        "windows": len(window_rows),
        "failed_records": int(failed_records),
        "clean_input_change": float(np.mean([row["clean_input_change"] for row in record_rows])),
        "dirty_gate_active_fraction": float(
            np.mean([row["dirty_gate_active"] for row in record_rows])
        ),
        "clean_gate_active_fraction": float(
            np.mean([row["clean_gate_active"] for row in record_rows])
        ),
    }
    for band in BANDS:
        summary["mean_" + band + "_error_db"] = float(
            np.mean([row[band + "_error_db"] for row in record_rows])
        )
        summary["worst_record_" + band + "_error_db"] = float(
            max(row[band + "_error_db"] for row in record_rows)
        )
    for key in record_rows[0]:
        if key.startswith(("heog_", "veog_")):
            summary[key] = float(np.mean([row[key] for row in record_rows]))
    summary["defined"] = all(np.isfinite(summary[key]) for key in REQUIRED)
    return summary, record_rows, window_rows, channel_rows


def preservation_noninferior(candidate, comparator):
    """Strict SNR benefit plus no measured distortion deterioration; no clinical claim."""
    if candidate.get("failed_records", 1) != 0 or comparator.get("failed_records", 1) != 0:
        return False
    if not all(
        isinstance(row.get(key), (float, int, np.number)) and np.isfinite(row[key])
        for row in (candidate, comparator)
        for key in REQUIRED
    ):
        return False
    tolerance = 1e-10
    if candidate["pooled_snr_db"] <= comparator["pooled_snr_db"] + tolerance:
        return False
    if candidate["worst_record_snr_db"] < comparator["worst_record_snr_db"] - tolerance:
        return False
    guarded = (
        "mean_band_error_db",
        "worst_record_band_error_db",
        "mean_covariance_error",
        "worst_record_covariance_error",
    )
    guarded += tuple(
        prefix + band + "_error_db" for band in BANDS for prefix in ("mean_", "worst_record_")
    )
    return all(candidate[key] <= comparator[key] + tolerance for key in guarded)
