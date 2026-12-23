"""Float64 waveform metrics; JSON summaries never hide undefined measurements.

All waveform inputs are channels x samples. Bands use unwindowed, demeaned
real FFT power at 200 Hz; ratios do not depend on FFT normalization.
"""

import numpy as np

BANDS = {"alpha": (8.0, 12.0), "beta": (12.0, 30.0)}


def _wave(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or min(value.shape) < 1 or value.shape[1] < 2:
        raise ValueError("Expected nonempty channels x samples with at least two samples")
    if not np.isfinite(value).all():
        raise ValueError("Waveforms must be finite")
    return value


def _pair(first, second):
    first, second = _wave(first), _wave(second)
    if first.shape != second.shape:
        raise ValueError("Waveform shapes differ")
    return first, second


def pearson_signed(first, second):
    """Signed Pearson coefficient; constant vectors have undefined correlation."""
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    if first.ndim != 1 or first.shape != second.shape or first.size < 2:
        raise ValueError("Expected matching sample vectors")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Vectors must be finite")
    first, second = first - first.mean(), second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return (
        float(np.clip(np.dot(first, second) / denominator, -1, 1))
        if denominator > 0
        else float("nan")
    )


def _ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


def _json(value):
    return float(value) if np.isfinite(value) else None


def pooled_snr_db(target, prediction):
    """Pool energies across all supplied channels; never average regional dB."""
    target, prediction = _pair(target, prediction)
    signal = float(np.sum(target**2))
    error = float(np.sum((target - prediction) ** 2))
    value = (
        10 * np.log10(signal / error)
        if signal > 0 and error > 0
        else float("inf") if signal > 0 and error == 0 else float("nan")
    )
    return {
        "signal_energy": signal,
        "error_energy": error,
        "pooled_snr_db": _json(value),
        "perfect_reconstruction": signal > 0 and error == 0,
        "undefined_count": int(not np.isfinite(value)),
    }


def correlation_summary(before, after, heog, veog, clean=None):
    """One record, explicit per-channel signed and absolute H/V correlations."""
    before, after = _pair(before, after)
    eyes = [np.asarray(eye, np.float64) for eye in (heog, veog)]
    if any(eye.shape != (before.shape[1],) for eye in eyes):
        raise ValueError("EOG must have one vector per record")
    if clean is not None:
        _, clean = _pair(before, clean)
    rows, undefined = [], 0
    for channel in range(len(before)):
        row = {"channel": channel}
        for label, eye in zip(("heog", "veog"), eyes):
            for branch, wave in (("before", before), ("after", after)):
                cc = pearson_signed(wave[channel], eye)
                row[f"{label}_{branch}_signed"] = _json(cc)
                row[f"{label}_{branch}_absolute"] = _json(abs(cc))
                undefined += int(not np.isfinite(cc))
        for branch, wave in (("before", before), ("after", after)):
            cc = (
                pearson_signed(wave[channel], clean[channel]) if clean is not None else float("nan")
            )
            row[f"clean_{branch}_cc"] = _json(cc)
            undefined += int(not np.isfinite(cc))
        rows.append(row)
    return {"channels": rows, "undefined_count": undefined, "clean_available": clean is not None}


def preservation_metrics(clean, clean_output, contaminated=None, contaminated_output=None):
    """Clean-input identity distortions and optional paired-target CC deterioration."""
    clean, output = _pair(clean, clean_output)
    covariance = np.atleast_2d(np.cov(clean))
    output_covariance = np.atleast_2d(np.cov(output))
    result = {
        "waveform_relative_rms": np.sqrt(_ratio(np.sum((output - clean) ** 2), np.sum(clean**2))),
        "covariance_norm_change": _ratio(
            np.linalg.norm(output_covariance - covariance), np.linalg.norm(covariance)
        ),
    }
    cc_errors = [1 - pearson_signed(a, b) for a, b in zip(output, clean)]
    channel_details = [
        {
            "channel": c,
            "waveform_relative_rms": _json(
                np.sqrt(_ratio(np.sum((output[c] - clean[c]) ** 2), np.sum(clean[c] ** 2)))
            ),
            "clean_cc_error": _json(cc_errors[c]),
        }
        for c in range(len(clean))
    ]
    result["clean_cc_error"] = max(cc_errors) if np.isfinite(cc_errors).all() else float("nan")
    frequencies = np.fft.rfftfreq(clean.shape[1], 1 / 200.0)
    powers = [
        np.abs(np.fft.rfft(w - w.mean(axis=1, keepdims=True), axis=1)) ** 2 for w in (clean, output)
    ]
    for band, (low, high) in BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)
        original, changed = [power[:, mask].sum(axis=1) for power in powers]
        with np.errstate(divide="ignore", invalid="ignore"):
            errors = np.abs(10 * np.log10(changed / original))
        result[f"worst_channel_{band}_error_db"] = (
            float(np.max(errors)) if mask.any() and np.isfinite(errors).all() else float("nan")
        )
        for channel, error in zip(channel_details, errors):
            channel[f"{band}_error_db"] = _json(error)
    deterioration = float("nan")
    if (contaminated is None) != (contaminated_output is None):
        raise ValueError("Both contaminated input and output are required")
    if contaminated is not None:
        _, before = _pair(clean, contaminated)
        _, after = _pair(clean, contaminated_output)
        changes = [
            pearson_signed(a, c) - pearson_signed(b, c) for a, b, c in zip(before, after, clean)
        ]
        deterioration = max(0.0, max(changes)) if np.isfinite(changes).all() else float("nan")
        for channel, change in zip(channel_details, changes):
            channel["cc_deterioration"] = _json(max(0.0, change)) if np.isfinite(change) else None
    result["cc_deterioration"] = deterioration
    return {
        **{key: _json(value) for key, value in result.items()},
        "undefined_count": sum(not np.isfinite(v) for v in result.values()),
        "channels": channel_details,
    }


def probe_response_metrics(baseline_output, perturbed_output, probe):
    """Measure incremental response; gain is its projection onto known probe P."""
    baseline, perturbed = _pair(baseline_output, perturbed_output)
    _, probe = _pair(baseline, probe)
    response = perturbed - baseline
    energy = np.sum(probe**2)
    values = {
        "probe_nrmse": np.sqrt(_ratio(np.sum((response - probe) ** 2), energy)),
        "probe_gain": _ratio(np.sum(response * probe), energy),
    }
    channels = []
    for index, (actual, known) in enumerate(zip(response, probe)):
        power = np.sum(known**2)
        channels.append(
            dict(
                channel=index,
                probe_nrmse=_json(np.sqrt(_ratio(np.sum((actual - known) ** 2), power))),
                probe_gain=_json(_ratio(np.sum(actual * known), power)),
                probe_present=bool(power > 0),
            )
        )
    return {
        **{key: _json(value) for key, value in values.items()},
        "undefined_count": sum(not np.isfinite(v) for v in values.values()),
        "channels": channels,
    }


def qualification_gates(preservation, probe):
    """Missing, null, nonfinite, or invalid measurements explicitly fail gates."""
    limits = {
        "waveform_relative_rms": 0.01,
        "covariance_norm_change": 0.02,
        "worst_channel_alpha_error_db": 0.5,
        "worst_channel_beta_error_db": 0.5,
        "clean_cc_error": 0.005,
        "cc_deterioration": 0.005,
        "probe_nrmse": 0.10,
    }
    values = {**preservation, **probe}

    def valid(value):
        return (
            isinstance(value, (int, float, np.number))
            and not isinstance(value, bool)
            and np.isfinite(value)
        )

    gates = {
        key: bool(valid(values.get(key)) and 0 <= values[key] <= limit)
        for key, limit in limits.items()
    }
    gain = values.get("probe_gain")
    gates["probe_gain"] = bool(valid(gain) and 0.95 <= gain <= 1.05)
    return {
        "qualified": all(gates.values()),
        "gates": gates,
        "invalid_gates": [key for key in gates if not valid(values.get(key))],
    }
