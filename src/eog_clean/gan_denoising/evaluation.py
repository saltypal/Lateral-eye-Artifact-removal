"""Exact evaluation metrics for the frontal GAN study (never training losses).

Reports the four exact complexity measures of the project's fixed protocol --
Higuchi fractal dimension, Welch spectral entropy, permutation entropy and
sample entropy -- plus validity, paired reconstruction and preservation
measurements.  Conventions intentionally match ``tools/analyze_complexity.py``
so new results stay interpretable:

* HFD: kmax 10, standardization of the window first, exact ``k^2`` curve
  lengths, least-squares slope of ``log L(k)`` against ``log(1/k)``.
* Spectral entropy: Welch segment 256, overlap 128, periodic Hann, per-segment
  demeaning, 0.5-40 Hz inclusive, entropy normalized by ``log2`` of the bin
  count (identical to a natural-log ratio).
* Permutation entropy: order 3, delay 1, normalized by ``log2(order!)``,
  stable tie-breaking in the within-window ranking.
* Sample entropy: order 2, radius 0.2 after standardization, common template
  starts at both embedding dimensions, Chebyshev distance, self-matches
  excluded.

Permutation and sample entropy are evaluation-only: inputs are detached when
callers pass autograd tensors, and no differentiable substitute is offered
here (that would change the estimators and need separate validation).

No function fabricates a clean reference.  ``paired_reconstruction`` and
``preservation`` require an explicit paired target / clean argument and raise
when it is absent; native recordings without paired truth (e.g. OSF windows)
get only ``native_complexity_change``, whose output is labelled a descriptive
change, not an error against a nonexistent clean reference.

Undefined measurements are returned as ``None`` (JSON-safe with
``allow_nan=False``): constant windows, nonfinite samples, empty availability
masks, zero-energy denominators and undefined correlations stay undefined and
visible instead of being imputed.  All reported quantities are invariant to
uniform unit rescaling (e.g. microvolts to volts).  Shape mistakes raise
``ValueError``; only *measurements* become undefined.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch
from scipy.spatial import cKDTree
import torch

__all__ = [
    "BANDS_HZ",
    "FRONTAL_CHANNELS",
    "WINDOW_SAMPLES",
    "complexity_features",
    "higuchi_fd",
    "native_complexity_change",
    "paired_reconstruction",
    "permutation_entropy",
    "preservation",
    "probe_response",
    "sample_entropy",
    "signal_validity",
    "spectral_entropy",
]

FRONTAL_CHANNELS = 7
WINDOW_SAMPLES = 1024
WELCH_SEGMENT = 256
WELCH_OVERLAP = 128
HIGUCHI_KMAX = 10
PERMUTATION_ORDER = 3
PERMUTATION_DELAY = 1
SAMPLE_ENTROPY_ORDER = 2
SAMPLE_ENTROPY_RADIUS = 0.2
BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 40.0))
CONSTANT_SD_LIMIT = 1e-12


def _band_label(low: float, high: float) -> str:
    return f"{low:g}-{high:g}"


BAND_LABELS = tuple(_band_label(low, high) for low, high in BANDS_HZ)


def _number(value) -> float | None:
    """JSON-safe scalar: finite floats pass through, everything else is None."""
    number = float(value)
    return number if math.isfinite(number) else None


def _array(value, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}") from error


def _window(value, name: str, min_samples: int) -> np.ndarray | None:
    """One-dimensional float64 window; None when it cannot be measured."""
    array = _array(value, name)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.size == 0 or array.size < min_samples or not np.isfinite(array).all():
        return None
    return array


def _standardized(array: np.ndarray) -> np.ndarray | None:
    deviation = float(np.std(array))
    if deviation < CONSTANT_SD_LIMIT:
        return None
    return (array - array.mean()) / deviation


def signal_validity(value) -> dict:
    """Explicit per-window validity; constants and nonfinite input stay visible."""
    array = _array(value, "value")
    if array.ndim != 1:
        raise ValueError(f"value must be one-dimensional, got shape {array.shape}")
    finite = bool(array.size > 0 and np.isfinite(array).all())
    deviation = float(np.std(array)) if finite else None
    nonconstant = bool(finite and deviation is not None and deviation >= CONSTANT_SD_LIMIT)
    if array.size == 0:
        reason = "empty"
    elif not finite:
        reason = "nonfinite"
    elif not nonconstant:
        reason = "constant"
    elif array.size < WELCH_SEGMENT:
        reason = "shorter_than_welch_segment"
    else:
        reason = "ok"
    return {
        "samples": int(array.size),
        "finite": finite,
        "nonconstant": nonconstant,
        "standard_deviation": _number(deviation) if finite else None,
        "canonical_window": bool(array.size == WINDOW_SAMPLES),
        "meets_complexity_protocol": reason == "ok",
        "reason": reason,
    }


def higuchi_fd(value, kmax: int = HIGUCHI_KMAX) -> float | None:
    """Exact Higuchi fractal dimension of one window (evaluation only).

    Matches ``tools/analyze_complexity.py``: standardize first (constant or
    nonfinite windows are undefined), plain absolute differences with the
    ``k^2`` length convention, least-squares slope of ``log L(k)`` against
    ``log(1/k)``.  Windows too short for ``kmax`` or with a vanishing curve
    length for some ``k`` are undefined rather than imputed.
    """
    if kmax < 2:
        raise ValueError(f"kmax must be at least 2, got {kmax}")
    array = _window(value, "value", 2 * kmax)
    if array is None:
        return None
    standardized = _standardized(array)
    if standardized is None:
        return None
    lengths = []
    for k in range(1, kmax + 1):
        curves = []
        for offset in range(k):
            sequence = standardized[offset::k]
            count = sequence.size - 1
            if count < 1:
                return None
            curves.append(
                float(np.abs(np.diff(sequence)).sum())
                * (standardized.size - 1)
                / (count * k * k)
            )
        length = float(np.mean(curves))
        if length <= 0:
            return None
        lengths.append(length)
    axis = np.log(1.0 / np.arange(1, kmax + 1, dtype=np.float64))
    axis = axis - axis.mean()
    target = np.log(np.asarray(lengths, dtype=np.float64))
    return _number(np.sum((target - target.mean()) * axis) / np.sum(axis * axis))


def spectral_entropy(value, fs: float = 200) -> float | None:
    """Exact normalized Welch spectral entropy of one window (evaluation only)."""
    if not isinstance(fs, (int, float)) or isinstance(fs, bool) or not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be a positive finite number, got {fs!r}")
    array = _window(value, "value", WELCH_SEGMENT)
    if array is None:
        return None
    if _standardized(array) is None:
        return None
    frequency, power = welch(
        array, fs=fs, nperseg=WELCH_SEGMENT, noverlap=WELCH_OVERLAP, detrend="constant"
    )
    keep = (frequency >= 0.5) & (frequency <= 40.0)
    if int(keep.sum()) < 2:
        return None
    band = power[keep]
    total = float(band.sum())
    if not math.isfinite(total) or total <= 0:
        return None
    band = band / total
    positive = band[band > 0]
    return _number(-np.sum(positive * np.log2(positive)) / np.log2(band.size))


def permutation_entropy(
    value, order: int = PERMUTATION_ORDER, delay: int = PERMUTATION_DELAY
) -> float | None:
    """Exact normalized permutation entropy (evaluation only, stable ties)."""
    if order < 2:
        raise ValueError(f"order must be at least 2, got {order}")
    if delay < 1:
        raise ValueError(f"delay must be at least 1, got {delay}")
    array = _window(value, "value", (order - 1) * delay + 2)
    if array is None:
        return None
    if _standardized(array) is None:
        return None
    span = (order - 1) * delay + 1
    # Columns 0, delay, ..., (order-1)*delay of every length-`span` window.
    patterns = sliding_window_view(array, span)[..., ::delay]
    if patterns.shape[0] < 2:
        return None
    ranks = np.argsort(patterns, axis=1, kind="stable")
    codes = ranks @ (3 ** np.arange(order))
    _, counts = np.unique(codes, return_counts=True)
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log2(probabilities)) / np.log2(math.factorial(order))
    return _number(entropy)


def sample_entropy(
    value,
    order: int = SAMPLE_ENTROPY_ORDER,
    radius: float = SAMPLE_ENTROPY_RADIUS,
) -> float | None:
    """Exact sample entropy (evaluation only).

    Common template starts at both embedding dimensions, Chebyshev distance,
    self-matches excluded; matches ``tools/analyze_complexity.py`` exactly,
    including its ``-log(A/B)`` sign convention.
    """
    if order < 1:
        raise ValueError(f"order must be at least 1, got {order}")
    if not isinstance(radius, (int, float)) or isinstance(radius, bool) or radius < 0:
        raise ValueError(f"radius must be a nonnegative number, got {radius!r}")
    array = _window(value, "value", order + 2)
    if array is None:
        return None
    standardized = _standardized(array)
    if standardized is None:
        return None
    wide = sliding_window_view(standardized, order + 1)  # N - order templates
    if wide.shape[0] < 2:
        return None
    tall_tree = cKDTree(wide)
    flat_tree = cKDTree(wide[..., :order])
    tall_matches = int(tall_tree.count_neighbors(tall_tree, radius, p=np.inf)) - wide.shape[0]
    flat_matches = int(flat_tree.count_neighbors(flat_tree, radius, p=np.inf)) - wide.shape[0]
    if tall_matches <= 0 or flat_matches <= 0:
        return None
    return _number(-math.log(tall_matches / flat_matches))


def complexity_features(value, fs: float = 200) -> dict:
    """All four exact complexity measures plus explicit validity for one window."""
    validity = signal_validity(value)
    if validity["reason"] in ("empty", "nonfinite", "constant", "shorter_than_welch_segment"):
        hfd = spectral = permutation = sample = None
    else:
        hfd = higuchi_fd(value)
        spectral = spectral_entropy(value, fs=fs)
        permutation = permutation_entropy(value)
        sample = sample_entropy(value)
    values = {
        "hfd": hfd,
        "spectral_entropy": spectral,
        "permutation_entropy": permutation,
        "sample_entropy": sample,
    }
    defined = sum(item is not None for item in values.values())
    return {
        **values,
        **validity,
        "sample_rate": float(fs),
        "defined_count": int(defined),
        "undefined_count": int(4 - defined),
    }


def _resolve_mask(mask, channels: int) -> np.ndarray:
    if mask is None:
        return np.ones(channels, dtype=bool)
    array = np.asarray(mask)
    if array.ndim != 1 or array.shape[0] != channels:
        raise ValueError(
            f"channel_mask must have shape ({channels},), got {array.shape}"
        )
    return array != 0


def _pair_2d(first, second, first_name: str, second_name: str) -> tuple[np.ndarray, np.ndarray]:
    first_array = _array(first, first_name)
    second_array = _array(second, second_name)
    if first_array.ndim != 2 or second_array.ndim != 2:
        raise ValueError(
            f"{first_name} and {second_name} must be channels x samples, got "
            f"{first_array.shape} and {second_array.shape}"
        )
    if first_array.shape != second_array.shape:
        raise ValueError(
            f"{first_name} and {second_name} shapes differ: "
            f"{first_array.shape} vs {second_array.shape}"
        )
    return first_array, second_array


def _broadcast_probe(baseline: np.ndarray, probe) -> np.ndarray:
    """Channels x samples probe; a 1-D waveform is shared by every channel."""
    array = _array(probe, "probe")
    if array.ndim == 1:
        if array.shape[0] != baseline.shape[1]:
            raise ValueError(
                f"probe has {array.shape[0]} samples, expected {baseline.shape[1]}"
            )
        return np.broadcast_to(array, baseline.shape)
    if array.ndim != 2:
        raise ValueError(
            f"probe must be channels x samples or one-dimensional, got {array.shape}"
        )
    return array


def _empty_result(fields: list[str], counts: dict) -> dict:
    result = {name: None for name in fields}
    result.update(counts)
    result["undefined_count"] = len(fields)
    return result


def paired_reconstruction(
    target,
    prediction,
    channel_mask=None,
    fs: float = 200,
) -> dict:
    """Paired-target reconstruction metrics; never invents the target.

    ``target`` is required and must be the aligned paired reference.  For
    native data without paired truth use :func:`native_complexity_change`.
    Absent (masked) and nonfinite channels are excluded and counted; an empty
    valid set returns all ``None`` metrics instead of raising.
    """
    if target is None:
        raise ValueError(
            "paired_reconstruction requires an explicit paired target; native OSF "
            "windows have no clean truth - use native_complexity_change instead"
        )
    target, prediction = _pair_2d(target, prediction, "target", "prediction")
    channels, samples = target.shape
    mask = _resolve_mask(channel_mask, channels)
    finite = np.isfinite(target).all(axis=1) & np.isfinite(prediction).all(axis=1)
    present = mask & finite
    counts = {
        "valid_channels": int(present.sum()),
        "absent_channels": int((~mask).sum()),
        "nonfinite_channels": int((mask & ~finite).sum()),
        "constant_target_channels": 0,
    }
    fields = [
        "pooled_snr_db",
        "rrmse",
        "signed_correlation_mean",
        "covariance_error",
        *[f"band_waveform_error_{label}" for label in BAND_LABELS],
    ]
    if not present.any():
        return _empty_result(fields, counts)

    truth = target[present]
    estimate = prediction[present]
    counts["constant_target_channels"] = int(
        (np.std(truth, axis=1) < CONSTANT_SD_LIMIT).sum()
    )
    signal_energy = float(np.sum(truth**2))
    error_energy = float(np.sum((truth - estimate) ** 2))
    perfect = bool(signal_energy > 0 and error_energy == 0)
    snr = (
        10 * np.log10(signal_energy / error_energy)
        if signal_energy > 0 and error_energy > 0
        else None
    )
    rrmse = math.sqrt(error_energy / signal_energy) if signal_energy > 0 else None

    correlations = []
    for true_channel, estimated_channel in zip(truth, estimate):
        a = true_channel - true_channel.mean()
        b = estimated_channel - estimated_channel.mean()
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        correlations.append(
            float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator > 0 else None
        )
    defined_correlations = [value for value in correlations if value is not None]
    correlation_mean = (
        float(np.mean(defined_correlations)) if defined_correlations else None
    )

    covariance = None
    if truth.shape[0] >= 2:
        true_covariance = np.cov(truth)
        norm = float(np.linalg.norm(true_covariance))
        if norm > 0:
            covariance = float(
                np.linalg.norm(np.cov(estimate) - true_covariance) / norm
            )

    frequency = np.fft.rfftfreq(samples, 1.0 / fs)
    error_fft = np.fft.rfft(truth - estimate, axis=-1)
    target_fft = np.fft.rfft(truth, axis=-1)
    band_errors: dict[str, float | None] = {}
    for (low, high), label in zip(BANDS_HZ, BAND_LABELS):
        keep = (frequency >= low) & (frequency < high)
        band_error = np.fft.irfft(error_fft * keep, n=samples, axis=-1)
        band_target = np.fft.irfft(target_fft * keep, n=samples, axis=-1)
        denominator = float(np.sum(band_target**2))
        band_errors[label] = (
            math.sqrt(float(np.sum(band_error**2)) / denominator)
            if denominator > 0
            else None
        )

    result = {
        "pooled_snr_db": _number(snr) if snr is not None else None,
        "perfect_reconstruction": perfect,
        "rrmse": _number(rrmse) if rrmse is not None else None,
        "signed_correlation_mean": _number(correlation_mean)
        if correlation_mean is not None
        else None,
        "channel_signed_correlation": [
            _number(value) if value is not None else None for value in correlations
        ],
        "covariance_error": _number(covariance) if covariance is not None else None,
    }
    for label in BAND_LABELS:
        result[f"band_waveform_error_{label}"] = band_errors[label]
    result.update(counts)
    result["undefined_count"] = int(
        sum(result[name] is None for name in fields)
    )
    return result


def preservation(
    clean,
    output,
    channel_mask=None,
    fs: float = 200,
) -> dict:
    """Clean-input modification metrics against an explicit clean reference.

    Reports waveform relative RMS, worst-channel relative RMS, covariance
    change, clean CC error and worst-channel band power error in dB.  Absent and
    nonfinite channels are excluded and counted; everything undefined stays
    ``None``.
    """
    if clean is None:
        raise ValueError(
            "preservation requires an explicit clean reference; it is never "
            "fabricated from the contaminated input"
        )
    clean, output = _pair_2d(clean, output, "clean", "output")
    channels, samples = clean.shape
    mask = _resolve_mask(channel_mask, channels)
    finite = np.isfinite(clean).all(axis=1) & np.isfinite(output).all(axis=1)
    present = mask & finite
    counts = {
        "valid_channels": int(present.sum()),
        "absent_channels": int((~mask).sum()),
        "nonfinite_channels": int((mask & ~finite).sum()),
    }
    fields = [
        "waveform_relative_rms",
        "worst_channel_relative_rms",
        "covariance_norm_change",
        "clean_cc_error",
        *[f"worst_channel_band_error_db_{label}" for label in BAND_LABELS],
    ]
    if not present.any():
        result = _empty_result(fields, counts)
        result["band_error_db"] = {label: None for label in BAND_LABELS}
        result["worst_channel_alpha_error_db"] = None
        result["worst_channel_beta_error_db"] = None
        return result

    reference = clean[present]
    changed = output[present]
    clean_energy = float(np.sum(reference**2))
    waveform_rms = (
        math.sqrt(float(np.sum((changed - reference) ** 2)) / clean_energy)
        if clean_energy > 0
        else None
    )
    channel_rms = []
    for true_channel, output_channel in zip(reference, changed):
        energy = float(np.sum(true_channel**2))
        channel_rms.append(
            math.sqrt(float(np.sum((output_channel - true_channel) ** 2)) / energy)
            if energy > 0
            else None
        )
    defined_rms = [value for value in channel_rms if value is not None]
    worst_rms = max(defined_rms) if len(defined_rms) == len(channel_rms) else None

    covariance_change = None
    if reference.shape[0] >= 2:
        clean_covariance = np.cov(reference)
        norm = float(np.linalg.norm(clean_covariance))
        if norm > 0:
            covariance_change = float(
                np.linalg.norm(np.cov(changed) - clean_covariance) / norm
            )

    cc_errors = []
    for true_channel, output_channel in zip(reference, changed):
        a = true_channel - true_channel.mean()
        b = output_channel - output_channel.mean()
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        cc_errors.append(
            1 - float(np.clip(np.dot(a, b) / denominator, -1, 1))
            if denominator > 0
            else None
        )
    defined_cc = [value for value in cc_errors if value is not None]
    clean_cc_error = max(defined_cc) if len(defined_cc) == len(cc_errors) else None

    frequency = np.fft.rfftfreq(samples, 1.0 / fs)
    clean_fft = np.fft.rfft(reference, axis=-1)
    output_fft = np.fft.rfft(changed, axis=-1)
    band_error_db: dict[str, float | None] = {}
    for (low, high), label in zip(BANDS_HZ, BAND_LABELS):
        keep = (frequency >= low) & (frequency < high)
        clean_power = np.sum(np.abs(clean_fft[..., keep]) ** 2, axis=-1)
        output_power = np.sum(np.abs(output_fft[..., keep]) ** 2, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.abs(10 * np.log10(output_power / clean_power))
        usable = [
            _number(value)
            for power, value in zip(clean_power, values)
            if power > 0 and np.isfinite(value)
        ]
        band_error_db[label] = max(usable) if len(usable) == reference.shape[0] else None

    result = {
        "waveform_relative_rms": _number(waveform_rms)
        if waveform_rms is not None
        else None,
        "worst_channel_relative_rms": _number(worst_rms) if worst_rms is not None else None,
        "covariance_norm_change": _number(covariance_change)
        if covariance_change is not None
        else None,
        "clean_cc_error": _number(clean_cc_error) if clean_cc_error is not None else None,
        "channel_relative_rms": [
            _number(value) if value is not None else None for value in channel_rms
        ],
        "channel_clean_cc_error": [
            _number(value) if value is not None else None for value in cc_errors
        ],
        "band_error_db": band_error_db,
    }
    for label in BAND_LABELS:
        result[f"worst_channel_band_error_db_{label}"] = band_error_db[label]
    # Gate-compatible aliases for the two bands used by the engineering gates.
    result["worst_channel_alpha_error_db"] = band_error_db.get("8-12")
    result["worst_channel_beta_error_db"] = band_error_db.get("12-30")
    result.update(counts)
    result["undefined_count"] = int(sum(result[name] is None for name in fields))
    return result


def probe_response(
    baseline_output,
    perturbed_output,
    probe,
    channel_mask=None,
) -> dict:
    """Differential probe response: NRMSE and gain against the known probe.

    ``baseline_output`` is G(X), ``perturbed_output`` is G(X+P) and ``probe``
    is the known added waveform P, either channels x samples or a single
    one-dimensional waveform shared by every channel.  Channels without
    probe energy have undefined gain and are counted, not imputed.
    """
    baseline, perturbed = _pair_2d(
        baseline_output, perturbed_output, "baseline_output", "perturbed_output"
    )
    probe_array = _broadcast_probe(baseline, probe)
    if probe_array.shape != baseline.shape:
        raise ValueError(
            f"probe shape {probe_array.shape} does not match "
            f"baseline_output {baseline.shape}"
        )
    channels = baseline.shape[0]
    mask = _resolve_mask(channel_mask, channels)
    finite = (
        np.isfinite(baseline).all(axis=1)
        & np.isfinite(perturbed).all(axis=1)
        & np.isfinite(probe_array).all(axis=1)
    )
    present = mask & finite
    counts = {
        "valid_channels": int(present.sum()),
        "absent_channels": int((~mask).sum()),
        "nonfinite_channels": int((mask & ~finite).sum()),
    }
    fields = ["probe_nrmse", "probe_gain"]
    if not present.any():
        result = _empty_result(fields, counts)
        result["channel_probe_nrmse"] = []
        result["channel_probe_gain"] = []
        return result

    response = perturbed[present] - baseline[present]
    known = probe_array[present]
    probe_energy = float(np.sum(known**2))
    nrmse = (
        math.sqrt(float(np.sum((response - known) ** 2)) / probe_energy)
        if probe_energy > 0
        else None
    )
    gain = (
        float(np.sum(response * known)) / probe_energy if probe_energy > 0 else None
    )
    channel_nrmse, channel_gain = [], []
    for actual, added in zip(response, known):
        energy = float(np.sum(added**2))
        if energy > 0:
            channel_nrmse.append(math.sqrt(float(np.sum((actual - added) ** 2)) / energy))
            channel_gain.append(float(np.sum(actual * added)) / energy)
        else:
            channel_nrmse.append(None)
            channel_gain.append(None)
    result = {
        "probe_nrmse": _number(nrmse) if nrmse is not None else None,
        "probe_gain": _number(gain) if gain is not None else None,
        "channel_probe_nrmse": [
            _number(value) if value is not None else None for value in channel_nrmse
        ],
        "channel_probe_gain": [
            _number(value) if value is not None else None for value in channel_gain
        ],
    }
    result.update(counts)
    result["undefined_count"] = int(sum(result[name] is None for name in fields))
    return result


def native_complexity_change(raw, output, fs: float = 200) -> dict:
    """Descriptive complexity change for data without paired clean truth.

    Native windows (e.g. OSF) have no clean reference, so these differences are
    descriptions of modification, never errors against a fabricated truth.
    """
    raw_features = complexity_features(raw, fs=fs)
    output_features = complexity_features(output, fs=fs)
    change = {}
    for name in ("hfd", "spectral_entropy", "permutation_entropy", "sample_entropy"):
        before, after = raw_features[name], output_features[name]
        change[name] = _number(after - before) if before is not None and after is not None else None
    return {
        "raw": raw_features,
        "output": output_features,
        "change": change,
        "defined_change_count": int(sum(value is not None for value in change.values())),
        "scope": "descriptive_change_not_error_against_clean_truth",
    }
