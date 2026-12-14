"""Train-supervised linear spectral control with EEG-only inference.

This is a bandwise spatial artifact predictor, not VMD or ASR. Paired TRAIN
targets define the artifact raw-target and an optional clean-preservation
penalty. Real matrices share no fitted phase or intercept. Inputs must use the
same channel order and amplitude units; inference length can vary.
"""

import time

import numpy as np


BANDS_HZ = ((0.5, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 40.0))


def _array(values, ndim, name):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real EEG")
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric EEG") from error
    if (
        values.ndim != ndim
        or any(size < 1 for size in values.shape)
        or values.shape[-1] < 2
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{name} must be finite nonempty real EEG with at least two samples")
    return values


def _scalar(value, name, minimum, strict=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid {name}") from error
    if not np.isfinite(value) or (value <= minimum if strict else value < minimum):
        raise ValueError(f"Invalid {name}")
    return value


def _masks(samples, fs):
    frequency = np.fft.rfftfreq(samples, 1 / fs)
    return [
        (frequency >= low)
        & ((frequency <= high) if index == len(BANDS_HZ) - 1 else (frequency < high))
        for index, (low, high) in enumerate(BANDS_HZ)
    ]


def fit(raw_windows, target_windows, fs=200, penalty=0.001, preservation_weight=0):
    """Return JSON-safe matrices fitted only on paired TRAIN W x C x T EEG.

    Minimize sum ||A-BX||² + preservation_weight ||BS||² per band,
    with A=X-S, plus trace-scaled ridge. Covariances accumulate one window
    at a time; no W x C x F feature stack or per-frequency matrix is stored.
    """
    started = time.perf_counter()
    raw = _array(raw_windows, 3, "raw_windows")
    target = _array(target_windows, 3, "target_windows")
    if raw.shape != target.shape:
        raise ValueError("Paired TRAIN windows must have identical W x C x T shape and units")
    fs = _scalar(fs, "fs (must cover the 40 Hz band)", 80)
    penalty = _scalar(penalty, "penalty", 0, strict=True)
    preservation_weight = _scalar(preservation_weight, "preservation_weight", 0)
    windows, channels, samples = raw.shape
    masks = _masks(samples, fs)
    raw_cov = np.zeros((len(BANDS_HZ), channels, channels))
    clean_cov = np.zeros_like(raw_cov)
    cross_cov = np.zeros_like(raw_cov)
    raw_spectral_energy = 0.0
    # Common scaling cancels from the normal equations and avoids squaring
    # extreme amplitude units. It is not a learned normalization at inference.
    amplitude_scale = max(float(np.max(np.abs(raw))), float(np.max(np.abs(target))))
    if amplitude_scale > 0:
        for raw_window, clean_window in zip(raw, target):
            x_spectrum = np.fft.rfft(raw_window / amplitude_scale, axis=-1)
            s_spectrum = np.fft.rfft(clean_window / amplitude_scale, axis=-1)
            raw_spectral_energy += float(np.sum(np.abs(x_spectrum) ** 2))
            for band, mask in enumerate(masks):
                x = x_spectrum[:, mask]
                s = s_spectrum[:, mask]
                raw_cov[band] += (x @ x.conj().T).real
                clean_cov[band] += (s @ s.conj().T).real
                cross_cov[band] += ((x - s) @ x.conj().T).real
    matrices, diagnostics = [], []
    for band, mask in enumerate(masks):
        count = int(windows * np.count_nonzero(mask))
        covariance = raw_cov[band] / max(1, count)
        clean = clean_cov[band] / max(1, count)
        cross = cross_cov[band] / max(1, count)
        ridge = float(penalty * np.trace(covariance) / channels)
        if not np.isfinite(ridge):
            raise ValueError("Ridge magnitude exceeds floating-point range")
        energy_floor = (64 * np.finfo(float).eps) ** 2 * raw_spectral_energy
        supported = bool(np.trace(raw_cov[band]) > energy_floor and ridge > 0)
        if not supported:
            # A band at floating-point noise relative to the training signal
            # cannot support a meaningful fitted gain, even with scaled ridge.
            matrix = np.zeros((channels, channels))
            rank, condition = 0, None
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                denominator = covariance + preservation_weight * clean + ridge * np.eye(channels)
            if not np.isfinite(denominator).all():
                raise ValueError("Preservation penalty exceeds floating-point range")
            matrix = np.linalg.solve(denominator, cross.T).T
            if not np.isfinite(matrix).all():
                raise RuntimeError("Nonfinite spectral predictor")
            rank = int(np.linalg.matrix_rank(covariance))
            condition_value = float(np.linalg.cond(denominator))
            condition = condition_value if np.isfinite(condition_value) else None
        matrices.append(matrix.tolist())
        diagnostics.append(
            dict(
                band_hz=list(BANDS_HZ[band]),
                frequency_bins=int(mask.sum()),
                complex_feature_count=count,
                raw_covariance_rank=rank,
                ridge=ridge,
                regularized_condition=condition,
                zero_raw_energy=bool(ridge == 0),
                supported=supported,
                raw_spectral_energy=float(np.trace(raw_cov[band])),
                minimum_supported_energy=float(energy_floor),
            )
        )
    return dict(
        version=1,
        family="supervised_linear_spectral_artifact_predictor",
        runtime_inputs=["EEG"],
        training_inputs=["paired TRAIN raw EEG", "paired TRAIN target EEG"],
        fs=fs,
        channels=channels,
        training_windows=windows,
        training_samples_per_window=samples,
        training_samples=windows * samples,
        bands_hz=[list(band) for band in BANDS_HZ],
        band_edges="left_closed_right_open_except_final_upper_edge_included",
        matrices=matrices,
        penalty=penalty,
        preservation_weight=preservation_weight,
        ridge_scale="trace_raw_covariance_divided_by_channels",
        support_floor="band_energy > (64*float64_epsilon)^2 * total_raw_rfft_energy",
        covariance_amplitude_scale=amplitude_scale,
        no_intercept=True,
        band_diagnostics=diagnostics,
        fit_runtime_s=float(time.perf_counter() - started),
    )


def transform(eeg, model):
    """Subtract frozen bandwise artifact predictions from C x T real EEG.

    Physical frequency masks adapt to T. DC and bins outside .5–40 Hz are
    unchanged in the spectrum; time-domain roundoff remains possible.
    """
    started = time.perf_counter()
    values = _array(eeg, 2, "eeg")
    if (
        not isinstance(model, dict)
        or model.get("version") != 1
        or model.get("family") != "supervised_linear_spectral_artifact_predictor"
        or model.get("bands_hz") != [list(band) for band in BANDS_HZ]
    ):
        raise ValueError("Invalid spectral predictor model")
    if values.shape[0] != model.get("channels"):
        raise ValueError("EEG channel count/order must match the fitted model")
    fs = _scalar(model.get("fs"), "model fs", 80)
    matrices = np.asarray(model.get("matrices"), dtype=float)
    if (
        matrices.shape != (len(BANDS_HZ), values.shape[0], values.shape[0])
        or not np.isfinite(matrices).all()
    ):
        raise ValueError("Invalid spectral predictor matrices")
    amplitude_scale = float(np.max(np.abs(values)))
    spectrum = np.fft.rfft(values / amplitude_scale if amplitude_scale else values, axis=-1)
    counts = []
    for matrix, mask in zip(matrices, _masks(values.shape[-1], fs)):
        spectrum[:, mask] -= matrix @ spectrum[:, mask]
        counts.append(int(mask.sum()))
    output = np.fft.irfft(spectrum, n=values.shape[-1], axis=-1)
    if amplitude_scale:
        with np.errstate(over="ignore", invalid="ignore"):
            output *= amplitude_scale
    if not np.isfinite(output).all():
        raise RuntimeError("Nonfinite spectral predictor output")
    return output, dict(
        family=model["family"],
        status="ok",
        runtime_inputs=["EEG"],
        training_supervised=True,
        channels=values.shape[0],
        samples=values.shape[1],
        fs=fs,
        band_frequency_bins=counts,
        dc_preserved=True,
        outside_band_bins_preserved=True,
        runtime_s=float(time.perf_counter() - started),
    )
