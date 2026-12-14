"""EEG-only frontal controls with prefix-calibrated coefficient winsorization.

Low center frequency and optional Pearson kurtosis are artifact *heuristics*,
not identification of ocular sources. Slow neural activity can also be clipped.
The offline solvers and wavelets inspect the complete supplied window.
"""

import time

import numpy as np
import pywt
from scipy.ndimage import binary_dilation, distance_transform_edt

from .nonreg_frontal import (
    _decompose,
    _matrix,
    _wavelet_correction,
    rolling_mvmd_decompose,
)


DEFAULT_RECIPE = dict(
    family="wavelet",
    strength=0.5,
    wavelet="sym4",
    wavelet_levels=5,
    quiet_quantile=0.99,
    threshold_multiplier=1.5,
    max_wavelet_hz=8.0,
    max_mode_hz=15.0,
    min_mode_kurtosis=None,
    modes=3,
    alpha=2000.0,
    tolerance=1e-6,
    max_iterations=200,
    minimum_quiet_seconds=1.0,
    event_gating=True,
    amplitude_z=6.0,
    dilation_s=0.2,
    taper_s=0.1,
)


def _configuration(recipe, fs):
    cfg = DEFAULT_RECIPE.copy()
    try:
        override = dict(family=recipe) if isinstance(recipe, str) else dict(recipe)
        if set(override) - set(cfg):
            raise ValueError("Unknown EEG-only recipe key")
        cfg.update(override)
        numeric = [
            cfg[key]
            for key in cfg
            if key not in {"family", "wavelet", "event_gating", "min_mode_kurtosis"}
        ]
        valid = (
            np.isfinite(fs)
            and fs > 0
            and np.isfinite(numeric).all()
            and cfg["family"] in {"identity", "wavelet", "vmd_wavelet", "mvmd_wavelet"}
            and isinstance(cfg["event_gating"], bool)
            and 0 <= cfg["strength"] <= 1
            and 0 < cfg["quiet_quantile"] < 1
            and cfg["threshold_multiplier"] > 0
            and 0 < cfg["max_wavelet_hz"] <= fs / 2
            and 0 <= cfg["max_mode_hz"] <= fs / 2
            and cfg["minimum_quiet_seconds"] >= 1
            and cfg["amplitude_z"] > 0
            and cfg["dilation_s"] >= 0
            and cfg["taper_s"] >= 0
            and cfg["alpha"] > 0
            and cfg["tolerance"] > 0
        )
        for key, low, high in (
            ("modes", 2, 32),
            ("wavelet_levels", 1, 10),
            ("max_iterations", 3, 10000),
        ):
            valid = valid and low <= cfg[key] <= high and int(cfg[key]) == cfg[key]
        kurtosis = cfg["min_mode_kurtosis"]
        valid = valid and (kurtosis is None or (np.isfinite(kurtosis) and kurtosis >= 1))
        if not valid:
            raise ValueError("Invalid EEG-only recipe or sampling rate")
        pywt.Wavelet(cfg["wavelet"])
    except (TypeError, OverflowError) as error:
        raise ValueError("Invalid EEG-only recipe or sampling rate") from error
    for key in ("modes", "wavelet_levels", "max_iterations"):
        cfg[key] = int(cfg[key])
    return cfg


def _detector(prefix):
    center = np.median(prefix, axis=1)
    deviations = np.abs(prefix - center[:, None])
    scale = 1.4826 * np.median(deviations, axis=1)
    # A mostly constant prefix needs a scale even when its MAD vanishes.
    scale = np.where(scale > 0, scale, np.sqrt(np.mean(deviations**2, axis=1)))
    return center, scale


def _quiet_interval(prefix, center, scale, count):
    """Lowest mean normalized absolute EEG amplitude over a contiguous block.

    This is a relative quietness heuristic; no guarantee of artifact-free EEG
    is possible from amplitude alone. No disjoint samples are concatenated.
    """
    amplitude = np.abs(prefix - center[:, None])
    normalized = amplitude / np.where(scale > 0, scale, 1)[:, None]
    score = np.max(normalized, axis=0)
    sums = np.r_[0.0, np.cumsum(score)]
    start = int(np.argmin(sums[count:] - sums[:-count]))
    return [start, start + count]


def _solve(values, cfg, fs):
    if cfg["family"] == "mvmd_wavelet":
        modes, residual, diagnostics = rolling_mvmd_decompose(
            values,
            modes=cfg["modes"],
            alpha=cfg["alpha"],
            fs=fs,
            tolerance=cfg["tolerance"],
            max_iterations=cfg["max_iterations"],
        )
        return modes, residual, [diagnostics] * values.shape[0]
    return _decompose(values, cfg, fs)


def fit(prefix, recipe, fs=200):
    """Calibrate on channels x samples EEG alone; return a JSON-safe state.

    The chosen contiguous block is relatively quiet, not paired clean truth.
    All coefficient limits and event thresholds depend only on this prefix.
    """
    started = time.perf_counter()
    cfg = _configuration(recipe, fs)
    count = max(32, int(np.ceil(cfg["minimum_quiet_seconds"] * fs)))
    prefix = _matrix(prefix, "prefix", minimum=count)
    center, scale = _detector(prefix)
    interval = _quiet_interval(prefix, center, scale, count)
    quiet = prefix[:, interval[0] : interval[1]].copy()
    diagnostics = []
    if cfg["family"] in {"vmd_wavelet", "mvmd_wavelet"} and cfg["strength"] > 0:
        reference, _, diagnostics = _solve(quiet, cfg, fs)
    else:
        reference = quiet
    return dict(
        version=1,
        source="prefix_EEG_only",
        fs=float(fs),
        recipe=cfg,
        channels=int(prefix.shape[0]),
        fit_samples=int(prefix.shape[1]),
        detector=dict(center=center.tolist(), scale=scale.tolist()),
        quiet_prefix_interval=interval,
        quiet_selection="minimum_mean_robust_amplitude_contiguous_block",
        quiet_is_artifact_free=False,
        reference=reference.tolist(),
        prefix_decompositions=diagnostics,
        fit_runtime_s=float(time.perf_counter() - started),
    )


def event_mask(values, state):
    """Return fixed prefix EEG amplitude gate weights, shape T in [0, 1].

    Includes dilation and the configured taper. Ungated states return ones.
    Identity states retain detector calibration and can supply this gate.
    """
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or state.get("source") != "prefix_EEG_only"
    ):
        raise ValueError("Invalid EEG-only state")
    cfg = _configuration(state["recipe"], state["fs"])
    fs = state["fs"]
    values = _matrix(values, "values", channels=state["channels"], minimum=32)
    center = np.asarray(state["detector"]["center"], dtype=float)
    scale = np.asarray(state["detector"]["scale"], dtype=float)
    if (
        center.shape != (values.shape[0],)
        or scale.shape != center.shape
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale < 0)
    ):
        raise ValueError("Invalid EEG-only detector state")
    if cfg["event_gating"]:
        event = np.any(
            np.abs(values - center[:, None]) > cfg["amplitude_z"] * scale[:, None], axis=0
        )
        radius = int(round(cfg["dilation_s"] * fs))
        if radius and event.any():
            event = binary_dilation(event, iterations=radius)
        distance = distance_transform_edt(np.r_[False, event, False])[1:-1]
        width = max(1, int(round(cfg["taper_s"] * fs)))
        weight = np.sin(0.5 * np.pi * np.minimum(distance / width, 1)) ** 2
    else:
        weight = np.ones(values.shape[1])
    return weight


def transform(values, state):
    """Apply a frozen EEG-only state, preserving residual and unselected modes.

    Corrections are added to the original input rather than reconstructing it
    from modes. Samples outside the optional EEG amplitude gate bypass exactly.
    """
    started = time.perf_counter()
    weight = event_mask(values, state)
    cfg = _configuration(state["recipe"], state["fs"])
    fs = state["fs"]
    values = _matrix(values, "values", channels=state["channels"], minimum=32)
    event = weight > 0
    output = values.copy()
    diag = dict(
        family=cfg["family"],
        recipe=cfg,
        source="EEG_only",
        no_regression=True,
        mode_selection="center_frequency_and_optional_Pearson_kurtosis_heuristic",
        residual_preserved=True,
        event_samples=int(event.sum()),
        event_fraction=float(event.mean()),
        quiet_prefix_interval=state["quiet_prefix_interval"],
        fit_runtime_s=state["fit_runtime_s"],
        prefix_decompositions=state["prefix_decompositions"],
        decompositions=[],
        modes=[],
        status="ok",
    )
    if cfg["family"] != "identity" and cfg["strength"] > 0 and event.any():
        reference = np.asarray(state["reference"], dtype=float)
        expected_ndim = 2 if cfg["family"] == "wavelet" else 3
        if (
            reference.ndim != expected_ndim
            or reference.shape[0] != values.shape[0]
            or reference.shape[-1] < 32
            or not np.isfinite(reference).all()
            or (expected_ndim == 3 and reference.shape[1] != cfg["modes"])
        ):
            raise ValueError("Invalid EEG-only reference state")
        if cfg["family"] == "wavelet":
            for ch in range(values.shape[0]):
                correction, limits = _wavelet_correction(values[ch], reference[ch], cfg, fs)
                output[ch, event] += cfg["strength"] * weight[event] * correction[event]
                diag["modes"].append(dict(channel=ch, selected=True, wavelet_limits=limits))
        else:
            modes, residual, solvers = _solve(values, cfg, fs)
            diag["decompositions"] = solvers
            diag["residual_norm"] = float(np.linalg.norm(residual))
            for ch in range(values.shape[0]):
                prefix_centers = np.asarray(state["prefix_decompositions"][ch]["centers_hz"])
                for k, mode in enumerate(modes[ch]):
                    center_hz = float(solvers[ch]["centers_hz"][k])
                    deviation = mode - mode.mean()
                    variance = float(np.mean(deviation**2))
                    kurtosis = float(np.mean(deviation**4) / variance**2) if variance > 0 else None
                    selected = bool(
                        center_hz <= cfg["max_mode_hz"]
                        and (
                            cfg["min_mode_kurtosis"] is None
                            or (kurtosis is not None and kurtosis >= cfg["min_mode_kurtosis"])
                        )
                    )
                    record = dict(
                        channel=ch,
                        mode=k,
                        center_hz=center_hz,
                        pearson_kurtosis=kurtosis,
                        selected=selected,
                    )
                    if selected:
                        reference_k = int(np.argmin(np.abs(prefix_centers - center_hz)))
                        correction, limits = _wavelet_correction(
                            mode, reference[ch, reference_k], cfg, fs
                        )
                        output[ch, event] += cfg["strength"] * weight[event] * correction[event]
                        record.update(
                            reference_mode_index=reference_k,
                            calibration_matching="nearest_frequency_not_mode_identity",
                            wavelet_limits=limits,
                        )
                    diag["modes"].append(record)
    solvers = diag["decompositions"] + diag["prefix_decompositions"]
    diag["hit_iteration_limit"] = any(item["hit_iteration_limit"] for item in solvers)
    diag["converged"] = not diag["hit_iteration_limit"]
    if diag["hit_iteration_limit"]:
        diag["status"] = "iteration_limit"
    diag["correction_norm"] = float(np.linalg.norm(output - values))
    diag["runtime_s"] = float(time.perf_counter() - started)
    return output, diag
