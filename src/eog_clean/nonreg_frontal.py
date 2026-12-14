"""Regression-free frontal controls; EOG supplies timing and mode selection only.

Wavelet coefficient winsorization is an experimental artifact control, not a
reproduction of VME-DWT. Limits are fitted to a quiet EEG prefix. Large low-band
coefficients are clipped; small coefficients are retained. Slow neural activity
can also be clipped, so clean-input preservation must be evaluated separately.
"""

import time

import numpy as np
import pywt
from scipy.ndimage import binary_dilation, distance_transform_edt

from .vmd import rolling_decompose


DEFAULT_RECIPE = dict(
    family="wavelet",
    strength=0.5,
    wavelet="sym4",
    wavelet_levels=5,
    quiet_quantile=0.99,
    threshold_multiplier=1.5,
    max_wavelet_hz=8.0,
    min_mode_correlation=0.3,
    max_mode_hz=15.0,
    modes=3,
    alpha=2000.0,
    tolerance=1e-6,
    max_iterations=200,
    taper_s=0.1,
    minimum_quiet_seconds=1.0,
)


def _matrix(values, name, channels=None, minimum=1):
    array = np.asarray(values, dtype=np.float64)
    if (
        array.ndim != 2
        or array.shape[0] < 1
        or array.shape[1] < minimum
        or not np.isfinite(array).all()
        or (channels is not None and array.shape[0] != channels)
    ):
        raise ValueError(f"{name} must be finite channels x samples, at least {minimum} samples")
    return array


def fit_event_detector(prefix_eyes, fs=200, config=None):
    """Return JSON parameters calibrated only on two-channel prefix EOG.

    MAD scales fall back to RMS deviations for a constant/mostly-zero prefix.
    A genuinely constant prefix has zero scale and any nonzero deviation fires.
    This convention is invariant to changing the units of either EOG channel.
    """
    eyes = _matrix(prefix_eyes, "prefix_eyes", channels=2, minimum=2)
    cfg = dict(amplitude_z=6.0, derivative_z=8.0, dilation_s=0.2)
    if config:
        if set(config) - set(cfg):
            raise ValueError("Unknown event-detector configuration")
        cfg.update(config)
    if (
        not np.isfinite(fs)
        or fs <= 0
        or any(not np.isfinite(v) or v < 0 for v in cfg.values())
        or cfg["amplitude_z"] == 0
        or cfg["derivative_z"] == 0
    ):
        raise ValueError("Invalid event-detector thresholds or sampling rate")

    def location_scale(x):
        location = np.median(x, axis=1)
        delta = x - location[:, None]
        scale = 1.4826 * np.median(np.abs(delta), axis=1)
        scale = np.where(scale > 0, scale, np.sqrt(np.mean(delta**2, axis=1)))
        return location.tolist(), scale.tolist()

    center, scale = location_scale(eyes)
    dcenter, dscale = location_scale(np.diff(eyes, axis=1))
    return dict(
        version=1,
        fs=float(fs),
        **cfg,
        center=center,
        scale=scale,
        derivative_center=dcenter,
        derivative_scale=dscale,
        fit_samples=int(eyes.shape[1]),
        source="prefix_EOG_only",
    )


def detect_events(eyes, params):
    """Apply fixed prefix detector. No fitting occurs on evaluated windows."""
    eyes = _matrix(eyes, "eyes", channels=2)
    amplitude = np.abs(eyes - np.asarray(params["center"])[:, None])
    # Associate a derivative crossing with both endpoints, without a spurious
    # zero-to-first-sample jump at each evaluation-window boundary.
    derivative = np.abs(np.diff(eyes, axis=1) - np.asarray(params["derivative_center"])[:, None])
    mask = np.any(amplitude > params["amplitude_z"] * np.asarray(params["scale"])[:, None], axis=0)
    crossings = np.any(
        derivative > params["derivative_z"] * np.asarray(params["derivative_scale"])[:, None],
        axis=0,
    )
    mask[:-1] |= crossings
    mask[1:] |= crossings
    radius = int(round(params["dilation_s"] * params["fs"]))
    if radius and mask.any():
        mask = binary_dilation(mask, iterations=radius)
    return mask


def _quiet_prefix(prefix, mask, minimum_samples=32):
    starts = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)) == -1)
    if not starts.size or np.max(ends - starts) < minimum_samples:
        raise ValueError(
            f"Need a contiguous quiet EEG prefix of at least {minimum_samples} samples"
        )
    best = int(np.argmax(ends - starts))
    return prefix[:, starts[best] : ends[best]], [int(starts[best]), int(ends[best])]


def _swt(signal, cfg):
    multiple = 2 ** cfg["wavelet_levels"]
    padded = np.pad(signal, (0, (-signal.size) % multiple), mode="reflect")
    return pywt.swt(padded, cfg["wavelet"], level=cfg["wavelet_levels"], norm=True)


def _wavelet_correction(signal, quiet, cfg, fs):
    coefficients = _swt(signal, cfg)
    reference = _swt(quiet, cfg)
    modified = []
    limits = []
    for index, ((approx, detail), (qapprox, qdetail)) in enumerate(zip(coefficients, reference)):
        level = cfg["wavelet_levels"] - index
        alimit = float(
            np.quantile(np.abs(qapprox), cfg["quiet_quantile"]) * cfg["threshold_multiplier"]
        )
        dlimit = float(
            np.quantile(np.abs(qdetail), cfg["quiet_quantile"]) * cfg["threshold_multiplier"]
        )
        change_approx = index == 0 and fs / 2 ** (level + 1) <= cfg["max_wavelet_hz"]
        # Require the nominal upper edge inside the declared ocular band.
        # A lower-edge test would also clip the 6.25-12.5Hz alpha overlap.
        change_detail = fs / 2**level <= cfg["max_wavelet_hz"]
        modified.append(
            (
                np.clip(approx, -alimit, alimit) if change_approx else approx,
                np.clip(detail, -dlimit, dlimit) if change_detail else detail,
            )
        )
        limits.append(
            dict(
                level=level,
                approximation=alimit,
                detail=dlimit,
                clip_approximation=change_approx,
                clip_detail=change_detail,
            )
        )
    reconstructed = pywt.iswt(modified, cfg["wavelet"], norm=True)[: signal.size]
    return reconstructed - signal, limits


def _decompose(values, cfg, fs):
    modes, residuals, diagnostics = [], [], []
    for channel in values:
        if not np.any(channel):
            modes.append(np.zeros((cfg["modes"], channel.size)))
            residuals.append(channel.copy())
            diagnostics.append(
                dict(
                    centers_hz=[0.0] * cfg["modes"],
                    iterations=0,
                    hit_iteration_limit=False,
                    zero_input=True,
                )
            )
        else:
            vectors, residual, diag = rolling_decompose(
                channel,
                modes=cfg["modes"],
                alpha=cfg["alpha"],
                fs=fs,
                tolerance=cfg["tolerance"],
                max_iterations=cfg["max_iterations"],
            )
            modes.append(vectors.astype(np.float64))
            residuals.append(residual)
            diagnostics.append(diag)
    return np.asarray(modes), np.asarray(residuals), diagnostics


def rolling_mvmd_decompose(
    values, modes=3, alpha=2000.0, fs=200, tolerance=1e-6, max_iterations=200
):
    """Independent tau=0 MVMD, with two spectral iterate buffers.

    Implements Rehman & Aftab (2019), Algorithm 2 equations (33)-(35):
    https://arxiv.org/html/1907.04509v1 . Each channel has its own modes;
    their shared center is the positive-frequency power centroid pooled across
    channels. tau=0 fixes the dual variable to zero (noise-slack setting).

    Deliberate numerical conventions inherited from this project's VMD:
    alpha_project=2*alpha_paper, mirror extension, pooled global RMS scaling,
    absolute spectral squared-update / mirrored length stopping, uniform centers,
    and penultimate-iterate return. This is not an author-code reproduction or
    the paper's relative-update stopping rule. Global scaling retains channel
    energy ratios in the pooled centroid. EOG never enters this solver.

    Returns modes C x K x T, residual C x T, JSON-safe diagnostics. The
    residual is explicit because tau=0 does not enforce exact mode summation.
    """
    values = _matrix(values, "MVMD values", minimum=32)
    if (
        not np.isfinite([alpha, fs, tolerance, modes, max_iterations]).all()
        or modes < 2
        or int(modes) != modes
        or alpha <= 0
        or fs <= 0
        or tolerance <= 0
        or max_iterations < 3
        or int(max_iterations) != max_iterations
    ):
        raise ValueError("Invalid MVMD configuration")
    modes, max_iterations = int(modes), int(max_iterations)
    started = time.perf_counter()
    padded = np.pad(values, ((0, 0), (0, values.shape[1] % 2)), mode="edge")
    scale = float(np.sqrt(np.mean(padded**2)))
    provenance = dict(
        implementation="independent_MVMD_equations_33_35_tau0",
        reference="https://arxiv.org/html/1907.04509v1",
        tau=0.0,
        alpha_project=float(alpha),
        alpha_paper=float(alpha / 2),
        stopping_rule="global_RMS_normalized_spectral_squared_update_per_mirrored_sample",
        stopping_tolerance=float(tolerance),
        max_iterations=max_iterations,
        return_convention="project VMD penultimate iterate",
        iteration_history_stored=False,
        iteration_spectra_buffers=2,
        common_centers=True,
    )
    if scale <= np.finfo(float).tiny:
        return (
            np.zeros((values.shape[0], modes, values.shape[1])),
            values.copy(),
            dict(
                **provenance,
                centers_hz=[0.0] * modes,
                iterations=0,
                hit_iteration_limit=False,
                converged=True,
                last_update_difference=0.0,
                residual_ratio=0.0,
                solver_amplitude_scale=0.0,
                zero_input=True,
                runtime_s=float(time.perf_counter() - started),
            ),
        )
    normalized = padded / scale
    half = normalized.shape[1] // 2
    mirrored = np.concatenate(
        (normalized[:, :half][:, ::-1], normalized, normalized[:, -half:][:, ::-1]), axis=1
    )
    width = mirrored.shape[1]
    frequencies = (np.arange(1, width + 1) / width - 0.5 - 1 / width)[width // 2 :]
    target = np.fft.fftshift(np.fft.fft(mirrored, axis=-1), axes=-1)[:, width // 2 :]
    previous = np.zeros((modes, values.shape[0], frequencies.size), dtype=np.complex128)
    centers = (0.5 / modes) * np.arange(modes)
    accumulator = np.zeros_like(target)
    difference = tolerance + np.spacing(1)
    iterations = 0
    while difference > tolerance and iterations < max_iterations - 1:
        current = np.empty_like(previous)
        current_centers = np.empty_like(centers)
        accumulator = previous[-1] + accumulator - previous[0]
        for k in range(modes):
            if k:
                accumulator = current[k - 1] + accumulator - previous[k]
            # Eq33, tau=0; alpha here is twice the paper's alpha.
            current[k] = (target - accumulator) / (1 + alpha * (frequencies - centers[k]) ** 2)
            pooled_power = np.sum(np.abs(current[k]) ** 2, axis=0)
            energy = float(pooled_power.sum())
            # An absent component retains its previous center; this handles
            # channels containing exact zeros without dividing by zero.
            current_centers[k] = (
                float(frequencies @ pooled_power) / energy
                if energy > np.finfo(float).tiny
                else centers[k]
            )
        delta = current - previous
        difference = float(np.spacing(1) + np.sum(np.abs(delta) ** 2) / width)
        if not np.isfinite(difference) or not np.isfinite(current_centers).all():
            raise RuntimeError("Nonfinite MVMD update")
        returned_spectrum, returned_centers = previous, centers
        previous, centers = current, current_centers
        iterations += 1
    full = np.zeros((modes, values.shape[0], width), dtype=np.complex128)
    full[:, :, width // 2 :] = returned_spectrum
    reflected_indices = np.arange(1, width // 2 + 1)[::-1]
    full[:, :, reflected_indices] = np.conj(returned_spectrum)
    full[:, :, 0] = np.conj(full[:, :, -1])
    vectors = np.fft.ifft(np.fft.ifftshift(full, axes=-1), axis=-1).real
    vectors = vectors[:, :, width // 4 : 3 * width // 4][:, :, : values.shape[1]] * scale
    order = np.argsort(returned_centers)
    vectors = vectors[order].transpose(1, 0, 2)
    residual = values - vectors.sum(axis=1)
    diagnostics = dict(
        **provenance,
        centers_hz=(returned_centers[order] * fs).tolist(),
        iterations=iterations,
        hit_iteration_limit=bool(difference > tolerance),
        converged=bool(difference <= tolerance),
        last_update_difference=difference,
        solver_amplitude_scale=scale,
        runtime_s=float(time.perf_counter() - started),
        spectral_iterate_storage_bytes=int(2 * previous.nbytes),
        residual_ratio=float(np.linalg.norm(residual) / np.linalg.norm(values)),
    )
    return vectors, residual, diagnostics


def _correlations(mode, eyes):
    x = mode - mode.mean()
    centered = eyes - eyes.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(x)
    return np.divide(centered @ x, denominator, out=np.full(2, np.nan), where=denominator > 0)


def clean_frontal(values, eyes, prefix, prefix_eyes, recipe, fs=200):
    """Return (C x T float64 prediction, JSON-safe diagnostics).

    Prefix EEG/EOG are runtime calibration, never paired target EEG. Corrections
    are added to the original input, preserving residuals and unselected modes
    without a lossy decomposition/reconstruction round trip. Quiet samples are
    assigned directly from input, hence bypass exactly.
    """
    started = time.perf_counter()
    values = _matrix(values, "values")
    eyes = _matrix(eyes, "eyes", channels=2)
    prefix = _matrix(prefix, "prefix", channels=values.shape[0], minimum=32)
    prefix_eyes = _matrix(prefix_eyes, "prefix_eyes", channels=2, minimum=32)
    if eyes.shape[1] != values.shape[1] or prefix.shape[1] != prefix_eyes.shape[1]:
        raise ValueError("EEG and EOG sample counts must match")
    cfg = DEFAULT_RECIPE.copy()
    override = dict(family=recipe) if isinstance(recipe, str) else dict(recipe)
    event_config = override.pop("event_detector", None)
    if set(override) - set(cfg):
        raise ValueError("Unknown frontal recipe key")
    cfg.update(override)
    if cfg["family"] not in {"identity", "wavelet", "vmd_wavelet", "mvmd_wavelet"}:
        raise ValueError("Unknown frontal family")
    numeric = [v for v in cfg.values() if isinstance(v, (int, float))]
    if (
        not np.isfinite(numeric).all()
        or not 0 <= cfg["strength"] <= 1
        or not 0 < cfg["quiet_quantile"] < 1
        or cfg["threshold_multiplier"] <= 0
        or cfg["taper_s"] < 0
        or cfg["max_wavelet_hz"] <= 0
        or cfg["minimum_quiet_seconds"] <= 0
        or not 0 <= cfg["min_mode_correlation"] <= 1
        or cfg["max_mode_hz"] < 0
        or cfg["wavelet_levels"] < 1
        or int(cfg["wavelet_levels"]) != cfg["wavelet_levels"]
        or cfg["wavelet_levels"] > 10
        or values.shape[1] < 2
        or cfg["modes"] < 2
        or int(cfg["modes"]) != cfg["modes"]
        or cfg["alpha"] <= 0
        or cfg["tolerance"] <= 0
        or cfg["max_iterations"] < 3
        or int(cfg["max_iterations"]) != cfg["max_iterations"]
    ):
        raise ValueError("Invalid frontal recipe")
    cfg["wavelet_levels"] = int(cfg["wavelet_levels"])
    cfg["modes"] = int(cfg["modes"])
    cfg["max_iterations"] = int(cfg["max_iterations"])
    pywt.Wavelet(cfg["wavelet"])
    params = fit_event_detector(prefix_eyes, fs, event_config)
    event_mask = detect_events(eyes, params)
    diag = dict(
        family=cfg["family"],
        recipe=cfg,
        detector=params,
        event_samples=int(event_mask.sum()),
        event_fraction=float(event_mask.mean()),
        no_regression=True,
        amplitude_source="quiet_prefix_EEG_wavelet_coefficients",
        residual_preserved=True,
        status="ok",
        decompositions=[],
        modes=[],
    )
    output = values.copy()
    if cfg["family"] != "identity" and cfg["strength"] > 0 and event_mask.any():
        quiet, interval = _quiet_prefix(
            prefix,
            detect_events(prefix_eyes, params),
            max(32, int(np.ceil(cfg["minimum_quiet_seconds"] * fs))),
        )
        diag["quiet_prefix_interval"] = interval
        taper_samples = max(1, int(round(cfg["taper_s"] * fs)))
        # Explicit false endpoints also taper events touching a window boundary.
        distance = distance_transform_edt(np.r_[False, event_mask, False])[1:-1]
        weight = np.sin(0.5 * np.pi * np.minimum(distance / taper_samples, 1)) ** 2
        if cfg["family"] == "wavelet":
            for ch in range(values.shape[0]):
                correction, limits = _wavelet_correction(values[ch], quiet[ch], cfg, fs)
                output[ch, event_mask] += (
                    cfg["strength"] * weight[event_mask] * correction[event_mask]
                )
                diag["modes"].append(dict(channel=ch, selected=True, wavelet_limits=limits))
        else:
            if cfg["family"] == "mvmd_wavelet":
                arguments = dict(
                    modes=cfg["modes"],
                    alpha=cfg["alpha"],
                    fs=fs,
                    tolerance=cfg["tolerance"],
                    max_iterations=cfg["max_iterations"],
                )
                modes, residual, joint_diag = rolling_mvmd_decompose(values, **arguments)
                quiet_modes, _, quiet_joint_diag = rolling_mvmd_decompose(quiet, **arguments)
                # One joint solve; channel records reference the same centers.
                solver_diags = [joint_diag] * values.shape[0]
                quiet_diags = [quiet_joint_diag] * values.shape[0]
                diag["joint_decomposition"] = joint_diag
                diag["joint_prefix_decomposition"] = quiet_joint_diag
            else:
                modes, residual, solver_diags = _decompose(values, cfg, fs)
                quiet_modes, _, quiet_diags = _decompose(quiet, cfg, fs)
            diag["decompositions"] = solver_diags
            diag["prefix_decompositions"] = quiet_diags
            diag["residual_norm"] = float(np.linalg.norm(residual))
            if any(d["hit_iteration_limit"] for d in solver_diags + quiet_diags):
                diag["status"] = "iteration_limit"
            for ch in range(values.shape[0]):
                for k, mode in enumerate(modes[ch]):
                    correlations = _correlations(mode, eyes)
                    center = solver_diags[ch]["centers_hz"][k]
                    spectrum = np.abs(np.fft.rfft(mode)) ** 2
                    frequencies = np.fft.rfftfreq(mode.size, 1 / fs)
                    bandwidth = (
                        float(
                            np.sqrt(np.sum((frequencies - center) ** 2 * spectrum) / spectrum.sum())
                        )
                        if spectrum.sum() > 0
                        else None
                    )
                    valid_correlations = np.isfinite(correlations)
                    selected = bool(
                        valid_correlations.any()
                        and np.max(np.abs(correlations[valid_correlations]))
                        >= cfg["min_mode_correlation"]
                        and center <= cfg["max_mode_hz"]
                    )
                    record = dict(
                        channel=ch,
                        mode=k,
                        correlations_hv=[
                            float(v) if np.isfinite(v) else None for v in correlations
                        ],
                        correlations_hv_valid=valid_correlations.tolist(),
                        center_hz=float(center),
                        bandwidth_hz=bandwidth,
                        energy=float(mode @ mode),
                        selected=selected,
                    )
                    if selected:
                        # Separate prefix/evaluation decompositions need not
                        # identify identical physical modes. Nearest-frequency
                        # matching is an explicit calibration heuristic.
                        reference_centers = np.asarray(quiet_diags[ch]["centers_hz"])
                        reference_k = int(np.argmin(np.abs(reference_centers - center)))
                        record.update(
                            reference_mode_index=reference_k,
                            reference_center_hz=float(reference_centers[reference_k]),
                            center_distance_hz=float(abs(reference_centers[reference_k] - center)),
                            calibration_matching="nearest_frequency_not_mode_identity",
                        )
                        correction, limits = _wavelet_correction(
                            mode, quiet_modes[ch, reference_k], cfg, fs
                        )
                        output[ch, event_mask] += (
                            cfg["strength"] * weight[event_mask] * correction[event_mask]
                        )
                        record["wavelet_limits"] = limits
                    diag["modes"].append(record)
    diag["correction_norm"] = float(np.linalg.norm(output - values))
    diag["correction_relative_norm"] = float(
        np.linalg.norm(output - values) / max(np.linalg.norm(values), np.finfo(float).tiny)
    )
    diag["runtime_s"] = float(time.perf_counter() - started)
    return output, diag
