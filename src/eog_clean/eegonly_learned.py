"""Fixed supervised spectral controls with optional MVMD mode routing.

The model is fitted on raw TRAIN EEG covariance and paired TRAIN artifacts.
Applying it to individual MVMD modes assumes that this learned spatial map
transfers to mode signals. It is not an optimal fit on mode distributions.
Low mode frequency is an artifact heuristic, not ocular source identification.
"""

import time

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from . import eegonly_spectral as spectral
from .campaign_contracts import REGIONS
from .nonreg_frontal import rolling_mvmd_decompose


APPLICATION_ASSUMPTION = (
    "raw_TRAIN_spatial_map_transfers_to_selected_MVMD_modes_not_mode_optimal_fit"
)


def _gate_score(artifact, scale):
    """Maximum absolute predicted artifact divided by channel RMS scale."""
    with np.errstate(over="ignore", divide="ignore"):
        normalized = np.abs(artifact) / scale[:, None]
    # An arbitrarily large finite outlier still has a finite event score.
    return np.minimum(normalized, np.finfo(float).max).max(axis=0)


def fit_gate(train_clean_windows, spectral_model, quantile=0.9999):
    """Calibrate an empirical prediction gate on TRAIN clean EEG only.

    The score is max_c(abs(predicted_artifact_c) / RMS_c). Channel RMS
    and the quantile threshold pool TRAIN samples. Calibration inspects no
    validation/test EEG or labels. This empirical gate does not guarantee
    a preservation bound or generalization to different recordings/modes.
    """
    started = time.perf_counter()
    clean_windows = spectral._array(train_clean_windows, 3, "train_clean_windows")
    quantile = spectral._scalar(quantile, "gate quantile", 0, strict=True)
    if quantile > 1:
        raise ValueError("Gate quantile must be at most one")
    windows, channels, samples = clean_windows.shape
    peak = np.zeros(channels)
    sum_squares = np.zeros(channels)
    # Accumulate stable RMS with changing per-channel scales; retain no WCT
    # artifact tensor. A second transform pass collects only W*T scores.
    for window in clean_windows:
        prediction, _ = spectral.transform(window, spectral_model)
        artifact = window - prediction
        if not np.isfinite(artifact).all():
            raise ValueError("Nonfinite TRAIN clean artifact prediction")
        new_peak = np.maximum(peak, np.max(np.abs(artifact), axis=1))
        old_ratio = np.divide(peak, new_peak, out=np.zeros(channels), where=new_peak > 0)
        normalized = np.divide(
            artifact, new_peak[:, None], out=np.zeros_like(artifact), where=new_peak[:, None] > 0
        )
        sum_squares = sum_squares * old_ratio**2 + np.sum(normalized**2, axis=1)
        peak = new_peak
    rms = peak * np.sqrt(sum_squares / (windows * samples))
    clean_peak = np.max(np.abs(clean_windows), axis=(0, 2))
    # Fallback follows channel units when a nonzero clean signal exists; a
    # completely zero channel uses epsilon. Zero predictions always score zero.
    fallback = np.maximum(
        np.finfo(float).tiny, np.finfo(float).eps * np.where(clean_peak > 0, clean_peak, 1.0)
    )
    scale = np.where(rms > 0, rms, fallback)
    scores = np.empty((windows, samples))
    for index, window in enumerate(clean_windows):
        prediction, _ = spectral.transform(window, spectral_model)
        scores[index] = _gate_score(window - prediction, scale)
    threshold = float(np.quantile(scores, quantile))
    return dict(
        version=1,
        source="TRAIN_clean_EEG_spectral_artifact_predictions_only",
        fs=float(spectral_model["fs"]),
        channels=channels,
        scale=scale.tolist(),
        scale_source="TRAIN_clean_predicted_artifact_channel_RMS",
        channel_rms=rms.tolist(),
        fallback_scale=fallback.tolist(),
        fallback_channels=(rms == 0).tolist(),
        threshold=threshold,
        quantile=quantile,
        score="max_channel_absolute_artifact_divided_by_channel_RMS",
        dilation_s=0.1,
        taper_s=0.05,
        training_windows=windows,
        training_samples_per_window=samples,
        training_samples=windows * samples,
        training_exceedance_fraction=float(np.mean(scores > threshold)),
        calibration_generalization="untested_no_preservation_guarantee",
        inference_fitting=False,
        fit_runtime_s=float(time.perf_counter() - started),
    )


def weights(artifact_prediction, gate_state, fs=200):
    """Return fixed TRAIN-calibrated gate weights, T floats in [0, 1].

    Input is actual EEG minus its unblended base prediction. This function
    performs no fit and accepts neither EEG references nor labels. Dilation
    and taper are offline operations with neighboring-sample lookahead.
    """
    artifact = spectral._array(artifact_prediction, 2, "artifact_prediction")
    if (
        not isinstance(gate_state, dict)
        or gate_state.get("version") != 1
        or gate_state.get("source") != "TRAIN_clean_EEG_spectral_artifact_predictions_only"
        or gate_state.get("channels") != artifact.shape[0]
    ):
        raise ValueError("Invalid learned gate state or channel count")
    fs = spectral._scalar(fs, "fs", 0, strict=True)
    if fs != gate_state.get("fs"):
        raise ValueError("Gate and inference sampling rates must match")
    try:
        scale = np.asarray(gate_state["scale"], dtype=float)
        threshold = spectral._scalar(gate_state["threshold"], "threshold", 0)
        dilation = spectral._scalar(gate_state["dilation_s"], "dilation_s", 0)
        taper = spectral._scalar(gate_state["taper_s"], "taper_s", 0)
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid learned gate state") from error
    if scale.shape != (artifact.shape[0],) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid learned gate scales")
    event = _gate_score(artifact, scale) > threshold
    radius = int(round(dilation * fs))
    if radius and event.any():
        event = binary_dilation(event, iterations=radius)
    distance = distance_transform_edt(np.r_[False, event, False])[1:-1]
    width = max(1, int(round(taper * fs)))
    return np.sin(0.5 * np.pi * np.minimum(distance / width, 1.0)) ** 2


def fit_models(train_raw, train_clean):
    """Fit JSON-safe domain -> weight string -> model dictionaries.

    Only paired TRAIN W x 19 x T data are accepted. Sampling rate is 200 Hz,
    ridge penalty .001, and clean-preservation weights are 0, 1, and 10.
    The caller owns the training split; this API cannot verify provenance.
    """
    raw = spectral._array(train_raw, 3, "train_raw")
    target = spectral._array(train_clean, 3, "train_clean")
    if raw.shape != target.shape or raw.shape[1] != 19:
        raise ValueError("Require paired TRAIN W x 19 x T arrays with identical shape")
    models = {}
    for domain in ("frontal", "nonfrontal"):
        channels = REGIONS[domain]
        models[domain] = {}
        # Gather each regional training tensor once, not once per penalty.
        domain_raw, domain_clean = raw[:, channels], target[:, channels]
        for weight in (0, 1, 10):
            model = spectral.fit(
                domain_raw, domain_clean, fs=200, penalty=0.001, preservation_weight=weight
            )
            model.update(
                training_domain=domain,
                training_channel_indices=channels.copy(),
                mode_application_assumption=APPLICATION_ASSUMPTION,
            )
            models[domain][str(weight)] = model
    return models


def _configuration(recipe):
    cfg = dict(family="spectral_direct", modes=3, alpha=2000.0, tolerance=1e-6, max_iterations=2000)
    try:
        override = dict(family=recipe) if isinstance(recipe, str) else dict(recipe)
        if set(override) - set(cfg):
            raise ValueError("Unknown learned-control recipe key")
        cfg.update(override)
        if (
            cfg["family"] not in {"spectral_direct", "mvmd_spectral"}
            or not np.isfinite(
                [cfg["modes"], cfg["alpha"], cfg["tolerance"], cfg["max_iterations"]]
            ).all()
            or cfg["modes"] not in (3, 5)
            or cfg["alpha"] not in (500, 2000)
            or cfg["tolerance"] <= 0
            or cfg["max_iterations"] < 3
            or int(cfg["max_iterations"]) != cfg["max_iterations"]
        ):
            raise ValueError("Invalid learned-control recipe")
    except (TypeError, OverflowError) as error:
        raise ValueError("Invalid learned-control recipe") from error
    cfg["modes"] = int(cfg["modes"])
    cfg["max_iterations"] = int(cfg["max_iterations"])
    return cfg


def clean(values, model, recipe):
    """Return EEG-only C x T prediction and JSON-safe diagnostics; never fit.

    MVMD corrections are added to the original EEG, preserving the residual
    and unselected modes. Iteration-limited outputs are explicitly unqualified.
    The data, model and recipe must use 200 Hz and the fitted channel order.
    """
    started = time.perf_counter()
    values = spectral._array(values, 2, "values")
    cfg = _configuration(recipe)
    if not isinstance(model, dict) or model.get("fs") != 200:
        raise ValueError("Require a prefitted 200 Hz spectral model")
    # Validate the frozen model through its public transform API, even if no
    # MVMD mode is selected. This direct result is also the direct control.
    direct, direct_diag = spectral.transform(values, model)
    diagnostics = dict(
        family=cfg["family"],
        recipe=cfg,
        status="ok",
        runtime_inputs=["EEG"],
        training_supervised=True,
        model_family=model["family"],
        model_fitted_during_clean=False,
        model_training_distribution="raw_TRAIN_EEG",
        residual_preserved=True,
        mode_application_assumption=APPLICATION_ASSUMPTION,
        modes=[],
    )
    if cfg["family"] == "spectral_direct":
        output = direct
        diagnostics["spectral"] = direct_diag
    else:
        if values.shape[-1] < 32:
            raise ValueError("MVMD requires at least 32 samples")
        modes, residual, decomposition = rolling_mvmd_decompose(
            values,
            modes=cfg["modes"],
            alpha=cfg["alpha"],
            fs=200,
            tolerance=cfg["tolerance"],
            max_iterations=cfg["max_iterations"],
        )
        centers = np.asarray(decomposition["centers_hz"], dtype=float)
        if (
            modes.shape != (values.shape[0], cfg["modes"], values.shape[1])
            or residual.shape != values.shape
            or centers.shape != (cfg["modes"],)
            or not np.isfinite(modes).all()
            or not np.isfinite(residual).all()
            or not np.isfinite(centers).all()
            or np.any(centers < 0)
        ):
            raise RuntimeError("Invalid MVMD shape or finite-value contract")
        output = values.copy()
        for index, center in enumerate(centers):
            selected = bool(center <= 15.0)
            record = dict(mode=index, center_hz=float(center), selected=selected)
            if selected:
                corrected, detail = spectral.transform(modes[:, index], model)
                output += corrected - modes[:, index]
                record["spectral"] = detail
            diagnostics["modes"].append(record)
        diagnostics.update(
            decomposition=decomposition,
            residual_norm=float(np.linalg.norm(residual)),
            hit_iteration_limit=bool(decomposition["hit_iteration_limit"]),
            converged=not bool(decomposition["hit_iteration_limit"]),
        )
        if decomposition["hit_iteration_limit"]:
            diagnostics["status"] = "iteration_limit"
    if not np.isfinite(output).all():
        raise RuntimeError("Nonfinite learned-control output")
    diagnostics["runtime_s"] = float(time.perf_counter() - started)
    return output, diagnostics
