"""Numerical campaign adapters; no training and no shared cross-record ASR state."""

import copy
import importlib.metadata
import time
import numpy as np
from .metrics import correlations
from .methods import fit_ridge, window_regression
from .vmd import rolling_decompose


def vmd_branch(values, eyes, recipe):
    """C×T -> prediction plus C×K×T modes and C×T residual, no mode matching."""
    values = np.asarray(values, float)
    modes = np.zeros((len(values), recipe["K"], values.shape[-1]), np.float32)
    residual = values.copy()
    removed = np.zeros_like(values)
    details = []
    valid = np.zeros(len(values), bool)
    for channel, row in enumerate(values):
        solver = {}
        error = None
        try:
            modes[channel], residual[channel], solver = rolling_decompose(
                row,
                recipe["K"],
                recipe["alpha"],
                fs=200,
                tolerance=recipe.get("tolerance", 1e-6),
                max_iterations=recipe.get("max_iterations", 2000),
            )
            valid[channel] = not solver["hit_iteration_limit"]
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            error = str(exc)
        association = correlations(modes[channel], eyes)
        selected = (
            valid[channel]
            & np.isfinite(association).all(axis=1)
            & (np.max(np.abs(association), axis=1) >= recipe.get("threshold", 0.6))
        )
        if selected.any():
            try:
                removed[channel] = window_regression(
                    modes[channel, selected], eyes, recipe.get("ridge", 0.001)
                ).sum(axis=0)
            except (ValueError, np.linalg.LinAlgError) as exc:
                valid[channel] = False
                selected[:] = False
                error = str(exc)
        residual_association = correlations(residual[channel : channel + 1], eyes)[0]
        invariant = float(
            np.max(np.abs(modes[channel].astype(float).sum(axis=0) + residual[channel] - row))
        )
        for mode, vector in enumerate(modes[channel]):
            spectrum = np.abs(np.fft.rfft(vector)) ** 2
            freq = np.fft.rfftfreq(len(vector), 1 / 200)
            power = float(spectrum.sum())
            center = float(freq @ spectrum / power) if power > 0 else np.nan
            bandwidth = (
                float(np.sqrt((freq - center) ** 2 @ spectrum / power)) if power > 0 else np.nan
            )
            details.append(
                dict(
                    channel=channel,
                    mode=mode,
                    heog_cc=association[mode, 0],
                    veog_cc=association[mode, 1],
                    abs_heog_cc=abs(association[mode, 0]),
                    abs_veog_cc=abs(association[mode, 1]),
                    association_valid=bool(np.isfinite(association[mode]).all()),
                    selected=bool(selected[mode]),
                    energy=float(vector.astype(float) @ vector),
                    center_hz=center,
                    bandwidth_hz=bandwidth,
                    valid=bool(valid[channel]),
                    error=error,
                    reconstruction_max_error=invariant,
                    residual_heog_cc=float(residual_association[0]),
                    residual_veog_cc=float(residual_association[1]),
                    residual_abs_heog_cc=float(abs(residual_association[0])),
                    residual_abs_veog_cc=float(abs(residual_association[1])),
                    residual_association_valid=bool(np.isfinite(residual_association).all()),
                    residual_energy=float(residual[channel] @ residual[channel]),
                    **solver,
                )
            )
    return (
        values - removed,
        {"modes": modes, "residual": residual, "removed": removed, "valid": valid},
        details,
    )


def historical_model(checkpoint):
    import torch
    from .historical_model import EOGContextGainStudent

    model = EOGContextGainStudent()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    model.inference_gate_mode = "hard"
    if sum(p.numel() for p in model.parameters()) != 2499:
        raise ValueError("Historical parameter count changed")
    return model


def historical_branch(model, values, eyes, arrays):
    import torch

    with torch.inference_mode():
        raw = torch.from_numpy(np.asarray(values, np.float32))[None]
        output = model(
            raw,
            torch.from_numpy(arrays["modes"])[None],
            torch.from_numpy(np.asarray(eyes, np.float32))[None],
            torch.ones(raw.shape[:2]),
            torch.full(raw.shape[:2], 3, dtype=torch.long),
        )
    removed = output["artifact"][0].numpy() * arrays["valid"][:, None]
    return values - removed


def asr_estimator(recipe):
    if importlib.metadata.version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require mne-denoise==0.0.3")
    from mne_denoise.asr import ASR, JugglerASR

    params = dict(
        sfreq=200,
        cutoff=recipe["cutoff"],
        window_length=recipe["window_length"],
        max_dims=recipe["max_dims"],
        filter_kind="asr",
        random_state=42,
        n_jobs=1,
        verbose=False,
        window_overlap=0.66,
        max_dropout_fraction=0.1,
        min_clean_fraction=0.25,
        calibration_window_length=1.0,
        calibration_window_overlap=0.66,
        ref_max_bad_channels=0.075,
        ref_tolerances=(-np.inf, 5.5),
        blocksize=10,
        reject_by_annotation=True,
        skip_by_annotation=("bad", "bad_acq_skip"),
        cov_estimator="geometric_median",
        regularization=1e-8,
        window_criterion=None,
        window_criterion_tolerances=(-np.inf, 7.0),
        lookahead=None,
        stepsize=None,
        max_mem_mb=512,
        copy=True,
        store_reconstruction_matrices=False,
    )
    # Explicit calibration variants retain their recipe identity and the same
    # minimum retained-data/rank checks; these are never automatic fallbacks.
    if "ref_max_bad_channels" in recipe:
        fraction = float(recipe["ref_max_bad_channels"])
        if not 0 <= fraction < 1:
            raise ValueError("Reference bad-channel fraction must be in [0,1)")
        params["ref_max_bad_channels"] = fraction
    if "ref_tolerance_upper" in recipe:
        upper = float(recipe["ref_tolerance_upper"])
        if not np.isfinite(upper) or upper <= 0:
            raise ValueError("Reference tolerance must be positive and finite")
        params["ref_tolerances"] = (-np.inf, upper)
    family = recipe["family"]
    if family in ["dbscan", "gev"]:
        return JugglerASR(
            strategy=family,
            selection_filter_kind="asr",
            dbscan_top_k=5,
            dbscan_eps="auto",
            dbscan_min_samples="auto",
            gev_grid_size=2048,
            min_reference_fraction=0.05,
            **params,
        )
    return ASR(method=family, experimental=False, calibration="auto", **params)


def fit_asr(prefix, recipe):
    """Only dirty prefix supplied; no target/EOG access; no retry using manual calibration."""
    estimator = asr_estimator(recipe)
    estimator.fit(np.asarray(prefix, float))
    info = estimator.calibration_info_
    mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if mask is None:
        raise RuntimeError("ASR did not expose unique retained-sample mask")
    mask = np.asarray(mask, bool)
    if mask.shape != (prefix.shape[-1],):
        raise RuntimeError("Calibration mask axes differ")
    retained = np.asarray(prefix, float)[:, mask]
    rank = (
        np.linalg.matrix_rank(retained - retained.mean(axis=-1, keepdims=True))
        if retained.size
        else 0
    )
    seconds = mask.sum() / 200
    detail = dict(
        retained_unique_samples=int(mask.sum()),
        retained_unique_seconds=float(seconds),
        retained_windows=int(info.get("n_clean_windows", 0)),
        candidate_windows=int(info.get("n_calibration_windows", 0)),
        prefix_seconds=prefix.shape[-1] / 200,
        rank=int(rank),
        channels=len(prefix),
        covariance_condition=float(np.linalg.cond(np.cov(retained))) if rank else np.inf,
        resolved_params=estimator.get_params(),
        calibration_info=info,
        alignment="mne-denoise 0.0.3 reconstructs and trims lookahead internally; no external shift",
        calibration_fallback=False,
    )
    if seconds < max(1.0, 2 * recipe["window_length"]) or rank < len(prefix):
        raise RuntimeError(
            "Insufficient retained calibration: "
            + str(
                {
                    k: v
                    for k, v in detail.items()
                    if k not in ["calibration_info", "resolved_params"]
                }
            )
        )
    return estimator, detail


def asr_branches(estimator, dirty, clean):
    outputs = []
    diagnostics = []
    for values in [dirty, clean]:
        prediction, detail = copy.deepcopy(estimator).transform(
            np.asarray(values, float), return_diagnostics=True
        )
        prediction = np.asarray(prediction)
        if prediction.shape != values.shape or not np.isfinite(prediction).all():
            raise RuntimeError("ASR transform shape/finite/alignment contract failed")
        outputs.append(prediction)
        diagnostics.append(detail)
    return outputs, diagnostics
