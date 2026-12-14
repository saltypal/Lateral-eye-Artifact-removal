"""Prefix-calibrated ASR and ocular event gating, without EOG regression.

EOG is used only for a Boolean timing mask. Covariance reconstruction is
learned from dirty EEG calibration; no target or EOG subtraction fit enters.
"""

from __future__ import annotations

import copy
from importlib import metadata
import time

import numpy as np
from scipy.ndimage import distance_transform_edt


def longest_interval(mask):
    """Return [start, stop) of the first longest contiguous True run."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("Sample mask must have one dimension")
    boundaries = np.diff(np.r_[False, mask, False].astype(int))
    starts, stops = np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)
    if not len(starts):
        return 0, 0
    index = int(np.argmax(stops - starts))
    return int(starts[index]), int(stops[index])


def event_weights(mask, fs=200, taper_s=0.1):
    """A taper strictly inside supported events; outside samples stay exact."""
    mask = np.asarray(mask, dtype=bool)
    if fs <= 0 or taper_s < 0:
        raise ValueError("Invalid sampling rate or taper")
    if taper_s == 0:
        return mask.astype(float)
    # Explicit false padding ensures finite ramps even when the whole input
    # lies inside an event. distance_transform_edt alone treats edges unevenly.
    distance = distance_transform_edt(np.r_[False, mask, False])[1:-1]
    fraction = np.minimum(distance / max(1.0, fs * taper_s), 1.0)
    return np.square(np.sin(0.5 * np.pi * fraction)) * mask


def fit_nonfrontal_asr(prefix, prefix_eyes, recipe, fs=200):
    from mne_denoise.asr import ASR
    from .nonreg_frontal import fit_event_detector, detect_events

    if metadata.version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited mne-denoise==0.0.3")
    prefix, prefix_eyes = np.asarray(prefix, float), np.asarray(prefix_eyes, float)
    if (
        prefix.ndim != 2
        or prefix_eyes.shape != (2, prefix.shape[-1])
        or not np.isfinite(prefix).all()
        or not np.isfinite(prefix_eyes).all()
    ):
        raise ValueError("Calibration requires aligned finite EEG CxT and EOG2xT")
    family = recipe["family"]
    if family not in {"standard", "riemannian_windowed"}:
        raise ValueError("Undeclared ASR backend")
    detector = fit_event_detector(prefix_eyes, fs, recipe.get("event_detector"))
    mode = recipe["calibration"]
    minimum = float(recipe.get("minimum_calibration_s", 2.0))
    start, stop = 0, prefix.shape[-1]
    if mode == "quiet_contiguous":
        start, stop = longest_interval(~detect_events(prefix_eyes, detector))
        if (stop - start) / fs < minimum:
            raise RuntimeError(
                f"Insufficient contiguous quiet calibration: {(stop-start)/fs:.3f}s < {minimum}s"
            )
    elif mode != "automatic":
        raise ValueError("Unknown calibration policy")
    calibration = prefix[:, start:stop]
    # Manual refers only to the explicitly selected dirty quiet segment. It
    # does not mean paired-clean calibration. No separated runs are joined.
    estimator = ASR(
        sfreq=fs,
        cutoff=float(recipe["cutoff"]),
        window_length=float(recipe.get("window_length", 0.5)),
        max_dims=float(recipe.get("max_dims", 0.33)),
        method=family,
        calibration="manual" if mode == "quiet_contiguous" else "auto",
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    started = time.perf_counter()
    estimator.fit(calibration)
    info = estimator.calibration_info_
    retained_mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if retained_mask is None:
        raise RuntimeError("ASR did not expose retained calibration sample mask")
    retained_mask = np.asarray(retained_mask, bool)
    if retained_mask.shape != (calibration.shape[-1],):
        raise RuntimeError("ASR retained sample mask axis mismatch")
    retained = calibration[:, retained_mask]
    seconds = float(retained_mask.sum() / fs)
    rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(axis=-1, keepdims=True)))
        if retained.size
        else 0
    )
    if seconds < max(minimum, 2 * estimator.window_length) or rank < len(prefix):
        raise RuntimeError(
            f"Insufficient retained ASR reference: {seconds:.3f}s, rank {rank}/{len(prefix)}"
        )
    diagnostics = {
        "policy": mode,
        "prefix_samples": prefix.shape[-1],
        "selected_start": start,
        "selected_stop": stop,
        "selected_seconds": (stop - start) / fs,
        "retained_unique_seconds": seconds,
        "retained_unique_samples": int(retained_mask.sum()),
        "rank": rank,
        "channels": len(prefix),
        "covariance_condition": float(np.linalg.cond(np.cov(retained))),
        "regularization": 1e-6,
        "cutoff": float(recipe["cutoff"]),
        "family": family,
        "fit_seconds": time.perf_counter() - started,
        "quiet_intervals_concatenated": False,
        "paired_clean_target_used": False,
        "eog_waveform_fitted": False,
        "lookahead_seconds": estimator.window_length / 2,
        "lookahead_note": "package default; output aligned internally; offline preprocessed input",
        "event_detector": detector,
    }
    return estimator, detector, diagnostics


def transform_nonfrontal_asr(estimator, values):
    """Independent reset for dirty and clean-input branches."""
    values = np.asarray(values, float)
    started = time.perf_counter()
    output, diagnostics = copy.deepcopy(estimator).transform(values, return_diagnostics=True)
    output = np.asarray(output, float)
    if output.shape != values.shape or not np.isfinite(output).all():
        raise RuntimeError("ASR transform shape/finite contract failed")
    return output, {
        "transform_seconds": time.perf_counter() - started,
        "package_diagnostics": diagnostics,
    }


def mix_asr(values, asr_output, event_mask, *, strength=1.0, gated=True, fs=200):
    values, asr_output = np.asarray(values, float), np.asarray(asr_output, float)
    if (
        values.shape != asr_output.shape
        or values.ndim != 2
        or np.shape(event_mask) != (values.shape[-1],)
        or not np.isfinite(strength)
        or not 0 <= strength <= 1
    ):
        raise ValueError("Invalid ASR mixture or event mask")
    weights = event_weights(event_mask, fs) if gated else np.ones(values.shape[-1])
    return values + strength * weights[None] * (asr_output - values)
