"""Strict raw-EEG ASR calibration and isolated replay. No EOG input exists here."""

from __future__ import annotations

import copy
import importlib.metadata
import time
import numpy as np


class CalibrationFailure(RuntimeError):
    pass


def quiet_contiguous_span(prefix, fs=200, seconds=4):
    """Robust low-power contiguous EEG segment; no concatenation or EOG labels."""
    prefix = np.asarray(prefix, dtype=np.float64)
    if prefix.shape != (12, 10 * fs) or not np.isfinite(prefix).all():
        raise ValueError("Expected finite raw non-frontal 12-channel ten-second prefix")
    width = int(seconds * fs)
    if width < 2 * fs or width > prefix.shape[-1]:
        raise ValueError("Invalid contiguous reference length")
    centered = prefix - np.median(prefix, axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(centered), axis=1)
    scale = np.maximum(scale, np.finfo(float).tiny)
    normalized = centered / scale[:, None]
    spans = []
    for start in range(0, prefix.shape[-1] - width + 1, fs // 2):
        # Median channel log-RMS limits dominance by a single high-amplitude electrode.
        channel_power = np.mean(normalized[:, start : start + width] ** 2, axis=1)
        score = float(np.median(np.log1p(channel_power)))
        spans.append((score, start))
    score, start = min(spans)
    return dict(
        start=start,
        stop=start + width,
        score=score,
        selection="median channel robust-normalized log power",
    )


def validate_reference(prefix, calibration_values, retained_mask, fs=200):
    prefix = np.asarray(prefix, float)
    values = np.asarray(calibration_values, float)
    mask = np.asarray(retained_mask)
    if (
        values.ndim != 2
        or values.shape[0] != 12
        or not np.isfinite(values).all()
        or mask.shape != (values.shape[1],)
        or not np.isin(mask, [0, 1]).all()
    ):
        raise CalibrationFailure("Missing or invalid backend retained-sample mask")
    retained = values[:, mask.astype(bool)]
    input_rank = int(np.linalg.matrix_rank(prefix - prefix.mean(-1, keepdims=True)))
    retained_rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(-1, keepdims=True)))
        if retained.shape[1] > 1
        else 0
    )
    if retained.shape[1] < 2 * fs or input_rank == 0 or retained_rank != input_rank:
        raise CalibrationFailure(
            f"Insufficient unique reference: {retained.shape[1]/fs}s rank{retained_rank}/{input_rank}"
        )
    covariance = np.atleast_2d(np.cov(retained))
    condition = float(np.linalg.cond(covariance))
    if not np.isfinite(covariance).all() or not np.isfinite(condition):
        raise CalibrationFailure("Nonfinite calibration covariance/condition")
    return dict(
        unique_retained_samples=retained.shape[1],
        retained_seconds=retained.shape[1] / fs,
        input_rank=input_rank,
        retained_rank=retained_rank,
        covariance_condition=condition,
    )


def fit(prefix, recipe, fs=200):
    if importlib.metadata.version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited mne-denoise==0.0.3")
    from mne_denoise.asr import ASR, JugglerASR

    prefix = np.asarray(prefix, float)
    if prefix.shape != (12, 10 * fs) or not np.isfinite(prefix).all():
        raise ValueError("ASR accepts the original dirty non-frontal prefix only")
    family, policy = recipe["family"], recipe["calibration"]
    common = dict(
        sfreq=fs,
        cutoff=float(recipe["cutoff"]),
        window_length=float(recipe["window_seconds"]),
        max_dims=float(recipe["max_dimensions"]),
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    span = dict(start=0, stop=prefix.shape[-1], selection="native backend reference selection")
    if family in ("standard", "riemannian_windowed"):
        if policy == "contiguous_eeg_4s":
            span = quiet_contiguous_span(prefix, fs)
        elif policy != "native":
            raise ValueError("Undeclared calibration policy")
        model = ASR(
            **common,
            method=family,
            calibration="manual" if policy == "contiguous_eeg_4s" else "auto",
        )
    elif family in ("juggler_dbscan", "juggler_gev") and policy == "native":
        model = JugglerASR(**common, strategy=family.split("_", 1)[1], selection_filter_kind="asr")
    else:
        raise ValueError("Undeclared ASR family/policy")
    values = prefix[:, span["start"] : span["stop"]]
    started = time.monotonic()
    model.fit(values.copy())
    info = model.calibration_info_
    mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if mask is None:
        raise CalibrationFailure("Backend did not expose retained sample indices")
    detail = validate_reference(prefix, values, mask, fs)
    detail.update(
        span=span,
        fit_seconds=time.monotonic() - started,
        recipe=recipe,
        eog_used=False,
        clean_reference_used=False,
        future_scoring_used=False,
        backend_version="0.0.3",
        backend_class=type(model).__name__,
        geometry_label=(
            "windowed Riemannian backend; not claimed exact published rASR"
            if family == "riemannian_windowed"
            else family
        ),
    )
    return model, detail


def replay(fitted, values, strength=1.0):
    """Clone before every replay so probes/clean/dirty share identical initial state."""
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[0] != 12 or not np.isfinite(values).all():
        raise ValueError("Expected finite non-frontal C12,T waveform")
    if not np.isfinite(strength) or not 0 < strength <= 1:
        raise ValueError("Invalid correction blend")
    model = copy.deepcopy(fitted)
    processed, diagnostics = model.transform(values.copy(), return_diagnostics=True)
    if np.shape(processed) != values.shape or not np.isfinite(processed).all():
        raise RuntimeError("Backend changed sample alignment, shape or finite values")
    result = values + strength * (np.asarray(processed) - values)
    delta = np.asarray(processed) - values
    diagnostics = dict(
        backend=diagnostics,
        strength=strength,
        modified_sample_fraction=float(np.mean(np.any(np.abs(delta) > 1e-12, axis=0))),
        relative_correction_rms=float(
            np.linalg.norm(result - values) / max(np.linalg.norm(values), 1e-30)
        ),
        initial_state_cloned=True,
    )
    return result, diagnostics


def compose(original, frontal, nonfrontal, frontal_indices):
    """Disjoint assembly once; both branches must have consumed original EEG."""
    original = np.asarray(original, float)
    ids = list(frontal_indices)
    other = [i for i in range(19) if i not in ids]
    if original.ndim != 2 or original.shape[0] != 19 or len(ids) != 7 or len(set(ids)) != 7:
        raise ValueError("Declared 7+12 montage required")
    if np.shape(frontal) != (7, original.shape[1]) or np.shape(nonfrontal) != (
        12,
        original.shape[1],
    ):
        raise ValueError("Regional output shape changed")
    output = original.copy()
    output[ids] = frontal
    output[other] = nonfrontal
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite regional output")
    return output
