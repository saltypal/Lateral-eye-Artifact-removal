"""EEG-only ASR calibration. No eye references or paired targets accepted."""

import time
from importlib.metadata import version
import numpy as np
from .nonreg_asr import longest_interval, transform_nonfrontal_asr


def fit(prefix, recipe, fs=200):
    from mne_denoise.asr import ASR

    x = np.asarray(prefix, float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Require finite EEG channels x samples")
    if version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited ASR version")
    policy = recipe.get("calibration", "automatic")
    start, stop = 0, x.shape[-1]
    if policy == "quiet_contiguous":
        # Rank fixed-duration blocks by robust, channel-standardized EEG amplitude.
        length = int(round(max(2.0, recipe.get("minimum_calibration_s", 2.0)) * fs))
        if length > x.shape[-1]:
            raise ValueError("Prefix shorter than calibration minimum")
        center = np.median(x, axis=1, keepdims=True)
        scale = 1.4826 * np.median(np.abs(x - center), axis=1, keepdims=True)
        scale = np.maximum(scale, np.finfo(float).eps * np.maximum(1, np.max(np.abs(x))))
        power = np.mean(((x - center) / scale) ** 2, axis=0)
        score = np.convolve(power, np.ones(length) / length, mode="valid")
        start = int(np.argmin(score))
        stop = start + length
    elif policy != "automatic":
        raise ValueError("Unknown calibration policy")
    started = time.perf_counter()
    model = ASR(
        sfreq=fs,
        cutoff=float(recipe["cutoff"]),
        window_length=0.5,
        max_dims=float(recipe.get("max_dims", 0.33)),
        method=recipe["family"],
        calibration="manual" if policy == "quiet_contiguous" else "auto",
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    calibration = x[:, start:stop]
    model.fit(calibration)
    info = model.calibration_info_
    mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if mask is None or np.shape(mask) != (calibration.shape[-1],):
        raise RuntimeError("Missing ASR retained-sample mask")
    retained = calibration[:, np.asarray(mask, bool)]
    rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(axis=1, keepdims=True)))
        if retained.size
        else 0
    )
    if retained.shape[-1] < 2 * fs or rank < x.shape[0]:
        raise RuntimeError("Insufficient retained calibration duration or rank")
    return model, dict(
        fit_seconds=time.perf_counter() - started,
        selected_start=start,
        selected_stop=stop,
        retained_seconds=retained.shape[-1] / fs,
        rank=rank,
        runtime_inputs="EEG only",
        policy=policy,
    )


def transform(values, state):
    return transform_nonfrontal_asr(state, values)
