"""Target-free two-EOG calibration with explicit reference baseline semantics.

These are linear nuisance estimates, not proof that an EOG-associated EEG
component is ocular. Callers own temporal calibration selection and gating.
No paired clean EEG is accepted by any fitting or prediction interface.
"""

import numpy as np


def _matrix(values, name, channels=None, minimum=2):
    array = np.asarray(values, dtype=np.float64)
    if (
        array.ndim != 2
        or array.shape[0] < 1
        or array.shape[1] < minimum
        or not np.isfinite(array).all()
        or (channels is not None and array.shape[0] != channels)
    ):
        raise ValueError(
            f"{name} must be finite channels x samples with at least {minimum} samples"
        )
    return array


def _finite_condition(matrix):
    value = float(np.linalg.cond(matrix))
    return value if np.isfinite(value) else None


def _weighted_fit(x, y, slices, weights, penalty):
    """Eliminate independent block intercepts at the current IRLS weights."""
    gram = np.zeros((2, 2))
    cross = np.zeros(2)
    total = float(weights.sum())
    intercepts = []
    for section in slices:
        w = weights[section]
        mass = float(w.sum())
        if mass <= 0:
            raise RuntimeError("Robust regression has an empty weighted block")
        xb, yb = x[section], y[section]
        xmean = (w @ xb) / mass
        ymean = float(w @ yb / mass)
        centered_x = xb - xmean
        centered_y = yb - ymean
        gram += centered_x.T @ (w[:, None] * centered_x)
        cross += centered_x.T @ (w * centered_y)
        intercepts.append((xmean, ymean))
    regularized = gram / total + penalty * np.eye(2)
    if np.linalg.matrix_rank(regularized) < 2:
        raise ValueError(
            "Reference design is rank deficient without sufficient ridge regularization"
        )
    beta = np.linalg.solve(regularized, cross / total)
    residual = np.empty(y.size)
    for section, (xmean, ymean) in zip(slices, intercepts):
        residual[section] = y[section] - ymean - (x[section] - xmean) @ beta
    return beta, residual, regularized


def fit_reference_regression(blocks, penalty=1e-3, robust=False):
    """Fit physical-unit C x 2 coefficients from dirty EEG/EOG blocks.

    Blocks are weighted by sample count. Their EEG/EOG offsets are independently
    removed for fitting only. EOG normalization uses pooled within-block RMS;
    ridge penalizes coefficients in these normalized units. Prediction uses the
    returned physical coefficients, never fitted EEG intercepts.

    robust=True enables channel-wise Huber IRLS. A dictionary may set
    max_iterations (50), tolerance (1e-8), and huber_delta (1.345). Block
    intercepts are re-eliminated under each iteration's weights, so independent
    block offsets do not bias robust fitting either. Convergence is reported,
    and an iteration-limited estimate is returned explicitly as such.
    """
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise ValueError("blocks must be a nonempty list of (EEG, EOG) pairs")
    cfg = dict(max_iterations=50, tolerance=1e-8, huber_delta=1.345)
    if isinstance(robust, dict):
        if set(robust) - set(cfg):
            raise ValueError("Unknown robust regression configuration")
        cfg.update(robust)
    elif not isinstance(robust, (bool, np.bool_)):
        raise ValueError("robust must be a bool or configuration dictionary")
    enabled = isinstance(robust, dict) or bool(robust)
    if (
        not np.isfinite(list(cfg.values())).all()
        or cfg["max_iterations"] < 1
        or int(cfg["max_iterations"]) != cfg["max_iterations"]
        or cfg["tolerance"] <= 0
        or cfg["huber_delta"] <= 0
    ):
        raise ValueError("Invalid robust regression stopping rule")
    cfg["max_iterations"] = int(cfg["max_iterations"])
    cfg["tolerance"] = float(cfg["tolerance"])
    cfg["huber_delta"] = float(cfg["huber_delta"])
    centered_eyes, centered_values, slices, counts = [], [], [], []
    reference_sum = np.zeros(2)
    channels, offset = None, 0
    for block in blocks:
        if not isinstance(block, (list, tuple)) or len(block) != 2:
            raise ValueError("Each block must be an (EEG, EOG) pair")
        values = _matrix(block[0], "EEG", channels=channels)
        eyes = _matrix(block[1], "EOG", channels=2)
        if values.shape[1] != eyes.shape[1]:
            raise ValueError("EEG and EOG sample counts must match in every block")
        channels = values.shape[0]
        count = values.shape[1]
        centered_eyes.append((eyes - eyes.mean(axis=1, keepdims=True)).T)
        centered_values.append((values - values.mean(axis=1, keepdims=True)).T)
        reference_sum += eyes.sum(axis=1)
        slices.append(slice(offset, offset + count))
        counts.append(count)
        offset += count
    x = np.concatenate(centered_eyes, axis=0)
    y = np.concatenate(centered_values, axis=0)
    scale = np.sqrt(np.mean(x**2, axis=0))
    if not np.isfinite(scale).all() or np.any(scale <= np.finfo(float).tiny):
        raise ValueError("Both EOG axes need nonzero finite within-block variance")
    x = x / scale
    gram = x.T @ x / offset
    rank = int(np.linalg.matrix_rank(gram))
    if penalty == 0 and rank < 2:
        raise ValueError("EOG design is rank deficient; use a positive ridge penalty")
    coefficients = np.empty((channels, 2))
    channel_diags = []
    for ch in range(channels):
        weights = np.ones(offset)
        beta, residual, regularized = _weighted_fit(x, y[:, ch], slices, weights, penalty)
        converged, iterations, scale_residual = not enabled, 0, 0.0
        if enabled:
            for iteration in range(cfg["max_iterations"]):
                median = np.median(residual)
                scale_residual = float(1.4826 * np.median(np.abs(residual - median)))
                if scale_residual <= np.finfo(float).eps * max(
                    float(np.sqrt(np.mean(y[:, ch] ** 2))), np.finfo(float).tiny
                ):
                    scale_residual = float(np.sqrt(np.mean(residual**2)))
                cutoff = cfg["huber_delta"] * scale_residual
                if cutoff == 0:
                    converged = True
                    break
                weights = np.minimum(
                    1.0, cutoff / np.maximum(np.abs(residual), np.finfo(float).tiny)
                )
                updated, residual, regularized = _weighted_fit(
                    x, y[:, ch], slices, weights, penalty
                )
                change = float(np.linalg.norm(updated - beta))
                relative_scale = max(
                    float(np.linalg.norm(beta)),
                    float(np.sqrt(np.mean(y[:, ch] ** 2))),
                    np.finfo(float).tiny,
                )
                beta = updated
                iterations = iteration + 1
                if change <= cfg["tolerance"] * relative_scale:
                    converged = True
                    break
        coefficients[ch] = beta / scale
        channel_diags.append(
            dict(
                channel=ch,
                converged=bool(converged),
                iterations=iterations,
                hit_iteration_limit=bool(enabled and not converged),
                residual_scale=float(scale_residual),
                effective_samples=float(weights.sum()),
                downweighted_samples=int(np.count_nonzero(weights < 1)),
                regularized_condition_number=_finite_condition(regularized),
            )
        )
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Reference regression produced nonfinite coefficients")
    model = dict(
        version=1,
        coefficients=coefficients.tolist(),
        channels=channels,
        reference_scale=scale.tolist(),
        calibration_reference_mean=(reference_sum / offset).tolist(),
        coefficient_units="EEG_units_per_EOG_unit",
        penalty=float(penalty),
        robust=bool(enabled),
    )
    diagnostics = dict(
        samples=offset,
        block_samples=counts,
        block_count=len(counts),
        centering="independent_block_intercepts_fit_only",
        reference_rank=rank,
        rank_deficient=bool(rank < 2),
        reference_condition_number=_finite_condition(gram),
        reference_scale=scale.tolist(),
        robust_config=cfg if enabled else None,
        channels=channel_diags,
        converged=all(d["converged"] for d in channel_diags),
        source="dirty_EEG_and_EOG_only",
        uses_clean_target=False,
    )
    return model, diagnostics


def predict_reference_artifact(eyes, model, baseline="window_mean", prefix_means=None):
    """Predict C x T artifact; no EEG intercept is ever subtracted.

    window_mean reproduces legacy centered-window reference behavior.
    prefix_mean uses explicitly supplied two-reference means. zero retains the
    complete EOG waveform, including its mean, for already high-pass EOG whose
    remaining DC represents a reconstructable ocular offset.
    """
    eyes = _matrix(eyes, "EOG", channels=2, minimum=1)
    coefficients = _matrix(model["coefficients"], "coefficients", minimum=2)
    if coefficients.shape[1] != 2:
        raise ValueError("Regression coefficients must have shape C x 2")
    if baseline == "window_mean":
        mean = eyes.mean(axis=1)
    elif baseline == "prefix_mean":
        mean = np.asarray(prefix_means, dtype=np.float64)
        if mean.shape not in {(2,), (2, 1)} or not np.isfinite(mean).all():
            raise ValueError("prefix_mean requires two supplied finite prefix_means")
        mean = mean.reshape(2)
    elif baseline == "zero":
        mean = np.zeros(2)
    else:
        raise ValueError("baseline must be window_mean, prefix_mean, or zero")
    artifact = coefficients @ (eyes - mean[:, None])
    if not np.isfinite(artifact).all():
        raise RuntimeError("Nonfinite regression artifact prediction")
    return artifact


def reference_associations(values, eyes):
    """Finite Pearson C x 2; constant EEG/EOG contributes zero evidence."""
    values = _matrix(values, "EEG")
    eyes = _matrix(eyes, "EOG", channels=2)
    if values.shape[1] != eyes.shape[1]:
        raise ValueError("EEG and EOG sample counts must match")
    # Pearson is invariant to positive row scaling. Scale first to avoid
    # overflow for finite arrays expressed in extreme physical units.
    value_scale = np.max(np.abs(values), axis=1, keepdims=True)
    eye_scale = np.max(np.abs(eyes), axis=1, keepdims=True)
    values = np.divide(values, value_scale, out=np.zeros_like(values), where=value_scale > 0)
    eyes = np.divide(eyes, eye_scale, out=np.zeros_like(eyes), where=eye_scale > 0)
    values = values - values.mean(axis=1, keepdims=True)
    eyes = eyes - eyes.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(values, axis=1)[:, None] * np.linalg.norm(eyes, axis=1)[None, :]
    correlations = np.divide(values @ eyes.T, norms, out=np.zeros_like(norms), where=norms > 0)
    return np.clip(correlations, -1.0, 1.0)


def association_gate(values, eyes, threshold, support_indices=None):
    """Shared support gate: max absolute EEG/EOG Pearson >= threshold."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Association threshold must be finite and within [0, 1]")
    correlations = reference_associations(values, eyes)
    if support_indices is not None:
        indices = np.asarray(support_indices)
        if (
            indices.ndim != 1
            or not indices.size
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or np.any(indices >= correlations.shape[0])
        ):
            raise ValueError("support_indices must be nonempty valid EEG channel indices")
        correlations = correlations[indices]
    return bool(np.max(np.abs(correlations)) >= threshold)
