"""Frozen-weight, runtime EOG-assisted selected-mode experimental correction.

Callers supply the same explicit frontal channel context to every arm. No clean
targets, condition labels, or fitted evaluator state enter this module. Reusing
historical weights with a modified projection is not evidence of usefulness.
Torch is imported only when the frozen neural frontend is used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


RIDGE = 1e-4


def _inputs(values, modes, eyes, valid):
    values = np.asarray(values, dtype=np.float64)
    modes = np.asarray(modes, dtype=np.float64)
    eyes = np.asarray(eyes, dtype=np.float64)
    valid = np.asarray(valid)
    if values.ndim != 2 or min(values.shape) < 1 or values.shape[1] < 2:
        raise ValueError("values must have shape (C,T), C>=1 and T>=2")
    channels, samples = values.shape
    if modes.shape != (channels, 3, samples):
        raise ValueError("modes must have shape (C,3,T)")
    if eyes.shape != (2, samples) or valid.shape != (channels,):
        raise ValueError("eyes must have shape (2,T) and valid shape (C,)")
    if not np.isin(valid, [False, True]).all():
        raise ValueError("valid must contain only boolean/0/1 values")
    if not np.isfinite(values).all() or not np.isfinite(eyes).all():
        raise ValueError("values and eyes must be finite")
    return values, modes, eyes, valid.astype(bool)


def _references(eyes):
    centered = eyes - eyes.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.sqrt(np.mean(centered**2, axis=-1, keepdims=True)), 1e-6)


def _correlations(waves, eyes):
    """Signed Pearson correlations; undefined constant/nonfinite rows stay NaN."""
    centered = waves - waves.mean(axis=-1, keepdims=True)
    refs = eyes - eyes.mean(axis=-1, keepdims=True)
    numerator = np.einsum("...t,at->...a", centered, refs)
    denominator = np.sqrt(np.sum(centered**2, axis=-1)[..., None] * np.sum(refs**2, axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(numerator / denominator, -1.0, 1.0)


def _fit(waves, references):
    centered = waves - waves.mean(axis=-1, keepdims=True)
    samples = waves.shape[-1]
    gram = references @ references.T / samples + RIDGE * np.eye(2)
    covariance = np.einsum("...t,at->...a", centered, references) / samples
    return np.linalg.solve(gram, covariance.reshape(-1, 2).T).T.reshape(*waves.shape[:-1], 2)


def apply_selected_mode_correction(values, modes, eyes, valid, tau, gains, gate):
    """Return (C,T) prediction and diagnostics using signed selected projections.

    ``gains`` is ungated (C,2); ``gate`` is one boolean support decision. Only
    finite valid modes with both defined correlations and max(abs(r)) >= tau
    contribute. The residual and unselected mode content remain in the input.
    """
    values, modes, eyes, valid = _inputs(values, modes, eyes, valid)
    if not np.isscalar(tau) or not np.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError("tau must be finite and in [0,1]")
    gains = np.asarray(gains, dtype=np.float64)
    if gains.shape != (values.shape[0], 2) or not np.isfinite(gains).all():
        raise ValueError("gains must be finite with shape (C,2)")
    if not isinstance(gate, (bool, np.bool_)):
        raise ValueError("gate must be a boolean applied exactly once")
    correlations = _correlations(modes, eyes)
    finite = np.isfinite(correlations).all(axis=-1) & np.isfinite(modes).all(axis=-1)
    associations = np.max(np.abs(correlations), axis=-1)
    selected = valid[:, None] & finite & (associations >= tau)
    references = _references(eyes)
    # Zero unselected modes before solving: NaNs in invalid decompositions must
    # never contaminate selected projections or exact passthrough channels.
    coefficients = _fit(np.where(selected[..., None], modes, 0.0), references)
    summed = coefficients.sum(axis=1)
    artifact = np.einsum("ca,at->ct", summed * gains, references)
    active = valid & selected.any(axis=1) & gate
    prediction = values.copy()
    prediction[active] -= artifact[active]
    residual = values - modes.sum(axis=1)
    diagnostics = dict(
        mode_threshold=float(tau),
        gate=bool(gate),
        mode_correlations=correlations,
        mode_associations=associations,
        mode_flags=selected,
        gains=gains.copy(),
        beta_coefficients=coefficients,
        residual_energy=np.sum(residual**2, axis=-1),
        selected_mode_count=int(selected.sum()),
        selected_channel_count=int(selected.any(axis=1).sum()),
        active_channel_count=int(active.sum()),
        invalid_channel_count=int((~valid).sum()),
        nonfinite_mode_count=int((~np.isfinite(modes).all(axis=-1)).sum()),
        undefined_correlation_mode_count=int((~np.isfinite(correlations).all(axis=-1)).sum()),
        ridge=RIDGE,
        covariance_denominator=values.shape[-1],
        residual_fitted=False,
    )
    return prediction, diagnostics


def load_frozen(checkpoint, expected_sha256):
    """Verify checkpoint bytes before importing Torch or loading pinned weights."""
    checkpoint = Path(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not isinstance(expected_sha256, str) or digest != expected_sha256.lower():
        raise ValueError("Historical checkpoint SHA256 differs")
    import torch
    from .historical_model import EOGContextGainStudent

    model = EOGContextGainStudent()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    teacher = FrozenSelectedModeTeacher(model)
    teacher.checkpoint_sha256 = digest
    return teacher


class FrozenSelectedModeTeacher:
    """Matched frontal arms using the unchanged historical 17-feature model.

    ``predict`` returns ``(predictions, diagnostics)``. All five predictions have
    shape (C,T). C is the caller's explicit frontal context; no montage guessing
    or row selection happens here. Legacy region flags remain unknown (3).
    """

    def __init__(self, model):
        from .historical_model import EOGContextGainStudent

        if type(model) is not EOGContextGainStudent:
            raise TypeError("Expected the pinned EOGContextGainStudent architecture")
        if sum(parameter.numel() for parameter in model.parameters()) != 2499:
            raise ValueError("Historical model must contain 2499 parameters")
        self.model = model.cpu().eval()
        self.model.requires_grad_(False)
        self.model.inference_gate_mode = "hard"
        self.model.inference_gate_offset = 0.0
        self.checkpoint_sha256 = None

    def predict(self, values, modes, eyes, valid, threshold):
        """Infer all arms solely from contaminated EEG, VMD, and measured EOG."""
        import torch

        values, modes, eyes, valid = _inputs(values, modes, eyes, valid)
        if not np.isfinite(modes[valid]).all():
            raise ValueError("Valid neural-context decompositions must be finite")
        raw = torch.as_tensor(values.astype(np.float32))[None]
        decomposed = torch.as_tensor(np.where(valid[:, None, None], modes, 0.0).astype(np.float32))[
            None
        ]
        refs = torch.as_tensor(eyes.astype(np.float32))[None]
        observed = torch.as_tensor(valid)[None]
        regions = torch.full(observed.shape, 3, dtype=torch.long)
        captured = []

        def capture(module, arguments, result):
            captured.append((arguments[0].detach(), result.detach()))

        hook = self.model.gains.register_forward_hook(capture)
        self.model.eval()
        try:
            with torch.inference_mode():
                output = self.model(raw, decomposed, refs, observed, regions)
        finally:
            hook.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one historical MLP forward")
        features, logits = captured[0]
        gains = (2 * torch.tanh(logits))[0].cpu().numpy()
        evidence = features[0, 0, -2:]
        support_threshold = 0.1 + 0.8 * torch.sigmoid(self.model.threshold_logit.detach())
        gate = bool((evidence.max() >= support_threshold).item())
        unit, diagnostics = apply_selected_mode_correction(
            values, modes, eyes, valid, threshold, np.ones_like(gains), gate
        )
        modified, gain_diagnostics = apply_selected_mode_correction(
            values, modes, eyes, valid, threshold, gains, gate
        )
        references = _references(eyes)
        raw_coefficients = _fit(values, references)
        # Direct regression does not depend on successful VMD. Keeping this
        # control independent avoids penalizing it for another method's failure.
        direct = values - raw_coefficients @ references
        historical = output["cleaned"][0].cpu().numpy().astype(np.float64)
        historical[~valid] = values[~valid]
        predictions = dict(
            identity=values.copy(),
            direct_eog_regression=direct,
            historical_original=historical,
            selected_mode_unit=unit,
            selected_mode_historical=modified,
        )
        if not all(np.isfinite(prediction).all() for prediction in predictions.values()):
            raise RuntimeError("Nonfinite frozen-teacher prediction")
        diagnostics.update(
            gains=gains,
            beta_coefficients=gain_diagnostics["beta_coefficients"],
            raw_beta_coefficients=raw_coefficients,
            raw_correlations=_correlations(values, eyes),
            q=gate,
            support_threshold=float(support_threshold),
            support_evidence=evidence.cpu().numpy(),
            legacy_region_code=3,
            context_channel_count=values.shape[0],
            parameter_count=2499,
            checkpoint_sha256=self.checkpoint_sha256,
            frozen_weights=True,
            method="historical weights with modified selected-mode EOG projection",
        )
        return predictions, diagnostics
