"""Lean paired reconstruction anchor and optional dimensionless constraints."""

from __future__ import annotations

import torch
from .model import BANDS


def _cc(x, y):
    x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    xn, yn = torch.linalg.vector_norm(x, dim=-1), torch.linalg.vector_norm(y, dim=-1)
    valid = (xn > 0) & (yn > 0)
    # Normalize each vector before multiplying: a product-of-energies cutoff
    # would silently remove valid supervision when units change to volts.
    a = x / xn.clamp_min(1e-30)[..., None]
    b = y / yn.clamp_min(1e-30)[..., None]
    return (a * b).sum(-1).clamp(-1, 1), valid


def lean_terms(y, target, eyes, identity_output, probe_output, probe_baseline, probe):
    """B,C,T; identity output is F(S), both probe forwards use changed modes."""
    # Numerical floor, not machine epsilon: microvolt-to-volt conversion must
    # not change the dimensionless objective for a nondegenerate waveform.
    eps = 1e-30
    energy = target.square().sum().clamp_min(eps)
    reconstruction = (y - target).square().sum() / energy
    freq = torch.fft.rfftfreq(y.shape[-1], 1 / 200.0, device=y.device)
    error_fft = torch.fft.rfft(y - target, dim=-1)
    target_fft = torch.fft.rfft(target, dim=-1)
    # irfft fixes the exact waveform and phase convention of each band.
    band_terms = []
    for low, high in BANDS:
        keep = (freq >= low) & (freq < high)
        delta = torch.fft.irfft(error_fft * keep, n=y.shape[-1], dim=-1)
        reference = torch.fft.irfft(target_fft * keep, n=y.shape[-1], dim=-1)
        band_terms.append(
            delta.square().sum()
            / torch.maximum(reference.square().sum(), 0.01 * energy).clamp_min(eps)
        )
    after, valid_after = _cc(y[:, :, None], eyes[:, None])
    before, valid_before = _cc(target[:, :, None], eyes[:, None])
    valid = valid_after & valid_before
    eog = torch.where(
        valid, (after.abs() - before.abs()).relu().square(), 0.0
    ).sum() / valid.sum().clamp_min(1)
    identity = torch.log1p(
        (identity_output - target).square().sum() / (0.01**2 * energy).clamp_min(eps)
    )
    probe_term = (
        probe_output - probe_baseline - probe
    ).square().sum() / probe.square().sum().clamp_min(eps)
    return dict(
        reconstruction=reconstruction,
        band_waveform=torch.stack(band_terms).mean(),
        eog=eog,
        identity=identity,
        probe=probe_term,
    )


class LeanObjective:
    """Adaptive variant is disabled by default until its gradient preflight passes."""

    def __init__(self, adaptive=False, normalize_preservation=False):
        if adaptive and normalize_preservation:
            raise ValueError("Preservation-normalized fixed loss is not adaptive")
        self.adaptive = adaptive
        self.normalize_preservation = normalize_preservation
        self.multipliers = {key: 0.1 for key in ("eog", "identity", "probe")}
        self.ema = {key: 0.0 for key in self.multipliers}

    def __call__(self, terms, update=True):
        anchor = terms["reconstruction"] + 0.1 * terms["band_waveform"]
        if not self.adaptive:
            # The original fixed recipe remains an explicit matched control.
            # In this named variant, a 10% probe NRMSE and a 1% identity RMS
            # each have unit penalty input, using the unchanged gate margins.
            identity_scale = 0.6931471805599453 if self.normalize_preservation else 1.0
            probe_scale = 0.1**2 if self.normalize_preservation else 1.0
            return (
                anchor
                + 0.05 * terms["eog"]
                + 0.05 * terms["identity"] / identity_scale
                + 0.2 * terms["probe"] / probe_scale
            )
        # Each constraint is dimensionless and expressed relative to its margin.
        # log1p(1) is the identity objective at the declared 1% RMS margin.
        scales = {"eog": 0.005**2, "identity": 0.6931471805599453, "probe": 0.1**2}
        result = anchor
        for key, scale in scales.items():
            violation = terms[key] / scale - 1
            if update:
                self.ema[key] = 0.9 * self.ema[key] + 0.1 * float(violation.detach())
                self.multipliers[key] = min(
                    10.0, max(0.0, self.multipliers[key] + 0.01 * self.ema[key])
                )
            result = result + self.multipliers[key] * violation.relu()
        return result


def gradient_preflight():
    """Cheap control: a violated probe constraint must raise its multiplier."""
    theta = torch.tensor(0.5, requires_grad=True)
    objective = LeanObjective(adaptive=True)
    initial = dict(objective.multipliers)
    terms = dict(
        reconstruction=(1 - theta) ** 2,
        band_waveform=theta**2,
        eog=theta**2,
        identity=theta**2,
        probe=theta**2,
    )
    anchor = terms["reconstruction"] + 0.1 * terms["band_waveform"]
    anchor_gradient = torch.autograd.grad(anchor, theta, retain_graph=True)[0]
    loss = objective(terms)
    loss.backward()
    numerical = bool(
        torch.isfinite(theta.grad)
        and theta.grad.abs() > 0
        and objective.multipliers["probe"] > initial["probe"]
    )
    gradient_ratio = float(theta.grad.abs() / anchor_gradient.abs().clamp_min(1e-30))
    saturated = any(value >= 10 for value in objective.multipliers.values())
    admitted = numerical and gradient_ratio <= 100 and not saturated
    return dict(
        passed=admitted,
        numerical_control_passed=numerical,
        gradient=float(theta.grad),
        anchor_gradient=float(anchor_gradient),
        gradient_ratio=gradient_ratio,
        multiplier_saturated=saturated,
        multipliers=objective.multipliers,
        reason="admitted" if admitted else "adaptive_gradient_dominance_or_multiplier_saturation",
        scope="synthetic control; admission requires finite gradients, ratio <=100 and no immediate multiplier saturation; not empirical superiority",
    )
