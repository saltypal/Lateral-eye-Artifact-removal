"""Shared generator-objective API for the frontal VMD-guided GAN.

Implements the loss groups fixed by ``final_methodology_20261108/METHODOLOGY.md``
(sections 4 and 5): signed per-channel reconstruction, phase-preserving band
waveform error, target-relative regularized EOG projection of the residual,
clean identity, differential neural probes, individually matched VMD modes and
remainder, smoothed Higuchi slope matching, differentiable Welch spectral
entropy matching and the generator side of the conditional hinge objective.
This module is mathematics and tensor plumbing only: it does not load data, run
VMD, validate label caches or decide stage schedules.

Fixed shape contract (batch size free)
--------------------------------------
``prediction, target, raw, identity_output, probe_output, probe_baseline, probe``
    B x 7 x T float tensors; T = 1024 is the scored interval and the fixed
    Welch convention requires at least 256 samples.
``mode_prediction, mode_targets``
    B x 7 x 4 x T -- three deterministically ordered VMD modes plus the
    retained remainder.
``eyes``
    B x 2 x T -- measured HEOG then VEOG.
``channel_mask, mode_valid``
    B x 7 -- Boolean availability; ``None`` means everything valid.

Return value
------------
Ordered dict with ``total`` plus one scalar tensor per weight name
(``reconstruction, band, ocular, identity, probe, vmd, higuchi,
spectral_entropy, adversarial``).  Components are the unweighted mathematical
losses; ``total`` equals ``sum(weights[name] * components[name])``.

Optional branches
----------------
Absent optional inputs contribute a scalar zero that stays connected to
``prediction``'s autograd graph (``prediction.sum() * 0``), so
``total.backward()`` always works and gradients stay finite.  Nominal training
must nevertheless require the mandatory VMD and EOG branches; this function
deliberately does not decide training policy.

Numerical conventions
---------------------
* Reconstruction / identity / probe: signed per-channel waveform squared error
  divided by the corresponding per-channel energy, floored at ``1e-6`` times
  the mean per-channel energy of the block, with an explicit ``1.0`` fallback
  when the whole block has zero energy.  Availability masks exclude channels
  from numerators, denominators and the final masked mean.
* Band error: the project bands 0.5-4, 4-8, 8-12, 12-30 and 30-40 Hz compared
  as band-limited waveforms (real FFT mask + inverse FFT), so phase and sign
  errors are penalized; each band is normalized by
  ``max(band target energy, 0.01 x channel energy)`` with the block floor.
* Ocular: ridge-regularized projection of the residual ``prediction - target``
  onto the centered measured-EOG subspace (ridge = ``1e-6`` times the mean
  eigen-scale of the EOG Gram matrix), normalized by target energy.  It
  penalizes residual EOG structure only: a perfect prediction whose target
  legitimately correlates with EOG scores zero, so the term never forces all
  EEG-EOG correlation to zero.  Degenerate (constant or zero) EOG yields a
  zero contribution instead of a singular solve.
* VMD: individually ordered mode/remainder MSE with detached bounded weights
  ``w_k = 1 + max(|rho_H|, |rho_V|)`` in ``[1, 2]`` for the three modes and
  ``w = 1`` for the remainder (undefined correlations fall back to the baseline
  weight 1), divided by ``4 x`` observed-channel per-sample energy with the
  block floor.  Observed energy comes from ``raw`` when given, else from
  ``target``.  Permutation of the mode axis is penalized even though the sum
  is unchanged; there is no sum-to-input constraint.
* Higuchi: smoothed log-length slope, kmax 10, ``k^2`` convention, per-channel
  scale-aware smoothing ``delta = 1e-6 x centered RMS`` with an underflow-safe
  floor; exactly constant channels report slope 0 instead of NaN.
* Spectral entropy: differentiable Welch (segment 256, overlap 128, periodic
  Hann, per-segment demeaning, 0.5-40 Hz inclusive, entropy normalized by the
  natural log of the bin count) with a relative ``1e-12``-of-maximum-bin power
  stabilizer; zero-power channels return the stabilized finite value, while
  ``evaluation.py`` reports such windows as undefined instead.
* Adversarial: ``-mean(adversarial_logits)``.

Weights default to the supervised recipe (reconstruction 1, band 0.1, and 1
for ocular/identity/probe/vmd) with ``higuchi``, ``spectral_entropy`` and
``adversarial`` at zero: the weak complexity and adversarial regularizers must
be enabled explicitly by the staged run configuration (METHODOLOGY.md
section 6).  Negative or non-finite weights are rejected so complexity can
never be maximized through a weight.

Nonfinite samples are replaced by zero magnitude so one bad sample cannot
poison an entire optimization step; upstream batch and label validation remain
the trainer's responsibility.  Magnitudes large enough to overflow intermediate
float32 squares are outside this objective's scope.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

__all__ = [
    "BANDS_HZ",
    "DEFAULT_WEIGHTS",
    "FRONTAL_CHANNELS",
    "WEIGHT_NAMES",
    "compute_generator_losses",
    "discriminator_hinge",
    "higuchi_proxy",
    "mode_association_weights",
    "spectral_entropy_proxy",
]

FRONTAL_CHANNELS = 7
MODE_COMPONENTS = 4  # three VMD modes plus the retained remainder
EYE_CHANNELS = 2
MIN_WELCH_SAMPLES = 256
WELCH_SEGMENT = 256
WELCH_OVERLAP = 128
HIGUCHI_KMAX = 10
HIGUCHI_DELTA = 1e-6
BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 40.0))
ENTROPY_BAND_HZ = (0.5, 40.0)

#: Supervised-stage defaults; weak complexity/adversarial terms stay off until
#: the staged run configuration enables them explicitly.
DEFAULT_WEIGHTS: dict[str, float] = {
    "reconstruction": 1.0,
    "band": 0.1,
    "ocular": 1.0,
    "identity": 1.0,
    "probe": 1.0,
    "vmd": 1.0,
    "higuchi": 0.0,
    "spectral_entropy": 0.0,
    "adversarial": 0.0,
}
WEIGHT_NAMES = tuple(DEFAULT_WEIGHTS)


def _finite(value: torch.Tensor) -> torch.Tensor:
    """Replace nonfinite samples with zero magnitude (keeps the graph)."""
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _graph_zero(reference: torch.Tensor) -> torch.Tensor:
    """Scalar zero connected to ``reference``'s autograd graph."""
    return reference.sum() * 0.0


def _target_contract(target: torch.Tensor) -> torch.Size:
    if not isinstance(target, torch.Tensor):
        raise ValueError(f"target must be a torch.Tensor, got {type(target).__name__}")
    if target.ndim != 3:
        raise ValueError(f"target must be B x 7 x T, got shape {tuple(target.shape)}")
    _, channels, samples = target.shape
    if channels != FRONTAL_CHANNELS:
        raise ValueError(f"expected {FRONTAL_CHANNELS} frontal channels, got {channels}")
    if samples < MIN_WELCH_SAMPLES:
        raise ValueError(
            f"expected at least {MIN_WELCH_SAMPLES} samples for the fixed Welch "
            f"convention, got {samples}"
        )
    if not target.is_floating_point():
        raise ValueError(f"target must be floating point, got {target.dtype}")
    return target.shape


def _wave(
    name: str,
    value: torch.Tensor,
    shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")
    if value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if value.device != device:
        raise ValueError(f"{name} must be on device {device}, got {value.device}")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be floating point, got {value.dtype}")
    return _finite(value)


def _mask(
    name: str,
    mask: torch.Tensor | None,
    shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(mask).__name__}")
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(mask.shape)}")
    if mask.device != device:
        raise ValueError(f"{name} must be on device {device}, got {mask.device}")
    return mask.to(dtype=torch.bool)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over masked (batch, channel) entries; empty masks yield zero."""
    weight = mask.to(dtype=values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1.0)


def _global_energy(energy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean per-channel energy of the block, shape (B, 1)."""
    weight = mask.to(dtype=energy.dtype)
    return (energy * weight).sum(-1, keepdim=True) / weight.sum(-1, keepdim=True).clamp_min(1.0)


def _denominator(local: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """``max(local, 1e-6 * block scale)`` with a finite zero-block fallback.

    The floor is relative to the block scale, so uniform unit rescaling leaves
    every normalized error unchanged.  When the whole block has zero energy the
    denominator falls back to 1.0, keeping the value finite for degenerate but
    badly labelled batches (the trainer must reject those labels upstream).
    """
    floor = 1e-6 * global_scale
    return torch.where(
        global_scale > 0, torch.maximum(local, floor), torch.ones_like(local)
    )


def _reconstruction(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    error = (prediction - target).square().sum(-1)
    energy = target.square().sum(-1)
    per_channel = error / _denominator(energy, _global_energy(energy, mask))
    return _masked_mean(per_channel, mask)


def _band_waveform(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, fs: float
) -> torch.Tensor:
    samples = prediction.shape[-1]
    frequency = torch.fft.rfftfreq(
        samples, 1.0 / fs, dtype=prediction.dtype, device=prediction.device
    )
    error_fft = torch.fft.rfft(prediction - target, dim=-1)
    target_fft = torch.fft.rfft(target, dim=-1)
    energy = target.square().sum(-1)
    global_energy = _global_energy(energy, mask)
    terms = []
    for low, high in BANDS_HZ:
        keep = (frequency >= low) & (frequency < high)
        # The inverse transform fixes the exact waveform and phase convention.
        band_error = torch.fft.irfft(error_fft * keep, n=samples, dim=-1).square().sum(-1)
        band_target = torch.fft.irfft(target_fft * keep, n=samples, dim=-1).square().sum(-1)
        local = torch.maximum(band_target, 0.01 * energy)
        terms.append(band_error / _denominator(local, global_energy))
    return _masked_mean(torch.stack(terms, 0).mean(0), mask)


def _ocular(
    prediction: torch.Tensor,
    target: torch.Tensor,
    eyes: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Regularized projection of the residual onto centered measured EOG."""
    residual = prediction - target
    centered = eyes - eyes.mean(-1, keepdim=True)
    gram = centered @ centered.transpose(-1, -2)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    # Relative ridge keeps the projection unit-invariant; the absolute floor
    # only matters for an all-zero EOG block, whose right-hand side is zero, so
    # the (degenerate) solve still returns a zero projection.
    ridge = (1e-6 * scale).clamp_min(torch.finfo(eyes.dtype).tiny)
    identity = torch.eye(2, dtype=eyes.dtype, device=eyes.device)
    system = gram + ridge[..., None, None] * identity
    right_hand_side = centered @ residual.transpose(-1, -2)
    coefficient = torch.linalg.solve(system, right_hand_side)
    projected = centered.transpose(-1, -2) @ coefficient
    projected_energy = projected.square().sum(1)
    target_energy = target.square().sum(-1)
    per_channel = projected_energy / _denominator(
        target_energy, _global_energy(target_energy, mask)
    )
    return _masked_mean(per_channel, mask)


def _identity(
    identity_output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    error = (identity_output - target).square().sum(-1)
    energy = target.square().sum(-1)
    per_channel = error / _denominator(energy, _global_energy(energy, mask))
    return _masked_mean(per_channel, mask)


def _probe(
    probe_output: torch.Tensor,
    probe_baseline: torch.Tensor,
    probe: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    response = probe_output - probe_baseline
    error = (response - probe).square().sum(-1)
    energy = probe.square().sum(-1)
    per_channel = error / _denominator(energy, _global_energy(energy, mask))
    return _masked_mean(per_channel, mask)


def mode_association_weights(
    mode_targets: torch.Tensor, eyes: torch.Tensor | None
) -> torch.Tensor:
    """Bounded detached EOG-association weights, shape B x 7 x 4.

    ``w_k = 1 + max(|rho_H,k|, |rho_V,k|)`` in ``[1, 2]`` for the three modes,
    ``1`` for the retained remainder.  Undefined correlations (constant mode or
    constant EOG) fall back to the baseline weight 1; no label is invented.
    The result never carries a gradient: it is computed under ``no_grad``.
    """
    batch, channels, components, _ = mode_targets.shape
    weights = torch.ones(
        batch, channels, components, dtype=mode_targets.dtype, device=mode_targets.device
    )
    if eyes is None:
        return weights
    with torch.no_grad():
        modes = mode_targets[:, :, : MODE_COMPONENTS - 1, :]
        centered_modes = modes - modes.mean(-1, keepdim=True)
        centered_eyes = eyes - eyes.mean(-1, keepdim=True)
        mode_energy = centered_modes.square().sum(-1)
        eye_energy = centered_eyes.square().sum(-1)
        inner = torch.einsum("bckt,bht->bckh", centered_modes, centered_eyes)
        denominator = (
            mode_energy[..., None].clamp_min(0).sqrt()
            * eye_energy[:, None, None, :].clamp_min(0).sqrt()
        )
        safe = denominator.clamp_min(torch.finfo(mode_targets.dtype).tiny)
        correlation = torch.where(denominator > 0, inner / safe, torch.zeros_like(inner))
        correlation = correlation.clamp(-1.0, 1.0)
        weights[..., : MODE_COMPONENTS - 1] = 1.0 + correlation.abs().amax(-1)
    return weights


def _vmd(
    mode_prediction: torch.Tensor,
    mode_targets: torch.Tensor,
    observed: torch.Tensor,
    eyes: torch.Tensor | None,
    mask: torch.Tensor,
    mode_valid: torch.Tensor,
) -> torch.Tensor:
    valid = mask & mode_valid
    squared_error = (mode_prediction - mode_targets).square().mean(-1)
    association = mode_association_weights(mode_targets, eyes)
    weighted = (association * squared_error).sum(-1)
    observed_energy = observed.square().mean(-1)
    scale = _global_energy(observed_energy, valid)
    per_channel = weighted / (4.0 * _denominator(observed_energy, scale))
    return _masked_mean(per_channel, valid)


def higuchi_proxy(wave: torch.Tensor, kmax: int = HIGUCHI_KMAX) -> torch.Tensor:
    """Smoothed differentiable Higuchi log-length slope; B x C x T -> B x C.

    Follows the exact ``k^2`` length convention of METHODOLOGY.md section 5:
    ``L_m(k) = (N-1) sum_i soft|d_i| / (n_mk k^2)``, ``L(k) = mean_m L_m(k)``,
    slope of ``log L(k)`` against ``log(1/k)``.  Absolute differences are
    replaced by ``sqrt(d^2 + delta^2) - delta`` with a per-channel
    scale-aware ``delta = 1e-6 x centered RMS`` (unit-equivariant) floored at
    ``sqrt(float dtype tiny)`` so squaring cannot underflow and the gradient at
    ``d = 0`` stays finite.  Exactly constant channels return slope 0; the
    smoothed value is a proxy and is never relabelled as the exact estimator.
    """
    if kmax < 2:
        raise ValueError(f"kmax must be at least 2, got {kmax}")
    samples = wave.shape[-1]
    if samples < 2 * kmax:
        raise ValueError(f"wave must have at least {2 * kmax} samples for kmax={kmax}")
    finfo = torch.finfo(wave.dtype)
    delta_floor = finfo.tiny**0.5
    centered = wave - wave.mean(-1, keepdim=True)
    variance = centered.square().mean(-1)
    constant = variance <= 0
    # Clamping before the square root keeps its gradient finite at zero
    # (sqrt'(0) = inf would poison constant channels with NaN); the floor is
    # far below any real scale, so no measurable value changes.
    scale = variance.clamp_min(delta_floor**2).sqrt()
    delta = (HIGUCHI_DELTA * scale).clamp_min(delta_floor)
    lengths = []
    for k in range(1, kmax + 1):
        curves = []
        for offset in range(k):
            sequence = wave[..., offset::k]
            differences = sequence[..., 1:] - sequence[..., :-1]
            soft = (differences.square() + delta[..., None] ** 2).sqrt() - delta[..., None]
            curves.append(
                soft.sum(-1)
                * (samples - 1)
                / ((sequence.shape[-1] - 1) * k * k)
            )
        lengths.append(torch.stack(curves, 0).mean(0))
    stacked = torch.stack(lengths, -1)
    floor = (scale * 1e-24).clamp_min(delta_floor)
    log_lengths = stacked.clamp_min(floor[..., None]).log()
    # A constant channel has no defined slope; forcing zero keeps the value
    # finite and its gradient non-NaN instead of inventing structure.
    log_lengths = torch.where(constant[..., None], torch.zeros_like(log_lengths), log_lengths)
    axis = (1.0 / torch.arange(1, kmax + 1, dtype=wave.dtype, device=wave.device)).log()
    axis = axis - axis.mean()
    return (log_lengths * axis).sum(-1) / axis.square().sum()


def spectral_entropy_proxy(wave: torch.Tensor, fs: float) -> torch.Tensor:
    """Differentiable normalized Welch spectral entropy; B x C x T -> B x C.

    Matches the exact saved convention: segment 256, overlap 128, periodic
    Hann window, per-segment demeaning, 0.5-40 Hz inclusive, entropy normalized
    by the log of the in-band bin count.  Power is stabilized with
    ``1e-12 x maximum bin`` so zero-power (constant) channels return the finite
    stabilized value instead of NaN; ``evaluation.py`` reports those windows as
    undefined measurements rather than successful entropy values.
    """
    frames = wave.unfold(-1, WELCH_SEGMENT, WELCH_OVERLAP)
    frames = frames - frames.mean(-1, keepdim=True)
    window = torch.hann_window(
        WELCH_SEGMENT, periodic=True, dtype=wave.dtype, device=wave.device
    )
    power = torch.fft.rfft(frames * window, dim=-1).abs().square().mean(-2)
    frequency = torch.fft.rfftfreq(
        WELCH_SEGMENT, 1.0 / fs, dtype=wave.dtype, device=wave.device
    )
    keep = (frequency >= ENTROPY_BAND_HZ[0]) & (frequency <= ENTROPY_BAND_HZ[1])
    if int(keep.sum()) < 2:
        raise ValueError(
            f"sample rate {fs} leaves fewer than two bins in {ENTROPY_BAND_HZ} Hz"
        )
    power = power[..., keep]
    stabilizer = (1e-12 * power.max(-1, keepdim=True).values).clamp_min(
        torch.finfo(wave.dtype).tiny
    )
    probability = (power + stabilizer) / (power + stabilizer).sum(-1, keepdim=True)
    return -(probability * probability.log()).sum(-1) / math.log(power.shape[-1])


def discriminator_hinge(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Conditional hinge discriminator loss ``relu(1-D_real) + relu(1+D_fake)``.

    Correct signs per METHODOLOGY.md section 4; scalar mean over all logits.
    Nonfinite logits are treated as zero magnitude, consistent with the
    generator objective (upstream training must validate them).
    """
    real = _finite(torch.as_tensor(real_logits))
    fake = _finite(torch.as_tensor(fake_logits))
    return torch.relu(1.0 - real).mean() + torch.relu(1.0 + fake).mean()


def _resolve_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is None:
        return dict(DEFAULT_WEIGHTS)
    if not isinstance(weights, Mapping):
        raise ValueError(f"weights must be a mapping, got {type(weights).__name__}")
    unknown = sorted(set(weights) - set(DEFAULT_WEIGHTS))
    if unknown:
        raise ValueError(f"unknown weight names {unknown}; expected {list(WEIGHT_NAMES)}")
    resolved = dict(DEFAULT_WEIGHTS)
    for name, value in weights.items():
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"weight {name} must be finite and nonnegative, got {value!r}")
        resolved[name] = number
    return resolved


def _validate_fs(fs: float) -> float:
    if isinstance(fs, bool) or not isinstance(fs, (int, float)):
        raise ValueError(f"fs must be a positive finite number, got {fs!r}")
    fs = float(fs)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be a positive finite number, got {fs!r}")
    return fs


def compute_generator_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    raw: torch.Tensor | None = None,
    identity_output: torch.Tensor | None = None,
    probe_output: torch.Tensor | None = None,
    probe_baseline: torch.Tensor | None = None,
    probe: torch.Tensor | None = None,
    mode_prediction: torch.Tensor | None = None,
    mode_targets: torch.Tensor | None = None,
    eyes: torch.Tensor | None = None,
    channel_mask: torch.Tensor | None = None,
    mode_valid: torch.Tensor | None = None,
    adversarial_logits: torch.Tensor | None = None,
    weights: Mapping[str, float] | None = None,
    fs: float = 200,
) -> dict[str, torch.Tensor]:
    """Return ``total`` plus every named generator loss component as scalars.

    Components are unweighted; ``total`` is the weighted sum.  Missing optional
    branches return graph-connected zeros.  See the module docstring for the
    shape contract and exact conventions.
    """
    fs = _validate_fs(fs)
    shape = _target_contract(target)
    dtype, device = target.dtype, target.device
    target = _wave("target", target, shape, dtype, device)
    prediction = _wave("prediction", prediction, shape, dtype, device)
    channel_mask = _mask("channel_mask", channel_mask, shape[:2], device)
    mode_valid = _mask("mode_valid", mode_valid, shape[:2], device)

    if raw is not None:
        raw = _wave("raw", raw, shape, dtype, device)
    if identity_output is not None:
        identity_output = _wave("identity_output", identity_output, shape, dtype, device)

    probe_branches = (probe_output, probe_baseline, probe)
    provided = sum(value is not None for value in probe_branches)
    if provided not in (0, 3):
        raise ValueError("probe_output, probe_baseline and probe must be provided together")
    if provided == 3:
        probe_output = _wave("probe_output", probe_output, shape, dtype, device)
        probe_baseline = _wave("probe_baseline", probe_baseline, shape, dtype, device)
        probe = _wave("probe", probe, shape, dtype, device)

    mode_shape = torch.Size([shape[0], FRONTAL_CHANNELS, MODE_COMPONENTS, shape[2]])
    if (mode_prediction is None) != (mode_targets is None):
        raise ValueError("mode_prediction and mode_targets must be provided together")
    if mode_prediction is not None:
        mode_prediction = _wave("mode_prediction", mode_prediction, mode_shape, dtype, device)
        mode_targets = _wave("mode_targets", mode_targets, mode_shape, dtype, device)

    eye_shape = torch.Size([shape[0], EYE_CHANNELS, shape[2]])
    if eyes is not None:
        eyes = _wave("eyes", eyes, eye_shape, dtype, device)

    resolved = _resolve_weights(weights)
    zero = _graph_zero(prediction)
    observed = raw if raw is not None else target

    components: dict[str, torch.Tensor] = {}
    components["reconstruction"] = _reconstruction(prediction, target, channel_mask)
    components["band"] = _band_waveform(prediction, target, channel_mask, fs)
    components["ocular"] = (
        _ocular(prediction, target, eyes, channel_mask) if eyes is not None else zero
    )
    components["identity"] = (
        _identity(identity_output, target, channel_mask)
        if identity_output is not None
        else zero
    )
    components["probe"] = (
        _probe(probe_output, probe_baseline, probe, channel_mask)
        if probe is not None
        else zero
    )
    components["vmd"] = (
        _vmd(mode_prediction, mode_targets, observed, eyes, channel_mask, mode_valid)
        if mode_prediction is not None
        else zero
    )
    higuchi_error = higuchi_proxy(prediction) - higuchi_proxy(target)
    components["higuchi"] = _masked_mean(higuchi_error.square(), channel_mask)
    entropy_error = spectral_entropy_proxy(prediction, fs) - spectral_entropy_proxy(target, fs)
    components["spectral_entropy"] = _masked_mean(entropy_error.square(), channel_mask)
    components["adversarial"] = (
        -_finite(torch.as_tensor(adversarial_logits)).mean()
        if adversarial_logits is not None
        else zero
    )

    total = torch.zeros((), dtype=dtype, device=device)
    for name in WEIGHT_NAMES:
        total = total + resolved[name] * components[name]
    return {"total": total, **{name: components[name] for name in WEIGHT_NAMES}}
