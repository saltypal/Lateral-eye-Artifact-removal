"""Differentiable reference losses; EOG never enters the inference model.

All energies reduce time first and then average valid example/channel ratios.
Undefined correlation pairs are omitted, not represented as zero correlation.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

BANDS = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 40.0))


@dataclass(frozen=True)
class LossWeights:
    reconstruction: float = 1.0
    snr: float = 0.1
    clean_cc: float = 0.05
    eog: float = 0.05
    band_waveform: float = 0.1
    spectral: float = 0.05
    covariance: float = 0.01
    identity: float = 0.2
    probe: float = 0.2


def _mask(mask, shape, device):
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    value = torch.as_tensor(mask, dtype=torch.bool, device=device)
    if value.ndim == 1:
        # Example masks and channel masks are expanded by the caller explicitly.
        value = value[:, None]
    try:
        return value.expand(shape)
    except RuntimeError as exc:
        raise ValueError(f"Mask cannot expand to {shape}") from exc


def _mean(values, valid):
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.sum().clamp_min(1)


def _correlation(left, right):
    a = left - left.mean(-1, keepdim=True)
    b = right - right.mean(-1, keepdim=True)
    aa, bb = a.square().sum(-1), b.square().sum(-1)
    valid = (aa > 1e-20) & (bb > 1e-20)
    denominator = (aa * bb).clamp_min(1e-30).sqrt()
    return ((a * b).sum(-1) / denominator).clamp(-1, 1), valid


def probe_error(prediction, baseline, probe, channel_mask=None):
    """Return normalized signal-addition error; both predictions retain gradients."""
    if prediction.shape != baseline.shape or prediction.shape != probe.shape:
        raise ValueError("Probe, prediction and baseline must have matching B,C,T shapes")
    if channel_mask is not None and torch.as_tensor(channel_mask).ndim == 1:
        channel_mask = torch.as_tensor(channel_mask, device=probe.device)[None, :]
    valid = _mask(channel_mask, probe.shape[:2], probe.device)
    energy = probe.square().sum(-1)
    valid = valid & (energy > 1e-20)
    discrepancy = (prediction - baseline - probe).square().sum(-1)
    return _mean(discrepancy / energy.clamp_min(1e-20), valid)


def auxiliary_eog_loss(prediction, measured, axis_mask=None):
    """Supervise dimensionless ocular waveforms; measured EOG is a label only.

    Standardization uses the labelled scored interval. It never normalizes EEG
    input or participates in the runtime model. Missing/constant axes are masked.
    """
    if prediction.shape != measured.shape or prediction.ndim != 3:
        raise ValueError("Auxiliary EOG tensors must have matching B,A,T shapes")
    if not torch.isfinite(prediction).all():
        raise ValueError("Auxiliary prediction must be finite")
    if axis_mask is not None and torch.as_tensor(axis_mask).ndim == 1:
        axis_mask = torch.as_tensor(axis_mask, device=prediction.device)[None, :]
    available = _mask(axis_mask, prediction.shape[:2], prediction.device)
    if not torch.isfinite(measured[available]).all():
        raise ValueError("Available measured EOG must be finite")
    safe = torch.where(available[..., None], measured, torch.zeros_like(measured))
    centered = safe - safe.mean(-1, keepdim=True)
    energy = centered.square().mean(-1)
    valid = available & (energy > 1e-20)
    target = centered / energy.clamp_min(1e-20).sqrt()[..., None]
    error = (prediction - target).square().mean(-1)
    cc, defined = _correlation(prediction, target)
    return _mean(error, valid) + 0.25 * _mean(1.0 - cc, valid & defined)


class RetentionLoss(nn.Module):
    def __init__(
        self,
        sample_rate=200.0,
        ablation="full",
        weights=None,
        epsilon=1e-12,
        target_snr_db=20.0,
        eog_channel_indices=None,
    ):
        super().__init__()
        if sample_rate < 80:
            raise ValueError("Sample rate must cover the declared 40 Hz analysis band")
        if ablation not in ("full", "no_new_retention", "no_eog"):
            raise ValueError("Unknown loss ablation")
        self.sample_rate = float(sample_rate)
        self.ablation = ablation
        self.weights = weights or LossWeights()
        self.epsilon = epsilon
        if not torch.isfinite(torch.tensor(float(target_snr_db))):
            raise ValueError("SNR training target must be finite")
        self.target_snr_db = float(target_snr_db)
        self.eog_channel_indices = (
            None if eog_channel_indices is None else tuple(eog_channel_indices)
        )

    def forward(
        self,
        prediction,
        target=None,
        *,
        eog=None,
        reference_mask=None,
        channel_mask=None,
        eog_mask=None,
        identity_prediction=None,
        identity_target=None,
        identity_mask=None,
        probe_prediction=None,
        probe_baseline=None,
        probe=None,
        probe_mask=None,
    ):
        if prediction.ndim != 3 or prediction.shape[-1] < 2:
            raise ValueError("Prediction must be B,C,T with at least two samples")
        if not torch.isfinite(prediction).all():
            raise ValueError("Prediction must be finite")
        zero = prediction.sum() * 0.0
        losses = {name: zero for name in LossWeights.__dataclass_fields__}
        batch, channels, length = prediction.shape
        cmask = channel_mask
        if cmask is not None and torch.as_tensor(cmask).ndim == 1:
            cmask = torch.as_tensor(cmask, device=prediction.device)[None, :]
        valid_channels = _mask(cmask, (batch, channels), prediction.device)
        if target is None and reference_mask is not None and torch.as_tensor(reference_mask).any():
            raise ValueError("Qualified reference mask requires an actual reference target")
        if target is not None:
            if target.shape != prediction.shape:
                raise ValueError("Target must match B,C,T prediction")
            qualified = _mask(reference_mask, (batch, channels), prediction.device)
            valid = valid_channels & qualified
            # Unqualified native examples may contain NaN placeholders. They never
            # contribute reference supervision or poison a differentiable reduction.
            if not torch.isfinite(target[valid]).all():
                raise ValueError("Qualified reference targets must be finite")
            truth = torch.where(valid[..., None], target, torch.zeros_like(target))
            output = torch.where(valid[..., None], prediction, torch.zeros_like(prediction))
            energy = truth.square().sum(-1)
            error = (output - truth).square().sum(-1)
            ratio = error / (energy + self.epsilon)
            losses["reconstruction"] = _mean(ratio, valid)
            # Floor belongs to the training surrogate only, not reported true SNR.
            snr = -10.0 * torch.log10(ratio.clamp_min(1e-8))
            losses["snr"] = _mean(F.softplus((self.target_snr_db - snr) / 5.0), valid)
            correlation, defined = _correlation(output, truth)
            losses["clean_cc"] = _mean(1.0 - correlation, valid & defined)
            freqs = torch.fft.rfftfreq(length, 1.0 / self.sample_rate).to(prediction.device)
            target_fft = torch.fft.rfft(truth, dim=-1)
            error_fft = torch.fft.rfft(output - truth, dim=-1)
            band_losses, spectral_losses = [], []
            output_fft = torch.fft.rfft(output, dim=-1)
            for index, (low, high) in enumerate(BANDS):
                selected = (freqs >= low) & (
                    (freqs < high) if index < len(BANDS) - 1 else (freqs <= high)
                )
                if not selected.any():
                    continue
                filtered_truth = torch.fft.irfft(target_fft * selected, n=length, dim=-1)
                filtered_error = torch.fft.irfft(error_fft * selected, n=length, dim=-1)
                band_energy = filtered_truth.square().sum(-1)
                denominator = torch.maximum(band_energy, 0.01 * energy) + self.epsilon
                band_losses.append(_mean(filtered_error.square().sum(-1) / denominator, valid))
                target_power = target_fft[..., selected].abs().square().sum(-1)
                output_power = output_fft[..., selected].abs().square().sum(-1)
                # Relative power floor avoids undefined logarithms in empty bands.
                floor = 0.0001 * target_fft.abs().square().sum(-1) + self.epsilon
                spectral_losses.append(
                    _mean(
                        (
                            torch.log(output_power + floor) - torch.log(target_power + floor)
                        ).square(),
                        valid,
                    )
                )
            if band_losses:
                losses["band_waveform"] = torch.stack(band_losses).mean()
                losses["spectral"] = torch.stack(spectral_losses).mean()
            centered_truth = truth - truth.mean(-1, keepdim=True)
            centered_output = output - output.mean(-1, keepdim=True)
            covariance_truth = centered_truth @ centered_truth.transpose(-1, -2) / (length - 1)
            covariance_output = centered_output @ centered_output.transpose(-1, -2) / (length - 1)
            pairs = valid[..., None] & valid[:, None, :]
            covariance_error = ((covariance_output - covariance_truth).square() * pairs).sum(
                (-1, -2)
            )
            covariance_energy = (covariance_truth.square() * pairs).sum((-1, -2))
            losses["covariance"] = _mean(
                covariance_error / (covariance_energy + self.epsilon), valid.any(-1)
            )
            if eog is not None:
                if eog.ndim != 3 or eog.shape[0] != batch or eog.shape[-1] != length:
                    raise ValueError("EOG must have shape B,A,T aligned with EEG")
                if eog_mask is not None and torch.as_tensor(eog_mask).ndim == 1:
                    eog_mask = torch.as_tensor(eog_mask, device=prediction.device)[None, :]
                axis_mask = _mask(eog_mask, eog.shape[:2], prediction.device)
                if not torch.isfinite(eog[axis_mask]).all():
                    raise ValueError("Available EOG axes must be finite")
                eyes = torch.where(axis_mask[..., None], eog, torch.zeros_like(eog))
                output_cc, output_defined = _correlation(output[:, :, None, :], eyes[:, None, :, :])
                target_cc, target_defined = _correlation(truth[:, :, None, :], eyes[:, None, :, :])
                available = (
                    valid[..., None] & axis_mask[:, None, :] & output_defined & target_defined
                )
                if self.eog_channel_indices is not None:
                    if any(
                        not isinstance(i, int) or not 0 <= i < channels
                        for i in self.eog_channel_indices
                    ):
                        raise ValueError("EOG loss electrode indices are outside the EEG montage")
                    selected_channels = torch.zeros(
                        channels, dtype=torch.bool, device=prediction.device
                    )
                    selected_channels[list(self.eog_channel_indices)] = True
                    available = available & selected_channels[None, :, None]
                losses["eog"] = _mean(F.relu(output_cc.abs() - target_cc.abs()).square(), available)
        if (identity_prediction is None) != (identity_target is None):
            raise ValueError("Identity prediction and target must be provided together")
        if identity_prediction is not None:
            if identity_prediction.shape != identity_target.shape or identity_target.ndim != 3:
                raise ValueError("Identity tensors must have matching B,C,T shapes")
            mask = _mask(identity_mask, identity_target.shape[:2], identity_target.device)
            identity_energy = identity_target.square().sum(-1)
            identity_error = (identity_prediction - identity_target).square().sum(-1)
            losses["identity"] = _mean(
                torch.log1p(identity_error / (0.01**2 * identity_energy + self.epsilon)), mask
            )
        probe_arguments = (probe_prediction, probe_baseline, probe)
        if any(value is not None for value in probe_arguments):
            if not all(value is not None for value in probe_arguments):
                raise ValueError("Probe loss requires probe prediction, baseline and known probe")
            losses["probe"] = probe_error(probe_prediction, probe_baseline, probe, probe_mask)
        weights = dict(vars(self.weights))
        if self.ablation == "no_new_retention":
            weights.update(band_waveform=0.0, probe=0.0)
        if self.ablation == "no_eog":
            weights["eog"] = 0.0
        losses["total"] = sum(weights[name] * value for name, value in losses.items())
        return losses
