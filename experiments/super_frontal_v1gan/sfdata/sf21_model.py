# Verbatim copy of src/eog_clean/regional_teacher_v2/model.py (21 Oct 2026 Super Frontal, 4,899 parameters).
"""Bounded two-axis correction with variable-K VMD evidence, never mode deletion."""

from __future__ import annotations

import torch
from torch import nn

BANDS = ((0.5, 4), (4, 8), (8, 12), (12, 30), (30, 40))


def features(eeg, modes, eyes, fs=200):
    """Build mode evidence and the two ocular reference projections.

    Inputs are EEG (batch, 7, samples), modes (batch, 7, K, samples)
    and aligned HEOG/VEOG (batch, 2, samples). Returns mode descriptors,
    raw-channel descriptors, shared context, projection weights and references.
    """
    if eeg.ndim != 3 or modes.shape[:2] != eeg.shape[:2] or modes.shape[-1] != eeg.shape[-1]:
        raise ValueError("Expected B,C,T EEG and B,C,K,T modes")
    if eyes.shape != (eeg.shape[0], 2, eeg.shape[-1]):
        raise ValueError("Aligned explicit HEOG/VEOG required")
    # Center waveforms and normalize each reference, keeping physical EEG amplitude.
    x = eeg - eeg.mean(-1, keepdim=True)
    e = eyes - eyes.mean(-1, keepdim=True)
    # Clamp the energy before sqrt: clamping sqrt(0) afterward preserves
    # its undefined backward derivative, which can poison otherwise finite loss.
    e = e / e.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    # Account for association between the horizontal and vertical reference axes.
    gram = e @ e.transpose(1, 2) / eeg.shape[-1]
    gram = gram + 1e-4 * torch.eye(2, dtype=eeg.dtype, device=eeg.device)[None]
    waves = torch.cat((x[:, :, None], modes - modes.mean(-1, keepdim=True)), 2)
    rms = waves.square().mean(-1).clamp_min(1e-12).sqrt()
    cov = torch.einsum("bckt,bat->bcka", waves, e) / eeg.shape[-1]
    corr = cov / rms[..., None]
    beta = torch.linalg.solve(gram[:, None], cov.transpose(-1, -2)).transpose(-1, -2)
    normalized_beta = beta / rms[..., None]
    # Each mode contributes frequency/energy evidence as well as ocular association.
    power = torch.fft.rfft(waves[:, :, 1:], dim=-1).abs().square()
    hz = torch.fft.rfftfreq(eeg.shape[-1], 1 / fs, device=eeg.device)
    energy = power.sum(-1).clamp_min(1e-12)
    center = (power * hz).sum(-1) / energy / (fs / 2)
    band = torch.stack(
        [power[..., (hz >= lo) & (hz < hi)].sum(-1) / energy for lo, hi in BANDS], -1
    )
    fraction = rms[:, :, 1:].square() / rms[:, :, :1].square().clamp_min(1e-12)
    mode = torch.cat(
        (corr[:, :, 1:], normalized_beta[:, :, 1:], fraction[..., None], center[..., None], band),
        -1,
    )
    kurtosis = (x / rms[:, :, :1]).pow(4).mean(-1, keepdim=True).clamp_max(100) / 10
    eog_relative = eyes.std(-1, unbiased=False)[:, None] / rms[:, :, :1]
    raw = torch.cat((corr[:, :, 0], normalized_beta[:, :, 0], kurtosis, eog_relative), -1)
    context = corr[:, :, 0].abs().amax(1)
    return mode, raw, context, beta[:, :, 0], e


class ModeTeacher(nn.Module):
    """Frontal VMD model: pool mode features and predict two bounded gains.

    The model corrects seven frontal waveforms using explicit HEOG and VEOG.
    It retains every mode in the input reconstruction; it estimates the amount
    of reference-guided correction rather than deleting an entire mode.
    """

    def __init__(self, hidden=(48, 32), architecture="encoder", k=3, mask_modes=False):
        super().__init__()
        if architecture not in ("encoder", "flat"):
            raise ValueError("Unknown architecture")
        self.architecture, self.k, self.mask_modes = architecture, k, mask_modes
        self.encoder = nn.Sequential(nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        count = 48 if architecture == "encoder" else 11 * k + 16
        self.gains = nn.Sequential(
            nn.Linear(count, hidden[0]),
            nn.GELU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.GELU(),
            nn.Linear(hidden[1], 2),
        )
        nn.init.zeros_(self.gains[-1].weight)
        nn.init.zeros_(self.gains[-1].bias)
        self.threshold_logit = nn.Parameter(torch.tensor(0.5108256))
        self.hard_gate = False
        self.gate_offset = 0.0

    def forward(self, eeg, modes, eyes):
        """Return cleaned EEG plus the correction, gains and gate for inspection."""
        if eeg.shape[1] != 7:
            raise ValueError("This frontal model requires the declared seven-channel order")
        mode, raw, context, beta, refs = features(eeg, modes, eyes)
        if self.mask_modes:
            mode = torch.zeros_like(mode)
        if self.architecture == "encoder":
            encoded = self.encoder(mode)
            pooled = torch.cat((encoded.mean(2), encoded.amax(2)), -1)
        else:
            if modes.shape[2] != self.k:
                raise ValueError("Flat model K differs from its fitted contract")
            pooled = mode.flatten(2)
        channel = torch.eye(7, device=eeg.device, dtype=eeg.dtype)[None].expand(
            eeg.shape[0], -1, -1
        )
        z = torch.cat((pooled, raw, channel, context[:, None].expand(-1, 7, -1)), -1)
        threshold = 0.1 + 0.8 * torch.sigmoid(self.threshold_logit) + self.gate_offset
        support = context.amax(-1)
        gate = (
            (support >= threshold).to(eeg.dtype)
            if self.hard_gate
            else torch.sigmoid(40 * (support - threshold))
        )
        gains = 2 * torch.tanh(self.gains(z))
        artifact = torch.einsum("bca,bat->bct", gains * beta, refs) * gate[:, None, None]
        return dict(
            cleaned=eeg - artifact, artifact=artifact, gains=gains, gate=gate, threshold=threshold
        )
