"""Causal EEG-only students with fixed, canonical 19-electrode spatial mixing.

Inputs and cleaned outputs are B,19,T in the same physical units. The auxiliary
B,2,T EOG estimate is dimensionless and supervised against standardized measured
EOG in the training loss; measured EOG is never an inference-time input.
Callers own streaming state and must reset it when channel availability changes.
"""

from __future__ import annotations

import torch
from torch import nn

from .models import CausalConv, ResidualBlock


class _SpatialStudent(nn.Module):
    def __init__(self, channels=19, features=64, hidden=64):
        super().__init__()
        if channels != 19 or features != 64 or hidden != 64:
            raise ValueError("Spatial students require channels=19, features=64, hidden=64")
        self.channels = channels
        self.features = features
        self.encoder = CausalConv(2 * channels, features, kernel=5)
        self.encoder_norm = nn.LayerNorm(features)
        self.head = nn.Conv1d(features, channels, 1)
        self.eog_head = nn.Conv1d(features, 2, 1)
        for head in (self.head, self.eog_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _prepare(self, eeg, state, channel_mask):
        if eeg.ndim != 3 or eeg.shape[0] == 0 or eeg.shape[1] != 19 or eeg.shape[2] == 0:
            raise ValueError("Expected nonempty B,19,T EEG in canonical electrode order")
        if not eeg.is_floating_point() or not torch.isfinite(eeg).all():
            raise ValueError("EEG must contain finite floating-point values")
        batch, channels, length = eeg.shape
        mask = torch.ones(batch, channels, dtype=torch.bool, device=eeg.device)
        if channel_mask is not None:
            mask = torch.as_tensor(channel_mask, dtype=torch.bool, device=eeg.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(batch, -1)
            if mask.shape != (batch, channels):
                raise ValueError("channel_mask must have shape 19 or B,19")
        if not mask.any(dim=1).all():
            raise ValueError("Every example needs an available EEG channel")
        previous = {} if state is None else state
        if not isinstance(previous, dict):
            raise ValueError("Streaming state must be a dictionary or None")
        if previous:
            required = {"mask", "squares", "count", "encoder", *self._temporal_state_keys}
            if not required.issubset(previous):
                raise ValueError("Incomplete streaming state; reset the stream")
            saved_mask = previous["mask"]
            if not isinstance(saved_mask, torch.Tensor):
                raise ValueError("Invalid mask state; reset the streaming state")
            if saved_mask.device != eeg.device or saved_mask.shape != mask.shape:
                raise ValueError("Stream batch or device changed; reset the streaming state")
            if not torch.equal(saved_mask, mask):
                raise ValueError("Channel availability changed; reset the streaming state")
            encoder = previous["encoder"]
            if not isinstance(encoder, torch.Tensor) or encoder.device != eeg.device:
                raise ValueError("Invalid encoder state or device; reset the streaming state")
            if encoder.dtype != eeg.dtype:
                raise ValueError("Stream dtype changed; reset the streaming state")
            for key in ("squares", "count"):
                value = previous[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.shape != (batch, 1, 1)
                    or value.device != eeg.device
                    or value.dtype != torch.float64
                ):
                    raise ValueError(f"Invalid {key} state; reset the streaming state")
                if (
                    not torch.isfinite(value).all()
                    or (value < 0).any()
                    or (key == "count" and (value == 0).any())
                ):
                    raise ValueError(f"Invalid {key} state; reset the streaming state")

        # One shared RMS preserves relative electrode amplitudes and identities.
        # Accumulate observed scalar values only, including the current sample
        # and all preceding samples. No centered/window statistics see the future.
        observed = eeg.double().masked_fill(~mask[..., None], 0)
        squares = observed.square().sum(1, keepdim=True).cumsum(-1)
        squares = squares + previous.get("squares", observed.new_zeros(batch, 1, 1))
        available = mask.sum(1).double()[:, None, None]
        times = torch.arange(1, length + 1, dtype=torch.float64, device=eeg.device)
        count = available * times[None, None, :]
        count = count + previous.get("count", observed.new_zeros(batch, 1, 1))
        # Numerical floor only, far below float32 EEG in V or uV. Respect the
        # smallest subnormal when a narrower input dtype cannot represent it.
        precision = torch.finfo(eeg.dtype)
        rms_floor = max(1e-24, precision.tiny * precision.eps)
        scale = (squares / count).clamp_min(rms_floor**2).sqrt().to(eeg.dtype)
        normalized = (eeg / scale).masked_fill(~mask[..., None], 0)
        availability = mask[..., None].expand(-1, -1, length).to(eeg.dtype)
        inputs = torch.cat((normalized, availability), dim=1)
        features, encoder = self.encoder.step(inputs, previous.get("encoder"))
        features = torch.nn.functional.gelu(self.encoder_norm(features.transpose(1, 2))).transpose(
            1, 2
        )
        next_state = {
            "mask": mask.clone(),
            "squares": squares[..., -1:],
            "count": count[..., -1:],
            "encoder": encoder,
        }
        return features, scale, mask, next_state, previous

    def _temporal(self, features, next_state, previous):
        raise NotImplementedError

    def _run(self, eeg, state=None, channel_mask=None):
        features, scale, mask, next_state, previous = self._prepare(eeg, state, channel_mask)
        features = self._temporal(features, next_state, previous)
        artifact = self.head(features) * scale
        cleaned = torch.where(mask[..., None], eeg - artifact, eeg)
        eog_estimate = self.eog_head(features)
        return cleaned, next_state, eog_estimate

    def step(self, eeg, state=None, channel_mask=None):
        """Clean an EEG chunk, returning caller-owned continuation state."""
        cleaned, next_state, _ = self._run(eeg, state, channel_mask)
        return cleaned, next_state

    def forward(self, eeg, channel_mask=None):
        return self.step(eeg, None, channel_mask)[0]

    def training_forward(self, eeg, channel_mask=None):
        """Independent EEG-only window plus auxiliary estimate for training losses."""
        cleaned, _, eog_estimate = self._run(eeg, None, channel_mask)
        return cleaned, eog_estimate


class SpatialTCN(_SpatialStudent):
    def __init__(self, channels=19, features=64, hidden=64):
        super().__init__(channels, features, hidden)
        dilations = (1, 2, 4, 8, 16, 32)
        self.blocks = nn.ModuleList(ResidualBlock(features, dilation) for dilation in dilations)
        self._temporal_state_keys = tuple(f"block_{index}" for index in range(len(dilations)))
        # Temporal convolutions cover 509 samples; running RMS also retains the
        # earlier past, so this is not a finite bound on total input dependence.
        self.temporal_receptive_field = 1 + 4 + 2 * 4 * sum(dilations)

    def _temporal(self, features, next_state, previous):
        for index, block in enumerate(self.blocks):
            key = f"block_{index}"
            features, next_state[key] = block.step(features, previous.get(key))
        return features


class SpatialCNNLSTM(_SpatialStudent):
    def __init__(self, channels=19, features=64, hidden=64):
        super().__init__(channels, features, hidden)
        self.recurrent = nn.LSTM(features, hidden, batch_first=True, bidirectional=False)
        self._temporal_state_keys = ("recurrent",)

    def _temporal(self, features, next_state, previous):
        sequence, recurrent = self.recurrent(features.transpose(1, 2), previous.get("recurrent"))
        next_state["recurrent"] = recurrent
        return sequence.transpose(1, 2)
