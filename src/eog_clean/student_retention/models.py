"""EEG-only causal artifact estimators. Tensors at public boundaries are B,C,T."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def clone_state(state):
    """Clone without detaching: probe forwards must retain both gradient paths."""
    if isinstance(state, Tensor):
        return state.clone()
    if isinstance(state, dict):
        return {key: clone_state(value) for key, value in state.items()}
    if isinstance(state, tuple):
        return tuple(clone_state(value) for value in state)
    return state


def detach_state(state):
    if isinstance(state, Tensor):
        return state.detach()
    if isinstance(state, dict):
        return {key: detach_state(value) for key, value in state.items()}
    if isinstance(state, tuple):
        return tuple(detach_state(value) for value in state)
    return state


class CausalConv(nn.Module):
    def __init__(self, inputs, outputs, kernel=5, dilation=1):
        super().__init__()
        self.history = (kernel - 1) * dilation
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)

    def step(self, x, state=None):
        if state is None:
            state = x.new_zeros(x.shape[0], x.shape[1], self.history)
        if state.shape != (x.shape[0], x.shape[1], self.history):
            raise ValueError("Convolution state shape changed; reset before changing stream shape")
        joined = torch.cat((state, x), dim=-1)
        return self.conv(joined), joined[..., -self.history :]


class CausalStudent(nn.Module):
    def __init__(self, channels=19, features=32):
        super().__init__()
        self.channels = channels
        self.features = features
        self.encoder = CausalConv(1, features)
        self.encoder_norm = nn.LayerNorm(features)

    def _prepare(self, x, state, channel_mask):
        if x.ndim != 3 or x.shape[1] != self.channels or x.shape[-1] == 0:
            raise ValueError(f"Expected nonempty B,{self.channels},T EEG")
        if not torch.isfinite(x).all():
            raise ValueError("EEG must be finite")
        batch, channels, length = x.shape
        mask = torch.ones(batch, channels, dtype=torch.bool, device=x.device)
        if channel_mask is not None:
            mask = torch.as_tensor(channel_mask, dtype=torch.bool, device=x.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(batch, -1)
            if mask.shape != (batch, channels):
                raise ValueError("channel_mask must be C or B,C")
        if not mask.any(dim=1).all():
            raise ValueError("Every example needs an available EEG channel")
        state = {} if state is None else state
        if "mask" in state and not torch.equal(state["mask"], mask):
            raise ValueError("Channel availability changed; reset the streaming state")
        # Running moments include only current/past EEG, never a future window.
        # Double accumulation limits cancellation for long streams.
        values = x.double()
        sums = values.cumsum(-1) + state.get("sum", values.new_zeros(batch, channels, 1))
        squares = values.square().cumsum(-1) + state.get(
            "squares", values.new_zeros(batch, channels, 1)
        )
        previous_count = state.get("count", 0)
        counts = torch.arange(1, length + 1, device=x.device, dtype=torch.float64) + previous_count
        means = sums / counts
        variance = (squares / counts - means.square()).clamp_min(0)
        # First sample uses its magnitude, preventing a zero-scale warm-up spike.
        variance = torch.where(counts < 2, values.square(), variance)
        scale = variance.clamp_min(1e-12).sqrt().to(x.dtype)
        normalized = ((x - means.to(x.dtype)) / scale) * mask[..., None]
        encoded, encoder_state = self.encoder.step(
            normalized.reshape(batch * channels, 1, length), state.get("encoder")
        )
        encoded = torch.nn.functional.gelu(self.encoder_norm(encoded.transpose(1, 2))).transpose(
            1, 2
        )
        local = encoded.reshape(batch, channels, self.features, length)
        weights = mask[:, :, None, None]
        mean = (local * weights).sum(1) / weights.sum(1).clamp_min(1)
        maximum = local.masked_fill(~weights, -torch.inf).max(1).values
        context = torch.cat(
            (local, mean[:, None].expand_as(local), maximum[:, None].expand_as(local)), 2
        )
        next_state = {
            "sum": sums[..., -1:],
            "squares": squares[..., -1:],
            "count": previous_count + length,
            "mask": mask.clone(),
            "encoder": encoder_state,
        }
        return (
            context.reshape(batch * channels, self.features * 3, length),
            scale,
            mask,
            next_state,
            state,
        )

    def forward(self, eeg, channel_mask=None):
        return self.step(eeg, None, channel_mask)[0]


class CausalCNNLSTM(CausalStudent):
    def __init__(self, channels=19, features=32, hidden=64):
        super().__init__(channels, features)
        self.recurrent = nn.LSTM(features * 3, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def step(self, eeg, state=None, channel_mask=None):
        context, scale, mask, next_state, previous = self._prepare(eeg, state, channel_mask)
        features, recurrent = self.recurrent(context.transpose(1, 2), previous.get("recurrent"))
        artifact = self.head(features).squeeze(-1).reshape_as(eeg) * scale
        next_state["recurrent"] = recurrent
        return eeg - artifact * mask[..., None], next_state


class ResidualBlock(nn.Module):
    def __init__(self, features, dilation):
        super().__init__()
        self.first = CausalConv(features, features, dilation=dilation)
        self.second = CausalConv(features, features, dilation=dilation)
        self.norm1 = nn.LayerNorm(features)
        self.norm2 = nn.LayerNorm(features)

    def step(self, x, state=None):
        state = {} if state is None else state
        first, a = self.first.step(x, state.get("first"))
        first = torch.nn.functional.gelu(self.norm1(first.transpose(1, 2))).transpose(1, 2)
        second, b = self.second.step(first, state.get("second"))
        second = torch.nn.functional.gelu(self.norm2(second.transpose(1, 2))).transpose(1, 2)
        return x + second, {"first": a, "second": b}


class CausalResidualTCN(CausalStudent):
    def __init__(self, channels=19, features=32, hidden=64):
        super().__init__(channels, features)
        self.project = nn.Conv1d(features * 3, features, 1)
        self.blocks = nn.ModuleList(
            ResidualBlock(features, dilation) for dilation in (1, 2, 4, 8, 16, 32)
        )
        self.head = nn.Conv1d(features, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.receptive_field = 1 + 4 + 2 * 4 * sum((1, 2, 4, 8, 16, 32))

    def step(self, eeg, state=None, channel_mask=None):
        context, scale, mask, next_state, previous = self._prepare(eeg, state, channel_mask)
        features = self.project(context)
        for index, block in enumerate(self.blocks):
            key = f"block_{index}"
            features, next_state[key] = block.step(features, previous.get(key))
        artifact = self.head(features).reshape_as(eeg) * scale
        return eeg - artifact * mask[..., None], next_state


def build_model(kind, channels=19, features=None, hidden=64):
    name = kind.lower().replace("-", "_")
    if name in ("spatial_tcn", "spatial_cnn_lstm"):
        from .spatial_models import SpatialTCN, SpatialCNNLSTM

        constructor = SpatialTCN if name == "spatial_tcn" else SpatialCNNLSTM
        return constructor(
            channels=channels, features=64 if features is None else features, hidden=hidden
        )
    features = 32 if features is None else features
    if name in ("cnn_lstm", "cnnlstm", "lstm"):
        return CausalCNNLSTM(channels, features, hidden)
    if name in ("tcn", "residual_tcn", "causal_tcn"):
        return CausalResidualTCN(channels, features, hidden)
    raise ValueError(f"Unknown student architecture: {kind}")


model_factory = build_model
