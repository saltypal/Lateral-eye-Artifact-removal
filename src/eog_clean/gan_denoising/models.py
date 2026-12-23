"""Frontal spatiotemporal generator, training-only mode head and conditional D.

The generator is an offline block model.  Its public forward accepts only the
seven-channel frontal EEG block and Boolean availability; measured EOG, VMD
modes/remainder, clean references and the discriminator never enter that call.
A separate training-only :class:`ModeWaveformHead` consumes generator features
and predicts the three ordered modes plus retained remainder.  The conditional
discriminator receives a detached 44-channel privileged condition and a
seven-channel candidate, giving 51 input channels.

Architecture summary
--------------------
* Three temporal resolutions (input 1536, half 768, quarter 384).
* A fixed five-tap binomial anti-aliasing blur followed by 2x average pooling
  precedes every reduction; a learned three-tap convolution refines the reduced
  representation.
* Residual dilated temporal blocks at each resolution, aligned skip features and
  a 1x1 temporal bottleneck.
* One per-example scalar normalization derived from available frontal EEG only.
* A zero-initialized 1x1 artifact head; ``cleaned = input_tail - artifact``.
* Unavailable channels are zeroed before the network and their corrections are
  masked to zero, preserving exact pass-through.

The public artifact/cleaned output is the last 1024 samples of the input block.
The model is not causal and uses future samples inside the supplied 1536-sample
block.  :meth:`FrontalGenerator.context_report` measures the actual influence
interval by autograd rather than asserting an untested receptive field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (
    CONDITION_CHANNELS,
    CONTEXT_SAMPLES,
    EYE_CHANNELS,
    FRONTAL_CHANNELS,
    INPUT_SAMPLES,
    MODE_COMPONENTS,
    MODES,
    SAMPLE_RATE,
    SCORED_SAMPLES,
    ModelConfig,
    candidate_tensor,
    condition_tensor,
    prepare_generator_input,
    scored_tail,
    validate_eeg,
    validate_scored,
)

__all__ = [
    "ConditionalDiscriminator",
    "Discriminator",
    "FrontalGanModules",
    "FrontalGenerator",
    "Generator",
    "GeneratorOutput",
    "ModeWaveformHead",
    "SpatiotemporalGenerator",
]


@dataclass
class GeneratorOutput:
    """Public generator result; ``features`` is present only on request."""

    cleaned: torch.Tensor
    artifact: torch.Tensor
    normalization_scale: torch.Tensor
    features: torch.Tensor | None = None


def _match_length(values: torch.Tensor, length: int) -> torch.Tensor:
    """Crop or right-pad the last dimension (identity for the fixed sizes)."""
    current = values.shape[-1]
    if current == length:
        return values
    if current > length:
        return values[..., :length]
    return F.pad(values, (0, length - current))


class _AntiAliasedDownsample(nn.Module):
    """Fixed binomial blur, 2x average pooling and a learned refinement."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        kernel = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        self.register_buffer("kernel", kernel.view(1, 1, 5), persistent=False)
        self.refine = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        weight = self.kernel.expand(
            self.channels, 1, self.kernel.shape[-1]
        ).to(dtype=values.dtype, device=values.device)
        blurred = F.conv1d(values, weight, padding=2, groups=self.channels)
        reduced = F.avg_pool1d(blurred, kernel_size=2, stride=2)
        return F.gelu(self.refine(reduced))


class _TemporalUpsample(nn.Module):
    """Aligned linear 2x interpolation followed by a learned refinement."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.refine = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        expanded = F.interpolate(
            values, scale_factor=2, mode="linear", align_corners=True
        )
        return F.gelu(self.refine(expanded))


class _ResidualBlock(nn.Module):
    """Two same-dilation 5-tap convolutions with a GELU bottleneck."""

    def __init__(self, channels: int, dilation: int, kernel: int) -> None:
        super().__init__()
        padding = dilation * (kernel // 2)
        self.conv1 = nn.Conv1d(
            channels, channels, kernel, padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel, padding=padding, dilation=dilation
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.conv2(F.gelu(self.conv1(values)))


class FrontalGenerator(nn.Module):
    """Seven-channel frontal residual CNN returning cleaned EEG and artifact."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = (config or ModelConfig()).validate()
        width = self.config.width
        self.stem = nn.Conv1d(
            FRONTAL_CHANNELS,
            width,
            self.config.stem_kernel,
            padding=self.config.stem_kernel // 2,
        )
        self.fine_blocks = nn.ModuleList(
            _ResidualBlock(width, dilation, self.config.block_kernel)
            for dilation in self.config.fine_dilations
        )
        self.down1 = _AntiAliasedDownsample(width)
        self.mid_blocks = nn.ModuleList(
            _ResidualBlock(width, dilation, self.config.block_kernel)
            for dilation in self.config.mid_dilations
        )
        self.down2 = _AntiAliasedDownsample(width)
        self.coarse_blocks = nn.ModuleList(
            _ResidualBlock(width, dilation, self.config.block_kernel)
            for dilation in self.config.coarse_dilations
        )
        self.up2 = _TemporalUpsample(width)
        self.fuse_mid = nn.Conv1d(2 * width, width, kernel_size=1)
        self.up1 = _TemporalUpsample(width)
        self.fuse_fine = nn.Conv1d(2 * width, width, kernel_size=1)
        self.bottleneck = nn.Conv1d(width, width, kernel_size=1)
        self.head = nn.Conv1d(width, FRONTAL_CHANNELS, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        eeg: torch.Tensor,
        availability: torch.Tensor | None = None,
        *,
        return_features: bool = False,
    ) -> GeneratorOutput:
        """Return ``cleaned`` and ``artifact`` for the scored tail.

        Only ``eeg`` and ``availability`` are accepted.  ``return_features``
        exposes the scored-interval bottleneck for the training-only mode head;
        it does not accept any privileged tensor.
        """
        normalized, mask, scale = prepare_generator_input(eeg, availability)
        mask_float = mask.to(dtype=normalized.dtype)
        x = self.stem(normalized)
        for block in self.fine_blocks:
            x = block(x)
        fine = x
        mid = self.down1(fine)
        for block in self.mid_blocks:
            mid = block(mid)
        coarse = self.down2(mid)
        for block in self.coarse_blocks:
            coarse = block(coarse)
        upsampled = self.up2(coarse)
        upsampled = _match_length(upsampled, mid.shape[-1])
        fused_mid = F.gelu(self.fuse_mid(torch.cat((upsampled, mid), dim=1)))
        upsampled = self.up1(fused_mid)
        upsampled = _match_length(upsampled, fine.shape[-1])
        fused_fine = F.gelu(self.fuse_fine(torch.cat((upsampled, fine), dim=1)))
        features_full = self.bottleneck(fused_fine)
        artifact_full = (
            self.head(features_full)
            * scale[:, None, None]
            * mask_float[..., None]
        )
        artifact = artifact_full[..., -SCORED_SAMPLES:]
        cleaned = scored_tail(eeg) - artifact
        features = (
            features_full[..., -SCORED_SAMPLES:] if return_features else None
        )
        return GeneratorOutput(
            cleaned=cleaned,
            artifact=artifact,
            normalization_scale=scale,
            features=features,
        )

    # ``artifact`` is also available under the name used by some callers.
    def predict_artifact(
        self, eeg: torch.Tensor, availability: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.forward(eeg, availability).artifact

    def context_report(self) -> dict[str, Any]:
        """Measure the actual input-influence interval by autograd.

        The zero-initialized artifact head has a 1x1 kernel, so the influence
        interval of the bottleneck features equals the artifact interval.  We
        evaluate the first, middle and last scored output positions and report
        the widest clipped interval.  This is an empirical measurement for the
        current random initialization; it is not a claim of causal operation.
        """
        was_training = self.training
        self.eval()
        try:
            dtype = self.stem.weight.dtype
            device = self.stem.weight.device
            samples = torch.arange(INPUT_SAMPLES, dtype=dtype, device=device)
            base = torch.zeros(1, FRONTAL_CHANNELS, INPUT_SAMPLES, dtype=dtype, device=device)
            for channel in range(FRONTAL_CHANNELS):
                base[0, channel] = (
                    torch.sin(2 * math.pi * (3.0 + channel) * samples / SAMPLE_RATE)
                    + 0.25 * torch.cos(2 * math.pi * (11.0 + channel) * samples / SAMPLE_RATE)
                )
            base.requires_grad_(True)
            mask = torch.ones(1, FRONTAL_CHANNELS, dtype=torch.bool, device=device)
            output = self.forward(base, mask, return_features=True)
            if output.features is None:
                raise RuntimeError("generator did not return features")
            intervals = []
            for position in (0, SCORED_SAMPLES // 2, SCORED_SAMPLES - 1):
                gradient = torch.autograd.grad(
                    output.features[0, :, position].sum(),
                    base,
                    retain_graph=True,
                    allow_unused=False,
                )[0]
                influence = gradient.detach().abs().sum(dim=(0, 1))
                peak = float(influence.max())
                if peak <= 0 or not math.isfinite(peak):
                    raise RuntimeError("receptive-field gradient vanished")
                indices = torch.nonzero(influence > peak * 1e-9).flatten()
                intervals.append((int(indices.min()), int(indices.max())))
        finally:
            if was_training:
                self.train()
        widest = max(intervals, key=lambda interval: interval[1] - interval[0])
        width = widest[1] - widest[0] + 1
        return {
            "input_samples": INPUT_SAMPLES,
            "scored_samples": SCORED_SAMPLES,
            "context_samples": CONTEXT_SAMPLES,
            "sample_rate": SAMPLE_RATE,
            "input_seconds": INPUT_SAMPLES / SAMPLE_RATE,
            "scored_seconds": SCORED_SAMPLES / SAMPLE_RATE,
            "context_seconds": CONTEXT_SAMPLES / SAMPLE_RATE,
            "receptive_field_samples": int(width),
            "receptive_field_seconds": width / SAMPLE_RATE,
            "scored_output_intervals": [
                {"output_index": position, "input_start": interval[0], "input_end": interval[1]}
                for position, interval in zip(
                    (0, SCORED_SAMPLES // 2, SCORED_SAMPLES - 1), intervals
                )
            ],
            "widest_interval": {"input_start": widest[0], "input_end": widest[1]},
            "padding": "zero padding in temporal convolutions; aligned linear interpolation",
            "anti_aliasing": (
                "fixed five-tap binomial blur plus 2x average pooling before each "
                "temporal reduction, followed by a learned three-tap refinement"
            ),
            "causal": False,
            "offline_block_inference": True,
            "future_context_used": True,
            "streaming_supported": False,
            "measurement": "autograd influence interval for the scored bottleneck",
        }


class ModeWaveformHead(nn.Module):
    """Training-only prediction of three ordered modes plus retained remainder.

    Input is generator bottleneck features over the scored interval.  The head
    has no access to measured EOG, VMD labels, raw clean EEG or discriminator
    state; privileged labels are supplied only to the loss function.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = (config or ModelConfig()).validate()
        width = self.config.mode_head_width
        self.input = nn.Conv1d(self.config.width, width, kernel_size=1)
        self.hidden = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.output = nn.Conv1d(
            width, FRONTAL_CHANNELS * MODE_COMPONENTS, kernel_size=1
        )
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        features: torch.Tensor,
        availability: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map ``B x F x 1024`` features to ``B x 7 x 4 x 1024`` predictions."""
        if not isinstance(features, torch.Tensor) or features.ndim != 3:
            raise ValueError("features must be a B x F x T tensor")
        if features.shape[-1] != SCORED_SAMPLES:
            raise ValueError(
                f"features must cover {SCORED_SAMPLES} scored samples, "
                f"got {features.shape[-1]}"
            )
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating point")
        values = F.gelu(self.input(features))
        values = F.gelu(self.hidden(values))
        values = self.output(values)
        values = values.reshape(
            features.shape[0], FRONTAL_CHANNELS, MODE_COMPONENTS, SCORED_SAMPLES
        )
        mask = torch.ones(
            features.shape[0], FRONTAL_CHANNELS, dtype=torch.bool, device=features.device
        )
        if availability is not None:
            if not isinstance(availability, torch.Tensor):
                raise ValueError("availability must be a torch.Tensor")
            if availability.shape != (features.shape[0], FRONTAL_CHANNELS):
                raise ValueError(
                    "availability must have shape "
                    f"({features.shape[0]}, {FRONTAL_CHANNELS})"
                )
            mask = availability.to(dtype=torch.bool)
        return values * mask[:, :, None, None].to(dtype=values.dtype)


class ConditionalDiscriminator(nn.Module):
    """Spectral-normalized temporal discriminator over a 44+7 condition.

    ``condition`` is ``B x 44 x 1024`` and ``candidate`` is ``B x 7 x 1024``.
    Both real and generated candidates are masked by the condition's broadcast
    availability channel, so the only difference between the two calls is the
    candidate waveform.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = (config or ModelConfig()).validate()
        width = self.config.discriminator_width
        layers: list[nn.Module] = []
        in_channels = CONDITION_CHANNELS + FRONTAL_CHANNELS
        for block in range(self.config.discriminator_blocks):
            conv = nn.Conv1d(
                in_channels if block == 0 else width,
                width,
                kernel_size=5,
                stride=2,
                padding=2,
            )
            layers.append(nn.utils.parametrizations.spectral_norm(conv))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.features = nn.Sequential(*layers)
        self.score = nn.Conv1d(width, 1, kernel_size=1)

    def forward(
        self, condition: torch.Tensor, candidate: torch.Tensor
    ) -> torch.Tensor:
        """Return one logit per example (mean over time)."""
        if not isinstance(condition, torch.Tensor) or condition.ndim != 3:
            raise ValueError("condition must be a B x 44 x 1024 tensor")
        if condition.shape[1] != CONDITION_CHANNELS:
            raise ValueError(
                f"condition must have {CONDITION_CHANNELS} channels, "
                f"got {condition.shape[1]}"
            )
        if condition.shape[-1] != SCORED_SAMPLES:
            raise ValueError(
                f"condition must cover {SCORED_SAMPLES} samples, "
                f"got {condition.shape[-1]}"
            )
        if not condition.is_floating_point() or not torch.isfinite(condition).all():
            raise ValueError("condition must be finite floating point")
        candidate, _ = validate_scored(
            candidate, name="candidate", availability=None
        )
        if candidate.shape[0] != condition.shape[0]:
            raise ValueError("condition and candidate batch sizes differ")
        if candidate.dtype != condition.dtype or candidate.device != condition.device:
            raise ValueError("condition and candidate dtype/device must match")
        mask = condition[:, -FRONTAL_CHANNELS:, :]
        candidate = candidate * mask
        values = torch.cat((condition, candidate), dim=1)
        features = self.features(values)
        return self.score(features).mean(dim=-1).squeeze(1)

    def condition(
        self,
        raw: torch.Tensor,
        modes: torch.Tensor,
        remainder: torch.Tensor,
        eyes: torch.Tensor,
        availability: torch.Tensor | None = None,
        *,
        eog_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return condition_tensor(
            raw, modes, remainder, eyes, availability, eog_valid=eog_valid
        )

    def score_pair(
        self,
        raw: torch.Tensor,
        modes: torch.Tensor,
        remainder: torch.Tensor,
        eyes: torch.Tensor,
        availability: torch.Tensor | None,
        real: torch.Tensor,
        fake: torch.Tensor,
        *,
        eog_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score real and fake candidates under one identical condition."""
        condition = self.condition(
            raw, modes, remainder, eyes, availability, eog_valid=eog_valid
        )
        return self(condition, real), self(condition, fake)

    @property
    def input_channels(self) -> int:
        return CONDITION_CHANNELS + FRONTAL_CHANNELS


class FrontalGanModules(nn.Module):
    """Convenience container used by training; not the deployment artifact."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = (config or ModelConfig()).validate()
        self.generator = FrontalGenerator(self.config)
        self.mode_head = ModeWaveformHead(self.config)
        self.discriminator = ConditionalDiscriminator(self.config)

    def forward(
        self,
        eeg: torch.Tensor,
        availability: torch.Tensor | None = None,
        *,
        return_features: bool = False,
    ) -> GeneratorOutput:
        return self.generator(eeg, availability, return_features=return_features)

    def predict_modes(
        self, features: torch.Tensor, availability: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.mode_head(features, availability)

    def condition(
        self,
        raw: torch.Tensor,
        modes: torch.Tensor,
        remainder: torch.Tensor,
        eyes: torch.Tensor,
        availability: torch.Tensor | None = None,
        *,
        eog_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.discriminator.condition(
            raw, modes, remainder, eyes, availability, eog_valid=eog_valid
        )


# Stable aliases for callers that prefer the short names.
Generator = FrontalGenerator
SpatiotemporalGenerator = FrontalGenerator
Discriminator = ConditionalDiscriminator
