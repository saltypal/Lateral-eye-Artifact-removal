"""Shape, masking, normalization and batch contracts for the frontal GAN.

This module is deliberately free of data loading and training policy.  It fixes
the tensor interface shared by the generator, discriminator, trainer and
deployment wrapper:

* generator input ``B x 7 x 1536`` at 200 Hz and Boolean availability ``B x 7``;
* scored tail ``B x 7 x 1024`` (the last 5.12 s of the 7.68 s input block);
* paired clean block ``B x 7 x 1536`` with its scored tail used as the target;
* measured HEOG/VEOG ``B x 2 x 1024`` (training only);
* channelwise VMD modes ``B x 7 x 3 x 1024`` plus retained remainder
  ``B x 7 x 1024`` (training only);
* conditional discriminator condition ``[raw7, modes21, remainder7, eyes2,
  mask7] = 44`` channels, with a seven-channel candidate appended for scoring.

The frontal order is the project's existing paper-list convention
``FP1, FP2, F3, F4, F7, F8, Fz``.  It is *not* newly verified anatomy; the
binding assumption is recorded in ``FRONTAL_ROW_BINDING`` and must accompany
reported results.

Normalization uses one per-example scalar RMS derived only from *available*
frontal EEG samples.  The scale is detached, floors at machine precision and
falls back to one when no sample is available.  The generator output is
multiplied by the same scalar, so physical units are restored and the relative
geometry among available electrodes is not individually erased.  Unavailable
channels are zeroed before the network and their corrections are forced to
zero, which makes the public output an exact pass-through there.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import torch

__all__ = [
    "CONTEXT_SAMPLES",
    "EYE_CHANNELS",
    "FRONTAL_CHANNELS",
    "FRONTAL_CHANNEL_ORDER",
    "FRONTAL_INDICES",
    "FRONTAL_ROW_BINDING",
    "INPUT_SAMPLES",
    "MODE_COMPONENTS",
    "MODES",
    "MODEL_FORMAT",
    "SAMPLE_RATE",
    "SCORED_SAMPLES",
    "ModelConfig",
    "TrainingBatch",
    "as_bool_mask",
    "candidate_tensor",
    "condition_tensor",
    "normalization_scale",
    "prepare_generator_input",
    "scored_tail",
    "validate_eeg",
    "validate_scored",
    "validate_training_batch",
]

FRONTAL_CHANNELS = 7
INPUT_SAMPLES = 1536
SCORED_SAMPLES = 1024
CONTEXT_SAMPLES = INPUT_SAMPLES - SCORED_SAMPLES  # 512 = 2.56 s
SAMPLE_RATE = 200.0
MODES = 3
MODE_COMPONENTS = MODES + 1  # three ordered modes plus the retained remainder
EYE_CHANNELS = 2
FRONTAL_CHANNEL_ORDER = ("FP1", "FP2", "F3", "F4", "F7", "F8", "Fz")
#: Canonical 19-channel project order used by the existing regional branch.
FRONTAL_INDICES = (0, 1, 2, 3, 10, 11, 16)
FRONTAL_ROW_BINDING = "paper-listed order; not independently verified anatomy"
MODEL_FORMAT = "eog_clean.gan_denoising/generator/v1"
CHECKPOINT_FORMAT = "eog_clean.gan_denoising/checkpoint/v1"
CONDITION_CHANNELS = FRONTAL_CHANNELS + FRONTAL_CHANNELS * MODES + FRONTAL_CHANNELS + EYE_CHANNELS + FRONTAL_CHANNELS


def _device(value: torch.Tensor) -> torch.device:
    return value.device


def as_bool_mask(
    mask: torch.Tensor | None,
    name: str,
    batch: int,
    channels: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a Boolean ``B x C`` mask, accepting 0/1 numeric values.

    ``None`` means every channel is available.  Non-Boolean values must already
    be exactly zero or one; silently reinterpreting arbitrary magnitudes would
    hide a data-contract mistake.
    """
    if mask is None:
        return torch.ones((batch, channels), dtype=torch.bool, device=device)
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(mask).__name__}")
    if mask.shape != (batch, channels):
        raise ValueError(
            f"{name} must have shape ({batch}, {channels}), got {tuple(mask.shape)}"
        )
    if mask.device != device:
        raise ValueError(f"{name} must be on device {device}, got {mask.device}")
    if mask.dtype == torch.bool:
        return mask
    if not torch.isfinite(mask).all():
        raise ValueError(f"{name} contains nonfinite values")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError(f"{name} must contain only Boolean/0/1 values")
    return mask.to(dtype=torch.bool)


def validate_eeg(
    eeg: torch.Tensor,
    availability: torch.Tensor | None = None,
    *,
    samples: int | None = INPUT_SAMPLES,
    name: str = "eeg",
    require_finite: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate ``B x 7 x T`` floating EEG and return it with a Boolean mask."""
    if not isinstance(eeg, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(eeg).__name__}")
    if eeg.ndim != 3:
        raise ValueError(f"{name} must be B x 7 x T, got shape {tuple(eeg.shape)}")
    batch, channels, width = eeg.shape
    if channels != FRONTAL_CHANNELS:
        raise ValueError(
            f"{name} must have {FRONTAL_CHANNELS} frontal channels, got {channels}"
        )
    if samples is not None and width != samples:
        raise ValueError(f"{name} must have {samples} samples, got {width}")
    if not eeg.is_floating_point():
        raise ValueError(f"{name} must be floating point, got {eeg.dtype}")
    if require_finite and not torch.isfinite(eeg).all():
        raise ValueError(f"{name} contains nonfinite samples")
    return eeg, as_bool_mask(availability, "availability", batch, channels, eeg.device)


def validate_scored(
    value: torch.Tensor,
    availability: torch.Tensor | None = None,
    *,
    name: str = "value",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a scored ``B x 7 x 1024`` tensor and its availability mask."""
    return validate_eeg(
        value, availability, samples=SCORED_SAMPLES, name=name, require_finite=True
    )


def scored_tail(eeg: torch.Tensor, scored: int = SCORED_SAMPLES) -> torch.Tensor:
    """Last ``scored`` samples of a longer block, with shape validation."""
    if not isinstance(eeg, torch.Tensor) or eeg.ndim != 3:
        raise ValueError("eeg must be a B x 7 x T tensor")
    if eeg.shape[1] != FRONTAL_CHANNELS:
        raise ValueError(f"eeg must have {FRONTAL_CHANNELS} frontal channels")
    if eeg.shape[-1] < scored:
        raise ValueError(f"eeg needs at least {scored} samples, got {eeg.shape[-1]}")
    return eeg[..., -scored:]


def normalization_scale(
    eeg: torch.Tensor,
    availability: torch.Tensor | None = None,
    *,
    floor: float = 1e-12,
) -> torch.Tensor:
    """Per-example scalar RMS of available frontal samples, shape ``B``.

    The value is detached: normalization is a fixed transform of the input, not
    a learned or differentiated statistic.  A block with no available sample
    (or an all-zero block) returns one so the identity path stays finite.
    """
    eeg, mask = validate_eeg(eeg, availability)
    if not math.isfinite(floor) or floor < 0:
        raise ValueError(f"floor must be finite and nonnegative, got {floor!r}")
    with torch.no_grad():
        weight = mask.to(dtype=eeg.dtype).unsqueeze(-1)
        count = weight.sum(dim=(1, 2)) * eeg.shape[-1]
        energy = (eeg * weight).square().sum(dim=(1, 2))
        variance = energy / count.clamp_min(1.0)
        scale = variance.clamp_min(0).sqrt()
        return torch.where(scale > floor, scale, torch.ones_like(scale))


def prepare_generator_input(
    eeg: torch.Tensor,
    availability: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return masked normalized input, Boolean mask and detached scale."""
    eeg, mask = validate_eeg(eeg, availability)
    scale = normalization_scale(eeg, mask)
    normalized = (eeg / scale[:, None, None]) * mask.to(dtype=eeg.dtype)[..., None]
    return normalized, mask, scale


def condition_tensor(
    raw: torch.Tensor,
    modes: torch.Tensor,
    remainder: torch.Tensor,
    eyes: torch.Tensor,
    availability: torch.Tensor | None = None,
    *,
    eog_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the detached 44-channel discriminator condition.

    ``[raw7, modes21, remainder7, eyes2, mask7]`` over the scored interval.
    The mask channel is broadcast to every sample.  Unavailable EEG channels are
    zeroed identically for real and generated candidates; an optional
    ``eog_valid`` mask zeroes unavailable EOG axes without creating a new
    condition channel.  Nothing here is derived from candidate or reference
    clean EEG, so the same condition can be reused for both discriminator
    comparisons.
    """
    raw, mask = validate_scored(raw, availability, name="raw")
    batch, channels, samples = raw.shape
    if not isinstance(modes, torch.Tensor) or modes.shape != (
        batch,
        channels,
        MODES,
        samples,
    ):
        raise ValueError(
            f"modes must have shape ({batch}, {channels}, {MODES}, {samples}), "
            f"got {tuple(modes.shape) if isinstance(modes, torch.Tensor) else type(modes).__name__}"
        )
    if modes.dtype != raw.dtype or modes.device != raw.device:
        raise ValueError("modes dtype/device must match raw")
    if not torch.isfinite(modes).all():
        raise ValueError("modes contain nonfinite samples")
    if not isinstance(remainder, torch.Tensor) or remainder.shape != raw.shape:
        raise ValueError(f"remainder must have shape {tuple(raw.shape)}")
    if remainder.dtype != raw.dtype or remainder.device != raw.device:
        raise ValueError("remainder dtype/device must match raw")
    if not torch.isfinite(remainder).all():
        raise ValueError("remainder contains nonfinite samples")
    if not isinstance(eyes, torch.Tensor) or eyes.shape != (
        batch,
        EYE_CHANNELS,
        samples,
    ):
        raise ValueError(
            f"eyes must have shape ({batch}, {EYE_CHANNELS}, {samples}), got "
            f"{tuple(eyes.shape) if isinstance(eyes, torch.Tensor) else type(eyes).__name__}"
        )
    if eyes.dtype != raw.dtype or eyes.device != raw.device:
        raise ValueError("eyes dtype/device must match raw")
    if not torch.isfinite(eyes).all():
        raise ValueError("eyes contain nonfinite samples")
    if eog_valid is not None:
        eyes = eyes * as_bool_mask(
            eog_valid, "eog_valid", batch, EYE_CHANNELS, raw.device
        ).to(dtype=eyes.dtype)[..., None]
    weight = mask.to(dtype=raw.dtype)
    eeg_condition = torch.cat(
        (
            raw * weight[..., None],
            (modes * weight[:, :, None, None]).reshape(batch, channels * MODES, samples),
            remainder * weight[..., None],
        ),
        dim=1,
    )
    mask_condition = weight[..., None].expand(batch, channels, samples)
    condition = torch.cat((eeg_condition, eyes, mask_condition), dim=1)
    if condition.shape[1] != CONDITION_CHANNELS:
        raise AssertionError("condition channel contract drifted")
    return condition.detach()


def candidate_tensor(
    candidate: torch.Tensor, availability: torch.Tensor | None = None
) -> torch.Tensor:
    """Mask a scored candidate before discriminator scoring (shape unchanged)."""
    candidate, mask = validate_scored(candidate, availability, name="candidate")
    return candidate * mask.to(dtype=candidate.dtype)[..., None]


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings shared by generator, mode head and discriminator."""

    width: int = 32
    stem_kernel: int = 9
    block_kernel: int = 5
    fine_dilations: tuple[int, ...] = (1, 2, 4, 8)
    mid_dilations: tuple[int, ...] = (1, 2, 4)
    coarse_dilations: tuple[int, ...] = (1, 2, 4, 8)
    mode_head_width: int = 32
    discriminator_width: int = 32
    discriminator_blocks: int = 4

    def validate(self) -> "ModelConfig":
        if not isinstance(self.width, int) or self.width < 4:
            raise ValueError("width must be an integer of at least 4")
        for name in ("stem_kernel", "block_kernel", "mode_head_width", "discriminator_width"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.stem_kernel % 2 == 0 or self.block_kernel % 2 == 0:
            raise ValueError("temporal kernels must be odd to keep padding aligned")
        if not isinstance(self.discriminator_blocks, int) or self.discriminator_blocks < 2:
            raise ValueError("discriminator_blocks must be at least 2")
        for name in ("fine_dilations", "mid_dilations", "coarse_dilations"):
            values = getattr(self, name)
            if not values or any(
                not isinstance(value, int) or value < 1 for value in values
            ):
                raise ValueError(f"{name} must contain positive integers")
        return self

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for name in ("fine_dilations", "mid_dilations", "coarse_dilations"):
            payload[name] = list(payload[name])
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelConfig":
        fields = set(cls.__dataclass_fields__)
        unknown = sorted(set(payload) - fields)
        if unknown:
            raise ValueError(f"unknown model configuration keys: {unknown}")
        values = dict(payload)
        for name in ("fine_dilations", "mid_dilations", "coarse_dilations"):
            if name in values:
                values[name] = tuple(int(value) for value in values[name])
        return cls(**values).validate()


@dataclass
class TrainingBatch:
    """One aligned training/evaluation batch.

    ``raw`` and ``clean`` are full ``B x 7 x 1536`` blocks; ``eyes``, ``modes``
    and ``remainder`` are the mandatory privileged labels over the scored tail.
    Privileged fields may be ``None`` only so validation tests can prove the
    trainer rejects them; nominal training requires every field.
    """

    raw: torch.Tensor
    clean: torch.Tensor
    availability: torch.Tensor
    eyes: torch.Tensor | None = None
    modes: torch.Tensor | None = None
    remainder: torch.Tensor | None = None
    mode_valid: torch.Tensor | None = None
    eog_valid: torch.Tensor | None = None
    records: tuple[str, ...] = ()
    starts: tuple[int, ...] = ()
    source_hashes: Mapping[str, str] = field(default_factory=dict)

    @property
    def raw_tail(self) -> torch.Tensor:
        return scored_tail(self.raw)

    @property
    def clean_tail(self) -> torch.Tensor:
        return scored_tail(self.clean)

    @property
    def mode_targets(self) -> torch.Tensor:
        if self.modes is None or self.remainder is None:
            raise ValueError("mode targets are absent from this batch")
        return torch.cat((self.modes, self.remainder[:, :, None, :]), dim=2)

    def to(self, device: torch.device | str) -> "TrainingBatch":
        def move(value: Any) -> Any:
            return value.to(device) if isinstance(value, torch.Tensor) else value

        return TrainingBatch(
            raw=move(self.raw),
            clean=move(self.clean),
            availability=move(self.availability),
            eyes=move(self.eyes),
            modes=move(self.modes),
            remainder=move(self.remainder),
            mode_valid=move(self.mode_valid),
            eog_valid=move(self.eog_valid),
            records=self.records,
            starts=self.starts,
            source_hashes=dict(self.source_hashes),
        )


def validate_training_batch(
    batch: TrainingBatch,
    *,
    require_privileged: bool = True,
    check_vmd_identity: bool = True,
    tolerance: float = 1e-3,
) -> TrainingBatch:
    """Validate shapes, finiteness, masks and the VMD reconstruction relation.

    The returned batch fills absent optional masks with all-ones Booleans.  When
    ``require_privileged`` is true (the default for every nominal stage), the
    trainer refuses batches without measured EOG, modes or remainder.
    """
    if not isinstance(batch, TrainingBatch):
        raise ValueError(f"batch must be a TrainingBatch, got {type(batch).__name__}")
    raw, mask = validate_eeg(batch.raw, batch.availability, name="raw")
    clean, _ = validate_eeg(batch.clean, mask, name="clean")
    batch = TrainingBatch(
        raw=raw,
        clean=clean,
        availability=mask,
        eyes=batch.eyes,
        modes=batch.modes,
        remainder=batch.remainder,
        mode_valid=batch.mode_valid,
        eog_valid=batch.eog_valid,
        records=tuple(batch.records),
        starts=tuple(int(start) for start in batch.starts),
        source_hashes=dict(batch.source_hashes),
    )
    if require_privileged:
        missing = [
            name
            for name in ("eyes", "modes", "remainder")
            if getattr(batch, name) is None
        ]
        if missing:
            raise ValueError(
                "nominal training requires measured EOG and VMD labels; missing "
                + ", ".join(missing)
            )
    sample = SCORED_SAMPLES
    if batch.eyes is not None:
        if batch.eyes.shape != (raw.shape[0], EYE_CHANNELS, sample):
            raise ValueError(
                f"eyes must have shape ({raw.shape[0]}, {EYE_CHANNELS}, {sample}), "
                f"got {tuple(batch.eyes.shape)}"
            )
        if batch.eyes.dtype != raw.dtype or batch.eyes.device != raw.device:
            raise ValueError("eyes dtype/device must match raw")
        if not torch.isfinite(batch.eyes).all():
            raise ValueError("eyes contain nonfinite samples")
    if batch.modes is not None:
        expected = (raw.shape[0], FRONTAL_CHANNELS, MODES, sample)
        if batch.modes.shape != expected:
            raise ValueError(
                f"modes must have shape {expected}, got {tuple(batch.modes.shape)}"
            )
        if batch.modes.dtype != raw.dtype or batch.modes.device != raw.device:
            raise ValueError("modes dtype/device must match raw")
        if not torch.isfinite(batch.modes).all():
            raise ValueError("modes contain nonfinite samples")
    if batch.remainder is not None:
        expected = (raw.shape[0], FRONTAL_CHANNELS, sample)
        if batch.remainder.shape != expected:
            raise ValueError(
                f"remainder must have shape {expected}, got {tuple(batch.remainder.shape)}"
            )
        if batch.remainder.dtype != raw.dtype or batch.remainder.device != raw.device:
            raise ValueError("remainder dtype/device must match raw")
        if not torch.isfinite(batch.remainder).all():
            raise ValueError("remainder contains nonfinite samples")
    filled_mode_valid = as_bool_mask(
        batch.mode_valid, "mode_valid", raw.shape[0], FRONTAL_CHANNELS, raw.device
    )
    filled_eog_valid = as_bool_mask(
        batch.eog_valid, "eog_valid", raw.shape[0], EYE_CHANNELS, raw.device
    )
    batch.mode_valid = filled_mode_valid
    batch.eog_valid = filled_eog_valid
    if check_vmd_identity and batch.modes is not None and batch.remainder is not None:
        reconstructed = batch.modes.sum(dim=2) + batch.remainder
        error = (batch.raw_tail - reconstructed).abs().amax(dim=(1, 2))
        scale = batch.raw_tail.square().mean(dim=(1, 2)).sqrt()
        allowed = tolerance * scale + 1e-6
        if bool((error > allowed).any()):
            raise ValueError(
                "VMD modes plus retained remainder do not reconstruct the scored "
                "dirty input within tolerance"
            )
    return batch
