"""Generator-only deployment, export parity and exact regional assembly.

The exported artifact contains the frontal generator weights, its architecture
configuration and deployment metadata.  The training-only mode head, conditional
discriminator, measured EOG, VMD labels and every optimizer/scheduler are absent.
The public runtime surface is exactly ``front`` EEG ``B x 7 x 1536`` plus an
optional Boolean availability mask; the returned cleaned block is ``B x 7 x
1024`` over the scored tail.

Regional assembly replaces only the declared frontal rows of the original
full-montage input.  Non-frontal rows are copied byte-for-byte from the caller's
tensor, corrections are never fed back into the non-frontal branch, and no dB
values are added.  This mirrors the project convention
``FP1, FP2, F3, F4, F7, F8, Fz`` at canonical indices ``(0, 1, 2, 3, 10, 11,
16)``.  That row binding is the existing paper-list convention, not newly
verified anatomy, and is carried in the export metadata.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..data import sha256
from .contracts import (
    CONTEXT_SAMPLES,
    FRONTAL_CHANNEL_ORDER,
    FRONTAL_CHANNELS,
    FRONTAL_INDICES,
    FRONTAL_ROW_BINDING,
    INPUT_SAMPLES,
    MODEL_FORMAT,
    SAMPLE_RATE,
    SCORED_SAMPLES,
    ModelConfig,
    as_bool_mask,
)
from .models import FrontalGanModules, FrontalGenerator, GeneratorOutput

__all__ = [
    "DEPLOYMENT_FORMAT",
    "FrontalCleaner",
    "assemble_regional",
    "deployment_metadata",
    "evaluate_native_windows",
    "export_generator",
    "export_parity",
    "load_generator",
    "read_export_metadata",
    "runtime_audit",
    "split_frontal",
]

DEPLOYMENT_FORMAT = MODEL_FORMAT
_FORBIDDEN_STATE_PREFIXES = ("mode_head", "discriminator", "probe", "vmd", "optimizer")
_FORBIDDEN_ARGUMENTS = (
    "eyes",
    "eog",
    "modes",
    "mode",
    "remainder",
    "vmd",
    "clean",
    "target",
    "discriminator",
    "condition",
)


def _generator(source: Any) -> FrontalGenerator:
    """Extract a generator from the trainer container, or accept one directly."""
    if isinstance(source, FrontalCleaner):
        return source.generator
    if isinstance(source, FrontalGenerator):
        return source
    if isinstance(source, FrontalGanModules):
        return source.generator
    if isinstance(source, nn.Module) and isinstance(
        getattr(source, "generator", None), FrontalGenerator
    ):
        return source.generator
    raise ValueError(
        "export source must be a FrontalGenerator, FrontalGanModules or "
        f"FrontalCleaner, got {type(source).__name__}"
    )


def deployment_metadata(
    config: ModelConfig | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fixed metadata required to interpret a deployed frontal cleaner."""
    resolved = (config or ModelConfig()).validate()
    payload: dict[str, Any] = {
        "format": DEPLOYMENT_FORMAT,
        "frontend": "frontal EEG only",
        "channel_order": list(FRONTAL_CHANNEL_ORDER),
        "frontal_channels": FRONTAL_CHANNELS,
        "frontal_indices": list(FRONTAL_INDICES),
        "row_binding": FRONTAL_ROW_BINDING,
        "sample_rate_hz": float(SAMPLE_RATE),
        "input_samples": INPUT_SAMPLES,
        "scored_samples": SCORED_SAMPLES,
        "context_samples": CONTEXT_SAMPLES,
        "input_seconds": INPUT_SAMPLES / SAMPLE_RATE,
        "scored_seconds": SCORED_SAMPLES / SAMPLE_RATE,
        "context_seconds": CONTEXT_SAMPLES / SAMPLE_RATE,
        "units": "preserved physical input units; no unit conversion is applied",
        "normalization": (
            "one detached per-example RMS scale from available frontal samples; "
            "the artifact is multiplied by the same scale"
        ),
        "masking": (
            "unavailable channels are zeroed before the network and their "
            "corrections are forced to zero (exact pass-through)"
        ),
        "padding": "zero padding in temporal convolutions; aligned linear interpolation",
        "anti_aliasing": (
            "fixed five-tap binomial blur plus 2x average pooling before each "
            "temporal reduction, followed by a learned three-tap refinement"
        ),
        "causal": False,
        "offline_block_inference": True,
        "future_context_used": True,
        "streaming_supported": False,
        "required_inputs": [
            "eeg: B x 7 x 1536 at 200 Hz",
            "availability: optional B x 7 Boolean",
        ],
        "removed_training_modules": ["mode_head", "discriminator"],
        "privileged_inputs": [],
        "model_config": resolved.to_dict(),
    }
    if metadata:
        for key, value in metadata.items():
            key = str(key)
            if key in payload and key not in {"row_binding", "format"}:
                equivalent = payload[key] == value
                if isinstance(payload[key], list) and isinstance(value, (list, tuple)):
                    equivalent = payload[key] == list(value)
                if not equivalent:
                    raise ValueError(
                        f"deployment metadata key {key!r} differs from the fixed contract"
                    )
                continue
            payload[key] = value
    if list(payload["channel_order"]) != list(FRONTAL_CHANNEL_ORDER):
        raise ValueError("deployment channel order differs from the fixed contract")
    return payload


def _validate_state(state: Mapping[str, Any]) -> None:
    if not isinstance(state, Mapping) or not state:
        raise ValueError("generator state must be a nonempty mapping")
    forbidden = sorted(
        key
        for key in state
        if any(str(key).startswith(prefix) for prefix in _FORBIDDEN_STATE_PREFIXES)
    )
    if forbidden:
        raise ValueError(
            "deployment export contains training-only parameters: " + ", ".join(forbidden)
        )
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("generator state contains non-tensor values")


def export_generator(
    path: str | Path,
    source: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically export only the generator plus deployment metadata.

    Returns the exact payload written.  No measured EOG, VMD label, mode head,
    discriminator or optimizer can enter the file: the state mapping is checked
    for forbidden prefixes before the temporary file is replaced.
    """
    generator = _generator(source)
    config = generator.config
    state = {key: value.detach().cpu() for key, value in generator.state_dict().items()}
    _validate_state(state)
    payload = {
        "format": DEPLOYMENT_FORMAT,
        "model_config": config.to_dict(),
        "state_dict": state,
        "metadata": deployment_metadata(config, metadata),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    return payload


def load_generator(
    path: str | Path,
    *,
    map_location: torch.device | str = "cpu",
    strict: bool = True,
) -> "FrontalCleaner":
    """Load and validate a generator-only export."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("format") != DEPLOYMENT_FORMAT:
        raise ValueError("file is not a frontal GAN generator export")
    config = ModelConfig.from_dict(payload["model_config"])
    state = payload.get("state_dict")
    _validate_state(state)
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("export is missing deployment metadata")
    if list(metadata.get("channel_order", [])) != list(FRONTAL_CHANNEL_ORDER):
        raise ValueError("export channel order differs from the fixed contract")
    if int(metadata.get("input_samples", -1)) != INPUT_SAMPLES:
        raise ValueError("export input length differs from the fixed contract")
    if int(metadata.get("scored_samples", -1)) != SCORED_SAMPLES:
        raise ValueError("export scored length differs from the fixed contract")
    generator = FrontalGenerator(config)
    generator.load_state_dict(state, strict=strict)
    generator.eval()
    return FrontalCleaner(generator, config=config, metadata=metadata)


class FrontalCleaner(nn.Module):
    """Deployment wrapper with an EEG-only public forward surface.

    ``forward`` returns only the cleaned ``B x 7 x 1024`` block.  ``predict``
    additionally returns the artifact and the detached normalization scale for
    diagnostics.  Neither method accepts measured EOG, VMD labels, clean EEG or
    discriminator state.
    """

    def __init__(
        self,
        generator: FrontalGenerator,
        *,
        config: ModelConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(generator, FrontalGenerator):
            raise ValueError("generator must be a FrontalGenerator")
        self.generator = generator
        self.config = (config or generator.config).validate()
        self.metadata = deployment_metadata(self.config, metadata)

    def forward(
        self, eeg: torch.Tensor, availability: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.generator(eeg, availability).cleaned

    def predict(
        self, eeg: torch.Tensor, availability: torch.Tensor | None = None
    ) -> GeneratorOutput:
        return self.generator(eeg, availability)

    @property
    def input_samples(self) -> int:
        return INPUT_SAMPLES

    @property
    def scored_samples(self) -> int:
        return SCORED_SAMPLES

    @property
    def channel_order(self) -> tuple[str, ...]:
        return FRONTAL_CHANNEL_ORDER


def read_export_metadata(path: str | Path) -> dict[str, Any]:
    """Read metadata without instantiating a model (weights-only safe)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("format") != DEPLOYMENT_FORMAT:
        raise ValueError("file is not a frontal GAN generator export")
    metadata = dict(payload.get("metadata") or {})
    metadata["sha256"] = sha256(path)
    return metadata


def runtime_audit(cleaner: FrontalCleaner | str | Path) -> dict[str, Any]:
    """Verify that the runtime graph exposes only EEG + availability.

    The audit checks (a) the exported state mapping, (b) the wrapper's public
    signature, (c) the absence of mode-head/discriminator submodules and (d) a
    finite EEG-only forward.  It is a software boundary check, not evidence of
    scientific validity.
    """
    if isinstance(cleaner, (str, Path)):
        cleaner = load_generator(cleaner)
    if not isinstance(cleaner, FrontalCleaner):
        raise ValueError("runtime_audit expects a FrontalCleaner or export path")
    parameters = inspect.signature(FrontalCleaner.forward).parameters
    argument_names = [
        name for name in parameters if name not in {"self", "eeg", "availability"}
    ]
    forbidden = [
        name
        for name in inspect.signature(FrontalCleaner.forward).parameters
        if any(token in name.lower() for token in _FORBIDDEN_ARGUMENTS)
    ]
    if argument_names or forbidden:
        raise ValueError(
            "deployment forward exposes unexpected arguments: "
            + ", ".join(sorted(set(argument_names + forbidden)))
        )
    training_modules = [
        name
        for name in ("mode_head", "discriminator", "optimizer", "vmd", "eog")
        if hasattr(cleaner, name) or hasattr(cleaner.generator, name)
    ]
    if training_modules:
        raise ValueError(
            "deployment wrapper exposes training modules: " + ", ".join(training_modules)
        )
    _validate_state(cleaner.generator.state_dict())
    was_training = cleaner.training
    cleaner.eval()
    try:
        with torch.no_grad():
            parameter = next(cleaner.generator.parameters())
            block = torch.zeros(1, FRONTAL_CHANNELS, INPUT_SAMPLES,
                                device=parameter.device, dtype=parameter.dtype)
            output = cleaner(block)
    finally:
        if was_training:
            cleaner.train()
    if output.shape != (1, FRONTAL_CHANNELS, SCORED_SAMPLES):
        raise RuntimeError("deployment forward returned an unexpected shape")
    if not torch.isfinite(output).all():
        raise RuntimeError("deployment forward returned nonfinite values")
    return {
        "format": cleaner.metadata.get("format", DEPLOYMENT_FORMAT),
        "arguments": ["eeg", "availability"],
        "privileged_inputs": [],
        "training_modules_present": [],
        "output_shape": list(output.shape),
        "finite": True,
        "eeg_only": True,
        "vmd_dependency": False,
        "eog_dependency": False,
        "discriminator_dependency": False,
    }


def evaluate_native_windows(
    cleaner: "FrontalCleaner | str | Path",
    windows: Sequence[Mapping[str, Any]],
    *,
    fs: float = SAMPLE_RATE,
) -> dict[str, Any]:
    """Frozen generator-only assessment of native windows without clean truth.

    Each window supplies one ``7 x 1536`` frontal block and an optional Boolean
    availability mask.  The output reports descriptive native complexity change
    and explicit absent channels; it never computes paired-clean SNR or
    reconstruction error.  The generator is frozen in eval mode with no VMD,
    measured EOG, discriminator or adaptation.  This helper is suitable for the
    OSF case where FP1/FP2 are absent and must be declared, not imputed.
    """
    from .evaluation import native_complexity_change, signal_validity

    if isinstance(cleaner, (str, Path)):
        cleaner = load_generator(cleaner)
    elif not isinstance(cleaner, FrontalCleaner):
        cleaner = FrontalCleaner(_generator(cleaner))
    if not windows:
        raise ValueError("windows must not be empty")
    device = next(cleaner.parameters()).device
    measures = ("hfd", "spectral_entropy", "permutation_entropy", "sample_entropy")
    rows: list[dict[str, Any]] = []
    collected: dict[str, list[float]] = {name: [] for name in measures}
    was_training = cleaner.training
    cleaner.eval()
    try:
        with torch.no_grad():
            for index, window in enumerate(windows):
                value = window.get("eeg", window.get("raw"))
                if value is None:
                    raise ValueError("each native window needs an 'eeg' or 'raw' block")
                array = np.asarray(value, dtype=np.float32)
                if array.shape != (FRONTAL_CHANNELS, INPUT_SAMPLES):
                    raise ValueError(
                        "native window eeg must have shape "
                        f"({FRONTAL_CHANNELS}, {INPUT_SAMPLES}), got {array.shape}"
                    )
                mask = as_bool_mask(
                    None
                    if window.get("availability") is None
                    else torch.as_tensor(window["availability"])
                    .reshape(1, FRONTAL_CHANNELS)
                    .cpu(),
                    "availability",
                    1,
                    FRONTAL_CHANNELS,
                    torch.device("cpu"),
                ).to(device)
                block = torch.as_tensor(array, dtype=torch.float32, device=device).unsqueeze(0)
                cleaned = cleaner(block, mask)[0].cpu().numpy()
                raw_tail = array[:, -SCORED_SAMPLES:]
                availability = mask[0].cpu().tolist()
                channel_changes = []
                for channel in range(FRONTAL_CHANNELS):
                    if not availability[channel]:
                        channel_changes.append(None)
                        continue
                    change = native_complexity_change(
                        raw_tail[channel], cleaned[channel], fs=fs
                    )
                    channel_changes.append(change)
                    for name in measures:
                        if change["change"][name] is not None:
                            collected[name].append(float(change["change"][name]))
                window_change = {
                    name: (
                        float(
                            np.mean(
                                [
                                    change["change"][name]
                                    for change in channel_changes
                                    if change is not None
                                    and change["change"][name] is not None
                                ]
                            )
                        )
                        if any(
                            change is not None and change["change"][name] is not None
                            for change in channel_changes
                        )
                        else None
                    )
                    for name in measures
                }
                rows.append(
                    {
                        "index": index,
                        "record": window.get("record"),
                        "start": window.get("start"),
                        "availability": availability,
                        "absent_channels": [
                            name
                            for name, available in zip(FRONTAL_CHANNEL_ORDER, availability)
                            if not available
                        ],
                        "raw_validity": [
                            signal_validity(raw_tail[channel])
                            for channel in range(FRONTAL_CHANNELS)
                        ],
                        "output_validity": [
                            signal_validity(cleaned[channel])
                            for channel in range(FRONTAL_CHANNELS)
                        ],
                        "complexity_change": window_change,
                        "per_channel_complexity_change": channel_changes,
                    }
                )
    finally:
        if was_training:
            cleaner.train()
    aggregate = {
        name: (float(np.mean(values)) if values else None)
        for name, values in collected.items()
    }
    return {
        "windows": rows,
        "window_count": len(rows),
        "aggregate_change": aggregate,
        "defined_change_counts": {
            name: len(collected[name]) for name in measures
        },
        "sample_rate_hz": float(fs),
        "frozen": True,
        "paired_clean_reference": False,
        "paired_snr_available": False,
        "vmd_used": False,
        "eog_used": False,
        "discriminator_used": False,
        "scope": "descriptive_native_complexity_change_not_error_against_clean_truth",
    }


def split_frontal(
    original: torch.Tensor, indices: tuple[int, ...] = FRONTAL_INDICES
) -> torch.Tensor:
    """Return the declared frontal rows of a full-montage block."""
    if not isinstance(original, torch.Tensor) or original.ndim < 2:
        raise ValueError("original must be a tensor with a channel axis")
    if max(indices) >= original.shape[-2]:
        raise ValueError("original does not contain every declared frontal row")
    frontal = original[..., list(indices), :]
    if frontal.shape[-2] != FRONTAL_CHANNELS:
        raise AssertionError("frontal row selection drifted")
    return frontal


def assemble_regional(
    original: torch.Tensor,
    frontal_cleaned: torch.Tensor,
    indices: tuple[int, ...] = FRONTAL_INDICES,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Replace only frontal rows; leave every non-frontal row untouched.

    ``original`` is ``... x C x T`` (the project's prepared montage is
    ``B x 19 x T``) and ``frontal_cleaned`` is ``... x 7 x T``.  The returned
    tensor is a disjoint regional assembly: no non-frontal value is modified and
    no frontal correction is propagated into another region.
    """
    if not isinstance(original, torch.Tensor):
        raise ValueError("original must be a torch.Tensor")
    if not isinstance(frontal_cleaned, torch.Tensor):
        raise ValueError("frontal_cleaned must be a torch.Tensor")
    if original.ndim < 2 or frontal_cleaned.ndim != original.ndim:
        raise ValueError("original and frontal_cleaned must share a rank")
    if original.shape[:-2] != frontal_cleaned.shape[:-2]:
        raise ValueError("original and frontal_cleaned batch axes differ")
    if original.shape[-1] != frontal_cleaned.shape[-1]:
        raise ValueError("original and frontal_cleaned sample counts differ")
    if frontal_cleaned.shape[-2] != FRONTAL_CHANNELS:
        raise ValueError(
            f"frontal_cleaned must have {FRONTAL_CHANNELS} rows, "
            f"got {frontal_cleaned.shape[-2]}"
        )
    if len(indices) != FRONTAL_CHANNELS or len(set(indices)) != FRONTAL_CHANNELS or min(indices) < 0 or max(indices) >= original.shape[-2]:
        raise ValueError("indices must select seven distinct rows inside original")
    if frontal_cleaned.dtype != original.dtype or frontal_cleaned.device != original.device:
        raise ValueError("original and frontal_cleaned dtype/device must match")
    output = original if inplace else original.clone()
    output[..., list(indices), :] = frontal_cleaned
    # Prove the non-frontal rows are byte-identical.
    keep = [row for row in range(original.shape[-2]) if row not in set(indices)]
    if keep and not torch.equal(output[..., keep, :], original[..., keep, :]):
        raise AssertionError("regional assembly modified a non-frontal row")
    return output


def export_parity(
    path: str | Path,
    source: Any,
    eeg: torch.Tensor,
    availability: torch.Tensor | None = None,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare a live generator with its reloaded export on the same input."""
    generator = _generator(source)
    cleaner = load_generator(path).to(device=eeg.device, dtype=eeg.dtype)
    was_training = generator.training
    generator.eval()
    try:
        with torch.no_grad():
            expected = generator(eeg, availability)
            actual = cleaner(eeg, availability)
    finally:
        if was_training:
            generator.train()
    difference = (expected.cleaned - actual).abs().max()
    if not torch.allclose(expected.cleaned, actual, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"reloaded generator differs from source (max abs {float(difference):.3e})"
        )
    return {
        "max_abs_difference": float(difference),
        "atol": float(atol),
        "rtol": float(rtol),
        "identical": bool(torch.equal(expected.cleaned, actual)),
        "sha256": sha256(path),
    }
