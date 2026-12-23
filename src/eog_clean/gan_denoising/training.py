"""Staged, resumable training for the frontal VMD-guided GAN.

The trainer owns scheduling and serialization; objective mathematics lives in
``objectives.py`` and exact evaluation lives in ``evaluation.py``.  Every nominal
step validates privileged labels before use:

* measured HEOG/VEOG ``B x 2 x 1024`` must be present;
* VMD modes ``B x 7 x 3 x 1024`` and retained remainder ``B x 7 x 1024`` must be
  present, finite and reconstruct the scored dirty input within tolerance;
* at least one channel must be available and at least one VMD label valid.

Ownership rules for the conditional GAN match METHODOLOGY.md section 4.  During
discriminator updates the generated waveform is produced under ``no_grad`` and
the hinge loss updates only D.  During generator updates D parameters are frozen
but its derivative still reaches G through the adversarial logits.  Real and fake
candidates are scored under the same detached 44-channel condition.

Stages are explicit and versioned: supervised warm-up, optional weak complexity
matching, then optional adversarial training.  A full checkpoint contains G, the
mode head, D, both optimizers, both schedulers, the AMP scaler when used, progress,
history, selection state and Python/NumPy/Torch RNG state.  Deployment export is
generator-only and is handled by :mod:`eog_clean.gan_denoising.inference`.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..campaign_contracts import json_safe
from .contracts import (
    CHECKPOINT_FORMAT,
    FRONTAL_CHANNELS,
    SCORED_SAMPLES,
    SAMPLE_RATE,
    ModelConfig,
    TrainingBatch,
    normalization_scale,
    validate_training_batch,
)
from .evaluation import paired_reconstruction, preservation, probe_response
from .inference import export_generator
from .models import FrontalGanModules, GeneratorOutput
from .objectives import DEFAULT_WEIGHTS, WEIGHT_NAMES, compute_generator_losses, discriminator_hinge

__all__ = [
    "DEFAULT_STAGES",
    "ProbeConfig",
    "SelectionConfig",
    "StageConfig",
    "Trainer",
    "TrainingConfig",
    "FrontalGanTrainer",
    "default_stages",
]

EPS = 1e-12


def _finite_number(value: Any, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero and number < 0:
        raise ValueError(f"{name} must be nonnegative, got {value!r}")
    if not allow_zero and number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _resolve_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    resolved = dict(DEFAULT_WEIGHTS)
    if weights is None:
        return resolved
    if not isinstance(weights, Mapping):
        raise ValueError("stage weights must be a mapping")
    unknown = sorted(set(weights) - set(WEIGHT_NAMES))
    if unknown:
        raise ValueError(f"unknown stage weight names: {unknown}")
    for name, value in weights.items():
        resolved[name] = _finite_number(value, f"weight {name}")
    return resolved


@dataclass(frozen=True)
class ProbeConfig:
    """Differential neural-probe construction used by the preservation term."""

    enabled: bool = True
    amplitude: float = 0.5
    bands_hz: tuple[tuple[float, float], ...] = (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 12.0),
        (12.0, 30.0),
        (30.0, 40.0),
    )
    seed_offset: int = 7919

    def validate(self) -> "ProbeConfig":
        _finite_number(self.amplitude, "probe amplitude")
        if not self.bands_hz:
            raise ValueError("probe bands cannot be empty")
        for low, high in self.bands_hz:
            low = _finite_number(low, "probe band low")
            high = _finite_number(high, "probe band high")
            if high <= low:
                raise ValueError("probe bands require high > low")
            if high > SAMPLE_RATE / 2:
                raise ValueError("probe band exceeds the Nyquist frequency")
        if not isinstance(self.seed_offset, int) or self.seed_offset < 0:
            raise ValueError("probe seed_offset must be a nonnegative integer")
        return self


@dataclass(frozen=True)
class SelectionConfig:
    """Preservation gates and removal-benefit selection rule."""

    max_rms_change: float = 0.01
    max_covariance_change: float = 0.02
    max_band_error_db: float = 0.5
    max_clean_cc_error: float = 0.005
    max_probe_nrmse: float = 0.10
    probe_gain_min: float = 0.95
    probe_gain_max: float = 1.05
    min_removal_benefit: float = 0.0
    require_probes: bool = True

    def validate(self) -> "SelectionConfig":
        for name in (
            "max_rms_change",
            "max_covariance_change",
            "max_band_error_db",
            "max_clean_cc_error",
            "max_probe_nrmse",
            "probe_gain_min",
            "probe_gain_max",
            "min_removal_benefit",
        ):
            _finite_number(getattr(self, name), name)
        if self.probe_gain_max < self.probe_gain_min:
            raise ValueError("probe gain bounds are reversed")
        return self


@dataclass(frozen=True)
class StageConfig:
    """One explicit training stage and its frozen loss weights."""

    name: str
    epochs: int = 1
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    adversarial: bool = False
    discriminator_updates: int = 1
    generator_updates: int = 1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "StageConfig":
        if self.name not in {"supervised", "complexity", "adversarial"}:
            raise ValueError(
                "stage name must be supervised, complexity or adversarial, "
                f"got {self.name!r}"
            )
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("stage epochs must be a positive integer")
        if self.name == "adversarial" and not self.adversarial:
            raise ValueError("the adversarial stage must enable adversarial training")
        if self.name != "adversarial" and self.adversarial:
            raise ValueError("only the adversarial stage may enable adversarial training")
        if not isinstance(self.discriminator_updates, int) or self.discriminator_updates < 0:
            raise ValueError("discriminator_updates must be a nonnegative integer")
        if not isinstance(self.generator_updates, int) or self.generator_updates < 1:
            raise ValueError("generator_updates must be a positive integer")
        _resolve_weights(self.weights)
        return self

    def resolved_weights(self) -> dict[str, float]:
        return _resolve_weights(self.weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "epochs": int(self.epochs),
            "weights": self.resolved_weights(),
            "adversarial": bool(self.adversarial),
            "discriminator_updates": int(self.discriminator_updates),
            "generator_updates": int(self.generator_updates),
        }


def default_stages() -> tuple[StageConfig, ...]:
    """The versioned default schedule: supervised, complexity, adversarial."""
    supervised = dict(DEFAULT_WEIGHTS)
    complexity = {**supervised, "higuchi": 0.05, "spectral_entropy": 0.05}
    adversarial = {**complexity, "adversarial": 0.05}
    return (
        StageConfig("supervised", epochs=1, weights=supervised),
        StageConfig("complexity", epochs=1, weights=complexity),
        StageConfig(
            "adversarial",
            epochs=1,
            weights=adversarial,
            adversarial=True,
        ),
    )


DEFAULT_STAGES = default_stages()


@dataclass(frozen=True)
class TrainingConfig:
    """Serializable training policy; every weight and schedule is explicit."""

    model: ModelConfig = field(default_factory=ModelConfig)
    stages: tuple[StageConfig, ...] = field(default_factory=default_stages)
    learning_rate: float = 1e-4
    discriminator_learning_rate: float = 1e-4
    betas: tuple[float, float] = (0.5, 0.999)
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    steps_per_epoch: int = 100
    seed: int = 42
    device: str = "cpu"
    checkpoint_every: int = 50
    lr_decay: float = 0.5
    amp: bool = False
    fs: float = SAMPLE_RATE
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "TrainingConfig":
        if not isinstance(self.model, ModelConfig):
            raise ValueError("model must be a ModelConfig")
        self.model.validate()
        if not self.stages:
            raise ValueError("at least one training stage is required")
        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("training stage names must be unique")
        for stage in self.stages:
            if not isinstance(stage, StageConfig):
                raise ValueError("stages must contain StageConfig values")
            stage.validate()
        _finite_number(self.learning_rate, "learning_rate", allow_zero=False)
        _finite_number(
            self.discriminator_learning_rate,
            "discriminator_learning_rate",
            allow_zero=False,
        )
        for name, value in zip(("beta1", "beta2"), self.betas):
            value = _finite_number(value, name)
            if value >= 1:
                raise ValueError(f"{name} must be below one")
        _finite_number(self.weight_decay, "weight_decay")
        _finite_number(self.gradient_clip, "gradient_clip")
        if not isinstance(self.steps_per_epoch, int) or self.steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")
        if not isinstance(self.checkpoint_every, int) or self.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be a nonnegative integer")
        decay = _finite_number(self.lr_decay, "lr_decay", allow_zero=False)
        if decay > 1:
            raise ValueError("lr_decay must not exceed one")
        _finite_number(self.fs, "fs", allow_zero=False)
        if self.fs != SAMPLE_RATE:
            raise ValueError(f"fs must equal the fixed {SAMPLE_RATE} Hz contract")
        self.probe.validate()
        self.selection.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model"] = self.model.to_dict()
        payload["stages"] = [stage.to_dict() for stage in self.stages]
        payload["betas"] = [float(value) for value in self.betas]
        payload["probe"] = {
            **asdict(self.probe),
            "bands_hz": [list(band) for band in self.probe.bands_hz],
        }
        payload["selection"] = asdict(self.selection)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrainingConfig":
        if not isinstance(payload, Mapping):
            raise ValueError("training configuration must be a mapping")
        values = dict(payload)
        values["model"] = ModelConfig.from_dict(values.get("model", {}))
        values["stages"] = tuple(
            StageConfig(
                name=str(stage["name"]),
                epochs=int(stage.get("epochs", 1)),
                weights=dict(stage.get("weights", {})),
                adversarial=bool(stage.get("adversarial", False)),
                discriminator_updates=int(stage.get("discriminator_updates", 1)),
                generator_updates=int(stage.get("generator_updates", 1)),
            )
            for stage in values.get("stages", [])
        )
        values["betas"] = tuple(float(value) for value in values.get("betas", (0.5, 0.999)))
        probe = values.get("probe", {})
        values["probe"] = ProbeConfig(
            enabled=bool(probe.get("enabled", True)),
            amplitude=float(probe.get("amplitude", 0.5)),
            bands_hz=tuple(
                (float(low), float(high))
                for low, high in probe.get(
                    "bands_hz", ProbeConfig().bands_hz
                )
            ),
            seed_offset=int(probe.get("seed_offset", 7919)),
        )
        selection = values.get("selection", {})
        values["selection"] = SelectionConfig(**selection)
        return cls(**values).validate()


def _mean_defined(values: Iterable[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


class FrontalGanTrainer:
    """Staged trainer with explicit G/D ownership and complete resume state."""

    def __init__(
        self,
        config: TrainingConfig | None = None,
        *,
        output_dir: str | Path | None = None,
        modules: FrontalGanModules | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = (config or TrainingConfig()).validate()
        self.device = torch.device(device or self.config.device)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        # Seed before constructing modules so an uninterrupted run and a resumed
        # run start from identical initialization when no modules are supplied.
        self._seed_everything()
        self.modules = modules or FrontalGanModules(self.config.model)
        self.modules.to(self.device)
        self.generator = self.modules.generator
        self.mode_head = self.modules.mode_head
        self.discriminator = self.modules.discriminator
        generator_parameters = list(self.generator.parameters()) + list(
            self.mode_head.parameters()
        )
        self.generator_optimizer = torch.optim.Adam(
            generator_parameters,
            lr=self.config.learning_rate,
            betas=self.config.betas,
            weight_decay=self.config.weight_decay,
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=self.config.discriminator_learning_rate,
            betas=self.config.betas,
            weight_decay=self.config.weight_decay,
        )
        self.generator_scheduler = torch.optim.lr_scheduler.StepLR(
            self.generator_optimizer, step_size=1, gamma=self.config.lr_decay
        )
        self.discriminator_scheduler = torch.optim.lr_scheduler.StepLR(
            self.discriminator_optimizer, step_size=1, gamma=self.config.lr_decay
        )
        try:
            self.scaler = torch.amp.GradScaler(
                self.device.type, enabled=bool(self.config.amp and self.device.type == "cuda")
            )
        except TypeError:  # older torch signature
            self.scaler = torch.cuda.amp.GradScaler(
                enabled=bool(self.config.amp and self.device.type == "cuda")
            )
        self.state: dict[str, int] = {
            "stage_index": 0,
            "epoch": 0,
            "step": 0,
            "global_step": 0,
        }
        self.history: list[dict[str, Any]] = []
        self.selection: dict[str, Any] = {
            "best_score": None,
            "best_step": None,
            "best_path": None,
            "best_metrics": None,
            "last_metrics": None,
            "feasible": False,
            "none_qualified": True,
        }
        self.last_metrics: dict[str, float] | None = None

    # ------------------------------------------------------------------ seeds
    def _seed_everything(self) -> None:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed % (2**32))
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

    def _rng_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _restore_rng_state(self, state: Mapping[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and "cuda" in state:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])

    # --------------------------------------------------------------- batches
    def _prepare(self, batch: TrainingBatch, *, require_privileged: bool = True) -> TrainingBatch:
        validated = validate_training_batch(
            batch,
            require_privileged=require_privileged,
            check_vmd_identity=require_privileged,
        )
        if not bool(validated.availability.any()):
            raise ValueError("batch has no available frontal channel")
        if require_privileged:
            if validated.modes is None or validated.remainder is None or validated.eyes is None:
                raise ValueError("privileged labels disappeared during validation")
            if not bool(validated.mode_valid.any()):
                raise ValueError("batch has no valid VMD mode label")
            if not bool(validated.eog_valid.any()):
                raise ValueError("batch has no valid measured EOG axis")
        return validated.to(self.device)

    # --------------------------------------------------------------- probe
    def _probe(self, batch: TrainingBatch, key: int) -> torch.Tensor:
        """Deterministic multi-band differential probe over the scored tail."""
        settings = self.config.probe
        generator = torch.Generator(device="cpu").manual_seed(
            int(self.config.seed) + int(settings.seed_offset) + int(key)
        )
        raw = batch.raw
        batch_size = raw.shape[0]
        count = len(settings.bands_hz)
        choice = torch.randint(count, (batch_size,), generator=generator)
        fraction = torch.rand(batch_size, generator=generator)
        phase = torch.rand(batch_size, generator=generator) * (2 * math.pi)
        second = torch.rand(batch_size, generator=generator) * (2 * math.pi)
        times = torch.arange(SCORED_SAMPLES, dtype=raw.dtype) / float(self.config.fs)
        low = torch.tensor([band[0] for band in settings.bands_hz], dtype=raw.dtype)[choice]
        high = torch.tensor([band[1] for band in settings.bands_hz], dtype=raw.dtype)[choice]
        frequency = low + fraction * (high - low)
        wave = torch.sin(
            2 * math.pi * frequency[:, None] * times[None, :] + phase[:, None]
        ) + 0.5 * torch.cos(
            2 * math.pi * frequency[:, None] * times[None, :] + second[:, None]
        )
        wave = wave / wave.square().mean(-1, keepdim=True).clamp_min(EPS).sqrt()
        # Draw on CPU for reproducible probes, then move the completed waveform
        # before combining it with input-derived amplitudes on CUDA.
        wave = wave.to(device=raw.device, dtype=raw.dtype)
        scale = normalization_scale(raw, batch.availability).to(raw.device)
        amplitude = float(settings.amplitude) * scale
        probe = torch.zeros_like(raw)
        probe[:, :, -SCORED_SAMPLES:] = (
            amplitude[:, None, None]
            * wave[:, None, :]
            * batch.availability.to(raw.dtype)[:, :, None]
        )
        return probe

    # ------------------------------------------------------------- forwards
    def _generator_outputs(
        self,
        batch: TrainingBatch,
        *,
        include_probe: bool,
        include_identity: bool,
        key: int,
    ) -> dict[str, torch.Tensor | None]:
        output = self.generator(
            batch.raw, batch.availability, return_features=True
        )
        if output.features is None:
            raise RuntimeError("generator did not expose features for the mode head")
        mode_prediction = self.mode_head(output.features, batch.availability)
        mode_prediction = mode_prediction * output.normalization_scale[:, None, None, None]
        identity_output = (
            self.generator(batch.clean, batch.availability).cleaned
            if include_identity
            else None
        )
        probe_output = None
        probe_target = None
        if include_probe and self.config.probe.enabled:
            probe = self._probe(batch, key)
            probe_output = self.generator(
                batch.raw + probe, batch.availability
            ).cleaned
            probe_target = probe[..., -SCORED_SAMPLES:]
        return {
            "output": output,
            "mode_prediction": mode_prediction,
            "identity_output": identity_output,
            "probe_output": probe_output,
            "probe_target": probe_target,
        }

    def _losses(
        self,
        batch: TrainingBatch,
        stage: StageConfig,
        *,
        include_probe: bool,
        include_identity: bool,
        key: int,
        adversarial_logits: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
        branches = self._generator_outputs(
            batch,
            include_probe=include_probe,
            include_identity=include_identity,
            key=key,
        )
        output = branches["output"]
        if not isinstance(output, GeneratorOutput):
            raise RuntimeError("generator branch did not return GeneratorOutput")
        prediction = output.cleaned
        losses = compute_generator_losses(
            prediction,
            batch.clean_tail,
            raw=batch.raw_tail,
            identity_output=branches["identity_output"],  # type: ignore[arg-type]
            probe_output=branches["probe_output"],  # type: ignore[arg-type]
            probe_baseline=prediction if branches["probe_output"] is not None else None,
            probe=branches["probe_target"],  # type: ignore[arg-type]
            mode_prediction=branches["mode_prediction"],  # type: ignore[arg-type]
            mode_targets=batch.mode_targets,
            eyes=batch.eyes,
            channel_mask=batch.availability,
            mode_valid=batch.mode_valid,
            adversarial_logits=adversarial_logits,
            weights=stage.resolved_weights(),
            fs=self.config.fs,
        )
        return losses, branches

    # --------------------------------------------------------------- steps
    def _discriminator_step(self, batch: TrainingBatch) -> dict[str, float]:
        """One D update; the generated candidate is detached and G is untouched."""
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake = self.generator(batch.raw, batch.availability).cleaned.detach()
            condition = self.discriminator.condition(
                batch.raw_tail,
                batch.modes,
                batch.remainder,
                batch.eyes,
                batch.availability,
                eog_valid=batch.eog_valid,
            )
            real = batch.clean_tail.detach()
        real_logits = self.discriminator(condition, real)
        fake_logits = self.discriminator(condition, fake)
        loss = discriminator_hinge(real_logits, fake_logits)
        if not torch.isfinite(loss):
            raise RuntimeError("discriminator loss is nonfinite")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.discriminator_optimizer)
        if self.config.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(), self.config.gradient_clip
            )
        self.scaler.step(self.discriminator_optimizer)
        self.scaler.update()
        return {
            "discriminator/loss": float(loss.detach()),
            "discriminator/real": float(real_logits.detach().mean()),
            "discriminator/fake": float(fake_logits.detach().mean()),
        }

    def _generator_step(
        self,
        batch: TrainingBatch,
        stage: StageConfig,
        *,
        key: int,
    ) -> dict[str, float]:
        """One G update; D is frozen but differentiable when adversarial."""
        self.generator_optimizer.zero_grad(set_to_none=True)
        previous = [parameter.requires_grad for parameter in self.discriminator.parameters()]
        was_training = self.discriminator.training
        try:
            if stage.adversarial:
                for parameter in self.discriminator.parameters():
                    parameter.requires_grad_(False)
                # Spectral normalization updates its power-iteration buffers in
                # training mode even when gradients are disabled.  Eval mode
                # makes the frozen-D update an exact parameter/buffer freeze.
                self.discriminator.eval()
                output = self.generator(batch.raw, batch.availability).cleaned
                condition = self.discriminator.condition(
                    batch.raw_tail,
                    batch.modes,
                    batch.remainder,
                    batch.eyes,
                    batch.availability,
                    eog_valid=batch.eog_valid,
                )
                adversarial_logits = self.discriminator(condition, output)
            else:
                adversarial_logits = None
            losses, _ = self._losses(
                batch,
                stage,
                include_probe=True,
                include_identity=True,
                key=key,
                adversarial_logits=adversarial_logits,
            )
            total = losses["total"]
            if not torch.isfinite(total):
                raise RuntimeError("generator loss is nonfinite")
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.generator_optimizer)
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(self.generator.parameters()) + list(self.mode_head.parameters()),
                    self.config.gradient_clip,
                )
            self.scaler.step(self.generator_optimizer)
            self.scaler.update()
        finally:
            for parameter, flag in zip(self.discriminator.parameters(), previous):
                parameter.requires_grad_(flag)
            self.discriminator.train(was_training)
        metrics = {f"generator/{name}": float(value.detach()) for name, value in losses.items()}
        metrics["generator/total"] = float(total.detach())
        return metrics

    def train_step(self, batch: TrainingBatch, stage_index: int | None = None) -> dict[str, float]:
        """Run one complete training step for the requested stage."""
        index = self.state["stage_index"] if stage_index is None else int(stage_index)
        if not 0 <= index < len(self.config.stages):
            raise ValueError("stage index is outside the configured schedule")
        stage = self.config.stages[index]
        prepared = self._prepare(batch)
        metrics: dict[str, float] = {}
        if stage.adversarial:
            for _ in range(stage.discriminator_updates):
                metrics.update(self._discriminator_step(prepared))
        for _ in range(stage.generator_updates):
            metrics.update(self._generator_step(prepared, stage, key=int(self.state["global_step"])))
        if not all(math.isfinite(value) for value in metrics.values()):
            raise RuntimeError("training step produced a nonfinite metric")
        self.last_metrics = metrics
        return metrics

    # ------------------------------------------------------------- validation
    def evaluate_batches(
        self,
        batches: Sequence[TrainingBatch],
        *,
        include_probes: bool | None = None,
    ) -> dict[str, Any]:
        """Exact paired/preservation metrics used for checkpoint selection."""
        if not batches:
            raise ValueError("validation requires at least one batch")
        probes = self.config.probe.enabled if include_probes is None else bool(include_probes)
        was_training = self.modules.training
        self.modules.eval()
        rows: list[dict[str, Any]] = []
        probe_rows: list[dict[str, Any]] = []
        signal_energy = 0.0
        error_energy = 0.0
        try:
            with torch.no_grad():
                for index, batch in enumerate(batches):
                    prepared = self._prepare(batch, require_privileged=False)
                    prediction = self.generator(
                        prepared.raw, prepared.availability
                    ).cleaned.detach().cpu()
                    clean_prediction = self.generator(
                        prepared.clean, prepared.availability
                    ).cleaned.detach().cpu().numpy()
                    raw = prepared.raw_tail.detach().cpu()
                    clean = prepared.clean_tail.detach().cpu()
                    masks = prepared.availability.detach().cpu().numpy()
                    output = prediction.numpy()
                    baseline_tail = raw.numpy()
                    target = clean.numpy()
                    probe = (
                        self._probe(prepared, 10_000 + index).detach().cpu()
                        if probes
                        else None
                    )
                    perturbed = (
                        self.generator(
                            prepared.raw + probe.to(prepared.raw.device),
                            prepared.availability,
                        )
                        .cleaned.detach()
                        .cpu()
                        .numpy()
                        if probe is not None
                        else None
                    )
                    for position in range(prepared.raw.shape[0]):
                        mask = masks[position]
                        truth = target[position]
                        estimate = output[position]
                        candidates = [estimate, clean_prediction[position]]
                        if perturbed is not None:
                            candidates.append(perturbed[position])
                        if any(not np.isfinite(value[mask]).all() for value in candidates):
                            raise RuntimeError("validation model output is nonfinite on an available channel")
                        signal_energy += float(np.sum(truth[mask].astype(np.float64) ** 2))
                        error_energy += float(np.sum((estimate[mask].astype(np.float64) - truth[mask]) ** 2))
                        baseline = paired_reconstruction(
                            truth,
                            baseline_tail[position],
                            channel_mask=mask,
                            fs=self.config.fs,
                        )
                        paired = paired_reconstruction(
                            truth, estimate, channel_mask=mask, fs=self.config.fs
                        )
                        preserve = preservation(
                            truth, clean_prediction[position], channel_mask=mask, fs=self.config.fs
                        )
                        row = {**paired, "baseline": baseline, "preservation": preserve}
                        if (
                            baseline.get("rrmse") is not None
                            and paired.get("rrmse") is not None
                        ):
                            row["removal_benefit"] = float(
                                baseline["rrmse"] - paired["rrmse"]
                            )
                        else:
                            row["removal_benefit"] = None
                        rows.append(row)
                        if probe is not None and perturbed is not None:
                            probe_rows.append(
                                probe_response(
                                    estimate,
                                    perturbed[position],
                                    probe[position, :, -SCORED_SAMPLES:].numpy(),
                                    channel_mask=mask,
                                )
                            )
        finally:
            if was_training:
                self.modules.train()
        metrics: dict[str, Any] = {
            "windows": len(rows),
            "removal_benefit": _mean_defined(row["removal_benefit"] for row in rows),
            "rrmse": _mean_defined(row["rrmse"] for row in rows),
            "baseline_rrmse": _mean_defined(
                row["baseline"].get("rrmse") for row in rows
            ),
            "pooled_snr_db": (10 * math.log10(signal_energy / error_energy)
                              if signal_energy > 0 and error_energy > 0 else None),
            "signed_correlation_mean": _mean_defined(
                row.get("signed_correlation_mean") for row in rows
            ),
            "covariance_error": _mean_defined(row.get("covariance_error") for row in rows),
            "waveform_relative_rms": _mean_defined(
                row["preservation"].get("waveform_relative_rms") for row in rows
            ),
            "worst_channel_relative_rms": _mean_defined(
                row["preservation"].get("worst_channel_relative_rms") for row in rows
            ),
            "covariance_norm_change": _mean_defined(
                row["preservation"].get("covariance_norm_change") for row in rows
            ),
            "clean_cc_error": _mean_defined(
                row["preservation"].get("clean_cc_error") for row in rows
            ),
            "worst_channel_alpha_error_db": _mean_defined(
                row["preservation"].get("worst_channel_alpha_error_db") for row in rows
            ),
            "worst_channel_beta_error_db": _mean_defined(
                row["preservation"].get("worst_channel_beta_error_db") for row in rows
            ),
        }
        if probe_rows:
            metrics["probe_nrmse"] = _mean_defined(
                row.get("probe_nrmse") for row in probe_rows
            )
            metrics["probe_gain"] = _mean_defined(
                row.get("probe_gain") for row in probe_rows
            )
        else:
            metrics["probe_nrmse"] = None
            metrics["probe_gain"] = None
        # Qualification is an all-window constraint, never an average that
        # conceals an unsafe or undefined recording.
        gate_names = (
            "waveform_relative_rms", "worst_channel_relative_rms",
            "covariance_norm_change", "clean_cc_error",
            "worst_channel_alpha_error_db", "worst_channel_beta_error_db",
        )
        for name in gate_names:
            values = [row["preservation"].get(name) for row in rows]
            metrics[name] = max(values) if all(
                value is not None and math.isfinite(float(value)) for value in values
            ) else None
        metrics["qualification_windows"] = [
            {**row["preservation"], "removal_benefit": metrics["removal_benefit"],
             **(probe_rows[index] if index < len(probe_rows) else {})}
            for index, row in enumerate(rows)
        ]
        feasible, checks = self.selection_checks(metrics)
        metrics["selection_checks"] = checks
        metrics["feasible"] = feasible
        return metrics

    def selection_checks(self, metrics: Mapping[str, Any]) -> tuple[bool, dict[str, bool]]:
        """Apply the preservation gates and the required removal improvement."""
        settings = self.config.selection

        def bounded(name: str, limit: float) -> bool:
            value = metrics.get(name)
            return value is not None and math.isfinite(float(value)) and float(value) <= limit

        def lower_bounded(name: str, limit: float) -> bool:
            value = metrics.get(name)
            return value is not None and math.isfinite(float(value)) and float(value) >= limit

        checks = {
            "clean_rms_change": bounded("waveform_relative_rms", settings.max_rms_change),
            "covariance_change": bounded(
                "covariance_norm_change", settings.max_covariance_change
            ),
            "alpha_band_error": bounded(
                "worst_channel_alpha_error_db", settings.max_band_error_db
            ),
            "beta_band_error": bounded(
                "worst_channel_beta_error_db", settings.max_band_error_db
            ),
            "clean_cc_error": bounded("clean_cc_error", settings.max_clean_cc_error),
            "removal_benefit": lower_bounded(
                "removal_benefit", settings.min_removal_benefit
            ) and float(metrics.get("removal_benefit") or 0) > 0,
        }
        if settings.require_probes:
            checks["probe_nrmse"] = bounded("probe_nrmse", settings.max_probe_nrmse)
            checks["probe_gain"] = (
                lower_bounded("probe_gain", settings.probe_gain_min)
                and bounded("probe_gain", settings.probe_gain_max)
            )
            for name, low, high in (
                ("channel_probe_nrmse", 0.0, settings.max_probe_nrmse),
                ("channel_probe_gain", settings.probe_gain_min, settings.probe_gain_max),
            ):
                if name in metrics:
                    values = metrics[name]
                    checks[name] = bool(values) and all(
                        value is not None and math.isfinite(float(value))
                        and low <= float(value) <= high for value in values
                    )
        windows = metrics.get("qualification_windows")
        if windows is not None:
            checks["every_window"] = bool(windows) and all(
                self.selection_checks(row)[0] for row in windows
            )
        return all(checks.values()), checks

    def validate(self, batches: Sequence[TrainingBatch]) -> dict[str, Any]:
        """Evaluate, record and possibly promote a preservation-feasible model."""
        metrics = self.evaluate_batches(batches)
        self.selection["last_metrics"] = metrics
        self.selection["feasible"] = bool(metrics["feasible"])
        self.selection["none_qualified"] = self.selection["best_step"] is None
        score = metrics.get("removal_benefit")
        best = self.selection.get("best_score")
        if (
            metrics["feasible"]
            and score is not None
            and (best is None or float(score) > float(best))
        ):
            self.selection["best_score"] = float(score)
            self.selection["best_step"] = int(self.state["global_step"])
            self.selection["best_metrics"] = metrics
            self.selection["none_qualified"] = False
            if self.output_dir is not None:
                best_path = self.output_dir / "best.pt"
                self.save_checkpoint(best_path)
                self.selection["best_path"] = best_path.name
                self.save_generator(self.output_dir / "best_generator.pt")
        if self.output_dir is not None:
            self._append_record(
                {
                    "event": "validation",
                    "global_step": int(self.state["global_step"]),
                    "stage_index": int(self.state["stage_index"]),
                    **metrics,
                }
            )
        return metrics

    # --------------------------------------------------------------- fitting
    def fit(
        self,
        batch_source: Callable[[int, int, int], TrainingBatch],
        *,
        validation_batches: Sequence[TrainingBatch] | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Run the configured stages from the current resume state.

        ``batch_source(stage_index, epoch, step)`` must return one prepared
        ``TrainingBatch``.  The callable owns data ordering; resume equivalence
        additionally assumes the provider is deterministic for a given key.
        """
        if not callable(batch_source):
            raise ValueError("batch_source must be callable")
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 0):
            raise ValueError("max_steps must be a nonnegative integer")
        completed = 0
        while self.state["stage_index"] < len(self.config.stages):
            stage = self.config.stages[self.state["stage_index"]]
            while self.state["epoch"] < stage.epochs:
                while self.state["step"] < self.config.steps_per_epoch:
                    if max_steps is not None and completed >= max_steps:
                        # Force the checkpoint so a resumed run continues from the
                        # exact stopping point instead of the last periodic save.
                        self._save_periodic(force=True)
                        return self.summary()
                    batch = batch_source(
                        self.state["stage_index"],
                        self.state["epoch"],
                        self.state["step"],
                    )
                    metrics = self.train_step(batch)
                    row = {
                        "event": "step",
                        "global_step": int(self.state["global_step"]),
                        "stage": stage.name,
                        "stage_index": int(self.state["stage_index"]),
                        "epoch": int(self.state["epoch"]),
                        "step": int(self.state["step"]),
                        **metrics,
                    }
                    self.history.append(row)
                    self._append_record(row)
                    self.state["step"] += 1
                    self.state["global_step"] += 1
                    completed += 1
                    self._save_periodic()
                self.generator_scheduler.step()
                if stage.adversarial:
                    self.discriminator_scheduler.step()
                self.state["epoch"] += 1
                self.state["step"] = 0
                if validation_batches:
                    self.validate(validation_batches)
                self._save_periodic(force=True)
            self.state["stage_index"] += 1
            self.state["epoch"] = 0
            self.state["step"] = 0
        self._save_periodic(force=True)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "state": dict(self.state),
            "steps": int(self.state["global_step"]),
            "history_records": len(self.history),
            "last_metrics": self.last_metrics,
            "selection": json_safe(self.selection),
        }

    def _append_record(self, row: Mapping[str, Any]) -> None:
        if self.output_dir is None:
            return
        with (self.output_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(json_safe(dict(row)), allow_nan=False) + "\n")

    # ---------------------------------------------------------- serialization
    def _payload(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "config": self.config.to_dict(),
            "generator": self.generator.state_dict(),
            "mode_head": self.mode_head.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
            "generator_scheduler": self.generator_scheduler.state_dict(),
            "discriminator_scheduler": self.discriminator_scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "state": dict(self.state),
            "history": list(self.history),
            "selection": json_safe(self.selection),
            "rng": self._rng_state(),
            "torch_version": torch.__version__,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        require_matching_config: bool = True,
    ) -> Path:
        destination = Path(path)
        if require_matching_config and destination.exists():
            try:
                existing = torch.load(
                    destination, map_location="cpu", weights_only=False
                )
            except Exception as error:  # pragma: no cover - corrupted foreign file
                raise RuntimeError(f"existing checkpoint is unreadable: {error}") from error
            if existing.get("format") != CHECKPOINT_FORMAT:
                raise RuntimeError("existing checkpoint format differs")
            if TrainingConfig.from_dict(existing["config"]).to_dict() != self.config.to_dict():
                raise RuntimeError("existing checkpoint configuration differs")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(self._payload(), temporary)
        temporary.replace(destination)
        return destination

    def _save_periodic(self, *, force: bool = False) -> None:
        if self.output_dir is None:
            return
        every = self.config.checkpoint_every
        if force or (every > 0 and self.state["global_step"] % every == 0):
            self.save_checkpoint(self.output_dir / "last.pt")

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if not isinstance(payload, Mapping) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("file is not a frontal GAN full checkpoint")
        config = TrainingConfig.from_dict(payload["config"])
        if config.to_dict() != self.config.to_dict():
            raise ValueError("checkpoint training configuration differs from trainer")
        self.generator.load_state_dict(payload["generator"], strict=True)
        self.mode_head.load_state_dict(payload["mode_head"], strict=True)
        self.discriminator.load_state_dict(payload["discriminator"], strict=True)
        self.generator_optimizer.load_state_dict(payload["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(payload["discriminator_optimizer"])
        self.generator_scheduler.load_state_dict(payload["generator_scheduler"])
        self.discriminator_scheduler.load_state_dict(payload["discriminator_scheduler"])
        self.scaler.load_state_dict(payload.get("scaler", {}))
        self.state = {key: int(value) for key, value in payload["state"].items()}
        self.history = list(payload.get("history", []))
        self.selection = dict(payload.get("selection", {}))
        self._restore_rng_state(payload["rng"])
        return self.summary()

    def save_generator(self, path: str | Path) -> Path:
        """Export only the generator and deployment metadata."""
        destination = Path(path)
        export_generator(
            destination,
            self.modules,
            metadata={
                "training_stage_index": int(self.state["stage_index"]),
                "training_global_step": int(self.state["global_step"]),
                "selection": json_safe(self.selection),
            },
        )
        return destination


Trainer = FrontalGanTrainer
