"""EEG-only regional CNN-BiGRU students for independent replay blocks.

Canonical input order is the existing 19-electrode order. Only indices in
FRONTAL_INDICES may be corrected; the other twelve electrodes pass through.
These bidirectional models use the entire input block (normally 1536 samples)
and score its last 1024 samples. They are not causal streaming models.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..regional_teacher_v2.model import ModeTeacher

FRONTAL_INDICES = (0, 1, 2, 3, 10, 11, 16)
SCORE_SAMPLES = 1024


class RegionalBiGRU(nn.Module):
    """Two selected regional candidates with identical EEG-only encoders.

    ``direct`` predicts seven frontal artifacts and an auxiliary ocular signal.
    ``estimated_eog`` passes the predicted ocular signal to a frozen ModeTeacher
    using caller-supplied EEG-only VMD modes (K=3, alpha=2000). Mode provenance
    cannot be inferred from tensor values and remains the caller's obligation.

    The trusted teacher loader must supply ``teacher_config`` containing explicit
    ``hard_gate`` and ``gate_offset`` values from the selected checkpoint. No
    measured EOG or clean target is accepted by forward. All outputs use the
    input EEG's physical units; estimated ocular axes follow HEOG, VEOG order.
    """

    def __init__(self, candidate="direct", teacher=None, teacher_config=None):
        super().__init__()
        if candidate not in ("direct", "estimated_eog"):
            raise ValueError("candidate must be 'direct' or 'estimated_eog'")
        self.candidate = candidate
        if candidate == "estimated_eog":
            if not isinstance(teacher, ModeTeacher) or teacher.k != 3:
                raise ValueError("estimated_eog requires the frozen K=3 ModeTeacher")
            self.teacher = teacher
            self._configure_teacher(teacher_config)
            self.teacher.requires_grad_(False)
            self.teacher.eval()
        else:
            if teacher is not None or teacher_config is not None:
                raise ValueError("direct does not use a teacher or teacher_config")
            self.teacher = None

        self.encoder = nn.Conv1d(38, 64, kernel_size=5, padding=2)
        self.activation = nn.GELU()
        self.encoder_norm = nn.LayerNorm(64)
        self.bigru = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.eog_head = nn.Conv1d(128, 2, 1)
        # Nonconstant initial estimates keep teacher feature gradients defined.
        nn.init.normal_(self.eog_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.eog_head.bias)
        if candidate == "direct":
            self.artifact_head = nn.Conv1d(128, 7, 1)
            nn.init.zeros_(self.artifact_head.weight)
            nn.init.zeros_(self.artifact_head.bias)

    def _configure_teacher(self, config):
        if not isinstance(config, dict) or not {"hard_gate", "gate_offset"} <= config.keys():
            raise ValueError("Trusted teacher_config must supply hard_gate and gate_offset")
        hard_gate, offset = config["hard_gate"], config["gate_offset"]
        if not isinstance(hard_gate, bool) or isinstance(offset, bool):
            raise ValueError("Teacher hard_gate must be bool and gate_offset finite")
        try:
            offset = float(offset)
        except (TypeError, ValueError) as error:
            raise ValueError("Teacher gate_offset must be finite") from error
        if not math.isfinite(offset):
            raise ValueError("Teacher gate_offset must be finite")
        self.teacher.hard_gate = hard_gate
        self.teacher.gate_offset = offset

    @property
    def config(self):
        """JSON-compatible reconstruction metadata, including teacher gate state."""
        config = dict(
            candidate=self.candidate,
            channels=19,
            features=64,
            hidden=64,
            score_samples=SCORE_SAMPLES,
            frontal_indices=list(FRONTAL_INDICES),
            replay="block_bidirectional",
        )
        if self.teacher is not None:
            config["teacher"] = dict(
                hard_gate=self.teacher.hard_gate,
                gate_offset=self.teacher.gate_offset,
                architecture=self.teacher.architecture,
                k=3,
                alpha=2000,
                mask_modes=self.teacher.mask_modes,
                hidden=[self.teacher.gains[0].out_features, self.teacher.gains[2].out_features],
            )
        return config

    def get_extra_state(self):
        return self.config

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("candidate") != self.candidate:
            raise ValueError("Checkpoint regional candidate differs from constructed model")
        if self.teacher is not None:
            teacher_config = state.get("teacher", {})
            expected = self.config["teacher"]
            for key in ("architecture", "k", "alpha", "mask_modes", "hidden"):
                if teacher_config.get(key) != expected[key]:
                    raise ValueError(f"Checkpoint teacher {key} differs from constructed teacher")
            self._configure_teacher(teacher_config)

    def train(self, mode=True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def _prepare(self, eeg, channel_mask):
        if (
            not isinstance(eeg, torch.Tensor)
            or eeg.ndim != 3
            or eeg.shape[0] == 0
            or eeg.shape[1] != 19
            or eeg.shape[2] < SCORE_SAMPLES
        ):
            raise ValueError("Expected nonempty B,19,T EEG with T >= 1024")
        if not eeg.is_floating_point() or not torch.isfinite(eeg).all():
            raise ValueError("EEG must contain finite floating-point values")
        batch, _, length = eeg.shape
        if channel_mask is None:
            mask = torch.ones(batch, 19, dtype=torch.bool, device=eeg.device)
        else:
            mask = torch.as_tensor(channel_mask, device=eeg.device)
            if mask.shape == (19,):
                mask = mask[None].expand(batch, -1)
            if mask.shape != (batch, 19):
                raise ValueError("channel_mask must have shape 19 or B,19")
            if not ((mask == 0) | (mask == 1)).all():
                raise ValueError("channel_mask must contain only boolean or 0/1 values")
            mask = mask.bool()
        if not mask.any(1).all():
            raise ValueError("Every example needs an available EEG channel")

        observed = eeg.masked_fill(~mask[..., None], 0)
        # One shared block RMS preserves inter-electrode amplitude ratios.
        # Double accumulation and a pre-sqrt floor also cover all-zero blocks.
        count = mask.sum(1).double()[:, None, None] * length
        scale = (
            (observed.double().square().sum((1, 2), keepdim=True) / count)
            .clamp_min(1e-48)
            .sqrt()
            .to(eeg.dtype)
        )
        scale = scale.clamp_min(torch.finfo(eeg.dtype).tiny)
        normalized = observed / scale
        availability = mask[..., None].expand(-1, -1, length).to(eeg.dtype)
        encoded = self.encoder(torch.cat((normalized, availability), 1))
        encoded = self.encoder_norm(self.activation(encoded).transpose(1, 2))
        latent, _ = self.bigru(encoded)
        return latent[:, -SCORE_SAMPLES:].transpose(1, 2), scale, mask

    def forward(self, eeg, channel_mask=None, modes=None):
        """Return cleaned B,19,1024, EOG B,2,1024, artifact B,7,1024.

        ``modes`` is required only for estimated_eog and must be B,7,3,1024,
        aligned to the scored EEG tail and expressed in the same physical units.
        Missing channels are zeroed internally and unchanged in cleaned output.
        """
        latent, scale, mask = self._prepare(eeg, channel_mask)
        raw = eeg[..., -SCORE_SAMPLES:]
        frontal_mask = mask[:, FRONTAL_INDICES, None]
        estimated_eog = self.eog_head(latent) * scale
        if self.teacher is None:
            if modes is not None:
                raise ValueError("direct does not consume VMD modes")
            artifact = self.artifact_head(latent) * scale
        else:
            expected = (eeg.shape[0], 7, 3, SCORE_SAMPLES)
            if (
                not isinstance(modes, torch.Tensor)
                or modes.shape != expected
                or not modes.is_floating_point()
                or not torch.isfinite(modes).all()
            ):
                raise ValueError("estimated_eog requires finite B,7,3,1024 VMD modes")
            if modes.device != eeg.device or modes.dtype != eeg.dtype:
                raise ValueError("VMD modes must share EEG device and dtype")
            frontal = raw[:, FRONTAL_INDICES].masked_fill(~frontal_mask, 0)
            masked_modes = modes.masked_fill(~frontal_mask[:, :, None], 0)
            # Do not use no_grad: the frozen teacher remains differentiable with
            # respect to the student's estimated ocular references.
            # With no frontal signal the teacher's raw projection is exactly
            # zero. Bypass those rows: its sqrt-based feature normalization has
            # undefined backward derivatives at a completely zero reference.
            active = frontal.ne(0).any(dim=(1, 2))
            artifact = estimated_eog[:, :1].expand(-1, 7, -1) * 0
            if active.any():
                artifact = artifact.clone()
                artifact[active] = self.teacher(
                    frontal[active], masked_modes[active], estimated_eog[active]
                )["artifact"]
        artifact = artifact.masked_fill(~frontal_mask, 0)
        cleaned = raw.clone()
        cleaned[:, FRONTAL_INDICES] = raw[:, FRONTAL_INDICES] - artifact
        return dict(cleaned=cleaned, estimated_eog=estimated_eog, artifact=artifact)
