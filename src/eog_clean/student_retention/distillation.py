"""Frozen teacher supervision; targets are evaluator/training data, never EEG inputs."""

import torch


def teacher_distillation_loss(
    prediction, teacher_target, reference, channel_mask=None, quality_snr_db=None
):
    """Channel-mean teacher waveform NMSE, scaled by paired-clean EEG energy.

    Matching cleaned outputs equals matching estimated artifacts for a common X.
    Teacher arrays are detached so optimization cannot alter the teacher.
    Paired-clean reconstruction is a separate anchor against teacher errors.
    """
    if (
        prediction.ndim != 3
        or prediction.shape != teacher_target.shape
        or prediction.shape != reference.shape
    ):
        raise ValueError(
            "Distillation requires matching B,C,T student, teacher and clean reference"
        )
    if not all(torch.isfinite(v).all() for v in (prediction, teacher_target, reference)):
        raise ValueError("Distillation waveforms must be finite")
    energy = reference.detach().square().sum(-1)
    valid = energy > 1e-20
    if channel_mask is not None:
        mask = torch.as_tensor(channel_mask, dtype=torch.bool, device=prediction.device)
        if mask.ndim == 1:
            mask = mask[None]
        valid = valid & mask.expand_as(valid)
    if not valid.any():
        raise ValueError("No valid paired channels for teacher supervision")
    ratio = (prediction - teacher_target.detach()).square().sum(-1) / energy.clamp_min(1e-20)
    if quality_snr_db is not None:
        if not torch.isfinite(torch.tensor(float(quality_snr_db))):
            raise ValueError("Teacher quality pivot must be finite")
        pivot = 10.0 ** (-float(quality_snr_db) / 10.0)
        teacher_error = (teacher_target.detach() - reference.detach()).square().sum(
            -1
        ) / energy.clamp_min(1e-20)
        quality = (pivot / (pivot + teacher_error)).detach()
        ratio = quality * ratio
    return ratio[valid].mean()
