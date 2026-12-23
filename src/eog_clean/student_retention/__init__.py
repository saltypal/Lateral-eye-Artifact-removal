"""Causal EEG-only students and explicitly qualified retention supervision."""

from .models import build_model, model_factory, clone_state, detach_state
from .losses import RetentionLoss, LossWeights, BANDS, probe_error
from .probes import make_probe, matched_probe_forward, probe_metrics

__all__ = [
    "build_model",
    "model_factory",
    "clone_state",
    "detach_state",
    "RetentionLoss",
    "LossWeights",
    "BANDS",
    "probe_error",
    "make_probe",
    "matched_probe_forward",
    "probe_metrics",
]
