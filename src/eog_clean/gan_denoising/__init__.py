"""Frontal VMD-guided GAN denoiser (EEG-only deployment).

Public surface
--------------
* :mod:`contracts` -- fixed shapes, masks, normalization and batch validation.
* :mod:`models` -- frontal generator, training-only mode head, conditional D.
* :mod:`objectives` -- shared differentiable loss API (owned separately).
* :mod:`evaluation` -- exact non-training metrics (owned separately).
* :mod:`data` -- Klados windows, grouped recording folds and VMD label caches.
* :mod:`inference` -- generator-only export/reload, runtime audit, regional assembly.
* :mod:`training` -- staged trainer with full resume and preservation-constrained
  checkpoint selection.

The generator receives only frontal EEG ``B x 7 x 1536`` and optional Boolean
availability; measured EOG, VMD labels, clean references and the discriminator
are training-only.  Deployment exports the generator and normalization metadata
without any privileged dependency.
"""

from __future__ import annotations

from .contracts import (
    CONTEXT_SAMPLES,
    EYE_CHANNELS,
    FRONTAL_CHANNELS,
    FRONTAL_CHANNEL_ORDER,
    FRONTAL_INDICES,
    FRONTAL_ROW_BINDING,
    INPUT_SAMPLES,
    MODE_COMPONENTS,
    MODES,
    MODEL_FORMAT,
    SAMPLE_RATE,
    SCORED_SAMPLES,
    ModelConfig,
    TrainingBatch,
    candidate_tensor,
    condition_tensor,
    normalization_scale,
    prepare_generator_input,
    scored_tail,
    validate_eeg,
    validate_scored,
    validate_training_batch,
)
from .data import (
    DEFAULT_VMD_RECIPE,
    FrontalPairedDataset,
    FrontalVmdLabelCache,
    collate_windows,
    extract_scored_windows,
    grouped_recording_folds,
    load_prepared_klados,
    recording_groups,
    select_frontal,
    window_starts,
)
from .evaluation import (
    complexity_features,
    higuchi_fd,
    native_complexity_change,
    paired_reconstruction,
    permutation_entropy,
    preservation,
    probe_response,
    sample_entropy,
    signal_validity,
    spectral_entropy,
)
from .inference import (
    FrontalCleaner,
    assemble_regional,
    deployment_metadata,
    evaluate_native_windows,
    export_generator,
    export_parity,
    load_generator,
    read_export_metadata,
    runtime_audit,
    split_frontal,
)
from .models import (
    ConditionalDiscriminator,
    Discriminator,
    FrontalGanModules,
    FrontalGenerator,
    Generator,
    GeneratorOutput,
    ModeWaveformHead,
    SpatiotemporalGenerator,
)
from .objectives import (
    BANDS_HZ,
    DEFAULT_WEIGHTS,
    WEIGHT_NAMES,
    compute_generator_losses,
    discriminator_hinge,
    higuchi_proxy,
    mode_association_weights,
    spectral_entropy_proxy,
)
from .training import (
    DEFAULT_STAGES,
    FrontalGanTrainer,
    ProbeConfig,
    SelectionConfig,
    StageConfig,
    Trainer,
    TrainingConfig,
    default_stages,
)

__all__ = [
    # contracts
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
    "candidate_tensor",
    "condition_tensor",
    "normalization_scale",
    "prepare_generator_input",
    "scored_tail",
    "validate_eeg",
    "validate_scored",
    "validate_training_batch",
    # data
    "DEFAULT_VMD_RECIPE",
    "FrontalPairedDataset",
    "FrontalVmdLabelCache",
    "collate_windows",
    "extract_scored_windows",
    "grouped_recording_folds",
    "load_prepared_klados",
    "recording_groups",
    "select_frontal",
    "window_starts",
    # evaluation
    "complexity_features",
    "higuchi_fd",
    "native_complexity_change",
    "paired_reconstruction",
    "permutation_entropy",
    "preservation",
    "probe_response",
    "sample_entropy",
    "signal_validity",
    "spectral_entropy",
    # inference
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
    # models
    "ConditionalDiscriminator",
    "Discriminator",
    "FrontalGanModules",
    "FrontalGenerator",
    "Generator",
    "GeneratorOutput",
    "ModeWaveformHead",
    "SpatiotemporalGenerator",
    # objectives
    "BANDS_HZ",
    "DEFAULT_WEIGHTS",
    "WEIGHT_NAMES",
    "compute_generator_losses",
    "discriminator_hinge",
    "higuchi_proxy",
    "mode_association_weights",
    "spectral_entropy_proxy",
    # training
    "DEFAULT_STAGES",
    "FrontalGanTrainer",
    "ProbeConfig",
    "SelectionConfig",
    "StageConfig",
    "Trainer",
    "TrainingConfig",
    "default_stages",
]
