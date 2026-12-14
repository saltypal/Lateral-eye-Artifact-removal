"""Deterministic record-level isolation and input-bound cache identities."""

from __future__ import annotations

import hashlib
import json
import numpy as np


def nested_folds(records, seed=42, folds=5, calibration_count=5):
    records = sorted(set(map(str, records)))
    if len(records) < folds + calibration_count + 2:
        raise ValueError("Insufficient distinct recordings for nested isolation")
    shuffled = np.random.default_rng(seed).permutation(records)
    result = []
    for index, score in enumerate(np.array_split(shuffled, folds)):
        remaining = np.array([r for r in shuffled if r not in set(score)])
        inner = np.random.default_rng(seed + 1000 + index).permutation(remaining)
        calibration = inner[:calibration_count].tolist()
        fit = inner[calibration_count:].tolist()
        assert not (
            set(fit) & set(calibration) or set(fit) & set(score) or set(calibration) & set(score)
        )
        result.append(dict(fold=index, fit=fit, calibration=calibration, score=score.tolist()))
    return result


def cache_identity(values, recipe, source_sha, channel_indices, branch):
    values = np.ascontiguousarray(values)
    metadata = dict(
        recipe=recipe,
        source_sha=source_sha,
        channels=list(channel_indices),
        branch=branch,
        dtype=values.dtype.str,
        shape=values.shape,
    )
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def fit_ocular_subspace(training_artifacts, rank=2):
    """Spatial subspace learned only from the caller's fold-fit recordings."""
    arrays = [np.asarray(a, dtype=np.float64) for a in training_artifacts]
    if not arrays or any(a.ndim != 2 or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Finite C,T training artifacts required")
    samples = np.concatenate(arrays, axis=1)
    u, singular, _ = np.linalg.svd(samples, full_matrices=False)
    tolerance = max(samples.shape) * np.finfo(float).eps * singular[0]
    actual = min(rank, int((singular > tolerance).sum()))
    return u[:, :actual]


def off_ocular_probe(probe, basis):
    probe, basis = np.asarray(probe, float), np.asarray(basis, float)
    return probe - basis @ (basis.T @ probe)


def asr_recipes():
    families = ("standard", "juggler_dbscan", "juggler_gev", "riemannian_windowed")
    recipes = []
    for family in families:
        calibrations = ["native"] + (
            ["contiguous_eeg_4s"] if family in ("standard", "riemannian_windowed") else []
        )
        for calibration in calibrations:
            for cutoff in (10, 15, 20, 30, 50, 100):
                for dimensions in (0.1, 0.33, 0.66):
                    recipes.append(
                        dict(
                            family=family,
                            calibration=calibration,
                            cutoff=cutoff,
                            max_dimensions=dimensions,
                            window_seconds=0.5,
                            strength=1.0,
                        )
                    )
    return recipes
