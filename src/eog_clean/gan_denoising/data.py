"""Klados windowing, grouped recording splits and input-bound VMD label caches.

The existing project solver :func:`eog_clean.vmd.rolling_decompose` is reused
unchanged.  The mandatory recipe is K=3, alpha=2000, 200 Hz, tolerance 1e-6 and
a 5000-iteration cap.  Modes are returned in the solver's deterministic
center-frequency order and the retained remainder is stored explicitly.  A
decomposition that hits the iteration cap, is nonfinite, fails the
``x = sum_k u_k + r`` relation or has the wrong shape is rejected; difficult
recordings are never silently replaced by fabricated labels.

Every cache entry is keyed by the recipe, source identity, channel indices,
record/start and the exact waveform/EOG bytes.  Provenance fields are stored
inside the NPZ and a corrupt or mismatched cache raises instead of being
overwritten.  No measured EOG or VMD label is exposed through the generator
interface; they are consumed only by training and cache auditing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from ..campaign_contracts import atomic_npz, json_safe
from ..data import save_json, sha256
from ..vmd import rolling_decompose
from .contracts import (
    CONTEXT_SAMPLES,
    FRONTAL_CHANNELS,
    FRONTAL_INDICES,
    INPUT_SAMPLES,
    MODES,
    SCORED_SAMPLES,
    SAMPLE_RATE,
    TrainingBatch,
    validate_training_batch,
)
from .objectives import mode_association_weights

__all__ = [
    "DEFAULT_VMD_RECIPE",
    "FrontalPairedDataset",
    "FrontalVmdLabelCache",
    "collate_windows",
    "extract_scored_windows",
    "grouped_recording_folds",
    "label_identity",
    "load_prepared_klados",
    "recording_groups",
    "select_frontal",
    "window_starts",
]

DEFAULT_VMD_RECIPE: dict[str, Any] = {
    "K": 3,
    "alpha": 2000.0,
    "sample_rate": 200,
    "tolerance": 1e-6,
    "max_iterations": 5000,
    "solver": "rolling_decompose; vmdpy penultimate iterate",
    "mode_ordering": "ascending returned center frequency",
    "remainder": "retained",
}


def _require_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_VMD_RECIPE)
    unknown = sorted(set(recipe) - set(merged))
    if unknown:
        raise ValueError(f"unknown VMD recipe keys: {unknown}")
    merged.update(recipe)
    if int(merged["K"]) != MODES:
        raise ValueError(f"the final methodology requires K={MODES}, got {merged['K']}")
    if float(merged["alpha"]) <= 0 or not math.isfinite(float(merged["alpha"])):
        raise ValueError("VMD alpha must be positive and finite")
    if int(merged["sample_rate"]) != int(SAMPLE_RATE):
        raise ValueError(f"VMD sample rate must be {int(SAMPLE_RATE)} Hz")
    if float(merged["tolerance"]) <= 0 or not math.isfinite(float(merged["tolerance"])):
        raise ValueError("VMD tolerance must be positive and finite")
    if not 3 <= int(merged["max_iterations"]) <= 5000:
        raise ValueError("VMD max_iterations must lie in [3, 5000]")
    merged["K"] = int(merged["K"])
    merged["alpha"] = float(merged["alpha"])
    merged["sample_rate"] = int(merged["sample_rate"])
    merged["tolerance"] = float(merged["tolerance"])
    merged["max_iterations"] = int(merged["max_iterations"])
    return merged


def label_identity(
    values: np.ndarray,
    eyes: np.ndarray,
    *,
    record: str,
    start: int,
    recipe: Mapping[str, Any],
    source_sha: str,
    channel_indices: Sequence[int],
    branch: str,
) -> str:
    """Input-bound cache identity; any byte/provenance change gives a new key."""
    values = np.ascontiguousarray(values)
    eyes = np.ascontiguousarray(eyes)
    metadata = {
        "recipe": json_safe(dict(recipe)),
        "source_sha": str(source_sha),
        "channel_indices": [int(index) for index in channel_indices],
        "record": str(record),
        "start": int(start),
        "branch": str(branch),
        "dtype": values.dtype.str,
        "shape": list(values.shape),
        "eyes_dtype": eyes.dtype.str,
        "eyes_shape": list(eyes.shape),
    }
    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    digest.update(values.tobytes())
    digest.update(eyes.tobytes())
    return digest.hexdigest()


def _check_waveform(values: np.ndarray, name: str, channels: int, samples: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (channels, samples):
        raise ValueError(f"{name} must have shape ({channels}, {samples}), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite samples")
    return np.ascontiguousarray(array)


class FrontalVmdLabelCache:
    """Channelwise VMD label cache with mandatory convergence/provenance checks."""

    def __init__(
        self,
        root: str | Path,
        *,
        source_sha: str,
        recipe: Mapping[str, Any] | None = None,
        channel_indices: Sequence[int] = FRONTAL_INDICES,
        branch: str = "dirty",
        fs: int = int(SAMPLE_RATE),
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.source_sha = str(source_sha)
        if not self.source_sha:
            raise ValueError("source_sha is required for cache provenance")
        self.recipe = _require_recipe(recipe or {})
        self.channel_indices = tuple(int(index) for index in channel_indices)
        if len(self.channel_indices) != FRONTAL_CHANNELS:
            raise ValueError(f"expected {FRONTAL_CHANNELS} channel indices")
        if int(fs) != int(self.recipe["sample_rate"]):
            raise ValueError("cache fs differs from recipe sample rate")
        self.branch = str(branch)

    def identity(
        self, values: np.ndarray, eyes: np.ndarray, record: str, start: int
    ) -> str:
        return label_identity(
            values,
            eyes,
            record=record,
            start=start,
            recipe=self.recipe,
            source_sha=self.source_sha,
            channel_indices=self.channel_indices,
            branch=self.branch,
        )

    def _load(self, path: Path, identity: str, values: np.ndarray) -> dict[str, Any] | None:
        with np.load(path, allow_pickle=False) as stored:
            keys = set(stored.files)
            required = {
                "identity",
                "modes",
                "remainder",
                "association_weights",
                "mode_valid",
                "diagnostics",
                "recipe",
                "source_sha",
                "record",
                "start",
                "branch",
            }
            if not required.issubset(keys):
                raise RuntimeError(f"cache entry is missing fields: {sorted(required - keys)}")
            if str(stored["identity"]) != identity:
                raise RuntimeError("cache identity differs from its filename")
            if str(stored["source_sha"]) != self.source_sha:
                raise RuntimeError("cache source identity drifted")
            if json.loads(str(stored["recipe"])) != json_safe(self.recipe):
                raise RuntimeError("cache VMD recipe drifted")
            if str(stored["branch"]) != self.branch:
                raise RuntimeError("cache branch drifted")
            modes = np.asarray(stored["modes"], dtype=np.float32)
            remainder = np.asarray(stored["remainder"], dtype=np.float32)
            weights = np.asarray(stored["association_weights"], dtype=np.float32)
            valid = np.asarray(stored["mode_valid"], dtype=bool)
            diagnostics = json.loads(str(stored["diagnostics"]))
        expected_modes = (FRONTAL_CHANNELS, MODES, values.shape[-1])
        if modes.shape != expected_modes:
            raise RuntimeError(f"cached modes shape {modes.shape} != {expected_modes}")
        if remainder.shape != values.shape:
            raise RuntimeError("cached remainder shape differs")
        if weights.shape != (FRONTAL_CHANNELS, MODES + 1):
            raise RuntimeError("cached association-weight shape differs")
        if valid.shape != (FRONTAL_CHANNELS,):
            raise RuntimeError("cached mode-valid shape differs")
        if not (
            np.isfinite(modes).all()
            and np.isfinite(remainder).all()
            and np.isfinite(weights).all()
        ):
            raise RuntimeError("cached VMD labels contain nonfinite values")
        reconstructed = modes.sum(axis=1) + remainder
        scale = float(np.sqrt(np.mean(values.astype(np.float64) ** 2)))
        allowed = max(1e-6, 1e-4 * max(scale, 1.0))
        if float(np.max(np.abs(reconstructed - values))) > allowed:
            raise RuntimeError("cached VMD labels fail the reconstruction relation")
        if len(diagnostics) != FRONTAL_CHANNELS or any(
            item.get("hit_iteration_limit", True) for item in diagnostics
        ):
            raise RuntimeError("cached VMD labels include an unconverged decomposition")
        return {
            "modes": modes,
            "remainder": remainder,
            "association_weights": weights,
            "mode_valid": valid,
            "diagnostics": diagnostics,
        }

    def _compute(self, values: np.ndarray, eyes: np.ndarray) -> dict[str, Any]:
        modes = []
        remainders = []
        diagnostics = []
        for channel in range(FRONTAL_CHANNELS):
            vectors, residual, detail = rolling_decompose(
                values[channel],
                modes=int(self.recipe["K"]),
                alpha=float(self.recipe["alpha"]),
                fs=int(self.recipe["sample_rate"]),
                tolerance=float(self.recipe["tolerance"]),
                max_iterations=int(self.recipe["max_iterations"]),
            )
            if detail.get("hit_iteration_limit", True):
                raise RuntimeError(
                    "VMD hit the iteration cap; the label cannot qualify: "
                    + json.dumps(json_safe(detail), allow_nan=False)
                )
            vectors = np.asarray(vectors, dtype=np.float32)
            residual = np.asarray(residual, dtype=np.float32)
            if vectors.shape != (MODES, values.shape[-1]) or residual.shape != (values.shape[-1],):
                raise RuntimeError("VMD solver returned unexpected shapes")
            if not np.isfinite(vectors).all() or not np.isfinite(residual).all():
                raise RuntimeError("VMD solver returned nonfinite labels")
            scale = float(np.sqrt(np.mean(values[channel].astype(np.float64) ** 2)))
            allowed = max(1e-6, 1e-4 * max(scale, 1.0))
            if float(np.max(np.abs(vectors.sum(axis=0) + residual - values[channel]))) > allowed:
                raise RuntimeError("VMD modes plus remainder do not reconstruct the channel")
            centers = np.asarray(detail.get("centers_hz", []), dtype=np.float64)
            if centers.shape != (MODES,) or not np.all(np.diff(centers) >= 0):
                raise RuntimeError("VMD mode centers are not deterministically ordered")
            modes.append(vectors)
            remainders.append(residual)
            diagnostics.append(
                {
                    **json_safe(detail),
                    "channel": int(channel),
                    "centers_hz": centers.tolist(),
                    "reconstruction_max_abs_error": float(
                        np.max(np.abs(vectors.sum(axis=0) + residual - values[channel]))
                    ),
                    "residual_energy": float(np.sum(residual.astype(np.float64) ** 2)),
                }
            )
        stacked_modes = np.stack(modes, axis=0).astype(np.float32)
        stacked_remainder = np.stack(remainders, axis=0).astype(np.float32)
        with torch.no_grad():
            mode_targets = torch.cat(
                (
                    torch.as_tensor(stacked_modes, dtype=torch.float32),
                    torch.as_tensor(stacked_remainder, dtype=torch.float32)[:, None, :],
                ),
                dim=1,
            )
            weights = mode_association_weights(
                mode_targets[None],
                torch.as_tensor(eyes, dtype=torch.float32)[None],
            )[0].cpu().numpy()
        valid = np.ones(FRONTAL_CHANNELS, dtype=bool)
        return {
            "modes": stacked_modes,
            "remainder": stacked_remainder,
            "association_weights": np.asarray(weights, dtype=np.float32),
            "mode_valid": valid,
            "diagnostics": diagnostics,
        }

    def get(
        self,
        values: np.ndarray,
        eyes: np.ndarray,
        record: str,
        start: int,
        *,
        write: bool = True,
    ) -> dict[str, Any]:
        """Return cached or newly computed VMD labels for one scored block."""
        values = _check_waveform(values, "values", FRONTAL_CHANNELS, SCORED_SAMPLES)
        eyes = _check_waveform(eyes, "eyes", 2, SCORED_SAMPLES)
        identity = self.identity(values, eyes, record, start)
        path = self.root / f"{identity}.npz"
        if path.exists():
            loaded = self._load(path, identity, values)
            if loaded is None:
                raise RuntimeError("cache entry could not be loaded")
            return loaded
        labels = self._compute(values, eyes)
        if write:
            atomic_npz(
                path,
                {
                    "identity": np.asarray(identity),
                    "modes": labels["modes"],
                    "remainder": labels["remainder"],
                    "association_weights": labels["association_weights"],
                    "mode_valid": labels["mode_valid"],
                    "diagnostics": np.asarray(
                        json.dumps(json_safe(labels["diagnostics"]), allow_nan=False)
                    ),
                    "recipe": np.asarray(
                        json.dumps(json_safe(self.recipe), allow_nan=False)
                    ),
                    "source_sha": np.asarray(self.source_sha),
                    "record": np.asarray(str(record)),
                    "start": np.asarray(int(start)),
                    "branch": np.asarray(self.branch),
                },
            )
            manifest = {
                "identity": identity,
                "record": str(record),
                "start": int(start),
                "branch": self.branch,
                "source_sha": self.source_sha,
                "recipe": json_safe(self.recipe),
                "mode_centers_hz": [item["centers_hz"] for item in labels["diagnostics"]],
                "hit_iteration_limit": False,
            }
            with (self.root / "manifest.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(manifest, allow_nan=False) + "\n")
        return labels


def select_frontal(
    values: np.ndarray, indices: Sequence[int] = FRONTAL_INDICES
) -> np.ndarray:
    """Select the declared frontal rows without reordering other channels."""
    array = np.asarray(values)
    if array.ndim < 2:
        raise ValueError("values must have a channel axis")
    selected = array[list(indices)]
    if selected.shape[0] != FRONTAL_CHANNELS:
        raise ValueError(f"expected {FRONTAL_CHANNELS} frontal rows")
    return selected


def window_starts(
    samples: int,
    *,
    scored: int = SCORED_SAMPLES,
    context: int = CONTEXT_SAMPLES,
    hop: int = SCORED_SAMPLES,
) -> list[int]:
    """Scored-tail start indices whose context window stays inside a recording."""
    if samples < context + scored:
        return []
    if hop < 1:
        raise ValueError("hop must be positive")
    last = samples - scored
    return list(range(context, last + 1, int(hop)))


def extract_scored_windows(
    eeg: np.ndarray,
    clean: np.ndarray,
    eyes: np.ndarray,
    *,
    record: str,
    starts: Iterable[int],
    availability: np.ndarray | None = None,
    eog_valid: np.ndarray | None = None,
    indices: Sequence[int] = FRONTAL_INDICES,
    source_sha: str = "",
) -> list[dict[str, Any]]:
    """Extract aligned 1536-sample input blocks and 1024-sample scored tails."""
    eeg = np.asarray(eeg)
    clean = np.asarray(clean)
    eyes = np.asarray(eyes)
    if eeg.shape != clean.shape or eeg.ndim != 2:
        raise ValueError("eeg and clean must be matching channel x samples arrays")
    if eyes.ndim != 2 or eyes.shape[0] != 2 or eyes.shape[1] != eeg.shape[1]:
        raise ValueError("eyes must be 2 x samples aligned with EEG")
    if not (np.isfinite(eeg).all() and np.isfinite(clean).all() and np.isfinite(eyes).all()):
        raise ValueError("source arrays contain nonfinite samples")
    mask = np.ones(eeg.shape[0], dtype=bool) if availability is None else np.asarray(availability, dtype=bool)
    if mask.shape != (eeg.shape[0],):
        raise ValueError("availability must have one value per source channel")
    eye_mask = np.ones(2, dtype=bool) if eog_valid is None else np.asarray(eog_valid, dtype=bool)
    if eye_mask.shape != (2,):
        raise ValueError("eog_valid must have two values")
    windows = []
    for start in starts:
        start = int(start)
        input_start = start - CONTEXT_SAMPLES
        stop = start + SCORED_SAMPLES
        if input_start < 0 or stop > eeg.shape[1]:
            raise ValueError(f"window start {start} does not fit the recording")
        raw = select_frontal(eeg[:, input_start:stop], indices)
        clean_block = select_frontal(clean[:, input_start:stop], indices)
        windows.append(
            {
                "record": str(record),
                "start": start,
                "raw": np.ascontiguousarray(raw, dtype=np.float32),
                "clean": np.ascontiguousarray(clean_block, dtype=np.float32),
                "target": np.ascontiguousarray(clean_block[:, -SCORED_SAMPLES:], dtype=np.float32),
                "eyes": np.ascontiguousarray(eyes[:, start:stop], dtype=np.float32),
                "availability": np.asarray(mask[list(indices)], dtype=bool),
                "eog_valid": eye_mask.copy(),
                "source_sha": str(source_sha),
            }
        )
    return windows


def load_prepared_klados(
    prepared: str | Path,
    split: str,
    *,
    indices: Sequence[int] = FRONTAL_INDICES,
    input_samples: int = INPUT_SAMPLES,
    scored: int = SCORED_SAMPLES,
) -> list[dict[str, Any]]:
    """Load one prepared Klados split with file-hash and shape verification.

    This is an adapter around the existing prepared layout; it does not infer
    availability from a row index and requires both measured EOG axes.
    """
    prepared = Path(prepared).resolve()
    index_path = prepared / "dataset_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"prepared dataset index not found: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    selected = sorted(
        (
            row
            for row in rows
            if row.get("domain") == "klados"
            and row.get("kind") == "paired"
            and row.get("split") == split
        ),
        key=lambda row: (str(row.get("record")), int(row.get("start", 0))),
    )
    if not selected:
        raise ValueError(f"no Klados paired rows for split {split!r}")
    windows = []
    for row in selected:
        path = (prepared / row["path"]).resolve()
        if not path.is_relative_to(prepared) or not path.is_file():
            raise ValueError("prepared array path escaped the prepared root")
        if sha256(path) != row.get("sha256"):
            raise ValueError("prepared array provenance hash differs")
        with np.load(path, allow_pickle=False) as stored:
            x = stored["x"]
            target = stored["target"]
            eyes = stored["eyes"]
            mask = stored["mask"]
            eog_mask = stored["eog_mask"]
            if x.shape != (19, input_samples) or target.shape != (19, input_samples):
                raise ValueError("prepared frontal block axes changed")
            if eyes.shape not in ((2, scored), (2, input_samples)) or mask.shape != (19,) or eog_mask.shape != (2,):
                raise ValueError("prepared EOG/mask axes changed")
            # The canonical preparation stores the same 512-sample context
            # for EEG and measured EOG; privileged labels use its scored tail.
            eyes = eyes[:, -scored:]
            if int(stored["sample_rate"]) != int(SAMPLE_RATE):
                raise ValueError("prepared sample rate changed")
            if not mask.all() or not eog_mask.all():
                raise ValueError("prepared Klados row requires full montage and both EOG axes")
        raw = select_frontal(x, indices)
        clean = select_frontal(target, indices)
        windows.append(
            {
                "record": str(row["record"]),
                "start": int(row["start"]),
                "raw": np.ascontiguousarray(raw, dtype=np.float32),
                "clean": np.ascontiguousarray(clean, dtype=np.float32),
                "target": np.ascontiguousarray(clean[:, -scored:], dtype=np.float32),
                "eyes": np.ascontiguousarray(eyes, dtype=np.float32),
                "availability": np.ones(FRONTAL_CHANNELS, dtype=bool),
                "eog_valid": np.ones(2, dtype=bool),
                "source_sha": str(row.get("sha256", "")),
                "path": str(path),
            }
        )
    return windows


def recording_groups(windows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group every window by recording identity; no window crosses a group."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for window in windows:
        record = str(window["record"])
        groups.setdefault(record, []).append(dict(window))
    return groups


def grouped_recording_folds(
    records: Iterable[str],
    *,
    folds: int = 5,
    seed: int = 42,
    calibration_count: int = 5,
) -> list[dict[str, Any]]:
    """Outer record-level folds with inner calibration/fit separation.

    Every recording appears in exactly one score fold, and fit/calibration/score
    sets are mutually disjoint.  Windows are not shuffled independently, so a
    recording can never straddle a split boundary.
    """
    unique = sorted(set(map(str, records)))
    if folds < 2:
        raise ValueError("folds must be at least two")
    if calibration_count < 1:
        raise ValueError("calibration_count must be positive")
    if len(unique) < folds + calibration_count + 1:
        raise ValueError("insufficient distinct recordings for nested isolation")
    shuffled = np.random.default_rng(int(seed)).permutation(unique)
    result = []
    for index, score in enumerate(np.array_split(shuffled, int(folds))):
        remaining = np.asarray([record for record in shuffled if record not in set(score)])
        inner = np.random.default_rng(int(seed) + 1000 + index).permutation(remaining)
        calibration = inner[: int(calibration_count)].tolist()
        fit = inner[int(calibration_count) :].tolist()
        if set(fit) & set(calibration) or set(fit) & set(score) or set(calibration) & set(score):
            raise AssertionError("record split overlap")
        result.append(
            {
                "fold": index,
                "fit": fit,
                "calibration": calibration,
                "score": score.tolist(),
            }
        )
    return result


def _stack_optional(values: list[np.ndarray | None], dtype: torch.dtype) -> torch.Tensor | None:
    if any(value is None for value in values):
        if all(value is None for value in values):
            return None
        raise ValueError("a batch mixes present and absent privileged labels")
    return torch.as_tensor(np.stack(values, axis=0), dtype=dtype)


def collate_windows(
    windows: Sequence[Mapping[str, Any]],
    cache: FrontalVmdLabelCache | None = None,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    require_privileged: bool = True,
) -> TrainingBatch:
    """Collate window dictionaries into a validated :class:`TrainingBatch`.

    When a cache is supplied, mandatory VMD labels are obtained from it using
    each window's scored dirty tail and measured EOG.  Windows may also carry
    pre-computed ``modes``/``remainder`` labels directly (for synthetic tests).
    """
    if not windows:
        raise ValueError("cannot collate an empty window list")
    raw, clean, eyes, modes, remainder = [], [], [], [], []
    availability, mode_valid, eog_valid = [], [], []
    records, starts, source_hashes = [], [], {}
    for window in windows:
        raw.append(np.asarray(window["raw"], dtype=np.float32))
        clean.append(np.asarray(window["clean"], dtype=np.float32))
        eyes_value = window.get("eyes")
        eyes.append(None if eyes_value is None else np.asarray(eyes_value, dtype=np.float32))
        if cache is not None:
            if eyes_value is None:
                raise ValueError("VMD cache requires measured EOG")
            labels = cache.get(
                np.asarray(window["raw"], dtype=np.float32)[:, -SCORED_SAMPLES:],
                np.asarray(eyes_value, dtype=np.float32),
                str(window["record"]),
                int(window["start"]),
            )
            modes.append(labels["modes"])
            remainder.append(labels["remainder"])
            mode_valid.append(labels["mode_valid"])
        else:
            modes.append(
                None
                if window.get("modes") is None
                else np.asarray(window["modes"], dtype=np.float32)
            )
            remainder.append(
                None
                if window.get("remainder") is None
                else np.asarray(window["remainder"], dtype=np.float32)
            )
            mode_valid.append(
                None
                if window.get("mode_valid") is None
                else np.asarray(window["mode_valid"], dtype=bool)
            )
        availability.append(np.asarray(window.get("availability", np.ones(FRONTAL_CHANNELS)), dtype=bool))
        eog_valid.append(np.asarray(window.get("eog_valid", np.ones(2)), dtype=bool))
        records.append(str(window["record"]))
        starts.append(int(window["start"]))
        source_hashes.setdefault(str(window["record"]), str(window.get("source_sha", "")))
    batch = TrainingBatch(
        raw=torch.as_tensor(np.stack(raw, axis=0), dtype=dtype),
        clean=torch.as_tensor(np.stack(clean, axis=0), dtype=dtype),
        availability=torch.as_tensor(np.stack(availability, axis=0), dtype=torch.bool),
        eyes=_stack_optional(eyes, dtype),
        modes=_stack_optional(modes, dtype),
        remainder=_stack_optional(remainder, dtype),
        mode_valid=_stack_optional(mode_valid, torch.bool),
        eog_valid=torch.as_tensor(np.stack(eog_valid, axis=0), dtype=torch.bool),
        records=tuple(records),
        starts=tuple(starts),
        source_hashes=source_hashes,
    ).to(device)
    return validate_training_batch(batch, require_privileged=require_privileged)


@dataclass
class FrontalPairedDataset:
    """Small window dataset with an optional input-bound VMD label cache."""

    windows: list[dict[str, Any]]
    cache: FrontalVmdLabelCache | None = None

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.windows[index])

    def batch(self, indices: Sequence[int], **kwargs: Any) -> TrainingBatch:
        selected = [self.windows[int(index)] for index in indices]
        return collate_windows(selected, self.cache, **kwargs)

    def manifest(self, path: str | Path) -> dict[str, Any]:
        payload = {
            "windows": len(self.windows),
            "records": sorted({str(window["record"]) for window in self.windows}),
            "starts": [int(window["start"]) for window in self.windows],
            "vmd_recipe": json_safe(self.cache.recipe) if self.cache else None,
            "source_sha": self.cache.source_sha if self.cache else None,
        }
        save_json(path, payload)
        return payload
