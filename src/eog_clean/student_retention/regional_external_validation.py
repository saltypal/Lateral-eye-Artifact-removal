"""Frozen regional-model external validation; never fits a student or opens train rows.

Native EEG is an observation/preservation proxy, never paired-clean SNR truth.
Controlled injections recover a known native recipient, not certified clean EEG.
ASR is the fixed experimental ASRpy arm, fitted only on preceding dirty NF EEG.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import signal
import threading
import time

import numpy as np
import torch

from . import preparation
from .evaluation import correlation, preservation, probe_metrics
from .regional_bigru import RegionalBiGRU, FRONTAL_INDICES
from ..regional_teacher_v2.frontal import DecompositionCache
from ..regional_teacher_v2.model import ModeTeacher
from ..data import osf_trials

F = list(FRONTAL_INDICES)
NF = [i for i in range(19) if i not in F]
TEACHER_SHA = "6c2669e6ef5eb5a907717a000bba040a6ddc9526902b6c70986ad20c1e434246"
PILOTS = ("osf:p09:study02_p09_prep", "osf:p19:study03_p19_prep")
ASR_RECIPE = dict(
    backend="asrpy",
    version="0.0.8",
    cutoff=30.0,
    maxdims=0.33,
    win_len=0.5,
    strength=0.5,
    lookahead=0.25,
    stepsize=32,
    mem_splits=1,
    blocksize=100,
    input_route="original_contaminated_NF",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    return None if isinstance(value, float) and not np.isfinite(value) else value


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_safe(value), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Deadline(TimeoutError):
    pass


class Budget:
    """POSIX main-thread alarm plus guards around every costly protocol stage."""

    def __init__(self, seconds):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("wall_seconds must be finite and positive")
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.alarm = (
            hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
        )

    def guard(self):
        if time.monotonic() >= self.deadline:
            raise Deadline("Global wall budget exhausted")

    def __enter__(self):
        if self.alarm:
            self.old_handler = signal.getsignal(signal.SIGALRM)
            self.old_timer = signal.getitimer(signal.ITIMER_REAL)
            signal.signal(signal.SIGALRM, lambda *_: self.expire())
            signal.setitimer(signal.ITIMER_REAL, max(0.001, self.deadline - time.monotonic()))
        return self

    @staticmethod
    def expire():
        raise Deadline("Global POSIX wall alarm expired")

    def __exit__(self, *_):
        if self.alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.old_handler)
            # Preserve any enclosing timer, adjusted for elapsed time.
            if self.old_timer[0]:
                signal.setitimer(
                    signal.ITIMER_REAL,
                    max(0.001, self.old_timer[0] - (time.monotonic() - self.started)),
                    self.old_timer[1],
                )


def participant(record):
    parts = str(record).split(":")
    return ":".join(parts[:2]) if parts[0] == "osf" else str(record)


def select_donor(recipient, candidates):
    """Fix the first lexicographic different-participant donor before outcomes."""
    eligible = sorted(
        (key for key in candidates if participant(key[0]) != participant(recipient)),
        key=lambda key: tuple(str(v) for v in key),
    )
    if not eligible:
        raise ValueError("No different-participant rest ocular donor")
    return eligible[0]


def lemon_microvolts(item):
    """Convert declared MNE volts before the teacher's amplitude-dependent floors."""
    if item["metadata"]["units"] != "volts via MNE":
        raise ValueError("Unexpected LEMON source units; no amplitude-based conversion inference")
    result = dict(
        item,
        calibration=np.asarray(item["calibration"], np.float32) * 1e6,
        metadata=dict(
            item["metadata"],
            inference_units="microvolts",
            unit_conversion="declared MNE volts multiplied by1e6 before all models/ASR",
        ),
    )
    result["windows"] = [
        dict(
            window,
            x=np.asarray(window["x"], np.float32) * 1e6,
            eyes=np.asarray(window["eyes"], np.float32) * 1e6,
        )
        for window in item["windows"]
    ]
    return result


def chronological_parts(x):
    """OSF: 10 s dirty calibration, gap48, 512 context, 1024 scored samples."""
    x = np.asarray(x)
    if x.shape != (19, 3072):
        raise ValueError("Two complete contiguous 1536-sample windows are required")
    return dict(
        prefix=x[:, :2000].copy(),
        context=x[:, 1536:3072].copy(),
        score=x[:, 2048:3072].copy(),
        calibration_interval=[0, 2000],
        score_interval=[2048, 3072],
        context_interval=[1536, 3072],
        calibration_overlaps_context=True,
        calibration_overlaps_score=False,
    )


def native_groups(index, expected_participants=39, pilots=PILOTS):
    selected = [
        row
        for row in index
        if row["domain"] == "osf" and row["kind"] in ("native", "native_observation")
    ]
    records = {row["record"] for row in selected}
    missing = sorted(set(pilots) - records)
    if missing:
        raise ValueError("Exact pilot records absent; no substitution: " + repr(missing))
    observed = {participant(record) for record in records}
    if len(observed) != expected_participants:
        raise ValueError(
            f"OSF participant coverage differs: {len(observed)} != {expected_participants}"
        )
    groups = {}
    for row in selected:
        detail = row.get("detail") or {}
        if "trial_index" not in detail or "condition" not in detail:
            raise ValueError("OSF native row lacks condition/trial metadata")
        key = (
            row["record"],
            int(detail["trial_index"]),
            detail.get("block"),
            int(detail["condition"]),
        )
        groups.setdefault(key, []).append(row)
    order = lambda key: (
        list(pilots).index(key[0]) if key[0] in pilots else len(pilots),
        key[0],
        key[1],
        str(key[2]),
    )
    return [
        (key, sorted(rows, key=lambda row: int(row["start"])))
        for key, rows in sorted(groups.items(), key=lambda item: order(item[0]))
    ]


def read_native_group(root, rows):
    if len(rows) not in (1, 2) or [int(row["start"]) for row in rows] != [0, 1536][: len(rows)]:
        raise ValueError("Excluded trial: need start0 context or contiguous starts[0,1536]")
    loaded = []
    root = Path(root).resolve()
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or digest(path) != row["sha256"]:
            raise ValueError("Native input path/SHA mismatch")
        with np.load(path, allow_pickle=False) as z:
            item = {key: z[key].copy() for key in ("x", "eyes", "mask", "eog_mask")}
            if "sample_rate" not in z or float(z["sample_rate"]) != 200:
                raise ValueError("Native sample rate must be200")
        for key, shape in (
            ("x", (19, 1536)),
            ("eyes", (2, 1536)),
            ("mask", (19,)),
            ("eog_mask", (2,)),
        ):
            if item[key].shape != shape:
                raise ValueError("Malformed native array: " + key)
        for key in ("mask", "eog_mask"):
            if not np.isin(item[key], [0, 1]).all():
                raise ValueError("Availability masks require boolean0/1")
            item[key] = item[key].astype(bool)
        if (
            not item["mask"].any()
            or not np.isfinite(item["x"][item["mask"]]).all()
            or not np.isfinite(item["eyes"][item["eog_mask"]]).all()
        ):
            raise ValueError("Nonfinite available native EEG/EOG")
        item["x"][~item["mask"]] = 0
        item["eyes"][~item["eog_mask"]] = 0
        loaded.append(item)
    if len(loaded) == 2 and not all(
        np.array_equal(loaded[0][key], loaded[1][key]) for key in ("mask", "eog_mask")
    ):
        raise ValueError("Availability changes within reconstructed trial")
    return dict(
        x=np.concatenate([r["x"] for r in loaded], -1),
        eyes=np.concatenate([r["eyes"] for r in loaded], -1),
        mask=loaded[0]["mask"],
        eog_mask=loaded[0]["eog_mask"],
    )


def load_frozen_models(training_root, teacher_checkpoint, spec):
    """Only SHA-pinned checkpoints; no optimizer, fitting rows, or training state."""
    if spec["teacher_sha256"] != TEACHER_SHA or digest(teacher_checkpoint) != TEACHER_SHA:
        raise ValueError("Frozen Super Frontal teacher SHA differs")
    state = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    recipe = state["recipe"]
    if (
        list(recipe["profile"]) != [3, 2000]
        or list(recipe["hidden"]) != [48, 32]
        or recipe["architecture"] != "encoder"
    ):
        raise ValueError("Frozen teacher recipe drift")
    teacher = ModeTeacher(hidden=(48, 32), architecture="encoder", k=3)
    teacher.load_state_dict(state["model"], strict=True)
    if not isinstance(state["hard_gate"], bool) or not np.isfinite(float(state["gate_offset"])):
        raise ValueError("Explicit finite teacher gate checkpoint metadata required")
    gate = dict(hard_gate=state["hard_gate"], gate_offset=float(state["gate_offset"]))
    teacher.hard_gate, teacher.gate_offset = gate["hard_gate"], gate["gate_offset"]
    teacher.eval().requires_grad_(False)
    root = Path(training_root).resolve()
    models = {}
    for row in spec["checkpoints"]:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or digest(path) != row["sha256"]:
            raise ValueError("Student checkpoint path/SHA differs")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        candidate = row["candidate"]
        if checkpoint["candidate"] != candidate or checkpoint["seed"] != row["seed"]:
            raise ValueError("Student candidate/seed differs from frozen selection")
        model = (
            RegionalBiGRU(candidate, copy.deepcopy(teacher), gate)
            if candidate == "estimated_eog"
            else RegionalBiGRU(candidate)
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        if model.teacher is not None:
            if (
                model.teacher.hard_gate != teacher.hard_gate
                or model.teacher.gate_offset != teacher.gate_offset
                or any(
                    not torch.equal(value, teacher.state_dict()[key])
                    for key, value in model.teacher.state_dict().items()
                )
            ):
                raise ValueError("Student embedded teacher differs from pinned comparator")
        model.eval().requires_grad_(False)
        label = f"{candidate}_seed{row['seed']}"
        if label in models:
            raise ValueError("Duplicate frozen model label")
        models[label] = model
    if {model.candidate for model in models.values()} != {"direct", "estimated_eog"}:
        raise ValueError("Both selected regional candidates are required")
    return models, teacher


def student_forward(model, eeg, mask, modes=None):
    """Complete student runtime boundary: EEG/mask and EEG-derived modes only."""
    x = np.asarray(eeg, np.float32).copy()
    x[~np.asarray(mask, bool)] = 0
    with torch.inference_mode():
        return (
            model(
                torch.from_numpy(x[None]),
                channel_mask=torch.as_tensor(mask[None]),
                modes=(
                    None if modes is None else torch.from_numpy(np.asarray(modes, np.float32)[None])
                ),
            )["cleaned"][0]
            .numpy()
            .copy()
        )


class FixedASR:
    """Fixed ASRpy0.0.8 parameters and audited dirty-only calibration."""

    def __init__(self):
        from asr_python_library_pilot import (
            _raw_mne,
            _calibration_audit,
            _patch_asrpy_numpy2_scalar_compatibility,
        )

        if importlib.metadata.version("asrpy") != "0.0.8":
            raise RuntimeError("Require audited asrpy==0.0.8")
        self.raw_mne, self.audit = _raw_mne, _calibration_audit
        self.compatibility = _patch_asrpy_numpy2_scalar_compatibility()

    def fit(self, prefix, present_nf, unit_factor=1.0):
        from asrpy import ASR

        if not present_nf or np.shape(prefix)[1] < 400:
            raise ValueError("ASR needs available NF channels and at least2s calibration")
        x = np.asarray(prefix, float)[present_nf] * unit_factor
        names = [preparation.NAMES[i] for i in present_nf]
        model = ASR(
            sfreq=200,
            cutoff=30.0,
            blocksize=100,
            win_len=0.5,
            win_overlap=0.66,
            max_dropout_fraction=0.1,
            min_clean_fraction=0.25,
            max_bad_chans=0.3,
            method="euclid",
        )
        retained, mask = model.fit(self.raw_mne(x, names), picks="eeg", return_clean_window=True)
        audit = self.audit(x, np.asarray(retained) * 1e6, mask)
        if not audit["reference_valid_under_existing_two_second_gate"]:
            raise RuntimeError("ASR calibration audit failed: " + json.dumps(_safe(audit)))
        return dict(model=model, indices=present_nf, names=names, factor=unit_factor), audit

    def replay(self, fitted, eeg):
        ids, factor = fitted["indices"], fitted["factor"]
        values = np.asarray(eeg, float)[ids] * factor
        branch = copy.deepcopy(fitted["model"])
        result = branch.transform(
            self.raw_mne(values, fitted["names"]),
            picks="eeg",
            lookahead=0.25,
            stepsize=32,
            maxdims=0.33,
            mem_splits=1,
        )
        transformed = np.asarray(result.get_data()) * 1e6
        if transformed.shape != values.shape or not np.isfinite(transformed).all():
            raise RuntimeError("ASR output shape/finite contract failed")
        return (values + 0.5 * (transformed - values)) / factor


def _finite_corr(a, b):
    value = float(correlation(np.asarray(a)[None], np.asarray(b)[None])[0])
    return value if np.isfinite(value) else None


def measure(raw, output, mask, eyes=None, eog_mask=None, reference=None, kind="native_observation"):
    """Mask every metric; SNR is exclusively controlled known-recipient recovery."""
    raw, output = np.asarray(raw, float), np.asarray(output, float)
    mask = np.asarray(mask, bool)
    if raw.shape != output.shape or raw.shape[0] != 19 or mask.shape != (19,):
        raise ValueError("Metric arrays/mask differ")
    recovery = kind in ("paired", "controlled", "controlled_challenge") and reference is not None
    rows = {}
    for label, group in (("frontal", F), ("nonfrontal", NF), ("whole", list(range(19)))):
        ids = [i for i in group if mask[i]]
        if not ids:
            rows[label] = dict(channels=[], available=False, recovery_snr_db=None)
            continue
        x, y = raw[ids], output[ids]
        p = preservation(x, y)
        channels = []
        for i in ids:
            associations = []
            for axis in range(2):
                valid = eyes is not None and eog_mask is not None and eog_mask[axis]
                before = _finite_corr(raw[i], eyes[axis]) if valid else None
                after = _finite_corr(output[i], eyes[axis]) if valid else None
                recipient = _finite_corr(reference[i], eyes[axis]) if valid and recovery else None
                associations.append(
                    dict(
                        before_signed=before,
                        after_signed=after,
                        before_absolute=None if before is None else abs(before),
                        after_absolute=None if after is None else abs(after),
                        recipient_absolute=None if recipient is None else abs(recipient),
                        before_excess=(
                            None
                            if before is None or recipient is None
                            else abs(before) - abs(recipient)
                        ),
                        after_excess=(
                            None
                            if after is None or recipient is None
                            else abs(after) - abs(recipient)
                        ),
                    )
                )
            signal_channel = float(np.square(reference[i]).sum()) if recovery else None
            before_channel = float(np.square(raw[i] - reference[i]).sum()) if recovery else None
            after_channel = float(np.square(output[i] - reference[i]).sum()) if recovery else None
            channel_db = lambda error: (
                float(10 * np.log10(signal_channel / error)) if signal_channel and error else None
            )
            channels.append(
                dict(
                    index=i,
                    name=preparation.NAMES[i],
                    eog=associations,
                    before_snr_db=channel_db(before_channel),
                    after_snr_db=channel_db(after_channel),
                    clean_cc_before=_finite_corr(raw[i], reference[i]) if recovery else None,
                    clean_cc_after=_finite_corr(output[i], reference[i]) if recovery else None,
                    reference_energy=signal_channel,
                    before_error_energy=before_channel,
                    after_error_energy=after_channel,
                    perfect_recovery=bool(recovery and signal_channel and after_channel == 0),
                )
            )
        signal = float(np.square(reference[ids]).sum()) if recovery else None
        error = float(np.square(output[ids] - reference[ids]).sum()) if recovery else None
        before_error = float(np.square(raw[ids] - reference[ids]).sum()) if recovery else None
        db = lambda err: float(10 * np.log10(signal / err)) if signal and err else None
        rows[label] = dict(
            channels=channels,
            available=True,
            input_energy=float(np.square(x).sum()),
            modification_energy=float(np.square(y - x).sum()),
            modification=p,
            reference_signal_energy=signal,
            recovery_error_energy=error,
            before_error_energy=before_error,
            recovery_snr_db=db(error),
            before_recovery_snr_db=db(before_error),
            perfect_recovery=bool(recovery and signal and error == 0),
            recovery_reference=(
                (
                    "paired Klados clean target; exposure status not guaranteed untouched"
                    if kind == "paired"
                    else "known native rest recipient; not certified clean"
                )
                if recovery
                else None
            ),
            association_label=(
                "donor excess association"
                if kind.startswith("controlled")
                else "native measured EOG association"
            ),
            neural_loss_percent=None,
        )
    return _safe(rows)


def pooled(rows, grouping=("domain", "kind", "method")):
    result = []
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in grouping)
        groups.setdefault(key, []).append(row)
    for key, items in sorted(groups.items()):
        for region in ("frontal", "nonfrontal", "whole"):
            selected = [r[region] for r in items if r[region]["available"]]
            native = key[grouping.index("kind")] not in (
                "paired",
                "controlled",
                "controlled_challenge",
            )
            signal = sum(r["reference_signal_energy"] or 0 for r in selected)
            error = sum(r["recovery_error_energy"] or 0 for r in selected)
            input_energy = sum(r["input_energy"] for r in selected)
            modification = sum(r["modification_energy"] for r in selected)
            associations = {}
            for axis, name in enumerate(("heog", "veog")):
                for phase in ("before", "after"):
                    values = [
                        c["eog"][axis][phase + "_absolute"] for r in selected for c in r["channels"]
                    ]
                    values = [value for value in values if value is not None]
                    associations[f"mean_window_channel_{name}_{phase}_absolute"] = (
                        float(np.mean(values)) if values else None
                    )
                    associations[f"defined_{name}_{phase}_count"] = len(values)
            powers = [
                band["worst_abs_db"] for r in selected for band in r["modification"]["bands"][2:4]
            ]
            defined_power = [v for v in powers if v is not None and np.isfinite(v)]
            result.append(
                dict(
                    zip(grouping, key),
                    region=region,
                    windows=len(selected),
                    participants=len({r["participant"] for r in items}),
                    signal_energy=None if native else signal,
                    error_energy=None if native else error,
                    recovery_snr_db=(
                        float(10 * np.log10(signal / error))
                        if not native and signal and error
                        else None
                    ),
                    perfect_recovery=not native and signal > 0 and error == 0,
                    pooled_relative_rms_modification=(
                        float(np.sqrt(modification / input_energy)) if input_energy else None
                    ),
                    worst_window_covariance_change=max(
                        (r["modification"]["covariance_error"] for r in selected), default=None
                    ),
                    worst_defined_alpha_beta_power_change_db=max(defined_power, default=None),
                    undefined_alpha_beta_power_count=len(powers) - len(defined_power),
                    **associations,
                    qualified=False,
                )
            )
    return _safe(result)


class ExternalValidation:
    def __init__(
        self, prepared_root, training_root, output, teacher_checkpoint, lemon_manifest, spec, budget
    ):
        self.root, self.output, self.spec, self.budget = (
            Path(prepared_root).resolve(),
            Path(output),
            dict(spec),
            budget,
        )
        self.rows, self.exclusions, self.probes, self.calibrations, self.completed = (
            [],
            [],
            [],
            [],
            [],
        )
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "waveforms").mkdir()
        self.status, self.failure = "initializing", None
        self.provenance = dict(
            no_student_training=True,
            no_train_rows_opened=True,
            off_ocular_certification=False,
            all_methods_experimental=True,
            native_snr=False,
            source_sha256=digest(__file__),
            python=platform.python_version(),
            torch=torch.__version__,
            device="cpu",
            asr_recipe=ASR_RECIPE,
            unit_policy="OSF source amplitude units not independently established; retained source values with microvolt assumption for ASR adapter. LEMON declared MNE volts converted to microvolts before all inference/ASR",
            runtime_policy=(
                "POSIX wall alarm+stage guards"
                if budget.alarm
                else "cooperative stage guards; caller must enforce hard process timeout"
            ),
            context_note="Prepared3072-only route: calibration precedes scoring but overlaps historical context by464 samples. Original-source route: calibration is an earlier trial; neither context nor scoring samples enter that fit",
        )
        self.provenance["timing_scope"] = (
            "CPU perf_counter frontal runtime includes EEG-only VMD cache lookup/miss and neural forward; excludes checkpoint/input loading. ASR fit+transform recorded separately. Cache sharing means timings are not cold-start model comparisons."
        )
        self.models = self.teacher = self.cache = self.asr = None
        self.raw_record = None
        self.training_root, self.teacher_checkpoint, self.lemon_manifest = (
            Path(training_root),
            Path(teacher_checkpoint),
            Path(lemon_manifest),
        )

    def event(self, name, **fields):
        value = dict(event=name, elapsed_seconds=time.monotonic() - self.budget.started)
        value.update(fields)
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_safe(value), allow_nan=False) + "\n")
        print("REGIONAL_EXTERNAL", name, json.dumps(_safe(fields)), flush=True)

    def exclude(self, reason, **fields):
        self.exclusions.append(dict(reason=str(reason), **fields))

    def setup(self):
        for path, key in (
            (self.root / "dataset_index.json", "expected_index_sha256"),
            (self.lemon_manifest, "expected_lemon_manifest_sha256"),
        ):
            self.budget.guard()
            if digest(path) != self.spec[key]:
                raise ValueError("Pinned input SHA differs: " + str(path))
        self.index = json.loads((self.root / "dataset_index.json").read_text())["rows"]
        self.groups = native_groups(
            self.index,
            int(self.spec.get("expected_osf_participants", 39)),
            tuple(self.spec.get("pilot_records", PILOTS)),
        )
        if self.spec.get("raw_osf_root"):
            expected_hashes = self.spec.get(
                "expected_osf_source_hashes", self.spec.get("raw_osf_set_sha256", {})
            )
            if not all(key[0] in expected_hashes for key, _ in self.groups):
                raise ValueError("Every raw OSF source record requires a frozen SET hash")
            expected_manifest = self.spec.get("expected_native_source_manifest_sha256")
            if (
                expected_manifest is not None
                and digest(self.root / "native_source_manifest.json") != expected_manifest
            ):
                raise ValueError("Frozen native source manifest SHA differs")
        manifest = json.loads(self.lemon_manifest.read_text())
        self.lemon_rows = manifest["participants"]
        if len(self.lemon_rows) != 6 or len({r["participant"] for r in self.lemon_rows}) != 6:
            raise ValueError("Exactly six header-frozen fresh LEMON participants are required")
        self.models, self.teacher = load_frozen_models(
            self.training_root, self.teacher_checkpoint, self.spec
        )
        self.provenance.update(
            index_sha256=self.spec["expected_index_sha256"],
            teacher_sha256=TEACHER_SHA,
            lemon_manifest_sha256=self.spec["expected_lemon_manifest_sha256"],
            checkpoints=self.spec["checkpoints"],
            fixed_selection=[
                dict(record=k[0], trial_index=k[1], block=k[2], condition=k[3])
                for k, _ in self.groups
            ],
            lemon_selection=[r["participant"] for r in self.lemon_rows],
        )
        self.cache = DecompositionCache(
            self.output / "mode_cache",
            dict(sample_rate=200, frontal_indices=F, vmd=dict(tolerance=1e-6, max_iterations=5000)),
            digest(__file__),
        )
        try:
            self.asr = FixedASR()
            self.provenance["asr_compatibility"] = self.asr.compatibility
        except Deadline:
            raise
        except Exception as error:
            self.exclude(error, domain="all", stage="asr_initialization")
        self.budget.guard()
        self.status = "running"
        self.event("frozen_inputs_verified", osf_trials=len(self.groups), lemon_participants=6)

    def modes(self, x, mask):
        self.budget.guard()
        modes = np.zeros((7, 3, 1024), np.float32)
        positions = [j for j, i in enumerate(F) if mask[i] and np.any(x[i, -1024:] != 0)]
        if positions:
            values = np.asarray(x[[F[j] for j in positions], -1024:], np.float32)
            decomposed, _ = self.cache.get(
                values, (3, 2000), "external_dirty_" + "_".join(map(str, positions))
            )
            modes[positions] = decomposed
        self.budget.guard()
        return modes

    def frontal(self, label, context, mask, eyes, eog_mask):
        self.budget.guard()
        started = time.perf_counter()
        modes = (
            self.modes(context, mask)
            if label == "superfrontal_measured_eog"
            or self.models[label].candidate == "estimated_eog"
            else None
        )
        if label == "superfrontal_measured_eog":
            if not np.asarray(eog_mask).all():
                raise ValueError("Measured-EOG comparator requires both named HEOG/VEOG axes")
            x = context[:, -1024:].astype(np.float32).copy()
            x[~mask] = 0
            with torch.inference_mode():
                out = self.teacher(
                    torch.from_numpy(x[None, F]),
                    torch.from_numpy(modes[None]),
                    torch.from_numpy(np.asarray(eyes[None, :, -1024:], np.float32)),
                )["cleaned"][0].numpy()
            result = x.copy()
            result[F] = out
        else:
            result = student_forward(self.models[label], context, mask, modes)
        result[~mask] = context[~mask, -1024:]
        elapsed = time.perf_counter() - started
        if not np.isfinite(result[mask]).all():
            raise RuntimeError("Nonfinite available model output")
        self.budget.guard()
        return result, elapsed

    def score_case(self, case, *, do_probe=False, save_example=False):
        self.budget.guard()
        x, eyes, mask, em = (case[key] for key in ("x", "eyes", "mask", "eog_mask"))
        if case["domain"] == "osf":
            if x.shape[-1] == 3072:
                parts = chronological_parts(x)
            elif x.shape == (19, 1536):
                parts = dict(
                    context=x,
                    score=x[:, -1024:],
                    context_interval=[0, 1536],
                    score_interval=[512, 1536],
                    calibration_interval=None,
                )
                if case.get("raw_asr_prefix") is not None:
                    parts["prefix"] = case["raw_asr_prefix"]
                    parts["calibration_interval"] = case["raw_asr_interval"]
                else:
                    case = dict(case, allow_asr=False)
                    self.exclude(
                        "ASR unavailable: only1536-sample context; no verified preceding contiguous contaminated calibration prefix",
                        domain=case["domain"],
                        record=case["record"],
                        trial=case["trial"],
                        kind=case["kind"],
                        stage="asr_coverage",
                    )
            else:
                raise ValueError("OSF case must have1536 or3072 contiguous samples")
        else:
            parts = case["parts"]
        if case.get("raw_asr_prefix") is not None:
            parts["prefix"] = case["raw_asr_prefix"]
            parts["calibration_interval"] = case["raw_asr_interval"]
        elif case["domain"] == "osf" and self.spec.get("raw_osf_root"):
            case = dict(case, allow_asr=False)
        context, raw = parts["context"], parts["score"]
        score_eyes = eyes[:, -1024:]
        fitted, nf_output = None, None
        available_nf = [i for i in NF if mask[i]]
        missing = [preparation.NAMES[i] for i in range(19) if not mask[i]]
        meta = {
            key: case[key]
            for key in ("domain", "record", "participant", "trial", "condition", "kind")
        }
        if self.asr is not None and case.get("allow_asr", True):
            try:
                self.budget.guard()
                started = time.perf_counter()
                fitted, audit = (
                    self.asr.fit(parts["prefix"], available_nf, 1.0)
                    if "fitted_asr" not in case
                    else case["fitted_asr"]
                )
                # Replay the scored raw block only, matching the CPU recheck's
                # independent5.12s transform/reset rather than streaming state.
                nf_output = self.asr.replay(fitted, raw)
                self.calibrations.append(
                    dict(
                        **meta,
                        audit=audit,
                        fit_and_transform_seconds=time.perf_counter() - started,
                        calibration_interval=parts["calibration_interval"],
                        scoring_interval=parts["score_interval"],
                        missing_channels=missing,
                        clean_used=False,
                        preclean=False,
                    )
                )
            except Deadline:
                raise
            except Exception as error:
                self.exclude(
                    error, **meta, stage="asr_calibration_or_transform", missing_channels=missing
                )
                fitted = None
        reference = case.get("reference")
        reference = None if reference is None else reference[:, -1024:]
        labels = list(self.models)
        if em.all():
            labels.append("superfrontal_measured_eog")
        else:
            self.exclude(
                "Measured-EOG comparator skipped: both HEOG/VEOG required",
                **meta,
                stage="comparator",
                missing_eog=[name for name, ok in zip(("HEOG", "VEOG"), em) if not ok],
            )
        probe = None
        if do_probe:
            # Fixed10Hz/5% addition; generic sensitivity only, no off-ocular claim.
            probe = np.zeros_like(context)
            wave = np.sin(2 * np.pi * 10 * np.arange(1024) / 200)
            probe[:, -1024:] = (
                0.05
                * np.sqrt(np.mean(raw.astype(float) ** 2, -1))[:, None]
                * wave[None]
                * np.sqrt(2)
            )
            probe[~mask] = 0
        for label in labels:
            self.budget.guard()
            try:
                baseline, elapsed = self.frontal(label, context, mask, eyes, em)
                perturbed = (
                    self.frontal(label, context + probe, mask, eyes, em)[0]
                    if probe is not None
                    else None
                )
                for variant in ("nf_bypass", "asr30_strength0p5"):
                    if variant != "nf_bypass" and nf_output is None:
                        continue
                    output = baseline.copy()
                    if variant != "nf_bypass":
                        output[available_nf] = nf_output
                    method = label + "__" + variant
                    row = dict(
                        **meta,
                        method=method,
                        missing_channels=missing,
                        missing_eog=[name for name, ok in zip(("HEOG", "VEOG"), em) if not ok],
                        inference_seconds=elapsed,
                        input_context_samples=1536,
                        scored_samples=1024,
                        score_interval=parts.get("score_interval"),
                        asr_calibration=(
                            case.get("raw_asr_interval") if variant != "nf_bypass" else None
                        ),
                        qualified=False,
                        preservation_proxy=case["kind"] == "native"
                        and case.get("preservation_eligible", case["condition"] == 1),
                        injection=case.get("injection"),
                        **measure(raw, output, mask, score_eyes, em, reference, case["kind"]),
                    )
                    self.rows.append(row)
                    if probe is not None:
                        yp = perturbed.copy()
                        if variant != "nf_bypass":
                            yp[available_nf] = self.asr.replay(fitted, raw + probe[:, -1024:])
                        self.probes.append(
                            dict(
                                **meta,
                                method=method,
                                family="generic10Hz5percent",
                                off_ocular=False,
                                **probe_metrics(output[mask], yp[mask], probe[mask, -1024:]),
                            )
                        )
                    if save_example:
                        filename = (
                            method
                            + "-record-"
                            + re_safe(
                                f"{case['domain']}_{case['record']}_{case['trial']}_{case['kind']}"
                            )
                            + ".npz"
                        )
                        arrays = dict(
                            raw=raw,
                            output=output,
                            eog=score_eyes,
                            mask=mask,
                            eog_mask=em,
                            sample_rate=np.array(200),
                            reference_kind=np.array(
                                case["kind"] if reference is not None else "native_observation"
                            ),
                        )
                        if reference is not None:
                            arrays["clean"] = reference
                        np.savez_compressed(self.output / "waveforms" / filename, **arrays)
            except Deadline:
                raise
            except Exception as error:
                self.exclude(
                    error, **meta, method=label, stage="model_or_metrics", missing_channels=missing
                )

    def attach_raw_asr(self, case):
        """Optional verified-source prefix, before later trials of the same record.

        The caller's prepare_sources boundary verifies the original source bundle.
        We additionally log its SET hash and check source/prepared waveform parity.
        Source outcomes never select the calibration trial: only chronology/length.
        """
        raw_root = self.spec.get("raw_osf_root")
        if not raw_root or self.asr is None:
            return case
        record = case["record"]
        if self.raw_record is None or self.raw_record["record"] != record:
            self.raw_record = dict(record=record, failure=None)
            try:
                self.budget.guard()
                filename = record.split(":")[-1] + ".set"
                matches = sorted(Path(raw_root).rglob(filename))
                if len(matches) != 1:
                    raise ValueError("Exact original OSF SET absent/ambiguous: " + filename)
                expected = self.spec.get(
                    "expected_osf_source_hashes", self.spec.get("raw_osf_set_sha256", {})
                ).get(record)
                if expected is None or digest(matches[0]) != expected:
                    raise ValueError("Original OSF SET differs from frozen source hash")
                trials, metadata = osf_trials(matches[0])
                self.budget.guard()
                if metadata["source_set_sha256"] != expected:
                    raise ValueError("Original OSF SET differs from pinned source hash")
                minimum = int(self.spec.get("osf_calibration_min_samples", 400))
                maximum = int(self.spec.get("osf_calibration_max_samples", 2000))
                if not 400 <= minimum <= maximum <= 2000:
                    raise ValueError(
                        "OSF calibration requires400 <= minimum <= maximum <=2000 samples"
                    )
                eligible = sorted(
                    (trial for trial in trials if trial["eeg"].shape[-1] >= minimum),
                    key=lambda trial: trial["index"],
                )
                if not eligible:
                    raise ValueError(
                        f"No chronological OSF trial has{minimum} samples for ASR calibration"
                    )
                calibration = eligible[0]
                prefix_samples = min(maximum, calibration["eeg"].shape[-1])
                prefix, mask = preparation.canonical(
                    calibration["eeg"][:, :prefix_samples], metadata["channel_names"]
                )
                ids = [i for i in NF if mask[i]]
                fitted, audit = self.asr.fit(prefix, ids, 1.0)
                self.raw_record.update(
                    trials={trial["index"]: trial for trial in trials},
                    names=metadata["channel_names"],
                    prefix=prefix,
                    mask=mask,
                    fitted=(fitted, audit),
                    calibration_trial=int(calibration["index"]),
                )
                details = dict(
                    record=record,
                    source_set_sha256=metadata["source_set_sha256"],
                    calibration_trial=int(calibration["index"]),
                    calibration_samples=[0, prefix_samples],
                    calibration_seconds=prefix_samples / 200,
                    calibration_label=(
                        "external8s short calibration exploratory; differs from Klados10s"
                        if prefix_samples == 1600
                        else (
                            "external short calibration exploratory; differs from Klados10s"
                            if prefix_samples < 2000
                            else "external10s calibration"
                        )
                    ),
                    protocol=f"earliest chronological trial with>={minimum}samples; first min({maximum},triallength) contiguous samples; only later trial indices receive ASR; no concatenated fragments or quiet search; original native prefix retained for controlled later-trial injections",
                    source_verification="caller prepare_sources verified original bundle; frozen expected_osf_source_hashes enforced before parsing",
                    unit_policy="unchanged source amplitudes; microvolt assumption for historical ASR adapter",
                    audit=audit,
                )
                self.provenance.setdefault("raw_osf_calibrations", []).append(details)
                self.event(
                    "osf_raw_asr_calibrated",
                    record=record,
                    calibration_trial=int(calibration["index"]),
                    calibration_seconds=prefix_samples / 200,
                )
            except Deadline:
                raise
            except Exception as error:
                self.raw_record["failure"] = str(error)
                self.exclude(
                    error, domain="osf", record=record, stage="raw_asr_source_or_calibration"
                )
        info = self.raw_record
        if info["failure"] is not None or case["trial"] <= info["calibration_trial"]:
            return case
        try:
            trial = info["trials"][case["trial"]]
            canonical, mask = preparation.canonical(
                trial["eeg"][:, : case["x"].shape[-1]], info["names"]
            )
            if not np.array_equal(mask, case["mask"]) or not np.allclose(
                canonical[mask], case["x"][mask], rtol=1e-5, atol=1e-7
            ):
                raise ValueError("Original/prepared OSF waveform or mask parity failed")
            return dict(
                case,
                raw_asr_prefix=info["prefix"],
                fitted_asr=info["fitted"],
                raw_asr_interval=dict(
                    record=record,
                    trial_index=info["calibration_trial"],
                    samples=[0, info["prefix"].shape[-1]],
                    seconds=info["prefix"].shape[-1] / 200,
                ),
            )
        except Deadline:
            raise
        except Exception as error:
            self.exclude(
                error, domain="osf", record=record, trial=case["trial"], stage="raw_prepared_parity"
            )
            return case

    def osf(self):
        rest = {}
        for key, rows in self.groups:
            if key[3] == 1 and not any(participant(k[0]) == participant(key[0]) for k in rest):
                rest[key] = rows
        # Donor identities and both injection seeds are frozen before outcomes.
        donor_plan = {}
        for key in rest:
            try:
                donor_plan[key] = select_donor(key[0], rest)
            except ValueError as error:
                self.exclude(error, record=key[0], stage="controlled_selection")
        self.provenance["controlled_selection"] = [
            dict(
                recipient=key,
                donor=value,
                seeds=[
                    int(self.spec.get("seed", 20261021)) + 2 * i,
                    int(self.spec.get("seed", 20261021)) + 2 * i + 1,
                ],
            )
            for i, (key, value) in enumerate(donor_plan.items())
        ]
        _json(self.output / "provenance.json", self.provenance)
        native_count = {}
        for group_index, (key, rows) in enumerate(self.groups):
            self.budget.guard()
            record, trial, block, condition = key
            try:
                arrays = read_native_group(self.root, rows)
                case = dict(
                    **arrays,
                    domain="osf",
                    record=record,
                    participant=participant(record),
                    trial=trial,
                    condition=condition,
                    kind="native" if condition == 1 else "native_observation",
                )
                case = self.attach_raw_asr(case)
                first = native_count.get(participant(record), 0) == 0
                self.score_case(case, do_probe=key in rest, save_example=record in PILOTS and first)
                native_count[participant(record)] = native_count.get(participant(record), 0) + 1
                if key in donor_plan:
                    donor = read_native_group(self.root, rest[donor_plan[key]])
                    if not donor["eog_mask"].all():
                        raise ValueError("Controlled donor lacks both measured EOG axes")
                    for i, challenge in enumerate((False, True)):
                        self.budget.guard()
                        seed = self.provenance["controlled_selection"][list(donor_plan).index(key)][
                            "seeds"
                        ][i]
                        dirty, details = preparation.injection(
                            arrays["x"],
                            donor["eyes"],
                            arrays["mask"],
                            np.random.default_rng(seed),
                            challenge,
                        )
                        controlled = dict(
                            case,
                            x=dirty,
                            eyes=donor["eyes"],
                            eog_mask=donor["eog_mask"],
                            reference=arrays["x"],
                            kind="controlled_challenge" if challenge else "controlled",
                            injection=dict(**details, donor=donor_plan[key], seed=seed),
                        )
                        self.score_case(controlled, save_example=record in PILOTS)
                self.completed.append(dict(domain="osf", record=record, trial=trial, block=block))
            except Deadline:
                raise
            except Exception as error:
                self.exclude(
                    error, domain="osf", record=record, trial=trial, block=block, stage="trial"
                )
            if group_index == len(self.groups) - 1 or key[0] != self.groups[group_index + 1][0][0]:
                self.event(
                    "osf_record_complete",
                    record=record,
                    trial=trial,
                    rows=len(self.rows),
                    exclusions=len(self.exclusions),
                )
                self.save()
                self.raw_record = None

    def klados_test(self):
        selected = sorted(
            (
                r
                for r in self.index
                if r["domain"] == "klados" and r["kind"] == "paired" and r["split"] == "test"
            ),
            key=lambda r: (str(r["record"]), int(r["start"])),
        )
        if len(selected) != 24 or len({r["record"] for r in selected}) != 8:
            self.exclude(
                "Frozen Klados test coverage differs from24 windows/8records",
                domain="klados",
                stage="selection",
                selected_windows=len(selected),
            )
            return
        self.provenance["klados_test_exposure_warning"] = (
            "Historical project exposure is not guaranteed absent; frozen evaluation is not asserted untouched"
        )
        prefixes, fits = {}, {}
        if self.spec.get("klados_prefix_path"):
            try:
                path = Path(self.spec["klados_prefix_path"])
                if digest(path) != self.spec["expected_klados_prefix_sha256"]:
                    raise ValueError("Pinned Klados original calibration prefix SHA differs")
                with np.load(path, allow_pickle=False) as data:
                    prefixes = {
                        str(record): data[str(record) + "_raw"].copy()
                        for record in {r["record"] for r in selected}
                    }
                for prefix in prefixes.values():
                    if prefix.shape != (19, 2000) or not np.isfinite(prefix).all():
                        raise ValueError("Klados original prefix requires finite19x2000")
                self.provenance["klados_prefix_sha256"] = self.spec["expected_klados_prefix_sha256"]
            except Deadline:
                raise
            except Exception as error:
                prefixes = {}
                self.exclude(error, domain="klados", stage="asr_prefix_integrity")
        if not prefixes:
            self.exclude(
                "ASR unavailable: prepared test contexts do not contain the true preceding contaminated10s prefix; no replacement invented",
                domain="klados",
                stage="asr_coverage",
            )
        for row in selected:
            self.budget.guard()
            try:
                path = (self.root / row["path"]).resolve()
                if not path.is_relative_to(self.root) or digest(path) != row["sha256"]:
                    raise ValueError("Frozen test array path/SHA mismatch")
                with np.load(path, allow_pickle=False) as z:
                    arrays = {
                        key: z[key].copy() for key in ("x", "target", "eyes", "mask", "eog_mask")
                    }
                for key, shape in (
                    ("x", (19, 1536)),
                    ("target", (19, 1536)),
                    ("eyes", (2, 1536)),
                    ("mask", (19,)),
                    ("eog_mask", (2,)),
                ):
                    if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                        raise ValueError("Invalid frozen test array: " + key)
                mask, em = arrays["mask"].astype(bool), arrays["eog_mask"].astype(bool)
                arrays["x"][~mask] = 0
                case = dict(
                    x=arrays["x"],
                    eyes=arrays["eyes"],
                    mask=mask,
                    eog_mask=em,
                    reference=arrays["target"],
                    domain="klados",
                    record=str(row["record"]),
                    participant=str(row["record"]),
                    trial=int(row["start"]),
                    condition=None,
                    kind="paired",
                    allow_asr=False,
                    parts=dict(context=arrays["x"], score=arrays["x"][:, -1024:]),
                )
                record = str(row["record"])
                if record in prefixes and self.asr is not None:
                    if record not in fits:
                        fits[record] = None
                        try:
                            if int(row["start"]) != 2000 or not np.array_equal(
                                arrays["x"][:, :512], prefixes[record][:, 1488:2000]
                            ):
                                raise ValueError(
                                    "Klados first-context/original-prefix512-sample parity failed"
                                )
                            fits[record] = self.asr.fit(
                                prefixes[record], [i for i in NF if mask[i]], 1.0
                            )
                        except Deadline:
                            raise
                        except Exception as error:
                            self.exclude(
                                error,
                                domain="klados",
                                record=record,
                                stage="asr_parity_or_calibration",
                            )
                    if fits[record] is not None:
                        case.update(allow_asr=True, fitted_asr=fits[record])
                        case["parts"].update(
                            prefix=prefixes[record],
                            calibration_interval=[0, 2000],
                            score_interval=[int(row["start"]), int(row["start"]) + 1024],
                        )
                self.score_case(case, save_example=row is selected[0])
                self.completed.append(
                    dict(domain="klados", record=str(row["record"]), start=int(row["start"]))
                )
            except Deadline:
                raise
            except Exception as error:
                self.exclude(
                    error,
                    domain="klados",
                    record=row["record"],
                    start=row["start"],
                    stage="paired_test",
                )
        self.event("klados_frozen_test_complete", selected_windows=len(selected))
        self.save()

    def lemon(self):
        for row in self.lemon_rows:
            self.budget.guard()
            record = row["participant"]
            try:
                item = lemon_microvolts(
                    preparation.lemon_record(record, self.output / "lemon_source", row["sha256"])
                )
                self.budget.guard()
                calibration = item["calibration"]
                fitted = None
                if self.asr is not None:
                    try:
                        fitted = self.asr.fit(
                            calibration, [i for i in NF if item["windows"][0]["mask"][i]], 1.0
                        )
                    except Deadline:
                        raise
                    except Exception as error:
                        self.exclude(error, domain="lemon", record=record, stage="asr_calibration")
                self.provenance.setdefault("lemon_acquisition", []).append(
                    dict(
                        record=record,
                        metadata=item["metadata"],
                        complete_context_windows=len(item["windows"]),
                        actual_scored_seconds=len(item["windows"]) * 1024 / 200,
                        coverage_note="120s prefix acquired;30s independent calibration;90s source score interval; only complete1536 contexts with1024 tails scored",
                    )
                )
                for i, window in enumerate(item["windows"]):
                    self.budget.guard()
                    case = dict(
                        **{k: window[k] for k in ("x", "eyes", "mask", "eog_mask")},
                        domain="lemon",
                        record=record,
                        participant=record,
                        trial=i,
                        condition=None,
                        preservation_eligible=window["preservation_eligible"],
                        kind="native" if window["preservation_eligible"] else "native_observation",
                        parts=dict(
                            prefix=calibration,
                            context=window["x"],
                            score=window["x"][:, -1024:],
                            calibration_interval=[0, 6000],
                            score_interval=[
                                6000 + window["start"] + 512,
                                6000 + window["start"] + 1536,
                            ],
                        ),
                    )
                    if fitted is not None:
                        case["fitted_asr"] = fitted
                    elif self.asr is not None:
                        # Never retry calibration silently after an audit failure.
                        case["fitted_asr"] = (None, {})
                    self.score_case(
                        case,
                        do_probe=i == 0,
                        save_example=i == 0 and record == self.lemon_rows[0]["participant"],
                    )
                self.completed.append(dict(domain="lemon", record=record))
            except Deadline:
                raise
            except Exception as error:
                self.exclude(error, domain="lemon", record=record, stage="participant")
            self.event(
                "lemon_participant_complete",
                record=record,
                rows=len(self.rows),
                exclusions=len(self.exclusions),
            )
            self.save()

    def save(self):
        summary = pooled(self.rows)
        _json(self.output / "metrics.json", self.rows)
        _json(self.output / "summary.json", summary)
        _json(
            self.output / "record_summary.json",
            pooled(self.rows, ("domain", "kind", "record", "method")),
        )
        _json(self.output / "exclusions.json", self.exclusions)
        _json(self.output / "probes.json", self.probes)
        _json(self.output / "calibrations.json", self.calibrations)
        _json(self.output / "provenance.json", self.provenance)
        if summary:
            with (self.output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
        result = dict(
            status=self.status,
            failure=self.failure,
            qualified=False,
            full_coverage_qualification=False,
            completed=self.completed,
            scored_rows=len(self.rows),
            exclusions=len(self.exclusions),
            elapsed_seconds=time.monotonic() - self.budget.started,
            partial=self.status != "complete",
            off_ocular_certification=False,
            limitation="Native modification is not percent neural loss; controlled recovery truth is a native recipient; generic probes do not certify off-ocular preservation",
        )
        _json(self.output / "completion.json", result)
        return result


def re_safe(text):
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in text
    )


def run(prepared_root, training_root, output, teacher_checkpoint, lemon_manifest, spec):
    """Execute a frozen CPU protocol; write terminal partial/failure artifacts too.

    Required spec keys: checkpoints[{candidate,seed,path,sha256}], teacher_sha256,
    expected_index_sha256, expected_lemon_manifest_sha256, wall_seconds.
    The launcher must bundle tools/asr_python_library_pilot.py on PYTHONPATH.
    Optional raw_osf_root requires expected_osf_source_hashes for every selected
    record; the caller first verifies/extracts the original source bundle.
    No train-only ocular subspace is implicitly fitted or loaded by this module.
    """
    budget = Budget(float(spec["wall_seconds"]))
    validator = ExternalValidation(
        prepared_root, training_root, output, teacher_checkpoint, lemon_manifest, spec, budget
    )
    _json(validator.output / "run_spec.json", spec)
    torch.set_num_threads(int(spec.get("cpu_threads", 2)))
    try:
        with budget:
            validator.setup()
            validator.klados_test()
            validator.osf()
            validator.lemon()
            budget.guard()
            validator.status = "complete_with_exclusions" if validator.exclusions else "complete"
    except Deadline as error:
        validator.status, validator.failure = "partial_wall_budget", str(error)
    except Exception as error:
        validator.status, validator.failure = "failed", f"{type(error).__name__}: {error}"
    result = validator.save()
    validator.event("terminal", **result)
    manifest = [
        dict(
            path=str(path.relative_to(validator.output)).replace("\\", "/"),
            sha256=digest(path),
            bytes=path.stat().st_size,
        )
        for path in sorted(validator.output.rglob("*"))
        if path.is_file()
        and path.name != "artifact_manifest.json"
        and not {"mode_cache", "lemon_source"}.intersection(
            path.relative_to(validator.output).parts
        )
    ]
    _json(
        validator.output / "artifact_manifest.json",
        dict(
            complete=validator.status in ("complete", "complete_with_exclusions"),
            excluded_bulk_directories=["mode_cache", "lemon_source"],
            source_provenance="Acquired LEMON byte hashes retained in provenance.json; cache is disposable",
            files=manifest,
        ),
    )
    return result
