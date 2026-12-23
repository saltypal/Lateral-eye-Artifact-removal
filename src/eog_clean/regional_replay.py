"""Precomputed regional research replay; no training or model inference.

Run: python -m eog_clean.regional_replay --root RESULTS --port 8765
References and measured EOG are evaluator/display inputs only. The assisted
Super Frontal reference used measured EOG offline; EEG-only student predictions
were already produced before this server reads them.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

CHANNELS = (
    "FP1",
    "FP2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
)
FS, PACKET_SAMPLES, WINDOW = 200, 20, 1024
TRIAL_LABELS = {1: "rest", 2: "horizontal eye movement", 3: "vertical eye movement", 4: "blink"}
SAMPLE_LABELS = {
    0: "none",
    1: "rightwards eye movement",
    2: "leftwards eye movement",
    3: "upwards eye movement",
    4: "downwards eye movement",
    5: "blink",
    6: "resting activity",
}
METHOD_LABELS = {
    "superfrontal_only": "Super Frontal (measured EOG) + non-frontal unchanged",
    "asrpy_30_s0p5": "Super Frontal (measured EOG) + ASR cutoff 30 / strength 0.5",
    "asrpy_7p5_s0p25": "Super Frontal (measured EOG) + ASR cutoff 7.5 / strength 0.25",
    "estimated_eog_seed42": "EEG-only estimated-EOG CNN–BiGRU + non-frontal unchanged",
    "direct_seed42": "EEG-only direct-frontal CNN–BiGRU + non-frontal unchanged",
}


def method_description(method):
    if "__" in method:
        frontal, nonfrontal = method.split("__", 1)
        frontal_label = METHOD_LABELS.get(frontal, frontal).split(" + non-frontal unchanged")[0]
        if frontal == "superfrontal_measured_eog":
            frontal_label = "Super Frontal (measured EOG)"
        bypass = nonfrontal == "nf_bypass"
        suffix = (
            "non-frontal unchanged"
            if bypass
            else "ASR cutoff 30 / strength 0.5" if nonfrontal == "asr30_strength0p5" else nonfrontal
        )
        return frontal_label + " + " + suffix, bypass
    return METHOD_LABELS.get(method, method), method == "superfrontal_only" or method.startswith(
        ("direct_seed", "estimated_eog_seed")
    )


DISCLOSURE = (
    "Experimental precomputed research replay; no preservation certification. "
    "19 labels assume Klados paper row order; physical units assumed µV from artifacts. "
    "Super Frontal/ASR references used measured EOG offline. For EEG-only student "
    "predictions measured EOG and clean references are evaluator-only. "
    "Native OSF has no paired-clean EEG, so reconstruction SNR is unavailable; "
    "channels absent from an OSF recording are marked unavailable, not zero EEG. "
    "Legacy files without reference_kind are assumed paired Klados artifacts. "
    "Independent BiGRU blocks are replayed in record/start order, not causal inference."
)


def _snr(reference, prediction):
    signal = float(np.square(reference).sum())
    error = float(np.square(prediction - reference).sum())
    if signal <= 0:
        return None
    return "infinity" if error == 0 else float(10 * np.log10(signal / error))


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return None if denominator == 0 else float(np.clip(a @ b / denominator, -1, 1))


class RollingEvaluator:
    """Evaluate only observations received since the latest connection reset."""

    def __init__(self, window=WINDOW):
        self.window = window
        self.reset()

    def reset(self):
        self.buffers = {
            key: np.empty((channels, 0), dtype=float)
            for key, channels in (("raw", 19), ("cleaned", 19), ("reference", 19), ("eog", 2))
        }

    def update(self, raw, cleaned, reference=None, eog=None, mask=None):
        raw, cleaned = np.asarray(raw, float), np.asarray(cleaned, float)
        if raw.ndim != 2 or raw.shape[0] != 19 or cleaned.shape != raw.shape:
            raise ValueError("Evaluator requires aligned 19,T raw and cleaned arrays")
        length = raw.shape[-1]
        if mask is not None and np.shape(mask) == (19,):
            mask = np.asarray(mask)[:, None]
        available = np.ones(raw.shape, bool) if mask is None else np.broadcast_to(mask, raw.shape)
        values = dict(
            raw=np.where(available, raw, np.nan),
            cleaned=np.where(available, cleaned, np.nan),
            reference=(
                np.full(raw.shape, np.nan)
                if reference is None
                else np.where(available, np.asarray(reference, float), np.nan)
            ),
            eog=np.full((2, length), np.nan) if eog is None else np.asarray(eog, float),
        )
        if values["reference"].shape != raw.shape or values["eog"].shape != (2, length):
            raise ValueError("Evaluator reference/EOG shape differs")
        for key, value in values.items():
            self.buffers[key] = np.concatenate((self.buffers[key], value), -1)[:, -self.window :]

    def metrics(self):
        b = self.buffers
        count = b["raw"].shape[-1]
        ready = count == self.window
        rows, pooled = [], []
        for channel in range(19):
            row = dict(
                before_snr_db=None,
                after_snr_db=None,
                before_eog_corr=[None, None],
                after_eog_corr=[None, None],
                before_eog_abs=[None, None],
                after_eog_abs=[None, None],
            )
            valid = ready and all(np.isfinite(b[key][channel]).all() for key in ("raw", "cleaned"))
            if valid:
                x, y, s = (b[key][channel] for key in ("raw", "cleaned", "reference"))
                if np.isfinite(s).all():
                    row["before_snr_db"], row["after_snr_db"] = _snr(s, x), _snr(s, y)
                    pooled.append(channel)
                for axis in range(2):
                    if np.isfinite(b["eog"][axis]).all():
                        for phase, signal in (("before", x), ("after", y)):
                            value = _corr(signal, b["eog"][axis])
                            row[phase + "_eog_corr"][axis] = value
                            row[phase + "_eog_abs"][axis] = None if value is None else abs(value)
            rows.append(row)
        return dict(
            rolling_ready=ready,
            rolling_samples=count,
            channels=rows,
            pooled_before_snr_db=_snr(b["reference"][pooled], b["raw"][pooled]) if pooled else None,
            pooled_after_snr_db=(
                _snr(b["reference"][pooled], b["cleaned"][pooled]) if pooled else None
            ),
        )


@dataclass(frozen=True)
class ReplayRecord:
    method: str
    record: str
    raw: np.ndarray
    cleaned: np.ndarray
    reference: np.ndarray | None
    eog: np.ndarray | None
    mask: np.ndarray
    source: str
    integrity: str
    segments: tuple = ()
    dataset: str = "klados"
    participant: str = ""
    trial: int | None = None
    condition: int | None = None
    source_sample_start: int = 0
    annotations: tuple = ()

    def metadata(self):
        return dict(
            dataset=self.dataset,
            participant=self.participant or self.record,
            trial=self.trial,
            condition=self.condition,
            condition_name=TRIAL_LABELS.get(self.condition),
            source_sample_start=self.source_sample_start,
            annotations=self.annotations,
            available_channels=self.mask.all(-1).tolist(),
            reference_available=self.reference is not None,
            eog_available=self.eog is not None,
        )

    @property
    def samples(self):
        return self.raw.shape[-1]

    @property
    def scales(self):
        arrays = [self.raw, self.cleaned]
        if self.reference is not None:
            arrays.append(self.reference)
        values = np.stack([np.where(self.mask, np.abs(a), 0) for a in arrays])
        return np.maximum(values.max(axis=(0, 2)), 1e-12).tolist()


def _verify(path):
    for parent in path.parents:
        manifest = parent / "artifact_manifest.json"
        if manifest.is_file():
            files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
            relative = path.relative_to(parent).as_posix()
            entry = next(
                (row for row in files if row.get("path", "").replace("\\", "/") == relative), None
            )
            if entry is None or not entry.get("sha256"):
                raise ValueError("Waveform is absent from available artifact manifest")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError("Waveform SHA256 mismatch")
            return "sha256_verified"
    return "no_manifest"


def _array(data, key, channels, length=None):
    value = np.asarray(data[key], dtype=float)
    if value.ndim != 2 or value.shape[0] != channels or value.shape[1] == 0:
        raise ValueError(f"{key} requires nonempty {channels},T waveform")
    if length is not None and value.shape[-1] != length:
        raise ValueError(f"{key} length differs from raw EEG")
    return value


def _load_records(path, root):
    integrity = _verify(path)
    with np.load(path, allow_pickle=False) as data:
        if (
            "sample_rate" not in data
            or np.asarray(data["sample_rate"]).shape != ()
            or float(data["sample_rate"]) != FS
        ):
            raise ValueError("Waveform requires scalar sample_rate=200")
        student = path.name.endswith("_waveforms.npz")
        raw_key, out_key, ref_key, eye_key = (
            ("x", "cleaned", "target", "eyes") if student else ("raw", "output", "clean", "eog")
        )
        raw = _array(data, raw_key, 19)
        length = raw.shape[-1]
        dataset = str(data["domain"].item()) if "domain" in data else "klados"
        if dataset not in ("klados", "osf", "lemon"):
            raise ValueError("Unknown replay dataset")
        participant = str(data["participant"].item()) if "participant" in data else ""
        trial = int(data["trial_index"].item()) if "trial_index" in data else None
        condition = int(data["trial_condition"].item()) if "trial_condition" in data else None
        if condition is not None and condition not in TRIAL_LABELS:
            raise ValueError("Unknown OSF trial condition")
        source_start = (
            int(data["source_sample_start"].item()) if "source_sample_start" in data else 0
        )
        if source_start < 0:
            raise ValueError("Negative source sample offset")
        classes = None
        if "artifact_classes" in data:
            classes = np.asarray(data["artifact_classes"])
            if classes.shape != (length,) or not np.isin(classes, list(SAMPLE_LABELS)).all():
                raise ValueError(
                    "Sample annotations must be aligned, unchanged categorical OSF codes"
                )
        cleaned = _array(data, out_key, 19, length)
        # Native/proxy arrays never establish paired-clean reconstruction SNR.
        kind = str(data["reference_kind"].item()) if "reference_kind" in data else "paired"
        reference = (
            _array(data, ref_key, 19, length)
            if ref_key in data and kind in ("paired", "controlled", "controlled_challenge")
            else None
        )
        eog = _array(data, eye_key, 2, length) if eye_key in data else None
        if eog is not None and "eog_mask" in data:
            eog_mask = np.asarray(data["eog_mask"])
            if eog_mask.shape != (2,) or not np.isin(eog_mask, [0, 1]).all():
                raise ValueError("eog_mask must contain two boolean or 0/1 axis values")
            eog = np.where(eog_mask.astype(bool)[:, None], eog, np.nan)
        # Explicit predicted/proxy ocular provenance cannot establish measured
        # HEOG/VEOG correlations. Legacy eog/eyes keys retain measured semantics.
        eog_kind_key = next((key for key in ("eog_kind", "eyes_kind") if key in data), None)
        if eog_kind_key is not None and str(data[eog_kind_key].item()) not in (
            "measured",
            "recorded",
        ):
            eog = None
        mask_key = next((key for key in ("channel_mask", "mask") if key in data), None)
        mask = np.ones(raw.shape, bool) if mask_key is None else np.asarray(data[mask_key])
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Availability mask requires boolean or 0/1 values")
        if mask.shape == (19,):
            mask = np.broadcast_to(mask[:, None], raw.shape)
        if student and mask.ndim == 2 and mask.shape == (length // WINDOW, 19):
            mask = np.repeat(mask.T, WINDOW, axis=1)
        if mask.shape != raw.shape:
            raise ValueError("Availability mask requires 19, 19,T, or Nwindows,19")
        mask = mask.astype(bool)
        for value in (raw, cleaned, reference):
            if value is not None and not np.isfinite(value[mask]).all():
                raise ValueError("Available EEG/reference samples must be finite")
        # Missing evaluator-only EOG axes can be NaN and yield N/A correlation.
        if eog is not None and np.isinf(eog).any():
            raise ValueError("EOG cannot contain infinity")
        if student:
            if "record_keys" not in data or length % WINDOW:
                raise ValueError(
                    "Student waveform requires record_keys and complete 1024-sample blocks"
                )
            keys = np.asarray(data["record_keys"])
            if keys.shape != (length // WINDOW, 2):
                raise ValueError("record_keys must have shape Nwindows,2")
            method = path.name[: -len("_waveforms.npz")]
            groups = {}
            for index, (record, start) in enumerate(keys):
                numeric_start = int(start)
                if numeric_start < 0 or str(numeric_start) != str(start):
                    raise ValueError("record_keys starts must be nonnegative integer samples")
                groups.setdefault(str(record), []).append((numeric_start, index))
        else:
            match = re.fullmatch(r"(.+)-record-(.+)\.npz", path.name)
            if not match:
                raise ValueError("Reference waveform name requires METHOD-record-ID.npz")
            method = match[1]
            groups = {match[2]: [(0, 0)]}
        records = []
        for record, entries in groups.items():
            entries.sort()
            if len({start for start, _ in entries}) != len(entries):
                raise ValueError("Duplicate record/start blocks")
            indices = (
                np.concatenate([np.arange(i * WINDOW, (i + 1) * WINDOW) for _, i in entries])
                if student
                else np.arange(length)
            )
            values = [
                None if value is None else value[:, indices].copy()
                for value in (raw, cleaned, reference, eog, mask)
            ]
            for value in values:
                if value is not None:
                    value.flags.writeable = False
            annotations = []
            if classes is not None:
                aligned = classes[indices].astype(int)
                bounds = np.r_[0, np.flatnonzero(np.diff(aligned)) + 1, len(aligned)]
                annotations = [
                    dict(
                        start=int(a),
                        stop=int(b),
                        code=int(aligned[a]),
                        label=SAMPLE_LABELS[int(aligned[a])],
                    )
                    for a, b in zip(bounds[:-1], bounds[1:])
                ]
            records.append(
                ReplayRecord(
                    method,
                    record,
                    *values,
                    str(path.relative_to(root)),
                    integrity,
                    (
                        tuple(
                            dict(start=start, replay_sample=i * WINDOW)
                            for i, (start, _) in enumerate(entries)
                        )
                        if student
                        else ()
                    ),
                    dataset,
                    participant,
                    trial,
                    condition,
                    source_start,
                    tuple(annotations),
                )
            )
        return records


class ReplayCatalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.records, self.warnings = {}, []
        if not self.root.is_dir():
            raise ValueError("Replay root must be a directory")
        paths = sorted(
            path
            for path in self.root.rglob("*.npz")
            if path.name.endswith("_waveforms.npz") or path.parent.name == "waveforms"
        )
        for path in paths:
            try:
                loaded = _load_records(path, self.root)
                if any((record.method, record.record) in self.records for record in loaded):
                    raise ValueError("Duplicate method/record; select a narrower root")
                self.records.update(((record.method, record.record), record) for record in loaded)
            except (
                ValueError,
                KeyError,
                OSError,
                TypeError,
                EOFError,
                zipfile.BadZipFile,
            ) as error:
                self.warnings.append(
                    dict(source=str(path.relative_to(self.root)), error=str(error))
                )

    @property
    def default_method(self):
        methods = sorted({method for method, _ in self.records})
        return "superfrontal_only" if "superfrontal_only" in methods else next(iter(methods), None)

    def metadata(self):
        methods = []
        for method in sorted({method for method, _ in self.records}):
            records = [r for (m, _), r in self.records.items() if m == method]
            label, bypass = method_description(method)
            methods.append(
                dict(
                    id=method,
                    label=label,
                    research_only=True,
                    nonfrontal_bypass=bypass,
                    records=[
                        dict(
                            id=r.record,
                            samples=r.samples,
                            seconds=r.samples / FS,
                            **r.metadata(),
                            source=r.source,
                            integrity=r.integrity,
                            segments=r.segments,
                        )
                        for r in records
                    ],
                )
            )
        return dict(
            methods=methods,
            default_method=self.default_method,
            channels=CHANNELS,
            datasets=sorted({r.dataset for r in self.records.values()}),
            trial_labels=TRIAL_LABELS,
            sample_labels=SAMPLE_LABELS,
            sample_rate=FS,
            packet_samples=PACKET_SAMPLES,
            rolling_samples=WINDOW,
            disclosure=DISCLOSURE,
            warnings=self.warnings,
        )


def _json_wave(value, mask=None):
    if value is None:
        return None
    valid = np.isfinite(value)
    if mask is not None:
        valid &= mask
    return [
        [float(v) if ok else None for v, ok in zip(row, good)] for row, good in zip(value, valid)
    ]


class ReplaySession:
    """Per-WebSocket cursor/evaluator; catalog waveforms remain read-only."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.method = catalog.default_method
        self.record = next((r for m, r in catalog.records if m == self.method), None)
        self.cursor, self.playing = 0, False
        self.evaluator = RollingEvaluator()

    @property
    def selected(self):
        return self.catalog.records.get((self.method, self.record))

    def state(self):
        record = self.selected
        return dict(
            type="state",
            method=self.method,
            record=self.record,
            cursor=self.cursor,
            playing=self.playing,
            total_samples=record.samples if record else 0,
            sample_rate=FS,
            scales=record.scales if record else [1.0] * 19,
            selection=record.metadata() if record else None,
            metrics=self.evaluator.metrics(),
        )

    def command(self, value):
        action = value.get("action")
        if action == "play":
            if self.selected is None:
                raise ValueError("No verified waveform selected")
            self.playing = self.cursor < self.selected.samples
        elif action == "pause":
            self.playing = False
        elif action in ("restart", "seek", "select_method", "select_record"):
            method, record = self.method, self.record
            if action == "select_method":
                method = value.get("method")
                candidates = [r for m, r in self.catalog.records if m == method]
                if not candidates:
                    raise ValueError("Unknown method")
                record = record if record in candidates else candidates[0]
            if action == "select_record":
                method = value.get("method", method)
                record = value.get("record")
            selected = self.catalog.records.get((method, record))
            if selected is None:
                raise ValueError("Unknown record for selected method")
            sample = value.get("sample", 0) if action == "seek" else 0
            if (
                isinstance(sample, bool)
                or not isinstance(sample, int)
                or not 0 <= sample <= selected.samples
            ):
                raise ValueError("seek sample must be an integer in record bounds")
            self.method, self.record, self.cursor = method, record, sample
            self.playing = False
            self.evaluator.reset()
        else:
            raise ValueError("Unknown replay action")
        return self.state()

    def packet(self):
        record = self.selected
        if record is None or self.cursor >= record.samples:
            self.playing = False
            return self.state()
        start, stop = self.cursor, min(self.cursor + PACKET_SAMPLES, record.samples)
        x, y, s, e, mask = [
            None if value is None else value[:, start:stop]
            for value in (record.raw, record.cleaned, record.reference, record.eog, record.mask)
        ]
        self.evaluator.update(x, y, s, e, mask)
        self.cursor = stop
        if stop == record.samples:
            self.playing = False
        return dict(
            type="packet",
            method=self.method,
            record=self.record,
            start=start,
            stop=stop,
            total_samples=record.samples,
            playing=self.playing,
            raw=_json_wave(x, mask),
            cleaned=_json_wave(y, mask),
            reference=_json_wave(s, mask),
            channel_available=mask.all(-1).tolist(),
            metrics=self.evaluator.metrics(),
        )


def _html():
    rows = "".join(
        f'<div class="trace-row" data-channel="{i}"><div class="channel">{name}<span class="availability" id="availability-{i}"></span></div>'
        f'<section><canvas id="raw-{i}" aria-label="Raw {name}"></canvas><div id="before-{i}" class="metric">Warming up</div></section>'
        f'<section><canvas id="cleaned-{i}" aria-label="Cleaned {name}"></canvas><div id="after-{i}" class="metric">Warming up</div></section></div>'
        for i, name in enumerate(CHANNELS)
    )
    return _HTML.replace("__ROWS__", rows).replace("__DISCLOSURE__", DISCLOSURE)


def create_app(root):
    catalog = ReplayCatalog(root)
    app = FastAPI(title="Regional precomputed research replay")
    app.state.catalog = catalog

    @app.get("/api/catalog")
    def metadata():
        return catalog.metadata()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _html()

    @app.websocket("/ws")
    async def websocket(socket: WebSocket):
        await socket.accept()
        session = ReplaySession(catalog)
        await socket.send_json(session.state())
        try:
            while True:
                try:
                    value = await asyncio.wait_for(
                        socket.receive_json(), timeout=0.1 if session.playing else None
                    )
                    if not isinstance(value, dict):
                        raise ValueError("Command must be a JSON object")
                    await socket.send_json(session.command(value))
                except asyncio.TimeoutError:
                    await socket.send_json(session.packet())
                except (ValueError, TypeError) as error:
                    await socket.send_json(dict(type="error", message=str(error)))
        except WebSocketDisconnect:
            pass

    return app


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Regional EEG research replay</title><style>
:root{color-scheme:dark;font:14px system-ui;background:#0b1220;color:#dce8f6}*{box-sizing:border-box}
body{margin:0}header{padding:22px 28px;background:#111e31;border-bottom:1px solid #31425b}h1{font-size:23px;margin:0 0 9px}
.tag{color:#ffc974;font-size:12px;letter-spacing:.09em}p{line-height:1.5;color:#aebed3;max-width:1150px;margin:8px 0}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:18px 28px;background:#0f1a2b}
label{display:flex;align-items:center;gap:7px}select,button{background:#1b2b42;color:#e5efff;border:1px solid #456080;border-radius:6px;padding:8px}
button{cursor:pointer}button:hover{background:#2d4664}#seek{flex:1;min-width:140px}#status,#pooled{padding:9px 28px;color:#9dc9ee}
#warning{padding:0 28px;color:#ffc974}.table{padding:0 24px 24px}.column-head,.trace-row{display:grid;grid-template-columns:52px minmax(0,1fr) minmax(0,1fr);gap:12px}
.column-head{position:sticky;top:0;z-index:1;background:#0b1220;padding:15px 0;color:#bfe0fd;font-weight:650}
.trace-row{border-top:1px solid #25364c;padding:8px 0}.channel{align-self:center;font-weight:650;color:#d2e9ff}.availability{display:block;color:#ffca74;font-size:9px;font-weight:500}.trace-row.unavailable section{background:#0d1522;border:1px dashed #45556b;opacity:.62}
section{min-width:0;background:#111d2e;border-radius:5px;padding:4px 8px}canvas{width:100%;height:72px;display:block}.metric{font-size:11px;color:#acc2d9;min-height:16px;font-variant-numeric:tabular-nums}
.legend{padding:0 28px 12px;color:#aebed3;font-size:12px}@media(max-width:680px){header,.controls{padding:14px}.table{padding:0 8px 18px}.column-head,.trace-row{grid-template-columns:32px minmax(0,1fr) minmax(0,1fr);gap:5px}canvas{height:64px}.metric{font-size:9px}section{padding:3px}.channel{font-size:11px}h1{font-size:20px}}
</style></head><body><header><div class="tag">EXPERIMENTAL · PRECOMPUTED</div><h1>Regional EEG research replay</h1><p>__DISCLOSURE__</p></header>
<div class="controls"><label>Dataset <select id="dataset" aria-label="Dataset"></select></label><label>Method <select id="method" aria-label="Method"></select></label><label>Participant <select id="participant" aria-label="Participant"></select></label><label>Trial or record <select id="record" aria-label="Record"></select></label>
<button id="play">Play</button><button id="restart">Restart</button><span>1× · 200 Hz</span><label><input type="checkbox" id="reference">Clean reference</label>
<input id="seek" aria-label="Seek sample" type="range" min="0" max="0" value="0" step="20"><span id="time">0.00 s</span></div>
<div id="status">Loading saved waveform catalogue…</div><div id="warning"></div><div class="legend" id="scope-note"></div><div id="pooled">Rolling SNR: N/A · requires 1024 observed samples after every reset</div>
<div class="legend" id="annotation">Source annotations unavailable.</div><div class="legend"><canvas id="label-timeline" aria-label="Recorded OSF sample label timeline" style="height:32px"></canvas><span>Recorded sample classes: none · right · left · up · down · blink · rest. Trial condition is separate from sample annotations.</span></div>
<div class="legend">Raw: blue · cleaned: mint · optional clean reference: amber · paired plots share each channel's scale (µV assumed). SNR uses saved clean truth; ocular values are |correlation|, not suppression/preservation certification.</div>
<main class="table"><div class="column-head"><span>EEG</span><span>Before · raw EEG</span><span>After · saved method output</span></div>__ROWS__</main>
<script>
const $=id=>document.getElementById(id);let catalog,ws,current={},buffers,scales=Array(19).fill(1);
function clear(){buffers={raw:Array.from({length:19},()=>[]),cleaned:Array.from({length:19},()=>[]),reference:Array.from({length:19},()=>[])};draw();for(let i=0;i<19;i++){ $('before-'+i).textContent='Warming up · SNR N/A · |HEOG| N/A · |VEOG| N/A';$('after-'+i).textContent=$('before-'+i).textContent}}
const fmt=v=>v===null||v===undefined?'N/A':v==='infinity'?'∞':Number(v).toFixed(2);
function labels(){let s=current.selection,c=$('label-timeline'),d=window.devicePixelRatio||1,w=c.clientWidth,h=32;c.width=w*d;c.height=h*d;let ctx=c.getContext('2d');ctx.scale(d,d);ctx.clearRect(0,0,w,h);if(!s){$('annotation').textContent='Source annotations unavailable.';return}let colors=['#24354c','#4fa3ee','#b36cdf','#e4b64b','#55cbb8','#ed6b70','#8ba77b'];for(const a of s.annotations||[]){ctx.fillStyle=colors[a.code];ctx.fillRect(a.start/current.total_samples*w,0,(a.stop-a.start)/current.total_samples*w,h)}let sample=Math.max(0,Math.min(current.cursor,current.total_samples-1)),active=(s.annotations||[]).find(a=>a.start<=sample&&sample<a.stop);ctx.fillStyle='#ffffff';ctx.fillRect(sample/current.total_samples*w,0,2,h);$('annotation').textContent=`${s.dataset.toUpperCase()} · participant ${s.participant} · trial ${s.trial??'N/A'} · trial condition: ${s.condition_name??'N/A'} · recorded sample class: ${active?active.label:'unavailable'} · source time ${((s.source_sample_start+current.cursor)/200).toFixed(2)} s. Labels are recorded annotations, not model predictions.`}
function scopeNote(){if(!catalog)return;let ds=$('dataset').value,methods=catalog.methods.filter(m=>m.records.some(r=>r.dataset===ds));if(ds==='osf'){$('scope-note').textContent='OSF pilot: p09 and p19 · 98 labelled trials · six saved paths (three frontal branches × ASR30 or non-frontal bypass). Two Klados ASRpy-only paths are not in this OSF export. FP1/FP2 are absent from these mapped OSF recordings. Native OSF has no paired-clean EEG, so its SNR is N/A; use labels and measured-EOG correlations as descriptive checks.'}else{$('scope-note').textContent=`Klados saved replay: ${methods.length} available methods. Paired-clean SNR is available for these saved records; this remains a precomputed replay, not live model inference.`}}
function metrics(m){if(!m)return;labels();let paired=current.selection?.reference_available===true,ds=current.selection?.dataset||$('dataset').value;let snr=paired?`before ${fmt(m.pooled_before_snr_db)} dB → after ${fmt(m.pooled_after_snr_db)} dB`:`N/A · ${ds.toUpperCase()} has no paired-clean EEG`;$('pooled').textContent=`Rolling pooled SNR: ${snr} · ${m.rolling_samples}/1024 samples`;
m.channels.forEach((c,i)=>{let missing=current.selection?.available_channels[i]===false;document.querySelector(`[data-channel="${i}"]`).classList.toggle('unavailable',missing);$('availability-'+i).textContent=missing?'UNAVAILABLE IN THIS RECORDING':'';for(const p of ['before','after'])$(p+'-'+i).textContent=missing?`Unavailable in ${ds.toUpperCase()} · no replacement channel`: `${paired?`SNR ${fmt(c[p+'_snr_db'])} dB`:'SNR N/A · no paired-clean EEG'} · |HEOG| ${fmt(c[p+'_eog_abs'][0])} · |VEOG| ${fmt(c[p+'_eog_abs'][1])}`})}
function draw(){if(!buffers)return;for(let i=0;i<19;i++)for(const key of ['raw','cleaned']){let c=$(key+'-'+i),d=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=Math.round(w*d);c.height=Math.round(h*d);let ctx=c.getContext('2d');ctx.scale(d,d);ctx.clearRect(0,0,w,h);ctx.strokeStyle='#25364a';ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();function line(a,color){ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();let on=false;a.forEach((v,j)=>{if(v===null){on=false;return}let x=j/1023*w,y=h/2-v/scales[i]*h*.43;if(on)ctx.lineTo(x,y);else ctx.moveTo(x,y);on=true});ctx.stroke()}line(buffers[key][i],key==='raw'?'#64b4ff':'#7ce0bc');if($('reference').checked)line(buffers.reference[i],'#ffd080');ctx.fillStyle='#7e99b7';ctx.font='9px system-ui';ctx.fillText('±'+scales[i].toPrecision(3)+' µV',4,10)}}
function records(method,record){let m=catalog.methods.find(m=>m.id===method),r=m?.records.find(r=>r.id===record),ds=r?.dataset||$('dataset').value||catalog.datasets[0];$('dataset').replaceChildren(...catalog.datasets.map(x=>new Option(x.toUpperCase(),x)));$('dataset').value=ds;let methods=catalog.methods.filter(m=>m.records.some(r=>r.dataset===ds));$('method').replaceChildren(...methods.map(m=>new Option(m.label,m.id)));$('method').value=method;let candidates=(m?.records||[]).filter(r=>r.dataset===ds),parts=[...new Set(candidates.map(r=>r.participant))];$('participant').replaceChildren(...parts.map(p=>new Option(p,p)));let part=r?.participant||parts[0];$('participant').value=part;$('record').replaceChildren(...candidates.filter(r=>r.participant===part).map(r=>new Option(r.trial===null?r.id:`Trial ${r.trial} · ${r.condition_name??'unlabelled'}`,r.id)));if(record)$('record').value=record;scopeNote()}
function choose(){let ds=$('dataset').value,methods=catalog.methods.filter(m=>m.records.some(r=>r.dataset===ds)),m=methods.find(m=>m.id===$('method').value)||methods[0];if(!m)return;let candidates=m.records.filter(r=>r.dataset===ds),part=$('participant').value,subset=candidates.filter(r=>r.participant===part);if(!subset.length)subset=candidates;let r=subset.find(r=>r.id===current.record)||subset[0];send('select_record',{method:m.id,record:r.id})}
function send(action,extra={}){if(ws?.readyState===1)ws.send(JSON.stringify({action,...extra}))}
function state(v){let changed=v.method!==current.method||v.record!==current.record;current=v;if(changed){$('method').value=v.method;records(v.method,v.record)}scales=v.scales;$('seek').max=v.total_samples;$('seek').value=v.cursor;$('time').textContent=(v.cursor/200).toFixed(2)+' s';$('play').textContent=v.playing?'Pause':'Play';$('status').textContent=`${v.method||'No method'} · record ${v.record??'N/A'} · ${v.playing?'Playing':'Paused'} · precomputed research replay`;$('reference').disabled=!v.selection?.reference_available;if($('reference').disabled)$('reference').checked=false;if(v.metrics.rolling_samples===0)clear();metrics(v.metrics)}
$('dataset').onchange=choose;$('participant').onchange=choose;$('method').onchange=choose;$('record').onchange=()=>send('select_record',{method:$('method').value,record:$('record').value});$('play').onclick=()=>send(current.playing?'pause':'play');$('restart').onclick=()=>send('restart');$('seek').onchange=()=>send('seek',{sample:Number($('seek').value)});$('reference').onchange=draw;window.addEventListener('resize',()=>{draw();labels()});
(async()=>{try{catalog=await(await fetch('/api/catalog')).json();$('method').replaceChildren(...catalog.methods.map(m=>new Option(m.label,m.id)));$('warning').textContent=catalog.warnings.length?`${catalog.warnings.length} waveform(s) excluded; see /api/catalog for integrity/format errors.`:'';clear();if(catalog.methods.length){let first=catalog.methods[0];records(first.id,first.records[0]?.id)}$('status').textContent='Connecting to replay controls…';ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws');ws.onmessage=e=>{let v=JSON.parse(e.data);if(v.type==='error'){$('status').textContent=v.message;return}if(v.type==='state'){state(v);return}current.playing=v.playing;current.cursor=v.stop;for(const key of ['raw','cleaned','reference'])for(let i=0;i<19;i++){let a=v[key]?.[i]||Array(v.stop-v.start).fill(null);buffers[key][i]=buffers[key][i].concat(a).slice(-1024)}$('seek').value=v.stop;$('time').textContent=(v.stop/200).toFixed(2)+' s';$('play').textContent=v.playing?'Pause':'Play';$('status').textContent=`${v.method} · record ${v.record} · ${v.playing?'Playing':'Ended'} · precomputed research replay`;metrics(v.metrics);draw()};ws.onclose=()=>{$('status').textContent='Replay controls disconnected. Restart the server, then reload this page.'};ws.onerror=()=>{$('status').textContent='Replay controls could not connect. Restart the server with WebSocket support installed.'}}catch(e){$('status').textContent='Replay unavailable: '+e.message}})();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_app(args.root), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
