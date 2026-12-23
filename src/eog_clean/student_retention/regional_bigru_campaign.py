"""Bounded, EEG-only regional BiGRU campaign. No test rows are opened."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .regional_bigru import RegionalBiGRU
from ..regional_teacher_v2.model import ModeTeacher
from ..regional_teacher_v2.frontal import DecompositionCache
from ..regional_teacher_v2.probes import probe_bank
from ..regional_teacher_v2.protocol import fit_ocular_subspace
from ..regional_teacher_v2.loss import lean_terms, LeanObjective
from ..regional_teacher_v2.metrics import (
    pooled_snr_db,
    preservation_metrics,
    probe_response_metrics,
    qualification_gates,
    correlation_summary,
)

F = [0, 1, 2, 3, 10, 11, 16]
BANDS = [(0.5, 4), (4, 8), (8, 12), (12, 30), (30, 40)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(root):
    """Validate selection before touching array paths, including disjoint records."""
    root = Path(root).resolve()
    index = json.loads((root / "dataset_index.json").read_text())["rows"]
    selected = [
        r
        for r in index
        if r["domain"] == "klados" and r["kind"] == "paired" and r["split"] in ("train", "val")
    ]
    result = {}
    for split, count, records in [("train", 111, 37), ("val", 24, 8)]:
        rows = [r for r in selected if r["split"] == split]
        if len(rows) != count or len({r["record"] for r in rows}) != records:
            raise ValueError("Klados split/count contract failed: " + split)
        result[split] = []
        for row in rows:
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or digest(path) != row["sha256"]:
                raise ValueError("Array path/hash contract failed")
            with np.load(path, allow_pickle=False) as z:
                a = {k: z[k].copy() for k in z.files}
            for key, shape in [
                ("x", (19, 1536)),
                ("target", (19, 1536)),
                ("eyes", (2, 1536)),
                ("mask", (19,)),
                ("eog_mask", (2,)),
            ]:
                if key not in a or a[key].shape != shape or not np.isfinite(a[key]).all():
                    raise ValueError("Invalid array: " + key)
            if not np.isin(a["mask"], [0, 1]).all() or not np.isin(a["eog_mask"], [0, 1]).all():
                raise ValueError("Invalid availability mask")
            if "teacher_target" in a and (
                a["teacher_target"].shape != (19, 1024)
                or not np.isfinite(a["teacher_target"]).all()
            ):
                raise ValueError("Invalid optional teacher waveform")
            result[split].append(dict(row=row, **a))
    if {r["row"]["record"] for r in result["train"]} & {r["row"]["record"] for r in result["val"]}:
        raise ValueError("Recording split overlap")
    return result


def probe(eeg, donor, band, amplitude, seed):
    """Band-limited training-donor probe; zero history, scored tail only."""
    rng = np.random.default_rng(seed)
    wave = np.roll(donor[:, -1024:], int(rng.integers(1024)), axis=-1).astype(np.float64)
    freq = np.fft.rfftfreq(1024, 1 / 200.0)
    low, high = BANDS[band]
    wave = np.fft.irfft(np.fft.rfft(wave) * ((freq >= low) & (freq < high)), n=1024)
    energy = np.sqrt(np.mean(wave**2, axis=-1, keepdims=True))
    desired = amplitude * np.sqrt(
        np.mean(eeg[:, -1024:].astype(float) ** 2, axis=-1, keepdims=True)
    )
    wave *= desired / np.maximum(energy, 1e-30)
    return np.pad(wave.astype(np.float32), ((0, 0), (512, 0)))


def eog_nmse(prediction, measured, eeg, axis_mask, channel_mask=None):
    """Physical-unit NMSE; floor is .01 of EEG energy, never EOG rescaling."""
    if channel_mask is None:
        energy = eeg.square().mean((1, 2), keepdim=True)
    else:
        available = channel_mask.to(device=eeg.device, dtype=torch.bool)[..., None]
        count = available.sum((1, 2), keepdim=True) * eeg.shape[-1]
        energy = eeg.masked_fill(~available, 0).square().sum(
            (1, 2), keepdim=True
        ) / count.clamp_min(1)
    scale = energy.clamp_min(1e-30).sqrt()
    prediction, measured = prediction / scale, measured / scale
    floor = 0.01 * (energy / scale.square()).reshape(-1, 1)
    denominator = torch.maximum(measured.square().mean(-1), floor).clamp_min(1e-30)
    values = (prediction - measured).square().mean(-1) / denominator
    valid = axis_mask.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1)


def masked_lean_terms(
    y,
    target,
    eyes,
    identity_output,
    probe_output,
    probe_baseline,
    probe_value,
    channel_mask,
    eog_mask=None,
):
    """Exclude unavailable electrodes from every waveform/energy/correlation term.

    Zeroing the full waveform makes _cc mark absent channels invalid, including
    its averaging denominator; probe branches use the identical first-n masks.
    """
    mask = channel_mask.to(device=y.device, dtype=torch.bool)[..., None]
    n = probe_output.shape[0]

    def available(value, selected=mask):
        return value.masked_fill(~selected, 0)

    if eog_mask is not None:
        eyes = eyes.masked_fill(~eog_mask.to(device=eyes.device, dtype=torch.bool)[..., None], 0)
    return lean_terms(
        available(y),
        available(target),
        eyes,
        available(identity_output),
        available(probe_output, mask[:n]),
        available(probe_baseline, mask[:n]),
        available(probe_value, mask[:n]),
    )


def masked_teacher_nmse(prediction, teacher, reference, channel_mask):
    """Teacher agreement uses only available electrodes, including its energy."""
    mask = channel_mask.to(device=prediction.device, dtype=torch.bool)[..., None]
    delta = (prediction - teacher).masked_fill(~mask, 0)
    reference = reference.masked_fill(~mask, 0)
    return delta.square().sum() / reference.square().sum().clamp_min(1e-30)


def validation_snr(result):
    """Finite dB only; zero is a valid measurement, missing/nonfinite loses."""
    value = result.get("whole", {}).get("pooled_snr_db")
    if (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and np.isfinite(value)
    ):
        return float(value)
    return float("-inf")


def progress_score(result):
    """Joint eligibility first; otherwise follow SNR rather than near-identity."""
    snr = validation_snr(result)
    eligible = bool(result.get("gates", {}).get("qualified", False) and snr >= 15.0)
    return eligible, snr


def final_score(result):
    """Only completed qualification can outrank the strongest diagnostic SNR."""
    return bool(result.get("qualified", False)), validation_snr(result)


def require_two_gpus():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("Campaign requires two actual CUDA GPUs; no optimizer was created")


def _json(path, value):
    def safe(v):
        if isinstance(v, dict):
            return {k: safe(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [safe(x) for x in v]
        if isinstance(v, np.generic):
            return safe(v.item())
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v

    Path(path).write_text(json.dumps(safe(value), indent=2), encoding="utf8")


class Deadline(RuntimeError):
    pass


class Campaign:
    def __init__(self, root, output, checkpoint, spec):
        self.started = time.monotonic()
        self.spec, self.output = dict(spec), Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.deadline = self.started + float(
            spec.get("wall_seconds", spec.get("global_seconds", 7200))
        )
        for actual_path, keys in [
            (checkpoint, ("expected_checkpoint_sha256", "checkpoint_sha256")),
            (__file__, ("expected_source_sha256", "source_sha256")),
            (Path(root) / "dataset_index.json", ("expected_index_sha256",)),
        ]:
            expected = next((spec[k] for k in keys if k in spec), None)
            if expected is None:
                raise ValueError("Required trusted digest missing: " + keys[0])
            if digest(actual_path) != expected:
                raise ValueError("Trusted digest mismatch: " + str(actual_path))
        self.rows = load_rows(root)
        self.basis = fit_ocular_subspace(
            [r["x"][F, -1024:] - r["target"][F, -1024:] for r in self.rows["train"]]
        )
        self.donors = [r["target"][F, -1024:] for r in self.rows["train"]]
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        recipe = state["recipe"]
        if recipe["profile"] != [3, 2000] or list(recipe["hidden"]) != [48, 32]:
            raise ValueError("Unexpected frozen teacher recipe")
        self.teacher_config = dict(
            hard_gate=bool(state["hard_gate"]), gate_offset=float(state["gate_offset"])
        )
        self.teacher = ModeTeacher(hidden=(48, 32), architecture="encoder", k=3)
        self.teacher.load_state_dict(state["model"], strict=True)
        self.teacher.hard_gate = self.teacher_config["hard_gate"]
        self.teacher.gate_offset = self.teacher_config["gate_offset"]
        self.teacher.eval().requires_grad_(False)
        self.teacher_state = state
        self.provenance = dict(
            index_sha256=digest(Path(root) / "dataset_index.json"),
            teacher_sha256=digest(checkpoint),
            final_test_accessed=False,
        )
        config = dict(
            sample_rate=200, frontal_indices=F, vmd=dict(tolerance=1e-6, max_iterations=5000)
        )
        self.cache = DecompositionCache(self.output / "mode_cache", config, digest(__file__))
        self.event("inputs_verified", **self.provenance)

    def guard(self, deadline=None):
        if time.monotonic() >= min(self.deadline, deadline or self.deadline):
            raise Deadline("Wall deadline reached")

    def event(self, name, **fields):
        print("REGIONAL_BIGRU", name, json.dumps(fields), flush=True)
        with (self.output / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(
                        event=name,
                        utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.monotonic() - self.started,
                        **fields,
                    )
                )
                + "\n"
            )

    def modes(self, x):
        self.guard()
        return self.cache.get(np.asarray(x[F, -1024:], np.float32), (3, 2000), "eeg_input")[0]

    def prepare(self):
        for split, rows in self.rows.items():
            for i, row in enumerate(rows):
                self.guard()
                if i % 10 == 0:
                    self.event("cache_progress", split=split, row=i, total=len(rows))
                row["dirty_modes"] = self.modes(row["x"])
                row["clean_modes"] = self.modes(row["target"])
                donor = self.rows["train"][i % len(self.rows["train"])]["target"]
                row["probe"] = probe(
                    row["x"],
                    donor,
                    i % 5,
                    [0.02, 0.05, 0.1][i % 3],
                    (42000 if split == "train" else 93000) + i,
                )
                row["probe_modes"] = self.modes(row["x"] + row["probe"])
                row["teacher_supported"] = False
                if split == "train" and "teacher_target" in row:
                    x = torch.from_numpy(row["target"][None, F, -1024:].astype(np.float32))
                    with torch.inference_mode():
                        clean_out = self.teacher(
                            x,
                            torch.from_numpy(row["clean_modes"][None]),
                            torch.from_numpy(row["eyes"][None, :, -1024:].astype(np.float32)),
                        )["cleaned"][0].numpy()
                    s = row["target"][F, -1024:]
                    rms = np.sqrt(np.sum((clean_out - s) ** 2) / max(np.sum(s**2), 1e-30))
                    row["teacher_supported"] = bool(
                        rms <= 0.01
                        and np.sum((row["teacher_target"][F] - s) ** 2)
                        < np.sum((row["x"][F, -1024:] - s) ** 2)
                    )
        self.event(
            "cache_ready",
            teacher_training_support=sum(r["teacher_supported"] for r in self.rows["train"]),
        )

    def forward(self, model, x, mask, modes=None):
        # This is the complete runtime interface: targets and measured EOG never enter it.
        return model(x, channel_mask=mask, modes=modes)

    def evaluate(self, model, full=False, save=None, deadline=None):
        model.eval()
        arrays = {
            k: [] for k in ("x", "target", "cleaned", "clean_replay", "eyes", "estimated_eog")
        }
        checks, preservation_checks, record_arrays = [], [], {}
        device = next(model.parameters()).device
        with torch.inference_mode():
            for i, row in enumerate(self.rows["val"]):
                self.guard(deadline)

                def forward(x, modes):
                    return self.forward(
                        model,
                        torch.tensor(x[None], device=device, dtype=torch.float32),
                        torch.tensor(row["mask"][None], device=device),
                        (
                            torch.tensor(modes[None], device=device)
                            if model.candidate == "estimated_eog"
                            else None
                        ),
                    )

                out = forward(row["x"], row["dirty_modes"])
                identity = forward(row["target"], row["clean_modes"])["cleaned"][0].cpu().numpy()
                y = out["cleaned"][0].cpu().numpy()
                for key, value in dict(
                    x=row["x"][:, -1024:],
                    target=row["target"][:, -1024:],
                    cleaned=y,
                    clean_replay=identity,
                    eyes=row["eyes"][:, -1024:],
                    estimated_eog=out["estimated_eog"][0].cpu().numpy(),
                ).items():
                    arrays[key].append(value)
                record_arrays.setdefault(str(row["row"]["record"]), []).append(
                    dict(
                        x=row["x"][:, -1024:],
                        target=row["target"][:, -1024:],
                        y=y,
                        identity=identity,
                    )
                )
                preservation_checks.append(
                    preservation_metrics(row["target"][:, -1024:], identity, row["x"][:, -1024:], y)
                )
                if full:
                    tests = [
                        (meta, np.pad(p, ((0, 0), (512, 0))))
                        for meta, p in probe_bank(
                            row["x"][F, -1024:], self.basis, self.donors, seed=930000 + i * 31
                        )
                    ]
                else:
                    tests = [({"family": "reference"}, row["probe"][F])]
                for meta, front_probe in tests:
                    self.guard(deadline)
                    p = np.zeros_like(row["x"])
                    p[F] = front_probe
                    changed = (
                        forward(
                            row["x"] + p,
                            (
                                self.modes(row["x"] + p)
                                if model.candidate == "estimated_eog"
                                else row["dirty_modes"]
                            ),
                        )["cleaned"][0]
                        .cpu()
                        .numpy()
                    )
                    checks.append(probe_response_metrics(y[F], changed[F], p[F, -1024:]))
        a = {k: np.concatenate(v, axis=-1) for k, v in arrays.items()}
        preservation = preservation_metrics(a["target"], a["clean_replay"], a["x"], a["cleaned"])
        # Worst measured probe errors/gain excursion across every checked window.
        valid = all(c["probe_nrmse"] is not None and c["probe_gain"] is not None for c in checks)
        p = dict(
            probe_nrmse=max(c["probe_nrmse"] for c in checks) if valid else None,
            probe_gain=(
                max((c["probe_gain"] for c in checks), key=lambda g: abs(g - 1)) if valid else None
            ),
        )
        gates = qualification_gates(preservation, p)
        per_record = {}
        for record, parts in record_arrays.items():
            waves = {k: np.concatenate([part[k] for part in parts], axis=-1) for k in parts[0]}
            pm = preservation_metrics(waves["target"], waves["identity"], waves["x"], waves["y"])
            frontal_pm = preservation_metrics(
                waves["target"][F], waves["identity"][F], waves["x"][F], waves["y"][F]
            )
            per_record[record] = dict(
                preservation=pm,
                gates=qualification_gates(pm, p),
                frontal_preservation=frontal_pm,
                frontal_gates=qualification_gates(frontal_pm, p),
                whole=pooled_snr_db(waves["target"], waves["y"]),
            )
        gates["qualified"] = gates["qualified"] and all(
            v["gates"]["qualified"] and v["frontal_gates"]["qualified"] for v in per_record.values()
        )
        whole = pooled_snr_db(a["target"], a["cleaned"])
        result = dict(
            whole=whole,
            frontal=pooled_snr_db(a["target"][F], a["cleaned"][F]),
            preservation=preservation,
            window_preservation=preservation_checks,
            per_record=per_record,
            worst_record=max(
                per_record,
                key=lambda k: (
                    per_record[k]["preservation"]["waveform_relative_rms"]
                    if per_record[k]["preservation"]["waveform_relative_rms"] is not None
                    else float("inf")
                ),
            ),
            probes=p,
            probe_checks=len(checks),
            full_probes=full,
            gates=gates,
            qualified=bool(
                full
                and gates["qualified"]
                and whole["pooled_snr_db"] is not None
                and whole["pooled_snr_db"] >= 15
            ),
            correlations=correlation_summary(a["x"], a["cleaned"], *a["eyes"], clean=a["target"]),
            estimated_eog_correlations=correlation_summary(
                a["eyes"], a["estimated_eog"], *a["eyes"], clean=a["eyes"]
            ),
        )
        if save:
            keys = np.asarray(
                [[int(r["row"]["record"]), int(r["row"]["start"])] for r in self.rows["val"]],
                dtype=np.int64,
            )
            np.savez_compressed(
                self.output / (save + "_waveforms.npz"),
                **a,
                record_keys=keys,
                sample_rate=np.array(200),
            )
            _json(self.output / (save + "_validation.json"), result)
        return result

    def train(self, candidate, seed, seconds):
        require_two_gpus()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = RegionalBiGRU(
            candidate,
            teacher=copy.deepcopy(self.teacher) if candidate == "estimated_eog" else None,
            teacher_config=self.teacher_config if candidate == "estimated_eog" else None,
        ).cuda(0)
        seen = set()

        def replica_hook(module, args):
            seen.add(args[0].device.index)

        handle = model.register_forward_pre_hook(replica_hook)
        parallel = torch.nn.DataParallel(model, device_ids=[0, 1])
        # Prove actual replication before constructing optimizer.
        r = self.rows["train"][:8]

        def tensors(key, rows=r):
            return torch.tensor(
                np.stack([v[key] for v in rows]), device="cuda:0", dtype=torch.float32
            )

        # PyTorch/CUDA lazily installs linalg wrappers on first use. Initialize
        # each device serially before DataParallel's worker threads enter the
        # teacher's solve concurrently. Clones receive no optimizer updates.
        handle.remove()
        for device_id in (0, 1):
            device = torch.device("cuda", device_id)
            warm_model = copy.deepcopy(model).to(device)
            warm_x = tensors("x").to(device)
            warm_mask = tensors("mask").to(device)
            warm_modes = tensors("dirty_modes").to(device) if candidate == "estimated_eog" else None
            warm = warm_model(warm_x, warm_mask, warm_modes)
            (warm["estimated_eog"].square().mean() + warm["cleaned"].square().mean()).backward()
            torch.cuda.synchronize(device)
            del warm, warm_model, warm_x, warm_mask, warm_modes
        seen.clear()
        handle = model.register_forward_pre_hook(replica_hook)
        self.event(
            "cuda_serial_warmup_complete", candidate=candidate, devices=[0, 1], optimizer_updates=0
        )
        with torch.no_grad():
            parallel(
                tensors("x"),
                tensors("mask"),
                tensors("dirty_modes") if candidate == "estimated_eog" else None,
            )
        if seen != {0, 1}:
            raise RuntimeError("Both CUDA replicas did not execute")
        handle.remove()
        gradient_devices = set()

        def gradient_hook(module, args, result):
            if torch.is_grad_enabled() and result["estimated_eog"].requires_grad:
                index = result["estimated_eog"].device.index

                def record_gradient(gradient):
                    if not torch.isfinite(gradient).all():
                        raise RuntimeError("Nonfinite replica EOG gradients")
                    gradient_devices.add(index)

                result["estimated_eog"].register_hook(record_gradient)

        gradient_handle = model.register_forward_hook(gradient_hook)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=1e-4)
        deadline = min(self.deadline, time.monotonic() + seconds)
        training_deadline = deadline - min(300.0, seconds * 0.25)
        history, best, best_preserved, stale = [], None, None, 0
        label = f"{candidate}_seed{seed}"
        best_path = self.output / (label + "_best.pt")
        completed = False
        try:
            for epoch in range(min(int(self.spec.get("epochs", 100)), 100)):
                self.guard(training_deadline)
                model.train()
                order = np.random.default_rng(seed + epoch).permutation(len(self.rows["train"]))
                losses, term_history = [], []
                for start in range(0, len(order), 8):
                    self.guard(training_deadline)
                    rows = [self.rows["train"][j] for j in order[start : start + 8]]
                    if len(rows) < 2:
                        continue
                    x, target, eyes = [tensors(k, rows) for k in ("x", "target", "eyes")]
                    mask = tensors("mask", rows)
                    omit = torch.rand(len(rows), device=x.device) < 0.25
                    mask[omit, :2] = 0
                    modes = tensors("dirty_modes", rows) if candidate == "estimated_eog" else None
                    out = parallel(x, mask, modes)
                    ocular = eog_nmse(
                        out["estimated_eog"],
                        eyes[..., -1024:],
                        x,
                        tensors("eog_mask", rows),
                        channel_mask=mask,
                    )
                    batch_terms = dict(eog_estimation=float(ocular.detach()))
                    if candidate == "estimated_eog" and epoch < 2:
                        loss = 0.1 * ocular
                    else:
                        clean = parallel(
                            target,
                            mask,
                            tensors("clean_modes", rows) if modes is not None else None,
                        )["cleaned"]
                        n = max(1, len(rows) // 4)
                        p = tensors("probe", rows)[:n]
                        perturbed = parallel(
                            x[:n] + p,
                            mask[:n],
                            tensors("probe_modes", rows)[:n] if modes is not None else None,
                        )["cleaned"]
                        terms = masked_lean_terms(
                            out["cleaned"][:, F],
                            target[:, F, -1024:],
                            eyes[..., -1024:],
                            clean[:, F],
                            perturbed[:, F],
                            out["cleaned"][:n, F],
                            p[:, F, -1024:],
                            mask[:, F],
                            tensors("eog_mask", rows),
                        )
                        loss = LeanObjective()(terms) + 0.1 * ocular
                        batch_terms.update(
                            {key: float(value.detach()) for key, value in terms.items()}
                        )
                        supported = [i for i, row in enumerate(rows) if row["teacher_supported"]]
                        if candidate == "direct" and supported:
                            teach = torch.tensor(
                                np.stack([rows[i]["teacher_target"][F] for i in supported]),
                                device=x.device,
                            )
                            loss = loss + 0.1 * masked_teacher_nmse(
                                out["cleaned"][supported][:, F],
                                teach,
                                target[supported][:, F, -1024:],
                                mask[supported][:, F],
                            )
                    optimizer.zero_grad(set_to_none=True)
                    gradient_devices.clear()
                    loss.backward()
                    if gradient_devices != {0, 1}:
                        raise RuntimeError("Both CUDA replicas must backpropagate finite gradients")
                    grads = [p.grad for p in parameters if p.grad is not None]
                    if (
                        not grads
                        or not all(torch.isfinite(g).all() for g in grads)
                        or not any(torch.count_nonzero(g) for g in grads)
                    ):
                        raise RuntimeError("Missing/nonfinite trainable gradients")
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    optimizer.step()
                    if epoch == 0 and start == 0:
                        self.event(
                            "first_optimizer_step_completed",
                            candidate=candidate,
                            seed=seed,
                            forward_devices=sorted(seen),
                            finite_backward_devices=sorted(gradient_devices),
                        )
                    losses.append(float(loss.detach()))
                    term_history.append(batch_terms)
                result = self.evaluate(model, deadline=training_deadline)
                score = progress_score(result)
                record = dict(
                    epoch=epoch + 1,
                    loss=float(np.mean(losses)),
                    validation=result,
                    training_terms={
                        key: float(np.mean([row[key] for row in term_history if key in row]))
                        for key in sorted({key for row in term_history for key in row})
                    },
                )
                history.append(record)
                self.event(
                    "epoch",
                    candidate=candidate,
                    seed=seed,
                    epoch=epoch + 1,
                    loss=record["loss"],
                    snr_db=result["whole"]["pooled_snr_db"],
                    preservation_pass=result["gates"]["qualified"],
                    joint_epoch_eligible=score[0],
                    clean_rms=result["preservation"]["waveform_relative_rms"],
                )
                state = dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch + 1,
                    candidate=candidate,
                    seed=seed,
                    architecture=model.config,
                    teacher_config=self.teacher_config,
                    teacher_checkpoint=self.teacher_state,
                    rng=dict(
                        torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state_all(),
                        numpy=np.random.get_state(),
                        python=random.getstate(),
                    ),
                    provenance=self.provenance,
                    contract=dict(
                        runtime_inputs=["eeg", "channel_mask"]
                        + (["eeg_derived_modes"] if modes is not None else []),
                        measured_eog_at_inference=False,
                        scored_samples=1024,
                        context_samples=1536,
                    ),
                    epoch_validation=result,
                    joint_epoch_eligible=score[0],
                    checkpoint_selection="joint_eligible_then_snr_else_diagnostic_snr",
                    qualified=False,
                )
                torch.save(state, self.output / (label + "_latest.pt"))
                preserved_snr = validation_snr(result)
                if (
                    result["gates"]["qualified"]
                    and np.isfinite(preserved_snr)
                    and (best_preserved is None or preserved_snr > best_preserved)
                ):
                    best_preserved = preserved_snr
                    torch.save(
                        dict(state, checkpoint_role="preservation_diagnostic_only"),
                        self.output / (label + "_best_preserved.pt"),
                    )
                if best is None or score > best:
                    best, stale = score, 0
                    torch.save(state, best_path)
                else:
                    stale += 1
                _json(self.output / (label + "_history.json"), history)
                if stale >= 10:
                    break
            completed = True
        except Deadline:
            self.event("candidate_deadline", candidate=candidate, seed=seed, epochs=len(history))
        gradient_handle.remove()
        if not best_path.exists():
            return dict(
                candidate=candidate,
                seed=seed,
                partial=True,
                status="no_completed_epoch",
                qualified=False,
            )
        state = torch.load(best_path, map_location="cuda:0", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        try:
            result = self.evaluate(model, full=True, save=label, deadline=deadline)
        except Deadline:
            result = dict(qualified=False, full_probes=False, status="final_validation_deadline")
        result.update(
            candidate=candidate, seed=seed, partial=not completed, checkpoint=str(best_path)
        )
        _json(self.output / (label + "_result.json"), result)
        self.event(
            "candidate_complete", candidate=candidate, seed=seed, qualified=result["qualified"]
        )
        return result


def run(target_root, output, checkpoint, spec):
    """Train two matched candidates; budgets include preparation/global wall guard.

    ``*_latest.pt`` stores optimizer and all RNG states for external resume.
    Never claims a partially evaluated checkpoint passed qualification.
    """
    require_two_gpus()
    campaign = Campaign(target_root, output, checkpoint, spec)
    results = []
    selected = None
    try:
        campaign.prepare()
        for candidate in ("estimated_eog", "direct"):
            campaign.guard()
            results.append(
                campaign.train(candidate, 42, float(spec.get("per_candidate_seconds", 1800)))
            )
        available = [r for r in results if "checkpoint" in r]
        if available:
            selected = max(available, key=final_score)
            state = torch.load(selected["checkpoint"], map_location="cpu", weights_only=False)
            state.update(
                qualified=selected["qualified"],
                validation=selected,
                checkpoint_role=(
                    "qualified_selected"
                    if selected["qualified"]
                    else "unqualified_diagnostic_selected"
                ),
            )
            torch.save(state, campaign.output / "selected.pt")
            remaining = campaign.deadline - time.monotonic()
            if remaining > 30:
                results.append(
                    campaign.train(
                        selected["candidate"],
                        43,
                        min(remaining, float(spec.get("winner_replication_seconds", 1200))),
                    )
                )
        else:
            selected = None
        status = (
            "complete"
            if all(r.get("full_probes", False) for r in results) and len(results) >= 3
            else "partial"
        )
    except Deadline:
        status = "partial_deadline"
    completion = dict(
        status=status,
        results=results,
        selected=selected,
        qualified=bool(selected and selected.get("qualified")),
        replicated_qualified=bool(
            selected
            and selected.get("qualified")
            and any(r.get("seed") == 43 and r.get("qualified") for r in results)
        ),
        final_test_accessed=False,
        elapsed_seconds=time.monotonic() - campaign.started,
        provenance=campaign.provenance,
        limitations=[
            "Development-exposed Klados validation; no independent biological preservation claim.",
            "Latest checkpoint includes resumable state; automatic resume is not implemented.",
        ],
    )
    _json(campaign.output / "completion.json", completion)
    return completion
