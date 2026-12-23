"""Budgeted matched-update screening, validation selection and frozen confirmation.

No model call receives EOG, clean targets, labels or evaluator state. Every
reference/identity/probe forward resets to its declared state. No dropout is used.
"""

from __future__ import annotations
import csv, json, random, time
import copy
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from ..data import save_json, sha256
from ..campaign_contracts import atomic_npz, event, json_safe, REGIONS
from .models import build_model
from .losses import RetentionLoss, BANDS, auxiliary_eog_loss
from .probes import make_probe, matched_probe_forward
from .evaluation import snr, preservation, probe_metrics, gate, correlation
from .protocol import validate_index, controlled_benefit


def load_rows(root, split, include_observations=False, domain=None):
    root = Path(root)
    index = json.loads((root / "dataset_index.json").read_text())
    result = []
    for row in index["rows"]:
        if (
            row["split"] != split
            or (domain is not None and row["domain"] != domain)
            or (row["kind"] == "native_observation" and not include_observations)
        ):
            continue
        path = root / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError("Prepared waveform checksum mismatch")
        with np.load(path, allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in saved.files}
        result.append(dict(**row, arrays=arrays))
        if row["reference_qualified"] != (
            row["kind"] in ("paired", "controlled", "controlled_challenge")
        ):
            raise ValueError("Prepared reference qualification contradicts waveform kind")
    if not result:
        raise ValueError("Empty declared split")
    return result


def tensor_batch(rows, device):
    # One past-only scale per example keeps loss numerics independent of physical units.
    values = {
        k: np.stack([r["arrays"][k] for r in rows])
        for k in ("x", "target", "eyes", "mask", "eog_mask", "identity_target")
    }
    scale = np.sqrt(
        np.sum(values["x"][:, :, :512] ** 2, axis=(1, 2))
        / np.maximum(values["mask"].sum(1) * 512, 1)
    )
    scale = np.maximum(scale, 1e-20)[:, None, None]
    values["loss_scale"] = scale.astype(np.float32)
    return {
        k: torch.as_tensor(
            v, device=device, dtype=torch.bool if k in ("mask", "eog_mask") else torch.float32
        )
        for k, v in values.items()
    }


def checkpoint(path, model, optimizer, step, config, provenance):
    core_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    payload = dict(
        model=core_model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=None,
        scaler=None,
        step=step,
        config=config,
        provenance=provenance,
        torch_rng=torch.get_rng_state(),
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        resume_kind="full optimizer/progress/RNG; fixed learning rate, no scheduler or AMP scaler",
    )
    temp = Path(path).with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def restore(path, model, optimizer, config, provenance):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["config"] != config or saved["provenance"] != provenance:
        raise ValueError("Resume source/data/config differs")
    core_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    core_model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    np.random.set_state(saved["numpy_rng"])
    random.setstate(saved["python_rng"])
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    return int(saved["step"])


def update(
    model,
    criterion,
    optimizer,
    rows,
    device,
    step,
    training_reference_pool,
    auxiliary_eog_weight=0.0,
    teacher_weight=0.0,
):
    batch = tensor_batch(rows, device)
    x = batch["x"]
    mask = batch["mask"]
    optimizer.zero_grad(set_to_none=True)
    scale = batch["loss_scale"]
    if auxiliary_eog_weight:
        if not hasattr(model, "training_forward"):
            raise ValueError("Auxiliary supervision requires an EEG-only ocular head")
        prediction, ocular = model.training_forward(x, mask)
    else:
        prediction = model(x, mask)
        ocular = None
    y = prediction[:, :, 512:] / scale
    s = batch["target"][:, :, 512:] / scale
    identity = model(batch["identity_target"], mask)[:, :, 512:] / scale
    kwargs = {}
    if criterion.ablation != "no_new_retention":
        count = max(1, len(rows) // 4)
        base = x[:count]
        cm = mask[:count]
        # Always draw EEG probes from training-only reference snippets, even when
        # recipient itself is a native preservation proxy.
        if step % 2:
            ref = torch.stack(
                [
                    training_reference_pool[(step + i) % len(training_reference_pool)]
                    for i in range(count)
                ]
            ).to(device)
            ref = ref * cm[..., None]
        else:
            ref = None
        p = (
            make_probe(
                batch["identity_target"][:count],
                relative_rms=(0.02, 0.05, 0.1)[step % 3],
                band=(step // 3) % 5,
                family="reference" if ref is not None else "packet",
                reference=ref,
            )
            * cm[..., None]
        )
        b, q, _ = matched_probe_forward(model, base, p, channel_mask=cm)
        kwargs = dict(
            probe_prediction=q[:, :, 512:] / scale[:count],
            probe_baseline=b[:, :, 512:] / scale[:count],
            probe=p[:, :, 512:] / scale[:count],
            probe_mask=cm,
        )
    qualified = torch.tensor([r["reference_qualified"] for r in rows], device=device)
    losses = criterion(
        y,
        s,
        eog=batch["eyes"][:, :, 512:] / scale,
        reference_mask=qualified,
        channel_mask=mask,
        eog_mask=batch["eog_mask"],
        identity_prediction=identity,
        identity_target=batch["identity_target"][:, :, 512:] / scale,
        identity_mask=mask,
        **kwargs,
    )
    if teacher_weight:
        if not np.isfinite(teacher_weight) or teacher_weight < 0:
            raise ValueError("Teacher weight must be finite and nonnegative")
        if not all("teacher_target" in row["arrays"] for row in rows):
            raise ValueError(
                "Distillation requires an explicit frozen teacher target for every example"
            )
        teacher = (
            torch.as_tensor(
                np.stack([r["arrays"]["teacher_target"] for r in rows]),
                device=device,
                dtype=y.dtype,
            ).detach()
            / scale
        )
        from .distillation import teacher_distillation_loss

        distillation = teacher_distillation_loss(
            y, teacher, s, mask, getattr(criterion, "teacher_quality_snr_db", None)
        )
        losses["teacher_distillation"] = distillation
        losses["total"] = losses["total"] + teacher_weight * distillation
    if auxiliary_eog_weight:
        auxiliary = auxiliary_eog_loss(
            ocular[:, :, 512:], batch["eyes"][:, :, 512:], batch["eog_mask"]
        )
        losses["auxiliary_eog"] = auxiliary
        losses["total"] = losses["total"] + auxiliary_eog_weight * auxiliary
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {k: float(v.detach()) for k, v in losses.items()}


@torch.no_grad()
def assess(
    model,
    rows,
    device,
    output,
    label,
    probe_full=False,
    save_arrays=False,
    deadline=None,
    include_probes=True,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    core_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    grouped = defaultdict(list)
    predictions = []
    stream_states = {}
    for row in rows:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Evaluation budget exhausted; incomplete gates cannot qualify")
        a = row["arrays"]
        x = torch.as_tensor(a["x"][None], device=device)
        cm = torch.as_tensor(a["mask"][None], device=device)
        identity_input = torch.as_tensor(a["identity_target"][None], device=device)
        if row["domain"] == "klados":
            stream_key = (row["record"], row["kind"])
            previous = stream_states.get(stream_key)
            if previous is None:
                yp, dirty_state = core_model.step(x, None, cm)
                zp, clean_state = core_model.step(identity_input, None, cm)
                y = yp[0, :, 512:].cpu().numpy()
                z = zp[0, :, 512:].cpu().numpy()
            else:
                expected, dirty_state, clean_state = previous
                if row["start"] != expected:
                    raise ValueError("Continuous Klados evaluation window order/gap differs")
                yp, dirty_state = core_model.step(x[:, :, 512:], dirty_state, cm)
                zp, clean_state = core_model.step(identity_input[:, :, 512:], clean_state, cm)
                y = yp[0].cpu().numpy()
                z = zp[0].cpu().numpy()
            stream_states[stream_key] = (row["start"] + 1024, dirty_state, clean_state)
        else:
            y = core_model(x, cm)[0, :, 512:].cpu().numpy()
            z = core_model(identity_input, cm)[0, :, 512:].cpu().numpy()
        grouped[(row["domain"], row["record"], row["kind"])].append((row, y, z))
        if save_arrays:
            predictions.append(dict(row=row, prediction=y, counterfactual=z))
    records = []
    generator = torch.Generator(device=device).manual_seed(
        91374 if label.startswith("test") else 81273
    )
    for (domain, record, kind), items in grouped.items():
        mask = items[0][0]["arrays"]["mask"]
        s = np.concatenate([r["arrays"]["target"][:, 512:] for r, y, z in items], axis=-1)
        y = np.concatenate([y for r, y, z in items], axis=-1)
        raw = np.concatenate([r["arrays"]["x"][:, 512:] for r, y, z in items], axis=-1)
        native = kind in ("native", "native_observation")
        reference = not native
        identity_target = np.concatenate(
            [r["arrays"]["identity_target"][:, 512:] for r, y, z in items], axis=-1
        )
        identity_output = np.concatenate([z for r, y, z in items], axis=-1)
        result = dict(
            domain=domain,
            record=record,
            kind=kind,
            paired_reference_available=reference,
            reconstruction=snr(s, y, mask) if reference else None,
            input_reconstruction=snr(s, raw, mask) if reference else None,
            preservation=preservation(identity_target[mask], identity_output[mask]),
            probes=[],
        )
        clean_cc = correlation(y[mask], s[mask])
        input_cc = correlation(raw[mask], s[mask])
        result["target_correlations_defined"] = (
            bool(np.isfinite(clean_cc).all() and np.isfinite(input_cc).all()) if reference else None
        )
        result["target_correlation_deterioration"] = (
            float(np.max(input_cc - clean_cc))
            if reference and result["target_correlations_defined"]
            else None
        )
        result["channels"] = (
            [dict(channel=int(c), **snr(s[c : c + 1], y[c : c + 1])) for c in np.flatnonzero(mask)]
            if reference
            else []
        )
        result["regions"] = (
            {
                name: dict(
                    available_channels=[c for c in ids if mask[c]],
                    **snr(s[[c for c in ids if mask[c]]], y[[c for c in ids if mask[c]]]),
                )
                for name, ids in REGIONS.items()
                if name in ("frontal", "nonfrontal") and any(mask[ids])
            }
            if reference
            else {}
        )
        # Correlation exists on native data but does not become ground-truth accuracy.
        eyes = np.concatenate([r["arrays"]["eyes"][:, 512:] for r, y, z in items], axis=-1)
        em = items[0][0]["arrays"]["eog_mask"]
        result["eog_correlations"] = [
            dict(
                axis=axis,
                raw=correlation(raw[mask], eyes[axis]).tolist(),
                cleaned=correlation(y[mask], eyes[axis]).tolist(),
                target=correlation(s[mask], eyes[axis]).tolist() if reference else None,
            )
            for axis in np.flatnonzero(em)
        ]
        result["available_eog_axes"] = [
            "HEOG" if axis == 0 else "VEOG" for axis in np.flatnonzero(em)
        ]
        for association in result["eog_correlations"]:
            association["axis_name"] = "HEOG" if association["axis"] == 0 else "VEOG"
            association["convention"] = (
                "raw/cleaned/target are signed Pearson; absolute associations also explicitly stored"
            )
            for name in ("raw", "cleaned", "target"):
                association[name + "_absolute"] = (
                    np.abs(association[name]).tolist() if association[name] is not None else None
                )
        if include_probes and kind != "native_observation":
            # Independent reference snippet is confined to this held-out record;
            # it is an evaluation-only perturbation, never optimizer input.
            for family in ("packet", "reference"):
                for band in range(5):
                    for amplitude in (0.02, 0.05, 0.1) if probe_full else (0.05,):
                        bases = []
                        changed = []
                        known = []
                        probe_items = items
                        if domain == "klados":
                            ordered = sorted(items, key=lambda item: item[0]["start"])
                            first = ordered[0][0]
                            continuous = dict(first["arrays"])
                            for name in ("x", "identity_target"):
                                continuous[name] = np.concatenate(
                                    [ordered[0][0]["arrays"][name]]
                                    + [r["arrays"][name][:, 512:] for r, _, _ in ordered[1:]],
                                    axis=-1,
                                )
                            probe_items = [(dict(first, arrays=continuous), None, None)]
                        for row, _, _ in probe_items:
                            if deadline is not None and time.monotonic() >= deadline:
                                raise TimeoutError("Probe coverage incomplete at budget limit")
                            a = row["arrays"]
                            x = torch.as_tensor(a["x"][None], device=device)
                            cm = torch.as_tensor(a["mask"][None], device=device)
                            p = (
                                make_probe(
                                    torch.as_tensor(a["identity_target"][None], device=device),
                                    relative_rms=amplitude,
                                    band=band,
                                    family=family,
                                    reference=(
                                        torch.as_tensor(a["identity_target"][None], device=device)
                                        if family == "reference"
                                        else None
                                    ),
                                    generator=generator,
                                )
                                * cm[..., None]
                            )
                            b, q, _ = matched_probe_forward(model, x, p, channel_mask=cm)
                            bases.append(b[0, :, 512:].cpu().numpy())
                            changed.append(q[0, :, 512:].cpu().numpy())
                            known.append(p[0, :, 512:].cpu().numpy())
                        result["probes"].append(
                            dict(
                                family=family,
                                band=list(BANDS[band]),
                                relative_rms=amplitude,
                                **probe_metrics(
                                    np.concatenate(bases, axis=-1)[mask],
                                    np.concatenate(changed, axis=-1)[mask],
                                    np.concatenate(known, axis=-1)[mask],
                                ),
                            )
                        )
        records.append(result)
    required = [r for r in records if r["kind"] != "native_observation"]
    pools = {}
    for domain in ("klados", "osf", "lemon"):
        for kind in ("paired", "controlled", "controlled_challenge"):
            candidates = [r for r in records if r["domain"] == domain and r["kind"] == kind]
            if not candidates:
                continue
            signal = sum(r["reconstruction"]["signal_energy"] for r in candidates)
            error = sum(r["reconstruction"]["error_energy"] for r in candidates)
            input_error = sum(r["input_reconstruction"]["error_energy"] for r in candidates)
            pools[domain + ":" + kind] = dict(
                signal_energy=signal,
                error_energy=error,
                snr_db=10 * np.log10(signal / error) if error else float("inf"),
                input_snr_db=10 * np.log10(signal / input_error) if input_error else float("inf"),
                records=len(candidates),
            )
            pools[domain + ":" + kind]["regions"] = {
                name: dict(
                    signal_energy=sum(r["regions"][name]["signal_energy"] for r in candidates),
                    error_energy=sum(r["regions"][name]["error_energy"] for r in candidates),
                )
                for name in ("frontal", "nonfrontal")
            }
            for region in pools[domain + ":" + kind]["regions"].values():
                region["snr_db"] = (
                    10 * np.log10(region["signal_energy"] / region["error_energy"])
                    if region["error_energy"]
                    else float("inf")
                )
    preserved = gate(required) and all(
        not r["paired_reference_available"]
        or (r["target_correlations_defined"] and r["target_correlation_deterioration"] <= 0.005)
        for r in required
    )
    summary = dict(
        label=label,
        preservation_passed=preserved,
        records=records,
        pools=pools,
        klados_scoring="continuous record state: first 512 history samples then all three non-overlapping scored windows; no inter-window state resets",
        native_controlled_scoring="independent declared examples with 512 context; separate noncontinuous trials/injections are not stitched into a fictitious native stream",
        probe_coverage="both families x five bands x "
        + ("three" if probe_full else "one")
        + " amplitudes per record",
        native_snr=None,
        neural_information_loss_percent=None,
    )
    cpu_model = copy.deepcopy(core_model).cpu().eval()
    cpu_input = torch.as_tensor(rows[0]["arrays"]["x"][None])
    _, state = cpu_model.step(cpu_input[:, :, :512])
    tick = time.perf_counter()
    for offset in range(512, 912, 20):
        _, state = cpu_model.step(cpu_input[:, :, offset : offset + 20], state)
    summary["cpu_packet_latency_ms"] = (time.perf_counter() - tick) * 1000 / 20
    save_json(output / (label + ".json"), json_safe(summary))
    if save_arrays:
        for i, item in enumerate(predictions):
            row = item["row"]
            atomic_npz(
                output / f"{label}-waveforms/{i:05d}.npz",
                dict(
                    **row["arrays"],
                    prediction=item["prediction"],
                    counterfactual=item["counterfactual"],
                ),
            )
        save_json(
            output / (label + "-waveform-index.json"),
            [{k: v for k, v in item["row"].items() if k != "arrays"} for item in predictions],
        )
    model.train()
    return summary


def train_run(
    rows,
    validation,
    config,
    output,
    device,
    updates,
    deadline,
    provenance,
    resume=False,
    validation_reserve_seconds=0,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(config["architecture"]).to(device)
    criterion = RetentionLoss(ablation=config["ablation"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    step = restore(output / "latest.pt", model, optimizer, config, provenance) if resume else 0
    reference_pool = [
        torch.as_tensor(r["arrays"]["target"], dtype=torch.float32)
        for r in rows
        if r["reference_qualified"]
    ]
    if not reference_pool:
        raise ValueError("Training-only probe reference pool empty")
    started = time.monotonic()
    # Equal probability for each corpus, then record, then example avoids OSF trial-count domination.
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["domain"]][row["record"]].append(row)
    while step < updates and time.monotonic() < deadline - validation_reserve_seconds:
        batch = []
        for _ in range(8):
            corpus = random.choice(list(groups))
            record = random.choice(list(groups[corpus]))
            batch.append(random.choice(groups[corpus][record]))
        losses = update(model, criterion, optimizer, batch, device, step, reference_pool)
        step += 1
        if step % 10 == 0:
            event(
                output,
                event="student_update",
                step=step,
                elapsed_seconds=time.monotonic() - started,
                **losses,
            )
        if step % 50 == 0:
            checkpoint(output / "latest.pt", model, optimizer, step, config, provenance)
    checkpoint(output / "latest.pt", model, optimizer, step, config, provenance)
    result = assess(
        model, validation, device, output, "validation", save_arrays=True, deadline=deadline
    )
    result.update(
        updates=step,
        requested_updates=updates,
        matched_updates_completed=step == updates,
        seconds=time.monotonic() - started,
        config=config,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    save_json(output / "summary.json", json_safe(result))
    return model, result


def run(prepared, output, config, spec):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: no silent CPU training or claimed GPU comparison")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Exactly one visible training GPU required; mask additional allocated GPUs before importing torch"
        )
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    started = time.monotonic()
    deadline = started + config["gpu_budget_seconds"]
    provenance = dict(
        source_bundle_sha256=spec["source_bundle_sha256"],
        dataset_index_sha256=sha256(Path(prepared) / "dataset_index.json"),
    )
    audit_path = output / "teacher_validation.json"
    if not audit_path.exists():
        audit_path = Path(prepared) / "teacher_validation.json"
    qualification = json.loads(audit_path.read_text())
    if not qualification.get("execution_complete"):
        raise RuntimeError("Teacher validation incomplete; training gate closed")
    coverage = validate_index(prepared, Path(__file__).resolve().parents[3])
    save_json(output / "cohort_coverage.json", coverage)
    rows = load_rows(prepared, "train")
    validation = load_rows(prepared, "val")
    save_json(
        output / "environment.json",
        dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            bootstrap_environment=(
                json.loads((output / "bootstrap_environment.json").read_text())
                if (output / "bootstrap_environment.json").exists()
                else None
            ),
            device=torch.cuda.get_device_name(0),
            available_devices=torch.cuda.device_count(),
            used_devices=[0],
            config=config,
            provenance=provenance,
            teacher_qualification=qualification,
        ),
    )
    # Benchmark actual full loss cost on both models before choosing equal update counts.
    timing = []
    reference_pool = [
        torch.as_tensor(r["arrays"]["target"]) for r in rows if r["reference_qualified"]
    ]
    for architecture in config["architectures"]:
        model = build_model(architecture).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=0.001)
        for i in range(2):
            update(model, RetentionLoss(), optim, rows[:8], device, i, reference_pool)
        torch.cuda.synchronize()
        tick = time.monotonic()
        for i in range(3):
            update(model, RetentionLoss(), optim, rows[:8], device, i, reference_pool)
        torch.cuda.synchronize()
        seconds = (time.monotonic() - tick) / 3
        tick = time.monotonic()
        assess(
            model,
            rows[:1],
            device,
            output / "preflight",
            architecture + "-training-control",
            deadline=deadline,
        )
        torch.cuda.synchronize()
        validation_estimate = (time.monotonic() - tick) * len(validation) * 1.5
        timing.append(
            dict(
                architecture=architecture,
                seconds_per_update=seconds,
                estimated_validation_seconds=validation_estimate,
            )
        )
        del model, optim
        torch.cuda.empty_cache()
    slowest = max(row["seconds_per_update"] for row in timing)
    validation_reserve = max(row["estimated_validation_seconds"] for row in timing)
    usable_screen_seconds = config["screen_seconds"] - 6 * validation_reserve
    if usable_screen_seconds <= 6 * slowest:
        raise TimeoutError(
            "Measured full preservation coverage cannot fit screening budget; no incomplete winner"
        )
    updates = max(1, int(usable_screen_seconds * 0.8 / (6 * slowest)))
    save_json(
        output / "preflight.json",
        dict(timing=timing, matched_screen_updates=updates, measured=True),
    )
    screens = []
    screen_deadline = min(
        deadline - config["finalist_seconds"] - config["evaluation_reserve_seconds"],
        time.monotonic() + config["screen_seconds"],
    )
    for architecture in config["architectures"]:
        for ablation in config["ablations"]:
            if time.monotonic() >= screen_deadline:
                raise TimeoutError("Matched screening budget exhausted; no biased winner selected")
            runconfig = dict(architecture=architecture, ablation=ablation, seed=42)
            slot_deadline = min(screen_deadline, time.monotonic() + config["screen_seconds"] / 6)
            _, result = train_run(
                rows,
                validation,
                runconfig,
                output / "screens" / f"{architecture}-{ablation}",
                device,
                updates,
                slot_deadline,
                provenance,
                validation_reserve_seconds=validation_reserve,
            )
            screens.append(result)
    save_json(output / "screen_comparison.json", json_safe(screens))
    eligible = [
        r
        for r in screens
        if r["preservation_passed"] and r["matched_updates_completed"] and controlled_benefit(r)
    ]
    if not eligible:
        save_json(
            output / "selection.json",
            dict(
                qualified=False,
                reason="No screening configuration passed all retention and controlled-benefit gates",
                target_achieved=False,
            ),
        )
        return dict(status="no_qualified_student", trained_configurations=len(screens))
    eligible.sort(key=lambda r: r["pools"]["klados:paired"]["snr_db"], reverse=True)
    # Finalists continue the chosen architecture/loss from fresh seeds at matched budgets.
    leader_score = eligible[0]["pools"]["klados:paired"]["snr_db"]
    tied = [r for r in eligible if leader_score - r["pools"]["klados:paired"]["snr_db"] <= 0.25]
    chosen = min(tied, key=lambda r: (r["cpu_packet_latency_ms"], r["parameters"]))["config"]
    final_updates = max(
        updates, int((config["finalist_seconds"] - 3 * validation_reserve) * 0.8 / (3 * slowest))
    )
    finalists = []
    for seed in config["seeds"]:
        model, result = train_run(
            rows,
            validation,
            dict(**{k: v for k, v in chosen.items() if k != "seed"}, seed=seed),
            output / "finalists" / str(seed),
            device,
            final_updates,
            min(
                deadline - config["evaluation_reserve_seconds"],
                time.monotonic() + config["finalist_seconds"] / 3,
            ),
            provenance,
            validation_reserve_seconds=validation_reserve,
        )
        finalists.append(result)
    # Freeze a seed by validation only; then and only then load confirmation signals.
    safe = [
        r
        for r in finalists
        if r["preservation_passed"] and r["matched_updates_completed"] and controlled_benefit(r)
    ]
    if not safe:
        save_json(
            output / "selection.json",
            json_safe(
                dict(
                    qualified=False,
                    reason="No finalist passed preservation, matched-update and controlled-benefit requirements",
                    finalists=finalists,
                )
            ),
        )
        return dict(status="no_qualified_finalist")
    best = max(safe, key=lambda r: r["pools"]["klados:paired"]["snr_db"])
    seed = best["config"]["seed"]
    model = build_model(best["config"]["architecture"]).to(device)
    saved = torch.load(
        output / "finalists" / str(seed) / "latest.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(saved["model"])
    save_json(
        output / "selection.json",
        dict(qualified_validation=True, config=best["config"], test_loaded=False),
    )
    confirmation_rows = load_rows(prepared, "test", True)
    confirmation = assess(model, confirmation_rows, device, output, "test", True, True, deadline)
    safe_final = confirmation["preservation_passed"] and controlled_benefit(confirmation)
    score = confirmation["pools"]["klados:paired"]["snr_db"]
    torch.save(
        dict(
            model=model.cpu().state_dict(),
            config=best["config"],
            qualified=safe_final,
            source=provenance,
        ),
        output / "selected_student.pt",
    )
    # Export one explicitly paired 19-channel demonstration recording. Native
    # target placeholders are never exported as streaming SNR ground truth.
    klados = [r for r in confirmation_rows if r["domain"] == "klados" and r["kind"] == "paired"]
    record = klados[0]["record"]
    ordered = sorted([r for r in klados if r["record"] == record], key=lambda r: r["start"])
    x = np.concatenate(
        [ordered[0]["arrays"]["x"][:, :512]] + [r["arrays"]["x"][:, 512:] for r in ordered], axis=-1
    )
    s = np.concatenate(
        [ordered[0]["arrays"]["target"][:, :512]]
        + [r["arrays"]["target"][:, 512:] for r in ordered],
        axis=-1,
    )
    atomic_npz(
        output / "ui_replay.npz",
        dict(
            x=x,
            target=s,
            sample_rate=np.array(200),
            reference_kind=np.array("paired"),
            domain=np.array("klados"),
        ),
    )
    confirmation_seeds = {
        str(seed): dict(
            preservation_passed=confirmation["preservation_passed"], pools=confirmation["pools"]
        )
    }
    for finalist in finalists:
        other_seed = finalist["config"]["seed"]
        if other_seed == seed:
            continue
        other_model = build_model(finalist["config"]["architecture"]).to(device)
        state = torch.load(
            output / "finalists" / str(other_seed) / "latest.pt",
            map_location=device,
            weights_only=False,
        )
        other_model.load_state_dict(state["model"])
        other_result = assess(
            other_model,
            confirmation_rows,
            device,
            output,
            f"test-seed-{other_seed}",
            True,
            False,
            deadline,
        )
        confirmation_seeds[str(other_seed)] = dict(
            preservation_passed=other_result["preservation_passed"], pools=other_result["pools"]
        )
        del other_model
    summary = dict(
        status="completed",
        qualified=safe_final,
        test_pooled_klados_snr_db=score,
        target_achieved=bool(safe_final and score >= 20),
        training_and_evaluation_wall_seconds=time.monotonic() - started,
        gpu_allocation_seconds=None,
        gpu_allocation_scope="Platform provisioning/startup duration is not directly measured; notebook submission hard timeout is 21600 seconds",
        validation_selected_seed=seed,
        test=confirmation,
        three_seed_confirmation=confirmation_seeds,
        limitation="Klados development exposed; native preservation proxies and probes do not certify biological neural retention",
    )
    save_json(output / "summary.json", json_safe(summary))
    return summary
