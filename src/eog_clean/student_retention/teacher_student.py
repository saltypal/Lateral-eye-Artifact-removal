"""Klados-only teacher/student training with preservation-first selection.

The student receives contaminated EEG and an availability mask. HEOG/VEOG,
paired-clean EEG, and frozen teacher outputs are targets for the training loss
and offline evaluator only. This module never precleans the model input.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from ..campaign_contracts import REGIONS, atomic_npz, event, json_safe
from ..data import save_json, sha256
from .evaluation import gate, snr
from .losses import LossWeights, RetentionLoss
from .models import build_model
from .preparation import NAMES as CANONICAL_19
from .protocol import validate_index
from .training import assess, load_rows, update


class IdentityModel(torch.nn.Module):
    def forward(self, eeg, channel_mask=None):
        return eeg

    def step(self, eeg, state=None, channel_mask=None):
        return eeg, state


def _loss_weights(overrides=None):
    weights = LossWeights()
    values = dict(vars(weights))
    values.update(overrides or {})
    return LossWeights(**values)


def _record_snr(summary):
    return float(summary["pools"]["klados:paired"]["snr_db"])


def _select_full_loss_screen(candidates):
    """Select only a screen using the complete EOG and retention objective.

    Ablations remain useful comparisons, but final student selection must keep
    EOG, band-waveform and probe losses active. If no full-loss arm passes the
    full probe gate, return its strongest diagnostic candidate and mark it
    unqualified rather than substituting an ablation.
    """
    full_loss_candidates = [row for row in candidates if row["config"]["ablation"] == "full"]
    if not full_loss_candidates:
        raise ValueError("Final student selection requires a full EOG and retention loss candidate")
    eligible = [
        row
        for row in full_loss_candidates
        if row["preservation_passed"]
        and _record_snr(row) > row["pools"]["klados:paired"]["input_snr_db"]
    ]
    pool = eligible or full_loss_candidates
    return max(pool, key=_record_snr), bool(eligible)


def _basic_preservation(summary):
    """Pre-probe retention screen. Full eligibility also requires probes."""
    records = summary.get("records", [])
    if not records:
        return False
    for row in records:
        p = row["preservation"]
        if p["relative_rms_modification"] > 0.01 or p["covariance_error"] > 0.02:
            return False
        if any(
            p["bands"][i]["worst_abs_db"] is None or p["bands"][i]["worst_abs_db"] > 0.5
            for i in (2, 3)
        ):
            return False
        if row["paired_reference_available"] and (
            not row["target_correlations_defined"]
            or row["target_correlation_deterioration"] > 0.005
        ):
            return False
    return True


def _save_checkpoint(path, model, optimizer, epoch, config, provenance, best_validation=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    core = model.module if isinstance(model, torch.nn.DataParallel) else model
    payload = dict(
        model=core.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=None,
        epoch=int(epoch),
        config=config,
        provenance=provenance,
        torch_rng=torch.get_rng_state(),
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all(),
        best_validation=best_validation,
        resume_kind="optimizer, epoch, and RNG state; fixed learning rate; no AMP scaler",
    )
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(path, model, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    core = model.module if isinstance(model, torch.nn.DataParallel) else model
    core.load_state_dict(payload["model"], strict=True)
    return payload


def _make_dp_probe(device_ids, architecture, sample, channel_mask):
    """Verify two-device scatter, forward, and gradient reduction before updates."""
    device = torch.device(f"cuda:{device_ids[0]}")
    model = build_model(architecture).to(device)
    parallel = torch.nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
    x = torch.as_tensor(sample["x"][None], device=device, dtype=torch.float32)
    mask = torch.as_tensor(channel_mask[None], device=device, dtype=torch.bool)
    # A four-example batch places data on both visible GPUs. No optimizer step
    # occurs here, so the first optimizer update is the recorded training step.
    x = x.expand(4, -1, -1).contiguous()
    mask = mask.expand(4, -1).contiguous()
    target = torch.randn_like(x) * 0.01
    for index in device_ids:
        torch.cuda.reset_peak_memory_stats(index)
    parallel.zero_grad(set_to_none=True)
    loss = (parallel(x, mask) - target).square().mean()
    loss.backward()
    torch.cuda.synchronize(device_ids[0])
    torch.cuda.synchronize(device_ids[1])
    grad_norm = torch.sqrt(
        sum(p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None)
    )
    memory = [int(torch.cuda.max_memory_allocated(index)) for index in device_ids]
    if not torch.isfinite(grad_norm) or float(grad_norm) <= 0 or memory[1] <= 0:
        raise RuntimeError(
            "DataParallel did not produce finite gradients and allocations on both GPUs"
        )
    result = dict(
        architecture=architecture,
        device_ids=device_ids,
        device_names=[torch.cuda.get_device_name(i) for i in device_ids],
        device_memory_allocated_bytes=memory,
        gradient_norm=float(grad_norm),
        optimizer_step_performed=False,
        passed=True,
    )
    del parallel, model
    torch.cuda.empty_cache()
    return result


def _make_batches(rows, epoch, seed, batch_size):
    ordered = list(rows)
    random.Random(seed + epoch * 100003).shuffle(ordered)
    return [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]


def _train_config(
    rows,
    validation,
    output,
    config,
    device,
    device_ids,
    provenance,
    teacher_quality_snr_db,
    epochs,
    patience,
    deadline,
    final_probe=False,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    core = build_model(config["architecture"]).to(device)
    model = torch.nn.DataParallel(core, device_ids=device_ids, output_device=device_ids[0])
    weights = _loss_weights(config.get("loss_weights"))
    criterion = RetentionLoss(
        ablation=config["ablation"],
        weights=weights,
        target_snr_db=config["target_snr_db"],
        eog_channel_indices=REGIONS["frontal"],
    ).to(device)
    criterion.teacher_quality_snr_db = float(teacher_quality_snr_db)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    reference_pool = [
        torch.as_tensor(r["arrays"]["target"], dtype=torch.float32)
        for r in rows
        if r["reference_qualified"]
    ]
    if not reference_pool:
        raise ValueError("No paired-clean training snippets are available for signal probes")

    history = []
    global_step = 0
    best_rank = None
    best_epoch = None
    best_score = -float("inf")
    best_basic = False
    stale_epochs = 0
    started = time.monotonic()
    for epoch in range(1, int(epochs) + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("Training wall budget expired before this configuration completed")
        model.train()
        epoch_losses = []
        for batch in _make_batches(rows, epoch, config["seed"], config["batch_size"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Training wall budget expired inside an epoch")
            values = update(
                model,
                criterion,
                optimizer,
                batch,
                device,
                global_step,
                reference_pool,
                teacher_weight=config["teacher_weight"],
            )
            epoch_losses.append(values)
            global_step += 1
            if global_step == 1:
                event(
                    output,
                    event="first_optimizer_step_completed",
                    step=global_step,
                    architecture=config["architecture"],
                    ablation=config["ablation"],
                    teacher_weight=config["teacher_weight"],
                    losses=values,
                )
                print(
                    f"FIRST_OPTIMIZER_STEP architecture={config['architecture']} "
                    f"ablation={config['ablation']} loss={values['total']:.6f} "
                    f"teacher={values.get('teacher_distillation', 0.):.6f}",
                    flush=True,
                )
            elif global_step % 10 == 0:
                event(
                    output,
                    event="student_optimizer_step",
                    step=global_step,
                    epoch=epoch,
                    architecture=config["architecture"],
                    ablation=config["ablation"],
                    total=values["total"],
                    teacher_distillation=values.get("teacher_distillation"),
                )
                print(
                    f"OPTIMIZER_PROGRESS config={config['architecture']}/{config['ablation']} "
                    f"epoch={epoch} step={global_step} loss={values['total']:.6f}",
                    flush=True,
                )

        model.eval()
        validation_result = assess(
            model,
            validation,
            device,
            output,
            f"validation-epoch-{epoch:03d}",
            probe_full=False,
            save_arrays=False,
            deadline=deadline,
            include_probes=False,
        )
        score = _record_snr(validation_result)
        basic_ok = _basic_preservation(validation_result)
        target_hit = score >= config["target_snr_db"]
        averages = {
            name: float(np.mean([item[name] for item in epoch_losses])) for name in epoch_losses[0]
        }
        record = dict(
            epoch=epoch,
            optimizer_steps=global_step,
            validation_snr_db=score,
            validation_input_snr_db=validation_result["pools"]["klados:paired"]["input_snr_db"],
            validation_basic_preservation_passed=basic_ok,
            snr_target_reached=target_hit,
            snr_25db_stretch_reached=score >= 25.0,
            mean_losses=averages,
            elapsed_seconds=time.monotonic() - started,
        )
        history.append(record)
        event(
            output,
            event="student_epoch_complete",
            **record,
            architecture=config["architecture"],
            ablation=config["ablation"],
            seed=config["seed"],
        )
        print(
            f"EPOCH_COMPLETE config={config['architecture']}/{config['ablation']} "
            f"seed={config['seed']} epoch={epoch}/{epochs} validation_snr_db={score:.4f} "
            f"input_snr_db={record['validation_input_snr_db']:.4f} "
            f"basic_preservation={basic_ok} goal20={target_hit} "
            f"elapsed_s={record['elapsed_seconds']:.1f}",
            flush=True,
        )
        rank = (int(basic_ok), score)
        improved = best_rank is None or rank > best_rank
        if improved:
            best_rank, best_score, best_epoch, best_basic = rank, score, epoch, basic_ok
            stale_epochs = 0
            _save_checkpoint(
                output / "best.pt", model, optimizer, epoch, config, provenance, validation_result
            )
        else:
            stale_epochs += 1
        _save_checkpoint(
            output / "latest.pt", model, optimizer, epoch, config, provenance, validation_result
        )
        save_json(output / "history.json", history)
        if patience and stale_epochs >= patience:
            event(
                output,
                event="early_stop",
                epoch=epoch,
                patience=patience,
                best_epoch=best_epoch,
                best_validation_snr_db=best_score,
            )
            break

    best_model = torch.nn.DataParallel(
        build_model(config["architecture"]).to(device),
        device_ids=device_ids,
        output_device=device_ids[0],
    )
    _load_checkpoint(output / "best.pt", best_model, device)
    complete = assess(
        best_model,
        validation,
        device,
        output,
        "validation-selected",
        probe_full=final_probe,
        save_arrays=False,
        deadline=deadline,
        include_probes=True,
    )
    complete["config"] = config
    complete["selected_epoch"] = best_epoch
    complete["basic_preservation_passed"] = best_basic
    complete["training_epochs_completed"] = len(history)
    complete["optimizer_steps"] = global_step
    complete["training_seconds"] = time.monotonic() - started
    complete["snr_target_reached_within_10_epochs"] = any(
        row["epoch"] <= 10 and row["snr_target_reached"] for row in history
    )
    complete["snr_25db_stretch_reached_within_10_epochs"] = any(
        row["epoch"] <= 10 and row["snr_25db_stretch_reached"] for row in history
    )
    complete["goal_snr_and_preservation_reached_within_10_epochs"] = bool(
        best_epoch <= 10
        and complete["preservation_passed"]
        and _record_snr(complete) >= float(config["target_snr_db"])
    )
    save_json(output / "selected_validation.json", json_safe(complete))
    torch.save(
        dict(
            model=(
                best_model.module if isinstance(best_model, torch.nn.DataParallel) else best_model
            )
            .cpu()
            .state_dict(),
            config=config,
            qualified=bool(complete["preservation_passed"]),
            selected_epoch=best_epoch,
            provenance=provenance,
        ),
        output / "selected_student.pt",
    )
    return complete


def _teacher_quality(rows):
    signal = 0.0
    error = 0.0
    for row in rows:
        arrays = row["arrays"]
        mask = arrays["mask"]
        clean = arrays["target"][mask, 512:].astype(np.float64)
        teacher = arrays["teacher_target"][mask].astype(np.float64)
        signal += float(np.square(clean).sum())
        error += float(np.square(teacher - clean).sum())
    return float(10 * np.log10(signal / error)) if signal > 0 and error > 0 else None


def _source_row_key(row):
    return (row["split"], row["domain"], str(row["record"]), row["kind"], int(row["start"]))


def _audit_osf_channels(rows):
    """Prove OSF validation is projected into Klados' fixed 19-channel order."""
    if not rows:
        raise ValueError("OSF validation has no rows")
    kinds = {}
    records = set()
    available_rows = np.zeros(19, dtype=np.int64)
    for row in rows:
        if row["split"] != "val" or row["domain"] != "osf":
            raise ValueError("OSF evaluation may use only the frozen OSF validation partition")
        arrays = row["arrays"]
        expected_shape = (19, 1536)
        if any(arrays[name].shape != expected_shape for name in ("x", "target", "identity_target")):
            raise ValueError(
                "OSF input/reference must use the exact 19 Klados channels and 512+1024 sample layout"
            )
        if (
            arrays["eyes"].shape != (2, 1536)
            or arrays["mask"].shape != (19,)
            or arrays["eog_mask"].shape != (2,)
        ):
            raise ValueError("OSF EOG/channel masks violate the prepared-data contract")
        if arrays["sample_rate"].shape != () or float(arrays["sample_rate"]) != 200.0:
            raise ValueError("OSF validation must be explicitly sampled at 200 Hz")
        if arrays["domain"].shape != () or str(arrays["domain"].item()) != "osf":
            raise ValueError("OSF row index and waveform domain disagree")
        if not arrays["mask"].any():
            raise ValueError("OSF row contains no available Klados channels")
        available_rows += arrays["mask"].astype(np.int64)
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        records.add(str(row["record"]))
    return dict(
        domain="osf",
        split="val",
        rows=len(rows),
        records=len(records),
        channel_count=19,
        channel_names=list(CANONICAL_19),
        order="same canonical 19-electrode order as Klados student input",
        available_rows_per_channel=available_rows.tolist(),
        row_kinds=kinds,
        reconstruction_snr_kinds=["controlled", "controlled_challenge"],
        native_rows_have_reconstruction_snr=False,
    )


def _verify_teacher_sources(target_root, prepared_root):
    target_index = json.loads((Path(target_root) / "dataset_index.json").read_text())
    prepared_index = json.loads((Path(prepared_root) / "dataset_index.json").read_text())
    original = {_source_row_key(row): row for row in prepared_index["rows"]}
    target_rows = target_index["rows"]
    counts = {
        split: sum(row["split"] == split for row in target_rows)
        for split in ("train", "val", "test")
    }
    train_records = {str(row["record"]) for row in target_rows if row["split"] == "train"}
    val_records = {str(row["record"]) for row in target_rows if row["split"] == "val"}
    test_records = {str(row["record"]) for row in target_rows if row["split"] == "test"}
    if counts != {"train": 111, "val": 24, "test": 0}:
        raise ValueError(f"Unexpected Klados teacher-target row counts: {counts}")
    if (
        len(train_records) != 37
        or len(val_records) != 8
        or train_records & val_records
        or test_records
    ):
        raise ValueError(
            "Teacher-target participant split differs from the frozen Klados allocation"
        )
    for row in target_rows:
        if row["domain"] != "klados" or row["kind"] != "paired":
            raise ValueError("Only paired Klados windows may enter student training/selection")
        original_row = original.get(_source_row_key(row))
        if original_row is None or original_row["sha256"] != row["source_sha256"]:
            raise ValueError(
                "Teacher input/reference bytes differ from the immutable prepared source"
            )
    return dict(
        rows_by_split=counts,
        train_record_count=len(train_records),
        validation_record_count=len(val_records),
        test_rows_accessed=0,
        target_index_sha256=sha256(Path(target_root) / "dataset_index.json"),
        original_index_sha256=sha256(Path(prepared_root) / "dataset_index.json"),
        source_rows_byte_matched=True,
    )


def _make_ui_replay(rows, output):
    records = {}
    for row in rows:
        if row["kind"] == "paired":
            records.setdefault(str(row["record"]), []).append(row)
    record, items = sorted(records.items())[0]
    items.sort(key=lambda row: row["start"])
    expected_starts = [2000, 3024, 4048]
    if [row["start"] for row in items] != expected_starts:
        raise ValueError("UI replay windows are not the three contiguous Klados scoring segments")
    eeg = np.concatenate(
        [items[0]["arrays"]["x"][:, :512]] + [row["arrays"]["x"][:, 512:] for row in items], axis=-1
    )
    target = np.concatenate(
        [items[0]["arrays"]["target"][:, :512]]
        + [row["arrays"]["target"][:, 512:] for row in items],
        axis=-1,
    )
    atomic_npz(
        Path(output) / "ui_replay.npz",
        dict(
            x=eeg,
            target=target,
            sample_rate=np.array(200),
            reference_kind=np.array("paired"),
            domain=np.array("klados"),
            record=np.array(record),
        ),
    )


def run(target_root, prepared_root, output, source_root, spec):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; stopping before any optimizer update")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"Two GPUs are required for DataParallel; CUDA exposed {torch.cuda.device_count()}"
        )
    device_ids = [0, 1]
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    started = time.monotonic()
    deadline = started + float(spec.get("wall_budget_seconds", 10800))
    target_root, prepared_root, source_root = map(Path, (target_root, prepared_root, source_root))
    provenance = dict(
        run_id=spec["run_id"],
        source_bundle_sha256=spec["source_bundle_sha256"],
        target_index_sha256=sha256(target_root / "dataset_index.json"),
        prepared_index_sha256=sha256(prepared_root / "dataset_index.json"),
        train_split="Klados 37 recordings; existing development-exposed split",
    )
    split_audit = _verify_teacher_sources(target_root, prepared_root)
    cohort = validate_index(prepared_root, source_root)
    save_json(output / "split_audit.json", split_audit)
    save_json(output / "prepared_cohort_coverage.json", cohort)

    train = load_rows(target_root, "train", domain="klados")
    validation = load_rows(target_root, "val", domain="klados")
    osf_validation = load_rows(prepared_root, "val", domain="osf")
    if len(train) != 111 or len(validation) != 24 or not osf_validation:
        raise ValueError(
            "Klados training/validation or frozen OSF validation coverage is incomplete"
        )
    osf_channel_audit = _audit_osf_channels(osf_validation)
    save_json(output / "osf_19_channel_audit.json", osf_channel_audit)
    if {row["record"] for row in train} & {row["record"] for row in validation}:
        raise ValueError("Klados training and validation recordings overlap")
    teacher_quality = _teacher_quality(train)
    if teacher_quality is None or not np.isfinite(teacher_quality):
        raise ValueError("Teacher quality estimate is undefined on Klados training data")

    probe_results = [
        _make_dp_probe(device_ids, architecture, train[0]["arrays"], train[0]["arrays"]["mask"])
        for architecture in ("spatial_cnn_lstm", "spatial_tcn")
    ]
    save_json(output / "dataparallel_preflight.json", probe_results)
    environment = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device_count=torch.cuda.device_count(),
        device_ids=device_ids,
        device_names=[torch.cuda.get_device_name(i) for i in device_ids],
        device_memory_allocated_bytes=[int(torch.cuda.memory_allocated(i)) for i in device_ids],
        training_data="Klados only; 37 train recordings / 8 validation recordings; no test rows",
        eog_model_input=False,
        clean_reference_model_input=False,
        teacher_target_quality_snr_db=teacher_quality,
        teacher_preservation_qualified=False,
        teacher_preservation_limitation="Teacher targets are soft labels, not certified clean neural truth",
        wall_budget_seconds=spec.get("wall_budget_seconds", 10800),
        source_bundle_sha256=spec["source_bundle_sha256"],
    )
    if shutil.which("nvidia-smi"):
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        environment["nvidia_smi_pretraining"] = result.stdout.strip()
    save_json(output / "environment.json", environment)

    raw = assess(
        IdentityModel().to(device),
        validation,
        device,
        output,
        "klados-raw-validation",
        save_arrays=False,
        deadline=deadline,
        include_probes=False,
    )
    save_json(output / "raw_validation_baseline.json", json_safe(raw))
    loss_ablations = ("full", "no_new_retention", "no_eog")
    architectures = ("spatial_cnn_lstm", "spatial_tcn")
    configs = []
    for architecture in architectures:
        for ablation in loss_ablations:
            configs.append(
                dict(
                    architecture=architecture,
                    ablation=ablation,
                    seed=42,
                    batch_size=8,
                    learning_rate=0.001,
                    weight_decay=0.0001,
                    teacher_weight=0.2,
                    target_snr_db=20.0,
                    loss_weights=None,
                    features=64,
                    hidden=64,
                )
            )
    screens = []
    for config in configs:
        label = config["architecture"] + "-" + config["ablation"]
        event(
            output,
            event="screen_start",
            configuration=label,
            epochs=10,
            teacher_weight=config["teacher_weight"],
            target_snr_db=config["target_snr_db"],
            stretch_snr_db=25.0,
        )
        print(
            f"SCREEN_START config={label} epochs=10 target_snr_db=20 devices={device_ids}",
            flush=True,
        )
        result = _train_config(
            train,
            validation,
            output / "screens" / label,
            config,
            device,
            device_ids,
            provenance,
            teacher_quality,
            epochs=10,
            patience=0,
            deadline=deadline,
            final_probe=True,
        )
        screens.append(result)
        event(
            output,
            event="screen_complete",
            configuration=label,
            validation_snr_db=_record_snr(result),
            preservation_passed=result["preservation_passed"],
            target_reached_within_10_epochs=result["snr_target_reached_within_10_epochs"],
        )

    # Retry when no 20 dB candidate also passes the full preservation gate.
    best_screen = max(screens, key=_record_snr)
    target_hit = any(row["goal_snr_and_preservation_reached_within_10_epochs"] for row in screens)
    retries = []
    if not target_hit:
        original = best_screen["config"]
        retry_loss_weights = dict(snr=0.5, eog=0.1, spectral=0.0, covariance=0.0, probe=0.4)
        retry_configs = [
            dict(
                **{
                    **original,
                    "ablation": "full",
                    "teacher_weight": 0.05,
                    "loss_weights": retry_loss_weights,
                }
            ),
            dict(
                **{
                    **original,
                    "ablation": "full",
                    "teacher_weight": 0.05,
                    "learning_rate": 0.0003,
                    "loss_weights": retry_loss_weights,
                }
            ),
        ]
        for index, config in enumerate(retry_configs, 1):
            label = f"bounded-retry-{index}-{config['architecture']}-lr{config['learning_rate']}"
            reason = "No 20 dB configuration passed preservation within the first 10 epochs"
            event(
                output,
                event="target_retry_start",
                configuration=label,
                reason=reason,
                changed_learning_rate=config["learning_rate"],
                changed_teacher_weight=config["teacher_weight"],
                changed_loss_weights=config["loss_weights"],
            )
            print(
                f"TARGET_RETRY_START config={label} reason={reason} "
                f"weights={config['loss_weights']}",
                flush=True,
            )
            result = _train_config(
                train,
                validation,
                output / "retries" / label,
                config,
                device,
                device_ids,
                provenance,
                teacher_quality,
                epochs=10,
                patience=0,
                deadline=deadline,
                final_probe=True,
            )
            retries.append(result)
            event(
                output,
                event="target_retry_complete",
                configuration=label,
                validation_snr_db=_record_snr(result),
                target_reached_within_10_epochs=result["snr_target_reached_within_10_epochs"],
                preservation_passed=result["preservation_passed"],
            )
            print(
                f"TARGET_RETRY_COMPLETE config={label} "
                f"validation_snr_db={_record_snr(result):.4f} "
                f"preservation={result['preservation_passed']}",
                flush=True,
            )

    candidates = screens + retries
    selected, selection_qualified = _select_full_loss_screen(candidates)
    selected_config = selected["config"]
    save_json(
        output / "screen_selection.json",
        json_safe(
            dict(
                qualified=selection_qualified,
                selection_basis=(
                    "highest validation pooled SNR among full-loss preservation-passing models; "
                    "otherwise strongest full-loss diagnostic model"
                ),
                target_snr_db=20.0,
                stretch_snr_db=25.0,
                target_reached_within_10_epochs=any(
                    row["snr_target_reached_within_10_epochs"] for row in candidates
                ),
                goal_snr_and_preservation_reached_within_10_epochs=any(
                    row["goal_snr_and_preservation_reached_within_10_epochs"] for row in candidates
                ),
                stretch_reached_within_10_epochs=any(
                    row["snr_25db_stretch_reached_within_10_epochs"] for row in candidates
                ),
                selected_configuration=selected_config,
                selected_validation_snr_db=_record_snr(selected),
                candidate_count=len(candidates),
                full_probe_gate_passed=selection_qualified,
                ablations_eligible_for_final=False,
            )
        ),
    )

    # Matched three-seed final run for the selected architecture/loss. Keep the
    # selected config fixed; seed selection uses Klados validation only.
    finalists = []
    final_epochs = int(spec.get("final_epochs", 100))
    for seed in (42, 43, 44):
        config = dict(selected_config)
        config["seed"] = seed
        label = f"{config['architecture']}-{config['ablation']}-seed-{seed}"
        result = _train_config(
            train,
            validation,
            output / "finalists" / str(seed),
            config,
            device,
            device_ids,
            provenance,
            teacher_quality,
            epochs=final_epochs,
            patience=int(spec.get("early_stopping_patience", 10)),
            deadline=deadline,
            final_probe=True,
        )
        result["finalist_label"] = label
        finalists.append(result)
    safe_finalists = [
        row
        for row in finalists
        if row["preservation_passed"]
        and _record_snr(row) > row["pools"]["klados:paired"]["input_snr_db"]
    ]
    final_pool = safe_finalists or finalists
    selected_final = max(final_pool, key=_record_snr)
    selected_seed = int(selected_final["config"]["seed"])
    final_dir = output / "finalists" / str(selected_seed)
    payload = torch.load(final_dir / "selected_student.pt", map_location="cpu", weights_only=True)
    payload["qualified"] = bool(safe_finalists)
    payload["provenance"] = provenance
    torch.save(payload, output / "selected_student.pt")
    selected_model = build_model(
        payload["config"]["architecture"],
        features=payload["config"].get("features", 64),
        hidden=payload["config"].get("hidden", 64),
    ).to(device)
    selected_model.load_state_dict(payload["model"], strict=True)
    selected_model.eval()
    klados_final = assess(
        selected_model,
        validation,
        device,
        output / "final_evaluation",
        "klados-validation-selected",
        probe_full=True,
        save_arrays=True,
        deadline=deadline,
        include_probes=True,
    )
    klados_final["selected_seed"] = selected_seed
    save_json(output / "klados_final_validation.json", json_safe(klados_final))
    osf_result = assess(
        selected_model,
        osf_validation,
        device,
        output / "osf_validation",
        "osf-frozen-validation",
        probe_full=False,
        save_arrays=True,
        deadline=deadline,
        include_probes=True,
    )
    save_json(output / "osf_final_validation.json", json_safe(osf_result))
    osf_controlled = [
        value for name, value in osf_result["pools"].items() if name.startswith("osf:controlled")
    ]
    osf_controlled_improved = bool(
        osf_controlled and all(value["snr_db"] > value["input_snr_db"] for value in osf_controlled)
    )
    klados_20db_goal_achieved = _record_snr(klados_final) >= 20.0
    qualified = bool(
        safe_finalists
        and klados_final["preservation_passed"]
        and klados_20db_goal_achieved
        and osf_result["preservation_passed"]
        and osf_controlled_improved
    )
    payload["qualified"] = qualified
    torch.save(payload, output / "selected_student.pt")
    _make_ui_replay(validation, output)

    comparison = []
    for row in candidates:
        pool = row["pools"]["klados:paired"]
        comparison.append(
            dict(
                stage="10-epoch-screen",
                architecture=row["config"]["architecture"],
                loss=row["config"]["ablation"],
                seed=row["config"]["seed"],
                teacher_weight=row["config"]["teacher_weight"],
                learning_rate=row["config"]["learning_rate"],
                validation_snr_db=pool["snr_db"],
                input_snr_db=pool["input_snr_db"],
                frontal_snr_db=pool["regions"]["frontal"]["snr_db"],
                nonfrontal_snr_db=pool["regions"]["nonfrontal"]["snr_db"],
                preservation_passed=row["preservation_passed"],
                target_reached_within_10_epochs=row["snr_target_reached_within_10_epochs"],
                stretch_25db_within_10_epochs=row["snr_25db_stretch_reached_within_10_epochs"],
            )
        )
    comparison.append(
        dict(
            stage="final-three-seed-selected",
            architecture=selected_config["architecture"],
            loss=selected_config["ablation"],
            seed=selected_seed,
            teacher_weight=selected_config["teacher_weight"],
            learning_rate=selected_config["learning_rate"],
            validation_snr_db=_record_snr(klados_final),
            input_snr_db=klados_final["pools"]["klados:paired"]["input_snr_db"],
            frontal_snr_db=klados_final["pools"]["klados:paired"]["regions"]["frontal"]["snr_db"],
            nonfrontal_snr_db=klados_final["pools"]["klados:paired"]["regions"]["nonfrontal"][
                "snr_db"
            ],
            preservation_passed=klados_final["preservation_passed"],
            target_reached_within_10_epochs=selected_final["snr_target_reached_within_10_epochs"],
            stretch_25db_within_10_epochs=selected_final[
                "snr_25db_stretch_reached_within_10_epochs"
            ],
        )
    )
    with (output / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    summary = dict(
        status="completed",
        selected_architecture=selected_config["architecture"],
        selected_loss=selected_config["ablation"],
        selected_seed=selected_seed,
        qualified=qualified,
        klados_20db_goal_achieved=klados_20db_goal_achieved,
        qualification_scope="Engineering gates on development-exposed Klados validation and frozen OSF validation; not independent confirmation.",
        target_snr_db=20.0,
        stretch_snr_db=25.0,
        target_reached_within_10_epochs=any(
            row["snr_target_reached_within_10_epochs"] for row in candidates
        ),
        goal_snr_and_preservation_reached_within_10_epochs=any(
            row["goal_snr_and_preservation_reached_within_10_epochs"] for row in candidates
        ),
        stretch_reached_within_10_epochs=(
            selected_final["snr_25db_stretch_reached_within_10_epochs"]
        ),
        klados_validation=klados_final,
        osf_validation=osf_result,
        osf_19_channel_audit=osf_channel_audit,
        osf_controlled_snr_improved=osf_controlled_improved,
        finalist_summaries=[
            dict(
                seed=r["config"]["seed"],
                snr_db=_record_snr(r),
                preservation_passed=r["preservation_passed"],
                epochs=r["training_epochs_completed"],
            )
            for r in finalists
        ],
        candidate_count=len(candidates),
        teacher_quality_training_snr_db=teacher_quality,
        teacher_preservation_qualified=False,
        osf_native_reference_snr_db=None,
        latency="Separate local streaming/UI validation required",
        wall_seconds=time.monotonic() - started,
        limitations=[
            "Klados split has prior development exposure.",
            "Teacher outputs are unqualified pseudo-targets and remain downweighted by per-channel clean-target error.",
            "OSF native EEG has no paired-clean ground truth; native rows have no reconstruction SNR.",
            "Probe and clean-input checks are engineering preservation proxies, not biological neural-loss certification.",
        ],
    )
    save_json(output / "summary.json", json_safe(summary))
    event(
        output,
        event="teacher_student_campaign_complete",
        qualified=summary["qualified"],
        selected_architecture=summary["selected_architecture"],
        selected_loss=summary["selected_loss"],
        selected_seed=summary["selected_seed"],
        klados_validation_snr_db=_record_snr(klados_final),
        osf_controlled_pools=list(osf_result["pools"]),
        target_reached_within_10_epochs=summary["target_reached_within_10_epochs"],
    )
    print(
        f"CAMPAIGN_COMPLETE qualified={summary['qualified']} "
        f"klados_validation_snr_db={_record_snr(klados_final):.4f} "
        f"osf_rows={osf_channel_audit['rows']} osf_channels=19",
        flush=True,
    )
    return summary
