"""Budgeted spatial-input/auxiliary-label repair with useful-benefit selection.

This is a prospectively configured new experiment, not a rewrite of the failed
parent. Retention gates are unchanged. Confirmation is opened only after frozen
validation selection. No native pseudo-clean targets or input EOG are introduced.
"""

from __future__ import annotations
import copy, json, random, time
from pathlib import Path
import numpy as np
import torch
from ..data import save_json, sha256
from ..campaign_contracts import event, json_safe, atomic_npz
from .models import build_model
from .losses import RetentionLoss
from .training import load_rows, update, assess, checkpoint
from .protocol import validate_index


def useful_result(result, policy):
    """All preservation gates and prospective minimum artifact benefit must pass."""
    if not result.get("preservation_passed"):
        return False
    pools = result.get("pools", {})
    paired = pools.get("klados:paired")
    if paired is None:
        return False
    if not all(np.isfinite(paired.get(k, float("nan"))) for k in ("snr_db", "input_snr_db")):
        return False
    if paired["snr_db"] < policy["minimum_klados_snr_db"]:
        return False
    if paired["snr_db"] - paired["input_snr_db"] < policy["minimum_klados_improvement_db"]:
        return False
    required = (
        "osf:controlled",
        "osf:controlled_challenge",
        "lemon:controlled",
        "lemon:controlled_challenge",
    )
    if any(
        k not in pools
        or not all(
            np.isfinite(pools[k].get(field, float("nan"))) for field in ("snr_db", "input_snr_db")
        )
        or pools[k]["snr_db"] - pools[k]["input_snr_db"]
        < policy["minimum_controlled_improvement_db"]
        for k in required
    ):
        return False
    latency = result.get("cpu_packet_latency_ms")
    return bool(
        latency is not None and np.isfinite(latency) and latency <= policy["maximum_cpu_packet_ms"]
    )


def _log_validation(output, candidate, step, result, policy):
    paired = result["pools"]["klados:paired"]
    records = [r for r in result["records"] if r["kind"] != "native_observation"]
    event(
        output,
        event="repair_validation",
        candidate=candidate,
        step=int(step),
        snr_db=paired["snr_db"],
        frontal_db=paired["regions"]["frontal"]["snr_db"],
        nonfrontal_db=paired["regions"]["nonfrontal"]["snr_db"],
        retention_passed=result["preservation_passed"],
        useful_and_safe=useful_result(result, policy),
        worst_clean_modification=max(
            r["preservation"]["relative_rms_modification"] for r in records
        ),
        worst_probe_nrmse=max(
            p["nrmse"] for r in records for p in r["probes"] if p["nrmse"] is not None
        ),
    )


@torch.no_grad()
def _save_klados_waveforms(model, rows, device, directory, deadline):
    """Persist all 24 paired validation windows per milestone, not native targets."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    states = {}
    index = []
    for row in rows:
        if row["domain"] != "klados" or row["kind"] != "paired":
            continue
        if time.monotonic() >= deadline:
            raise TimeoutError("Waveform export exceeded candidate budget")
        a = row["arrays"]
        x = torch.as_tensor(a["x"][None], device=device)
        mask = torch.as_tensor(a["mask"][None], device=device)
        previous = states.get(row["record"])
        if previous is None:
            y, state = model.step(x, None, mask)
            y = y[0, :, 512:]
        else:
            y, state = model.step(x[:, :, 512:], previous, mask)
            y = y[0]
        states[row["record"]] = state
        number = len(index)
        atomic_npz(directory / f"{number:05d}.npz", dict(**a, prediction=y.cpu().numpy()))
        index.append({k: v for k, v in row.items() if k != "arrays"})
    save_json(directory / "index.json", json_safe(index))


def train_candidate(
    rows,
    validation,
    configuration,
    output,
    device,
    milestones,
    deadline,
    provenance,
    policy,
    validation_reserve,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(configuration["seed"])
    np.random.seed(configuration["seed"])
    torch.manual_seed(configuration["seed"])
    model = build_model(
        configuration["architecture"],
        features=configuration["features"],
        hidden=configuration["hidden"],
    ).to(device)
    criterion = RetentionLoss(ablation="full").to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=policy["learning_rate"], weight_decay=policy["weight_decay"]
    )
    pool = [torch.as_tensor(r["arrays"]["target"]) for r in rows if r["reference_qualified"]]
    groups = {}
    for row in rows:
        groups.setdefault(row["domain"], {}).setdefault(row["record"], []).append(row)
    progress = []
    best = None
    step = 0
    started = time.monotonic()
    complete = True
    name = output.name
    event(
        output,
        event="repair_candidate_started",
        candidate=name,
        config=configuration,
        requested_updates=milestones[-1],
    )
    for milestone in milestones:
        while step < milestone:
            if time.monotonic() >= deadline - validation_reserve:
                complete = False
                break
            batch = []
            for _ in range(policy["batch_size"]):
                domain = random.choice(list(groups))
                record = random.choice(list(groups[domain]))
                batch.append(random.choice(groups[domain][record]))
            losses = update(
                model,
                criterion,
                optimizer,
                batch,
                device,
                step,
                pool,
                configuration["auxiliary_eog_weight"],
            )
            step += 1
            if step % 50 == 0:
                event(
                    output,
                    event="student_update",
                    candidate=name,
                    step=step,
                    elapsed_seconds=time.monotonic() - started,
                    **losses,
                )
            if step % 500 == 0:
                checkpoint(output / "latest.pt", model, optimizer, step, configuration, provenance)
        checkpoint(output / "latest.pt", model, optimizer, step, configuration, provenance)
        if not complete:
            break
        try:
            result = assess(
                model, validation, device, output, f"validation-{step}", deadline=deadline
            )
        except TimeoutError:
            complete = False
            break
        result.update(
            config=configuration,
            updates=step,
            parameters=sum(p.numel() for p in model.parameters()),
            matched_updates_completed=step == milestones[-1],
            seconds=time.monotonic() - started,
        )
        save_json(output / f"validation-{step}.json", json_safe(result))
        _log_validation(output, name, step, result, policy)
        _save_klados_waveforms(
            model, validation, device, output / f"validation-{step}-waveforms", deadline
        )
        progress.append(result)
        if useful_result(result, policy) and (
            best is None
            or result["pools"]["klados:paired"]["snr_db"] > best["pools"]["klados:paired"]["snr_db"]
        ):
            checkpoint(
                output / "qualified-best.pt", model, optimizer, step, configuration, provenance
            )
            best = result
    summary = dict(
        config=configuration,
        complete=complete,
        requested_updates=milestones[-1],
        updates=step,
        selected_validation=best,
        validation_milestones=progress,
        seconds=time.monotonic() - started,
    )
    save_json(output / "summary.json", json_safe(summary))
    return summary


def _milestones(proposed, maximum):
    return sorted(set([int(x) for x in proposed if x <= maximum] + [int(maximum)]))


def _export_replay(rows, output):
    paired = [r for r in rows if r["domain"] == "klados" and r["kind"] == "paired"]
    record = paired[0]["record"]
    ordered = sorted([r for r in paired if r["record"] == record], key=lambda r: r["start"])
    arrays = {
        name: np.concatenate(
            [ordered[0]["arrays"][name][:, :512]] + [r["arrays"][name][:, 512:] for r in ordered],
            axis=-1,
        )
        for name in ("x", "target")
    }
    atomic_npz(
        output / "ui_replay.npz",
        dict(
            **arrays,
            sample_rate=np.array(200),
            reference_kind=np.array("paired"),
            domain=np.array("klados"),
        ),
    )


def _run(prepared, output, policy, spec):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA training device required")
    if (
        policy["prior_runtime_and_startup_reserve_seconds"] + policy["notebook_limit_seconds"]
        > policy["total_experiment_cap_seconds"]
    ):
        raise ValueError("Combined experiment budget exceeded")
    deadline = started + policy["remaining_seconds"]
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    validation_deadline = deadline - policy["confirmation_seconds"]
    teacher = json.loads((prepared / "teacher_validation.json").read_text())
    assert teacher["execution_complete"]
    coverage = validate_index(prepared, Path(__file__).resolve().parents[3])
    save_json(output / "cohort_coverage.json", coverage)
    provenance = dict(
        source_bundle_sha256=spec["source_bundle_sha256"],
        dataset_index_sha256=sha256(prepared / "dataset_index.json"),
    )
    rows = load_rows(prepared, "train")
    validation = load_rows(prepared, "val")
    environment = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0),
        visible_devices=1,
        active_devices=[0],
        configuration=policy,
        source=provenance,
        pseudotargets_used=False,
        preparation_reused=True,
    )
    save_json(output / "environment.json", json_safe(environment))
    save_json(output / "configuration.json", policy)
    pool = [torch.as_tensor(r["arrays"]["target"]) for r in rows if r["reference_qualified"]]
    benchmark = build_model(policy["architecture"]).to(device)
    optimizer = torch.optim.AdamW(benchmark.parameters(), lr=0.001)
    criterion = RetentionLoss().to(device)
    for i in range(2):
        update(
            benchmark,
            criterion,
            optimizer,
            rows[:8],
            device,
            i,
            pool,
            max(policy["auxiliary_weights"]),
        )
    torch.cuda.synchronize()
    tick = time.monotonic()
    for i in range(3):
        update(
            benchmark,
            criterion,
            optimizer,
            rows[:8],
            device,
            i,
            pool,
            max(policy["auxiliary_weights"]),
        )
    torch.cuda.synchronize()
    update_seconds = (time.monotonic() - tick) / 3
    del benchmark, optimizer
    torch.cuda.empty_cache()
    # Fresh zero-head control, not the timing model after its optimizer steps.
    baseline_model = build_model(policy["architecture"]).to(device)
    tick = time.monotonic()
    baseline = assess(
        baseline_model, validation, device, output, "identity-control", deadline=validation_deadline
    )
    validation_seconds = (time.monotonic() - tick) * 1.5
    del baseline_model
    torch.cuda.empty_cache()
    arms = len(policy["auxiliary_weights"])
    train_seconds = (
        policy["pilot_seconds"] - arms * len(policy["pilot_milestones"]) * validation_seconds
    )
    target = min(
        policy["pilot_milestones"][-1], int(max(0, train_seconds) * 0.75 / (arms * update_seconds))
    )
    if target < policy["pilot_milestones"][0]:
        return dict(
            status="pilot_preflight_budget_insufficient",
            qualified=False,
            target_achieved=False,
            update_seconds=update_seconds,
            validation_reserve_seconds=validation_seconds,
        )
    milestones = _milestones(policy["pilot_milestones"], target)
    save_json(
        output / "preflight.json",
        dict(
            update_seconds=update_seconds,
            validation_reserve_seconds=validation_seconds,
            matched_updates=target,
            milestones=milestones,
            measured=True,
        ),
    )
    pilots = []
    pilot_deadline = min(validation_deadline, time.monotonic() + policy["pilot_seconds"])
    for weight in policy["auxiliary_weights"]:
        config = dict(
            architecture=policy["architecture"],
            features=policy["features"],
            hidden=policy["hidden"],
            ablation="full",
            auxiliary_eog_weight=weight,
            seed=policy["seed"],
        )
        arm = f"spatial-aux-{weight:g}"
        result = train_candidate(
            rows,
            validation,
            config,
            output / "screens" / arm,
            device,
            milestones,
            min(pilot_deadline, time.monotonic() + policy["pilot_seconds"] / arms),
            provenance,
            policy,
            validation_seconds,
        )
        pilots.append(result)
    save_json(output / "pilot_comparison.json", json_safe(pilots))
    eligible = [r for r in pilots if r["complete"] and r["selected_validation"] is not None]
    if not all(r["complete"] for r in pilots) or not eligible:
        return dict(
            status="no_useful_preserved_pilot",
            qualified=False,
            target_achieved=False,
            pilot_complete=all(r["complete"] for r in pilots),
            pilots=pilots,
        )
    chosen = max(
        eligible, key=lambda r: r["selected_validation"]["pools"]["klados:paired"]["snr_db"]
    )["config"]
    usable = (
        policy["finalist_seconds"] - 3 * len(policy["finalist_milestones"]) * validation_seconds
    )
    target = min(
        policy["finalist_milestones"][-1], int(max(0, usable) * 0.75 / (3 * update_seconds))
    )
    if target < policy["finalist_milestones"][0]:
        return dict(status="finalist_budget_insufficient", qualified=False, target_achieved=False)
    milestones = _milestones(policy["finalist_milestones"], target)
    finalists = []
    for seed in policy["finalist_seeds"]:
        config = dict(chosen, seed=seed)
        result = train_candidate(
            rows,
            validation,
            config,
            output / "finalists" / str(seed),
            device,
            milestones,
            min(validation_deadline, time.monotonic() + policy["finalist_seconds"] / 3),
            provenance,
            policy,
            validation_seconds,
        )
        finalists.append(result)
    save_json(output / "finalist_comparison.json", json_safe(finalists))
    safe = [r for r in finalists if r["complete"] and r["selected_validation"] is not None]
    if not all(r["complete"] for r in finalists) or not safe:
        return dict(
            status="no_useful_preserved_finalist",
            qualified=False,
            target_achieved=False,
            finalists=finalists,
        )
    best = max(safe, key=lambda r: r["selected_validation"]["pools"]["klados:paired"]["snr_db"])
    seed = best["config"]["seed"]
    save_json(
        output / "selection.json",
        json_safe(
            dict(
                qualified_validation=True,
                selected_config=best["config"],
                selected_updates=best["selected_validation"]["updates"],
                test_loaded=False,
                validation_qualified_seeds=[r["config"]["seed"] for r in safe],
            )
        ),
    )
    # Freeze chosen seed before opening confirmation. Failed validation seeds are
    # explicitly not claimed qualified; all three trained seeds are reported.
    confirmation_rows = load_rows(prepared, "test", True)
    confirmation = {}
    save_json(
        output / "selection.json",
        json_safe(
            dict(
                qualified_validation=True,
                selected_config=best["config"],
                selected_updates=best["selected_validation"]["updates"],
                test_loaded=True,
                confirmation_complete=False,
            )
        ),
    )
    order = [best] + [r for r in finalists if r is not best]
    selected_payload = None
    for candidate in order:
        current_seed = candidate["config"]["seed"]
        directory = output / "finalists" / str(current_seed)
        selected = (
            directory / "qualified-best.pt"
            if candidate["selected_validation"] is not None
            else directory / "latest.pt"
        )
        payload = torch.load(selected, map_location=device, weights_only=False)
        model = build_model(candidate["config"]["architecture"], features=64, hidden=64).to(device)
        model.load_state_dict(payload["model"])
        result = assess(
            model,
            confirmation_rows,
            device,
            output,
            f"test-seed-{current_seed}",
            probe_full=True,
            save_arrays=current_seed == seed,
            deadline=deadline,
        )
        confirmation[str(current_seed)] = result
        if current_seed == seed:
            # Validation benefit margin has served selection; confirmation keeps
            # the same useful-benefit and preservation rules prospectively.
            qualified = useful_result(result, policy)
            selected_payload = dict(
                model={k: v.cpu().clone() for k, v in model.state_dict().items()},
                config=best["config"],
                qualified=qualified,
                source=provenance,
            )
        del model
        torch.cuda.empty_cache()
    score = confirmation[str(seed)]["pools"]["klados:paired"]["snr_db"]
    torch.save(selected_payload, output / "selected_student.pt")
    _export_replay(confirmation_rows, output)
    save_json(
        output / "selection.json",
        json_safe(
            dict(
                qualified_validation=True,
                selected_config=best["config"],
                selected_updates=best["selected_validation"]["updates"],
                test_loaded=True,
                confirmation_complete=True,
                selected_test_qualified=qualified,
            )
        ),
    )
    return dict(
        status="completed",
        qualified=qualified,
        target_achieved=qualified and score >= policy["target_pooled_snr_db"],
        test_pooled_klados_snr_db=score,
        validation_selected_seed=seed,
        test=confirmation[str(seed)],
        three_seed_confirmation=confirmation,
        training_and_evaluation_wall_seconds=time.monotonic() - started,
        gpu_allocation_seconds=None,
        limitation="Klados development-exposed; native preservation proxies and signal probes are engineering checks, not biological certification",
    )


def run(prepared, output, policy, spec):
    try:
        return _run(Path(prepared), Path(output), policy, spec)
    except TimeoutError as error:
        # A partial evaluation is never promoted to a qualified complete campaign.
        return dict(
            status="budget_exhausted_incomplete",
            qualified=False,
            target_achieved=False,
            reason=str(error),
            selected_checkpoint_exported=False,
        )
