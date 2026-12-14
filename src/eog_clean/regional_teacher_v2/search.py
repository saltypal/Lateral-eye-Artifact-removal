"""Budget-admitted, record-isolated frontal search. No final-test access.

Screening is deliberately not qualification. Checkpoints contain optimizer and RNG
state; no partial fold or failed preservation measurement becomes an Optuna value.
"""

from __future__ import annotations

import copy
import csv
import json
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..campaign_contracts import event, identity, json_safe
from ..data import save_json
from ..historical_model import EOGContextGainStudent
from .frontal import DecompositionCache, load_klados, region, tensor
from .loss import LeanObjective, lean_terms
from .metrics import (
    correlation_summary,
    pooled_snr_db,
    preservation_metrics,
    probe_response_metrics,
    qualification_gates,
)
from .model import ModeTeacher, features
from .protocol import fit_ocular_subspace, nested_folds, off_ocular_probe


class BudgetExhausted(RuntimeError):
    pass


class ProfileDecompositionFailure(RuntimeError):
    """A deterministic solver failure precedes all neural recipe decisions."""

    def __init__(self, profile, branch, row, error):
        super().__init__(str(error))
        self.evidence = dict(
            profile=list(profile),
            branch=branch,
            record=str(row["record"]),
            start=row["start"],
            error=str(error),
        )


def _decompose(cache, values, profile, branch, row):
    try:
        return cache.get(values, profile, branch)
    except RuntimeError as exc:
        # Contract/corruption errors must not be mistaken for an infeasible
        # profile. Only the explicit convergence rejection is recipe independent.
        if str(exc).startswith("Unconverged VMD cannot qualify:"):
            raise ProfileDecompositionFailure(profile, branch, row, exc) from exc
        raise


class Budget:
    def __init__(self, start, seconds, reserve_fraction=0.4):
        self.start, self.seconds = start, seconds
        self.screen_seconds = seconds * (1 - reserve_fraction)

    def remaining(self, screening=False):
        return (self.screen_seconds if screening else self.seconds) - (
            time.monotonic() - self.start
        )

    def require(self, estimate=0.0, screening=False):
        if not math.isfinite(estimate) or self.remaining(screening) < estimate:
            raise BudgetExhausted("Complete operation does not fit remaining budget")


def remaining_allocation_budgets(start, seconds, reserve_fraction):
    """Keep the original deadline; reserve a share of time that still exists.

    A failure retry has already consumed part of the campaign. Reserving a share
    of the original allocation again would strand otherwise usable time.
    """
    if not 0 <= reserve_fraction < 1:
        raise ValueError("Invalid finalist reserve fraction")
    budget = Budget(start, seconds, 0.0)
    budget.require()
    reserved = reserve_fraction * budget.remaining()
    budget.screen_seconds = seconds - reserved
    return budget, Budget(start, budget.screen_seconds, 0.0)


def write_trials_csv(study, path):
    """Persist Optuna bookkeeping without importing optional dataframe backends."""
    rows = []
    for trial in study.trials:
        row = dict(
            number=trial.number,
            value=trial.value,
            state=trial.state.name,
            datetime_start=trial.datetime_start,
            datetime_complete=trial.datetime_complete,
            duration=trial.duration,
        )
        for prefix, values in (("params", trial.params), ("user_attrs", trial.user_attrs)):
            for key, value in values.items():
                row[prefix + "_" + key] = (
                    json.dumps(json_safe(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
        rows.append(row)
    fields = ["number", "value", "state", "datetime_start", "datetime_complete", "duration"]
    fields += sorted(set().union(*(set(row) for row in rows)) - set(fields)) if rows else []
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def estimate_trial_seconds(preflight, config, windows=111, profile=None):
    """Conservative cold-cache complete-CV bound, including changed-input probes.

    Timings are three VMD branches for ONE window and one single-window step.
    Do not assume branch caching across folds: each fold owns its probe basis.
    """
    timings = preflight.get("timings", [])
    if len(timings) != len(config["profiles"]):
        raise ValueError("Complete per-profile timings required")
    folds = config["outer_folds"]
    epochs = config["maximum_epochs"]
    bounds = []
    for row in timings:
        if profile is not None and (int(row["K"]), float(row["alpha"])) != tuple(profile):
            continue
        cache = float(row["three_branch_cache_seconds"])
        step = float(row["optimizer_step_seconds"])
        if min(cache, step) <= 0 or not np.isfinite([cache, step]).all():
            raise ValueError("Finite positive timing required")
        if "optimizer_batch8_step_seconds" in row:
            batch_step = float(row["optimizer_batch8_step_seconds"])
            if batch_step <= 0 or not np.isfinite(batch_step):
                raise ValueError("Invalid measured batch-eight timing")
            records = math.ceil(windows / 3)
            cal_windows = 3 * int(config.get("inner_calibration_records", 5))
            fit_windows = 3 * (records - records // folds) - cal_windows
            batches = math.ceil(fit_windows / 8)
            forward_seconds = step / 3
            # Entire dataset gets dirty/clean/changed-input modes per fold.
            # Calibrating eight hard offsets uses three forwards per window.
            inference_forwards = (
                epochs * cal_windows + 8 * cal_windows * 3 + 3 * math.ceil(records / folds) * 3
            )
            bounds.append(
                2
                * folds
                * (
                    windows * cache
                    + epochs * batches * batch_step
                    + inference_forwards * forward_seconds
                )
            )
            continue
        # Four branches for fit examples, identity+probe checks on holdouts;
        # safety factor covers I/O, metrics, calibration and minibatch overhead.
        bounds.append(2 * folds * windows * (2 * cache + epochs * step))
    if not bounds:
        raise ValueError("No timing for selected trial profile")
    return max(bounds)


def _set_gate(model, hard, offset=0.0):
    if isinstance(model, EOGContextGainStudent):
        model.inference_gate_mode = "hard" if hard else "soft"
        model.inference_gate_offset = float(offset)
    else:
        model.hard_gate, model.gate_offset = hard, float(offset)


def _forward(model, x, modes, eyes):
    if isinstance(model, EOGContextGainStudent):
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        # Frozen frontal adapter uses region code 3 (not a fabricated region 0).
        regions = torch.full(x.shape[:2], 3, dtype=torch.long, device=x.device)
        return model(x, modes, eyes, mask, regions)["cleaned"]
    return model(x, modes, eyes)["cleaned"]


def make_model(recipe, seed):
    torch.manual_seed(seed)
    if recipe["architecture"] == "historical":
        if recipe["profile"] != [3, 2000]:
            raise ValueError("Historical 17-feature adapter requires K=3 alpha=2000")
        return EOGContextGainStudent()
    return ModeTeacher(
        hidden=tuple(recipe["hidden"]),
        k=recipe["profile"][0],
        architecture="flat" if recipe["architecture"] == "flat" else "encoder",
        mask_modes=recipe["architecture"] == "mode_masked",
    )


def make_probe(reference, basis, seed, band=(8, 12), amplitude=0.05, family="snippet"):
    """Training-reference snippet or synthetic packet, projected off fit ocular axes."""
    rng = np.random.default_rng(seed)
    reference = np.asarray(reference, dtype=np.float64)
    length = reference.shape[-1]
    hz = np.fft.rfftfreq(length, 1 / 200.0)
    if family == "snippet":
        wave = np.roll(reference, int(rng.integers(length)), axis=-1)
    elif family == "packet":
        t = np.arange(length) / 200.0
        center = rng.uniform(0.25, 0.75) * t[-1]
        frequency = rng.uniform(*band)
        wave = (
            rng.normal(size=(len(reference), 1))
            * np.sin(2 * np.pi * frequency * t + rng.uniform(0, 2 * np.pi))
            * np.exp(-0.5 * ((t - center) / 0.35) ** 2)
        )
    else:
        raise ValueError("Unknown probe family")
    keep = (hz >= band[0]) & (hz < band[1])
    wave = np.fft.irfft(np.fft.rfft(wave) * keep, n=length)
    wave = off_ocular_probe(wave, basis)
    rms = np.sqrt(np.mean(wave**2))
    if rms <= 1e-15:
        raise ValueError("Degenerate projected probe cannot qualify")
    return (wave * amplitude * np.sqrt(np.mean(reference**2)) / rms).astype(np.float32)


def _prepare(rows, fit_rows, basis, recipe, cache, config, budget, prefix):
    """Fit-only references; each actual waveform receives its own VMD identity."""
    result = []
    ids, profile = config["frontal_indices"], recipe["profile"]
    for index, row in enumerate(rows):
        budget.require()
        x, s, e = region(row, ids)
        reference = region(fit_rows[index % len(fit_rows)], ids)[1]
        probe_seed = int(
            identity(
                dict(
                    namespace=prefix,
                    fit=sorted({str(r["record"]) for r in fit_rows}),
                    index=index,
                    seed=config.get("seed", 42),
                )
            )[:16],
            16,
        )
        p = make_probe(
            reference,
            basis,
            probe_seed,
            band=((0.5, 4), (4, 8), (8, 12), (12, 30), (30, 40))[index % 5],
            amplitude=(0.02, 0.05, 0.10)[(index // 5) % 3],
            family="snippet" if (index // 15) % 2 == 0 else "packet",
        )
        # Scale known probe relative to the target amplitude for this window.
        p *= np.sqrt(np.mean(s * s)) / max(np.sqrt(np.mean(reference * reference)), 1e-30)
        m, _ = _decompose(cache, x, profile, "dirty", row)
        cm, _ = _decompose(cache, s, profile, "clean", row)
        if hasattr(cache, "audit"):
            cache.audit(x, m, e, profile, "dirty", row["record"], row["start"])
            cache.audit(s, cm, e, profile, "clean", row["record"], row["start"])
        pm, _ = _decompose(cache, x + p, profile, prefix + "_probe", row)
        result.append(
            dict(
                record=str(row["record"]), start=row["start"], x=x, s=s, e=e, m=m, cm=cm, p=p, pm=pm
            )
        )
    return result


def _batch(rows):
    return {
        key: tensor([row[key] for row in rows]) for key in ("x", "s", "e", "m", "cm", "p", "pm")
    }


def _checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def fit_fold(
    fit_rows, calibration_rows, recipe, cache, config, budget, output, seed, fixed_epochs=False
):
    """No score rows accepted by this API. Calibration changes no learned weight."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    event_output = cache.output.parent if hasattr(cache, "output") else output
    fit_ids = {str(r["record"]) for r in fit_rows}
    cal_ids = {str(r["record"]) for r in calibration_rows}
    if not fit_ids or not cal_ids or fit_ids & cal_ids:
        raise ValueError("Fit and calibration recording sets must be nonempty and disjoint")
    ids = config["frontal_indices"]
    basis = fit_ocular_subspace([region(r, ids)[0] - region(r, ids)[1] for r in fit_rows])
    bound = identity(
        dict(
            recipe=recipe,
            fit=sorted(fit_ids),
            calibration=sorted(cal_ids),
            seed=seed,
            source=cache.source_sha,
            config=config,
            fixed_epochs=bool(fixed_epochs),
            rows=[(r["record"], r["start"], r.get("sha256")) for r in fit_rows + calibration_rows],
        )
    )
    save_json(
        output / "fit_contract.json",
        dict(
            identity=bound,
            fit=sorted(fit_ids),
            calibration=sorted(cal_ids),
            ocular_basis_fit_records=sorted(fit_ids),
            probe_reference_records=sorted(fit_ids),
            recipe=recipe,
        ),
    )
    np.save(output / "ocular_basis.npy", basis)
    train = _prepare(fit_rows, fit_rows, basis, recipe, cache, config, budget, "fit")
    calibration = _prepare(
        calibration_rows, fit_rows, basis, recipe, cache, config, budget, "calibration"
    )
    model = make_model(recipe, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["learning_rate"], weight_decay=config["weight_decay"]
    )
    objective = LeanObjective(
        adaptive=recipe["loss"] == "adaptive",
        normalize_preservation=recipe["loss"] == "preservation_normalized",
    )
    rng = np.random.default_rng(seed)
    best = float("inf")
    best_state = None
    stale = 0
    first_epoch = 0
    checkpoint = output / "resume.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["identity"] != bound:
            raise ValueError("Checkpoint contract drift")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        objective.__dict__.update(state["objective"])
        best, best_state, stale, first_epoch = (
            state["best"],
            state["best_state"],
            state["stale"],
            state["epoch"] + 1,
        )
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if stale >= config["patience"] and not fixed_epochs:
            first_epoch = config["maximum_epochs"]
    completed_epochs = first_epoch
    for epoch in range(first_epoch, config["maximum_epochs"]):
        budget.require()
        epoch_started = time.monotonic()
        epoch_terms = []
        _set_gate(model, False)
        model.train()
        for indices in np.array_split(
            rng.permutation(len(train)), max(1, math.ceil(len(train) / config["batch_size"]))
        ):
            budget.require()
            b = _batch([train[i] for i in indices])
            optimizer.zero_grad()
            y = _forward(model, b["x"], b["m"], b["e"])
            z = _forward(model, b["s"], b["cm"], b["e"])
            # Exactly ceil(B/4) probe examples; no gradients through unrelated data.
            count = max(1, math.ceil(len(indices) / 4))
            py = _forward(model, b["x"][:count] + b["p"][:count], b["pm"][:count], b["e"][:count])
            terms = lean_terms(y, b["s"], b["e"], z, py, y[:count], b["p"][:count])
            loss = objective(terms)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            if epoch == first_epoch and not (output / "optimizer_started.json").exists():
                save_json(
                    output / "optimizer_started.json",
                    dict(seed=seed, epoch=epoch, recipe=recipe, optimizer_step_completed=True),
                )
                event(
                    event_output,
                    event="frontal_optimizer_started",
                    fit=(
                        str(output.relative_to(event_output))
                        if output.is_relative_to(event_output)
                        else str(output)
                    ),
                    seed=seed,
                    K=recipe["profile"][0],
                    alpha=recipe["profile"][1],
                    architecture=recipe["architecture"],
                )
            epoch_terms.append(
                {
                    **{key: float(value.detach()) for key, value in terms.items()},
                    "objective": float(loss.detach()),
                }
            )
        model.eval()
        with torch.no_grad():
            signal, error = 0.0, 0.0
            for row in calibration:
                b = _batch([row])
                y = _forward(model, b["x"], b["m"], b["e"])
                signal += float(b["s"].square().sum())
                error += float((y - b["s"]).square().sum())
        score = error / max(signal, 1e-30)
        if epoch == first_epoch or (epoch + 1) % 10 == 0:
            event(
                event_output,
                event="frontal_training_epoch",
                seed=seed,
                K=recipe["profile"][0],
                alpha=recipe["profile"][1],
                architecture=recipe["architecture"],
                epoch=epoch + 1,
                calibration_nmse=score,
                calibration_snr_db=-10 * np.log10(score) if score > 0 else None,
                epoch_seconds=time.monotonic() - epoch_started,
                last_batch_loss_components={
                    key: float(value.detach()) for key, value in terms.items()
                },
            )
        if fixed_epochs:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        elif score < best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        epoch_row = dict(
            epoch=epoch,
            calibration_nmse=score,
            elapsed_seconds=time.monotonic() - epoch_started,
            **{key: float(np.mean([row[key] for row in epoch_terms])) for key in epoch_terms[0]},
        )
        epoch_path = output / "epochs.csv"
        new_table = not epoch_path.exists()
        with epoch_path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(epoch_row))
            if new_table:
                writer.writeheader()
            writer.writerow(epoch_row)
        _checkpoint(
            checkpoint,
            dict(
                identity=bound,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                objective=objective.__dict__,
                epoch=epoch,
                best=best,
                best_state=best_state,
                stale=stale,
                numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                python_rng=random.getstate(),
            ),
        )
        completed_epochs = epoch + 1
        if stale >= config["patience"] and not fixed_epochs:
            break
    if fixed_epochs and completed_epochs < int(config["maximum_epochs"]):
        raise RuntimeError("Fixed-epoch fit ended before requested epoch count")
    if best_state is None:
        raise ValueError("Fit produced no finite checkpoint")
    model.load_state_dict(best_state)
    # Calibrate the actual deployed hard gate using only the inner calibration.
    choices = []
    for offset in (-0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4, 1.0):
        budget.require()
        _set_gate(model, True, offset)
        report = evaluate(model, calibration, budget)
        choices.append(
            (
                not report["qualified"],
                report["error_energy"] / max(report["signal_energy"], 1e-30),
                offset,
                report,
            )
        )
    chosen = min(choices, key=lambda value: value[:3])
    _set_gate(model, True, chosen[2])
    _checkpoint(
        output / "fitted.pt",
        dict(
            identity=bound,
            model=model.state_dict(),
            recipe=recipe,
            seed=seed,
            gate_offset=chosen[2],
            hard_gate=True,
        ),
    )
    save_json(
        output / "calibration.json",
        json_safe(
            dict(
                choices=[dict(offset=c[2], report=c[3]) for c in choices],
                chosen_offset=chosen[2],
                qualified=chosen[3]["qualified"],
                improves_identity=chosen[3]["improves_identity"],
                changed_windows=chosen[3]["changed_windows"],
                identity_fallback=chosen[3]["changed_windows"] == 0,
            )
        ),
    )
    return model, basis


def run_direct(prepared, output, config, run_spec, notebook_start):
    """One fixed K=3/alpha=2000 V2 fit; final epoch is scored, no folds/search.

    Training uses 32 of the 37 designated training recordings. Five distinct
    training recordings calibrate the deployment gate. The existing eight
    validation recordings are opened only after the recipe and seed are fixed.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    seconds = float(config["budget"]["frontal_cpu_seconds"])
    budget = Budget(started, seconds, 0.0)
    train = load_klados(prepared, config, "train")
    train_ids = sorted({str(row["record"]) for row in train})
    rng = np.random.default_rng(int(config.get("seed", 42)))
    shuffled = np.asarray(train_ids, dtype=object)[rng.permutation(len(train_ids))].tolist()
    calibration_ids = sorted(shuffled[: int(config.get("direct_calibration_records", 5))])
    fit_ids = sorted(set(train_ids) - set(calibration_ids))
    if len(fit_ids) != 32 or len(calibration_ids) != 5 or set(fit_ids) & set(calibration_ids):
        raise ValueError("Expected disjoint 32-fit/5-calibration recording split")
    fit_rows = [r for r in train if str(r["record"]) in set(fit_ids)]
    calibration_rows = [r for r in train if str(r["record"]) in set(calibration_ids)]
    recipe = dict(
        profile=[3, 2000],
        hidden=[48, 32],
        learning_rate=0.001,
        loss="preservation_normalized",
        architecture="encoder",
        training_epochs=int(config.get("maximum_epochs", 100)),
        selection="final epoch; no early stopping or best-epoch selection",
    )
    seed = int(config.get("seed", 42))
    save_json(
        output / "direct_protocol.json",
        dict(
            status="started",
            recipe=recipe,
            seed=seed,
            fit_records=fit_ids,
            calibration_records=calibration_ids,
            validation_records=sorted(
                {str(r["record"]) for r in load_klados(prepared, config, "val")}
            ),
            final_test_accessed=False,
            preclean=False,
            training_target="paired clean Klados EEG",
            split="single fixed record split; no cross-validation",
            source_bundle_sha256=run_spec["source_bundle_sha256"],
        ),
    )
    event(
        output,
        event="direct_v2_started",
        K=3,
        alpha=2000,
        epochs=recipe["training_epochs"],
        fit_record_count=len(fit_ids),
        calibration_record_count=len(calibration_ids),
        preclean=False,
    )
    cache = DecompositionCache(output / "mode_cache", config, run_spec["source_bundle_sha256"])
    model, basis = fit_fold(
        fit_rows,
        calibration_rows,
        recipe,
        cache,
        config,
        budget,
        output / "direct_fit",
        seed,
        fixed_epochs=True,
    )
    save_json(
        output / "direct_protocol.json",
        dict(
            status="trained_final_epoch",
            recipe=recipe,
            seed=seed,
            fit_records=fit_ids,
            calibration_records=calibration_ids,
            final_test_accessed=False,
            preclean=False,
            source_bundle_sha256=run_spec["source_bundle_sha256"],
        ),
    )
    validation = load_klados(prepared, config, "val")
    prepared_validation = _prepare(
        validation, fit_rows, basis, recipe, cache, config, budget, "direct_validation"
    )
    report = evaluate(model, prepared_validation, budget)
    torch.save(
        dict(
            model=model.state_dict(),
            recipe=recipe,
            seed=seed,
            gate_offset=float(model.gate_offset),
            hard_gate=bool(model.hard_gate),
            fit_records=fit_ids,
            calibration_records=calibration_ids,
            source_bundle_sha256=run_spec["source_bundle_sha256"],
        ),
        output / "direct_v2_final.pt",
    )
    save_json(output / "direct_v2_validation.json", json_safe(report))
    result = dict(
        status="direct_v2_validation_complete",
        recipe=recipe,
        seed=seed,
        training_epochs_completed=int(config.get("maximum_epochs", 100)),
        frontal_validation_snr_db=report.get("pooled_snr_db"),
        preservation_qualified=report.get("qualified"),
        changed_windows=report.get("changed_windows"),
        improves_identity=report.get("improves_identity"),
        records=report.get("records"),
        elapsed_seconds=time.monotonic() - started,
        validation_exposure=True,
        final_test_accessed=False,
        limitation="Single development-exposed validation split; not independent generalization evidence",
    )
    save_json(output / "direct_v2_result.json", json_safe(result))
    event(
        output,
        event="direct_v2_validation_complete",
        frontal_validation_snr_db=result["frontal_validation_snr_db"],
        preservation_qualified=result["preservation_qualified"],
        changed_windows=result["changed_windows"],
        elapsed_seconds=result["elapsed_seconds"],
        final_test_accessed=False,
    )
    return result


def evaluate(model, rows, budget):
    """Record-pooled hard deployment metrics; any invalid preservation fails."""
    model.eval()
    groups = {}
    raw_error = 0.0
    changed_windows = 0
    with torch.no_grad():
        for row in rows:
            budget.require()
            b = _batch([row])
            y = _forward(model, b["x"], b["m"], b["e"])[0].numpy()
            z = _forward(model, b["s"], b["cm"], b["e"])[0].numpy()
            py = _forward(model, b["x"] + b["p"], b["pm"], b["e"])[0].numpy()
            raw_error += float(np.sum((np.asarray(row["x"], np.float64) - row["s"]) ** 2))
            changed_windows += int(np.any(y != row["x"]))
            groups.setdefault(row["record"], []).append((row, y, z, py))
    reports = []
    signal = error = 0.0
    for record, items in groups.items():
        cat = lambda key: np.concatenate([item[0][key] for item in items], axis=-1)
        x, s, e, p = map(cat, ("x", "s", "e", "p"))
        y, z, py = [np.concatenate([item[i] for item in items], axis=-1) for i in (1, 2, 3)]
        reconstruction = pooled_snr_db(s, y)
        signal += reconstruction["signal_energy"]
        error += reconstruction["error_energy"]
        preservation = preservation_metrics(s, z, x, y)
        probe = probe_response_metrics(y, py, p)
        gates = qualification_gates(preservation, probe)
        reports.append(
            dict(
                record=record,
                reconstruction=reconstruction,
                preservation=preservation,
                probe=probe,
                qualification=gates,
                correlations=correlation_summary(x, y, e[0], e[1], s),
            )
        )
    return dict(
        signal_energy=signal,
        error_energy=error,
        raw_error_energy=raw_error,
        changed_windows=changed_windows,
        improves_identity=bool(
            changed_windows and error < raw_error - 1e-12 * max(raw_error, 1e-30)
        ),
        qualified=bool(reports) and all(r["qualification"]["qualified"] for r in reports),
        pooled_snr_db=10 * np.log10(signal / error) if signal > 0 and error > 0 else None,
        records=reports,
        scope="screening clean-input and one projected probe per window; not independent qualification",
    )


def _gate_state(model, x, m, e):
    """Report deployed support with an explicit .02-wide boundary stratum."""
    with torch.no_grad():
        _, _, context, _, _ = features(tensor(x)[None], tensor(m)[None], tensor(e)[None])
        support = float(context.amax())
        offset = (
            model.inference_gate_offset
            if isinstance(model, EOGContextGainStudent)
            else model.gate_offset
        )
        threshold = float(0.1 + 0.8 * torch.sigmoid(model.threshold_logit)) + offset
    return (
        "boundary"
        if abs(support - threshold) <= 0.02
        else "active" if support >= threshold else "inactive"
    )


def qualify(model, rows, fit_rows, basis, recipe, cache, config, budget, seed, output):
    """Independent full family x band x amplitude probes on dirty AND clean.

    References and ocular axes come exclusively from fit rows. Stress probes
    retain ocular overlap and are reported separately from qualification gates.
    No missing/nonfinite measurement is omitted from qualification.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ids, profile = config["frontal_indices"], recipe["profile"]
    groups = {}
    strata = {name: 0 for name in ("active", "inactive", "boundary")}
    with torch.no_grad():
        for row in rows:
            budget.require()
            x, s, e = region(row, ids)
            m, _ = cache.get(x, profile, "dirty")
            cm, _ = cache.get(s, profile, "clean")
            y = _forward(model, tensor(x)[None], tensor(m)[None], tensor(e)[None])[0].numpy()
            z = _forward(model, tensor(s)[None], tensor(cm)[None], tensor(e)[None])[0].numpy()
            stratum = _gate_state(model, x, m, e)
            strata[stratum] += 1
            groups.setdefault(str(row["record"]), []).append(
                dict(x=x, s=s, e=e, y=y, z=z, stratum=stratum, start=row["start"])
            )
    record_reports = []
    signal = error = 0.0
    qualified = True
    specifications = [
        (family, tuple(band), amplitude)
        for family in ("snippet", "packet")
        for band in config["bands"]
        for amplitude in (0.02, 0.05, 0.10)
    ]
    for record_index, (record, windows) in enumerate(groups.items()):
        cat = lambda key: np.concatenate([w[key] for w in windows], axis=-1)
        x, s, e, y, z = map(cat, ("x", "s", "e", "y", "z"))
        reconstruction = pooled_snr_db(s, y)
        signal += reconstruction["signal_energy"]
        error += reconstruction["error_energy"]
        preservation = preservation_metrics(s, z, x, y)
        probes = []
        stress = []
        for spec_index, (family, band, amplitude) in enumerate(specifications):
            # Fresh seeds are independent of all training/calibration/screening probes.
            probe_seed = 9000001 + seed * 100000 + record_index * 10000 + spec_index * 100
            for overlap in (False, True):
                chunks = {branch: [] for branch in ("dirty", "clean")}
                for window_index, window in enumerate(windows):
                    budget.require()
                    reference_row = fit_rows[(probe_seed + window_index) % len(fit_rows)]
                    reference = region(reference_row, ids)[1]
                    selected_basis = np.empty((7, 0)) if overlap else basis
                    p = make_probe(
                        reference,
                        selected_basis,
                        probe_seed + window_index,
                        band,
                        amplitude,
                        family,
                    )
                    p *= np.sqrt(np.mean(window["s"] ** 2)) / max(
                        np.sqrt(np.mean(reference**2)), 1e-30
                    )
                    for branch, key, baseline in (("dirty", "x", "y"), ("clean", "s", "z")):
                        budget.require()
                        changed = window[key] + p
                        modes, _ = cache.get(
                            changed,
                            profile,
                            "independent_"
                            + branch
                            + ("_ocular_overlap" if overlap else "_off_ocular"),
                        )
                        with torch.no_grad():
                            response = _forward(
                                model,
                                tensor(changed)[None],
                                tensor(modes)[None],
                                tensor(window["e"])[None],
                            )[0].numpy()
                        chunks[branch].append((window[baseline], response, p))
                for branch, values in chunks.items():
                    baseline, changed, probe = [
                        np.concatenate([v[i] for v in values], axis=-1) for i in range(3)
                    ]
                    response = probe_response_metrics(baseline, changed, probe)
                    gates = qualification_gates(preservation, response)
                    item = dict(
                        family=family,
                        band=list(band),
                        amplitude=amplitude,
                        branch=branch,
                        response=response,
                        qualification=gates,
                        probe_seed=probe_seed,
                    )
                    (stress if overlap else probes).append(item)
                    if not overlap:
                        qualified = qualified and gates["qualified"]
        report = dict(
            record=record,
            reconstruction=reconstruction,
            preservation=preservation,
            probes=probes,
            ocular_overlap_stress=stress,
            correlations=correlation_summary(x, y, e[0], e[1], s),
            window_strata=[dict(start=w["start"], stratum=w["stratum"]) for w in windows],
        )
        save_json(output / f"record-{record}.json", json_safe(report))
        record_reports.append(report)
    result = dict(
        qualified=bool(record_reports) and qualified,
        signal_energy=signal,
        error_energy=error,
        pooled_snr_db=10 * np.log10(signal / error) if signal > 0 and error > 0 else None,
        records=record_reports,
        strata=strata,
        boundary_margin=0.02,
        unobserved_strata=[name for name, count in strata.items() if not count],
        qualification_scope="full independent two-family five-band three-amplitude probes on dirty and clean",
        ocular_overlap_stress_separate=True,
    )
    save_json(output / "qualification.json", json_safe(result))
    return result


def matched_recipes(recipe):
    """All controls retain objective/LR/epochs/seeds; historical keeps original K."""
    return [
        ("v2", dict(recipe)),
        ("historical", dict(recipe, architecture="historical", profile=[3, 2000], hidden=[48, 32])),
        ("flat", dict(recipe, architecture="flat")),
        ("mode_masked", dict(recipe, architecture="mode_masked")),
    ]


def estimate_finalist_suite(candidates, seeds, config, timings):
    """Cold VMD is model-independent; fitting/inference is charged per model.

    The fit sets, ocular bases, probe donors and seeds do not depend on model
    weights. Thus V2/flat/masked reuse their actual waveform-bound cache entries,
    and historical also reuses them whenever its profile matches the candidate.
    Repeated candidate profiles reuse the same entries too. No existing on-disk
    cache hits are assumed by this estimate.
    """
    measured = {tuple((int(t["K"]), float(t["alpha"]))): t for t in timings}
    profiles = {tuple(c["recipe"]["profile"]) for c in candidates}
    if candidates:
        profiles.add((3, 2000))
    missing = profiles - set(measured)
    if missing:
        raise ValueError("Missing finalist profile benchmark: " + str(sorted(missing)))
    if not seeds:
        raise ValueError("Frozen finalist seeds required")
    train_windows = 111
    validation_windows = 24
    probe_combinations = 30
    # Three training branches; two validation baselines and four changed-input
    # branches per probe (dirty/clean x off-ocular/overlap). Cache identity also
    # contains branch, so no cross-branch reuse is assumed.
    calls_per_profile_seed = (
        3 * train_windows + 2 * validation_windows + 4 * probe_combinations * validation_windows
    )
    cache_seconds = sum(
        float(measured[profile]["three_branch_cache_seconds"])
        / 3
        * calls_per_profile_seed
        * len(seeds)
        for profile in profiles
    )
    jobs = len(candidates) * len(seeds) * 4
    epochs = int(config.get("maximum_epochs", 100))
    cal_windows = 3 * int(config.get("inner_calibration_records", 5))
    fit_windows = train_windows - cal_windows
    model_profiles = [
        tuple(recipe["profile"])
        for candidate in candidates
        for _, recipe in matched_recipes(candidate["recipe"])
    ]
    # A measured optimizer step contains three forwards PLUS backward. Dividing
    # its time by three conservatively prices a forward without backward. Fit
    # work retains single-window scaling, without speculative batching speedup.
    forwards = (
        epochs * cal_windows
        + 8 * cal_windows * 3
        + 2 * validation_windows
        + 4 * probe_combinations * validation_windows
    )
    fit_seconds = inference_seconds = 0.0
    for profile in model_profiles:
        timing = measured[profile]
        step = float(timing["optimizer_step_seconds"])
        if "optimizer_batch8_step_seconds" in timing:
            fit_seconds += (
                len(seeds)
                * math.ceil(fit_windows / 8)
                * epochs
                * float(timing["optimizer_batch8_step_seconds"])
            )
        else:
            fit_seconds += len(seeds) * fit_windows * epochs * step
        inference_seconds += len(seeds) * forwards * step / 3
    safety_factor = 1.5
    total = safety_factor * (cache_seconds + fit_seconds + inference_seconds)
    if not np.isfinite(total) or min(cache_seconds, fit_seconds, inference_seconds) < 0:
        raise ValueError("Invalid finalist timing estimate")
    return dict(
        jobs=jobs,
        unique_profiles=[list(p) for p in sorted(profiles)],
        unique_profile_seed_pairs=len(profiles) * len(seeds),
        vmd_calls_per_profile_seed=calls_per_profile_seed,
        cold_vmd_seconds=cache_seconds,
        optimizer_seconds=fit_seconds,
        forward_seconds=inference_seconds,
        safety_factor=safety_factor,
        complete_suite_estimate_seconds=total,
        cache_reuse_scope="same source, profile, seed, fit set and changed waveform across architectures/candidates",
    )


def admit_shortlist(candidates, seeds, config, timings, remaining_seconds):
    """Admit the largest top-ranked prefix up to three before freezing."""
    attempts = []
    for count in range(min(3, len(candidates)), 0, -1):
        selected = candidates[:count]
        estimate = estimate_finalist_suite(selected, seeds, config, timings)
        admitted = estimate["complete_suite_estimate_seconds"] <= remaining_seconds
        attempts.append(dict(candidate_count=count, admitted=admitted, **estimate))
        if admitted:
            return selected, dict(
                attempts=attempts, selected_count=count, remaining_seconds=remaining_seconds
            )
    return [], dict(attempts=attempts, selected_count=0, remaining_seconds=remaining_seconds)


def run_finalists(prepared, output, config, frozen, train, cache, budget, estimate):
    """Execute the entire frozen matched suite only after complete-suite admission."""
    candidates = frozen["candidates"]
    seeds = frozen["seeds"]
    if not candidates:
        return dict(status="no_screening_qualified_candidate", qualified=False, winner=None)
    estimates = estimate_finalist_suite(candidates, seeds, config, config["_preflight_timings"])
    jobs = estimates["jobs"]
    save_json(
        output / "finalist_budget.json", dict(estimates, remaining_seconds=budget.remaining())
    )
    budget.require(estimates["complete_suite_estimate_seconds"])
    save_json(
        output / "candidate_validation_access.json",
        dict(
            candidate_validation_access_started=True,
            shortlist_already_frozen=True,
            seeds=list(seeds),
            purpose="frozen matched finalist evaluation",
        ),
    )
    validation = load_klados(prepared, config, "val")
    if {str(r["record"]) for r in validation} & {str(r["record"]) for r in train}:
        raise ValueError("Train/validation record leakage")
    results = []
    try:
        for candidate in candidates:
            for seed in seeds:
                # Same fit/cal split for all four architectures for this seed.
                records = sorted({str(r["record"]) for r in train})
                calibration_ids = set(
                    np.random.default_rng(seed + 1000).permutation(records)[
                        : config["inner_calibration_records"]
                    ]
                )
                fit = [r for r in train if str(r["record"]) not in calibration_ids]
                calibration = [r for r in train if str(r["record"]) in calibration_ids]
                for label, recipe in matched_recipes(candidate["recipe"]):
                    budget.require()
                    job = (
                        output
                        / "finalists"
                        / f"trial-{candidate['trial']}"
                        / f"seed-{seed}"
                        / label
                    )
                    job.mkdir(parents=True, exist_ok=True)
                    model, basis = fit_fold(
                        fit, calibration, recipe, cache, config, budget, job / "fit", seed
                    )
                    report = qualify(
                        model,
                        validation,
                        fit,
                        basis,
                        recipe,
                        cache,
                        config,
                        budget,
                        seed,
                        job / "validation",
                    )
                    results.append(
                        dict(trial=candidate["trial"], seed=seed, architecture=label, report=report)
                    )
                    save_json(output / "finalist_progress.json", json_safe(results))
    except BudgetExhausted:
        save_json(output / "finalist_progress.json", json_safe(results))
        return dict(
            status="budget_insufficient_for_qualification",
            qualified=False,
            winner=None,
            validation_opened=True,
            completed_finalist_jobs=len(results),
            expected_finalist_jobs=jobs,
        )
    aggregates = []
    for candidate in candidates:
        controls = {}
        for label, _ in matched_recipes(candidate["recipe"]):
            reports = [
                r["report"]
                for r in results
                if r["trial"] == candidate["trial"] and r["architecture"] == label
            ]
            signal = sum(r["signal_energy"] for r in reports)
            error = sum(r["error_energy"] for r in reports)
            controls[label] = dict(
                qualified=len(reports) == len(seeds) and all(r["qualified"] for r in reports),
                nmse=error / max(signal, 1e-30),
                signal_energy=signal,
                error_energy=error,
                pooled_snr_db=10 * np.log10(signal / error) if signal > 0 and error > 0 else None,
            )
        # Superiority is a measured paired-scope point comparison, not a
        # statistical or deployment-generalization claim.
        controls["v2"]["beats_all_controls"] = all(
            controls["v2"]["nmse"] < controls[label]["nmse"]
            for label in ("historical", "flat", "mode_masked")
        )
        base = controls["historical"]["nmse"]
        new = controls["v2"]["nmse"]
        improvement = 10 * np.log10(base / new) if min(base, new) > 0 else None
        per_record = []
        for record in sorted({str(row["record"]) for row in validation}):
            energies = {}
            for label in ("v2", "historical"):
                reports = [
                    r["report"]
                    for r in results
                    if r["trial"] == candidate["trial"] and r["architecture"] == label
                ]
                record_metrics = [
                    row["reconstruction"]
                    for report in reports
                    for row in report["records"]
                    if row["record"] == record
                ]
                energies[label] = sum(m["error_energy"] for m in record_metrics) / max(
                    sum(m["signal_energy"] for m in record_metrics), 1e-30
                )
            difference = (
                10 * np.log10(energies["historical"] / energies["v2"])
                if min(energies.values()) > 0
                else None
            )
            per_record.append(
                dict(
                    record=record,
                    improvement_db=difference,
                    passed=difference is not None and difference >= -0.5,
                )
            )
        controls["v2"].update(
            improvement_over_matched_historical_db=improvement,
            per_record_improvements=per_record,
            improvement_gate=improvement is not None
            and improvement >= 1
            and all(r["passed"] for r in per_record),
        )
        aggregates.append(dict(trial=candidate["trial"], controls=controls))
    admissible = [
        a
        for a in aggregates
        if a["controls"]["v2"]["qualified"]
        and a["controls"]["v2"]["improvement_gate"]
        and a["controls"]["v2"]["beats_all_controls"]
    ]
    winner = min(admissible, key=lambda a: a["controls"]["v2"]["nmse"]) if admissible else None
    result = dict(
        status="qualification_complete" if winner else "no_qualified_finalist",
        qualified=winner is not None,
        winner=winner,
        aggregates=aggregates,
        validation_opened=True,
        completed_finalist_jobs=len(results),
        expected_finalist_jobs=jobs,
        evidence_scope="development-exposed eight-record validation; participant independence unknown",
        validation_selection_exposure=True,
        final_test_accessed=False,
    )
    save_json(output / "finalist_summary.json", json_safe(result))
    return result


def run_search(prepared, output, source_root, config, run_spec, notebook_start):
    """Run admitted full five-fold screening trials; retain reserve and freeze shortlist.

    Matched controls and independent qualification run only when their entire
    frozen three-seed suite fits the reserved budget. Screening is not a winner.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    budget, screen_budget = remaining_allocation_budgets(
        notebook_start,
        float(config["budget"]["frontal_cpu_seconds"]),
        float(config["budget"]["finalist_reserve_fraction"]),
    )
    save_json(
        output / "remaining_budget_allocation.json",
        dict(
            original_campaign_seconds=budget.seconds,
            cumulative_elapsed_seconds=time.monotonic() - notebook_start,
            total_seconds_remaining=budget.remaining(),
            screening_seconds_remaining=screen_budget.remaining(),
            finalist_reserved_seconds=budget.seconds - budget.screen_seconds,
            policy="Reserve a fraction of the remaining allocation; original campaign deadline is unchanged",
        ),
    )
    status = dict(
        status="search_not_started",
        qualified=False,
        winner=None,
        student_training_started=False,
        final_test_accessed=False,
        completed_trials=0,
    )
    backend = None

    def finish(reason):
        status.update(status=reason, remaining_seconds=max(0.0, budget.remaining()))
        if (output / "candidate_validation_access.json").exists():
            status.update(validation_opened=True, candidate_validation_opened=True)
        save_json(output / "search_status.json", json_safe(status))
        if backend is not None:
            backend.remove_session()
            backend.engine.dispose()
        return status

    path = output / "preflight.json"
    if not path.exists():
        return finish("blocked_preflight_missing")
    preflight = json.loads(path.read_text())
    if preflight.get("status") != "preflight_complete" or not preflight.get(
        "historical_baseline_matched"
    ):
        return finish("blocked_preflight_failed")
    profile_estimates = {
        tuple(p): estimate_trial_seconds(preflight, config, profile=p) for p in config["profiles"]
    }
    estimate = min(profile_estimates.values())
    status["complete_cv_estimate_seconds"] = estimate
    status["profile_cv_estimates"] = [
        dict(profile=list(p), seconds=seconds) for p, seconds in profile_estimates.items()
    ]
    try:
        budget.require(estimate, screening=True)
    except BudgetExhausted:
        return finish("budget_insufficient_for_complete_cv_trial")
    import optuna

    if optuna.__version__ != "4.7.0":
        raise RuntimeError("Pinned Optuna 4.7.0 required")
    train = load_klados(prepared, config, "train")
    folds = nested_folds(
        (r["record"] for r in train),
        seed=config["seed"],
        folds=config["outer_folds"],
        calibration_count=config["inner_calibration_records"],
    )
    save_json(output / "search_folds.json", folds)
    cache = DecompositionCache(output / "mode_cache", config, run_spec["source_bundle_sha256"])
    backend = optuna.storages.RDBStorage(
        url="sqlite:///" + str((output / "study.sqlite3").resolve())
    )
    study = optuna.create_study(
        study_name="frontal-v2",
        storage=backend,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config["seed"]),
        load_if_exists=True,
    )
    campaign = identity(
        dict(
            config=config,
            source=run_spec["source_bundle_sha256"],
            adaptive_control_passed=bool(
                preflight.get("adaptive_numerical_control", {}).get("passed")
            ),
        )
    )
    if study.user_attrs.get("campaign", campaign) != campaign:
        raise ValueError("Study source/config drift")
    study.set_user_attr("campaign", campaign)
    # Persist sampler state: recreating TPE from its seed is not a resumed sampler.
    sampler_path = output / "sampler.pt"
    if sampler_path.exists():
        study.sampler = torch.load(sampler_path, weights_only=False)
    adaptive = bool(preflight.get("adaptive_numerical_control", {}).get("passed"))
    requested_modes = config.get("loss_modes", ["fixed"])
    allowed_modes = {"fixed", "preservation_normalized", "adaptive_preflight_required", "adaptive"}
    if not requested_modes or set(requested_modes) - allowed_modes:
        raise ValueError("Unknown or empty search loss mode bank")
    modes = [mode for mode in requested_modes if mode in ("fixed", "preservation_normalized")]
    if adaptive and any(
        mode in requested_modes for mode in ("adaptive", "adaptive_preflight_required")
    ):
        modes.append("adaptive")
    if not modes:
        raise ValueError("No preflight-admitted loss mode")
    if not study.trials:
        for profile_index in range(len(config["profiles"])):
            study.enqueue_trial(
                dict(profile=profile_index, width=0, learning_rate=0.001, loss=modes[0])
            )
    rejected = {tuple(row["profile"]): row for row in study.user_attrs.get("rejected_profiles", [])}
    seen_recipes = {
        identity(t.user_attrs["recipe"])
        for t in study.trials
        if "recipe" in t.user_attrs
        and (t.state == optuna.trial.TrialState.COMPLETE or t.user_attrs.get("fit_attempted"))
    }
    complete = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.RUNNING:
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        if trial.state == optuna.trial.TrialState.COMPLETE:
            complete.append(trial)
    while sum(t.state != optuna.trial.TrialState.WAITING for t in study.trials) < min(
        24, config["maximum_trials"]
    ):
        available = [
            index for index, p in enumerate(config["profiles"]) if tuple(p) not in rejected
        ]
        if not available:
            break
        try:
            budget.require(
                min(profile_estimates[tuple(config["profiles"][i])] for i in available),
                screening=True,
            )
        except BudgetExhausted:
            break
        # Failed Optuna trials are ignored by TPE. Pin the profile to a remaining
        # member after a solver rejection, retaining TPE for neural parameters
        # and the fixed distribution contract. Balance eligible profile coverage.
        sampler = study.sampler
        if rejected:
            selected = min(
                available, key=lambda i: sum(t.params.get("profile") == i for t in study.trials)
            )
            study.sampler = optuna.samplers.PartialFixedSampler({"profile": selected}, sampler)
        try:
            trial = study.ask()
            started = time.monotonic()
            recipe = dict(
                profile=list(
                    config["profiles"][trial.suggest_int("profile", 0, len(config["profiles"]) - 1)]
                ),
                hidden=list(
                    config["hidden_layers"][
                        trial.suggest_int("width", 0, len(config["hidden_layers"]) - 1)
                    ]
                ),
                learning_rate=trial.suggest_categorical("learning_rate", config["learning_rates"]),
                loss=trial.suggest_categorical("loss", modes),
                architecture="encoder",
            )
        finally:
            study.sampler = sampler
        _checkpoint(sampler_path, study.sampler)
        trial_output = output / "trials" / f"{trial.number:03d}"
        trial_output.mkdir(parents=True, exist_ok=True)
        save_json(trial_output / "recipe.json", recipe)
        reports = []
        trial.set_user_attr("recipe", recipe)
        if tuple(recipe["profile"]) in rejected:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            save_json(
                trial_output / "status.json",
                dict(
                    status="known_infeasible_profile_skipped",
                    score=None,
                    evidence=rejected[tuple(recipe["profile"])],
                ),
            )
            write_trials_csv(study, output / "trials.csv")
            continue
        if identity(recipe) in seen_recipes:
            # TPE may repeat categorical recipes. Never repeat a costly fit;
            # enqueue a genuinely unseen member of the same declared bank.
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            save_json(
                trial_output / "status.json", dict(status="duplicate_recipe_skipped", score=None)
            )
            queued = False
            for pi, wi, rate, loss in itertools.product(
                available, range(len(config["hidden_layers"])), config["learning_rates"], modes
            ):
                candidate = dict(
                    profile=list(config["profiles"][pi]),
                    hidden=list(config["hidden_layers"][wi]),
                    learning_rate=rate,
                    loss=loss,
                    architecture="encoder",
                )
                if identity(candidate) not in seen_recipes:
                    study.enqueue_trial(
                        dict(profile=pi, width=wi, learning_rate=rate, loss=loss),
                        skip_if_exists=True,
                    )
                    queued = True
                    break
            write_trials_csv(study, output / "trials.csv")
            if not queued:
                break
            continue
        estimate = profile_estimates[tuple(recipe["profile"])]
        try:
            budget.require(estimate, screening=True)
        except BudgetExhausted:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            save_json(
                trial_output / "status.json",
                dict(
                    status="profile_budget_not_admitted",
                    score=None,
                    complete_profile_cv_estimate_seconds=estimate,
                    remaining_screening_seconds=budget.remaining(True),
                ),
            )
            write_trials_csv(study, output / "trials.csv")
            continue
        seen_recipes.add(identity(recipe))
        trial.set_user_attr("fit_attempted", True)
        try:
            for fold in folds:
                select = lambda key: [r for r in train if str(r["record"]) in set(fold[key])]
                fit, calibration, score = map(select, ("fit", "calibration", "score"))
                model, basis = fit_fold(
                    fit,
                    calibration,
                    recipe,
                    cache,
                    config,
                    screen_budget,
                    trial_output / f"fold-{fold['fold']}",
                    config["seed"],
                )
                prepared_score = _prepare(
                    score, fit, basis, recipe, cache, config, screen_budget, "outer_score"
                )
                report = evaluate(model, prepared_score, screen_budget)
                reports.append(report)
                save_json(trial_output / f"score-{fold['fold']}.json", json_safe(report))
            if len(reports) != config["outer_folds"]:
                raise RuntimeError("Incomplete CV cannot score")
            signal = sum(r["signal_energy"] for r in reports)
            error = sum(r["error_energy"] for r in reports)
            qualified = all(r["qualified"] for r in reports)
            raw_error = sum(r["raw_error_energy"] for r in reports)
            changed_windows = sum(r["changed_windows"] for r in reports)
            improves_identity = bool(
                changed_windows and error < raw_error - 1e-12 * max(raw_error, 1e-30)
            )
            screening_qualified = qualified and improves_identity
            save_json(
                trial_output / "cv.json",
                json_safe(
                    dict(
                        reports=reports,
                        signal_energy=signal,
                        error_energy=error,
                        raw_error_energy=raw_error,
                        identity_nmse=raw_error / max(signal, 1e-30),
                        changed_windows=changed_windows,
                        improves_identity=improves_identity,
                        preservation_qualified=qualified,
                        screening_qualified=screening_qualified,
                        qualification_scope="screening_only",
                    )
                ),
            )
            trial.set_user_attr("preservation_qualified", qualified)
            trial.set_user_attr("improves_identity", improves_identity)
            trial.set_user_attr("screening_qualified", screening_qualified)
            trial.set_user_attr("recipe", recipe)
            # A finite disqualifying penalty keeps failed gates out of the shortlist.
            study.tell(
                trial,
                (
                    error / max(signal, 1e-30)
                    if screening_qualified
                    else 1e12 + error / max(signal, 1e-30)
                ),
            )
        except BudgetExhausted:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            save_json(
                trial_output / "status.json",
                dict(status="budget_interrupted_partial_cv", score=None),
            )
            break
        except ProfileDecompositionFailure as exc:
            evidence = dict(
                exc.evidence,
                trial=trial.number,
                rejection_scope="This source/config/fold/input; no neural recipe can change VMD convergence",
            )
            rejected[tuple(recipe["profile"])] = evidence
            study.set_user_attr("rejected_profiles", list(rejected.values()))
            trial.set_user_attr("profile_rejected", evidence)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            save_json(
                trial_output / "status.json",
                dict(status="profile_decomposition_rejected", score=None, **evidence),
            )
            save_json(output / "rejected_profiles.json", list(rejected.values()))
        except (RuntimeError, ValueError) as exc:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            save_json(
                trial_output / "status.json", dict(status="failed", error=str(exc), score=None)
            )
        finally:
            _checkpoint(sampler_path, study.sampler)
            write_trials_csv(study, output / "trials.csv")
            profile_estimates[tuple(recipe["profile"])] = max(
                estimate, 1.25 * (time.monotonic() - started)
            )
        complete_cv = len(reports) == config["outer_folds"]
        cv_signal = sum(r["signal_energy"] for r in reports)
        cv_error = sum(r["error_energy"] for r in reports)
        event(
            output,
            event="frontal_cv_trial_finished",
            trial=trial.number,
            state=study.trials[trial.number].state.name,
            folds_completed=len(reports),
            full_cv_completed=complete_cv,
            preservation_qualified=all(r["qualified"] for r in reports) if complete_cv else None,
            cv_snr_db=(
                10 * np.log10(cv_signal / cv_error)
                if complete_cv and min(cv_signal, cv_error) > 0
                else None
            ),
            K=recipe["profile"][0],
            alpha=recipe["profile"][1],
            remaining_seconds=budget.remaining(),
        )
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    eligible = sorted(
        (
            t
            for t in completed
            if t.user_attrs.get("screening_qualified") and t.user_attrs.get("improves_identity")
        ),
        key=lambda t: t.value,
    )[:3]
    ranked_candidates = [
        dict(trial=t.number, recipe=t.user_attrs["recipe"], cv_nmse=t.value) for t in eligible
    ]
    admitted, admission = admit_shortlist(
        ranked_candidates,
        list(config["finalist_seeds"]),
        config,
        preflight["timings"],
        budget.remaining(),
    )
    save_json(output / "shortlist_budget_admission.json", admission)
    frozen = dict(
        campaign=campaign,
        seeds=list(config["finalist_seeds"]),
        candidate_validation_opened=False,
        fixed_historical_baseline_validation_already_exposed=True,
        candidates=admitted,
        screening_eligible_count=len(eligible),
        admission=admission,
        required_controls=["fresh_historical_17_48_32_2", "flat_selected_K", "mode_masked_v2"],
        independent_qualification_required=True,
    )
    save_json(output / "frozen_shortlist.json", frozen)
    covered = {
        tuple(t.user_attrs["recipe"]["profile"]) for t in completed if "recipe" in t.user_attrs
    }
    complete_bank = covered == {tuple(profile) for profile in config["profiles"]}
    resolved_bank = (covered | set(rejected)) == {tuple(profile) for profile in config["profiles"]}
    status.update(
        completed_trials=len(completed),
        shortlisted=len(admitted),
        validation_opened=False,
        candidate_validation_opened=False,
        fixed_historical_baseline_validation_already_exposed=True,
        profile_bank_complete=complete_bank,
        profile_bank_resolved=resolved_bank,
        rejected_profiles=list(rejected.values()),
        search_scope=(
            "converged profiles only; deterministic solver failures excluded"
            if rejected
            else "declared profile bank"
        ),
        global_profile_optimum_claimed=False,
        qualification_requirements=dict(
            amplitudes=[0.02, 0.05, 0.10],
            bands=config["bands"],
            families=["fit_only_clean_snippet", "packet"],
            strata=["active", "inactive", "boundary"],
            ocular_overlap_stress="separate_report_required",
        ),
    )
    if not resolved_bank:
        return finish("partial_profile_bank_no_optimum")
    if not eligible:
        return finish("no_screening_qualified_candidate")
    if not admitted:
        return finish("budget_insufficient_for_qualification")
    try:
        final = run_finalists(
            prepared,
            output,
            dict(config, _preflight_timings=preflight["timings"]),
            frozen,
            train,
            cache,
            budget,
            estimate,
        )
    except BudgetExhausted:
        return finish("budget_insufficient_for_qualification")
    except (ValueError, RuntimeError) as exc:
        status.update(qualification_error=str(exc))
        return finish("qualification_failed")
    status.update(final)
    return finish(final["status"])
