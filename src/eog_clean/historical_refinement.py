"""Frozen historical gains with target-free EOG coefficient improvements.

All baseline and fitting changes are explicit. Training targets are not used
for waveform coefficient fitting. Validation selects candidates; comparison
records are replayed only after the shortlist is frozen.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import time

import numpy as np

from .campaign_contracts import REGIONS, atomic_npz, event, identity, json_safe, records
from .campaign_metrics import evaluate_windows
from .data import save_json
from .metrics import paired, correlations, preservation
from .nonreg_campaign import NonregCampaign, write_csv, to_contiguous, to_windows
from .regression_refinement import (
    fit_reference_regression,
    predict_reference_artifact,
    reference_associations,
)


def recipes():
    local = [
        dict(
            family="reference_refinement",
            fit=fit,
            penalty=penalty,
            robust=robust,
            reference_baseline=baseline,
            gains=gains,
            strength=1.0,
        )
        for fit, penalty, robust, baseline, gains in itertools.product(
            ["prefix", "window", "pooled_past"],
            [1e-4, 1e-3, 0.01],
            [False, True],
            ["window_mean", "prefix_mean", "zero"],
            ["unit", "regional_historical", "historical_all"],
        )
    ]
    pooled = [
        dict(
            family="reference_refinement",
            fit="global_train",
            penalty=penalty,
            robust=False,
            reference_baseline=baseline,
            gains=gains,
            strength=1.0,
            gain_blend=blend,
        )
        for penalty, baseline, gains, blend in itertools.product(
            [1e-4, 0.001, 0.01], ["window_mean", "zero"], ["unit", "historical_all"], [0.25, 1.0]
        )
        if gains != "unit" or blend == 1.0
    ]
    modes = [
        dict(
            family="reference_refinement",
            fit="global_train_modes",
            penalty=p,
            robust=False,
            reference_baseline=b,
            gains="mode_pooled_frontal",
            mode_threshold=t,
            residual_artifact=residual,
            strength=1.0,
        )
        for p, b, t, residual in itertools.product(
            [1e-4, 0.001, 0.01], ["window_mean", "zero"], [0.1, 0.3, 0.5], [False, True]
        )
    ]
    return pooled + modes + local


def calibration_blocks(prefix, prefix_eyes, raw_windows, eyes_windows, window, policy):
    """Past blocks may include preceding scored EEG, never future or targets."""
    if policy == "prefix":
        return [(prefix, prefix_eyes)]
    if policy == "window":
        return [(raw_windows[window], eyes_windows[window])]
    if policy == "pooled_past":
        return [(prefix, prefix_eyes)] + [(raw_windows[i], eyes_windows[i]) for i in range(window)]
    raise ValueError("Unknown calibration policy")


def apply_coefficients(values, eyes, model, *, baseline, prefix_means, gains, gate, strength=1.0):
    """EOG amplitudes are fitted; gate and per-axis gains are separate factors."""
    values, eyes = np.asarray(values, float), np.asarray(eyes, float)
    gains = np.asarray(gains, float)
    if gains.shape != (len(values), 2):
        raise ValueError("Expected channel x2 gains")
    if not gate:
        return values.copy()
    fitted = dict(model, coefficients=(np.asarray(model["coefficients"]) * gains).tolist())
    return values - strength * predict_reference_artifact(eyes, fitted, baseline, prefix_means)


def required_vmd_channels(recipe):
    """Channels whose VMD must succeed before a result can qualify."""
    if recipe["family"] == "identity" or recipe.get("gains") == "unit":
        return []
    if recipe.get("gains") == "mode_pooled_frontal":
        return REGIONS["frontal"]
    # The historical network pools support across all observed channels,
    # including when only its frontal gains are used downstream.
    return REGIONS["whole"]


def branch_vmd_valid(row, recipe, branch):
    channels = required_vmd_channels(recipe)
    if not channels or not row["dirty_gate" if branch == 0 else "clean_gate"]:
        return True
    mask = row["valid" if branch == 0 else "clean_valid"]
    return bool(np.asarray(mask)[channels].all())


def forward_with_gains(model, values, modes, eyes, valid):
    """Expose the frozen MLP's two gains without altering model parameters."""
    import torch

    raw = torch.as_tensor(np.asarray(values, np.float32))[None]
    refs = torch.as_tensor(np.asarray(eyes, np.float32))[None]
    decomposed = torch.as_tensor(np.asarray(modes, np.float32))[None]
    observed = torch.as_tensor(np.asarray(valid, np.float32))[None]
    regions = torch.full(observed.shape, 3, dtype=torch.long)
    captured = []
    hook = model.gains.register_forward_hook(
        lambda module, arguments, result: captured.append(result.detach())
    )
    try:
        with torch.inference_mode():
            output = model(raw, decomposed, refs, observed, regions)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Unexpected historical neural forward count")
    gains = (2 * torch.tanh(captured[0]))[0].cpu().numpy()
    return output["cleaned"][0].cpu().numpy(), gains


class HistoricalRefinement:
    def __init__(self, input_root, output, spec, checkpoint):
        self.output, self.spec = Path(output), spec
        self.inputs = NonregCampaign(
            input_root,
            output,
            spec,
            no_regression=False,
            comparison_configuration=dict(
                recipes=recipes(),
                historical_strengths=[0.75, 1.0, 1.25],
                historical_checkpoint_sha256=spec["historical_checkpoint_sha256"],
                historical_model_frozen=True,
                clean_targets_used_for_dirty_prediction_fit=False,
                clean_input_counterfactual="same algorithm; refit window/past adaptation on substituted input; fixed external dirty prefix and training calibration",
                vmd_failure_policy="passthrough retained, required decomposition failure disqualifies",
                asr_included=False,
                VMD_modes=3,
                VMD_alpha=2000.0,
                mode_projection_frontal=REGIONS["frontal"],
            ),
        )
        self.caches, self.prefixes, self.baseline_cc = (
            self.inputs.caches,
            self.inputs.prefixes,
            self.inputs.baseline_cc,
        )
        with np.load(self.inputs.parent / "inputs.npz", allow_pickle=False) as arrays:
            for split in self.caches:
                self.caches[split].update(
                    modes=arrays[split + "_modes"].copy(), valid=arrays[split + "_valid"].copy()
                )
        import torch
        from .historical_model import EOGContextGainStudent
        from .data import sha256

        if sha256(checkpoint) != spec["historical_checkpoint_sha256"]:
            raise ValueError("Historical checkpoint identity differs")
        torch.set_num_threads(2)
        self.model = EOGContextGainStudent()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.model.inference_gate_mode = "hard"
        self.model.inference_gate_offset = 0.0
        self.threshold = float(0.1 + 0.8 * torch.sigmoid(self.model.threshold_logit).detach().cpu())
        if sum(p.numel() for p in self.model.parameters()) != 2499:
            raise ValueError("Historical architecture differs")
        self.inference_cache, self.fit_cache, self.predictions = {}, {}, {}
        self.record_rows, self.channel_rows = [], []
        self.started = time.monotonic()
        event(
            self.output,
            event="historical_refinement_ready",
            threshold=self.threshold,
            parameters=2499,
            checkpoint_sha256=spec["historical_checkpoint_sha256"],
            coefficient_fit_uses_clean=False,
        )

    def gates_and_neural(self, split):
        if split in self.inference_cache:
            return self.inference_cache[split]
        from .vmd import rolling_decompose

        cache = self.caches[split]
        result = []
        mode_rows = []
        for i, (raw, clean, eyes, modes, valid) in enumerate(
            zip(*[cache[k] for k in ["raw", "clean", "eyes", "modes", "valid"]])
        ):
            dirty_score = float(
                np.max(np.abs(reference_associations(raw[valid.astype(bool)], eyes)))
            )
            clean_score = float(np.max(np.abs(reference_associations(clean, eyes))))
            dirty_gate, clean_gate = dirty_score >= self.threshold, clean_score >= self.threshold
            old, gains = forward_with_gains(self.model, raw, modes, eyes, valid)
            frequency = np.fft.rfftfreq(raw.shape[-1], 1 / 200)
            mode_corr = np.stack([correlations(modes[ch], eyes) for ch in range(19)])
            for channel in range(19):
                association = mode_corr[channel]
                power = np.abs(np.fft.rfft(modes[channel], axis=-1)) ** 2
                for mode in range(3):
                    mode_rows.append(
                        dict(
                            record=int(cache["keys"][i, 0]),
                            start=int(cache["keys"][i, 1]),
                            channel_row=channel + 1,
                            mode=mode,
                            K=3,
                            alpha=2000.0,
                            cached_valid=bool(valid[channel]),
                            heog_cc=float(association[mode, 0]),
                            veog_cc=float(association[mode, 1]),
                            heog_defined=bool(np.isfinite(association[mode, 0])),
                            veog_defined=bool(np.isfinite(association[mode, 1])),
                            energy_centroid_hz=(
                                float(np.sum(frequency * power[mode]) / power[mode].sum())
                                if power[mode].sum() > 0
                                else None
                            ),
                            energy_fraction=float(
                                np.sum(modes[channel, mode] ** 2)
                                / max(np.sum((raw[channel] - raw[channel].mean()) ** 2), 1e-30)
                            ),
                            mode_role="Gain features or selected-mode EOG projection; no full-mode deletion",
                        )
                    )
            clean_modes = np.zeros_like(modes)
            # A new clean input has its own solver validity; inheriting the
            # dirty input's failed-channel mask would not replay the algorithm.
            clean_valid = np.ones(len(clean), dtype=bool)
            if clean_gate:
                for channel in np.flatnonzero(clean_valid):
                    vectors, _, diag = rolling_decompose(
                        clean[channel], 3, 2000, max_iterations=2000
                    )
                    clean_modes[channel] = vectors
                    if diag["hit_iteration_limit"]:
                        clean_valid[channel] = False
            clean_old, clean_gains = forward_with_gains(
                self.model, clean, clean_modes, eyes, clean_valid
            )
            clean_mode_corr = (
                np.stack([correlations(clean_modes[ch], eyes) for ch in range(19)])
                if clean_gate
                else np.zeros((19, 3, 2))
            )
            result.append(
                dict(
                    historical=old,
                    historical_clean=clean_old,
                    gains=gains,
                    clean_gains=clean_gains,
                    mode_corr=mode_corr,
                    clean_mode_corr=clean_mode_corr,
                    dirty_gate=dirty_gate,
                    clean_gate=clean_gate,
                    dirty_score=dirty_score,
                    clean_score=clean_score,
                    clean_solver_valid=bool(clean_valid.all()),
                    valid=valid.astype(bool),
                    clean_valid=clean_valid,
                )
            )
        self.inference_cache[split] = result
        write_csv(self.output / f"mode_associations_{split}.csv", mode_rows)
        save_json(
            self.output / f"{split}_gate_audit.json",
            dict(
                threshold=self.threshold,
                rows=[
                    dict(
                        index=i,
                        keys=cache["keys"][i].tolist(),
                        **{
                            k: v
                            for k, v in row.items()
                            if k
                            in [
                                "dirty_gate",
                                "clean_gate",
                                "dirty_score",
                                "clean_score",
                                "clean_solver_valid",
                            ]
                        },
                    )
                    for i, row in enumerate(result)
                ],
                clean_VMD_recomputed_only_when_gate_on=True,
                unknown_region_feature_id=3,
            ),
        )
        return result

    def fit(self, split, record, indices, window, recipe, prefix_only=False, source="raw"):
        if source not in {"raw", "clean"}:
            raise ValueError("Unknown calibration branch")
        policy = "prefix" if prefix_only else recipe["fit"]
        if policy in {"global_train", "global_train_modes", "global_train_mode_raw"}:
            key = (policy, recipe["penalty"], recipe["robust"])
            if key not in self.fit_cache:
                train = self.caches["train"]
                if policy in {"global_train_modes", "global_train_mode_raw"}:
                    channels = REGIONS["frontal"]
                    usable = np.all(train["valid"][:, channels], axis=1)
                    if policy == "global_train_modes":
                        blocks = [
                            (modes[channels].reshape(len(channels) * 3, -1), eyes)
                            for modes, eyes, ok in zip(train["modes"], train["eyes"], usable)
                            if ok
                        ]
                    else:
                        blocks = [
                            (raw[channels], eyes)
                            for raw, eyes, ok in zip(train["raw"], train["eyes"], usable)
                            if ok
                        ]
                    if not blocks:
                        raise RuntimeError("No valid training frontal mode blocks")
                else:
                    blocks = list(zip(train["raw"], train["eyes"]))
                self.fit_cache[key] = fit_reference_regression(
                    blocks, penalty=recipe["penalty"], robust=recipe["robust"]
                )
                model, detail = self.fit_cache[key]
                save_json(
                    self.output / f'{policy}-regression-{recipe["penalty"]}.json',
                    dict(
                        model=model,
                        diagnostics=detail,
                        training_records=37,
                        paired_clean_used=False,
                        mode_channel_indices=(
                            REGIONS["frontal"]
                            if policy in {"global_train_modes", "global_train_mode_raw"}
                            else None
                        ),
                        calibration_windows=(
                            [int(i) for i in np.flatnonzero(usable)]
                            if policy in {"global_train_modes", "global_train_mode_raw"}
                            else list(range(len(train["raw"])))
                        ),
                        assumption="stable cross-record EEG/EOG propagation; shared semisynthetic benchmark mixing",
                    ),
                )
            return self.fit_cache[key]
        # Prefix calibration is fixed external history. Window and past-window
        # adaptation must be replayed on the substituted clean-input branch.
        calibration_source = "raw" if policy == "prefix" else source
        key = (
            split,
            int(record),
            window if policy != "prefix" else -1,
            policy,
            recipe["penalty"],
            recipe["robust"],
            calibration_source,
        )
        if key not in self.fit_cache:
            cache = self.caches[split]
            prefix, prefix_eyes = self.prefixes[int(record)]
            blocks = calibration_blocks(
                prefix,
                prefix_eyes,
                cache[calibration_source][indices],
                cache["eyes"][indices],
                window,
                policy,
            )
            model, detail = fit_reference_regression(
                blocks, penalty=recipe["penalty"], robust=recipe["robust"]
            )
            self.fit_cache[key] = (model, detail)
        return self.fit_cache[key]

    def predict(self, split, recipe):
        cache = self.caches[split]
        neural = self.gates_and_neural(split)
        predictions = np.empty_like(cache["raw"], dtype=float)
        counterfactual = np.empty_like(predictions)
        flags = {}
        diagnostics = []
        for record, indices in records(cache):
            ok = True
            for position, index in enumerate(indices):
                r = neural[index]
                if recipe["family"] == "identity":
                    predictions[index], counterfactual[index] = (
                        cache["raw"][index],
                        cache["clean"][index],
                    )
                    continue
                if recipe["family"] == "historical_replay":
                    ok = ok and branch_vmd_valid(r, recipe, 0) and branch_vmd_valid(r, recipe, 1)
                    predictions[index] = cache["raw"][index] + recipe["strength"] * (
                        r["historical"] - cache["raw"][index]
                    )
                    counterfactual[index] = cache["clean"][index] + recipe["strength"] * (
                        r["historical_clean"] - cache["clean"][index]
                    )
                    continue
                model, detail = self.fit(split, record, indices, position, recipe)
                ok = ok and detail["converged"]
                prefix_means = self.prefixes[int(record)][1].mean(axis=-1)
                for branch, source in enumerate(["raw", "clean"]):
                    branch_model, branch_detail = self.fit(
                        split, record, indices, position, recipe, source=source
                    )
                    ok = ok and branch_detail["converged"] and branch_vmd_valid(r, recipe, branch)
                    effective_model = branch_model
                    gains = r["gains" if branch == 0 else "clean_gains"].copy()
                    if recipe["gains"] == "mode_pooled_frontal":
                        raw_model, _ = self.fit(
                            split, record, indices, position, dict(recipe, fit="global_train")
                        )
                        coefficients = np.asarray(raw_model["coefficients"]).copy()
                        association = r["mode_corr" if branch == 0 else "clean_mode_corr"][
                            REGIONS["frontal"]
                        ]
                        selected = (
                            np.max(np.nan_to_num(np.abs(association), nan=0.0), axis=-1)
                            >= recipe["mode_threshold"]
                        )
                        frontal_coefficients = np.asarray(branch_model["coefficients"]).reshape(
                            7, 3, 2
                        )
                        coefficients[REGIONS["frontal"]] = np.sum(
                            frontal_coefficients * selected[..., None], axis=1
                        )
                        if recipe.get("residual_artifact", False):
                            # Common-design OLS/ridge is linear in its output:
                            # beta(residual)=beta(raw)-sum_k beta(mode_k).
                            # Subtract the fitted ocular part, retaining the
                            # residual waveform's neural remainder.
                            matched_raw, matched_detail = self.fit(
                                split,
                                record,
                                indices,
                                position,
                                dict(recipe, fit="global_train_mode_raw"),
                            )
                            ok = ok and matched_detail["converged"]
                            coefficients[REGIONS["frontal"]] += np.asarray(
                                matched_raw["coefficients"]
                            ) - frontal_coefficients.sum(axis=1)
                        effective_model = dict(raw_model, coefficients=coefficients.tolist())
                        gains[:] = 1
                    elif recipe["gains"] == "unit":
                        gains[:] = 1
                    elif recipe["gains"] == "regional_historical":
                        gains[REGIONS["nonfrontal"]] = 1
                    if recipe["gains"] not in {"unit", "mode_pooled_frontal"}:
                        gains = 1 + recipe.get("gain_blend", 1.0) * (gains - 1)
                    # Frozen historical neural gains are zeroed for unavailable
                    # cached VMD channels, retaining the original passthrough.
                    if recipe["gains"] != "unit":
                        affected = (
                            REGIONS["frontal"]
                            if recipe["gains"] in {"regional_historical", "mode_pooled_frontal"}
                            else REGIONS["whole"]
                        )
                        for channel in affected:
                            if not r["valid" if branch == 0 else "clean_valid"][channel]:
                                gains[channel] = 0
                    destination = predictions if branch == 0 else counterfactual
                    destination[index] = apply_coefficients(
                        cache[source][index],
                        cache["eyes"][index],
                        effective_model,
                        baseline=recipe["reference_baseline"],
                        prefix_means=prefix_means,
                        gains=gains,
                        gate=r["dirty_gate" if branch == 0 else "clean_gate"],
                        strength=recipe["strength"],
                    )
                diagnostics.append(
                    dict(
                        record=int(record),
                        window=position,
                        samples=detail["samples"],
                        blocks=detail["block_samples"],
                        converged=detail["converged"],
                        physical_coefficients=model["coefficients"],
                        clean_input_coefficients=branch_model["coefficients"],
                        dirty_vmd_valid=branch_vmd_valid(r, recipe, 0),
                        clean_vmd_valid=branch_vmd_valid(r, recipe, 1),
                        clean_input_refit=recipe["fit"] in {"window", "pooled_past"},
                    )
                )
            flags[int(record)] = ok
        if not np.isfinite(predictions).all() or not np.isfinite(counterfactual).all():
            raise RuntimeError("Nonfinite candidate output")
        return predictions, counterfactual, flags, diagnostics

    def score(self, split, recipe, arrays=None, save=False):
        cache = self.caches[split]
        key = "refine-" + identity(recipe)[:12]
        if arrays is None:
            arrays = self.predict(split, recipe)
        prediction, counterfactual, flags, diagnostics = arrays
        rows, channels = [], []
        for record, indices in records(cache):
            metric, _, per_channel = evaluate_windows(
                prediction[indices],
                counterfactual[indices],
                cache["clean"][indices],
                self.baseline_cc[(split, int(record))],
                flags[int(record)],
                eyes=cache["eyes"][indices],
                raw=cache["raw"][indices],
            )
            row = dict(config_id=key, split=split, record=int(record), **metric)
            for region in ["frontal", "nonfrontal"]:
                row[region + "_snr_db"] = float(
                    np.mean(
                        [
                            paired(p[REGIONS[region]], t[REGIONS[region]])["pooled_window_snr_db"]
                            for p, t in zip(prediction[indices], cache["clean"][indices])
                        ]
                    )
                )
            for axis, name in enumerate(["heog", "veog"]):
                row[name + "_abs"] = float(
                    np.mean(
                        [
                            np.abs(correlations(p, e)[:, axis]).mean()
                            for p, e in zip(prediction[indices], cache["eyes"][indices])
                        ]
                    )
                )
            rows.append(row)
            if save:
                for value in per_channel:
                    window, channel = value["window"], value["channel"]
                    index = indices[window]
                    change = preservation(
                        counterfactual[index, channel : channel + 1],
                        cache["clean"][index, channel : channel + 1],
                    )
                    channels.append(
                        dict(
                            config_id=key,
                            split=split,
                            record=int(record),
                            start=int(cache["keys"][index, 1]),
                            channel_row=channel + 1,
                            **value,
                            **{"clean_" + k: v for k, v in change.items()},
                        )
                    )
        summary = dict(
            config_id=key,
            split=split,
            recipe=recipe,
            records=len(rows),
            failed_records=sum(not r["status"] for r in rows),
            eligible=all(r["eligible"] for r in rows),
            defined=all(r["defined"] for r in rows),
            **{
                k: float(np.mean([r[k] for r in rows]))
                for k in [
                    "snr_db",
                    "frontal_snr_db",
                    "nonfrontal_snr_db",
                    "relative_change",
                    "alpha_error_db",
                    "beta_error_db",
                    "covariance_relative_error",
                    "dirty_clean_cc",
                    "heog_abs",
                    "veog_abs",
                ]
            },
        )
        if save:
            atomic_npz(
                self.output / "selected" / f"{key}-{split}.npz",
                dict(
                    raw=cache["raw"],
                    clean=cache["clean"],
                    eyes=cache["eyes"],
                    keys=cache["keys"],
                    prediction=prediction,
                    clean_output=counterfactual,
                ),
            )
            write_csv(self.output / "selected" / f"{key}-{split}-channels.csv", channels)
            save_json(
                self.output / "selected" / f"{key}-{split}-diagnostics.json", json_safe(diagnostics)
            )
            self.record_rows.extend(rows)
        return summary, arrays

    def preflight(self):
        # A fixed two-record training check; all training records remain outside
        # validation ranking. This implementation does not fine-tune weights.
        recipe = dict(
            family="reference_refinement",
            fit="prefix",
            penalty=0.001,
            robust=False,
            reference_baseline="zero",
            gains="regional_historical",
            strength=1.0,
        )
        cache = self.caches["train"]
        rows = []
        for record, indices in list(records(cache))[:2]:
            fitted, detail = self.fit("train", record, indices, 0, recipe)
            if not detail["converged"]:
                raise RuntimeError("Simple prefix-fit preflight failed")
            rows.append(
                dict(
                    record=int(record),
                    reference_condition=detail["reference_condition_number"],
                    samples=detail["samples"],
                )
            )
        save_json(
            self.output / "preflight.json",
            dict(records=rows, source="training dirty EEG/EOG only", threshold=self.threshold),
        )
        event(
            self.output,
            event="regression_preflight_complete",
            records=rows,
            threshold=self.threshold,
        )

    def validate(self):
        baseline = dict(family="historical_replay", strength=1.0)
        original, _ = self.score("val", baseline)
        if not np.isclose(original["snr_db"], 18.43121910095215, atol=0.005, rtol=0):
            raise RuntimeError("Historical validation replay differs: " + str(original["snr_db"]))
        rows = []
        menu = (
            [dict(family="identity")]
            + [dict(family="historical_replay", strength=s) for s in [0.75, 1.0, 1.25]]
            + recipes()
        )
        for index, recipe in enumerate(menu):
            if time.monotonic() - self.started > self.spec.get("budget_seconds", 3600):
                raise RuntimeError("Refinement budget reached")
            iteration_start = time.perf_counter()
            summary, arrays = self.score("val", recipe)
            summary["iteration_seconds"] = time.perf_counter() - iteration_start
            rows.append(summary)
            self.predictions[summary["config_id"]] = arrays
            if index % 12 == 0 or index == len(menu) - 1:
                write_csv(
                    self.output / "validation_candidates.csv",
                    [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in rows],
                )
                event(
                    self.output,
                    event="regression_validation_progress",
                    completed=index + 1,
                    total=len(menu),
                    leader=max(rows, key=lambda r: r["snr_db"]),
                    qualified=sum(r["eligible"] and not r["failed_records"] for r in rows),
                )
        self.validation = rows
        # Preserve category controls: a unit-regression winner must never be
        # described as evidence that VMD or ASR added value.
        selected = {}
        valid = [r for r in rows if r["defined"] and r["failed_records"] == 0]
        for label, pool in [
            ("best_qualified", [r for r in valid if r["eligible"]]),
            (
                "best_regional_qualified",
                [
                    r
                    for r in valid
                    if r["eligible"] and r["recipe"].get("gains") == "regional_historical"
                ],
            ),
            (
                "best_vmd_qualified",
                [
                    r
                    for r in valid
                    if r["eligible"] and r["recipe"].get("gains") == "historical_all"
                ],
            ),
            (
                "best_traditional_vmd_teacher",
                [
                    r
                    for r in valid
                    if r["eligible"] and r["recipe"].get("gains") == "mode_pooled_frontal"
                ],
            ),
            (
                "best_pooled_teacher",
                [r for r in valid if r["eligible"] and r["recipe"].get("fit") == "global_train"],
            ),
            ("experimental_leader", valid),
            ("historical_control", [r for r in rows if r["defined"] and r["recipe"] == baseline]),
        ]:
            if not pool:
                continue
            best = max(pool, key=lambda r: r["snr_db"])
            selected.setdefault(
                best["config_id"],
                dict(
                    recipe=best["recipe"],
                    validation_snr_db=best["snr_db"],
                    validation_eligible=best["eligible"],
                    roles=[],
                ),
            )["roles"].append(label)
        self.selection = dict(
            candidates=selected,
            qualification="Preservation/fidelity qualification before SNR ranking; previously exposed records",
        )
        frozen = self.output / "selection.json"
        if frozen.exists() and json.loads(frozen.read_text()) != json_safe(self.selection):
            raise ValueError("Frozen teacher selection differs")
        save_json(frozen, json_safe(self.selection))
        for key, item in selected.items():
            self.score("val", item["recipe"], self.predictions[key], save=True)
        event(self.output, event="regression_selection_frozen", **self.selection)
        return self.selection

    def test(self):
        summaries = []
        for key, item in self.selection["candidates"].items():
            summary, _ = self.score("test", item["recipe"], save=True)
            summary["roles"] = "; ".join(item["roles"])
            summaries.append(summary)
            if "historical_control" in item["roles"] and not np.isclose(
                summary["snr_db"], 17.92721127025221, atol=0.005, rtol=0
            ):
                raise RuntimeError("Historical test replay differs: " + str(summary["snr_db"]))
            event(self.output, event="regression_test_result", **summary)
        self.test_rows = summaries
        write_csv(
            self.output / "selected_test_results.csv",
            [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in summaries],
        )
        write_csv(self.output / "selected_record_metrics.csv", self.record_rows)
        save_json(
            self.output / "summary.json",
            json_safe(
                dict(
                    results=summaries,
                    selection=self.selection,
                    historical_weights_retrained=False,
                    paired_clean_runtime_fit=False,
                    limitation="Development-exposed recording split and shared semisynthetic mixing; no independent generalization claim",
                )
            ),
        )
        return summaries
