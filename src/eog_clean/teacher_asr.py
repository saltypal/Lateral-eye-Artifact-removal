"""Frozen frontal VMD teachers paired with independently calibrated nonfrontal ASR.

Validation chooses recipes; paired targets are used only by scoring and the
separate clean-input preservation replay. No student is trained here.
"""

from __future__ import annotations

import itertools
import json
import time
from importlib.metadata import version

import numpy as np

from .campaign_contracts import REGIONS, atomic_npz, event, identity, json_safe, records
from .data import save_json
from .historical_refinement import HistoricalRefinement, apply_coefficients
from .nonreg_asr import transform_nonfrontal_asr
from .nonreg_campaign import compose, to_contiguous, to_windows, write_csv
from .regression_refinement import reference_associations


def front_recipes():
    return [dict(family="identity"), dict(family="historical_replay", strength=1.0)] + [
        dict(
            family="reference_refinement",
            fit="global_train_modes",
            penalty=1e-4,
            robust=False,
            reference_baseline="zero",
            gains="mode_pooled_frontal",
            mode_threshold=t,
            residual_artifact=True,
            strength=1.0,
        )
        for t in [0.1, 0.3, 0.5]
    ]


def base_recipes():
    return [
        dict(family=f, cutoff=c, calibration=p)
        for f, c, p in itertools.product(
            ["standard", "riemannian_windowed"],
            [5.0, 10.0, 20.0, 30.0],
            ["automatic", "quiet_contiguous"],
        )
    ] + [
        dict(family=f, cutoff=c, calibration="automatic")
        for f, c in itertools.product(["dbscan", "gev"], [5.0, 10.0, 20.0, 30.0])
    ]


def back_recipes():
    return [
        dict(family="identity", route="raw"),
        dict(family="preclean_only", route="eog_preclean"),
    ] + [
        dict(family="asr", route=route, base=base, strength=s, gated=g)
        for base, route, s, g in itertools.product(
            base_recipes(), ["raw", "eog_preclean"], [0.5, 1.0], [False, True]
        )
    ]


def regional_recipe(front, back):
    return dict(family="regional_teacher", front=front, back=back)


def fit_asr(prefix, recipe, fs=200):
    """Fit solely the matching dirty EEG prefix, with audited retained support."""
    from mne_denoise.asr import ASR, JugglerASR

    if version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited mne-denoise==0.0.3")
    x = np.asarray(prefix, float)
    if x.ndim != 2 or x.shape[0] != 12 or not np.isfinite(x).all():
        raise ValueError("Require finite 12-channel calibration prefix")
    start, stop = 0, x.shape[-1]
    policy, family = recipe["calibration"], recipe["family"]
    if policy == "quiet_contiguous":
        if family not in {"standard", "riemannian_windowed"}:
            raise ValueError("Quiet manual calibration applies only to ASR")
        length = 2 * fs
        if x.shape[-1] < length:
            raise ValueError("Prefix shorter than two seconds")
        center = np.median(x, axis=1, keepdims=True)
        scale = 1.4826 * np.median(np.abs(x - center), axis=1, keepdims=True)
        scale = np.maximum(scale, np.finfo(float).eps * max(1.0, np.abs(x).max()))
        power = np.mean(((x - center) / scale) ** 2, axis=0)
        start = int(np.argmin(np.convolve(power, np.ones(length) / length, mode="valid")))
        stop = start + length
    elif policy != "automatic":
        raise ValueError("Unknown calibration policy")
    common = dict(
        sfreq=fs,
        cutoff=float(recipe["cutoff"]),
        window_length=float(recipe.get("window_length", 0.5)),
        max_dims=float(recipe.get("max_dims", 0.33)),
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    if family in {"standard", "riemannian_windowed"}:
        model = ASR(
            **common,
            method=family,
            calibration="manual" if policy == "quiet_contiguous" else "auto",
        )
    elif family in {"dbscan", "gev"}:
        model = JugglerASR(**common, strategy=family, selection_filter_kind="asr")
    else:
        raise ValueError("Unknown ASR family")
    calibration = x[:, start:stop]
    model.fit(calibration)
    info = model.calibration_info_
    mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if mask is None or np.shape(mask) != (calibration.shape[-1],):
        raise RuntimeError("Missing or malformed retained calibration mask")
    mask = np.asarray(mask, bool)
    retained = calibration[:, mask]
    rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(axis=1, keepdims=True)))
        if retained.size
        else 0
    )
    if mask.sum() < 2 * fs or rank != 12:
        raise RuntimeError(
            f"Insufficient unique retained calibration: {mask.sum()} samples, rank {rank}/12"
        )
    return model, dict(
        selected_start=start,
        selected_stop=stop,
        retained_unique_samples=int(mask.sum()),
        rank=rank,
        paired_clean_used=False,
        quiet_intervals_concatenated=False,
    )


class RegionalTeacher(HistoricalRefinement):
    def __init__(self, input_root, output, spec, checkpoint):
        super().__init__(input_root, output, spec, checkpoint)
        self.front_cache, self.route_cache, self.base_cache = {}, {}, {}
        save_json(
            self.output / "regional_teacher_contract.json",
            dict(
                fronts=front_recipes(),
                backs=back_recipes(),
                pairs=970,
                asr_included=True,
                budget_seconds=spec.get("budget_seconds", 5400),
                student_training=False,
                calibration="matching dirty route prefix only; clean branch clones fitted state",
                all19_scoring=True,
                pure_asr_route="raw",
                regression_plus_asr_route="eog_preclean",
            ),
        )

    def check_budget(self):
        if time.monotonic() - self.started > self.spec.get("budget_seconds", 5400):
            raise RuntimeError("Regional teacher budget reached; no truncated selection permitted")

    def _front(self, split, recipe):
        key = (split, identity(recipe))
        if key not in self.front_cache:
            dirty, clean, _, diagnostics = super().predict(split, recipe)
            neural = self.gates_and_neural(split)
            flags = {}
            for record, indices in records(self.caches[split]):
                # Nonfrontal decomposition never disqualifies a frontal component.
                flags[int(record)] = all(
                    recipe["family"] == "identity"
                    or all(
                        not neural[i][gate] or np.asarray(neural[i][mask])[REGIONS["frontal"]].all()
                        for gate, mask in [("dirty_gate", "valid"), ("clean_gate", "clean_valid")]
                    )
                    for i in indices
                )
            if recipe["family"] == "reference_refinement":
                flags = {
                    r: ok and all(d["converged"] for d in diagnostics if d["record"] == r)
                    for r, ok in flags.items()
                }
            component = (
                dirty[:, REGIONS["frontal"]],
                clean[:, REGIONS["frontal"]],
                flags,
                diagnostics,
            )
            self.front_cache[key] = component
            self._save_component(split, "front", recipe, component)
        return self.front_cache[key]

    def _route(self, split, route):
        key = (split, route)
        if key not in self.route_cache:
            cache = self.caches[split]
            if route == "raw":
                self.route_cache[key] = (
                    cache["raw"],
                    cache["clean"],
                    {int(r): True for r, _ in records(cache)},
                    [],
                )
            elif route == "eog_preclean":
                recipe = dict(
                    family="reference_refinement",
                    fit="global_train",
                    penalty=0.01,
                    robust=False,
                    reference_baseline="zero",
                    gains="unit",
                    strength=1.0,
                )
                self.route_cache[key] = super().predict(split, recipe)
            else:
                raise ValueError("Unknown ASR input route")
        return self.route_cache[key]

    def _prefix(self, split, record, indices, route):
        prefix, eyes = self.prefixes[int(record)]
        if prefix.shape != (19, 2000):
            raise ValueError("Expected fixed 19x2000 dirty calibration prefix")
        if route == "raw":
            return prefix[REGIONS["nonfrontal"]]
        recipe = dict(fit="global_train", penalty=0.01, robust=False)
        model, detail = self.fit(split, record, indices, 0, recipe)
        if not detail["converged"]:
            raise RuntimeError("Training EOG preclean fit failed")
        gate = float(np.nanmax(np.abs(reference_associations(prefix, eyes)))) >= self.threshold
        preclean = apply_coefficients(
            prefix,
            eyes,
            model,
            baseline="zero",
            prefix_means=None,
            gains=np.ones((19, 2)),
            gate=gate,
        )
        return preclean[REGIONS["nonfrontal"]]

    def _base(self, split, route, recipe):
        key = (split, route, identity(recipe))
        if key in self.base_cache:
            return self.base_cache[key]
        dirty, clean, route_flags, _ = self._route(split, route)
        predicted, counter = (
            dirty[:, REGIONS["nonfrontal"]].copy(),
            clean[:, REGIONS["nonfrontal"]].copy(),
        )
        flags, diagnostics = {}, []
        for record, indices in records(self.caches[split]):
            self.check_budget()
            started = time.perf_counter()
            fields = dict(split=split, record=int(record), route=route, **recipe)
            event(self.output, event="regional_asr_fit_start", **fields)
            ok, exception = bool(route_flags[int(record)]), None
            try:
                prefix = self._prefix(split, record, indices, route)
                state, detail = fit_asr(prefix, recipe)
                # Each transform clones the same fitted state; neither branch can
                # alter the other branch or a later record's calibration.
                d, dd = transform_nonfrontal_asr(state, to_contiguous(predicted[indices]))
                c, cd = transform_nonfrontal_asr(state, to_contiguous(counter[indices]))
                predicted[indices] = to_windows(d, len(indices), dirty.shape[-1])
                counter[indices] = to_windows(c, len(indices), dirty.shape[-1])
                detail.update(dirty_transform=dd, clean_transform=cd)
            except Exception as error:
                ok, exception = False, f"{type(error).__name__}: {error}"
                detail = dict(fallback="matching route passthrough", exception=exception)
            flags[int(record)] = ok
            row = dict(
                **fields,
                status=ok,
                exception=exception,
                runtime_seconds=time.perf_counter() - started,
                diagnostics=detail,
            )
            diagnostics.append(row)
            event(self.output, event="regional_asr_fit_complete", **row)
        component = predicted, counter, flags, diagnostics
        self.base_cache[key] = component
        return component

    def _save_component(self, split, kind, recipe, component):
        dirty, clean, flags, diagnostics = component
        atomic_npz(
            self.output / "components" / f"{kind}-{identity(recipe)[:16]}-{split}.npz",
            dict(
                dirty=dirty,
                clean=clean,
                metadata=np.asarray(
                    json.dumps(
                        json_safe(dict(recipe=recipe, flags=flags, diagnostics=diagnostics)),
                        sort_keys=True,
                    )
                ),
            ),
        )

    def _back(self, split, recipe):
        route_dirty, route_clean, route_flags, route_diag = self._route(split, recipe["route"])
        dirty, clean = route_dirty[:, REGIONS["nonfrontal"]], route_clean[:, REGIONS["nonfrontal"]]
        if recipe["family"] != "asr":
            result = dirty, clean, route_flags, route_diag
        else:
            d, c, flags, diagnostics = self._base(split, recipe["route"], recipe["base"])
            neural = self.gates_and_neural(split)
            gd = (
                np.asarray([r["dirty_gate"] for r in neural])[:, None, None]
                if recipe["gated"]
                else 1.0
            )
            gc = (
                np.asarray([r["clean_gate"] for r in neural])[:, None, None]
                if recipe["gated"]
                else 1.0
            )
            result = (
                dirty + recipe["strength"] * gd * (d - dirty),
                clean + recipe["strength"] * gc * (c - clean),
                flags,
                diagnostics,
            )
        return result

    def predict(self, split, recipe):
        if recipe["family"] != "regional_teacher":
            return super().predict(split, recipe)
        front, back = self._front(split, recipe["front"]), self._back(split, recipe["back"])
        cache = self.caches[split]
        dirty, clean = compose(cache["raw"], cache["clean"], front[:2], back[:2])
        return (
            dirty,
            clean,
            {r: bool(ok and back[2][r]) for r, ok in front[2].items()},
            front[3] + back[3],
        )

    def preflight(self):
        # Restrict the calibration check to the first training record, never a target.
        record, indices = next(records(self.caches["train"]))
        recipe = dict(family="standard", cutoff=10.0, calibration="quiet_contiguous")
        event(self.output, event="regional_preflight_start", record=int(record), recipe=recipe)
        state, detail = fit_asr(self._prefix("train", record, indices, "raw"), recipe)
        values = to_contiguous(self.caches["train"]["raw"][indices][:, REGIONS["nonfrontal"]])
        output, diagnostic = transform_nonfrontal_asr(state, values)
        if output.shape != values.shape or not np.isfinite(output).all():
            raise RuntimeError("Regional preflight output contract failed")
        save_json(
            self.output / "preflight.json",
            json_safe(
                dict(
                    record=int(record),
                    recipe=recipe,
                    calibration=detail,
                    transform=diagnostic,
                    student_training=False,
                )
            ),
        )
        event(
            self.output, event="regression_preflight_complete", record=int(record), asr_invoked=True
        )

    def validate(self):
        historical = dict(family="historical_replay", strength=1.0)
        original, _ = self.score("val", historical)
        if not np.isclose(original["snr_db"], 18.43121910095215, atol=0.005, rtol=0):
            raise RuntimeError("Historical validation replay differs")
        rows = []
        # Back-major order computes each effective component once for persistence;
        # only base transforms and five frontal outputs remain in memory.
        for back in back_recipes():
            self.check_budget()
            component = self._back("val", back)
            self._save_component("val", "back", back, component)
            for front in front_recipes():
                self.check_budget()
                recipe = regional_recipe(front, back)
                f = self._front("val", front)
                cache = self.caches["val"]
                d, c = compose(cache["raw"], cache["clean"], f[:2], component[:2])
                arrays = (
                    d,
                    c,
                    {r: bool(ok and component[2][r]) for r, ok in f[2].items()},
                    f[3] + component[3],
                )
                summary, _ = self.score("val", recipe, arrays=arrays)
                rows.append(summary)
                if len(rows) % 10 == 0:
                    write_csv(
                        self.output / "validation_candidates.csv",
                        [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in rows],
                    )
                    event(
                        self.output,
                        event="regression_validation_progress",
                        completed=len(rows),
                        total=970,
                        latest=summary,
                        leader=max(rows, key=lambda r: r["snr_db"]),
                    )
        if len(rows) != 970:
            raise RuntimeError("Incomplete regional menu")
        # Historical all19 replay is an explicit additional control, never an active hybrid.
        rows.append(original)
        write_csv(
            self.output / "validation_candidates.csv",
            [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in rows],
        )
        self.validation = rows
        selected = {}
        valid = [r for r in rows if r["defined"] and r["failed_records"] == 0]

        def active(row, route):
            recipe = row["recipe"]
            return (
                recipe["family"] == "regional_teacher"
                and recipe["front"]["family"] != "identity"
                and recipe["back"]["family"] == "asr"
                and recipe["back"]["route"] == route
            )

        pools = [
            (
                "best_qualified_pure_asr_active_hybrid",
                [r for r in valid if r["eligible"] and active(r, "raw")],
            ),
            (
                "best_qualified_regression_plus_asr_active_hybrid",
                [r for r in valid if r["eligible"] and active(r, "eog_preclean")],
            ),
            ("experimental_pure_asr_leader", [r for r in valid if active(r, "raw")]),
            ("historical_control", [original]),
        ]
        for label, back in [
            ("frontal_vmd_identity_back_control", back_recipes()[0]),
            ("frontal_vmd_preclean_back_control", back_recipes()[1]),
        ]:
            control = regional_recipe(front_recipes()[2], back)
            pools.append((label, [r for r in rows if r["recipe"] == control]))
        for role, pool in pools:
            if not pool:
                continue
            best = max(pool, key=lambda r: r["snr_db"])
            selected.setdefault(
                best["config_id"],
                dict(
                    recipe=best["recipe"],
                    roles=[],
                    validation_snr_db=best["snr_db"],
                    validation_eligible=best["eligible"],
                ),
            )["roles"].append(role)
        self.selection = dict(
            candidates=selected,
            qualification="Validation-only selection; preservation-qualified active hybrids kept separate by ASR input route",
            student_training=False,
            regional_candidates=970,
            historical_control_additional=True,
        )
        frozen = self.output / "selection.json"
        if frozen.exists() and json.loads(frozen.read_text()) != json_safe(self.selection):
            raise ValueError("Frozen teacher selection differs")
        save_json(frozen, json_safe(self.selection))
        for item in selected.values():
            self.score("val", item["recipe"], save=True)
        event(self.output, event="regression_selection_frozen", **self.selection)
        # Avoid carrying validation ASR arrays into test replay.
        self.base_cache.clear()
        return self.selection
