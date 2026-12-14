"""Broad EOG-assisted frontal VMD grid paired with nonfrontal ASR.

Only frontal cleaning consumes measured HEOG/VEOG. Nonfrontal ASR consumes
its EEG prefix and EEG waveform. The separate regional teacher experiment
also tests regression before ASR; it is never conflated with this pure-ASR arm.
"""

import json
import time
import numpy as np
from .full_eeg_sweep import FullEEGSweep, fronts, backs
from .campaign_contracts import REGIONS, identity, records, event, atomic_npz, json_safe
from .nonreg_campaign import write_csv
from .nonreg_frontal import _decompose, rolling_mvmd_decompose
from .metrics import correlations
from .regression_refinement import (
    fit_reference_regression,
    predict_reference_artifact,
    reference_associations,
)


def eog_fronts():
    result = []
    for recipe in fronts():
        if recipe["family"] in {"vmd_wavelet", "mvmd_wavelet"}:
            for threshold in [0.1, 0.3, 0.5]:
                result.append(
                    dict(
                        family=recipe["family"].replace("_wavelet", "_eog"),
                        modes=recipe["modes"],
                        alpha=recipe["alpha"],
                        max_iterations=2000,
                        tolerance=1e-6,
                        mode_threshold=threshold,
                        shared_eog_gate=0.6,
                        ridge=0.001,
                        reference_baseline="zero",
                        residual_artifact=True,
                    )
                )
        else:
            result.append(recipe)
    return result


class FullEOGSweep(FullEEGSweep):
    def __init__(self, *args, **kwargs):
        self.mode_cache = {}
        super().__init__(*args, **kwargs)

    def candidate_recipes(self, domain):
        return eog_fronts() if domain == "frontal" else backs()

    def evaluate_selected(self):
        result = super().evaluate_selected()
        from .data import save_json

        save_json(
            self.output / "summary.json",
            dict(
                results=result,
                selection=self.selection,
                runtime_inputs=["contaminated EEG", "measured HEOG", "measured VEOG"],
                evaluation_eyes_only=False,
                frontal="VMD/EOG mode correction",
                nonfrontal="ASR without EOG regression",
                split="development-exposed recording split; not independent subject validation",
            ),
        )
        path = self.output / "index.html"
        text = path.read_text().replace(
            "EEG-only regional comparison", "EOG-assisted frontal VMD plus nonfrontal ASR"
        )
        text = text.replace(
            "EOG and paired truth are offline evaluation only. Spatial controls use paired training targets; VMD/ASR controls do not.",
            "Measured HEOG/VEOG enter frontal VMD correction. Nonfrontal ASR consumes EEG only. Paired-clean EEG is evaluation only.",
        )
        path.write_text(text, encoding="utf-8")
        return result

    def preflight(self):
        results = []
        recipe = next(r for r in eog_fronts() if r.get("modes") == 3 and r.get("alpha") == 2000.0)
        for domain, r in [("frontal", recipe), ("nonfrontal", backs()[-1])]:
            output = self.base(domain, r, "train", 1)
            results.extend(
                dict(domain=domain, record=k, status=v["status"], error=v["error"])
                for k, v in output.items()
            )
        from .data import save_json

        save_json(self.output / "preflight.json", results)
        if not all(row["status"] for row in results):
            raise RuntimeError("EOG-assisted grid preflight failed")
        event(
            self.output,
            event="eegonly_preflight_complete",
            results=results,
            approach="EOG-assisted",
        )

    def base(self, domain, recipe, split, limit=None):
        if domain != "frontal" or recipe["family"] not in {"vmd_eog", "mvmd_eog"}:
            return super().base(domain, recipe, split, limit)
        key = domain + "-" + identity(recipe)[:12]
        memo = (key, split, limit)
        if memo in self.base_memo:
            return self.base_memo[memo]
        cache = self.caches[split]
        channels = REGIONS["frontal"]
        result = {}
        packed = {}
        metadata = {}
        associations = []
        selected = list(records(cache))
        selected = selected[:limit] if limit else selected
        decomposition_key = (split, recipe["family"], recipe["modes"], recipe["alpha"], limit)
        # Adjacent threshold configurations reuse decompositions; keep only one
        # decomposition setting, bounding storage independently of grid size.
        if decomposition_key not in self.mode_cache:
            self.mode_cache = {decomposition_key: {}}
        decompositions = self.mode_cache[decomposition_key]
        for record, ix in selected:
            self.check_budget()
            started = time.perf_counter()
            status = True
            error = None
            details = []
            original = [cache[n][ix][:, channels].astype(float) for n in ["raw", "clean"]]
            output = [x.copy() for x in original]
            event(
                self.output,
                event="eegonly_record_start",
                approach="EOG-assisted",
                domain=domain,
                split=split,
                record=int(record),
                recipe=recipe,
            )
            try:
                for branch, name in enumerate(["raw", "clean"]):
                    for position, index in enumerate(ix):
                        wave = original[branch][position]
                        eyes = cache["eyes"][index]
                        # Gate is recomputed from the actual input branch. It
                        # does not inspect the other branch or a clean target.
                        gate = (
                            np.max(np.abs(reference_associations(wave, eyes)))
                            >= recipe["shared_eog_gate"]
                        )
                        if not gate:
                            continue
                        token = (int(index), branch)
                        if token not in decompositions:
                            if recipe["family"] == "mvmd_eog":
                                modes, residual, info = rolling_mvmd_decompose(
                                    wave,
                                    modes=recipe["modes"],
                                    alpha=recipe["alpha"],
                                    tolerance=recipe["tolerance"],
                                    max_iterations=recipe["max_iterations"],
                                )
                            else:
                                modes, residual, info = _decompose(wave, recipe, 200)
                            decompositions[token] = (modes, residual, info)
                        modes, residual, solver = decompositions[token]
                        solver = solver if isinstance(solver, list) else [solver]
                        valid = not any(d["hit_iteration_limit"] for d in solver)
                        status = status and valid
                        if not valid:
                            continue
                        for ch, vectors in enumerate(modes):
                            cc = correlations(vectors, eyes)
                            selected_modes = np.isfinite(cc).all(axis=1) & (
                                np.max(np.abs(cc), axis=1) >= recipe["mode_threshold"]
                            )
                            # Fit each mode on actual measured references; the
                            # signed coefficients preserve HEOG polarity.
                            fitted, _ = fit_reference_regression(
                                [(vectors, eyes)], penalty=recipe["ridge"]
                            )
                            estimates = predict_reference_artifact(
                                eyes, fitted, baseline=recipe["reference_baseline"]
                            )
                            correction = estimates[selected_modes].sum(axis=0)
                            if recipe["residual_artifact"]:
                                residual_cc = correlations(residual[ch : ch + 1], eyes)[0]
                                if (
                                    np.isfinite(residual_cc).all()
                                    and np.max(np.abs(residual_cc)) >= recipe["mode_threshold"]
                                ):
                                    fitted, _ = fit_reference_regression(
                                        [(residual[ch : ch + 1], eyes)], penalty=recipe["ridge"]
                                    )
                                    correction += predict_reference_artifact(
                                        eyes, fitted, baseline=recipe["reference_baseline"]
                                    )[0]
                            output[branch][position, ch] -= correction
                            for k in range(len(vectors)):
                                associations.append(
                                    dict(
                                        record=int(record),
                                        start=int(cache["keys"][index, 1]),
                                        branch=name,
                                        channel_row=channels[ch] + 1,
                                        mode=k,
                                        heog_cc=float(cc[k, 0]),
                                        veog_cc=float(cc[k, 1]),
                                        selected=bool(selected_modes[k]),
                                        recipe_id=key,
                                    )
                                )
                        details.append(
                            dict(
                                branch=name,
                                start=int(cache["keys"][index, 1]),
                                gate=bool(gate),
                                solver=solver,
                            )
                        )
                if not all(a.shape == original[0].shape and np.isfinite(a).all() for a in output):
                    raise RuntimeError("Invalid VMD/EOG output")
                if not status:
                    error = "VMD solver iteration limit; passthrough retained and disqualified"
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                status = False
                error = type(exc).__name__ + ": " + str(exc)
                output = original
            result[int(record)] = dict(dirty=output[0], clean=output[1], status=status, error=error)
            packed[f"r{record}_dirty"], packed[f"r{record}_clean"] = output
            metadata[str(record)] = dict(
                status=status,
                error=error,
                runtime_seconds=time.perf_counter() - started,
                diagnostics=details,
            )
            packed["metadata_json"] = np.asarray(
                json.dumps(json_safe(dict(recipe=recipe, completed=metadata)), sort_keys=True)
            )
            atomic_npz(self.output / "components" / f"{key}-{split}.npz", packed)
            event(
                self.output,
                event="eegonly_record_end",
                approach="EOG-assisted",
                domain=domain,
                split=split,
                record=int(record),
                status=status,
                error=error,
                runtime_seconds=metadata[str(record)]["runtime_seconds"],
            )
        write_csv(self.output / "components" / f"{key}-{split}-mode-associations.csv", associations)
        self.base_memo[memo] = result
        return result
