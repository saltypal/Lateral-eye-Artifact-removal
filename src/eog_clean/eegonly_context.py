"""Full19 EEG context followed by frontal VMD and nonfrontal ASR residual controls."""

import itertools
import json
import time
import numpy as np
from . import eegonly_spectral as spectral
from . import eegonly_learned as learned
from .regional_runtime import RegionalCleaner
from .nonreg_campaign import NonregCampaign, write_csv
from .campaign_contracts import REGIONS, records, identity, atomic_npz, event, json_safe
from .campaign_metrics import evaluate_windows
from .metrics import paired, correlations, preservation
from .data import save_json


IDENTITY = dict(recipe=dict(family="identity"), strength=0.0, gated=False)


def preclean(values, model, strength=1.0, gate=None):
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Strength must be in[0,1]")
    if model is None:
        return np.asarray(values, float).copy()
    output, _ = spectral.transform(values, model)
    weight = (
        learned.weights(np.asarray(values) - output, gate)
        if gate is not None
        else np.ones(values.shape[-1])
    )
    return np.asarray(values) + strength * weight[None] * (output - values)


class ContextCleaner:
    """Offline EEG-only public system; targets and EOG are not inference inputs."""

    def __init__(
        self, global_model, global_strength, global_gate, frontal_config, nonfrontal_config
    ):
        self.model = global_model
        self.strength = global_strength
        self.gate = global_gate
        self.regional = RegionalCleaner(frontal_config, nonfrontal_config)

    def fit(self, prefix):
        self.regional.fit(preclean(prefix, self.model, self.strength, self.gate))
        return self

    def transform_windows(self, eeg_windows):
        values = np.stack([preclean(w, self.model, self.strength, self.gate) for w in eeg_windows])
        return self.regional.transform_windows(values)


class ContextCampaign(NonregCampaign):
    def __init__(self, input_root, output, spec):
        super().__init__(
            input_root,
            output,
            spec,
            no_regression=False,
            comparison_configuration=dict(
                runtime_inputs=["contaminated EEG"],
                global_context_channels=19,
                paired_training_targets=True,
                global_preservation_weights=[0.0, 1.0, 10.0],
                global_strengths=[0.5, 1.0],
                global_gated=[False, True],
                regional_residual_control=True,
            ),
        )
        self.models = {}
        self.gates = {}
        self.global_cache = {}
        self.regional_cache = {}
        self.rows = []

    def model(self, recipe):
        if recipe.get("identity"):
            return None, None
        weight = recipe["weight"]
        if weight not in self.models:
            train = self.caches["train"]
            self.models[weight] = spectral.fit(
                train["raw"], train["clean"], preservation_weight=weight
            )
            self.gates[weight] = learned.fit_gate(train["clean"], self.models[weight])
            save_json(self.output / f"full19-model-{weight}.json", self.models[weight])
            save_json(self.output / f"full19-gate-{weight}.json", self.gates[weight])
        return self.models[weight], self.gates[weight] if recipe["gated"] else None

    def preflight(self):
        recipe = dict(weight=0.0, strength=1.0, gated=True)
        self.model(recipe)  # Fit with the complete training split first.
        original = self.caches["train"]
        ix = np.concatenate([indices for _, indices in list(records(original))[:2]])
        try:
            self.caches["train"] = {name: values[ix] for name, values in original.items()}
            front = dict(
                recipe=dict(family="mvmd_wavelet", modes=3, alpha=500.0, max_iterations=2000),
                strength=0.5,
                gated=True,
            )
            back = dict(
                recipe=dict(family="standard", cutoff=10.0, calibration="quiet_contiguous"),
                strength=0.25,
                gated=True,
            )
            results = []
            for domain, cfg in [("frontal", front), ("nonfrontal", back)]:
                result = self.regional_outputs(recipe, domain, cfg, "train")
                results.extend(dict(domain=domain, **row) for row in result["diagnostics"])
            if not all(r["status"] for r in results):
                raise RuntimeError("Context training preflight failed")
            save_json(self.output / "preflight.json", results)
            event(self.output, event="context_preflight_complete", results=results)
        finally:
            self.caches["train"] = original

    def global_outputs(self, recipe, split):
        key = identity(recipe)[:12]
        memo = (key, split)
        if memo in self.global_cache:
            return self.global_cache[memo]
        self.check_budget()
        cache = self.caches[split]
        model, gate = self.model(recipe)
        started = time.perf_counter()
        result = {
            name: np.stack(
                [preclean(w, model, recipe.get("strength", 0.0), gate) for w in cache[field]]
            )
            for name, field in [("dirty", "raw"), ("clean", "clean")]
        }
        result["prefixes"] = {
            int(r): preclean(self.prefixes[int(r)][0], model, recipe.get("strength", 0.0), gate)
            for r, _ in records(cache)
        }
        result["seconds"] = time.perf_counter() - started
        atomic_npz(
            self.output / "components" / f"global-{key}-{split}.npz",
            dict(
                dirty=result["dirty"],
                clean=result["clean"],
                metadata_json=np.array(json.dumps(dict(recipe=recipe, seconds=result["seconds"]))),
            ),
        )
        self.global_cache[memo] = result
        event(
            self.output,
            event="context_global_complete",
            config=key,
            recipe=recipe,
            split=split,
            seconds=result["seconds"],
        )
        return result

    def regional_outputs(self, global_recipe, domain, cfg, split):
        gkey = identity(global_recipe)[:12]
        key = identity(cfg)[:12]
        memo = (gkey, domain, key, split)
        if memo in self.regional_cache:
            return self.regional_cache[memo]
        source = self.global_outputs(global_recipe, split)
        cache = self.caches[split]
        if cfg["recipe"]["family"] == "identity":
            result = dict(
                dirty=source["dirty"][:, REGIONS[domain]],
                clean=source["clean"][:, REGIONS[domain]],
                flags={int(r): True for r, _ in records(cache)},
                diagnostics=[],
            )
            self.regional_cache[memo] = result
            return result
        result = dict(
            dirty=np.empty_like(source["dirty"][:, REGIONS[domain]]),
            clean=np.empty_like(source["clean"][:, REGIONS[domain]]),
            flags={},
            diagnostics=[],
        )
        for record, ix in records(cache):
            self.check_budget()
            started = time.perf_counter()
            status = True
            error = None
            try:
                runtime = RegionalCleaner(
                    cfg if domain == "frontal" else IDENTITY,
                    cfg if domain == "nonfrontal" else IDENTITY,
                )
                runtime.fit(source["prefixes"][int(record)])
                for field in ["dirty", "clean"]:
                    prediction, _ = runtime.transform_windows(source[field][ix])
                    result[field][ix] = prediction[:, REGIONS[domain]]
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                status = False
                error = type(exc).__name__ + ": " + str(exc)
                for field in ["dirty", "clean"]:
                    result[field][ix] = source[field][ix][:, REGIONS[domain]]
            result["flags"][int(record)] = status
            result["diagnostics"].append(
                dict(
                    record=int(record),
                    status=status,
                    error=error,
                    seconds=time.perf_counter() - started,
                )
            )
        atomic_npz(
            self.output / "components" / f"{gkey}-{domain}-{key}-{split}.npz",
            dict(
                dirty=result["dirty"],
                clean=result["clean"],
                metadata_json=np.array(
                    json.dumps(
                        dict(
                            global_recipe=global_recipe,
                            recipe=cfg,
                            diagnostics=result["diagnostics"],
                        )
                    )
                ),
            ),
        )
        self.regional_cache[memo] = result
        event(
            self.output,
            event="context_region_complete",
            global_id=gkey,
            domain=domain,
            config=cfg,
            split=split,
            diagnostics=result["diagnostics"],
        )
        return result

    def score(self, recipe, split, save=False):
        cache = self.caches[split]
        key = "context-" + identity(recipe)[:12]
        source = self.global_outputs(recipe["global"], split)
        outputs = [source["dirty"].copy(), source["clean"].copy()]
        flags = {int(r): True for r, _ in records(cache)}
        for domain in ["frontal", "nonfrontal"]:
            component = self.regional_outputs(recipe["global"], domain, recipe[domain], split)
            outputs[0][:, REGIONS[domain]] = component["dirty"]
            outputs[1][:, REGIONS[domain]] = component["clean"]
            for record in flags:
                flags[record] = flags[record] and component["flags"][record]
        rows = []
        channel_rows = []
        for record, ix in records(cache):
            metrics, _, per_channel = evaluate_windows(
                outputs[0][ix],
                outputs[1][ix],
                cache["clean"][ix],
                self.baseline_cc[(split, int(record))],
                flags[int(record)],
                eyes=cache["eyes"][ix],
                raw=cache["raw"][ix],
            )
            if save:
                for value in per_channel:
                    window, channel = value["window"], value["channel"]
                    index = ix[window]
                    change = preservation(
                        outputs[1][index, channel : channel + 1],
                        cache["clean"][index, channel : channel + 1],
                    )
                    channel_rows.append(
                        dict(
                            config_id=key,
                            record=int(record),
                            split=split,
                            start=int(cache["keys"][index, 1]),
                            channel_row=channel + 1,
                            assumed_region=next(
                                r
                                for r in ["frontal", "central", "temporal", "posterior"]
                                if channel in REGIONS[r]
                            ),
                            **value,
                            **{"clean_" + k: v for k, v in change.items()},
                        )
                    )
            row = dict(config_id=key, record=int(record), split=split, **metrics)
            row["preservation_eligible"] = bool(
                row["status"]
                and row["defined"]
                and row["relative_change"] <= 0.01
                and row["alpha_error_db"] <= 0.5
                and row["beta_error_db"] <= 0.5
                and row["covariance_relative_error"] <= 0.02
            )
            for region in ["frontal", "nonfrontal"]:
                row[region + "_snr_db"] = float(
                    np.mean(
                        [
                            paired(p[REGIONS[region]], t[REGIONS[region]])["pooled_window_snr_db"]
                            for p, t in zip(outputs[0][ix], cache["clean"][ix])
                        ]
                    )
                )
            for axis, name in enumerate(["heog", "veog"]):
                row[name + "_abs"] = float(
                    np.mean(
                        [
                            np.abs(correlations(p, e)[:, axis]).mean()
                            for p, e in zip(outputs[0][ix], cache["eyes"][ix])
                        ]
                    )
                )
            rows.append(row)
        summary = dict(
            config_id=key,
            split=split,
            recipe=recipe,
            eligible=all(r["eligible"] for r in rows),
            preservation_eligible=all(r["preservation_eligible"] for r in rows),
            defined=all(r["defined"] for r in rows),
            failed_records=sum(not r["status"] for r in rows),
            **{
                k: float(np.mean([r[k] for r in rows]))
                for k in [
                    "snr_db",
                    "frontal_snr_db",
                    "nonfrontal_snr_db",
                    "heog_abs",
                    "veog_abs",
                    "relative_change",
                    "alpha_error_db",
                    "beta_error_db",
                    "covariance_relative_error",
                    "dirty_clean_cc",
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
                    prediction=outputs[0],
                    clean_output=outputs[1],
                ),
            )
            self.rows.extend(rows)
            write_csv(self.output / "selected" / f"{key}-{split}-channels.csv", channel_rows)
        return summary

    def run_validation(self):
        global_menu = [dict(identity=True)] + [
            dict(weight=w, strength=s, gated=g)
            for w, s, g in itertools.product([0.0, 1.0, 10.0], [0.5, 1.0], [False, True])
        ]
        rows = []
        for global_recipe in global_menu:
            recipe = {"global": global_recipe, "frontal": IDENTITY, "nonfrontal": IDENTITY}
            summary = self.score(recipe, "val")
            rows.append(summary)
            event(self.output, event="context_global_validation", **summary)
        valid = [r for r in rows if r["defined"] and r["failed_records"] == 0]
        chosen = []
        for pool in [valid, [r for r in valid if r["preservation_eligible"]]]:
            if pool:
                best = max(pool, key=lambda r: r["snr_db"])["recipe"]["global"]
                if best not in chosen:
                    chosen.append(best)
        fronts = [IDENTITY] + [
            dict(
                recipe=dict(family=f, modes=k, alpha=500.0, max_iterations=2000),
                strength=0.5,
                gated=True,
            )
            for f, k in [("vmd_wavelet", 3), ("mvmd_wavelet", 3), ("mvmd_wavelet", 5)]
        ]
        backs = [IDENTITY] + [
            dict(
                recipe=dict(family=f, cutoff=c, calibration="quiet_contiguous"),
                strength=0.25,
                gated=True,
            )
            for f, c in itertools.product(["standard", "riemannian_windowed"], [10.0, 30.0])
        ]
        for global_recipe, front, back in itertools.product(chosen, fronts, backs):
            recipe = {"global": global_recipe, "frontal": front, "nonfrontal": back}
            if any(r["recipe"] == recipe for r in rows):
                continue
            rows.append(self.score(recipe, "val"))
            write_csv(
                self.output / "validation_candidates.csv",
                [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in rows],
            )
            event(
                self.output,
                event="context_pairs_progress",
                completed=len(rows),
                leader=max(rows, key=lambda r: r["snr_db"]),
            )
        valid = [r for r in rows if r["defined"] and not r["failed_records"]]
        selected = {}

        def include(row, role):
            selected.setdefault(row["config_id"], dict(recipe=row["recipe"], roles=[]))[
                "roles"
            ].append(role)

        hybrid = [
            r
            for r in valid
            if r["recipe"]["frontal"]["recipe"]["family"] != "identity"
            and r["recipe"]["nonfrontal"]["recipe"]["family"] != "identity"
        ]
        for label, pool in [
            ("snr_leader", valid),
            ("best_preservation", [r for r in valid if r["preservation_eligible"]]),
            ("best_qualified", [r for r in valid if r["eligible"]]),
            ("best_regional_hybrid", hybrid),
        ]:
            if pool:
                include(max(pool, key=lambda r: r["snr_db"]), label)
        for item in list(selected.values()):
            recipe = item["recipe"]
            if "best_regional_hybrid" in item["roles"]:
                for domain in ["frontal", "nonfrontal"]:
                    ablation = dict(recipe)
                    ablation[domain] = IDENTITY
                    include(
                        next(r for r in rows if r["recipe"] == ablation), domain + "_off_ablation"
                    )
        include(
            next(
                r
                for r in rows
                if r["recipe"]["global"].get("identity")
                and r["recipe"]["frontal"] == r["recipe"]["nonfrontal"] == IDENTITY
            ),
            "identity_control",
        )
        self.selection = dict(
            candidates=selected,
            validation_candidates=len(rows),
            qualified=sum(r["eligible"] for r in rows),
            preservation_qualified=sum(r["preservation_eligible"] for r in rows),
            scope="development-exposed recording split",
        )
        path = self.output / "selection.json"
        if path.exists() and json.loads(path.read_text()) != json_safe(self.selection):
            raise ValueError("Frozen context selection differs")
        save_json(path, json_safe(self.selection))
        self.validation = rows
        for item in selected.values():
            self.score(item["recipe"], "val", save=True)
        event(self.output, event="context_selection_frozen", **self.selection)
        return self.selection

    def evaluate(self):
        summaries = []
        for key, item in self.selection["candidates"].items():
            summary = self.score(item["recipe"], "test", save=True)
            summary["roles"] = "; ".join(item["roles"])
            summaries.append(summary)
            event(self.output, event="context_test_result", **summary)
        write_csv(
            self.output / "selected_test_results.csv",
            [dict(r, recipe=json.dumps(r["recipe"], sort_keys=True)) for r in summaries],
        )
        write_csv(self.output / "selected_record_metrics.csv", self.rows)
        save_json(
            self.output / "summary.json",
            json_safe(
                dict(
                    results=summaries,
                    selection=self.selection,
                    runtime_inputs=["contaminated EEG"],
                    paired_training_targets=True,
                    causal_streaming=False,
                    novelty_claimed=False,
                )
            ),
        )
        return summaries

    def verify_runtime(self):
        cache = self.caches["test"]
        rows = []
        for key, item in self.selection["candidates"].items():
            recipe = item["recipe"]
            model, gate = self.model(recipe["global"])
            bundle = dict(
                global_model=model,
                global_gate=gate,
                global_strength=recipe["global"].get("strength", 0.0),
                frontal_config=recipe["frontal"],
                nonfrontal_config=recipe["nonfrontal"],
            )
            save_json(self.output / "selected" / f"{key}-runtime.json", bundle)
            with np.load(
                self.output / "selected" / f"{key}-test.npz", allow_pickle=False
            ) as archive:
                expected = {field: archive[field] for field in ["prediction", "clean_output"]}
            for record, ix in records(cache):
                runtime = ContextCleaner(**bundle)
                started = time.perf_counter()
                runtime.fit(self.prefixes[int(record)][0])
                fit_s = time.perf_counter() - started
                started = time.perf_counter()
                prediction, _ = runtime.transform_windows(cache["raw"][ix])
                transform_s = time.perf_counter() - started
                counterfactual, _ = runtime.transform_windows(cache["clean"][ix])
                errors = [
                    float(np.max(np.abs(actual - expected[field][ix])))
                    for actual, field in [
                        (prediction, "prediction"),
                        (counterfactual, "clean_output"),
                    ]
                ]
                if not np.allclose(
                    prediction, expected["prediction"][ix], atol=1e-7, rtol=1e-7
                ) or not np.allclose(
                    counterfactual, expected["clean_output"][ix], atol=1e-7, rtol=1e-7
                ):
                    raise RuntimeError("Standalone context system differs from evaluated pipeline")
                rows.append(
                    dict(
                        config_id=key,
                        record=int(record),
                        calibration_seconds=fit_s,
                        dirty_transform_seconds=transform_s,
                        signal_seconds=len(ix) * 1024 / 200,
                        dirty_max_abs_error=errors[0],
                        clean_max_abs_error=errors[1],
                        runtime_inputs="preprocessed contaminated EEG only",
                        causal_streaming=False,
                    )
                )
                event(self.output, event="context_runtime_verified", **rows[-1])
        write_csv(self.output / "runtime_replay.csv", rows)
        return rows
