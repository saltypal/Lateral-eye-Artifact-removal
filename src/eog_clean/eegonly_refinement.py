"""Train-supervised spectral/mode refinement, with EEG-only deployment."""

import itertools
import json
import time
import numpy as np
from .eegonly_campaign import EEGOnlyCampaign
from . import eegonly_spectral as spectral
from . import eegonly_learned as learned
from .campaign_contracts import REGIONS, records, event, json_safe, atomic_npz
from .nonreg_campaign import write_csv, choose_shortlist
from .data import save_json, sha256


class EEGOnlyRefinement(EEGOnlyCampaign):
    def __init__(self, input_root, output, spec):
        super().__init__(input_root, output, spec)
        self.learned_models = {}
        self.learned_gates = {}
        # The previous experiment's validation evidence determines ASR options;
        # its test scores are neither loaded nor used here.
        comparison = spec["comparison_parent"]
        paths = []
        from pathlib import Path

        for path in Path(input_root).rglob("completion_manifest.json"):
            manifest = json.loads(path.read_text())
            if manifest.get("run_id") == comparison["run_id"]:
                paths.append((path.parent, manifest))
        if len(paths) != 1:
            raise RuntimeError("Missing unique comparison source")
        parent, manifest = paths[0]
        entries = {r["path"]: r["sha256"] for r in manifest["files"]}
        for name, expected in comparison["hashes"].items():
            if entries.get(name) != expected or sha256(parent / name) != expected:
                raise RuntimeError("Comparison validation artifact differs: " + name)
        save_json(
            self.output / "configuration.json",
            dict(
                runtime_inputs=["contaminated EEG"],
                frontal=self.candidate_recipes("frontal"),
                nonfrontal=self.candidate_recipes("nonfrontal"),
                strengths=[0.5, 1.0],
                gated=[False, True],
                paired_training_targets=True,
                learned_gate="TRAIN-clean predicted-artifact score quantile0.9999; EEG-only at inference",
                comparison_parent=comparison,
                training_records=37,
                split="development exposed",
            ),
        )

    def candidate_recipes(self, domain):
        direct = [
            dict(family="spectral_direct", preservation_weight=p, penalty=0.001)
            for p in [0.0, 1.0, 10.0]
        ]
        if domain == "frontal":
            return direct + [
                dict(
                    family="mvmd_spectral",
                    preservation_weight=p,
                    penalty=0.001,
                    modes=k,
                    alpha=a,
                    max_iterations=2000,
                )
                for p, k, a in itertools.product([0.0, 10.0], [3, 5], [500.0, 2000.0])
            ]
        return direct + self.spec["selected_asr_recipes"]

    def correction_weights(self, domain, recipe, prefix, original, difference):
        if recipe["family"] not in {"spectral_direct", "mvmd_spectral"}:
            return super().correction_weights(domain, recipe, prefix, original, difference)
        key = (domain, recipe["preservation_weight"], recipe["penalty"])
        if key not in self.learned_gates:
            gate = learned.fit_gate(
                self.caches["train"]["clean"][:, REGIONS[domain]],
                self.learned_models[key],
                quantile=0.9999,
            )
            self.learned_gates[key] = gate
            save_json(self.output / f'gate-{domain}-{recipe["preservation_weight"]}.json', gate)
        return np.stack([learned.weights(-d, self.learned_gates[key]) for d in difference])

    def learned_outputs(self, domain, recipe, originals):
        key = (domain, recipe["preservation_weight"], recipe["penalty"])
        if key not in self.learned_models:
            channels = REGIONS[domain]
            cache = self.caches["train"]
            model = spectral.fit(
                cache["raw"][:, channels],
                cache["clean"][:, channels],
                penalty=recipe["penalty"],
                preservation_weight=recipe["preservation_weight"],
            )
            self.learned_models[key] = model
            save_json(self.output / f'learned-{domain}-{recipe["preservation_weight"]}.json', model)
        model = self.learned_models[key]
        outputs = []
        details = []
        status = True
        for branch in originals:
            waves = []
            for wave in branch:
                inference_recipe = {
                    k: v for k, v in recipe.items() if k not in {"penalty", "preservation_weight"}
                }
                out, diag = learned.clean(wave, model, inference_recipe)
                waves.append(out)
                details.append(diag)
                status = status and diag.get("status", "ok") == "ok"
            outputs.append(np.stack(waves))
        return outputs, details, status

    def score_pair(self, split, front_id, back_id, menus, keep=False):
        summary, rows = super().score_pair(split, front_id, back_id, menus, keep=keep)
        for domain, key in [("frontal", front_id), ("nonfrontal", back_id)]:
            item = menus[domain][key]
            recipe = item["recipe"]
            summary[domain + "_family"] = recipe["family"]
            summary[domain + "_strength"] = item.get("strength", 0.0)
            summary[domain + "_gated"] = item.get("gated", False)
            for field in ["modes", "alpha", "preservation_weight", "cutoff", "calibration"]:
                summary[domain + "_" + field] = recipe.get(field)
        return summary, rows

    def preflight(self):
        cases = [
            ("frontal", self.candidate_recipes("frontal")[0]),
            ("frontal", self.candidate_recipes("frontal")[3]),
            ("nonfrontal", self.candidate_recipes("nonfrontal")[0]),
        ]
        rows = []
        for domain, recipe in cases:
            for record, value in self.base(domain, recipe, "train", 2).items():
                rows.append(
                    dict(
                        domain=domain,
                        recipe=recipe,
                        record=record,
                        status=value["status"],
                        error=value["error"],
                    )
                )
        save_json(self.output / "preflight.json", rows)
        if not all(r["status"] for r in rows):
            raise RuntimeError("Learned refinement preflight failed")
        event(self.output, event="eegonly_preflight_complete", results=rows)

    def compare_validation(self):
        menus = self.component_menu("val")
        summaries = []
        record_rows = []
        # Lossless regional arrays represent every Cartesian pair without
        # writing a duplicate full19 NPZ for each combination.
        packed = {}
        cache = self.caches["val"]
        for domain, menu in menus.items():
            shape = (len(cache["raw"]), len(REGIONS[domain]), cache["raw"].shape[-1])
            for key, item in menu.items():
                if key == "identity":
                    continue
                for field in ["dirty", "clean"]:
                    values = np.empty(shape, float)
                    for record, indices in records(cache):
                        values[indices] = item["records"][int(record)][field]
                    packed[key + "-" + field] = values
        atomic_npz(self.output / "validation_effective_components.npz", packed)
        atomic_npz(self.output / "validation_evaluation_inputs.npz", cache)
        total = len(menus["frontal"]) * len(menus["nonfrontal"])
        for front in menus["frontal"]:
            self.check_budget()
            for back in menus["nonfrontal"]:
                summary, rows = self.score_pair("val", front, back, menus)
                summaries.append(summary)
                record_rows.extend(rows)
            write_csv(self.output / "validation_pairs.csv", summaries)
            write_csv(self.output / "validation_record_metrics.csv", record_rows)
            event(
                self.output,
                event="nonreg_pairs_progress",
                pairs=len(summaries),
                total=total,
                current_snr_leader=max(summaries, key=lambda r: r["snr_db"]),
            )
        self.validation = summaries
        selection = choose_shortlist(summaries)

        def include(row, role):
            selection["pairs"].setdefault(
                row["pair_id"],
                dict(
                    front_id=row["front_id"],
                    back_id=row["back_id"],
                    validation_snr_db=row["snr_db"],
                    validation_eligible=row["eligible"],
                    roles=[],
                ),
            )["roles"].append(role)

        identity_row = next(r for r in summaries if r["front_id"] == r["back_id"] == "identity")
        include(identity_row, "identity_control")
        selection["identity"] = identity_row["pair_id"]

        def family(domain, key):
            return menus[domain][key]["recipe"]["family"]

        valid = [r for r in summaries if r["defined"] and r["failed_records"] == 0]
        hybrid = [
            r
            for r in valid
            if family("frontal", r["front_id"]) == "mvmd_spectral"
            and family("nonfrontal", r["back_id"]) in {"standard", "riemannian_windowed"}
        ]
        if hybrid:
            qualified = [r for r in hybrid if r["eligible"]]
            winner = max(qualified or hybrid, key=lambda r: r["snr_db"])
            include(
                winner,
                "best_qualified_mvmd_asr" if qualified else "unqualified_mvmd_asr_diagnostic",
            )
            include(
                next(
                    r
                    for r in summaries
                    if r["front_id"] == winner["front_id"] and r["back_id"] == "identity"
                ),
                "matched_ASR_off_ablation",
            )
            chosen = menus["frontal"][winner["front_id"]]
            direct = [
                k
                for k, v in menus["frontal"].items()
                if v["recipe"]["family"] == "spectral_direct"
                and v["recipe"]["preservation_weight"] == chosen["recipe"]["preservation_weight"]
                and v["strength"] == chosen["strength"]
                and v["gated"] == chosen["gated"]
            ]
            if direct:
                include(
                    next(
                        r
                        for r in summaries
                        if r["front_id"] == direct[0] and r["back_id"] == winner["back_id"]
                    ),
                    "matched_MVMD_off_ablation",
                )
        self.selection = selection
        frozen = self.output / "selection.json"
        if frozen.exists() and json.loads(frozen.read_text()) != json_safe(selection):
            raise ValueError("Frozen refinement validation selection differs on rerun")
        save_json(self.output / "selection.json", json_safe(selection))
        for item in selection["pairs"].values():
            self.score_pair("val", item["front_id"], item["back_id"], menus, keep=True)
        event(self.output, event="nonreg_selection_frozen", **selection)
        return selection

    def verify_runtime(self):
        from .regional_runtime import RegionalCleaner

        cache = self.caches["test"]
        rows = []
        for pair_id, choice in self.selection["pairs"].items():
            configs = {}
            models = {}
            gates = {}
            for domain, field in [("frontal", "front_id"), ("nonfrontal", "back_id")]:
                item = self.component_memo["val"][domain][choice[field]]
                configs[domain] = {k: v for k, v in item.items() if k != "records"}
                recipe = item["recipe"]
                if recipe["family"] in {"spectral_direct", "mvmd_spectral"}:
                    key = (domain, recipe["preservation_weight"], recipe["penalty"])
                    models[domain] = self.learned_models[key]
                    if item["gated"]:
                        gates[domain] = self.learned_gates[key]
            bundle = dict(
                frontal_config=configs["frontal"],
                nonfrontal_config=configs["nonfrontal"],
                learned_models=models,
                learned_gates=gates,
                fs=200,
            )
            save_json(self.output / "selected" / f"{pair_id}-runtime.json", bundle)
            with np.load(
                self.output / "selected" / f"{pair_id}-test.npz", allow_pickle=False
            ) as archive:
                expected = {k: archive[k] for k in ["prediction", "clean_output"]}
            for record, indices in records(cache):
                runtime = RegionalCleaner(**bundle)
                started = time.perf_counter()
                runtime.fit(self.prefixes[int(record)][0])
                fit_s = time.perf_counter() - started
                started = time.perf_counter()
                prediction, _ = runtime.transform_windows(cache["raw"][indices])
                transform_s = time.perf_counter() - started
                counterfactual, _ = runtime.transform_windows(cache["clean"][indices])
                dirty_error = float(np.max(np.abs(prediction - expected["prediction"][indices])))
                clean_error = float(
                    np.max(np.abs(counterfactual - expected["clean_output"][indices]))
                )
                if not np.allclose(
                    prediction, expected["prediction"][indices], atol=1e-7, rtol=1e-7
                ) or not np.allclose(
                    counterfactual, expected["clean_output"][indices], atol=1e-7, rtol=1e-7
                ):
                    raise RuntimeError("EEG-only runtime differs from scored experiment")
                row = dict(
                    pair_id=pair_id,
                    record=int(record),
                    calibration_seconds=fit_s,
                    dirty_transform_seconds=transform_s,
                    signal_seconds=len(indices) * 1024 / 200,
                    dirty_max_abs_error=dirty_error,
                    clean_max_abs_error=clean_error,
                    runtime_inputs="preprocessed contaminated EEG only",
                    causal_streaming=False,
                )
                rows.append(row)
                event(self.output, event="eegonly_runtime_verified", **row)
        write_csv(self.output / "runtime_replay.csv", rows)
        return rows
