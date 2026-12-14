"""CPU Kaggle campaign CLI. Importing this module never starts a numerical job."""

import argparse
import os
import shutil
import tempfile
import json
import time
from pathlib import Path
import numpy as np
from .data import save_json, sha256
from .campaign_contracts import (
    REGIONS,
    atomic_npz,
    config_id,
    event,
    identity,
    json_safe,
    load_inputs,
    recipes,
    records,
    checkpoint_paths,
    consolidate_checkpoints,
)
from .campaign_metrics import evaluate_windows, rank_configs

FIXED_VMD = dict(
    family="autovmd",
    K=3,
    alpha=2000,
    tolerance=1e-6,
    max_iterations=2000,
    threshold=0.6,
    ridge=0.001,
)


def save_csv(path, rows):
    import pandas as pd

    pd.DataFrame(rows).to_csv(path, index=False)


def window_to_contiguous(values):
    return values.transpose(1, 0, 2).reshape(values.shape[1], -1)


def contiguous_to_windows(values):
    if values.shape[-1] != 3072:
        raise ValueError("Expected continuous three-window scoring segment")
    return values.reshape(len(values), 3, 1024).transpose(1, 0, 2)


class Campaign:
    def __init__(self, input_root, output, source_root, run_id, phase):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.source_root = Path(source_root)
        self.run_id = run_id
        self.phase = phase
        self.config = json.loads((self.source_root / "configs/frontal_six.json").read_text())
        self.caches, self.checkpoint, self.inputs = load_inputs(
            input_root, self.output, self.source_root, self.config
        )
        self.source_hash = identity(
            {
                p.relative_to(self.source_root).as_posix(): sha256(p)
                for p in sorted((self.source_root / "src/eog_clean").glob("*.py"))
            }
        )
        self.resume_identity = identity(
            dict(
                source=self.source_hash,
                inputs=self.inputs,
                config=self.config,
                source_bundle_sha256=os.environ.get("CAMPAIGN_SOURCE_BUNDLE_SHA256", "unbundled"),
            )
        )
        restore_presets(input_root, self.output, self.resume_identity)
        from .campaign_sources import load_prefixes

        self.prefixes = load_prefixes(input_root, self.output, self.caches)
        self.temporary_checkpoints = Path(tempfile.mkdtemp(prefix="campaign-checkpoint-resume-"))
        self.model = None
        self.metric_rows = []
        self.window_rows = []
        self.channel_rows = []
        self.loaded = set()
        event(self.output, event="start", run_id=run_id, phase=phase, source_hash=self.source_hash)

    def baseline(self, record, target, eyes, domain):
        from .methods import fit_ridge

        prefix, caleyes = self.prefixes[record]
        fit = fit_ridge(prefix[domain], caleyes, 0.001)
        predictions = np.stack(
            [truth - fit.artifact(truth, reference) for truth, reference in zip(target, eyes)]
        )
        return predictions, fit

    def run_recipe(self, recipe, domain_name, split, record_limit=None):
        from .campaign_methods import (
            vmd_branch,
            historical_branch,
            historical_model,
            fit_asr,
            asr_branches,
        )
        from .methods import window_regression
        from .metrics import paired

        domain = REGIONS[domain_name]
        cache = self.caches[split]
        key = config_id({**recipe, "domain": domain_name})
        directory = self.output / "configs" / key
        directory.mkdir(parents=True, exist_ok=True)
        save_json(
            directory / "config.json",
            json_safe(
                dict(
                    recipe=recipe, domain=domain_name, config_id=key, identity=self.resume_identity
                )
            ),
        )
        selected_records = list(records(cache))
        if record_limit:
            selected_records = selected_records[:record_limit]
        for record, indices in selected_records:
            dest = directory / f"{split}-record-{record:02d}.npz"
            detail_path = dest.with_suffix(".json")
            token = identity(
                dict(
                    identity=self.resume_identity,
                    recipe=recipe,
                    domain=domain_name,
                    split=split,
                    record=record,
                )
            )
            if token in self.loaded:
                continue
            self.loaded.add(token)
            resume_array, resume_detail = checkpoint_paths(
                directory, dest.stem, self.temporary_checkpoints
            )
            if resume_array.exists() and resume_detail.exists():
                detail = json.loads(resume_detail.read_text())
                if detail.get("identity") != token or detail.get("sha256") != sha256(resume_array):
                    raise ValueError("Checkpoint identity/hash differs")
                self.metric_rows.extend(detail["metrics"])
                self.window_rows.extend(detail["windows"])
                self.channel_rows.extend(detail["channels"])
                event(
                    self.output,
                    event="resume",
                    config=key,
                    split=split,
                    record=record,
                    source_hash=self.source_hash,
                )
                continue
            raw = cache["raw"][indices][:, domain]
            target = cache["clean"][indices][:, domain]
            eyes = cache["eyes"][indices]
            prefix, caleyes = self.prefixes[record]
            baseline_clean, baseline = self.baseline(record, target, eyes, domain)
            baseline_dirty = np.stack(
                [wave - baseline.artifact(wave, reference) for wave, reference in zip(raw, eyes)]
            )
            baseline_cc = float(
                np.mean(
                    [np.mean(paired(p, t)["pearson_cc"]) for p, t in zip(baseline_dirty, target)]
                )
            )
            outputs = [raw.copy(), target.copy()]
            arrays = {}
            diagnostics = []
            status = True
            error = None
            start = time.perf_counter()
            event(
                self.output,
                event="record_start",
                config=key,
                recipe=recipe,
                domain=domain_name,
                split=split,
                record=record,
                source_hash=self.source_hash,
            )
            try:
                family = recipe["family"]
                if family in ["standard", "riemannian_windowed", "dbscan", "gev"]:
                    calibration = prefix[domain, : int(recipe.get("calibration_seconds", 10) * 200)]
                    estimator, caldetail = fit_asr(calibration, recipe)
                    continuous = [window_to_contiguous(x) for x in [raw, target]]
                    result, transform = asr_branches(estimator, *continuous)
                    outputs = [contiguous_to_windows(x) for x in result]
                    diagnostics = [dict(calibration=caldetail, transforms=transform)]
                elif family in ["autovmd", "historical"]:
                    if family == "historical" and self.model is None:
                        self.model = historical_model(self.checkpoint)
                    for branch, values in enumerate([raw, target]):
                        branch_outputs = []
                        branch_arrays = {}
                        for position, (wave, reference) in enumerate(zip(values, eyes)):
                            prediction, artifacts, detail = vmd_branch(wave, reference, recipe)
                            if family == "historical":
                                prediction = historical_branch(
                                    self.model, wave, reference, artifacts
                                )
                            branch_outputs.append(prediction)
                            for name, value in artifacts.items():
                                branch_arrays.setdefault(name, []).append(value)
                            from .metrics import correlations

                            for d in detail:
                                vector = artifacts["modes"][d["channel"], d["mode"]][None]
                                association = correlations(
                                    vector, target[position, d["channel"]][None]
                                )[0, 0]
                                d["evaluator_only_residual_paired_clean_cc"] = float(
                                    correlations(
                                        artifacts["residual"][d["channel"]][None],
                                        target[position, d["channel"]][None],
                                    )[0, 0]
                                )
                                d["evaluator_only_paired_clean_cc"] = float(association)
                                d["evaluator_only_paired_clean_cc_valid"] = bool(
                                    np.isfinite(association)
                                )
                            diagnostics.extend(
                                [
                                    dict(branch=["dirty", "clean"][branch], window=position, **d)
                                    for d in detail
                                ]
                            )
                            status = status and bool(artifacts["valid"].all())
                        outputs[branch] = np.stack(branch_outputs)
                        if family == "historical" and branch == 0:
                            archived = []
                            for position, index in enumerate(indices):
                                old = dict(
                                    modes=cache["modes"][index, domain],
                                    valid=cache["valid"][index, domain].astype(bool),
                                )
                                comparison = historical_branch(
                                    self.model, raw[position], eyes[position], old
                                )
                                archived.append(comparison)
                                delta = outputs[0][position] - comparison
                                denominator = max(
                                    float(np.sum(comparison.astype(float) ** 2)),
                                    np.finfo(float).tiny,
                                )
                                diagnostics.append(
                                    dict(
                                        kind="fresh_vs_archived_mode_prediction_parity",
                                        window=position,
                                        support="same seven frontal channels, hard gate, region feature3",
                                        relative_rms=float(np.sqrt(np.sum(delta**2) / denominator)),
                                        max_absolute=float(np.abs(delta).max()),
                                        fresh_snr_db=paired(outputs[0][position], target[position])[
                                            "pooled_window_snr_db"
                                        ],
                                        archived_snr_db=paired(comparison, target[position])[
                                            "pooled_window_snr_db"
                                        ],
                                        snr_delta_db=paired(outputs[0][position], target[position])[
                                            "pooled_window_snr_db"
                                        ]
                                        - paired(comparison, target[position])[
                                            "pooled_window_snr_db"
                                        ],
                                        fresh_solver_valid=bool(
                                            branch_arrays["valid"][position].all()
                                        ),
                                        archived_solver_valid=bool(old["valid"].all()),
                                    )
                                )
                            arrays["historical_archived_output"] = np.stack(archived)
                            arrays["historical_fresh_minus_archived"] = outputs[0] - np.stack(
                                archived
                            )
                        arrays.update(
                            {
                                ["dirty_", "clean_"][branch] + name: np.stack(value)
                                for name, value in branch_arrays.items()
                            }
                        )
                elif family in ["svmd_fcm", "vme_gmetv"]:
                    from .paper_methods import svmd_fcm, vme_gmetv

                    method = svmd_fcm if family == "svmd_fcm" else vme_gmetv
                    for branch, values in enumerate([raw, target]):
                        prediction = values.copy()
                        for window, wave in enumerate(values):
                            for channel, row in enumerate(wave):
                                settings = recipe.get("settings", {})
                                if family == "svmd_fcm":
                                    if not hasattr(self, "variant_decomposition_cache"):
                                        self.variant_decomposition_cache = {}
                                    prediction[window, channel], detail = method(
                                        row,
                                        fs=200,
                                        config=settings,
                                        decomposition_cache=self.variant_decomposition_cache,
                                    )
                                else:
                                    prediction[window, channel], detail = method(
                                        row, fs=200, config=settings
                                    )
                                if recipe.get("strict_solver_status", False):
                                    # SVMD's model-order cap is a censored stopping rule,
                                    # not a numerical convergence test; residual is retained.
                                    flags = ("vme_iteration_cap_reached",)
                                    valid = not any(detail.get(flag, False) for flag in flags)
                                    valid = (
                                        valid
                                        and detail.get("fcm_converged", True)
                                        and detail.get("converged", True)
                                    )
                                    status = status and bool(valid)
                                diagnostics.append(
                                    dict(
                                        branch=["dirty", "clean"][branch],
                                        window=window,
                                        channel=channel,
                                        **detail,
                                    )
                                )
                        outputs[branch] = prediction
                elif family == "direct_ridge":
                    outputs = [
                        np.stack(
                            [
                                wave - window_regression(wave, reference, 0.001)
                                for wave, reference in zip(values, eyes)
                            ]
                        )
                        for values in [raw, target]
                    ]
                elif family == "prefix_ridge":
                    outputs = [baseline_dirty, baseline_clean]
                elif family != "identity":
                    raise ValueError("Unknown campaign family")
                if not all(x.shape == raw.shape and np.isfinite(x).all() for x in outputs):
                    raise ValueError("Output contract failed")
            except Exception as exc:
                status = False
                error = f"{type(exc).__name__}: {exc}"
                outputs = [raw.copy(), target.copy()]
                diagnostics.append(dict(error=error, fallback="identity", failed_record=True))
            runtime = time.perf_counter() - start
            record_metric, windows, channels = evaluate_windows(
                *outputs, target, baseline_cc, status, eyes=eyes, raw=raw
            )
            meta = dict(
                config_id=key,
                split=split,
                record=int(record),
                domain=domain_name,
                runtime_s=runtime,
                error=error,
            )
            metric = [dict(**meta, **record_metric)]
            windows = [dict(**meta, **row) for row in windows]
            channels = [dict(**meta, **row) for row in channels]
            arrays.update(
                dirty_output=outputs[0],
                clean_output=outputs[1],
                dirty_removed=raw - outputs[0],
                clean_removed=target - outputs[1],
                keys=cache["keys"][indices],
                domain_indices=np.asarray(domain),
                diagnostics_json=np.asarray(json.dumps(json_safe(diagnostics), allow_nan=False)),
            )
            atomic_npz(dest, arrays)
            detail = dict(
                identity=token,
                sha256=sha256(dest),
                metrics=metric,
                windows=windows,
                channels=channels,
                status=status,
                error=error,
            )
            save_json(detail_path, json_safe(detail))
            self.metric_rows.extend(metric)
            self.window_rows.extend(windows)
            self.channel_rows.extend(channels)
            event(
                self.output,
                event="record_end",
                config=key,
                split=split,
                record=int(record),
                source_hash=self.source_hash,
                duration_s=runtime,
                status=status,
                error=error,
                metrics=record_metric,
            )
            self.tables()
        return key

    def tables(self):
        save_csv(self.output / "metrics.csv", self.metric_rows)
        save_csv(self.output / "window_metrics.csv", self.window_rows)
        save_csv(self.output / "channel_metrics.csv", self.channel_rows)

    def freeze(self, keys):
        rows = [r for r in self.metric_rows if r["split"] == "val" and r["config_id"] in keys]
        ranking = rank_configs(rows)
        complete = [
            r for r in ranking if r["records"] == 8 and r["failed_records"] == 0 and r["defined"]
        ]
        passing = [r for r in complete if r["eligible"]]
        selection = dict(
            validation_ranking=ranking,
            selected=[r["config_id"] for r in complete[:2]],
            best_passing=passing[0] if passing else None,
            selected_qualified=[r["eligible"] for r in complete[:2]],
            highest_snr_experimental=complete[0] if complete else None,
            qualification="top2 numerically valid complete validation configs replayed; preservation passing status reported separately; no passing candidate means no qualified winner",
            identity=self.resume_identity,
        )
        path = self.output / "selection.json"
        if path.exists() and json.loads(path.read_text()) != json_safe(selection):
            raise ValueError("Frozen selection differs")
        save_json(path, json_safe(selection))
        event(
            self.output, event="selection_frozen", selection=selection, source_hash=self.source_hash
        )
        return selection

    def finish(self):
        # Consolidate temporary record checkpoints into one array archive per config.
        for directory in sorted((self.output / "configs").glob("*")):
            consolidate_checkpoints(directory)
        self.tables()
        event(
            self.output,
            event="end",
            run_id=self.run_id,
            phase=self.phase,
            source_hash=self.source_hash,
        )
        files = [
            dict(
                path=p.relative_to(self.output).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)
            )
            for p in sorted(self.output.rglob("*"))
            if p.is_file() and p.name != "completion_manifest.json"
        ]
        save_json(
            self.output / "completion_manifest.json",
            dict(
                run_id=self.run_id,
                phase=self.phase,
                complete=True,
                source_hash=self.source_hash,
                identity=self.resume_identity,
                files=files,
            ),
        )


def restore_presets(input_root, output, expected_identity):
    parent = os.environ.get("CAMPAIGN_PRESET_PARENT_RUN_ID")
    if not parent:
        return
    candidates = []
    for path in Path(input_root).rglob("artifact_manifest.json"):
        payload = json.loads(path.read_text())
        if payload.get("run_id") == parent:
            candidates.append((path, payload))
    if len(candidates) != 1:
        raise ValueError("Require unique explicitly declared completed preset parent")
    path, payload = candidates[0]
    if not payload.get("complete") or payload.get("phase") != "presets":
        raise ValueError("Preset parent incomplete or wrong phase")
    completion = path.parent / "completion_manifest.json"
    if json.loads(completion.read_text())["identity"] != expected_identity:
        raise ValueError("Preset parent source/data/config identity differs")
    copied = []
    for entry in payload["files"]:
        relative = Path(entry["path"])
        if not relative.parts or relative.parts[0] != "configs":
            continue
        source = (path.parent / relative).resolve()
        target = (Path(output) / relative).resolve()
        if not source.is_relative_to(path.parent.resolve()) or not target.is_relative_to(
            Path(output).resolve()
        ):
            raise ValueError("Unsafe preset parent path")
        if source.stat().st_size != entry["bytes"] or sha256(source) != entry["sha256"]:
            raise ValueError("Preset parent payload hash differs")
        if target.exists() and sha256(target) != entry["sha256"]:
            raise ValueError("Resume conflicts with preset parent")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(entry)
    save_json(
        Path(output) / "preset_parent_recovery.json",
        dict(run_id=parent, identity=expected_identity, files=copied),
    )


def run(input_root, output, source_root, run_id, phase):
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Full numerical campaign runs on Kaggle only")
    campaign = Campaign(input_root, output, source_root, run_id, phase)
    if phase in ["presets", "search"]:
        asr = [
            dict(family=f, cutoff=c, window_length=0.5, max_dims=0.66)
            for f, c in [
                ("standard", 20),
                ("standard", 30),
                ("riemannian_windowed", 20),
                ("dbscan", 20),
                ("gev", 20),
            ]
        ]
        # Readiness only: the first two sorted training records, including 5 vs10s descriptive sensitivity.
        for domain in ["frontal", "nonfrontal"]:
            for recipe in asr:
                campaign.run_recipe(recipe, domain, "train", 2)
            campaign.run_recipe(
                dict(
                    family="standard",
                    cutoff=20,
                    window_length=0.5,
                    max_dims=0.66,
                    calibration_seconds=5,
                ),
                domain,
                "train",
                2,
            )
        frontal = [
            {**FIXED_VMD, "family": "historical"},
            dict(family="svmd_fcm"),
            dict(family="vme_gmetv"),
            FIXED_VMD,
        ]
        for domain in ["frontal", "nonfrontal"]:
            fixed = [dict(family=f) for f in ["identity", "direct_ridge", "prefix_ridge"]] + asr
            if domain == "frontal":
                fixed += frontal
            for recipe in fixed:
                for split in ["val", "test"]:
                    campaign.run_recipe(recipe, domain, split)
        if phase == "search":
            keys = [campaign.run_recipe(recipe, "nonfrontal", "val") for recipe in recipes("asr")]
            selection = campaign.freeze(keys)
            for recipe in recipes("asr"):
                if config_id({**recipe, "domain": "nonfrontal"}) in selection["selected"]:
                    campaign.run_recipe(recipe, "nonfrontal", "test")
            compose_hybrids(campaign, selection, frontal[:3])
    elif phase == "autovmd":
        keys = []
        for recipe in [
            dict(family="identity"),
            dict(family="direct_ridge"),
            dict(family="prefix_ridge"),
        ]:
            for split in ["val", "test"]:
                campaign.run_recipe(recipe, "frontal", split)
        for recipe in recipes("vmd"):
            keys.append(campaign.run_recipe(recipe, "frontal", "val"))
        selection = campaign.freeze(keys)
        for recipe in recipes("vmd"):
            if config_id({**recipe, "domain": "frontal"}) in selection["selected"]:
                campaign.run_recipe(recipe, "frontal", "test")
    else:
        raise ValueError("Unknown campaign phase")
    campaign.finish()


def compose_hybrids(campaign, selection, frontal_recipes):
    """Compose disjoint predictions from original inputs; score complete19 covariance."""
    from .metrics import paired
    from .methods import fit_ridge

    for other_id in selection["selected"]:
        for frontal in frontal_recipes:
            front_id = config_id({**frontal, "domain": "frontal"})
            for control in ["hybrid", "frontal_only", "nonfrontal_only", "identity"]:
                key = "combined-" + identity([front_id, other_id, control])[:12]
                dest = campaign.output / "configs" / key
                dest.mkdir(parents=True, exist_ok=True)
                save_json(
                    dest / "config.json",
                    dict(frontal=front_id, nonfrontal=other_id, control=control, domain="whole"),
                )
                for record, indices in records(campaign.caches["test"]):
                    cache = campaign.caches["test"]
                    raw = cache["raw"][indices]
                    target = cache["clean"][indices]
                    eyes = cache["eyes"][indices]
                    outputs = [raw.copy(), target.copy()]
                    status = True
                    for branch, name in enumerate(["dirty_output", "clean_output"]):
                        for domain, parent, active in [
                            ("frontal", front_id, control in ["hybrid", "frontal_only"]),
                            ("nonfrontal", other_id, control in ["hybrid", "nonfrontal_only"]),
                        ]:
                            if not active:
                                continue
                            source, detail_path = checkpoint_paths(
                                campaign.output / "configs" / parent,
                                f"test-record-{record:02d}",
                                campaign.temporary_checkpoints,
                            )
                            with np.load(source, allow_pickle=False) as z:
                                outputs[branch][:, REGIONS[domain]] = z[name]
                            detail = json.loads(detail_path.read_text())
                            status = status and detail["status"]
                    prefix, caleyes = campaign.prefixes[record]
                    fit = fit_ridge(prefix, caleyes, 0.001)
                    baseline = np.stack(
                        [wave - fit.artifact(wave, reference) for wave, reference in zip(raw, eyes)]
                    )
                    baseline_cc = float(
                        np.mean(
                            [np.mean(paired(p, t)["pearson_cc"]) for p, t in zip(baseline, target)]
                        )
                    )
                    for region, mask in REGIONS.items():
                        metric, windows, channels = evaluate_windows(
                            outputs[0][:, mask],
                            outputs[1][:, mask],
                            target[:, mask],
                            float(
                                np.mean(
                                    [
                                        np.mean(paired(p[mask], t[mask])["pearson_cc"])
                                        for p, t in zip(baseline, target)
                                    ]
                                )
                            ),
                            status,
                            eyes=eyes,
                            raw=raw[:, mask],
                        )
                        meta = dict(
                            config_id=key, record=record, split="test", domain=region, runtime_s=0
                        )
                        campaign.window_rows.extend([dict(**meta, **row) for row in windows])
                        campaign.channel_rows.extend([dict(**meta, **row) for row in channels])
                        campaign.metric_rows.append(
                            dict(
                                config_id=key,
                                record=record,
                                split="test",
                                domain=region,
                                runtime_s=0,
                                **metric,
                            )
                        )
                    atomic_npz(
                        dest / f"test-record-{record:02d}.npz",
                        dict(
                            dirty_output=outputs[0],
                            clean_output=outputs[1],
                            dirty_removed=raw - outputs[0],
                            clean_removed=target - outputs[1],
                            keys=cache["keys"][indices],
                            domain_indices=np.arange(19),
                        ),
                    )


def main():
    parser = argparse.ArgumentParser()
    for name in ["input-root", "output", "source-root", "run-id"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--phase", choices=["presets", "search", "autovmd"], required=True)
    args = parser.parse_args()
    run(args.input_root, args.output, args.source_root, args.run_id, args.phase)


if __name__ == "__main__":
    main()
