"""Bounded regression-free regional comparison using pinned historical inputs.

Runtime cleaners receive only input EEG, EOG and dirty prefixes. Paired truth
is passed separately to evaluation and clean-input counterfactual branches.
This module never calls the historical model or any regression cleaner.
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np

from .campaign_contracts import REGIONS, atomic_npz, event, identity, json_safe, records
from .campaign_metrics import evaluate_windows
from .data import save_json, sha256
from .metrics import correlations, paired, preservation
from .nonreg_frontal import clean_frontal, fit_event_detector, detect_events
from .nonreg_asr import fit_nonfrontal_asr, transform_nonfrontal_asr, mix_asr


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(json_safe(rows))


def to_contiguous(values):
    return values.transpose(1, 0, 2).reshape(values.shape[1], -1)


def to_windows(values, windows=3, length=1024):
    if values.shape[-1] != windows * length:
        raise ValueError("Unexpected continuous scoring length")
    return values.reshape(len(values), windows, length).transpose(1, 0, 2)


def frontal_recipes():
    common = dict(
        strength=1.0,
        wavelet="sym4",
        wavelet_levels=5,
        quiet_quantile=0.99,
        threshold_multiplier=1.5,
        max_wavelet_hz=8.0,
        min_mode_correlation=0.3,
        max_mode_hz=15.0,
        modes=3,
        max_iterations=2000,
        tolerance=1e-6,
    )
    return [{**common, "family": "wavelet", "alpha": 2000.0}] + [
        {**common, "family": family, "alpha": alpha}
        for family, alpha in itertools.product(["vmd_wavelet", "mvmd_wavelet"], [500.0, 2000.0])
    ]


def asr_recipes():
    return [
        dict(
            family=family,
            cutoff=cutoff,
            calibration=calibration,
            window_length=0.5,
            max_dims=0.33,
            minimum_calibration_s=2.0,
        )
        for family, cutoff, calibration in itertools.product(
            ["standard", "riemannian_windowed"], [10.0, 30.0], ["automatic", "quiet_contiguous"]
        )
    ]


def compose(raw, clean, front, back):
    prediction, counterfactual = np.asarray(raw, float).copy(), np.asarray(clean, float).copy()
    for group, component in [("frontal", front), ("nonfrontal", back)]:
        if component is not None:
            indices = REGIONS[group]
            if component[0].shape != prediction[:, indices].shape:
                raise ValueError("Regional output shape mismatch")
            prediction[:, indices], counterfactual[:, indices] = component
    return prediction, counterfactual


def choose_shortlist(rows):
    """Preservation first; keep an explicitly unqualified diagnostic leader."""
    valid = [r for r in rows if r["failed_records"] == 0 and r["defined"]]
    valid.sort(key=lambda r: (-r["snr_db"], r["pair_id"]))
    qualified = [r for r in valid if r["eligible"]]
    active = [r for r in qualified if r["front_id"] != "identity" and r["back_id"] != "identity"]
    requested = [
        ("best_qualified", qualified[0] if qualified else None),
        ("best_qualified_active_hybrid", active[0] if active else None),
        ("experimental_snr_leader", valid[0] if valid else None),
    ]
    selected = {}
    for label, row in requested:
        if row:
            selected.setdefault(
                row["pair_id"],
                {
                    "front_id": row["front_id"],
                    "back_id": row["back_id"],
                    "validation_snr_db": row["snr_db"],
                    "validation_eligible": row["eligible"],
                    "roles": [],
                },
            )["roles"].append(label)
    return {
        "pairs": selected,
        "qualified_candidates": len(qualified),
        "qualified_active_hybrids": len(active),
        "qualification": "No qualified winner if all candidates fail gates; experimental leader is not a qualified method",
    }


class NonregCampaign:
    def __init__(
        self, input_root, output, spec, *, no_regression=True, comparison_configuration=None
    ):
        if not Path("/kaggle/input").exists():
            raise RuntimeError("Real-data numerical experiments run on Kaggle only")
        self.output, self.spec = Path(output), spec
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        parents = []
        for path in Path(input_root).rglob("artifact_manifest.json"):
            manifest = json.loads(path.read_text())
            if manifest.get("run_id") == spec["parent_run_id"]:
                parents.append((path.parent, manifest))
        if len(parents) != 1:
            raise ValueError("Require exactly one pinned completed source parent")
        self.parent, manifest = parents[0]
        if (
            not manifest.get("complete")
            or manifest["source_bundle_sha256"] != spec["parent_source_bundle_sha256"]
        ):
            raise ValueError("Pinned parent incomplete or different source")
        entries = {item["path"]: item for item in manifest["files"]}
        for name, expected in spec["input_hashes"].items():
            actual = sha256(self.parent / name)
            if actual != expected or actual != entries[name]["sha256"]:
                raise ValueError("Pinned input hash differs: " + name)
        self.caches = {}
        with np.load(self.parent / "inputs.npz", allow_pickle=False) as archive:
            for split in ["train", "val", "test"]:
                self.caches[split] = {
                    name: archive[f"{split}_{name}"].copy()
                    for name in ["raw", "clean", "eyes", "keys"]
                }
        with np.load(self.parent / "prefix_inputs.npz", allow_pickle=False) as archive:
            self.prefixes = {
                int(name.split("_")[0]): (
                    archive[name].copy(),
                    archive[name.replace("_raw", "_eyes")].copy(),
                )
                for name in archive.files
                if name.endswith("_raw")
            }
        self.baseline_cc = {}
        with (self.parent / "hybrid_search/record_metrics.csv").open(
            newline="", encoding="utf-8-sig"
        ) as stream:
            for row in csv.DictReader(stream):
                key, value = (row["split"], int(row["record"])), float(row["baseline_cc"])
                if key in self.baseline_cc and not np.isclose(
                    value, self.baseline_cc[key], rtol=0, atol=1e-10
                ):
                    raise ValueError("Archived evaluator-only comparator differs by configuration")
                self.baseline_cc[key] = value
        record_sets = {}
        for split, expected in [("train", 37), ("val", 8), ("test", 8)]:
            cache = self.caches[split]
            record_sets[split] = set(map(int, cache["keys"][:, 0]))
            if (
                len(record_sets[split]) != expected
                or cache["raw"].shape != (expected * 3, 19, 1024)
                or cache["eyes"].shape != (expected * 3, 2, 1024)
            ):
                raise ValueError("Source split/channel/window contract differs")
            for record, indices in records(cache):
                if not np.array_equal(cache["keys"][indices, 1], [2000, 3024, 4048]):
                    raise ValueError("Source scoring windows differ")
        if any(record_sets[a] & record_sets[b] for a, b in itertools.combinations(record_sets, 2)):
            raise ValueError("Recording split overlap")
        save_json(
            self.output / "input_audit.json",
            {
                "parent_run_id": spec["parent_run_id"],
                "verified_sha256": spec["input_hashes"],
                "records": {s: sorted(v) for s, v in record_sets.items()},
                "row_map_status": "paper-listed assumption; anatomical binding unverified",
                "split_status": "recordings development-exposed; participant IDs unknown",
                "clean_targets_used_by_runtime_cleaner": False,
                "archived_regression_comparator": "scalar baseline_cc only; not rerun or used to clean",
                "regions": REGIONS,
            },
        )
        save_json(
            self.output / "configuration.json",
            (
                comparison_configuration
                if comparison_configuration is not None
                else {
                    "frontal": frontal_recipes(),
                    "asr": asr_recipes(),
                    "frontal_strengths": [0.5, 1.0],
                    "asr_strengths": [0.25, 1.0],
                    "asr_gated": [False, True],
                    "regression_free": True,
                    "budget_seconds": spec.get("budget_seconds", 5400),
                }
            ),
        )
        self.base_memo, self.component_memo = {}, {}
        event(
            self.output,
            event="nonreg_source_ready" if no_regression else "regression_source_ready",
            source_bundle=spec["source_bundle_sha256"],
            input_hashes=spec["input_hashes"],
            no_regression=no_regression,
        )

    def check_budget(self):
        if time.monotonic() - self.started > self.spec.get("budget_seconds", 5400):
            raise RuntimeError("Bounded campaign budget reached; saved checkpoints retained")

    def base(self, domain, recipe, split, limit=None):
        self.check_budget()
        base_id = domain + "-" + identity(recipe)[:12]
        memo_key = (base_id, split, limit)
        if memo_key in self.base_memo:
            return self.base_memo[memo_key]
        path = self.output / "components" / f"{base_id}-{split}{'-preflight' if limit else ''}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        token = identity(
            dict(
                source=self.spec["source_bundle_sha256"],
                inputs=self.spec["input_hashes"],
                domain=domain,
                recipe=recipe,
                split=split,
                limit=limit,
            )
        )
        packed, completed, result = {}, {}, {}
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                packed = {k: archive[k].copy() for k in archive.files}
            meta = json.loads(str(packed.pop("metadata_json")))
            if meta["identity"] != token:
                raise ValueError("Component resume identity differs")
            completed = meta["completed"]
        cache, channels = self.caches[split], REGIONS[domain]
        selected = list(records(cache))
        if limit:
            # Fixed input-only selection: lowest/highest EOG RMS burden.
            burden = [
                (float(np.sqrt(np.mean(cache["eyes"][ix].astype(float) ** 2))), r, ix)
                for r, ix in selected
            ]
            burden.sort(key=lambda x: (x[0], x[1]))
            selected = [
                (r, ix) for _, r, ix in ([burden[0], burden[-1]] if limit == 2 else burden[:limit])
            ]
        for record, indices in selected:
            key = str(int(record))
            if key not in completed:
                started = time.perf_counter()
                raw, target, eyes = (cache[name][indices] for name in ["raw", "clean", "eyes"])
                prefix, prefix_eyes = self.prefixes[int(record)]
                error, status, details = None, True, []
                outputs = [raw[:, channels].astype(float), target[:, channels].astype(float)]
                event(
                    self.output,
                    event="nonreg_record_start",
                    config=base_id,
                    domain=domain,
                    recipe=recipe,
                    split=split,
                    record=int(record),
                )
                try:
                    if domain == "frontal":
                        for branch, values in enumerate([raw[:, channels], target[:, channels]]):
                            branch_output = []
                            for wave, reference in zip(values, eyes):
                                prediction, detail = clean_frontal(
                                    wave, reference, prefix[channels], prefix_eyes, recipe
                                )
                                branch_output.append(prediction)
                                status = status and detail["status"] == "ok"
                                details.append(
                                    dict(branch=["dirty", "clean_input"][branch], **detail)
                                )
                            outputs[branch] = np.stack(branch_output)
                    else:
                        estimator, detector, detail = fit_nonfrontal_asr(
                            prefix[channels], prefix_eyes, recipe
                        )
                        details.append(dict(calibration=detail))
                        for branch, values in enumerate([raw[:, channels], target[:, channels]]):
                            prediction, detail = transform_nonfrontal_asr(
                                estimator, to_contiguous(values)
                            )
                            outputs[branch] = to_windows(prediction)
                            details.append(dict(branch=["dirty", "clean_input"][branch], **detail))
                    if not all(
                        x.shape == raw[:, channels].shape and np.isfinite(x).all() for x in outputs
                    ):
                        raise RuntimeError("Cleaner output shape/finite contract failed")
                    if not status:
                        error = "Decomposition iteration limit; candidate excluded"
                except (
                    ValueError,
                    RuntimeError,
                    NotImplementedError,
                    np.linalg.LinAlgError,
                    FloatingPointError,
                ) as exc:
                    status, error = False, type(exc).__name__ + ": " + str(exc)
                    outputs = [raw[:, channels].astype(float), target[:, channels].astype(float)]
                regional_metrics = dict(
                    region_snr_db=float(
                        np.mean(
                            [
                                paired(p, t)["pooled_window_snr_db"]
                                for p, t in zip(outputs[0], target[:, channels])
                            ]
                        )
                    ),
                    clean_relative_rms=float(
                        np.mean(
                            [
                                preservation(p, t)["relative_change"]
                                for p, t in zip(outputs[1], target[:, channels])
                            ]
                        )
                    ),
                    **{
                        name
                        + "_abs": float(
                            np.mean(
                                [
                                    np.abs(correlations(p, e)[:, axis]).mean()
                                    for p, e in zip(outputs[0], eyes)
                                ]
                            )
                        )
                        for axis, name in enumerate(["heog", "veog"])
                    },
                )
                completed[key] = json_safe(
                    dict(
                        status=status,
                        error=error,
                        diagnostics=details,
                        metrics=regional_metrics,
                        runtime_seconds=time.perf_counter() - started,
                    )
                )
                packed[f"r{record}_dirty"], packed[f"r{record}_clean"] = outputs
                atomic_npz(
                    path,
                    {
                        **packed,
                        "metadata_json": np.asarray(
                            json.dumps(
                                json_safe(
                                    {
                                        "identity": token,
                                        "base_id": base_id,
                                        "recipe": recipe,
                                        "completed": completed,
                                    }
                                ),
                                allow_nan=False,
                            )
                        ),
                    },
                )
                event(
                    self.output,
                    event="nonreg_record_end",
                    config=base_id,
                    split=split,
                    record=int(record),
                    status=status,
                    error=error,
                    runtime_seconds=completed[key]["runtime_seconds"],
                    regional_metrics=regional_metrics,
                )
            result[int(record)] = dict(
                dirty=packed[f"r{record}_dirty"], clean=packed[f"r{record}_clean"], **completed[key]
            )
        self.base_memo[memo_key] = result
        return result

    def preflight(self):
        rows = []
        for domain, recipe in [
            ("frontal", frontal_recipes()[0]),
            ("frontal", frontal_recipes()[2]),
            ("frontal", frontal_recipes()[4]),
            ("nonfrontal", asr_recipes()[0]),
            ("nonfrontal", asr_recipes()[1]),
        ]:
            outputs = self.base(domain, recipe, "train", 2)
            for record, result in outputs.items():
                ix = np.flatnonzero(self.caches["train"]["keys"][:, 0] == record)
                truth = self.caches["train"]["clean"][ix][:, REGIONS[domain]]
                rows.append(
                    dict(
                        domain=domain,
                        recipe=json.dumps(recipe, sort_keys=True),
                        record=record,
                        status=result["status"],
                        error=result["error"],
                        region_snr_db=float(
                            np.mean(
                                [
                                    paired(p, t)["pooled_window_snr_db"]
                                    for p, t in zip(result["dirty"], truth)
                                ]
                            )
                        ),
                    )
                )
        write_csv(self.output / "preflight.csv", rows)
        save_json(self.output / "preflight.json", rows)
        if not any(r["status"] and r["domain"] == "frontal" for r in rows):
            raise RuntimeError("No frontal candidate passed preflight")
        event(
            self.output,
            event="nonreg_preflight_complete",
            results=rows,
            qualification="Input-burden-selected training cases only, not selected test results",
        )
        return rows

    def component_menu(self, split):
        cache = self.caches[split]
        menus = {
            domain: {"identity": {"recipe": {"family": "identity"}, "strength": 0.0}}
            for domain in ["frontal", "nonfrontal"]
        }
        for domain, recipes in [("frontal", frontal_recipes()), ("nonfrontal", asr_recipes())]:
            for recipe in recipes:
                base = self.base(domain, recipe, split)
                for strength, gated in itertools.product(
                    [0.5, 1.0] if domain == "frontal" else [0.25, 1.0],
                    [True] if domain == "frontal" else [False, True],
                ):
                    spec = dict(recipe=recipe, strength=strength, gated=gated)
                    key = domain + "-" + identity(spec)[:12]
                    item = dict(**spec, records={})
                    for record, indices in records(cache):
                        original = [
                            cache[name][indices][:, REGIONS[domain]].astype(float)
                            for name in ["raw", "clean"]
                        ]
                        values = base[int(record)]
                        branches = []
                        for initial, name in zip(original, ["dirty", "clean"]):
                            if domain == "frontal":
                                branches.append(initial + strength * (values[name] - initial))
                            else:
                                _, prefix_eyes = self.prefixes[int(record)]
                                detector = fit_event_detector(prefix_eyes)
                                event_mask = detect_events(
                                    to_contiguous(cache["eyes"][indices]), detector
                                )
                                branches.append(
                                    to_windows(
                                        mix_asr(
                                            to_contiguous(initial),
                                            to_contiguous(values[name]),
                                            event_mask,
                                            strength=strength,
                                            gated=gated,
                                        )
                                    )
                                )
                        item["records"][int(record)] = dict(
                            dirty=branches[0],
                            clean=branches[1],
                            status=values["status"],
                            error=values["error"],
                        )
                    menus[domain][key] = item
        self.component_memo[split] = menus
        save_json(
            self.output / f"{split}_components.json",
            {
                d: {k: {a: b for a, b in v.items() if a != "records"} for k, v in menu.items()}
                for d, menu in menus.items()
            },
        )
        return menus

    def score_pair(self, split, front_id, back_id, menus, keep=False):
        cache = self.caches[split]
        record_rows, channel_rows = [], []
        outputs = np.empty_like(cache["raw"], dtype=float)
        clean_outputs = np.empty_like(cache["clean"], dtype=float)
        pair_id = "pair-" + identity([front_id, back_id])[:12]
        for record, indices in records(cache):
            raw, clean, eyes = (cache[k][indices] for k in ["raw", "clean", "eyes"])
            pieces, valid = [], True
            errors = []
            for domain, key in [("frontal", front_id), ("nonfrontal", back_id)]:
                value = None if key == "identity" else menus[domain][key]["records"][int(record)]
                pieces.append(None if value is None else (value["dirty"], value["clean"]))
                if value is not None:
                    valid = valid and value["status"]
                    if value["error"]:
                        errors.append(value["error"])
            prediction, counterfactual = compose(raw, clean, *pieces)
            metric, _, channels = evaluate_windows(
                prediction,
                counterfactual,
                clean,
                self.baseline_cc[(split, int(record))],
                valid,
                eyes=eyes,
                raw=raw,
            )
            row = dict(
                pair_id=pair_id, split=split, record=int(record), error="; ".join(errors), **metric
            )
            for axis, number in [("heog", 0), ("veog", 1)]:
                corr = np.stack([correlations(p, e)[:, number] for p, e in zip(prediction, eyes)])
                row[axis + "_abs"] = float(np.abs(corr).mean())
                row[axis + "_signed"] = float(corr.mean())
            for region in ["frontal", "nonfrontal"]:
                row[region + "_snr_db"] = float(
                    np.mean(
                        [
                            paired(p[REGIONS[region]], t[REGIONS[region]])["pooled_window_snr_db"]
                            for p, t in zip(prediction, clean)
                        ]
                    )
                )
            record_rows.append(row)
            if keep:
                for item in channels:
                    window, channel = item["window"], item["channel"]
                    change = preservation(
                        counterfactual[window, channel : channel + 1],
                        clean[window, channel : channel + 1],
                    )
                    item.update({"clean_" + k: v for k, v in change.items()})
                channel_rows.extend(
                    [dict(pair_id=pair_id, split=split, record=int(record), **r) for r in channels]
                )
                outputs[indices], clean_outputs[indices] = prediction, counterfactual
        mean_keys = [
            "snr_db",
            "frontal_snr_db",
            "nonfrontal_snr_db",
            "dirty_clean_cc",
            "relative_change",
            "alpha_error_db",
            "beta_error_db",
            "covariance_relative_error",
            "heog_abs",
            "veog_abs",
            "heog_signed",
            "veog_signed",
        ]
        summary = dict(
            pair_id=pair_id,
            front_id=front_id,
            back_id=back_id,
            split=split,
            records=len(record_rows),
            failed_records=sum(not r["status"] for r in record_rows),
            defined=all(r["defined"] for r in record_rows),
            eligible=all(r["eligible"] for r in record_rows),
            **{k: float(np.mean([r[k] for r in record_rows])) for k in mean_keys},
        )
        if keep:
            atomic_npz(
                self.output / "selected" / f"{pair_id}-{split}.npz",
                dict(
                    raw=cache["raw"],
                    clean=cache["clean"],
                    eyes=cache["eyes"],
                    keys=cache["keys"],
                    prediction=outputs,
                    clean_output=clean_outputs,
                ),
            )
            write_csv(self.output / "selected" / f"{pair_id}-{split}-channels.csv", channel_rows)
        return summary, record_rows

    def compare_validation(self):
        menus = self.component_menu("val")
        summaries, records_table = [], []
        self.front_ids, self.back_ids = list(menus["frontal"]), list(menus["nonfrontal"])
        for front in self.front_ids:
            self.check_budget()
            for back in self.back_ids:
                summary, rows = self.score_pair("val", front, back, menus)
                summaries.append(summary)
                records_table.extend(rows)
            write_csv(self.output / "validation_pairs.csv", summaries)
            write_csv(self.output / "validation_record_metrics.csv", records_table)
            event(
                self.output,
                event="nonreg_pairs_progress",
                pairs=len(summaries),
                total=len(self.front_ids) * len(self.back_ids),
                latest_frontal=front,
                current_snr_leader=max(summaries, key=lambda r: r["snr_db"]),
            )
        self.validation = summaries
        selection = choose_shortlist(summaries)
        selection["identity"] = next(
            r["pair_id"] for r in summaries if r["front_id"] == r["back_id"] == "identity"
        )
        selection["pairs"].setdefault(
            selection["identity"],
            dict(
                front_id="identity",
                back_id="identity",
                roles=["identity_control"],
                validation_eligible=next(
                    r["eligible"] for r in summaries if r["pair_id"] == selection["identity"]
                ),
            ),
        )
        path = self.output / "selection.json"
        if path.exists() and json.loads(path.read_text()) != json_safe(selection):
            raise ValueError("Frozen validation selection differs on rerun")
        save_json(path, json_safe(selection))
        self.selection = selection
        for pair in selection["pairs"].values():
            self.score_pair("val", pair["front_id"], pair["back_id"], menus, keep=True)
        event(self.output, event="nonreg_selection_frozen", **selection)
        return selection

    def evaluate_selected(self):
        # Build only the frozen component bases on test; no test-wide search.
        selected_menus = {"frontal": {"identity": {}}, "nonfrontal": {"identity": {}}}
        val_menus = self.component_memo["val"]
        cache = self.caches["test"]
        for choice in self.selection["pairs"].values():
            for domain, key in [("frontal", choice["front_id"]), ("nonfrontal", choice["back_id"])]:
                if key in selected_menus[domain]:
                    continue
                spec = val_menus[domain][key]
                base = self.base(domain, spec["recipe"], "test")
                item = dict(records={})
                for record, indices in records(cache):
                    branches = []
                    for name in ["raw", "clean"]:
                        original = cache[name][indices][:, REGIONS[domain]].astype(float)
                        value = base[int(record)]["dirty" if name == "raw" else "clean"]
                        if domain == "frontal":
                            prediction = original + spec["strength"] * (value - original)
                        else:
                            params = fit_event_detector(self.prefixes[int(record)][1])
                            mask = detect_events(to_contiguous(cache["eyes"][indices]), params)
                            prediction = to_windows(
                                mix_asr(
                                    to_contiguous(original),
                                    to_contiguous(value),
                                    mask,
                                    strength=spec["strength"],
                                    gated=spec["gated"],
                                )
                            )
                        branches.append(prediction)
                    item["records"][int(record)] = dict(
                        dirty=branches[0],
                        clean=branches[1],
                        status=base[int(record)]["status"],
                        error=base[int(record)]["error"],
                    )
                selected_menus[domain][key] = item
        summaries, rows = [], []
        for key, choice in self.selection["pairs"].items():
            summary, record_rows = self.score_pair(
                "test", choice["front_id"], choice["back_id"], selected_menus, keep=True
            )
            summaries.append(dict(**summary, roles="; ".join(choice["roles"])))
            rows.extend(record_rows)
            event(self.output, event="nonreg_test_result", **summaries[-1])
        write_csv(self.output / "selected_test_results.csv", summaries)
        write_csv(self.output / "selected_test_record_metrics.csv", rows)
        save_json(
            self.output / "summary.json",
            dict(
                results=summaries,
                selection=self.selection,
                no_regression=True,
                qualification="Previously exposed recording split; no fresh generalization claim",
            ),
        )
        mode_rows = []
        for path in sorted((self.output / "components").glob("frontal-*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata_json"]))
            for record, value in meta["completed"].items():
                for window, detail in enumerate(value["diagnostics"]):
                    for mode in detail.get("modes", []):
                        row = dict(
                            component_file=path.name,
                            record=int(record),
                            branch=detail["branch"],
                            window=window % 3,
                            event_fraction=detail["event_fraction"],
                            family=detail["family"],
                            status=detail["status"],
                            **mode,
                        )
                        for field in ["correlations_hv", "correlations_hv_valid", "wavelet_limits"]:
                            if field in row:
                                row[field] = json.dumps(row[field])
                        mode_rows.append(row)
        write_csv(self.output / "mode_associations.csv", mode_rows)
        import pandas as pd

        comparison = pd.DataFrame(summaries)
        for split in ["val", "test"]:
            with np.load(
                self.parent / f"hybrid_search/baseline-historical-{split}.npz", allow_pickle=False
            ) as archived:
                rows = []
                for record, indices in records(self.caches[split]):
                    score = np.mean(
                        [
                            paired(p, t)["pooled_window_snr_db"]
                            for p, t in zip(
                                archived["prediction"][indices], archived["clean"][indices]
                            )
                        ]
                    )
                    rows.append(dict(record=int(record), snr_db=float(score)))
            save_json(
                self.output / f"legacy_comparison_{split}.json",
                dict(
                    method="historical_frontal_identity_nonfrontal",
                    regression_assisted=True,
                    newly_executed=False,
                    eligible_new_method=False,
                    source_sha256=self.spec["input_hashes"][
                        f"hybrid_search/baseline-historical-{split}.npz"
                    ],
                    snr_db=float(np.mean([r["snr_db"] for r in rows])),
                    records=rows,
                ),
            )
        html = '<html><head><meta charset="utf-8"><title>Regression-free VMD ASR results</title><style>body{font-family:Arial;margin:30px}table{border-collapse:collapse;font-size:12px}td,th{padding:5px;border:1px solid #ccc}img{max-width:100%}</style></head><body>'
        html += "<h1>Regression-free regional comparison</h1><p>Previously exposed recording split. Qualified selection enforces all preservation gates. Experimental leaders may fail them.</p>"
        html += "<h2>Frozen test results</h2>" + comparison.to_html(index=False, escape=True)
        html += '<p><a href="mode_associations.csv">Mode association table</a> | <a href="validation_pairs.csv">All validation pairs CSV</a> | <a href="selected_waveforms.pdf">All19 waveform gallery</a></p><img src="all_pair_snr.png" alt="All pair SNR heatmap">'
        html += (
            "<h2>All validation combinations</h2>"
            + pd.DataFrame(self.validation).to_html(index=False, escape=True)
            + "</body></html>"
        )
        (self.output / "index.html").write_text(html, encoding="utf-8")
        return summaries
