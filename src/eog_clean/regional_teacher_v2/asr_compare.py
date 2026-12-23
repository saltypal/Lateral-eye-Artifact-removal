"""Pair one fixed frontal V2 checkpoint with bounded raw-input ASR recipes."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..campaign_contracts import atomic_npz, json_safe
from ..data import save_json, sha256
from .asr import fit as fit_asr, replay as replay_asr, compose
from .frontal import DecompositionCache, load_klados, region, tensor
from .metrics import correlation_summary, pooled_snr_db, preservation_metrics
from .search import _forward, make_model


def _read_parent(input_root, parent_spec):
    manifests = []
    for path in Path(input_root).rglob("artifact_manifest.json"):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("run_id") == parent_spec["parent_run_id"]:
            manifests.append((path.parent, manifest))
    if len(manifests) != 1:
        raise ValueError("Expected exactly one pinned ASR calibration parent")
    root, manifest = manifests[0]
    if (
        not manifest.get("complete")
        or manifest.get("source_bundle_sha256") != parent_spec["parent_source_bundle_sha256"]
    ):
        raise ValueError("ASR calibration source parent is incomplete or changed")
    entries = {row["path"]: row for row in manifest["files"]}
    for name, digest in parent_spec["input_hashes"].items():
        if (
            name not in entries
            or entries[name]["sha256"] != digest
            or sha256(root / name) != digest
        ):
            raise ValueError("Pinned ASR calibration input hash mismatch: " + name)
    with np.load(root / "inputs.npz", allow_pickle=False) as z:
        arrays = {
            split: {key: z[f"{split}_{key}"].copy() for key in ("raw", "clean", "eyes", "keys")}
            for split in ("train", "val", "test")
        }
    with np.load(root / "prefix_inputs.npz", allow_pickle=False) as z:
        prefixes = {
            int(name.split("_")[0]): (z[name].copy(), z[name.replace("_raw", "_eyes")].copy())
            for name in z.files
            if name.endswith("_raw")
        }
    val = arrays["val"]
    if (
        val["raw"].shape != (24, 19, 1024)
        or val["clean"].shape != (24, 19, 1024)
        or val["eyes"].shape != (24, 2, 1024)
    ):
        raise ValueError("Pinned ASR validation arrays differ from 8x3x19x1024 contract")
    if not all(np.isfinite(val[key]).all() for key in ("raw", "clean", "eyes")):
        raise ValueError("Nonfinite ASR validation arrays")
    if len(prefixes) < 45:
        raise ValueError("Dirty-prefix archive is incomplete")
    if any(
        raw.shape != (19, 2000)
        or eyes.shape != (2, 2000)
        or not np.isfinite(raw).all()
        or not np.isfinite(eyes).all()
        for raw, eyes in prefixes.values()
    ):
        raise ValueError("Require finite original 19x2000 contaminated calibration prefixes")
    return (
        arrays,
        prefixes,
        dict(
            root=str(root),
            run_id=manifest["run_id"],
            source_bundle_sha256=manifest["source_bundle_sha256"],
            input_hashes=parent_spec["input_hashes"],
        ),
    )


def recipes():
    """Matched 0.33-dimension, 0.5-s bank; 20/30 cutoffs and two strengths."""
    base = []
    for family in ("standard", "riemannian_windowed"):
        base += [
            dict(family=family, cutoff=cut, calibration=policy)
            for cut, policy in ((20.0, "native"), (30.0, "contiguous_eeg_4s"))
        ]
    for family in ("juggler_dbscan", "juggler_gev"):
        base += [dict(family=family, cutoff=cut, calibration="native") for cut in (20.0, 30.0)]
    return [
        dict(**row, max_dimensions=0.33, window_seconds=0.5, strength=strength)
        for row in base
        for strength in (0.5, 1.0)
    ]


def run_asr_comparison(
    prepared, input_root, direct_output_root, output, config, run_spec, parent_spec
):
    """Re-evaluate V2+ASR on validation; final eight stay closed.

    ASR calibration and input use raw contaminated non-frontal EEG only. The
    paired clean branch is a counterfactual evaluator for preservation, never
    used to fit ASR or the frontal V2 model.
    """
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays, prefixes, parent_audit = _read_parent(input_root, parent_spec)
    artifact = Path(direct_output_root).resolve()
    direct_manifest = json.loads((artifact / "artifact_manifest.json").read_text())
    if (
        direct_manifest.get("run_id") != run_spec["direct_run_id"]
        or not direct_manifest.get("complete")
        or direct_manifest.get("source_bundle_sha256") != run_spec["direct_source_bundle_sha256"]
    ):
        raise ValueError("Direct V2 run artifact identity is not verified")
    trained = json.loads((artifact / "direct_v2_result.json").read_text())
    if trained.get("training_epochs_completed") != 100:
        raise ValueError("ASR pairing requires the requested complete 100-epoch V2 model")
    direct_checkpoint = artifact / "direct_v2_final.pt"
    if sha256(direct_checkpoint) != run_spec["direct_checkpoint_sha256"]:
        raise ValueError("V2 checkpoint hash differs from frozen ASR comparison spec")
    state = torch.load(direct_checkpoint, map_location="cpu", weights_only=False)
    if state.get("source_bundle_sha256") != run_spec["direct_source_bundle_sha256"]:
        raise ValueError("V2 checkpoint source lineage differs")
    recipe = state["recipe"]
    model = make_model(recipe, state["seed"])
    model.load_state_dict(state["model"])
    model.hard_gate = bool(state["hard_gate"])
    model.gate_offset = float(state["gate_offset"])
    model.eval()
    train = load_klados(prepared, config, "train")
    validation = load_klados(prepared, config, "val")
    fit_ids = set(state["fit_records"])
    fit_rows = [row for row in train if str(row["record"]) in fit_ids]
    cache = DecompositionCache(output / "mode_cache", config, state["source_bundle_sha256"])
    by_key = {(int(row["record"]), int(row["start"])): row for row in validation}
    old_val = arrays["val"]
    old_index = {(int(record), int(start)): i for i, (record, start) in enumerate(old_val["keys"])}
    if set(by_key) != set(old_index):
        raise ValueError("Prepared V2 and ASR validation keys differ")
    # Confirm all three sources refer to the same exact waveform-scale protocol.
    for key, row in by_key.items():
        i = old_index[key]
        if not (
            np.allclose(row["x"], old_val["raw"][i], rtol=1e-5, atol=1e-5)
            and np.allclose(row["s"], old_val["clean"][i], rtol=1e-5, atol=1e-5)
            and np.allclose(row["e"], old_val["eyes"][i], rtol=1e-5, atol=1e-5)
        ):
            raise ValueError(
                "Prepared Klados and ASR arrays do not contain matched waveforms: " + str(key)
            )
    frontal_ids = list(config["frontal_indices"])
    nf_ids = [i for i in range(19) if i not in frontal_ids]
    # Recompute the frozen V2 branch once per validation waveform, from original EEG.
    frontal = {}
    clean_frontal = {}
    with torch.no_grad():
        for key, row in by_key.items():
            x, s, e = region(row, frontal_ids)
            modes, diag = cache.get(x, (3, 2000), "dirty")
            clean_modes, clean_diag = cache.get(s, (3, 2000), "clean")
            if any(d.get("hit_iteration_limit", True) for d in diag + clean_diag):
                raise RuntimeError("Unconverged frontal VMD during ASR pairing")
            frontal[key] = _forward(model, tensor(x)[None], tensor(modes)[None], tensor(e)[None])[
                0
            ].numpy()
            clean_frontal[key] = _forward(
                model, tensor(s)[None], tensor(clean_modes)[None], tensor(e)[None]
            )[0].numpy()
    baseline_report = _score_recipe(
        "no_asr",
        None,
        arrays["val"],
        prefixes,
        by_key,
        old_index,
        frontal,
        clean_frontal,
        nf_ids,
        frontal_ids,
        output,
    )
    reports = [baseline_report]
    for recipe_index, asr_recipe in enumerate(recipes()):
        label = f"{asr_recipe['family']}-c{int(asr_recipe['cutoff'])}-{asr_recipe['calibration']}-s{asr_recipe['strength']}"
        print("ASR_RECIPE_START", label, flush=True)
        try:
            report = _score_recipe(
                label,
                asr_recipe,
                arrays["val"],
                prefixes,
                by_key,
                old_index,
                frontal,
                clean_frontal,
                nf_ids,
                frontal_ids,
                output,
            )
            report["status"] = "scored"
        except Exception as exc:
            report = dict(
                recipe_id=label,
                recipe=asr_recipe,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                records=[],
                complete_validation=False,
            )
        reports.append(report)
        print(
            "ASR_RECIPE_RESULT",
            json.dumps(
                {
                    k: report.get(k)
                    for k in (
                        "recipe_id",
                        "status",
                        "whole_head_snr_db",
                        "frontal_snr_db",
                        "nonfrontal_snr_db",
                        "eligible_records",
                        "elapsed_seconds",
                        "error",
                    )
                },
                allow_nan=False,
            ),
            flush=True,
        )
        save_json(output / f"{recipe_index:02d}-{label}.json", json_safe(report))
    rows = []
    for report in reports:
        rows.append(
            {
                k: report.get(k)
                for k in (
                    "recipe_id",
                    "status",
                    "whole_head_snr_db",
                    "frontal_snr_db",
                    "nonfrontal_snr_db",
                    "heog_abs_before_mean",
                    "heog_abs_after_mean",
                    "veog_abs_before_mean",
                    "veog_abs_after_mean",
                    "preservation_pass_records",
                    "eligible_records",
                    "elapsed_seconds",
                )
            }
        )
    fields = list(rows[0])
    with (output / "asr_comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    eligible = [
        r
        for r in reports
        if r.get("status") == "scored"
        and r.get("eligible_records") == 8
        and r.get("preservation_pass_records") == 8
        and r.get("whole_head_snr_db") is not None
        and r.get("whole_head_snr_db") > baseline_report["whole_head_snr_db"]
    ]
    result = dict(
        status="asr_pairing_complete",
        direct_v2_frontal_validation_snr_db=trained["frontal_validation_snr_db"],
        no_asr_combined_validation_snr_db=baseline_report["whole_head_snr_db"],
        candidate_count=len(reports) - 1,
        qualified_improved_candidates=[r["recipe_id"] for r in eligible],
        selected=(
            max(eligible, key=lambda r: r["whole_head_snr_db"])["recipe_id"] if eligible else None
        ),
        reports=reports,
        source_parent=parent_audit,
        asr_calibration="matched contaminated 12x2000 prefix; no clean EOG or future scoring samples",
        final_test_accessed=False,
        preclean=False,
        elapsed_seconds=time.monotonic() - started,
        selection="validation SNR among complete eight-record candidates passing preservation; no candidate if none pass",
    )
    save_json(output / "asr_pairing_result.json", json_safe(result))
    return result


def _score_recipe(
    label,
    asr_recipe,
    cache_values,
    prefixes,
    by_key,
    old_index,
    frontal,
    clean_frontal,
    nf_ids,
    frontal_ids,
    output,
):
    from .metrics import qualification_gates, probe_response_metrics

    started = time.monotonic()
    per_record = []
    signals = errors = 0.0
    all_x = []
    all_y = []
    all_s = []
    for record in sorted({key[0] for key in by_key}):
        keys = sorted((key for key in by_key if key[0] == record), key=lambda key: key[1])
        indices = [old_index[key] for key in keys]
        x = np.concatenate([by_key[k]["x"] for k in keys], axis=-1)
        s = np.concatenate([by_key[k]["s"] for k in keys], axis=-1)
        e = np.concatenate([by_key[k]["e"] for k in keys], axis=-1)
        prefix = prefixes.get(int(record))
        if prefix is None:
            raise ValueError(
                f"Missing contaminated calibration prefix for validation record {record}"
            )
        raw_nf = x[nf_ids]
        clean_nf = s[nf_ids]
        if asr_recipe is None:
            out_nf = raw_nf.copy()
            clean_out_nf = clean_nf.copy()
            calibration = {"identity": True}
            diagnostic = {"identity": True}
        else:
            fit_recipe = {
                k: asr_recipe[k]
                for k in ("family", "cutoff", "calibration", "max_dimensions", "window_seconds")
            }
            fitted, calibration = fit_asr(prefix[0][nf_ids], fit_recipe, fs=200)
            out_nf, diagnostic = replay_asr(fitted, raw_nf, asr_recipe["strength"])
            clean_out_nf, clean_diagnostic = replay_asr(fitted, clean_nf, asr_recipe["strength"])
            diagnostic["clean_branch"] = clean_diagnostic
        out_front = np.concatenate([frontal[k] for k in keys], axis=-1)
        clean_out_front = np.concatenate([clean_frontal[k] for k in keys], axis=-1)
        y = compose(x, out_front, out_nf, frontal_ids)
        z = compose(s, clean_out_front, clean_out_nf, frontal_ids)
        whole = pooled_snr_db(s, y)
        front = pooled_snr_db(s[frontal_ids], y[frontal_ids])
        back = pooled_snr_db(s[nf_ids], y[nf_ids])
        preservation = preservation_metrics(s, z, x, y)
        correlations = correlation_summary(x, y, e[0], e[1], s)
        # Existing hard gates are applied to measured preservation. Independent
        # probe tests are reported separately in a later qualification pass.
        checks = dict(
            clean_waveform_le_1pct=preservation["waveform_relative_rms"] <= 0.01,
            covariance_le_2pct=preservation["covariance_norm_change"] <= 0.02,
            alpha_beta_power_le_0_5db=max(
                preservation["worst_channel_alpha_error_db"],
                preservation["worst_channel_beta_error_db"],
            )
            <= 0.5,
            clean_cc_error_le_0_005=preservation["clean_cc_error"] <= 0.005,
            correlation_deterioration_le_0_005=preservation["cc_deterioration"] <= 0.005,
        )
        per_record.append(
            dict(
                record=str(record),
                whole_head=whole,
                frontal=front,
                nonfrontal=back,
                preservation=preservation,
                preservation_checks=checks,
                correlations=correlations,
                calibration=calibration,
                transform=diagnostic,
            )
        )
        signals += whole["signal_energy"]
        errors += whole["error_energy"]
        all_x.append(x)
        all_y.append(y)
        all_s.append(s)
        atomic_npz(
            output / "waveforms" / f"{label}-record-{record}.npz",
            dict(raw=x, clean=s, eog=e, output=y, clean_input_output=z),
        )
    all_x = np.concatenate(all_x, axis=-1)
    all_y = np.concatenate(all_y, axis=-1)
    all_s = np.concatenate(all_s, axis=-1)
    pooled = 10 * np.log10(signals / errors) if signals > 0 and errors > 0 else None
    hs = [
        c["heog_before_absolute"]
        for r in per_record
        for c in r["correlations"]["channels"]
        if c["heog_before_absolute"] is not None
    ]
    ha = [
        c["heog_after_absolute"]
        for r in per_record
        for c in r["correlations"]["channels"]
        if c["heog_after_absolute"] is not None
    ]
    vs = [
        c["veog_before_absolute"]
        for r in per_record
        for c in r["correlations"]["channels"]
        if c["veog_before_absolute"] is not None
    ]
    va = [
        c["veog_after_absolute"]
        for r in per_record
        for c in r["correlations"]["channels"]
        if c["veog_after_absolute"] is not None
    ]
    passed = sum(all(row["preservation_checks"].values()) for row in per_record)
    return dict(
        recipe_id=label,
        recipe=asr_recipe,
        status="scored",
        complete_validation=len(per_record) == 8,
        whole_head_snr_db=pooled,
        frontal_snr_db=pooled_snr_db(all_s[frontal_ids], all_y[frontal_ids])["pooled_snr_db"],
        nonfrontal_snr_db=pooled_snr_db(all_s[nf_ids], all_y[nf_ids])["pooled_snr_db"],
        heog_abs_before_mean=float(np.mean(hs)) if hs else None,
        heog_abs_after_mean=float(np.mean(ha)) if ha else None,
        veog_abs_before_mean=float(np.mean(vs)) if vs else None,
        veog_abs_after_mean=float(np.mean(va)) if va else None,
        preservation_pass_records=passed,
        eligible_records=passed if passed == 8 else 0,
        records=per_record,
        elapsed_seconds=time.monotonic() - started,
        limitation="Validation-exposed comparison; probe qualification not yet run; no final/test data accessed",
    )
