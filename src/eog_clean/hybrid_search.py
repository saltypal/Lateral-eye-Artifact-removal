"""Bounded CPU search with validation-only selection and disjoint composition.

The campaign owns numerical base checkpoints. This module retains compact
candidate scores and only three component finalists per region. Targets enter
evaluation and the explicitly train-fitted gain adapter, never base inference.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from .campaign import FIXED_VMD
from .campaign_contracts import REGIONS, atomic_npz, checkpoint_paths, config_id, json_safe, records
from .campaign_metrics import evaluate_windows
from .data import save_json
from .methods import window_regression
from .metrics import correlations

THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.9)
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
FAMILIES = ("standard", "riemannian_windowed", "dbscan", "gev")


def _write_csv(path, rows):
    if not rows:
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(json_safe(rows))


def initialize(campaign):
    """Idempotently attach an identity-bound, restartable search state."""
    if hasattr(campaign, "_hybrid"):
        return _summary(campaign)
    root = campaign.output / "hybrid_search"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "state.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            identity=campaign.resume_identity,
            started=time.time(),
            budget_seconds=7200,
            candidates=[],
            record_rows=[],
            leaders={"frontal": [], "nonfrontal": []},
            done=[],
            skipped=[],
            base_runs=0,
        )
    )
    if state["identity"] != campaign.resume_identity:
        raise ValueError("Hybrid search resume identity differs")
    campaign._hybrid = state
    campaign._hybrid_root = root
    _persist(campaign)
    return _summary(campaign)


def _summary(campaign):
    state = campaign._hybrid
    return dict(
        directory=str(campaign._hybrid_root),
        candidates=len(state["candidates"]),
        base_runs=state["base_runs"],
        done=state["done"],
        skipped=state["skipped"],
        elapsed_seconds=time.time() - state["started"],
        best_components={
            domain: (
                dict(
                    config_id=rows[0]["config_id"],
                    snr_db=rows[0]["snr_db"],
                    spec=rows[0]["spec"],
                    ocular_correlations=rows[0].get("ocular_correlations"),
                )
                if rows
                else None
            )
            for domain, rows in state["leaders"].items()
        },
        component_score_scope="whole19 with the other region unchanged",
    )


def _persist(campaign):
    state = campaign._hybrid
    save_json(campaign._hybrid_root / "state.json", json_safe(state))
    _write_csv(
        campaign._hybrid_root / "candidates.csv",
        [
            dict(row, spec=json.dumps(json_safe(row["spec"]), sort_keys=True))
            for row in state["candidates"]
        ],
    )
    _write_csv(campaign._hybrid_root / "record_metrics.csv", state["record_rows"])


def _available(campaign, label):
    if time.time() - campaign._hybrid["started"] < campaign._hybrid["budget_seconds"]:
        return True
    if label not in campaign._hybrid["skipped"]:
        campaign._hybrid["skipped"].append(label)
        _persist(campaign)
    return False


def _base(campaign, recipe, domain, split="val", record_limit=None):
    key = config_id({**recipe, "domain": domain})
    campaign.run_recipe(recipe, domain, split, record_limit=record_limit)
    campaign._hybrid["base_runs"] += 1
    output = {}
    for record, indices in records(campaign.caches[split]):
        directory = campaign.output / "configs" / key
        path, detail_path = checkpoint_paths(
            directory, f"{split}-record-{record:02d}", campaign.temporary_checkpoints
        )
        if not path.exists():
            continue
        detail = json.loads(detail_path.read_text())
        with np.load(path, allow_pickle=False) as stream:
            arrays = {
                name: stream[name].copy() for name in stream.files if name != "diagnostics_json"
            }
        output[int(record)] = dict(
            arrays=arrays, status=bool(detail["status"]), error=detail.get("error"), indices=indices
        )
    return output


def mode_corrections(modes, valid, eyes, thresholds=THRESHOLDS, ridge=0.001):
    """Reuse each mode regression across every gate, preserving original units."""
    modes = np.asarray(modes)
    if modes.ndim != 3 or np.asarray(valid).shape != (modes.shape[0],):
        raise ValueError("Expected channel x mode x time and channel validity")
    corrections = {threshold: np.zeros((len(modes), modes.shape[-1])) for threshold in thresholds}
    for channel, vectors in enumerate(modes):
        if not valid[channel]:
            continue
        association = correlations(vectors, eyes)
        regression = window_regression(vectors, eyes, ridge)
        scores = np.max(np.abs(association), axis=1)
        finite = np.isfinite(association).all(axis=1)
        for threshold in thresholds:
            corrections[threshold][channel] = regression[finite & (scores >= threshold)].sum(axis=0)
    return corrections


def compose_outputs(raw, clean, components):
    """Compose saved regional outputs without adding regional dB metrics."""
    dirty = np.asarray(raw).copy()
    counterfactual = np.asarray(clean).copy()
    used = set()
    for domain, outputs in components:
        channels = REGIONS[domain]
        if used.intersection(channels):
            raise ValueError("Regional composition overlaps")
        used.update(channels)
        if (
            outputs[0].shape != raw[:, channels].shape
            or outputs[1].shape != clean[:, channels].shape
        ):
            raise ValueError("Component output axes differ")
        dirty[:, channels], counterfactual[:, channels] = outputs
    return dirty, counterfactual


def select_candidates(rows, expected_records, limit=3):
    valid = [
        row
        for row in rows
        if row["records"] == expected_records
        and row["failed_records"] == 0
        and row["defined"]
        and row["snr_db"] is not None
        and not np.isnan(row["snr_db"])
    ]
    return sorted(valid, key=lambda row: (-row["snr_db"], row["config_id"]))[:limit]


def _score(campaign, spec, components, split="val", retain=True):
    """Evaluate whole19 waveforms; a missing/failed component disqualifies a row."""
    key = config_id(spec)
    state = campaign._hybrid
    previous = next(
        (r for r in state["candidates"] if r["config_id"] == key and r["split"] == split), None
    )
    if previous:
        return previous
    rows, arrays, ocular = [], {}, []
    for record, indices in records(campaign.caches[split]):
        cache = campaign.caches[split]
        raw, target, eyes = (cache[name][indices] for name in ("raw", "clean", "eyes"))
        pieces, status, errors = [], True, []
        for domain, output in components:
            item = output.get(int(record))
            if item is None:
                status = False
                errors.append("missing " + domain)
                continue
            status = status and item["status"]
            if item.get("error"):
                errors.append(item["error"])
            pieces.append((domain, (item["dirty"], item["clean"])))
        dirty, clean = compose_outputs(raw, target, pieces)
        baseline, _ = campaign.baseline(record, target, eyes, REGIONS["whole"])
        from .metrics import paired

        baseline_cc = float(
            np.mean([np.mean(paired(p, t)["pearson_cc"]) for p, t in zip(baseline, target)])
        )
        metric, windows, channels = evaluate_windows(
            dirty, clean, target, baseline_cc, status, eyes=eyes, raw=raw
        )
        ocular.extend(channels)
        row = dict(
            config_id=key,
            split=split,
            record=int(record),
            error="; ".join(errors) or None,
            **metric,
        )
        rows.append(row)
        if retain:
            arrays[f"r{record}_dirty"] = dirty
            arrays[f"r{record}_clean"] = clean
        # All candidate record metrics persist; channel tables are only retained
        # for shortlisted/final configurations to avoid enormous reports.
        if spec["family"] in ("hybrid", "identity", "historical_baseline"):
            for channel in channels:
                channel.update(config_id=key, split=split, record=int(record))
            _append_channels(campaign, channels)
    candidate = dict(
        config_id=key,
        split=split,
        spec=spec,
        records=len(rows),
        failed_records=sum(not row["status"] for row in rows),
        defined=all(row["defined"] for row in rows),
        eligible=all(row["eligible"] for row in rows),
        snr_db=float(np.mean([row["snr_db"] for row in rows])),
        clean_relative_change=float(np.mean([row["relative_change"] for row in rows])),
    )
    candidate["ocular_correlations"] = {
        axis
        + "_"
        + when
        + "_"
        + kind: float(np.mean([channel[axis + "_" + when + "_" + kind] for channel in ocular]))
        for axis in ("heog", "veog")
        for when in ("before", "after")
        for kind in ("cc", "abs_cc")
    }
    state["candidates"].append(candidate)
    state["record_rows"].extend(rows)
    return candidate, arrays


def _append_channels(campaign, rows):
    path = campaign._hybrid_root / "channel_metrics.csv"
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(json_safe(rows))


def _register(campaign, spec, domain, predictions):
    result = _score(campaign, spec, [(domain, predictions)])
    if not isinstance(result, tuple):
        return result
    row, arrays = result
    row["domain"] = domain
    # These sufficient statistics support exact ranking of every disjoint pair
    # without keeping every candidate waveform in memory or on disk.
    row["regional_error_energy"] = []
    row["regional_removed_energy"] = 0.0
    for record, indices in records(campaign.caches["val"]):
        truth = np.asarray(campaign.caches["val"]["clean"][indices][:, REGIONS[domain]], float)
        output = np.asarray(arrays[f"r{record}_dirty"][:, REGIONS[domain]], float)
        row["regional_error_energy"].extend(np.sum((truth - output) ** 2, axis=(1, 2)).tolist())
        raw = np.asarray(campaign.caches["val"]["raw"][indices][:, REGIONS[domain]], float)
        row["regional_removed_energy"] += float(np.sum((raw - output) ** 2))
    leaders = campaign._hybrid["leaders"][domain]
    ranked = select_candidates(leaders + [row], len(list(records(campaign.caches["val"]))))
    if any(r["config_id"] == row["config_id"] for r in ranked):
        atomic_npz(campaign._hybrid_root / (row["config_id"] + ".npz"), arrays)
    keep = {r["config_id"] for r in ranked}
    for old in leaders:
        if old["config_id"] not in keep:
            (campaign._hybrid_root / (old["config_id"] + ".npz")).unlink(missing_ok=True)
    campaign._hybrid["leaders"][domain] = ranked
    return row


def _attenuate(campaign, base, domain, split, strength, gains=None):
    result = {}
    cache = campaign.caches[split]
    for record, item in base.items():
        indices = item["indices"]
        arrays = item["arrays"]
        gain = 1.0 if gains is None else np.asarray(gains)[None, :, None]
        result[record] = dict(
            status=item["status"],
            error=item["error"],
            **{
                branch: cache[source][indices][:, REGIONS[domain]]
                - strength * gain * arrays[branch + "_removed"]
                for branch, source in [("dirty", "raw"), ("clean", "clean")]
            },
        )
    return result


def run_preflight(campaign):
    initialize(campaign)
    if "preflight" in campaign._hybrid["done"]:
        return _summary(campaign)
    identity_result = _score(campaign, dict(family="identity"), [])
    if isinstance(identity_result, tuple):
        _save_packed(campaign, "baseline-identity-val.npz", identity_result[1], "val")
    if _available(campaign, "preflight"):
        vmd = _base(campaign, FIXED_VMD, "frontal", record_limit=1)
        vmd_status = bool(vmd) and all(item["status"] for item in vmd.values())
        asr = _base(
            campaign,
            dict(family="standard", cutoff=20, window_length=0.5, max_dims=0.66),
            "nonfrontal",
            record_limit=1,
        )
        save_json(
            campaign._hybrid_root / "preflight.json",
            dict(
                vmd_status=vmd_status,
                asr_records={
                    str(record): dict(status=item["status"], error=item["error"])
                    for record, item in asr.items()
                },
                note="ASR calibration failures remain explicit and do not pass selection",
            ),
        )
        if not vmd_status:
            raise RuntimeError(
                "VMD preflight failed; inspect original campaign checkpoint diagnostics"
            )
    campaign._hybrid["done"].append("preflight")
    _persist(campaign)
    return _summary(campaign)


def _vmd_predictions(campaign, base, domain, split, threshold, strength):
    result = {}
    cache = campaign.caches[split]
    for record, item in base.items():
        arrays, indices = item["arrays"], item["indices"]
        branches = {}
        for branch, source in [("dirty", "raw"), ("clean", "clean")]:
            corrections = []
            for modes, valid, eyes in zip(
                arrays[branch + "_modes"], arrays[branch + "_valid"], cache["eyes"][indices]
            ):
                corrections.append(mode_corrections(modes, valid, eyes, (threshold,))[threshold])
            branches[branch] = cache[source][indices][:, REGIONS[domain]] - strength * np.stack(
                corrections
            )
        result[record] = dict(status=item["status"], error=item["error"], **branches)
    return result


def run_vmd_stage(campaign, K):
    initialize(campaign)
    if K not in (2, 3, 4, 5, 6):
        raise ValueError("K outside approved grid")
    label = f"vmd-K{K}"
    if label in campaign._hybrid["done"]:
        return _summary(campaign)
    for alpha in (500, 2000, 5000):
        if not _available(campaign, label + f"-alpha{alpha}"):
            break
        recipe = dict(FIXED_VMD, K=K, alpha=alpha)
        base = _base(campaign, recipe, "frontal")
        # Cache gate corrections once per window, avoiding repeated decomposition
        # and repeated regressions across threshold/strength candidates.
        variants = {threshold: {} for threshold in THRESHOLDS}
        cache = campaign.caches["val"]
        for record, item in base.items():
            branches = {threshold: {} for threshold in THRESHOLDS}
            for branch, source in [("dirty", "raw"), ("clean", "clean")]:
                by_threshold = {threshold: [] for threshold in THRESHOLDS}
                for modes, valid, eyes in zip(
                    item["arrays"][branch + "_modes"],
                    item["arrays"][branch + "_valid"],
                    cache["eyes"][item["indices"]],
                ):
                    for threshold, removed in mode_corrections(modes, valid, eyes).items():
                        by_threshold[threshold].append(removed)
                for threshold in THRESHOLDS:
                    branches[threshold][branch] = np.stack(by_threshold[threshold])
            for threshold in THRESHOLDS:
                variants[threshold][record] = branches[threshold]
        for threshold in THRESHOLDS:
            for strength in (0.5, 1.0, 1.25):
                predictions = {}
                for record, item in base.items():
                    predictions[record] = dict(
                        status=item["status"],
                        error=item["error"],
                        **{
                            branch: cache[source][item["indices"]][:, REGIONS["frontal"]]
                            - strength * variants[threshold][record][branch]
                            for branch, source in [("dirty", "raw"), ("clean", "clean")]
                        },
                    )
                _register(
                    campaign,
                    dict(family="vmd_gate", recipe=recipe, threshold=threshold, strength=strength),
                    "frontal",
                    predictions,
                )
        _persist(campaign)
    campaign._hybrid["done"].append(label)
    _persist(campaign)
    return _summary(campaign)


def run_asr_stage(campaign, family):
    initialize(campaign)
    if family not in FAMILIES:
        raise ValueError("Unknown ASR family")
    label = "asr-" + family
    if label in campaign._hybrid["done"]:
        return _summary(campaign)
    family_rows = []
    recipes = [
        dict(family=family, cutoff=c, window_length=0.5, max_dims=0.66)
        for c in (5, 10, 15, 20, 30, 50)
    ]

    def run(recipe):
        base = _base(campaign, recipe, "nonfrontal")
        for strength in STRENGTHS:
            row = _register(
                campaign,
                dict(family="asr_strength", recipe=recipe, strength=strength),
                "nonfrontal",
                _attenuate(campaign, base, "nonfrontal", "val", strength),
            )
            family_rows.append(row)
        _persist(campaign)

    for recipe in recipes:
        if not _available(campaign, label):
            break
        run(recipe)
    # Explicit sensitivity experiment, not an automatic fit retry: the original
    # failed recipes remain recorded, and the retained-duration gate is unchanged.
    if family in ("standard", "riemannian_windowed") and any(
        row["failed_records"] for row in family_rows
    ):
        for cutoff in (10, 20, 30):
            if not _available(campaign, label + "-calibration-sensitivity"):
                break
            run(
                dict(
                    family=family,
                    cutoff=cutoff,
                    window_length=0.5,
                    max_dims=0.66,
                    ref_max_bad_channels=0.25,
                    ref_tolerance_upper=7.5,
                )
            )
    best = select_candidates(family_rows, len(list(records(campaign.caches["val"]))), 1)
    if best:
        best_recipe = best[0]["spec"]["recipe"]
        for window, maxdims in ((0.5, 0.33), (1.0, 0.33), (1.0, 0.66)):
            if not _available(campaign, label + "-refine"):
                break
            run(dict(best_recipe, window_length=window, max_dims=maxdims))
    campaign._hybrid["done"].append(label)
    _persist(campaign)
    return _summary(campaign)


def fit_correction_gains(
    raw, prediction, target, training_ids, allowed_training_ids, shrinkage=0.1
):
    """Channelwise least squares with a dimensionless prior toward gain one."""
    if not training_ids or set(training_ids) != set(allowed_training_ids):
        raise ValueError("Gain adapter requires exactly the declared train IDs")
    raw, prediction, target = (np.asarray(x, float) for x in (raw, prediction, target))
    if raw.shape != prediction.shape or raw.shape != target.shape or raw.ndim != 3:
        raise ValueError("Expected aligned window x channel x time arrays")
    if shrinkage <= 0 or not all(np.isfinite(x).all() for x in (raw, prediction, target)):
        raise ValueError("Require finite arrays and positive regularization")
    correction = raw - prediction
    energy = np.sum(correction**2, axis=(0, 2))
    prior = shrinkage * np.maximum(energy, np.finfo(float).tiny)
    numerator = np.sum(correction * (raw - target), axis=(0, 2)) + prior
    return np.clip(numerator / (energy + prior), 0.0, 2.0)


def run_historical_stage(campaign):
    initialize(campaign)
    label = "historical"
    if label in campaign._hybrid["done"]:
        return _summary(campaign)
    if not _available(campaign, label):
        return _summary(campaign)
    recipe = dict(FIXED_VMD, family="historical")
    train = _base(campaign, recipe, "frontal", "train")
    ids = [int(r) for r, _ in records(campaign.caches["train"])]
    valid = len(train) == len(ids) and all(item["status"] for item in train.values())
    gains = None
    if valid:
        raw, predicted, target = [], [], []
        for record in ids:
            item = train[record]
            raw.append(campaign.caches["train"]["raw"][item["indices"]][:, REGIONS["frontal"]])
            target.append(campaign.caches["train"]["clean"][item["indices"]][:, REGIONS["frontal"]])
            predicted.append(item["arrays"]["dirty_output"])
        gains = fit_correction_gains(
            np.concatenate(raw), np.concatenate(predicted), np.concatenate(target), ids, ids
        )
    save_json(
        campaign._hybrid_root / "historical_gain_adapter.json",
        dict(
            status=valid,
            gains=json_safe(gains),
            training_ids=ids,
            shrinkage=0.1,
            clip=[0, 2],
            objective="sum ||raw - gain*(raw - frozen_prediction) - train_target||^2 plus .1*correction_energy*(gain-1)^2",
            description="train-fitted channelwise correction-gain adapter; frozen network, no neural fine tuning",
        ),
    )
    if _available(campaign, label + "-validation"):
        val = _base(campaign, recipe, "frontal")
        for adapter in ("original", "train_gain"):
            if adapter == "train_gain" and gains is None:
                continue
            for strength in (0.5, 0.75, 1.0, 1.25):
                if adapter == "original" and strength == 1.0:
                    baseline = _score(
                        campaign,
                        dict(family="historical_baseline", recipe=recipe),
                        [("frontal", _attenuate(campaign, val, "frontal", "val", 1.0))],
                    )
                    if isinstance(baseline, tuple):
                        _save_packed(campaign, "baseline-historical-val.npz", baseline[1], "val")
                _register(
                    campaign,
                    dict(
                        family="historical_gain",
                        recipe=recipe,
                        adapter=adapter,
                        gains=None if adapter == "original" else gains.tolist(),
                        strength=strength,
                    ),
                    "frontal",
                    _attenuate(
                        campaign,
                        val,
                        "frontal",
                        "val",
                        strength,
                        None if adapter == "original" else gains,
                    ),
                )
    campaign._hybrid["done"].append(label)
    _persist(campaign)
    return _summary(campaign)


def compose_validation(campaign):
    initialize(campaign)
    path = campaign._hybrid_root / "selection.json"
    if path.exists():
        return json.loads(path.read_text())
    expected = len(list(records(campaign.caches["val"])))
    all_rows = campaign._hybrid["candidates"]
    front = select_candidates(
        [row for row in all_rows if row.get("domain") == "frontal"], expected, len(all_rows)
    )
    back = select_candidates(
        [row for row in all_rows if row.get("domain") == "nonfrontal"], expected, len(all_rows)
    )
    cache = campaign.caches["val"]
    ordered = list(records(cache))
    indices = np.concatenate([index for _, index in ordered])
    truth, raw = (np.asarray(cache[name][indices], float) for name in ("clean", "raw"))
    signal = np.sum(truth**2, axis=(1, 2))
    identity_energy = {
        domain: np.sum((truth[:, REGIONS[domain]] - raw[:, REGIONS[domain]]) ** 2, axis=(1, 2))
        for domain in ("frontal", "nonfrontal")
    }
    pair_rows, category_best = [], {}
    for frontal in [None] + front:
        for nonfrontal in [None] + back:
            energy = sum(
                np.asarray(row["regional_error_energy"]) if row else identity_energy[domain]
                for domain, row in [("frontal", frontal), ("nonfrontal", nonfrontal)]
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                windows = 10 * np.log10(signal / energy)
            offset, record_scores = 0, []
            for _, record_indices in ordered:
                record_scores.append(np.mean(windows[offset : offset + len(record_indices)]))
                offset += len(record_indices)
            score = float(np.mean(record_scores))
            pair = dict(
                frontal=frontal["config_id"] if frontal else "identity",
                nonfrontal=nonfrontal["config_id"] if nonfrontal else "identity",
                snr_db=score,
            )
            pair_rows.append(pair)
            if not np.isnan(score):
                item = (score, pair["frontal"], pair["nonfrontal"], frontal, nonfrontal)
                categories = ["best_overall"]
                actual = bool(
                    frontal
                    and nonfrontal
                    and frontal["spec"].get("strength", 0) > 0
                    and nonfrontal["spec"].get("strength", 0) > 0
                    and frontal.get("regional_removed_energy", 0) > 0
                    and nonfrontal.get("regional_removed_energy", 0) > 0
                )
                if actual:
                    categories.append("best_actual_hybrid")
                    if frontal["spec"]["family"] == "vmd_gate":
                        categories.append("best_vmd_asr")
                for category in categories:
                    old = category_best.get(category)
                    if old is None or (-item[0], item[1], item[2]) < (-old[0], old[1], old[2]):
                        category_best[category] = item
    _write_csv(campaign._hybrid_root / "pair_candidates.csv", pair_rows)
    candidates = []
    replayed = {}
    chosen = {}
    for category, item in category_best.items():
        chosen.setdefault((item[1], item[2]), dict(item=item, categories=[]))["categories"].append(
            category
        )
    for choice in chosen.values():
        expected_score, _, _, frontal, nonfrontal = choice["item"]
        spec = dict(family="hybrid", frontal=frontal, nonfrontal=nonfrontal)
        components = []
        for component in (frontal, nonfrontal):
            if component:
                key = component["config_id"]
                if key not in replayed:
                    replayed[key] = _replay_component(campaign, component, "val")
                components.append((component["domain"], replayed[key]))
        result = _score(campaign, spec, components)
        row, arrays = result if isinstance(result, tuple) else (result, None)
        if not np.isclose(row["snr_db"], expected_score, equal_nan=False):
            raise RuntimeError(
                "Saved component error energies differ from composed waveform metric"
            )
        row["categories"] = choice["categories"]
        candidates.append(row)
        if arrays is not None:
            _save_packed(campaign, row["config_id"] + "-val.npz", arrays, "val")
    ranked = select_candidates(candidates, expected, 3)
    selection = dict(
        identity=campaign.resume_identity,
        selected=ranked,
        ranking=sorted(candidates, key=lambda row: -row["snr_db"]),
        objective="whole19 pooled-within-window SNR, windows averaged within record, records averaged equally",
        test_status="development-exposed; not an untouched confirmatory holdout",
        search="exact error-energy ranking of all completed valid component pairs; staged ASR fit refinement",
        component_pairs=len(pair_rows),
        categories={
            category: next(
                (row["config_id"] for row in ranked if category in row.get("categories", [])), None
            )
            for category in ("best_overall", "best_actual_hybrid", "best_vmd_asr")
        },
    )
    save_json(path, json_safe(selection))
    campaign._hybrid["done"].append("compose_validation")
    _persist(campaign)
    return json_safe(selection)


def _replay_component(campaign, component, split):
    spec, domain = component["spec"], component["domain"]
    base = _base(campaign, spec["recipe"], domain, split)
    if spec["family"] == "vmd_gate":
        return _vmd_predictions(campaign, base, domain, split, spec["threshold"], spec["strength"])
    return _attenuate(campaign, base, domain, split, spec["strength"], spec.get("gains"))


def _save_packed(campaign, filename, arrays, split):
    cache = campaign.caches[split]
    ordered = list(records(cache))
    indices = np.concatenate([indices for _, indices in ordered])
    packed = dict(arrays)
    packed.update(
        raw=cache["raw"][indices],
        clean=cache["clean"][indices],
        eyes=cache["eyes"][indices],
        keys=cache["keys"][indices],
        prediction=np.concatenate([arrays[f"r{record}_dirty"] for record, _ in ordered]),
        clean_output=np.concatenate([arrays[f"r{record}_clean"] for record, _ in ordered]),
    )
    atomic_npz(campaign._hybrid_root / filename, packed)


def evaluate_selected(campaign):
    initialize(campaign)
    path = campaign._hybrid_root / "selection.json"
    if not path.exists():
        raise RuntimeError("Freeze validation selection before test evaluation")
    frozen = path.read_bytes()
    selection = json.loads(frozen)
    results = []
    replayed = {}
    for candidate in selection["selected"]:
        spec = candidate["spec"]
        components = []
        for component in (spec["frontal"], spec["nonfrontal"]):
            if component:
                key = component["config_id"]
                if key not in replayed:
                    replayed[key] = _replay_component(campaign, component, "test")
                components.append((component["domain"], replayed[key]))
        result = _score(campaign, spec, components, split="test")
        row, arrays = result if isinstance(result, tuple) else (result, None)
        results.append(row)
        if arrays is not None:
            _save_packed(campaign, row["config_id"] + "-test.npz", arrays, "test")
    baseline = _base(campaign, dict(FIXED_VMD, family="historical"), "frontal", "test")
    baseline_result = _score(
        campaign,
        dict(family="historical_baseline", recipe=dict(FIXED_VMD, family="historical")),
        [("frontal", _attenuate(campaign, baseline, "frontal", "test", 1.0))],
        split="test",
    )
    if isinstance(baseline_result, tuple):
        _save_packed(campaign, "baseline-historical-test.npz", baseline_result[1], "test")
    if path.read_bytes() != frozen:
        raise RuntimeError("Validation selection changed during test replay")
    save_json(campaign._hybrid_root / "test_summary.json", json_safe(results))
    _persist(campaign)
    return json_safe(results)


def export_summary(campaign):
    initialize(campaign)
    _persist(campaign)
    summary = dict(
        **_summary(campaign),
        qualification="development-exposed CPU staged search",
        budget_boundary="wall budget checked between base configurations; an in-flight configuration completes",
        selection_frozen=(campaign._hybrid_root / "selection.json").exists(),
        test_evaluated=(campaign._hybrid_root / "test_summary.json").exists(),
    )
    summary["paths"] = {
        name: str(campaign._hybrid_root / name)
        for name in (
            "candidates.csv",
            "record_metrics.csv",
            "channel_metrics.csv",
            "selection.json",
            "test_summary.json",
        )
    }
    save_json(campaign._hybrid_root / "summary.json", json_safe(summary))
    return json_safe(summary)
