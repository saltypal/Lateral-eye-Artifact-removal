"""Validation-selected VMD adaptations combined with disjoint nonfrontal ASR.

Uses the campaign's numerical/checkpoint adapters and the original metric
definitions. Pair ranking stores sufficient statistics, never pair waveforms.
The small scoped bridge below is for sequential notebook stages, not threads.
"""

from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import time

import numpy as np

from . import hybrid_search as hybrid
from .campaign_contracts import REGIONS, config_id, json_safe, records
from .campaign_metrics import evaluate_windows
from .data import save_json
from .metrics import paired, preservation

PROTOCOL = "vmd-variants-disjoint-record-macro-v1"
VARIANT_FAMILIES = ("svmd_fcm", "vme_gmetv")
OCULAR_KEYS = tuple(
    axis + "_" + when + "_" + kind
    for axis in ("heog", "veog")
    for when in ("before", "after")
    for kind in ("cc", "abs_cc")
)
PRESERVATION_KEYS = (
    "relative_change",
    "alpha_error_db",
    "beta_error_db",
    "covariance_relative_error",
    "dirty_target_covariance_relative_error",
)


def initialize(campaign):
    """Keep the gallery-compatible path, but reject a different search protocol."""
    path = Path(campaign.output) / "hybrid_search" / "state.json"
    existing = getattr(campaign, "_hybrid", None)
    if existing is None and path.exists():
        existing = json.loads(path.read_text())
    if existing is not None and existing.get("variant_protocol") != PROTOCOL:
        raise ValueError("Use a fresh output directory for the VMD variant search")
    result = hybrid.initialize(campaign)
    campaign._hybrid["variant_protocol"] = PROTOCOL
    campaign._hybrid["budget_seconds"] = 7200
    hybrid._persist(campaign)
    return result


def _score(campaign, spec, components, split="val", retain=True):
    """Retain record/channel evidence for every component, including failures."""
    key = config_id(spec)
    previous = next(
        (
            row
            for row in campaign._hybrid["candidates"]
            if row["config_id"] == key and row["split"] == split
        ),
        None,
    )
    if previous is not None:
        return previous
    rows, arrays, channel_rows = [], {}, []
    regional = {domain: [] for domain in ("frontal", "nonfrontal")}
    clean_error_energy = {domain: [] for domain in regional}
    for record, indices in records(campaign.caches[split]):
        cache = campaign.caches[split]
        raw, target, eyes = (cache[name][indices] for name in ("raw", "clean", "eyes"))
        pieces, errors, status = [], [], True
        for domain, outputs in components:
            item = outputs.get(int(record))
            if item is None:
                status = False
                errors.append("missing " + domain)
                continue
            status = status and item["status"]
            if item.get("error"):
                errors.append(str(item["error"]))
            pieces.append((domain, (item["dirty"], item["clean"])))
        dirty, clean = hybrid.compose_outputs(raw, target, pieces)
        baseline, _ = campaign.baseline(record, target, eyes, REGIONS["whole"])
        baseline_cc = float(
            np.mean([np.mean(paired(p, t)["pearson_cc"]) for p, t in zip(baseline, target)])
        )
        metric, _, channels = evaluate_windows(
            dirty, clean, target, baseline_cc, status, eyes=eyes, raw=raw
        )
        record_row = dict(
            config_id=key,
            split=split,
            record=int(record),
            error="; ".join(errors) or None,
            **metric,
        )
        for name in OCULAR_KEYS:
            record_row[name] = float(np.mean([entry[name] for entry in channels]))
        rows.append(record_row)
        for domain in regional:
            region_channels = [entry for entry in channels if entry["channel"] in REGIONS[domain]]
            regional[domain].append(
                dict(
                    record=int(record),
                    **{
                        name: float(np.mean([entry[name] for entry in region_channels]))
                        for name in OCULAR_KEYS
                    },
                )
            )
            clean_error_energy[domain].extend(
                np.sum(
                    (
                        np.asarray(clean[:, REGIONS[domain]], float)
                        - np.asarray(target[:, REGIONS[domain]], float)
                    )
                    ** 2,
                    axis=(1, 2),
                ).tolist()
            )
        # Channel preservation is explicitly the univariate measure. Full
        # covariance preservation remains in the record metric above.
        for window in range(len(target)):
            univariate = [
                preservation(
                    clean[window, channel : channel + 1], target[window, channel : channel + 1]
                )
                for channel in range(19)
            ]
            for entry in (item for item in channels if item["window"] == window):
                entry.update(
                    {"clean_" + name: value for name, value in univariate[entry["channel"]].items()}
                )
                entry.update(
                    config_id=key,
                    split=split,
                    record=int(record),
                    status=bool(status),
                    error=record_row["error"],
                )
        channel_rows.extend(channels)
        if retain:
            arrays[f"r{record}_dirty"], arrays[f"r{record}_clean"] = dirty, clean
    if not rows:
        raise ValueError("Cannot score an empty split")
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
        ocular_correlations={
            name: float(np.mean([row[name] for row in rows])) for name in OCULAR_KEYS
        },
        preservation={
            name: float(np.mean([row[name] for row in rows])) for name in PRESERVATION_KEYS
        },
        regional_ocular=regional,
        regional_clean_error_energy=clean_error_energy,
    )
    campaign._hybrid["candidates"].append(candidate)
    campaign._hybrid["record_rows"].extend(rows)
    hybrid._append_channels(campaign, channel_rows)
    return candidate, arrays


@contextmanager
def _bridge(campaign):
    """Reuse staged search while supplying complete component score evidence."""
    initialize(campaign)
    original = hybrid._score
    hybrid._score = _score
    try:
        yield
    finally:
        hybrid._score = original


def run_preflight(campaign):
    with _bridge(campaign):
        return hybrid.run_preflight(campaign)


def run_vmd_stage(campaign, K):
    with _bridge(campaign):
        return hybrid.run_vmd_stage(campaign, K)


def run_asr_stage(campaign, family):
    with _bridge(campaign):
        return hybrid.run_asr_stage(campaign, family)


def run_historical_stage(campaign):
    with _bridge(campaign):
        return hybrid.run_historical_stage(campaign)


def variant_recipes(family):
    """Nine explicit bases per adaptation; strength reuses each base output."""
    if family == "svmd_fcm":
        settings = [
            dict(
                max_alpha=alpha,
                membership_threshold=gate,
                max_modes=16,
                frequency_cutoff=8.0,
                tol=1e-6,
                max_iter=300,
            )
            for alpha, gate in itertools.product((500, 1000, 2000), (0.7, 0.8, 0.9))
        ]
    elif family == "vme_gmetv":
        settings = [
            dict(
                alpha=alpha,
                **{"lambda": regularization},
                gamma=0.8,
                omega_init=0.0,
                tol=1e-7,
                max_iter=300,
            )
            for alpha, regularization in itertools.product((5000, 20000, 50000), (0.1, 0.5, 1.0))
        ]
    else:
        raise ValueError("Unknown VMD adaptation family: " + str(family))
    return [
        dict(family=family, settings=setting, strict_solver_status=True) for setting in settings
    ]


def run_variant_stage(campaign, family):
    recipes = variant_recipes(family)
    with _bridge(campaign):
        label = "variant-" + family
        if label in campaign._hybrid["done"]:
            return _variant_summary(campaign)
        if not hybrid._available(campaign, label):
            return _variant_summary(campaign)
        run_variant_preflight(campaign, family)
        completed = True
        for recipe in recipes:
            if not hybrid._available(campaign, label):
                completed = False
                break
            base = hybrid._base(campaign, recipe, "frontal")
            for strength in (0.25, 0.5, 0.75, 1.0):
                spec = dict(
                    family="variant_strength",
                    recipe=recipe,
                    strength=strength,
                    residual_policy="retain original minus estimated artifact",
                )
                hybrid._register(
                    campaign,
                    spec,
                    "frontal",
                    hybrid._attenuate(campaign, base, "frontal", "val", strength),
                )
            hybrid._persist(campaign)
        if completed:
            campaign._hybrid["done"].append(label)
        hybrid._persist(campaign)
        return _variant_summary(campaign)


def _variant_summary(campaign):
    return dict(
        hybrid._summary(campaign), variant_preflights=campaign._hybrid.get("variant_preflights", {})
    )


def run_variant_preflight(campaign, family):
    """Measure one validation input; this is not a full-grid runtime promise."""
    recipe = variant_recipes(family)[0]
    initialize(campaign)
    path = campaign._hybrid_root / ("preflight-" + family + ".json")
    if path.exists():
        summary = json.loads(path.read_text())
        if not summary.get("status"):
            raise RuntimeError("Previously failed variant preflight: " + str(path))
        return summary
    from . import paper_methods

    method = getattr(paper_methods, family)
    cache = campaign.caches["val"]
    if len(cache["raw"]) == 0:
        raise ValueError("Variant preflight requires a validation window")
    wave = np.asarray(cache["raw"][0, REGIONS["frontal"][0]], float)
    start = time.perf_counter()
    try:
        prediction, detail = method(wave, fs=200, config=recipe["settings"])
        prediction = np.asarray(prediction)
        modes, residual = np.asarray(detail["modes"]), np.asarray(detail["residual"])
        shape_valid = prediction.shape == wave.shape and residual.shape == wave.shape
        shape_valid = shape_valid and modes.ndim == 2 and modes.shape[-1] == len(wave)
        finite = all(np.isfinite(value).all() for value in (prediction, modes, residual))
        reconstruction_error = (
            float(np.max(np.abs(modes.sum(axis=0) + residual - wave))) if shape_valid else None
        )
        tolerance = 1e-5 * max(float(np.max(np.abs(wave))), 1.0)
        status = bool(shape_valid and finite and reconstruction_error <= tolerance)
        elapsed = time.perf_counter() - start
        summary = dict(
            family=family,
            recipe=recipe,
            record=int(cache["keys"][0, 0]),
            window=0,
            channel=REGIONS["frontal"][0],
            seconds=elapsed,
            shape_valid=bool(shape_valid),
            finite=bool(finite),
            status=status,
            reconstruction_max_error=reconstruction_error,
            reconstruction_tolerance=tolerance,
            flags={
                name: detail[name]
                for name in (
                    "mode_cap_reached",
                    "fcm_converged",
                    "vme_iteration_cap_reached",
                    "converged",
                    "inner_convergence_exposed_by_library",
                )
                if name in detail
            },
            naive_full_grid_seconds=elapsed
            * len(cache["raw"])
            * 7
            * 2
            * len(variant_recipes(family)),
            timing_qualification="one dirty validation wave/channel and first recipe; other signals/settings vary; SVMD decomposition caching may reduce repeated work; not a runtime guarantee",
        )
    except Exception as exc:
        summary = dict(
            family=family,
            recipe=recipe,
            status=False,
            seconds=time.perf_counter() - start,
            error=f"{type(exc).__name__}: {exc}",
        )
        save_json(path, json_safe(summary))
        raise
    save_json(path, json_safe(summary))
    campaign._hybrid.setdefault("variant_preflights", {})[family] = summary
    hybrid._persist(campaign)
    if not status:
        raise RuntimeError(
            "Variant preflight shape/finite/reconstruction contract failed: " + str(path)
        )
    return json_safe(summary)


def combine_ocular(frontal, nonfrontal):
    """Record-macro means of disjoint 7+12 channel signed/absolute CCs."""
    if [row["record"] for row in frontal] != [row["record"] for row in nonfrontal]:
        raise ValueError("Regional ocular record order differs")
    return {
        name: float(
            np.mean(
                [
                    (7 * front[name] + 12 * back[name]) / 19
                    for front, back in zip(frontal, nonfrontal)
                ]
            )
        )
        for name in OCULAR_KEYS
    }


def _identity_statistics(campaign):
    cache = campaign.caches["val"]
    energy, ocular = {}, {domain: [] for domain in ("frontal", "nonfrontal")}
    from .metrics import correlations

    ordered = list(records(cache))
    indices = np.concatenate([index for _, index in ordered])
    truth, raw = (np.asarray(cache[name][indices], float) for name in ("clean", "raw"))
    for domain in ocular:
        energy[domain] = np.sum(
            (truth[:, REGIONS[domain]] - raw[:, REGIONS[domain]]) ** 2, axis=(1, 2)
        )
        for record, index in ordered:
            association = np.stack(
                [
                    correlations(wave[REGIONS[domain]], eyes)
                    for wave, eyes in zip(cache["raw"][index], cache["eyes"][index])
                ]
            )
            ocular[domain].append(
                dict(
                    record=int(record),
                    **{
                        axis
                        + "_"
                        + when
                        + "_"
                        + kind: float(
                            np.mean(
                                np.abs(association[:, :, number])
                                if kind == "abs_cc"
                                else association[:, :, number]
                            )
                        )
                        for number, axis in enumerate(("heog", "veog"))
                        for when in ("before", "after")
                        for kind in ("cc", "abs_cc")
                    },
                )
            )
    return ordered, truth, energy, ocular


def compose_validation(campaign):
    """Rank every valid pair from energies; replay only category finalists."""
    with _bridge(campaign):
        path = campaign._hybrid_root / "selection.json"
        if path.exists():
            return json.loads(path.read_text())
        ordered, truth, identity_energy, identity_ocular = _identity_statistics(campaign)
        all_rows = campaign._hybrid["candidates"]
        regional_rows = {
            domain: hybrid.select_candidates(
                [row for row in all_rows if row.get("domain") == domain and row["split"] == "val"],
                len(ordered),
                len(all_rows),
            )
            for domain in ("frontal", "nonfrontal")
        }
        signal = np.sum(truth**2, axis=(1, 2))
        boundaries = np.cumsum([0] + [len(indices) for _, indices in ordered])
        macro = lambda values: float(
            np.mean(
                [
                    np.mean(values[start:stop])
                    for start, stop in zip(boundaries[:-1], boundaries[1:])
                ]
            )
        )
        pair_rows, best = [], {}
        for front, back in itertools.product(
            [None] + regional_rows["frontal"], [None] + regional_rows["nonfrontal"]
        ):
            components = [("frontal", front), ("nonfrontal", back)]
            energy = sum(
                np.asarray(row["regional_error_energy"]) if row else identity_energy[domain]
                for domain, row in components
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                score = macro(10 * np.log10(signal / energy))
            clean_energy = sum(
                (
                    np.asarray(row["regional_clean_error_energy"][domain])
                    if row
                    else np.zeros_like(signal)
                )
                for domain, row in components
            )
            correlations = combine_ocular(
                *[
                    row["regional_ocular"][domain] if row else identity_ocular[domain]
                    for domain, row in components
                ]
            )
            pair = dict(
                frontal=front["config_id"] if front else "identity",
                nonfrontal=back["config_id"] if back else "identity",
                snr_db=score,
                clean_relative_change=macro(
                    np.sqrt(clean_energy / np.maximum(signal, np.finfo(float).tiny))
                ),
                alpha_error_db=None,
                beta_error_db=None,
                covariance_relative_error=None,
                dirty_target_covariance_relative_error=None,
                preservation_availability="relative_change exact; band/covariance metrics require shortlist waveform replay",
                **correlations,
            )
            pair_rows.append(pair)
            if np.isnan(score):
                continue
            categories = ["best_overall"]
            actual = all(
                row
                and row["spec"].get("strength", 0) > 0
                and row.get("regional_removed_energy", 0) > 0
                for _, row in components
            )
            if actual:
                categories.append("best_actual_hybrid")
                family = front["spec"].get("recipe", {}).get("family")
                if family in ("autovmd", "svmd_fcm", "vme_gmetv"):
                    categories.append("best_" + family + "_asr")
            for category in categories:
                ranking_key = (-score, pair["frontal"], pair["nonfrontal"])
                if category not in best or ranking_key < best[category][0]:
                    best[category] = (ranking_key, front, back)
        hybrid._write_csv(campaign._hybrid_root / "pair_candidates.csv", pair_rows)
        choices = {}
        for category, (key, front, back) in best.items():
            choices.setdefault(
                (key[1], key[2]), dict(score=-key[0], front=front, back=back, categories=[])
            )["categories"].append(category)
        finalists, replayed = [], {}
        for choice in choices.values():
            components = []
            for row in (choice["front"], choice["back"]):
                if row:
                    key = row["config_id"]
                    if key not in replayed:
                        replayed[key] = hybrid._replay_component(campaign, row, "val")
                    components.append((row["domain"], replayed[key]))
            spec = dict(family="hybrid", frontal=choice["front"], nonfrontal=choice["back"])
            result = _score(campaign, spec, components)
            row, arrays = result if isinstance(result, tuple) else (result, None)
            if not np.isclose(row["snr_db"], choice["score"]):
                raise RuntimeError("Pair energy score differs from replayed waveform score")
            row["categories"] = choice["categories"]
            finalists.append(row)
            if arrays is not None:
                hybrid._save_packed(campaign, row["config_id"] + "-val.npz", arrays, "val")
        # At most five category winners; deduplicate pairs before test exposure.
        ranked = hybrid.select_candidates(finalists, len(ordered), len(finalists))
        selection = dict(
            identity=campaign.resume_identity,
            variant_protocol=PROTOCOL,
            selected=ranked,
            ranking=ranked,
            component_pairs=len(pair_rows),
            objective="whole19 pooled-within-window SNR; equal record means",
            selection_policy="rank valid completed pairs by SNR; preservation eligibility is reported separately, not imposed as a selection constraint",
            test_status="development-exposed; not an untouched confirmatory holdout",
            search="all completed valid disjoint component pairs; validation-frozen category winners",
            categories={
                category: next(
                    (row["config_id"] for row in ranked if category in row["categories"]), None
                )
                for category in best
            },
        )
        save_json(path, json_safe(selection))
        campaign._hybrid["done"].append("compose_validation")
        hybrid._persist(campaign)
        return json_safe(selection)


def evaluate_selected(campaign):
    with _bridge(campaign):
        return hybrid.evaluate_selected(campaign)


def export_summary(campaign):
    initialize(campaign)
    summary = hybrid.export_summary(campaign)
    summary.update(
        variant_protocol=PROTOCOL,
        variant_families=list(VARIANT_FAMILIES),
        variant_base_grid_per_family=9,
        variant_strengths=[0.25, 0.5, 0.75, 1.0],
        method_qualification="declared SVMD-FCM and VME-GMETV adaptations, not exact ocular-paper reproductions",
        correlation_aggregation="equal records; within record equal windows and all19 channels",
        covariance_pair_metrics="unavailable for exhaustive pairs; exact for replayed finalists",
        channel_preservation="univariate clean-counterfactual preservation; full covariance in record table",
    )
    summary["variant_preflights"] = campaign._hybrid.get("variant_preflights", {})
    summary["paths"]["pair_candidates.csv"] = str(campaign._hybrid_root / "pair_candidates.csv")
    save_json(campaign._hybrid_root / "summary.json", json_safe(summary))
    return summary
