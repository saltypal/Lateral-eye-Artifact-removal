"""Frozen frontal-teacher and pure nonfrontal-ASR validation campaign.

Real EEG execution is Kaggle-only. All selection precedes loading test waveform
arrays; clean signals enter only evaluation and explicitly named counterfactuals.
"""

import copy
import csv
import importlib.metadata
import itertools
import json
from pathlib import Path
import time

import numpy as np

from .campaign_contracts import REGIONS, atomic_npz, event, identity, json_safe, records
from .data import save_json, sha256
from .teacher_validation_metrics import compose_disjoint, evaluate, preservation_noninferior
from .vmd import rolling_decompose

ARMS = (
    "identity",
    "direct_eog_regression",
    "historical_original",
    "selected_mode_unit",
    "selected_mode_historical",
)


class CalibrationInadequate(RuntimeError):
    """A valid recipe lacked sufficient native-selected reference support."""


def asr_grid():
    return [
        dict(
            family=family,
            cutoff=cutoff,
            max_dims=max_dims,
            window_length=0.5,
            strength=1.0,
            calibration="automatic",
        )
        for family, cutoff, max_dims in itertools.product(
            ("standard", "dbscan", "gev"), (10, 15, 20, 30, 50, 100), (0.1, 0.33, 0.66)
        )
    ]


def enabled_arms(threshold_selection):
    threshold = threshold_selection.get("final_development_threshold")
    qualified = threshold_selection.get(
        "qualified", threshold_selection.get("status") == "qualified_development"
    )
    if threshold is None or not qualified:
        return ARMS[:3], None
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Qualified OSF threshold must be dimensionless in [0,1]")
    return ARMS, float(threshold)


def fit_asr(prefix, recipe, fs=200):
    """Native reference selection on dirty EEG only; this API accepts no EOG."""
    from mne_denoise.asr import ASR, JugglerASR

    if importlib.metadata.version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited mne-denoise==0.0.3")
    prefix = np.asarray(prefix, float)
    if prefix.shape != (12, 2000) or not np.isfinite(prefix).all():
        raise ValueError("ASR calibration requires the finite 12-channel 10-second dirty prefix")
    common = dict(
        sfreq=fs,
        cutoff=float(recipe["cutoff"]),
        window_length=float(recipe["window_length"]),
        max_dims=float(recipe["max_dims"]),
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    if recipe["family"] == "standard":
        model = ASR(**common, method="standard", calibration="auto")
    elif recipe["family"] in ("dbscan", "gev"):
        model = JugglerASR(**common, strategy=recipe["family"], selection_filter_kind="asr")
    else:
        raise ValueError("Undeclared ASR backend")
    started = time.monotonic()
    model.fit(prefix)
    information = model.calibration_info_
    mask = information.get("reference_sample_mask", information.get("clean_sample_mask"))
    if (
        mask is None
        or np.shape(mask) != (prefix.shape[-1],)
        or not np.isin(mask, [False, True]).all()
    ):
        raise RuntimeError("Native ASR did not expose its retained sample mask")
    mask = np.asarray(mask, bool)
    retained = prefix[:, mask]
    input_rank = int(np.linalg.matrix_rank(prefix - prefix.mean(axis=-1, keepdims=True)))
    retained_rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(axis=-1, keepdims=True)))
        if retained.size
        else 0
    )
    if mask.sum() < 2 * fs or input_rank == 0 or retained_rank < input_rank:
        raise CalibrationInadequate(
            f"Inadequate ASR reference: {mask.sum()/fs:.3f}s, rank {retained_rank}/{input_rank}"
        )
    diagnostics = dict(
        parameters=model.get_params(deep=False),
        retained_samples=int(mask.sum()),
        retained_seconds=float(mask.sum() / fs),
        input_rank=input_rank,
        retained_rank=retained_rank,
        retained_covariance_condition=float(np.linalg.cond(np.cov(retained))),
        mixing_rank=int(np.linalg.matrix_rank(model.M_)),
        fit_seconds=time.monotonic() - started,
        prefix_seconds=10.0,
        calibration_info=information,
        reference_selection="native auto" if recipe["family"] == "standard" else "native Juggler",
        eog_used=False,
        clean_used=False,
        manual_fallback=False,
    )
    return model, diagnostics


def transform_asr(model, values):
    """Clone the same fitted state for each continuous dirty/clean replay."""
    output, detail = copy.deepcopy(model).transform(
        np.asarray(values, float), return_diagnostics=True
    )
    if np.shape(output) != np.shape(values) or not np.isfinite(output).all():
        raise RuntimeError("ASR transform violated shape, alignment or finite-output contract")
    return np.asarray(output, float), detail


def _continuous(values):
    return values.transpose(1, 0, 2).reshape(values.shape[1], -1)


def _windows(values, count):
    if values.shape[-1] != count * 1024:
        raise ValueError("Continuous scoring length changed")
    return values.reshape(len(values), count, 1024).transpose(1, 0, 2)


def _csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=sorted(set().union(*(row.keys() for row in rows)))
        )
        writer.writeheader()
        writer.writerows(json_safe(rows))


def _decompose(values, max_iterations=2000):
    modes = np.zeros((len(values), 3, 1024), dtype=np.float32)
    valid = np.zeros(len(values), dtype=bool)
    residual = np.asarray(values).copy()
    diagnostics = []
    for channel, vector in enumerate(values):
        try:
            vectors, remainder, detail = rolling_decompose(
                vector, 3, 2000, fs=200, tolerance=1e-6, max_iterations=max_iterations
            )
            if (
                vectors.shape != (3, 1024)
                or not np.isfinite(vectors).all()
                or not np.isfinite(remainder).all()
            ):
                raise ValueError("Invalid decomposition output")
            modes[channel], residual[channel] = vectors, remainder
            valid[channel] = not detail["hit_iteration_limit"]
        except Exception as error:
            detail = {"error": repr(error), "fallback": "channel pass-through"}
        diagnostics.append({"channel": channel, "valid": bool(valid[channel]), **detail})
    return modes, residual, valid, diagnostics


class TeacherValidation:
    def __init__(self, input_root, output, spec, checkpoint, threshold_selection):
        if not Path("/kaggle/input").exists():
            raise RuntimeError("Real EEG numerical work is Kaggle only")
        self.output, self.spec = Path(output), spec
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.budget = float(spec.get("budget_seconds", 7200))
        if not np.isfinite(self.budget) or self.budget <= 0:
            raise ValueError("budget_seconds must be positive and finite")
        self.arms, self.threshold = enabled_arms(threshold_selection)
        parents = []
        for path in Path(input_root).rglob("artifact_manifest.json"):
            manifest = json.loads(path.read_text())
            if manifest.get("run_id") == spec["parent_run_id"]:
                parents.append((path.parent, manifest))
        if len(parents) != 1:
            raise ValueError("Require one exact pinned parent artifact manifest")
        self.parent, manifest = parents[0]
        if (
            spec["parent_run_id"] != "variant-hybrid-20261018-001"
            or not manifest.get("complete")
            or manifest.get("source_bundle_sha256") != spec["parent_source_bundle_sha256"]
        ):
            raise ValueError("Parent identity or completion differs")
        entries = {row["path"]: row for row in manifest["files"]}
        if not {"inputs.npz", "prefix_inputs.npz"}.issubset(spec["input_hashes"]):
            raise ValueError("Both scoring and dirty-prefix hashes are mandatory")
        for name, expected in spec["input_hashes"].items():
            target = (self.parent / name).resolve()
            if not target.is_relative_to(self.parent.resolve()):
                raise ValueError("Pinned input path escapes parent")
            if (
                sha256(target) != expected
                or entries[name]["sha256"] != expected
                or target.stat().st_size != entries[name]["bytes"]
            ):
                raise ValueError("Pinned input differs: " + name)
        self.keys, record_sets = {}, {}
        # Keys establish disjointness before test scoring waveforms are read.
        with np.load(self.parent / "inputs.npz", allow_pickle=False) as archive:
            for split, count in (("train", 37), ("val", 8), ("test", 8)):
                keys = archive[split + "_keys"].copy()
                if keys.shape != (count * 3, 2) or not np.array_equal(keys, keys.astype(int)):
                    raise ValueError("Split key axes or integer identities differ")
                self.keys[split] = keys.astype(int)
                record_sets[split] = set(keys[:, 0].astype(int))
                if len(record_sets[split]) != count:
                    raise ValueError("Split record count differs")
                for record in record_sets[split]:
                    if sorted(keys[keys[:, 0] == record, 1].tolist()) != [2000, 3024, 4048]:
                        raise ValueError("Pinned three-window starts differ")
        if any(record_sets[a] & record_sets[b] for a, b in itertools.combinations(record_sets, 2)):
            raise ValueError("Record split overlap")
        with np.load(self.parent / "prefix_inputs.npz", allow_pickle=False) as archive:
            self.prefixes = {
                record: archive[str(record) + "_raw"].copy()
                for group in record_sets.values()
                for record in group
            }
        if any(
            values.shape != (19, 2000) or not np.isfinite(values).all()
            for values in self.prefixes.values()
        ):
            raise ValueError("Dirty-prefix montage/length/finite contract differs")
        from .selected_mode_teacher import load_frozen

        self.teacher = load_frozen(checkpoint, spec["historical_checkpoint_sha256"])
        self.caches, self.fronts, self.backs, self.summaries = {}, {}, {}, []
        self.scored_keys = set()
        self.failure_rows = []
        self.selection = None
        self.source_hash = sha256(Path(__file__))
        save_json(
            self.output / "configuration.json",
            json_safe(
                dict(
                    spec=spec,
                    threshold_selection=threshold_selection,
                    enabled_arms=self.arms,
                    selected_mode_arms_disabled=self.threshold is None,
                    guessed_threshold_used=False,
                    checkpoint_sha256=self.teacher.checkpoint_sha256,
                    source_sha256=self.source_hash,
                    vmd_source_sha256=sha256(Path(__file__).with_name("vmd.py")),
                    asr_version=importlib.metadata.version("mne-denoise"),
                    regions=REGIONS,
                    train_records=sorted(record_sets["train"]),
                    validation_records=sorted(record_sets["val"]),
                    test_records=sorted(record_sets["test"]),
                    row_map="paper-list assumption; anatomical binding unverified",
                    split_scope="development-exposed recording split; participant identities unknown",
                    numerical_backend="CPU",
                    neural_training=False,
                    prefix_clean_fit=False,
                )
            ),
        )

    def check_budget(self):
        if time.monotonic() - self.started >= self.budget:
            raise TimeoutError("Cooperative campaign budget reached")

    def cache(self, split):
        if split == "test" and self.selection is None:
            raise RuntimeError("Freeze validation selection before loading test waveforms")
        if split not in self.caches:
            with np.load(self.parent / "inputs.npz", allow_pickle=False) as archive:
                cache = {
                    name: archive[split + "_" + name].copy() for name in ("raw", "clean", "eyes")
                }
            cache["keys"] = self.keys[split]
            count = len(cache["keys"])
            if (
                cache["raw"].shape != (count, 19, 1024)
                or cache["clean"].shape != cache["raw"].shape
                or cache["eyes"].shape != (count, 2, 1024)
                or not all(np.isfinite(cache[key]).all() for key in ("raw", "clean", "eyes"))
            ):
                raise ValueError("Scoring waveform shape or finite contract differs")
            self.caches[split] = cache
        return self.caches[split]

    def frontend_window(self, values, eyes):
        modes, residual, valid, diagnostics = _decompose(
            values, self.spec.get("vmd_max_iterations", 2000)
        )
        predictions, detail = self.teacher.predict(
            values, modes, eyes, valid, self.threshold if self.threshold is not None else 1.0
        )
        return (
            {name: predictions[name] for name in self.arms},
            detail,
            dict(modes=modes, residual=residual, valid=valid, solver=diagnostics),
        )

    def preflight(self):
        cache = self.cache("train")
        record, indices = next(records(cache))
        first = indices[0]
        self.check_budget()
        outputs, detail, decomposition = self.frontend_window(
            cache["raw"][first, REGIONS["frontal"]], cache["eyes"][first]
        )
        if not decomposition["valid"].all():
            event(
                self.output,
                event="preflight_vmd_failure",
                record=int(record),
                failures=int((~decomposition["valid"]).sum()),
            )
        try:
            model, calibration = fit_asr(
                self.prefixes[int(record)][REGIONS["nonfrontal"]], asr_grid()[0]
            )
            _, reconstruction = transform_asr(
                model, _continuous(cache["raw"][indices][:, REGIONS["nonfrontal"]])
            )
        except CalibrationInadequate as error:
            calibration, reconstruction = (
                dict(status="inadequate_reference", error=str(error)),
                None,
            )
            event(
                self.output,
                event="train_preflight_calibration_inadequate",
                record=int(record),
                error=str(error),
            )
        save_json(
            self.output / "preflight.json",
            json_safe(
                dict(
                    record=int(record),
                    shapes={name: list(array.shape) for name, array in outputs.items()},
                    frontend=detail,
                    solver=decomposition["solver"],
                    asr=calibration,
                    reconstruction=reconstruction,
                )
            ),
        )
        event(self.output, event="train_record_preflight_complete", record=int(record))

    def front(self, split):
        if split in self.fronts:
            return self.fronts[split]
        cache = self.cache(split)
        shape = (len(cache["raw"]), 7, 1024)
        arms = {
            name: dict(
                dirty=np.zeros(shape),
                clean=np.zeros(shape),
                failed=set(),
                dirty_gates=[],
                clean_gates=[],
            )
            for name in self.arms
        }
        for record, indices in records(cache):
            started = time.monotonic()
            self.check_budget()
            for index in indices:
                for branch, source in (("dirty", "raw"), ("clean", "clean")):
                    self.check_budget()
                    values, eyes = cache[source][index, REGIONS["frontal"]], cache["eyes"][index]
                    try:
                        predictions, detail, decomposition = self.frontend_window(values, eyes)
                        valid = bool(decomposition["valid"].all())
                    except Exception as error:
                        predictions = {name: values.copy() for name in self.arms}
                        detail = dict(error=repr(error), q=False)
                        decomposition = dict(
                            modes=np.zeros((7, 3, 1024)),
                            residual=values.copy(),
                            valid=np.zeros(7, bool),
                            solver=[],
                        )
                        valid = False
                    atomic_npz(
                        self.output
                        / "modes"
                        / split
                        / f"record-{int(record):02d}-start-{cache['keys'][index,1]}-{branch}.npz",
                        dict(
                            raw=values,
                            eyes=eyes,
                            modes=decomposition["modes"],
                            residual=decomposition["residual"],
                            valid=decomposition["valid"],
                            source_rows=np.array(REGIONS["frontal"]),
                            source_sha256=np.array(self.source_hash),
                            input_sha256=np.array(self.spec["input_hashes"]["inputs.npz"]),
                            diagnostics_json=np.array(
                                json.dumps(
                                    json_safe(dict(solver=decomposition["solver"], frontend=detail))
                                )
                            ),
                        ),
                    )
                    for name in self.arms:
                        arms[name][branch][index] = predictions[name]
                        arms[name][branch + "_gates"].append(
                            (
                                int(index),
                                (
                                    bool(detail.get("q", False))
                                    if name not in ("identity", "direct_eog_regression")
                                    else bool(np.any(predictions[name] != values))
                                ),
                            )
                        )
                        if (
                            not valid and name not in ("identity", "direct_eog_regression")
                        ) or "error" in detail:
                            if name != "identity":
                                arms[name]["failed"].add(int(record))
                    if not valid:
                        self.failure_rows.append(
                            dict(
                                split=split,
                                component="frontal_vmd",
                                record=int(record),
                                start=int(cache["keys"][index, 1]),
                                branch=branch,
                            )
                        )
            event(
                self.output,
                event="frontal_record_complete",
                split=split,
                record=int(record),
                runtime_seconds=time.monotonic() - started,
            )
        for component in arms.values():
            for branch in ("dirty", "clean"):
                component[branch + "_gates"] = [
                    value for _, value in sorted(component[branch + "_gates"])
                ]
        self.fronts[split] = arms
        return arms

    def back(self, split, recipe):
        key = identity(recipe)
        if (split, key) in self.backs:
            return self.backs[split, key]
        cache = self.cache(split)
        result = dict(
            dirty=cache["raw"][:, REGIONS["nonfrontal"]].copy(),
            clean=cache["clean"][:, REGIONS["nonfrontal"]].copy(),
            failed=set(),
            diagnostics=[],
        )
        if recipe["family"] != "identity":
            for record, indices in records(cache):
                self.check_budget()
                began = time.monotonic()
                try:
                    model, detail = fit_asr(
                        self.prefixes[int(record)][REGIONS["nonfrontal"]], recipe
                    )
                    dirty, dirty_detail = transform_asr(
                        model, _continuous(result["dirty"][indices])
                    )
                    clean, clean_detail = transform_asr(
                        model, _continuous(result["clean"][indices])
                    )
                    # Assign only after both branches succeed: a failed recipe is exact bypass.
                    result["dirty"][indices], result["clean"][indices] = _windows(
                        dirty, 3
                    ), _windows(clean, 3)
                    detail.update(dirty_transform=dirty_detail, clean_transform=clean_detail)
                except Exception as error:
                    result["failed"].add(int(record))
                    detail = dict(error=repr(error), fallback="identity", manual_fallback=False)
                    self.failure_rows.append(
                        dict(
                            split=split,
                            component="nonfrontal_asr",
                            recipe=key,
                            record=int(record),
                            error=repr(error),
                        )
                    )
                result["diagnostics"].append(dict(record=int(record), **detail))
                event(
                    self.output,
                    event="asr_record_complete",
                    split=split,
                    recipe=recipe,
                    record=int(record),
                    failed=int(record) in result["failed"],
                    runtime_seconds=time.monotonic() - began,
                )
        self.backs[split, key] = result
        return result

    def score(self, split, label, domain, component, recipe=None):
        score_key = (split, label, domain)
        if score_key in self.scored_keys or any(
            key[:2] == score_key[:2] for key in self.scored_keys
        ):
            raise ValueError("Duplicate saved waveform label: " + repr(score_key))
        self.scored_keys.add(score_key)
        cache = self.cache(split)
        channels = REGIONS[domain]
        directory = self.output / "waveforms" / split / label
        arrays = dict(
            prediction=component["dirty"],
            counterfactual=component["clean"],
            target=cache["clean"][:, channels],
            raw=cache["raw"][:, channels],
            eyes=cache["eyes"],
            keys=cache["keys"],
            source_rows=np.array(channels),
            source_sha256=np.array(self.source_hash),
        )
        atomic_npz(directory / "predictions.npz", arrays)
        # Metrics are explicitly recomputed from persisted waveforms.
        with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
            summary, record_rows, window_rows, channel_rows = evaluate(
                *[
                    archive[key]
                    for key in ("prediction", "counterfactual", "target", "raw", "eyes", "keys")
                ],
                failed_records=len(component["failed"]),
                dirty_gates=component.get("dirty_gates"),
                clean_gates=component.get("clean_gates"),
            )
        summary.update(split=split, arm=label, domain=domain, recipe=recipe)
        for name, rows in (
            ("per_record", record_rows),
            ("per_window", window_rows),
            ("per_channel", channel_rows),
        ):
            _csv(directory / (name + ".csv"), rows)
        save_json(directory / "summary.json", json_safe(summary))
        if "diagnostics" in component:
            save_json(directory / "asr_diagnostics.json", json_safe(component["diagnostics"]))
        self.summaries.append(summary)
        _csv(
            self.output / "candidate_metrics.csv",
            [{**row, "recipe": json.dumps(row["recipe"])} for row in self.summaries],
        )
        return summary

    def perturbation_audit(self):
        cache, arms = self.cache("val"), self.front("val")
        rows = []
        for index in range(min(2, len(cache["raw"]))):
            values, eyes = cache["raw"][index, REGIONS["frontal"]], cache["eyes"][index]
            for frequency in (2, 6, 10, 20):
                self.check_budget()
                delta = (
                    0.05
                    * np.sqrt(np.mean(values**2, axis=-1, keepdims=True))
                    * np.sin(2 * np.pi * frequency * np.arange(1024) / 200)[None]
                )
                predictions, _, _ = self.frontend_window(values + delta, eyes)
                arrays = dict(raw=values, eyes=eyes, delta=delta)
                for name in self.arms:
                    response = predictions[name] - arms[name]["dirty"][index]
                    arrays[name + "_response"] = response
                    rows.append(
                        dict(
                            window=index,
                            frequency_hz=frequency,
                            arm=name,
                            response_relative_error=float(
                                np.linalg.norm(response - delta) / np.linalg.norm(delta)
                            ),
                            interpretation="controlled local sensitivity, not actual neural ground truth",
                        )
                    )
                atomic_npz(
                    self.output / "perturbations" / f"window-{index}-hz-{frequency}.npz", arrays
                )
        _csv(self.output / "perturbation_audit.csv", rows)

    def plots(self):
        """Render inspected saved-waveform metrics; no numerical method is rerun."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        selected = self.output / "waveforms/test/whole19-selected/predictions.npz"
        if not selected.exists():
            return
        with np.load(selected, allow_pickle=False) as arrays:
            prediction, target, raw, keys = [
                arrays[key] for key in ("prediction", "target", "raw", "keys")
            ]
        energy = np.sum(target**2, axis=(1, 2))
        error = np.sum((prediction - target) ** 2, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = 10 * np.log10(energy / error)
        worst = int(np.nanargmin(scores)) if np.isfinite(scores).any() else 0
        channel = int(np.argmax(np.sum((prediction[worst] - target[worst]) ** 2, axis=-1)))
        figure, axis = plt.subplots(figsize=(10, 4))
        times = np.arange(1024) / 200
        for label, values in (
            ("Contaminated", raw),
            ("Selected regional teacher", prediction),
            ("Paired clean target", target),
        ):
            axis.plot(times, values[worst, channel], label=label, linewidth=1)
        axis.set(
            xlabel="Time within window (s)",
            ylabel="Archived source amplitude units",
            title=f"Worst selected full-cap window: record {keys[worst,0]}, start {keys[worst,1]}, row {channel}",
        )
        axis.legend()
        figure.tight_layout()
        for extension in ("png", "pdf"):
            figure.savefig(self.output / ("worst_window_waveforms." + extension))
        plt.close(figure)
        rows = [row for row in self.summaries if row["split"] == "test"]
        figure, axis = plt.subplots(figsize=(11, 5))
        labels = [row["domain"] + ": " + row["arm"] for row in rows]
        axis.barh(labels, [row["pooled_snr_db"] for row in rows])
        axis.set(
            xlabel="Pooled signal/error energy SNR (dB)",
            title="Comparison split; development-exposed records",
        )
        figure.tight_layout()
        for extension in ("png", "pdf"):
            figure.savefig(self.output / ("regional_pooled_snr." + extension))
        plt.close(figure)

    def execute(self):
        complete, errors = False, []
        selected_back, diagnostic_back = dict(family="identity"), dict(family="identity")
        selected_front = "historical_original"
        try:
            self.preflight()
            fronts = self.front("val")
            front_scores = {
                name: self.score("val", name, "frontal", component)
                for name, component in fronts.items()
            }
            unit = front_scores.get("selected_mode_unit")
            gains = front_scores.get("selected_mode_historical")
            historical = front_scores["historical_original"]
            if unit is not None and preservation_noninferior(unit, historical):
                selected_front = "selected_mode_unit"
            if (
                gains is not None
                and unit is not None
                and preservation_noninferior(gains, unit)
                and preservation_noninferior(gains, historical)
            ):
                selected_front = "selected_mode_historical"
            bypass = self.score(
                "val", "asr-identity", "nonfrontal", self.back("val", dict(family="identity"))
            )
            rows = []
            for recipe in asr_grid():
                self.check_budget()
                row = self.score(
                    "val",
                    "asr-" + identity(recipe)[:12],
                    "nonfrontal",
                    self.back("val", recipe),
                    recipe,
                )
                row["qualified"] = preservation_noninferior(row, bypass)
                rows.append(row)
            feasible = sorted(
                [row for row in rows if row["qualified"]],
                key=lambda row: (
                    -row["pooled_snr_db"],
                    -row["worst_record_snr_db"],
                    identity(row["recipe"]),
                ),
            )[:2]
            for base in feasible:
                for window in (0.25, 1.0):
                    self.check_budget()
                    recipe = {**base["recipe"], "window_length": window}
                    row = self.score(
                        "val",
                        "asr-" + identity(recipe)[:12],
                        "nonfrontal",
                        self.back("val", recipe),
                        recipe,
                    )
                    row["qualified"] = preservation_noninferior(row, bypass)
                    rows.append(row)
            qualified = [row for row in rows if row["qualified"]]
            if qualified:
                selected_back = max(
                    qualified, key=lambda row: (row["pooled_snr_db"], row["worst_record_snr_db"])
                )["recipe"]
            leaders = [row for row in rows if row["failed_records"] == 0 and row["defined"]]
            if leaders:
                diagnostic_back = max(leaders, key=lambda row: row["pooled_snr_db"])["recipe"]
            probe = dict(status="not_run", reason="disabled by configuration")
            if (
                self.spec.get("perturbation_audit", True)
                and self.budget - (time.monotonic() - self.started) >= 300
            ):
                self.perturbation_audit()
                probe = dict(status="complete", windows=2, frequencies_hz=[2, 6, 10, 20])
            elif self.spec.get("perturbation_audit", True):
                probe = dict(
                    status="not_run", reason="fewer than 300 seconds remain before test replay"
                )
            save_json(self.output / "perturbation_coverage.json", probe)
            # Matched validation whole-cap waveforms are reconstructed before logs,
            # rather than adding frontal and nonfrontal dB metrics.
            validation = self.cache("val")
            for role, recipe in (("selected", selected_back), ("asr-off", dict(family="identity"))):
                back, front = self.back("val", recipe), fronts[selected_front]
                component = dict(
                    dirty=compose_disjoint(
                        validation["raw"],
                        [
                            (REGIONS["frontal"], front["dirty"]),
                            (REGIONS["nonfrontal"], back["dirty"]),
                        ],
                    ),
                    clean=compose_disjoint(
                        validation["clean"],
                        [
                            (REGIONS["frontal"], front["clean"]),
                            (REGIONS["nonfrontal"], back["clean"]),
                        ],
                    ),
                    failed=front["failed"] | back["failed"],
                )
                self.score("val", "whole19-" + role, "whole", component)
            self.check_budget()
            selection = dict(
                complete=True,
                frontal_arm=selected_front,
                asr_recipe=selected_back,
                diagnostic_snr_asr_recipe=diagnostic_back,
                primary_asr_recipes=54,
                evaluated_asr_recipes=len(rows),
                selected_mode_arms_disabled=self.threshold is None,
                frontal_passes_defined_checks=selected_front != "historical_original",
                fallback_label=(
                    "context-matched historical baseline; preservation improvement unproven"
                    if selected_front == "historical_original"
                    else None
                ),
                selected_asr_qualified=bool(qualified),
                test_scoring_loaded=False,
                frontal_comparator_results=dict(
                    unit_vs_historical=bool(
                        unit is not None and preservation_noninferior(unit, historical)
                    ),
                    frozen_vs_unit=bool(
                        gains is not None
                        and unit is not None
                        and preservation_noninferior(gains, unit)
                    ),
                    frozen_vs_historical=bool(
                        gains is not None and preservation_noninferior(gains, historical)
                    ),
                ),
                validation_only=True,
                direct_regression_is_control_not_vmd_contribution=True,
            )
            frozen = self.output / "selection.json"
            if frozen.exists() and json.loads(frozen.read_text()) != json_safe(selection):
                raise ValueError("Frozen selection differs from validation result")
            save_json(frozen, json_safe(selection))
            self.selection = selection
            event(self.output, event="validation_selection_frozen", **selection)
            test_fronts = self.front("test")
            for name, component in test_fronts.items():
                self.check_budget()
                self.score("test", name, "frontal", component)
            test_backs = {}
            for role, recipe in (
                ("identity", dict(family="identity")),
                ("selected", selected_back),
                ("diagnostic_snr_leader", diagnostic_back),
            ):
                self.check_budget()
                component = self.back("test", recipe)
                test_backs[role] = component
                self.score("test", "asr-" + role, "nonfrontal", component, recipe)
            cache = self.cache("test")
            front = test_fronts[selected_front]
            for role in ("selected", "identity", "diagnostic_snr_leader"):
                back = test_backs[role]
                component = dict(
                    dirty=compose_disjoint(
                        cache["raw"],
                        [
                            (REGIONS["frontal"], front["dirty"]),
                            (REGIONS["nonfrontal"], back["dirty"]),
                        ],
                    ),
                    clean=compose_disjoint(
                        cache["clean"],
                        [
                            (REGIONS["frontal"], front["clean"]),
                            (REGIONS["nonfrontal"], back["clean"]),
                        ],
                    ),
                    failed=front["failed"] | back["failed"],
                )
                self.score(
                    "test",
                    "whole19-" + ("asr-off" if role == "identity" else role),
                    "whole",
                    component,
                )
            identity_component = dict(dirty=cache["raw"], clean=cache["clean"], failed=set())
            self.score("test", "whole19-raw-identity", "whole", identity_component)
            self.plots()
            complete = True
        except Exception as error:
            errors.append(dict(type=type(error).__name__, message=str(error)))
            event(self.output, event="campaign_incomplete", **errors[-1])
        finally:
            if self.selection is None:
                save_json(
                    self.output / "selection.json",
                    dict(
                        complete=False,
                        qualified=False,
                        frontal_arm=None,
                        asr_recipe=None,
                        reason="incomplete validation; no qualified optimum",
                    ),
                )
            _csv(self.output / "failures.csv", self.failure_rows)
            _csv(
                self.output / "candidate_metrics.csv",
                [{**row, "recipe": json.dumps(row["recipe"])} for row in self.summaries],
            )
            save_json(self.output / "candidate_metrics.json", json_safe(self.summaries))
            if not (self.output / "perturbation_coverage.json").exists():
                save_json(
                    self.output / "perturbation_coverage.json",
                    dict(status="not_run", reason="campaign stopped before optional audit"),
                )
            summary = dict(
                execution_complete=complete,
                coverage_complete=complete,
                status="complete" if complete else "incomplete",
                errors=errors,
                evaluated_candidates=len(self.summaries),
                runtime_seconds=time.monotonic() - self.started,
                candidate_coverage=dict(
                    primary_asr_expected=54,
                    primary_asr_evaluated=sum(
                        row["split"] == "val"
                        and row["domain"] == "nonfrontal"
                        and row["recipe"] is not None
                        and row["recipe"].get("window_length") == 0.5
                        for row in self.summaries
                    ),
                    refinement_asr_evaluated=sum(
                        row["split"] == "val"
                        and row["domain"] == "nonfrontal"
                        and row["recipe"] is not None
                        and row["recipe"].get("window_length") in (0.25, 1.0)
                        for row in self.summaries
                    ),
                    saved_vmd_branch_windows=len(list((self.output / "modes").rglob("*.npz"))),
                    expected_validation_comparison_vmd_branch_windows=96,
                ),
                budget_seconds=self.budget,
                budget_enforcement="cooperative between records and VMD branches",
                selection=self.selection,
                threshold=self.threshold,
                selected_mode_arms_disabled=self.threshold is None,
                numerical_backend="CPU",
                trained=False,
                reconstruction_scope="paired Klados only",
                qualification_scope="validation fixed-grid candidates and defined surrogate checks; not global optimality or proof of neural preservation",
                qualified_best_tested=bool(
                    complete
                    and self.selection is not None
                    and (
                        self.selection["frontal_passes_defined_checks"]
                        or self.selection["selected_asr_qualified"]
                    )
                ),
            )
            save_json(self.output / "coverage.json", json_safe(summary))
            event(self.output, event="teacher_validation_finished", **summary)
        return json_safe(summary)


def run(input_root, output, spec, checkpoint, threshold_selection):
    """Execute one pinned frozen-weight campaign; no work happens on import."""
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Real EEG numerical work is Kaggle only")
    try:
        campaign = TeacherValidation(input_root, output, spec, checkpoint, threshold_selection)
    except Exception as error:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        summary = dict(
            status="incomplete",
            execution_complete=False,
            coverage_complete=False,
            qualified_best_tested=False,
            errors=[dict(type=type(error).__name__, message=str(error))],
        )
        save_json(output / "coverage.json", summary)
        save_json(
            output / "selection.json",
            dict(complete=False, qualified=False, reason="input/preflight initialization failed"),
        )
        event(output, event="campaign_initialization_failed", **summary)
        return summary
    return campaign.execute()
