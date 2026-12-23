"""Complete declared EEG-only component grid and exact-energy regional pairs.

All component outputs are saved. Every pair has exact SNR, EOG association,
fidelity and clean-input RMS. Full covariance is computed on replayed finalists;
unreplayed pairs have no qualification claim. This avoids manufacturing a
covariance metric from disjoint regional scores.
"""

import itertools
import json
import time
import numpy as np
from .eegonly_campaign import EEGOnlyCampaign
from .campaign_contracts import REGIONS, records, identity, event, atomic_npz, json_safe
from .nonreg_campaign import write_csv, to_contiguous, to_windows
from .teacher_asr import fit_asr
from .nonreg_asr import transform_nonfrontal_asr
from .metrics import correlations, paired
from .data import save_json, sha256


def fronts():
    modes = [
        dict(family="vmd_wavelet", modes=k, alpha=a, max_iterations=2000)
        for k, a in itertools.product(range(2, 11), [250.0, 500.0, 1000.0, 2000.0, 4000.0, 5000.0])
    ]
    modes += [
        dict(family="mvmd_wavelet", modes=k, alpha=a, max_iterations=2000)
        for k, a in itertools.product([3, 5], [500.0, 2000.0])
    ]
    papers = [
        dict(
            family="svmd_fcm",
            settings=dict(
                max_alpha=a,
                membership_threshold=t,
                max_modes=16,
                frequency_cutoff=8.0,
                tol=1e-6,
                max_iter=300,
            ),
        )
        for a, t in itertools.product([500, 1000, 2000], [0.7, 0.8, 0.9])
    ]
    papers += [
        dict(
            family="vme_gmetv",
            settings=dict(
                alpha=a, **{"lambda": p}, gamma=0.8, omega_init=0.0, tol=1e-7, max_iter=300
            ),
        )
        for a, p in itertools.product([5000, 20000, 50000], [0.1, 0.5, 1.0])
    ]
    return [dict(family="wavelet")] + modes + papers


def backs():
    automatic = [
        dict(family=f, cutoff=c, window_length=w, max_dims=d, calibration="automatic")
        for f, c, w, d in itertools.product(
            ["standard", "riemannian_windowed", "dbscan", "gev"],
            [5.0, 10.0, 15.0, 20.0, 30.0, 50.0],
            [0.25, 0.5, 1.0],
            [0.33, 0.66],
        )
    ]
    quiet = [
        dict(family=f, cutoff=c, window_length=0.5, max_dims=d, calibration="quiet_contiguous")
        for f, c, d in itertools.product(
            ["standard", "riemannian_windowed"], [5.0, 10.0, 15.0, 20.0, 30.0, 50.0], [0.33, 0.66]
        )
    ]
    return automatic + quiet


def component_statistics(dirty, counter, target, eyes):
    """Window sufficient statistics; no fitted cleaning parameters here."""
    errors = np.sum((np.asarray(dirty, float) - target) ** 2, axis=(1, 2))
    changes = np.sum((np.asarray(counter, float) - target) ** 2, axis=(1, 2))
    cc = []
    h = []
    v = []
    for pred, truth, refs in zip(dirty, target, eyes):
        cc.append(float(np.mean(paired(pred, truth)["pearson_cc"])))
        association = correlations(pred, refs)
        h.append(float(np.abs(association[:, 0]).mean()))
        v.append(float(np.abs(association[:, 1]).mean()))
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = 10 * np.log10(np.sum(np.asarray(target, float) ** 2, axis=(1, 2)) / errors)
    return dict(
        error=errors,
        change=changes,
        cc=np.asarray(cc),
        heog=np.asarray(h),
        veog=np.asarray(v),
        snr=snr,
    )


def pair_statistics(front, back, target_energy, record_groups):
    """Exact full19 reconstruction SNR, never a sum of regional dB."""
    with np.errstate(divide="ignore", invalid="ignore"):
        window_snr = 10 * np.log10(target_energy / (front["error"] + back["error"]))
        window_change = np.sqrt((front["change"] + back["change"]) / target_energy)
    mean = lambda values: float(np.mean([np.mean(values[ix]) for ix in record_groups]))
    return dict(
        snr_db=mean(window_snr),
        relative_change=mean(window_change),
        frontal_snr_db=mean(front["snr"]),
        nonfrontal_snr_db=mean(back["snr"]),
        dirty_clean_cc=mean((7 * front["cc"] + 12 * back["cc"]) / 19),
        heog_abs=mean((7 * front["heog"] + 12 * back["heog"]) / 19),
        veog_abs=mean((7 * front["veog"] + 12 * back["veog"]) / 19),
    )


class FullEEGSweep(EEGOnlyCampaign):
    def __init__(self, input_root, output, spec):
        super().__init__(input_root, output, spec)
        self.component_lookup = {}
        self.paper_cache = {}
        self.reuse_parent = None
        self.reuse_entries = {}
        from pathlib import Path
        import zipfile, hashlib

        self.original_entries = {
            row["path"]: row["sha256"]
            for row in json.loads((self.parent / "artifact_manifest.json").read_text())["files"]
        }
        archive_path = self.parent / "source_bundle.zip"
        if sha256(archive_path) != self.original_entries["source_bundle.zip"]:
            raise ValueError("Original method source archive differs")
        with zipfile.ZipFile(archive_path) as archive:
            self.paper_reuse_compatible = hashlib.sha256(
                archive.read("src/eog_clean/paper_methods.py")
            ).hexdigest() == sha256(Path(__file__).parent / "paper_methods.py")
        reuse = spec.get("reuse_source")
        if reuse:
            from pathlib import Path
            import zipfile, hashlib

            for manifest in Path(input_root).rglob("artifact_manifest.json"):
                value = json.loads(manifest.read_text())
                if value.get("run_id") != reuse["run_id"]:
                    continue
                if (
                    not value.get("complete")
                    or value["source_bundle_sha256"] != reuse["source_bundle_sha256"]
                ):
                    raise ValueError("Reuse source differs")
                if value.get("input_hashes") != spec["input_hashes"]:
                    raise ValueError("Reused components use different pinned EEG/EOG inputs")
                self.reuse_parent = manifest.parent
                self.reuse_entries = {row["path"]: row["sha256"] for row in value["files"]}
                bundle = self.reuse_parent / "source_bundle.zip"
                assert sha256(bundle) == self.reuse_entries["source_bundle.zip"]
                with zipfile.ZipFile(bundle) as archive:
                    for name in ["eegonly_frontal", "nonreg_frontal", "vmd"]:
                        relative = f"src/eog_clean/{name}.py"
                        current = Path(__file__).parent / (name + ".py")
                        assert hashlib.sha256(archive.read(relative)).hexdigest() == sha256(
                            current
                        ), relative
        front_grid = self.candidate_recipes("frontal")
        back_grid = self.candidate_recipes("nonfrontal")
        save_json(
            self.output / "configuration.json",
            dict(
                frontal=front_grid,
                nonfrontal=back_grid,
                strengths=[0.5, 1.0],
                event_gating=[False, True],
                front_options=1 + 4 * len(front_grid),
                back_options=1 + 4 * len(back_grid),
                total_pairs=(1 + 4 * len(front_grid)) * (1 + 4 * len(back_grid)),
                runtime_inputs=spec.get("runtime_inputs", ["contaminated EEG"]),
                eyes=spec.get("eog_role", "evaluation only"),
                split="development exposed",
                paper_methods="declared adaptations, not exact reproductions",
                covariance_pair_metrics="exact for replayed finalists only; no qualification for unreplayed pairs",
                reuse_source=spec.get("reuse_source"),
            ),
        )

    def candidate_recipes(self, domain):
        return fronts() if domain == "frontal" else backs()

    def reuse_paper(self, recipe, split, limit):
        """Recover existing paper-adaptation waveforms after source/data checks."""
        if not self.paper_reuse_compatible:
            return None
        import zipfile

        for config in (self.parent / "configs").glob(recipe["family"] + "-*/config.json"):
            relative = config.relative_to(self.parent).as_posix()
            if sha256(config) != self.original_entries[relative]:
                raise ValueError("Paper recipe source differs")
            old = json.loads(config.read_text())["recipe"]
            if old["family"] != recipe["family"] or old.get("settings") != recipe["settings"]:
                continue
            data_path = config.parent / "artifacts.npz"
            meta_path = config.parent / "checkpoints.zip"
            for path in [data_path, meta_path]:
                if sha256(path) != self.original_entries[path.relative_to(self.parent).as_posix()]:
                    raise ValueError("Paper output source differs")
            result = {}
            ordered = list(records(self.caches[split]))
            ordered = ordered[:limit] if limit else ordered
            with np.load(data_path, allow_pickle=False) as z, zipfile.ZipFile(meta_path) as meta:
                for record, ix in ordered:
                    stem = f"{split}-record-{record:02d}"
                    if stem + "/dirty_output" not in z or stem + ".json" not in meta.namelist():
                        return None
                    np.testing.assert_array_equal(z[stem + "/keys"], self.caches[split]["keys"][ix])
                    np.testing.assert_array_equal(z[stem + "/domain_indices"], REGIONS["frontal"])
                    info = json.loads(meta.read(stem + ".json"))
                    diagnostics = json.loads(str(z[stem + "/diagnostics_json"]))
                    status = bool(info["status"]) and all(
                        not row.get("mode_cap_reached", False)
                        and not row.get("vme_iteration_cap_reached", False)
                        and row.get("fcm_converged", True)
                        and row.get("converged", True)
                        for row in diagnostics
                    )
                    result[int(record)] = dict(
                        dirty=z[stem + "/dirty_output"].astype(float),
                        clean=z[stem + "/clean_output"].astype(float),
                        status=status,
                        error=(
                            info.get("error")
                            if status
                            else "Archived solver status/cap disqualifies"
                        ),
                    )
            save_json(
                self.output / "components" / f"frontal-{identity(recipe)[:12]}-{split}-reuse.json",
                dict(
                    recipe=recipe,
                    source=data_path.relative_to(self.parent).as_posix(),
                    sha256=sha256(data_path),
                    parent_run_id=self.spec["parent_run_id"],
                    numerical_method_source_identical=True,
                    output_precision="Original archived float32 outputs retained exactly; cast to float64 for evaluation",
                    strict_status="Archived solver evidence checked; censored mode cap disqualifies",
                ),
            )
            event(
                self.output,
                event="component_reused",
                domain="frontal",
                split=split,
                recipe=recipe,
                source=str(data_path.relative_to(self.parent)),
            )
            return result
        return None

    def base(self, domain, recipe, split, limit=None):
        self.check_budget()
        key = domain + "-" + identity(recipe)[:12]
        memo = (key, split, limit)
        if memo in self.base_memo:
            return self.base_memo[memo]
        if domain == "frontal" and recipe["family"] in {"svmd_fcm", "vme_gmetv"}:
            reused = self.reuse_paper(recipe, split, limit)
            if reused is not None:
                self.base_memo[memo] = reused
                return reused
        if domain == "frontal" and recipe["family"] in {"wavelet", "vmd_wavelet", "mvmd_wavelet"}:
            relative = f'components/{key}-{split}{"-preflight" if limit else ""}.npz'
            if self.reuse_parent is not None and relative in self.reuse_entries:
                path = self.reuse_parent / relative
                if sha256(path) != self.reuse_entries[relative]:
                    raise ValueError("Reused component bytes differ")
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z["metadata_json"]))
                    result = {}
                    if meta["recipe"] != recipe:
                        raise ValueError("Reused recipe differs")
                    for record, info in meta["completed"].items():
                        result[int(record)] = dict(
                            dirty=z[f"r{record}_dirty"].copy(),
                            clean=z[f"r{record}_clean"].copy(),
                            status=info["status"],
                            error=info["error"],
                        )
                self.base_memo[memo] = result
                save_json(
                    self.output / "components" / f"{key}-{split}-reuse.json",
                    dict(
                        source=relative,
                        sha256=self.reuse_entries[relative],
                        run_id=self.spec["reuse_source"]["run_id"],
                        numerical_sources_identical=True,
                    ),
                )
                event(
                    self.output,
                    event="component_reused",
                    domain=domain,
                    split=split,
                    recipe=recipe,
                    source=relative,
                )
                return result
            return super().base(domain, recipe, split, limit)
        cache = self.caches[split]
        channels = REGIONS[domain]
        result = {}
        packed = {}
        details = {}
        selected = list(records(cache))
        selected = selected[:limit] if limit else selected
        for record, ix in selected:
            self.check_budget()
            started = time.perf_counter()
            original = [cache[n][ix][:, channels].astype(float) for n in ["raw", "clean"]]
            output = [a.copy() for a in original]
            status = True
            error = None
            diagnostics = []
            event(
                self.output,
                event="eegonly_record_start",
                domain=domain,
                split=split,
                record=int(record),
                recipe=recipe,
            )
            try:
                if domain == "nonfrontal":
                    state, info = fit_asr(self.prefixes[int(record)][0][channels], recipe)
                    diagnostics.append(info)
                    for branch, a in enumerate(original):
                        transformed, info = transform_nonfrontal_asr(state, to_contiguous(a))
                        output[branch] = to_windows(transformed, len(ix), a.shape[-1])
                        diagnostics.append(info)
                else:
                    from .paper_methods import svmd_fcm, vme_gmetv

                    method = svmd_fcm if recipe["family"] == "svmd_fcm" else vme_gmetv
                    for branch, a in enumerate(original):
                        for w, wave in enumerate(a):
                            for ch, row in enumerate(wave):
                                if method is svmd_fcm:
                                    cleaned, info = method(
                                        row,
                                        config=recipe["settings"],
                                        decomposition_cache=self.paper_cache,
                                    )
                                    ok = bool(
                                        info["fcm_converged"] and not info["mode_cap_reached"]
                                    )
                                else:
                                    cleaned, info = method(row, config=recipe["settings"])
                                    ok = bool(
                                        not info["vme_iteration_cap_reached"]
                                        and info.get("converged", False)
                                    )
                                output[branch][w, ch] = cleaned
                                status = status and ok
                                diagnostics.append(
                                    dict(branch=branch, window=w, channel=ch, **info)
                                )
                if not all(a.shape == original[0].shape and np.isfinite(a).all() for a in output):
                    raise RuntimeError("Output axes or finite contract failed")
                if not status:
                    error = "Solver convergence incomplete or mode cap reached"
            except (
                ValueError,
                RuntimeError,
                NotImplementedError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as exc:
                output = original
                status = False
                error = type(exc).__name__ + ": " + str(exc)
            result[int(record)] = dict(dirty=output[0], clean=output[1], status=status, error=error)
            packed[f"r{record}_dirty"], packed[f"r{record}_clean"] = output
            # Large mode diagnostics stay in the component file, never in chat.
            details[str(record)] = dict(
                status=status,
                error=error,
                runtime_seconds=time.perf_counter() - started,
                diagnostics=diagnostics,
            )
            event(
                self.output,
                event="eegonly_record_end",
                domain=domain,
                split=split,
                record=int(record),
                recipe=recipe,
                status=status,
                error=error,
                runtime_seconds=details[str(record)]["runtime_seconds"],
            )
            packed["metadata_json"] = np.asarray(
                json.dumps(json_safe(dict(recipe=recipe, completed=details)), sort_keys=True)
            )
            atomic_npz(self.output / "components" / f"{key}-{split}.npz", packed)
        self.base_memo[memo] = result
        return result

    def preflight(self):
        rows = []
        frontal = dict(family="vmd_wavelet", modes=3, alpha=2000.0, max_iterations=2000)
        for domain, recipe in [("frontal", frontal), ("nonfrontal", backs()[-1])]:
            result = self.base(domain, recipe, "train", 1)
            rows.extend(
                dict(domain=domain, record=r, status=item["status"], error=item["error"])
                for r, item in result.items()
            )
        save_json(self.output / "preflight.json", rows)
        if not all(row["status"] for row in rows):
            raise RuntimeError("Full sweep preflight failed")
        event(self.output, event="eegonly_preflight_complete", results=rows)

    def build_statistics(self):
        cache = self.caches["val"]
        self.stats = {d: {} for d in ["frontal", "nonfrontal"]}
        self.component_lookup = {d: {} for d in self.stats}
        ordered = list(records(cache))
        component_rows = []
        for domain in self.stats:
            channels = REGIONS[domain]
            target = cache["clean"][:, channels]
            dirty = cache["raw"][:, channels].astype(float)
            counter = target.astype(float)
            self.stats[domain]["identity"] = component_statistics(
                dirty, counter, target, cache["eyes"]
            )
            self.stats[domain]["identity"]["status"] = np.ones(len(ordered), bool)
            self.component_lookup[domain]["identity"] = dict(
                recipe=dict(family="identity"), strength=0.0, gated=False
            )
            for number, recipe in enumerate(self.candidate_recipes(domain), 1):
                started = time.perf_counter()
                base = self.base(domain, recipe, "val")
                elapsed = time.perf_counter() - started
                for strength, gated in itertools.product([0.5, 1.0], [False, True]):
                    spec = dict(recipe=recipe, strength=strength, gated=gated)
                    key = domain + "-" + identity(spec)[:12]
                    outputs = [np.empty_like(dirty), np.empty_like(counter)]
                    statuses = []
                    for record, ix in ordered:
                        prefix = self.prefixes[int(record)][0][channels]
                        for branch, (name, field) in enumerate(
                            [("raw", "dirty"), ("clean", "clean")]
                        ):
                            original = cache[name][ix][:, channels].astype(float)
                            difference = base[int(record)][field] - original
                            if gated:
                                difference *= self.correction_weights(
                                    domain, recipe, prefix, original, difference
                                )[:, None, :]
                            outputs[branch][ix] = original + strength * difference
                        statuses.append(base[int(record)]["status"])
                    values = component_statistics(*outputs, target, cache["eyes"])
                    values["status"] = np.asarray(statuses)
                    self.stats[domain][key] = values
                    self.component_lookup[domain][key] = spec
                    component_rows.append(
                        dict(
                            component_id=key,
                            domain=domain,
                            recipe=json.dumps(spec, sort_keys=True),
                            snr_db=float(np.mean([values["snr"][ix].mean() for _, ix in ordered])),
                            heog_abs=float(values["heog"].mean()),
                            veog_abs=float(values["veog"].mean()),
                            failed_records=int(np.count_nonzero(~values["status"])),
                            base_loading_or_execution_seconds=elapsed,
                            timing_scope="Shared base calibration plus dirty/clean transforms; reused bases measure retrieval, not original inference",
                        )
                    )
                # Real-data effective outputs are reconstructable from these
                # source component arrays and the recorded gate/strength recipe.
                event(
                    self.output,
                    event="full_grid_component_complete",
                    domain=domain,
                    completed=number,
                    total=len(self.candidate_recipes(domain)),
                    recipe=recipe,
                )
                self.base_memo.clear()  # persisted per-base results bound RAM
        save_json(self.output / "val_components.json", self.component_lookup)
        write_csv(self.output / "regional_components.csv", component_rows)
        arrays = {
            domain + "/" + key + "/" + name: value
            for domain, menu in self.stats.items()
            for key, stat in menu.items()
            for name, value in stat.items()
        }
        atomic_npz(self.output / "validation_component_statistics.npz", arrays)

    def compare_validation(self):
        self.build_statistics()
        cache = self.caches["val"]
        groups = [ix for _, ix in records(cache)]
        target_energy = np.sum(cache["clean"].astype(float) ** 2, axis=(1, 2))
        rows = []
        for number, (front, fs) in enumerate(self.stats["frontal"].items(), 1):
            self.check_budget()
            for back, bs in self.stats["nonfrontal"].items():
                score = pair_statistics(fs, bs, target_energy, groups)
                failed = int(np.count_nonzero(~(fs["status"] & bs["status"])))
                rows.append(
                    dict(
                        pair_id="pair-" + identity([front, back])[:12],
                        front_id=front,
                        back_id=back,
                        failed_records=failed,
                        defined=all(np.isfinite(v) for v in score.values()),
                        full_preservation_evaluated=False,
                        eligible=None,
                        **score,
                    )
                )
            if number % 10 == 0:
                event(
                    self.output,
                    event="full_grid_pairs_progress",
                    fronts_completed=number,
                    fronts_total=len(self.stats["frontal"]),
                    pairs=len(rows),
                )
        write_csv(self.output / "all_validation_pairs.csv", rows)
        # Evaluate exact full covariance and every original gate for the fixed
        # top10 valid active pairs plus regional and identity controls.
        active = [
            r
            for r in rows
            if r["failed_records"] == 0
            and r["defined"]
            and r["front_id"] != "identity"
            and r["back_id"] != "identity"
        ]
        active.sort(key=lambda r: (-r["snr_db"], r["pair_id"]))
        shortlist = active[:10]
        preservation_candidates = [r for r in active if r["relative_change"] <= 0.01]
        shortlist += preservation_candidates[:10]
        for domain, column, other in [
            ("frontal", "front_id", "back_id"),
            ("nonfrontal", "back_id", "front_id"),
        ]:
            pool = [
                r
                for r in rows
                if r["failed_records"] == 0
                and r["defined"]
                and r[other] == "identity"
                and r[column] != "identity"
            ]
            pool.sort(key=lambda r: (-r["snr_db"], r["pair_id"]))
            shortlist += pool[:3]
        shortlist += [r for r in rows if r["front_id"] == r["back_id"] == "identity"]
        only = {
            domain: {row[column] for row in shortlist}
            for domain, column in [("frontal", "front_id"), ("nonfrontal", "back_id")]
        }
        menus = self.component_menu("val", only)
        scored = []
        record_rows = []
        for row in {r["pair_id"]: r for r in shortlist}.values():
            score, detail = self.score_pair(
                "val", row["front_id"], row["back_id"], menus, keep=True
            )
            np.testing.assert_allclose(score["snr_db"], row["snr_db"], atol=1e-8)
            scored.append(score)
            record_rows += detail
        write_csv(self.output / "validation_pairs.csv", scored)
        write_csv(self.output / "validation_record_metrics.csv", record_rows)
        self.validation = scored
        selected = {}
        pools = [
            (
                "best_active_snr",
                [r for r in scored if r["front_id"] != "identity" and r["back_id"] != "identity"],
            ),
            ("best_qualified_shortlist", [r for r in scored if r["eligible"]]),
            (
                "best_frontal_control",
                [r for r in scored if r["back_id"] == "identity" and r["front_id"] != "identity"],
            ),
            (
                "best_nonfrontal_control",
                [r for r in scored if r["front_id"] == "identity" and r["back_id"] != "identity"],
            ),
            (
                "identity_control",
                [r for r in scored if r["front_id"] == r["back_id"] == "identity"],
            ),
        ]
        for role, pool in pools:
            if not pool:
                continue
            best = max(pool, key=lambda r: r["snr_db"])
            selected.setdefault(
                best["pair_id"],
                dict(
                    front_id=best["front_id"],
                    back_id=best["back_id"],
                    validation_eligible=best["eligible"],
                    validation_snr_db=best["snr_db"],
                    roles=[],
                ),
            )["roles"].append(role)
        # Replay each selected active hybrid with exactly the same frontal
        # component and ASR disabled; another frontal winner is not matched.
        for choice in list(selected.values()):
            if choice["front_id"] == "identity" or choice["back_id"] == "identity":
                continue
            control, detail = self.score_pair(
                "val", choice["front_id"], "identity", menus, keep=True
            )
            if control["pair_id"] not in {r["pair_id"] for r in scored}:
                scored.append(control)
                record_rows += detail
            selected.setdefault(
                control["pair_id"],
                dict(
                    front_id=control["front_id"],
                    back_id="identity",
                    validation_eligible=control["eligible"],
                    validation_snr_db=control["snr_db"],
                    roles=[],
                ),
            )["roles"].append("matched_asr_off_control")
        write_csv(self.output / "validation_pairs.csv", scored)
        write_csv(self.output / "validation_record_metrics.csv", record_rows)
        self.validation = scored
        self.selection = dict(
            pairs=selected,
            total_validation_pairs=len(rows),
            policy="All pair headline metrics; full preservation only for validation-frozen top10 active plus controls; no global qualified-optimum claim",
        )
        save_json(self.output / "selection.json", self.selection)
        self.base_memo.clear()
        self.component_memo.clear()
        event(self.output, event="nonreg_selection_frozen", **self.selection)
        return self.selection
