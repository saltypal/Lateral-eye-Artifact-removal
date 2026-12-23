"""EEG-only regional experiments; measured eyes enter inherited evaluation only."""

import itertools
import json
import time
import numpy as np
from . import eegonly_frontal as frontal
from . import eegonly_asr as asr
from .nonreg_campaign import NonregCampaign, to_contiguous, to_windows, write_csv
from .campaign_contracts import REGIONS, records, identity, event, atomic_npz, json_safe
from .data import save_json


def frontal_recipes():
    return [dict(family="wavelet")] + [
        dict(family=f, modes=k, alpha=a, max_iterations=2000)
        for f, k, a in itertools.product(["vmd_wavelet", "mvmd_wavelet"], [3, 5], [500.0, 2000.0])
    ]


def asr_recipes():
    return [
        dict(family=f, cutoff=c, calibration=q)
        for f, c, q in itertools.product(
            ["standard", "riemannian_windowed"],
            [5.0, 10.0, 30.0],
            ["automatic", "quiet_contiguous"],
        )
    ]


class EEGOnlyCampaign(NonregCampaign):
    def __init__(self, input_root, output, spec):
        super().__init__(
            input_root,
            output,
            spec,
            comparison_configuration=dict(
                frontal=frontal_recipes(),
                nonfrontal=asr_recipes(),
                runtime_inputs=["contaminated EEG"],
                strengths=[0.5, 1.0],
                event_gating=[False, True],
                supervised_control="train-only spatial artifact predictor",
            ),
        )
        self.spatial = {}

    def candidate_recipes(self, domain):
        base = frontal_recipes() if domain == "frontal" else asr_recipes()
        return base + [dict(family="spatial_supervised", penalty=p) for p in [0.001, 0.1]]

    def correction_weights(self, domain, recipe, prefix, original, difference):
        detector = frontal.fit(prefix, dict(family="identity", event_gating=True))
        return np.stack([frontal.event_mask(w, detector) for w in original])

    def spatial_fit(self, domain, penalty):
        key = (domain, penalty)
        if key in self.spatial:
            return self.spatial[key]
        channels = REGIONS[domain]
        # Training labels only: the frozen matrix consumes EEG alone at inference.
        raw = self.caches["train"]["raw"][:, channels].astype(float)
        target = self.caches["train"]["clean"][:, channels].astype(float)
        x = to_contiguous(raw)
        a = to_contiguous(raw - target)
        covariance = x @ x.T / x.shape[-1]
        cross = a @ x.T / x.shape[-1]
        matrix = np.linalg.solve(
            covariance + penalty * np.trace(covariance) / len(channels) * np.eye(len(channels)),
            cross.T,
        ).T
        self.spatial[key] = matrix
        save_json(
            self.output / f"spatial-{domain}-{penalty}.json",
            dict(
                matrix=matrix.tolist(),
                training_records=37,
                paired_training_targets=True,
                runtime_inputs=["contaminated EEG"],
                penalty=penalty,
            ),
        )
        return matrix

    def base(self, domain, recipe, split, limit=None):
        self.check_budget()
        key = domain + "-" + identity(recipe)[:12]
        memo = (key, split, limit)
        if memo in self.base_memo:
            return self.base_memo[memo]
        cache = self.caches[split]
        channels = REGIONS[domain]
        result = {}
        packed = {}
        completed = {}
        path = self.output / "components" / f'{key}-{split}{"-preflight" if limit else ""}.npz'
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
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                packed = {name: archive[name].copy() for name in archive.files}
            meta = json.loads(str(packed.pop("metadata_json")))
            if meta.get("identity") != token:
                raise ValueError("EEG-only component resume identity differs")
            completed = meta["completed"]
        selected = list(records(cache))
        if limit:
            selected = selected[:limit]  # Fixed record order; no eye/target selection.
        for record, ix in selected:
            self.check_budget()
            if str(int(record)) in completed:
                info = completed[str(int(record))]
                result[int(record)] = dict(
                    dirty=packed[f"r{record}_dirty"],
                    clean=packed[f"r{record}_clean"],
                    status=info["status"],
                    error=info["error"],
                )
                continue
            started = time.perf_counter()
            details = []
            status = True
            error = None
            originals = [cache[n][ix][:, channels].astype(float) for n in ["raw", "clean"]]
            outputs = [a.copy() for a in originals]
            event(
                self.output,
                event="eegonly_record_start",
                domain=domain,
                recipe=recipe,
                split=split,
                record=int(record),
            )
            try:
                prefix = self.prefixes[int(record)][0][channels]
                if recipe["family"] in {"spectral_direct", "mvmd_spectral"}:
                    outputs, details, status = self.learned_outputs(domain, recipe, originals)
                elif recipe["family"] == "spatial_supervised":
                    matrix = self.spatial_fit(domain, recipe["penalty"])
                    outputs = [a - np.einsum("cd,wdt->wct", matrix, a) for a in originals]
                    details = [dict(paired_training_targets=True, runtime_inputs="EEG only")]
                elif domain == "frontal":
                    state = frontal.fit(prefix, dict(recipe, event_gating=False, strength=1.0))
                    for branch, a in enumerate(originals):
                        waves = []
                        for wave in a:
                            out, diag = frontal.transform(wave, state)
                            waves.append(out)
                            details.append(diag)
                            if diag.get("status", "ok") not in ["ok", True]:
                                status = False
                        outputs[branch] = np.stack(waves)
                else:
                    state, diag = asr.fit(prefix, recipe)
                    details.append(diag)
                    for branch, a in enumerate(originals):
                        out, diag = asr.transform(to_contiguous(a), state)
                        outputs[branch] = to_windows(out)
                        details.append(diag)
                if not all(a.shape == originals[0].shape and np.isfinite(a).all() for a in outputs):
                    raise RuntimeError("Nonfinite or wrong output shape")
                if not status:
                    error = "Decomposition failed convergence contract"
            except (
                ValueError,
                RuntimeError,
                NotImplementedError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as exc:
                status = False
                error = type(exc).__name__ + ": " + str(exc)
                outputs = originals
            result[int(record)] = dict(
                dirty=outputs[0], clean=outputs[1], status=status, error=error
            )
            completed[str(int(record))] = json_safe(
                dict(
                    status=status,
                    error=error,
                    diagnostics=details,
                    runtime_seconds=time.perf_counter() - started,
                )
            )
            packed[f"r{record}_dirty"], packed[f"r{record}_clean"] = outputs
            atomic_npz(
                path,
                dict(
                    **packed,
                    metadata_json=np.array(
                        json.dumps(
                            json_safe(dict(identity=token, recipe=recipe, completed=completed))
                        )
                    ),
                ),
            )
            event(
                self.output,
                event="eegonly_record_end",
                config=key,
                split=split,
                record=int(record),
                status=status,
                error=error,
                runtime_seconds=completed[str(int(record))]["runtime_seconds"],
                complete_diagnostics=path.relative_to(self.output).as_posix(),
            )
        self.base_memo[memo] = result
        return result

    def component_menu(self, split, only=None):
        cache = self.caches[split]
        menus = {
            d: {"identity": dict(recipe=dict(family="identity"), strength=0.0)}
            for d in ["frontal", "nonfrontal"]
        }
        for domain in ["frontal", "nonfrontal"]:
            recipes = self.candidate_recipes(domain)
            for recipe in recipes:
                specs = []
                for strength, gated in itertools.product([0.5, 1.0], [False, True]):
                    spec = dict(recipe=recipe, strength=strength, gated=gated)
                    key = domain + "-" + identity(spec)[:12]
                    if only is None or key in only[domain]:
                        specs.append((key, spec))
                if not specs:
                    continue
                base = self.base(domain, recipe, split)
                for key, spec in specs:
                    item = dict(**spec, records={})
                    for record, ix in records(cache):
                        prefix = self.prefixes[int(record)][0][REGIONS[domain]]
                        branches = []
                        for name, field in [("raw", "dirty"), ("clean", "clean")]:
                            original = cache[name][ix][:, REGIONS[domain]].astype(float)
                            difference = base[int(record)][field] - original
                            if spec["gated"]:
                                # Public frontal helper evaluates EEG-only gating; no EOG mask.
                                weights = self.correction_weights(
                                    domain, recipe, prefix, original, difference
                                )
                                difference = difference * weights[:, None, :]
                            branches.append(original + spec["strength"] * difference)
                        item["records"][int(record)] = dict(
                            dirty=branches[0],
                            clean=branches[1],
                            status=base[int(record)]["status"],
                            error=base[int(record)]["error"],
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

    def preflight(self):
        results = []
        for domain, recipe in [
            ("frontal", frontal_recipes()[0]),
            ("frontal", frontal_recipes()[1]),
            ("frontal", frontal_recipes()[5]),
            ("nonfrontal", asr_recipes()[0]),
            ("nonfrontal", asr_recipes()[1]),
        ]:
            values = self.base(domain, recipe, "train", 2)
            results.extend(
                dict(domain=domain, recipe=recipe, record=r, status=v["status"], error=v["error"])
                for r, v in values.items()
            )
        save_json(self.output / "preflight.json", results)
        if not any(r["status"] for r in results):
            raise RuntimeError("All preflight cases failed")
        event(self.output, event="eegonly_preflight_complete", results=results)

    def evaluate_selected(self):
        only = {d: set() for d in ["frontal", "nonfrontal"]}
        for choice in self.selection["pairs"].values():
            only["frontal"].add(choice["front_id"])
            only["nonfrontal"].add(choice["back_id"])
        menus = self.component_menu("test", only)
        summaries = []
        rows = []
        for choice in self.selection["pairs"].values():
            summary, detail = self.score_pair(
                "test", choice["front_id"], choice["back_id"], menus, keep=True
            )
            summary["roles"] = "; ".join(choice["roles"])
            summaries.append(summary)
            rows.extend(detail)
            event(self.output, event="eegonly_test_result", **summary)
        write_csv(self.output / "selected_test_results.csv", summaries)
        write_csv(self.output / "selected_test_record_metrics.csv", rows)
        save_json(
            self.output / "summary.json",
            dict(
                results=summaries,
                selection=self.selection,
                runtime_inputs=["contaminated EEG"],
                evaluation_eyes_only=True,
                split="development-exposed recording split; not independent subject validation",
            ),
        )
        import pandas as pd

        html = '<html><meta charset="utf-8"><body><h1>EEG-only regional comparison</h1><p>EOG and paired truth are offline evaluation only. Spatial controls use paired training targets; VMD/ASR controls do not.</p>'
        html += (
            pd.DataFrame(summaries).to_html(index=False)
            + pd.DataFrame(self.validation).to_html(index=False)
            + "</body></html>"
        )
        (self.output / "index.html").write_text(html, encoding="utf-8")
        return summaries
