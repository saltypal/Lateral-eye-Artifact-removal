"""Klados-only frontal preflight and auditable input-bound decomposition cache."""

from __future__ import annotations

import json
import csv
import hashlib
import time
from pathlib import Path
import numpy as np
import torch

from ..data import sha256, save_json
from ..campaign_contracts import event, json_safe, atomic_npz
from ..vmd import rolling_decompose
from ..selected_mode_teacher import load_frozen
from .model import ModeTeacher
from .loss import LeanObjective, lean_terms, gradient_preflight
from .protocol import cache_identity, nested_folds
from .metrics import pooled_snr_db, preservation_metrics, correlation_summary, pearson_signed

CHECKPOINT_SHA = "2e01262345c409348aa55fe225e8311dfbf63f8e5e72d88f286c538b00f9b83a"


class DecompositionCache:
    def __init__(self, output, config, source_sha):
        self.output, self.config, self.source_sha = Path(output), config, source_sha
        self.output.mkdir(parents=True, exist_ok=True)
        self.audit_seen = set()

    def audit(self, values, modes, eyes, profile, branch, record, start):
        """One inspectable correlation ledger for K decisions, not a max-rho selector."""
        digest = hashlib.sha256(
            np.ascontiguousarray(values).tobytes() + np.ascontiguousarray(eyes).tobytes()
        ).hexdigest()
        key = (digest, tuple(profile), branch)
        if key in self.audit_seen:
            return
        path = self.output.parent / "mode_eog_correlations.csv"
        fields = [
            "record",
            "start",
            "branch",
            "K",
            "alpha",
            "channel",
            "mode",
            "heog_signed",
            "veog_signed",
            "maximum_absolute_eog_correlation",
            "relative_energy",
            "spectral_center_hz",
            "undefined_correlations",
            "waveform_eog_sha256",
            "source_bundle_sha256",
        ]
        exists = path.exists()
        with path.open("a", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            for channel in range(len(values)):
                denominator = np.sum(np.asarray(values[channel], float) ** 2)
                for index, wave in enumerate(modes[channel]):
                    h, v = [pearson_signed(wave, e) for e in eyes]
                    frequencies = np.fft.rfftfreq(len(wave), 1 / self.config["sample_rate"])
                    power = np.abs(np.fft.rfft(wave - wave.mean())) ** 2
                    center = (
                        float(np.sum(power * frequencies) / power.sum())
                        if power.sum() > 0
                        else None
                    )
                    writer.writerow(
                        dict(
                            record=record,
                            start=start,
                            branch=branch,
                            K=profile[0],
                            alpha=profile[1],
                            channel=channel,
                            mode=index,
                            heog_signed=h if np.isfinite(h) else "",
                            veog_signed=v if np.isfinite(v) else "",
                            maximum_absolute_eog_correlation=(
                                max(abs(h), abs(v)) if np.isfinite([h, v]).all() else ""
                            ),
                            relative_energy=(
                                float(np.sum(np.asarray(wave, float) ** 2) / denominator)
                                if denominator > 0
                                else ""
                            ),
                            spectral_center_hz=center,
                            undefined_correlations=int(not np.isfinite(h))
                            + int(not np.isfinite(v)),
                            waveform_eog_sha256=digest,
                            source_bundle_sha256=self.source_sha,
                        )
                    )
        self.audit_seen.add(key)

    def get(self, values, profile, branch):
        recipe = dict(
            K=int(profile[0]),
            alpha=float(profile[1]),
            **self.config["vmd"],
            sample_rate=self.config["sample_rate"],
        )
        identity = cache_identity(
            values, recipe, self.source_sha, self.config["frontal_indices"], branch
        )
        path = self.output / (identity + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z["identity"]) != identity:
                    raise RuntimeError("Cache provenance differs")
                modes = z["modes"].copy()
                diagnostics = json.loads(str(z["diagnostics"]))
                if (
                    modes.shape != (len(values), recipe["K"], values.shape[-1])
                    or not np.isfinite(modes).all()
                    or len(diagnostics) != len(values)
                    or any(d.get("hit_iteration_limit", True) for d in diagnostics)
                ):
                    raise RuntimeError("Cached VMD failed finite/shape/convergence contract")
                return modes, diagnostics
        modes, diagnostics = [], []
        for channel in values:
            result = rolling_decompose(
                channel,
                modes=recipe["K"],
                alpha=recipe["alpha"],
                fs=self.config["sample_rate"],
                tolerance=recipe["tolerance"],
                max_iterations=recipe["max_iterations"],
            )
            mode, residual, detail = result
            if detail.get("hit_iteration_limit", detail.get("hit_limit", False)):
                raise RuntimeError("Unconverged VMD cannot qualify: " + str(detail))
            modes.append(mode)
            diagnostics.append(detail)
        modes = np.asarray(modes, np.float32)
        atomic_npz(
            path,
            dict(
                modes=modes,
                identity=np.array(identity),
                diagnostics=np.array(json.dumps(json_safe(diagnostics))),
            ),
        )
        return modes, diagnostics


def load_klados(prepared, config, split):
    if split not in ("train", "val"):
        raise ValueError("The final eight recordings are not open in this stage")
    prepared = Path(prepared).resolve()
    rows = json.loads((prepared / "dataset_index.json").read_text())["rows"]
    selected = sorted(
        (
            r
            for r in rows
            if r["domain"] == "klados" and r["kind"] == "paired" and r["split"] == split
        ),
        key=lambda r: (int(r["record"]), r["start"]),
    )
    records = sorted(set(r["record"] for r in selected))
    if len(records) != {"train": 37, "val": 8}[split] or len(selected) != len(records) * 3:
        raise ValueError("Klados recording/window allocation drift")
    for record in records:
        starts = sorted(r["start"] for r in selected if r["record"] == record)
        if starts != [2000, 3024, 4048]:
            raise ValueError("Each recording requires exactly the three unique scoring keys")
    result = []
    for row in selected:
        path = (prepared / row["path"]).resolve()
        if not path.is_relative_to(prepared) or sha256(path) != row["sha256"]:
            raise ValueError("Prepared array provenance failed")
        with np.load(path, allow_pickle=False) as z:
            if (
                z["x"].shape != (19, 1536)
                or z["target"].shape != (19, 1536)
                or z["eyes"].shape != (2, 1536)
                or z["mask"].shape != (19,)
                or z["eog_mask"].shape != (2,)
                or int(z["sample_rate"]) != 200
            ):
                raise ValueError("Prepared axes/sample rate changed")
            if not z["eog_mask"].all() or not z["mask"].all():
                raise ValueError("Full Klados montage and both EOG axes required")
            arrays = dict(
                x=z["x"][:, 512:].copy(), s=z["target"][:, 512:].copy(), e=z["eyes"][:, 512:].copy()
            )
        if row["start"] not in (2000, 3024, 4048) or not all(
            np.isfinite(a).all() for a in arrays.values()
        ):
            raise ValueError("Scoring key or finite-data contract failed")
        result.append(dict(row, **arrays))
    return result


def region(row, ids):
    return row["x"][ids], row["s"][ids], row["e"]


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)


def preflight(prepared, output, source_root, config, run_spec):
    """No search: reproduce matched baseline and time one train-only update."""
    started = time.monotonic()
    output, source_root = Path(output), Path(source_root)
    output.mkdir(parents=True, exist_ok=True)
    event(output, event="frontal_preflight_started", student_training=False, preclean=False)
    train, validation = load_klados(prepared, config, "train"), load_klados(prepared, config, "val")
    if set(r["record"] for r in train) & set(r["record"] for r in validation):
        raise ValueError("Train/validation record leakage")
    save_json(output / "folds.json", nested_folds(r["record"] for r in train))
    save_json(output / "protocol.json", config)
    cache = DecompositionCache(output / "mode_cache", config, run_spec["source_bundle_sha256"])
    teacher = load_frozen(source_root / "assets/historical_best_safe.pt", CHECKPOINT_SHA)
    records, waveform_rows = {}, []
    ids = config["frontal_indices"]
    for index, row in enumerate(validation):
        x, s, e = region(row, ids)
        m, diagnostics = cache.get(x, (3, 2000), "dirty")
        prediction, detail = teacher.predict(x, m, e, np.ones(7, bool), 0.95)
        y = prediction["historical_original"]
        cm, clean_diag = cache.get(s, (3, 2000), "clean")
        cache.audit(x, m, e, (3, 2000), "dirty", row["record"], row["start"])
        cache.audit(s, cm, e, (3, 2000), "clean", row["record"], row["start"])
        clean_prediction, clean_detail = teacher.predict(s, cm, e, np.ones(7, bool), 0.95)
        z = clean_prediction["historical_original"]
        records.setdefault(row["record"], []).append((x, s, e, y, z))
        waveform_rows.append(
            dict(
                record=row["record"],
                start=row["start"],
                diagnostics=diagnostics,
                clean_diagnostics=clean_diag,
                historical_detail=detail,
                clean_historical_detail=clean_detail,
                paired_artifact_energy=float(np.sum((x.astype(float) - s) ** 2)),
                remaining_error_energy=float(np.sum((y.astype(float) - s) ** 2)),
            )
        )
        atomic_npz(
            output / "baseline_waveforms" / f"record-{row['record']}-{row['start']}.npz",
            dict(raw=x, clean=s, eog=e, prediction=y, clean_output=z, modes=m),
        )
        event(
            output,
            event="historical_baseline_window",
            completed=index + 1,
            total=len(validation),
            record=row["record"],
            start=row["start"],
        )
    per_record = []
    all_s, all_y = [], []
    for record, windows in records.items():
        x, s, e, y, z = [np.concatenate([w[i] for w in windows], axis=-1) for i in range(5)]
        per_record.append(
            dict(
                record=record,
                reconstruction=pooled_snr_db(s, y),
                raw=pooled_snr_db(s, x),
                preservation=preservation_metrics(s, z, x, y),
                correlations=correlation_summary(x, y, e[0], e[1], s),
            )
        )
        all_s.append(s)
        all_y.append(y)
    baseline = pooled_snr_db(np.concatenate(all_s, axis=-1), np.concatenate(all_y, axis=-1))
    matched = (
        baseline["pooled_snr_db"] is not None
        and abs(baseline["pooled_snr_db"] - 13.845225554360747) < 0.01
    )
    save_json(
        output / "historical_baseline.json",
        json_safe(
            dict(
                pooled=baseline,
                records=per_record,
                matched=matched,
                expected_frontal_snr_db=13.845225554360747,
                checkpoint_sha=CHECKPOINT_SHA,
                window_diagnostics=waveform_rows,
                qualified=False,
                reason="Full independent probe qualification has not run; reproduction is not qualification",
            )
        ),
    )
    event(
        output,
        event="historical_baseline_reproduced",
        frontal_snr_db=baseline["pooled_snr_db"],
        matched=matched,
    )
    if not matched:
        raise RuntimeError(
            "Historical baseline failed matched-scope reproduction; no search allowed"
        )
    # One representative training window per K; clean and changed probes get their own VMD.
    x, s, e = region(train[0], ids)
    timing = []
    rng = np.random.default_rng(42)
    for profile in config["profiles"]:
        t = time.monotonic()
        m, diagnostics = cache.get(x, profile, "dirty")
        cm, _ = cache.get(s, profile, "clean")
        cache.audit(x, m, e, profile, "dirty", train[0]["record"], train[0]["start"])
        cache.audit(s, cm, e, profile, "clean", train[0]["record"], train[0]["start"])
        p = rng.normal(size=x.shape).astype(np.float32)
        p *= 0.05 * np.sqrt(np.mean(s * s)) / np.sqrt(np.mean(p * p))
        pm, _ = cache.get(x + p, profile, "training_probe_preflight")
        cache_seconds = time.monotonic() - t
        torch.manual_seed(42)
        model = ModeTeacher(k=profile[0])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        xx, ss, ee, mm, cc, pp, pm = map(lambda a: tensor(a)[None], (x, s, e, m, cm, p, pm))
        t = time.monotonic()
        last = None
        objective = LeanObjective()
        for step in range(3):
            optimizer.zero_grad()
            y = model(xx, mm, ee)["cleaned"]
            z = model(ss, cc, ee)["cleaned"]
            perturbed = model(xx + pp, pm, ee)["cleaned"]
            terms = lean_terms(y, ss, ee, z, perturbed, y, pp)
            loss = objective(terms)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite preflight loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last = {k: float(v.detach()) for k, v in terms.items()}
        single_step_seconds = (time.monotonic() - t) / 3
        # Benchmark the actual screening batch shape, not eight times a B=1
        # measurement. Repetition is for timing only and never trains a finalist.
        batch = [a.repeat((8,) + (1,) * (a.ndim - 1)) for a in (xx, ss, ee, mm, cc, pp, pm)]
        bx, bs, be, bm, bc, bp, bpm = batch
        t = time.monotonic()
        for step in range(3):
            optimizer.zero_grad()
            y = model(bx, bm, be)["cleaned"]
            z = model(bs, bc, be)["cleaned"]
            perturbed = model(bx[:2] + bp[:2], bpm[:2], be[:2])["cleaned"]
            loss = objective(lean_terms(y, bs, be, z, perturbed, y[:2], bp[:2]))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite batch-eight timing objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        batch_step_seconds = (time.monotonic() - t) / 3
        timing.append(
            dict(
                K=profile[0],
                alpha=profile[1],
                three_branch_cache_seconds=cache_seconds,
                optimizer_step_seconds=single_step_seconds,
                optimizer_batch8_step_seconds=batch_step_seconds,
                benchmark_examples="one train-only window repeated eight times; cost benchmark only; two probe examples",
                final_terms=last,
                diagnostics=diagnostics,
            )
        )
        event(
            output,
            event="profile_preflight",
            **{k: v for k, v in timing[-1].items() if k not in ("diagnostics", "final_terms")},
        )
    adaptive = gradient_preflight()
    elapsed = time.monotonic() - started
    result = dict(
        status="preflight_complete",
        historical_baseline_matched=matched,
        frontal_snr_db=baseline["pooled_snr_db"],
        timings=timing,
        adaptive_numerical_control=adaptive,
        elapsed_seconds=elapsed,
        student_training_started=False,
        search_started=False,
        qualification=False,
        remaining_cpu_budget_seconds=max(
            0,
            config["budget"]["frontal_cpu_seconds"]
            - elapsed
            - run_spec.get(
                "stage_elapsed_before_preflight", run_spec.get("prior_stage_seconds", 0)
            ),
        ),
        next="Budget-fit screening requires full fold-isolated probes and matched controls; no winner selected",
    )
    save_json(output / "preflight.json", json_safe(result))
    event(
        output,
        event="frontal_preflight_complete",
        frontal_snr_db=baseline["pooled_snr_db"],
        elapsed_seconds=elapsed,
    )
    return result
