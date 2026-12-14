"""Paired nonfrontal ASR validation grid with auditable calibration and preservation."""

import copy
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import periodogram

from .data import sha256

FRONTAL = (0, 1, 2, 3, 10, 11, 16)
NONFRONTAL = tuple(x for x in range(19) if x not in FRONTAL)
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0), "beta": (12.0, 30.0)}


def recipes(cutoffs=(5.0, 10.0, 20.0, 50.0)):
    families = (
        ("standard", "auto"),
        ("standard", "eog_quiet_4s"),
        ("riemannian_windowed", "auto"),
        ("riemannian_windowed", "eog_quiet_4s"),
        ("dbscan", "native"),
        ("gev", "native"),
    )
    return [
        dict(family=f, calibration=p, cutoff=c, max_dims=d, window_length=0.5)
        for (f, p), c, d in itertools.product(families, cutoffs, (0.33, 0.66))
    ]


def quiet_span(eyes, width=800, step=100):
    """Choose the preceding 4 s with smallest standardized EOG RMS, no EEG target."""
    eyes = np.asarray(eyes, float)
    if eyes.shape != (2, 2000):
        raise ValueError("Require aligned preceding 10 s of two EOG signals")
    scale = np.sqrt(np.mean(eyes**2, axis=1))
    scale = np.maximum(scale, np.finfo(float).tiny)
    candidates = []
    for start in range(0, eyes.shape[-1] - width + 1, step):
        ratio = np.sqrt(np.mean(eyes[:, start : start + width] ** 2, axis=1)) / scale
        candidates.append((float(np.mean(ratio)), start))
    value, start = min(candidates)
    return start, start + width, value


def fit(prefix, eyes, recipe):
    from mne_denoise.asr import ASR, JugglerASR
    import importlib.metadata

    if importlib.metadata.version("mne-denoise") != "0.0.3":
        raise RuntimeError("Require audited mne-denoise 0.0.3")
    prefix = np.asarray(prefix, float)
    if prefix.shape != (12, 2000) or np.shape(eyes) != (2, 2000):
        raise ValueError("Wrong prefix axes")
    family = recipe["family"]
    policy = recipe["calibration"]
    common = dict(
        sfreq=200,
        cutoff=recipe["cutoff"],
        window_length=0.5,
        max_dims=recipe["max_dims"],
        filter_kind="asr",
        regularization=1e-6,
        random_state=42,
        n_jobs=1,
        verbose=False,
        store_reconstruction_matrices=False,
    )
    span = (0, 2000)
    quiet_ratio = None
    if family in ("standard", "riemannian_windowed"):
        if policy == "eog_quiet_4s":
            start, stop, quiet_ratio = quiet_span(eyes)
            span = (start, stop)
            model = ASR(**common, method=family, calibration="manual")
        elif policy == "auto":
            model = ASR(**common, method=family, calibration="auto")
        else:
            raise ValueError("Unexpected ASR calibration")
    elif family in ("dbscan", "gev") and policy == "native":
        model = JugglerASR(**common, strategy=family, selection_filter_kind="asr")
    else:
        raise ValueError("Unexpected ASR family/policy")
    started = time.perf_counter()
    model.fit(prefix[:, span[0] : span[1]])
    info = model.calibration_info_
    mask = info.get("reference_sample_mask", info.get("clean_sample_mask"))
    if mask is None or np.shape(mask) != (span[1] - span[0],):
        raise RuntimeError("Missing retained-sample mask")
    mask = np.asarray(mask, bool)
    retained = prefix[:, span[0] : span[1]][:, mask]
    seconds = float(mask.sum() / 200)
    rank = (
        int(np.linalg.matrix_rank(retained - retained.mean(axis=1, keepdims=True)))
        if mask.sum() > 1
        else 0
    )
    if seconds < 2.0 or rank < 12:
        raise RuntimeError(f"CalibrationInadequate retained_seconds={seconds:.3f} rank={rank}/12")
    return model, dict(
        retained_seconds=seconds,
        retained_fraction=float(mask.mean()),
        rank=rank,
        selected_start=span[0],
        selected_stop=span[1],
        eog_quiet_ratio=quiet_ratio,
        fit_seconds=time.perf_counter() - started,
    )


def _corr(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    # Undefined is not evidence of successful ocular decorrelation.
    return float(abs(np.dot(a, b) / den)) if den else float("nan")


def evaluate(raw, clean, eyes, pred, counter):
    energy = float(np.sum(clean**2))
    err = float(np.sum((pred - clean) ** 2))
    freq, power = periodogram(pred, fs=200, axis=-1)
    _, reference = periodogram(clean, fs=200, axis=-1)
    bands = {}
    for name, (low, high) in BANDS.items():
        pick = (freq >= low) & (freq < high)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.abs(
                10 * np.log10(power[..., pick].sum(axis=-1) / reference[..., pick].sum(axis=-1))
            )
        bands[name + "_error_db"] = float(np.nanmean(values))
    covariance = []
    for p, t in zip(pred, clean):
        a = np.cov(p)
        b = np.cov(t)
        covariance.append(float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    correlations = {
        name: float(
            np.mean([_corr(pred[w, c], eyes[w, j]) for w in range(len(raw)) for c in range(12)])
        )
        for j, name in enumerate(("heog_abs", "veog_abs"))
    }
    return dict(
        signal_energy=energy,
        error_energy=err,
        snr_db=float(10 * np.log10(energy / err)),
        clean_change=float(np.sqrt(np.sum((counter - clean) ** 2) / energy)),
        covariance_error=float(np.mean(covariance)),
        **bands,
        **correlations,
    )


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(parent, output, spec):
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Kaggle CPU numerical execution only")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in spec["input_hashes"].items():
        if sha256(Path(parent) / name) != expected:
            raise ValueError("Pinned input changed: " + name)
    with np.load(Path(parent) / "inputs.npz", allow_pickle=False) as z:
        raw = z["val_raw"][:, NONFRONTAL].astype(float)
        clean = z["val_clean"][:, NONFRONTAL].astype(float)
        eyes = z["val_eyes"].astype(float)
        keys = z["val_keys"].astype(int)
    with np.load(Path(parent) / "prefix_inputs.npz", allow_pickle=False) as z:
        prefixes = {
            int(k.split("_")[0]): (
                z[k][list(NONFRONTAL)].astype(float),
                z[k.replace("_raw", "_eyes")].astype(float),
            )
            for k in z.files
            if k.endswith("_raw")
        }
    assert raw.shape == clean.shape == (24, 12, 1024)
    assert eyes.shape == (24, 2, 1024) and keys.shape == (24, 2)
    record_ids = sorted(set(keys[:, 0].tolist()))
    assert len(record_ids) == 8 and all(
        np.array_equal(keys[keys[:, 0] == r, 1], [2000, 3024, 4048]) for r in record_ids
    )
    identity = evaluate(raw, clean, eyes, raw, clean)
    identity_records = {
        r: evaluate(
            raw[keys[:, 0] == r],
            clean[keys[:, 0] == r],
            eyes[keys[:, 0] == r],
            raw[keys[:, 0] == r],
            clean[keys[:, 0] == r],
        )
        for r in record_ids
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2))
    print("IDENTITY", json.dumps(identity), flush=True)
    record_rows = []
    summaries = []
    failures = []
    best_example = None
    best_example_score = (-1, -np.inf)
    recipe_grid = recipes(spec["cutoffs"])
    for index, recipe in enumerate(recipe_grid):
        started = time.perf_counter()
        candidate = []
        example = None
        for record in record_ids:
            use = np.flatnonzero(keys[:, 0] == record)
            result = dict(
                config=index,
                **recipe,
                record=int(record),
                status="ok",
                failure="",
                retained_seconds=None,
                retained_fraction=None,
                rank=None,
                selected_start=None,
                selected_stop=None,
                eog_quiet_ratio=None,
                fit_seconds=None,
                transform_seconds=None,
                signal_energy=None,
                error_energy=None,
                snr_db=None,
                clean_change=None,
                covariance_error=None,
                delta_error_db=None,
                theta_error_db=None,
                alpha_error_db=None,
                beta_error_db=None,
                heog_abs=None,
                veog_abs=None,
            )
            try:
                model, detail = fit(*prefixes[record], recipe)
                result.update(detail)
                predictions = []
                transform_started = time.perf_counter()
                for branch in (raw[use], clean[use]):
                    transformed = copy.deepcopy(model).transform(
                        branch.transpose(1, 0, 2).reshape(12, -1)
                    )
                    if isinstance(transformed, tuple):
                        transformed = transformed[0]
                    transformed = np.asarray(transformed, float)
                    if transformed.shape != (12, 3072) or not np.isfinite(transformed).all():
                        raise RuntimeError("ASR output axes/finite invalid")
                    predictions.append(transformed.reshape(12, 3, 1024).transpose(1, 0, 2))
                result["transform_seconds"] = time.perf_counter() - transform_started
                result.update(evaluate(raw[use], clean[use], eyes[use], *predictions))
                if record == record_ids[0]:
                    example = dict(
                        raw=raw[use],
                        clean=clean[use],
                        eyes=eyes[use],
                        prediction=predictions[0],
                        clean_output=predictions[1],
                        keys=keys[use],
                        config=np.asarray(index),
                    )
            except (
                ValueError,
                RuntimeError,
                TypeError,
                NotImplementedError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as exc:
                result["status"] = "failed"
                result["failure"] = type(exc).__name__ + ": " + str(exc)
                failures.append(result)
            candidate.append(result)
            record_rows.append(result)
            print(
                "ASR_RECORD",
                index + 1,
                "/",
                len(recipe_grid),
                record,
                result["status"],
                result["snr_db"],
                result["clean_change"],
                result["failure"],
                flush=True,
            )
        valid = [r for r in candidate if r["status"] == "ok"]
        if valid:
            energy = sum(r["signal_energy"] for r in valid)
            error = sum(r["error_energy"] for r in valid)
            pooled = float(10 * np.log10(energy / error))
            worst = min(r["snr_db"] for r in valid)
            clean_change = float(
                np.sqrt(sum(r["clean_change"] ** 2 * r["signal_energy"] for r in valid) / energy)
            )
        else:
            pooled = worst = clean_change = None
        complete = len(valid) == len(record_ids)
        summary = dict(
            config=index,
            **recipe,
            records=len(candidate),
            failures=len(candidate) - len(valid),
            valid_records=len(valid),
            pooled_snr_db=pooled,
            worst_record_snr_db=worst,
            clean_change=clean_change,
            mean_heog_abs=float(np.mean([r["heog_abs"] for r in valid])) if valid else None,
            mean_veog_abs=float(np.mean([r["veog_abs"] for r in valid])) if valid else None,
            mean_retained_seconds=(
                float(np.mean([r["retained_seconds"] for r in valid])) if valid else None
            ),
            runtime_seconds=time.perf_counter() - started,
            snr_better=bool(complete and pooled > identity["snr_db"]),
            worst_record_clean_change=max(r["clean_change"] for r in valid) if valid else None,
            clean_gate=bool(
                complete and clean_change <= 0.01 and all(r["clean_change"] <= 0.01 for r in valid)
            ),
            worst_record_gate=bool(
                complete
                and all(
                    r["snr_db"] >= identity_records[r["record"]]["snr_db"] - 1e-10 for r in valid
                )
            ),
            band_gate=bool(
                complete
                and all(
                    r[name + "_error_db"]
                    <= identity_records[r["record"]][name + "_error_db"] + 1e-10
                    for r in valid
                    for name in BANDS
                )
            ),
            covariance_gate=bool(
                complete
                and all(
                    r["covariance_error"]
                    <= identity_records[r["record"]]["covariance_error"] + 1e-10
                    for r in valid
                )
            ),
        )
        summary["qualified"] = all(
            summary[x]
            for x in (
                "snr_better",
                "clean_gate",
                "worst_record_gate",
                "band_gate",
                "covariance_gate",
            )
        )
        summaries.append(summary)
        if (
            example is not None
            and pooled is not None
            and (int(complete), pooled) > best_example_score
        ):
            best_example, best_example_score = example, (int(complete), pooled)
        write_csv(output / "record_metrics.csv", record_rows)
        write_csv(output / "summary.csv", summaries)
        write_csv(output / "failures.csv", failures)
        print("ASR_SUMMARY", json.dumps(summary), flush=True)
    selection = sorted(
        [r for r in summaries if r["qualified"]], key=lambda r: (-r["pooled_snr_db"], r["config"])
    )
    decision = dict(
        qualified_count=len(selection),
        selected=selection[0] if selection else "identity",
        comparator="identity",
        selection_scope="development-exposed validation only; no untouched test claim",
        rule="zero failures; pooled SNR greater than identity; pooled and every-record clean-input change <=1%; worst-record SNR, each band and covariance no worse",
    )
    (output / "selection.json").write_text(json.dumps(decision, indent=2))
    if best_example is not None:
        np.savez_compressed(output / "waveform_example.npz", **best_example)
    print("ASR_SELECTION", json.dumps(decision), flush=True)
    return summaries, decision
