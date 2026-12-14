"""Bounded paired-clean audit of whole VMD-mode removal (Kaggle CPU only)."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from .vmd import rolling_decompose


FRONTAL = (0, 1, 2, 3, 10, 11, 16)


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denominator) if denominator > 0 else 0.0


def process(signal, eyes, k, threshold):
    modes, residual, diagnostic = rolling_decompose(
        signal, modes=k, alpha=2000, fs=200, tolerance=1e-6, max_iterations=5000
    )
    if diagnostic["hit_iteration_limit"]:
        raise RuntimeError("VMD iteration limit reached; result cannot be scored")
    scores = np.array([[correlation(mode, eye) for eye in eyes] for mode in modes])
    strengths = np.max(np.abs(scores), axis=1)
    if threshold is None:
        flagged = np.zeros(k, dtype=bool)
        flagged[int(np.argmax(strengths))] = True
    else:
        flagged = strengths >= threshold
    removed = modes[flagged].sum(axis=0, dtype=np.float64)
    output = np.asarray(signal, float) - removed
    assert np.allclose(output, modes[~flagged].sum(axis=0) + residual, atol=1e-4)
    return output, removed, scores, flagged, diagnostic


def run(parent, output, spec):
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Real EEG experiment must run on Kaggle")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    from .data import sha256

    source = Path(parent) / "inputs.npz"
    if sha256(source) != spec["input_sha256"]:
        raise ValueError("Paired input hash changed")
    records = spec["records"]
    rows = []
    saved = {}
    with np.load(source, allow_pickle=False) as archive:
        keys = archive["val_keys"]
        selected = np.isin(keys[:, 0], records)
        assert selected.sum() == len(records) * 3
        raw = archive["val_raw"][selected][:, FRONTAL].astype(float)
        clean = archive["val_clean"][selected][:, FRONTAL].astype(float)
        eyes = archive["val_eyes"][selected].astype(float)
        keys = keys[selected]
    assert raw.shape == clean.shape == (len(records) * 3, 7, 1024)
    assert eyes.shape == (len(records) * 3, 2, 1024)
    threshold = spec.get("threshold")
    if threshold is not None:
        threshold = float(threshold)
    for k in spec["mode_counts"]:
        started = time.perf_counter()
        prediction = np.empty_like(raw)
        clean_prediction = np.empty_like(clean)
        removed = np.empty_like(raw)
        flags = np.zeros((raw.shape[0], 7, k), bool)
        clean_flags = np.zeros_like(flags)
        scores = np.empty((raw.shape[0], 7, k, 2))
        iterations = []
        for w in range(len(raw)):
            for c in range(7):
                p, r, s, f, d = process(raw[w, c], eyes[w], k, threshold)
                cp, _, _, cf, cd = process(clean[w, c], eyes[w], k, threshold)
                prediction[w, c], removed[w, c], scores[w, c], flags[w, c] = p, r, s, f
                clean_prediction[w, c], clean_flags[w, c] = cp, cf
                iterations.extend([d["iterations"], cd["iterations"]])
            print(
                "K",
                k,
                "window",
                w + 1,
                "/",
                len(raw),
                "key",
                keys[w].tolist(),
                "dirty_flagged",
                int(flags[w].sum()),
                "clean_flagged",
                int(clean_flags[w].sum()),
                flush=True,
            )
        signal_energy = float(np.sum(clean**2))
        dirty_error = float(np.sum((raw - clean) ** 2))
        error = float(np.sum((prediction - clean) ** 2))
        clean_change = float(np.sum((clean_prediction - clean) ** 2))
        snr = lambda energy, noise: (
            float(10 * np.log10(energy / noise)) if noise > 0 else float("inf")
        )
        row = dict(
            k=k,
            alpha=2000,
            threshold=threshold,
            windows=len(raw),
            channels=7,
            input_snr_db=snr(signal_energy, dirty_error),
            output_snr_db=snr(signal_energy, error),
            snr_gain_db=snr(signal_energy, error) - snr(signal_energy, dirty_error),
            clean_input_change_percent_rms=100 * np.sqrt(clean_change / signal_energy),
            clean_input_flagged_modes=int(clean_flags.sum()),
            dirty_flagged_modes=int(flags.sum()),
            dirty_flagged_channels=int(flags.any(axis=-1).sum()),
            contaminated_error_energy_ratio=error / dirty_error,
            runtime_seconds=time.perf_counter() - started,
            max_solver_iterations=max(iterations),
        )
        rows.append(row)
        saved[f"k{k}_prediction"] = prediction.astype(np.float32)
        saved[f"k{k}_removed"] = removed.astype(np.float32)
        saved[f"k{k}_dirty_flags"] = flags
        saved[f"k{k}_clean_flags"] = clean_flags
        saved[f"k{k}_mode_eog_correlations"] = scores.astype(np.float32)
        print("MODE_REMOVAL_RESULT", json.dumps(row), flush=True)
    saved.update(
        raw=raw.astype(np.float32),
        clean=clean.astype(np.float32),
        eyes=eyes.astype(np.float32),
        keys=keys,
    )
    np.savez_compressed(output / "signals.npz", **saved)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(rows, indent=2))
    return rows
