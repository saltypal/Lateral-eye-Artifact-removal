"""Reference-aware, float64 record metrics. Native proxies never acquire SNR."""

from __future__ import annotations
import numpy as np
from scipy.signal import welch

BANDS = ((0.5, 4), (4, 8), (8, 12), (12, 30), (30, 40))


def correlation(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    denominator = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.divide(
        (a * b).sum(-1), denominator, out=np.full_like(denominator, np.nan), where=denominator > 0
    )


def snr(reference, prediction, mask=None):
    reference = np.asarray(reference, np.float64)
    prediction = np.asarray(prediction, np.float64)
    if (
        reference.shape != prediction.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("Finite matching waveform arrays required")
    if mask is not None:
        reference = reference[np.asarray(mask, bool)]
        prediction = prediction[np.asarray(mask, bool)]
    signal = float(np.sum(reference**2))
    error = float(np.sum((prediction - reference) ** 2))
    return dict(
        signal_energy=signal,
        error_energy=error,
        snr_db=(
            float(10 * np.log10(signal / error))
            if error and signal
            else (float("inf") if signal else None)
        ),
    )


def preservation(reference, output, fs=200):
    s = np.asarray(reference, float)
    y = np.asarray(output, float)
    change = np.linalg.norm(y - s) / max(np.linalg.norm(s), np.finfo(float).tiny)
    f, ps = welch(s, fs=fs, nperseg=min(512, s.shape[-1]), axis=-1)
    _, py = welch(y, fs=fs, nperseg=min(512, y.shape[-1]), axis=-1)
    bands = []
    for low, high in BANDS:
        active = (f >= low) & (f < high)
        original = ps[:, active].sum(-1)
        changed = py[:, active].sum(-1)
        valid = (original > np.finfo(float).tiny) & (changed > 0)
        erased = (original > np.finfo(float).tiny) & (changed == 0)
        invented = (original == 0) & (changed > np.finfo(float).tiny)
        db = np.full(len(s), np.nan)
        db[valid] = 10 * np.log10(changed[valid] / original[valid])
        db[erased] = -np.inf
        db[invented] = np.inf
        defined = valid | erased | invented
        bands.append(
            dict(
                band=[low, high],
                channel_db=db.tolist(),
                worst_abs_db=float(np.max(np.abs(db[defined]))) if defined.any() else None,
            )
        )
    a = np.cov(s)
    b = np.cov(y)
    covariance = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.finfo(float).tiny))
    return dict(
        relative_rms_modification=float(change),
        bands=bands,
        covariance_error=covariance,
        target_cc=correlation(y, s).tolist(),
        neural_information_loss_percent=None,
    )


def probe_metrics(baseline, perturbed, probe):
    difference = np.asarray(perturbed, float) - np.asarray(baseline, float)
    p = np.asarray(probe, float)
    energy = float(np.sum(p * p))
    channels = (p * p).sum(-1)
    gain = float(np.sum(difference * p) / energy) if energy else None
    error = float(np.sqrt(np.sum((difference - p) ** 2) / energy)) if energy else None
    return dict(
        gain=gain,
        nrmse=error,
        passed=bool(gain is not None and 0.95 <= gain <= 1.05 and error <= 0.10),
        channel_gain=np.divide(
            (difference * p).sum(-1),
            channels,
            out=np.full_like(channels, np.nan),
            where=channels > 0,
        ).tolist(),
        channel_nrmse=np.sqrt(
            np.divide(
                ((difference - p) ** 2).sum(-1),
                channels,
                out=np.full_like(channels, np.nan),
                where=channels > 0,
            )
        ).tolist(),
    )


def gate(rows):
    """All records must pass; missing coverage is a failure, not a zero error."""
    def within(value, lower, upper):
        return bool(
            isinstance(value, (int, float, np.number))
            and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value)
            and lower <= value <= upper
        )

    if not rows:
        return False
    for row in rows:
        p = row.get("preservation")
        if not isinstance(p, dict):
            return False
        if not (
            within(p.get("relative_rms_modification"), 0, 0.01)
            and within(p.get("covariance_error"), 0, 0.02)
        ):
            return False
        bands = p.get("bands")
        if not isinstance(bands, (list, tuple)) or len(bands) < 4:
            return False
        if any(
            not isinstance(bands[i], dict)
            or not within(bands[i].get("worst_abs_db"), 0, 0.5)
            for i in (2, 3)
        ):
            return False
        probes = row.get("probes")
        if not probes or any(
            not isinstance(probe, dict)
            or probe.get("passed") is not True
            or not within(probe.get("gain"), 0.95, 1.05)
            or not within(probe.get("nrmse"), 0, 0.10)
            for probe in probes
        ):
            return False
        # Comparator is identity on preservation input; its clean correlation is one.
        try:
            cc = np.asarray(p.get("target_cc"), float)
        except (ValueError, TypeError):
            return False
        if (
            cc.ndim != 1
            or cc.size == 0
            or not np.isfinite(cc).all()
            or np.any(1 - cc > 0.005)
            or np.any(cc > 1 + 1e-12)
        ):
            return False
    return True
