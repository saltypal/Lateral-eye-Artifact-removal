"""v4 scoring metrics shared by the baseline job (account B) and the final merge (ADR-001 §5).

  per_mode_eog_corr  |corr| of each VMD stream of the OUTPUT with HEOG/VEOG, per region, eye trials vs rest
                     floor ("truly removed" = eye-trial level brought down to the rest level, not to zero)
  spike_residual     20-40 Hz power of frontal output in the 50 ms after saccade onsets (HEOG velocity),
                     relative to the same band on rest trials; reported before -> after (G5)
  higuchi            Higuchi fractal dimension (kmax 8, fixed in advance; supporting evidence only, G7)
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

import common4  # noqa: F401
from common4 import FRONTAL19, NONFRONTAL19, FS
from eog_clean.paper_methods import higuchi_dimension
from eog_clean.vmd import rolling_decompose

K, ALPHA, MAX_IT = 4, 2000, 1000
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}
AXIS = {2: 0, 3: 1, 4: 1}


def _corr(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean()
    return np.abs(a @ b) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b) + 1e-20)


def streams(x):
    """(C, T) -> (C, K+1, T) VMD modes + remainder (project solver, K=4, alpha=2000)."""
    out = np.zeros((x.shape[0], K + 1, x.shape[1]))
    for c in range(x.shape[0]):
        if np.any(x[c]):
            m, r, _ = rolling_decompose(x[c].astype(float), modes=K, alpha=ALPHA, fs=FS, max_iterations=MAX_IT)
            out[c, :K], out[c, K] = m, r
    return out


def per_mode_eog_corr(outs, eyes, cond, mask, regions=("frontal",)):
    """Median over trials of |corr(stream, EOG axis)| per region/stream; rest uses both axes."""
    rows = {"frontal": [c for c in FRONTAL19 if mask[c]], "nonfrontal": [c for c in NONFRONTAL19 if mask[c]]}
    acc = {}
    for y, e, c in zip(outs, eyes, cond):
        V = streams(y[[r for reg in regions for r in rows[reg]]])
        off = 0
        for reg in regions:
            n = len(rows[reg]); Vr = V[off:off + n]; off += n
            axes = [AXIS[c]] if c in AXIS else [0, 1]
            for ax in axes:
                key = f"{COND[int(c)]}/{'heog' if ax == 0 else 'veog'}/{reg}"
                acc.setdefault(key, []).append([float(np.mean(_corr(Vr[:, k], e[ax]))) for k in range(K + 1)])
    return {k: np.median(np.array(v), 0).tolist() for k, v in acc.items()}


def _onsets(h, thr):
    v = np.abs(np.gradient(np.convolve(h, np.ones(5) / 5, "same")))
    on = np.where((v[1:] > thr) & (v[:-1] <= thr))[0] + 1
    keep, last = [], -10 ** 9
    for o in on:
        if o - last > 40 and 20 <= o < len(h) - 12:
            keep.append(o); last = o
    return keep


def spike_residual(X, outs, eyes, cond, mask):
    """Frontal 20-40 Hz power at saccade onsets (horizontal trials) / rest-trial level, input and output."""
    sos = butter(4, [20, 40], fs=FS, btype="bandpass", output="sos")
    fr = [c for c in FRONTAL19 if mask[c]]
    rest = [i for i, c in enumerate(cond) if c == 1]
    if not rest or not fr:
        return None
    vel = np.concatenate([np.abs(np.gradient(np.convolve(eyes[i][0], np.ones(5) / 5, "same"))) for i in rest])
    thr = np.percentile(vel, 99.5)
    floor_in = np.mean([np.mean(sosfiltfilt(sos, X[i][fr]) ** 2) for i in rest])
    floor_out = np.mean([np.mean(sosfiltfilt(sos, outs[i][fr]) ** 2) for i in rest])
    pin, pout = [], []
    for i, c in enumerate(cond):
        if c != 2:
            continue
        bi, bo = sosfiltfilt(sos, X[i][fr]), sosfiltfilt(sos, outs[i][fr])
        for o in _onsets(eyes[i][0], thr):
            pin.append(np.mean(bi[:, o:o + 10] ** 2)); pout.append(np.mean(bo[:, o:o + 10] ** 2))
    if not pin:
        return None
    return dict(n_onsets=len(pin), input_ratio=float(np.mean(pin) / (floor_in + 1e-20)),
                output_ratio=float(np.mean(pout) / (floor_in + 1e-20)), output_rest_ratio=float(floor_out / (floor_in + 1e-20)))


def higuchi_rows(x, rows):
    return float(np.mean([higuchi_dimension(x[r]) for r in rows]))
