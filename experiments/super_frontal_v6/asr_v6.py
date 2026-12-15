"""asrpy wrapper (ADR-005 §6): vendored asrpy 0.0.8 (numpy-2 fix only), all present channels, cutoff 10 by default."""
import numpy as np

from common6 import FS

MIN_CAL_S = 60
BLOCK = 100                  # asrpy default blocksize


def calibrate(cal, cutoff=10):
    """cal (C, T) calibration samples (calm, concatenated)."""
    from asrpy import asr_calibrate
    cal = np.asarray(cal, float)
    cal = cal[:, : cal.shape[-1] // BLOCK * BLOCK]       # asrpy's block_covariance needs a multiple of its blocksize
    return asr_calibrate(cal, FS, cutoff=cutoff, blocksize=BLOCK)


def process(x, MT):
    """x (C, T) -> ASR(x) (C, T). asrpy's output lags its input by the 0.25 s look-ahead (checked: 50 samples), so
    the end is reflect-padded by 0.25 s and the output shifted back. (v5's wrapper kept y[:, :T], i.e. 0.25 s late.)"""
    from asrpy import asr_process
    M, T = MT
    P = int(round(0.25 * FS))
    n = x.shape[-1]
    y = asr_process(np.pad(np.asarray(x, float), ((0, 0), (0, P)), mode="reflect").copy(), FS, M, T)
    return y[:, P:P + n].astype(np.float32)


def quiet_concat(x, quiet, rows, min_run=FS // 2):
    """Concatenate quiet stretches (>= 0.5 s) of trials x (N,19,T) given bool quiet (N,T); returns (len(rows), L)."""
    from scipy.ndimage import label
    pieces = []
    for xi, qi in zip(x, quiet):
        lab, n = label(qi)
        for j in range(1, n + 1):
            idx = np.where(lab == j)[0]
            if len(idx) >= min_run:
                pieces.append(xi[rows][:, idx])
    return np.concatenate(pieces, -1) if pieces else np.zeros((len(rows), 0))
