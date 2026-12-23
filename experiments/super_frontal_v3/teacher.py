"""VMD-RASR teacher: regional ASR inside VMD's low modes + GMETV refinement + confidence.

EEG only. For every region (frontal / non-frontal) and every stream (0 = broadband signal,
1 = VMD mode 1, 2 = VMD mode 2) a SEPARATE ASR model is fitted on calibration data of that
region only and applied only to that region's channels. Regions never mix.

ASR backend: meegkit (port of EEGLAB clean_rawdata). meegkit computes ONE covariance per
transform() call, so a window is fed in short chunks (default 25 samples) with a 0.5 s
covariance memory; this reproduces EEGLAB's time-local decisions. A fresh copy of the
fitted model is used for every independent window.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

from tv import gmetv

warnings.filterwarnings("ignore")


def _quiet_geometric_median():
    """meegkit prints a line every time its geometric median stops at 500 iterations;
    silence that print (the result is used as is, exactly as meegkit does)."""
    import contextlib
    import io

    try:
        import meegkit.asr as mk
        import meegkit.utils.asr as mku
    except Exception:
        return
    original = mku.geometric_median
    if getattr(original, "_quiet", False):
        return

    def quiet(*args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return original(*args, **kwargs)

    quiet._quiet = True
    mku.geometric_median = quiet
    mk.geometric_median = quiet


_quiet_geometric_median()


FIT_STEPS = [0.01, 0.01]   # EEGLAB default; smoke tests may coarsen


def robust_sigma(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) + 1e-12


def calibrate(X, fs=200, win_len=0.5, win_overlap=0.66, blocksize=100, use_clean_windows=True):
    """EEGLAB/meegkit ASR calibration, computed ONCE so thresholds for any cutoff can be
    derived without refitting (T = diag(mu + cutoff*sig) V')."""
    from scipy import linalg
    from meegkit import asr as mk

    X = np.asarray(X, float)
    status = "all_data"
    Xc = X
    if use_clean_windows:
        try:
            Xc_, _ = mk.clean_windows(X, sfreq=fs, win_len=win_len, win_overlap=win_overlap,
                                      max_bad_chans=0.3, min_clean_fraction=0.25,
                                      max_dropout_fraction=0.1)
            if Xc_.shape[1] >= int(6 * win_len * fs):
                Xc, status = Xc_, "clean_windows"
        except Exception:
            pass
    nc, ns = Xc.shape
    Xf, _ = mk.yulewalk_filter(Xc, fs, ab=None)
    N = int(mk._round_half_away(win_len * fs))
    U = mk.block_covariance(Xf, window=blocksize, overlap=win_overlap, estimator="scm")
    Uavg = mk.geometric_median(U.reshape((-1, nc * nc))).reshape((nc, nc))
    M = mk._psd_sqrtm(Uavg)
    D, Vtmp = linalg.eigh(M)
    V = Vtmp[:, np.argsort(D)]
    xsq = (V.T @ Xf) ** 2
    offsets = mk._rms_window_offsets(ns, N, win_overlap)
    csum = np.zeros((nc, ns + 1))
    np.cumsum(xsq, axis=1, out=csum[:, 1:])
    rms = np.sqrt((csum[:, offsets + N] - csum[:, offsets]) / N)
    mu, sig = np.zeros(nc), np.zeros(nc)
    for i in range(nc):
        mu[i], sig[i], _, _ = mk.fit_eeg_distribution(rms[i], 0.25, 0.1, step_sizes=FIT_STEPS)
    return dict(M=M, V=V, mu=mu, sig=sig, status=status, win_len=win_len, retained=int(ns))


class BlockASR:
    """One ASR model for one (region, stream) block at one cutoff, from a calibration."""

    def __init__(self, cal, cutoff, fs=200, chunk=25, memory=None):
        from meegkit.asr import ASR

        self.cutoff, self.chunk, self.status = cutoff, chunk, cal["status"] if cal else "failed"
        self.model = None
        if cal is None:
            return
        memory = int(cal["win_len"] * fs) if memory is None else memory
        m = ASR(sfreq=fs, cutoff=float(cutoff), win_len=cal["win_len"], memory=memory, method="euclid")
        m.state_ = dict(M=cal["M"], T=np.diag(cal["mu"] + cutoff * cal["sig"]) @ cal["V"].T, R=None)
        m._fitted = True
        self.model = m

    def transform(self, X):
        X = np.asarray(X, float)
        if self.model is None:
            return X.copy()
        m = copy.deepcopy(self.model)
        # Prime the IIR filter state and covariance memory on the time-reversed start of
        # the window (same covariance as the start), so the first chunks carry no start-up
        # transient. Outputs of the priming pass are discarded.
        prime = min(X.shape[1] - 1, 2 * self.model.memory)
        Xp = X[:, prime:0:-1]
        for i in range(0, Xp.shape[1], self.chunk):
            m.transform(Xp[:, i:i + self.chunk])
        out = [m.transform(X[:, i:i + self.chunk]) for i in range(0, X.shape[1], self.chunk)]
        out = np.concatenate(out, axis=1)
        if not np.isfinite(out).all():
            return X.copy()
        return out


WIN_LEN = {0: 0.5, 1: 1.0, 2: 0.5}   # stream -> ASR window (s); mode 1 (~1 Hz) needs >= 1 cycle


def fit_blocks(calib, regions, specs, fs=200, win_len=None, chunk=25):
    """calib: (C, S, T) streams; specs: iterable of (region, stream, cutoff).
    One calibration per (region, stream); one BlockASR per cutoff.
    Returns ({(region, stream, cutoff): BlockASR}, {(region, stream): status})."""
    win_len = win_len or WIN_LEN
    cals, blocks = {}, {}
    for region, stream, cutoff in specs:
        rows = regions[region]
        if cutoff is None or len(rows) < 2:
            continue
        if (region, stream) not in cals:
            try:
                cals[(region, stream)] = calibrate(calib[rows, stream], fs, win_len[stream])
            except Exception:
                cals[(region, stream)] = None
        blocks[(region, stream, cutoff)] = BlockASR(cals[(region, stream)], cutoff, fs, chunk)
    status = {k: (v["status"] if v else "failed") for k, v in cals.items()}
    return blocks, status


def block_removals(window, regions, blocks):
    """window: (C, S, T) streams. Returns {(region, stream, cutoff): (rows, removal)}."""
    out = {}
    for (region, stream, cutoff), b in blocks.items():
        rows = regions[region]
        X = window[rows, stream].astype(float)
        out[(region, stream, cutoff)] = X - b.transform(X)
    return out


def assemble(removals, regions, cfg, C, T, n_streams=3):
    """Combine block removals into a (C, n_streams, T) removal for one configuration.
    cfg['cut'] maps (region, stream) -> cutoff or None; cfg['strength'] maps region -> s."""
    d = np.zeros((C, n_streams, T))
    for (region, stream), cutoff in cfg["cut"].items():
        if cutoff is None:
            continue
        key = (region, stream, cutoff)
        if key not in removals:
            continue
        rows = regions[region]
        d[rows, stream] += cfg.get("strength", {}).get(region, 1.0) * removals[key]
    return d


def refine(d, sigma, lam0, gamma=0.8, streams=(1, 2), tiny=1e-9, cache=None, cache_key=None):
    """GMETV on each channel's removal in the mode streams; returns refined copy.
    sigma: (C, S) robust calibration level of each stream. cache: optional dict."""
    if lam0 <= 0:
        return d.copy()
    out = d.copy()
    for s in streams:
        for c in range(d.shape[0]):
            v = d[c, s]
            if np.sqrt(np.mean(v**2)) < tiny * (sigma[c, s] + 1e-12) or not np.any(v):
                continue
            key = None if cache is None else (cache_key, c, s, lam0)
            if key is not None and key in cache:
                out[c, s] = cache[key]
                continue
            a, _ = gmetv(v, lam0 * sigma[c, s], gamma)
            out[c, s] = a
            if key is not None:
                cache[key] = a
    return out


def ocular_basis(artifacts, rank=3, max_samples=400000, seed=0):
    """Top singular vectors of TRAINING artifact topographies (C, N) -> (C, rank)."""
    A = np.asarray(artifacts, float)
    if A.shape[1] > max_samples:
        idx = np.random.default_rng(seed).choice(A.shape[1], max_samples, replace=False)
        A = A[:, idx]
    U, _, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, :rank]


def confidence(d_raw, d_ref, sigma, basis, mask, block=100, smooth=50):
    """kappa (C, T) in [0,1] = activity x ocular plausibility x shape plausibility."""
    C, _, T = d_ref.shape
    tot_ref = d_ref.sum(1)
    tot_raw = d_raw.sum(1)
    lvl = np.sqrt((sigma[:, 1:] ** 2).sum(1))[:, None] + 1e-12
    kern = np.ones(smooth) / smooth
    rms = np.sqrt(np.maximum(np.apply_along_axis(lambda v: np.convolve(v, kern, "same"), 1, tot_ref**2), 0))
    act = np.clip(rms / (3 * lvl), 0, 1)
    shape = np.ones(C)
    e_raw = (tot_raw**2).sum(1)
    ok = e_raw > 1e-20
    shape[ok] = np.clip((tot_ref[ok] ** 2).sum(1) / e_raw[ok], 0, 1)
    rows = np.where(mask)[0]
    Q, _ = np.linalg.qr(basis[rows])
    plaus = np.zeros(T)
    for b0 in range(0, T, block):
        R = tot_ref[rows, b0:b0 + block]
        if np.sum(R**2) < 1e-20:
            continue
        u = np.linalg.svd(R, full_matrices=False)[0][:, 0]
        plaus[b0:b0 + block] = float(np.sum((Q.T @ u) ** 2))
    kappa = act * shape[:, None] * plaus[None, :]
    kappa[~np.asarray(mask, bool)] = 0
    return kappa.astype(np.float32)


def streams_from_vmd(vmd, signal):
    """(C, K+1, T) VMD + (C, T) signal -> (C, 3, T): [broadband, mode1, mode2]."""
    return np.stack([np.asarray(signal, float), vmd[:, 0].astype(float), vmd[:, 1].astype(float)], 1)


def teacher_config(cF1, cP1, c2, lam0, cF2=None, cP2=None, strength=None):
    """VMD-RASR configuration: separate cutoffs per region and mode."""
    return dict(domain="mode", regional=True, lam0=lam0,
                cut={("frontal", 1): cF1, ("nonfrontal", 1): cP1,
                     ("frontal", 2): c2 if cF2 is None else cF2,
                     ("nonfrontal", 2): c2 if cP2 is None else cP2},
                strength=strength or {"frontal": 1.0, "nonfrontal": 1.0})
