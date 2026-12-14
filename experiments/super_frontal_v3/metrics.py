"""Super Frontal v3 metric suite (EEG ocular-artifact removal).

One file, numpy/scipy only (sklearn optional for decodability). Every metric used in the
paper is defined here so Klados, OSF-SemiSim and OSF-real are scored identically.

Groups
  A  reconstruction vs ground truth        snr_db, rrmse_t, rrmse_f, cc, mae
  B  artifact-vs-neural error decomposition decompose / neural_loss_report
     (BSS-Eval style, Vincent et al. 2006): output = g*clean + e_interf + e_artif
        g         neural retention along the clean signal (1 = all brain signal kept)
        NL%       neural loss = 100*(1-g), overall and per band (delta..gamma)
        e_interf  part of the output explained by (lagged) EOG beyond the clean part
                  = residual ocular artifact            -> SIR
        e_artif   everything else = distortion the method added -> SAR
     EOG is used here ONLY to score; no method sees it at inference.
  C  preservation tests                     clean_input_change, probe_retention, cov_distance
  D  spectral fidelity                      band_power_error_db, log_spectral_distance, band_coherence
  E  real data without ground truth          eog_abs_corr, waveform_change, eye_decodability
  H  statistics                             wilcoxon_holm, bootstrap_ci, cliffs_delta

Shapes: signals are (..., T) arrays; channel/window axes are pooled by summing energies
(never by averaging dB values). Run `python metrics.py` for the self-test.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, coherence, sosfiltfilt, welch

FS = 200
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
EPS = 1e-20


def bandpass(x, lo, hi, fs=FS, order=4):
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float), axis=-1)


def _rows(x):
    x = np.asarray(x, float)
    return x.reshape(-1, x.shape[-1])


def _db(num, den):
    return float(10 * np.log10((num + EPS) / (den + EPS)))


# ----------------------------------------------------------------------------- A
def snr_db(out, clean):
    """Pooled reconstruction SNR: 10 log10(sum clean^2 / sum (out-clean)^2)."""
    out, clean = np.asarray(out, float), np.asarray(clean, float)
    return _db((clean**2).sum(), ((out - clean) ** 2).sum())


def rrmse_t(out, clean):
    """EEGdenoiseNet convention: RMS(out-clean)/RMS(clean) per row, averaged."""
    o, c = _rows(out), _rows(clean)
    return float(np.mean(np.sqrt(((o - c) ** 2).mean(-1)) / np.sqrt((c**2).mean(-1) + EPS)))


def rrmse_f(out, clean, fs=FS, nperseg=256):
    """Same on Welch PSDs (1-40 Hz)."""
    o, c = _rows(out), _rows(clean)
    f, po = welch(o, fs, nperseg=min(nperseg, o.shape[-1]), axis=-1)
    _, pc = welch(c, fs, nperseg=min(nperseg, c.shape[-1]), axis=-1)
    k = (f >= 0.5) & (f <= 40)
    po, pc = po[:, k], pc[:, k]
    return float(np.mean(np.sqrt(((po - pc) ** 2).mean(-1)) / np.sqrt((pc**2).mean(-1) + EPS)))


def cc(out, clean):
    """Mean Pearson correlation per row."""
    o, c = _rows(out), _rows(clean)
    o = o - o.mean(-1, keepdims=True)
    c = c - c.mean(-1, keepdims=True)
    r = (o * c).sum(-1) / (np.linalg.norm(o, axis=-1) * np.linalg.norm(c, axis=-1) + EPS)
    return float(np.mean(r))


def mae(out, clean):
    return float(np.mean(np.abs(np.asarray(out, float) - np.asarray(clean, float))))


# ----------------------------------------------------------------------------- B
def lagged(ref, lags):
    """(R, T) -> (R*(2*lags+1), T) zero-padded shifted copies (allowed EOG filtering)."""
    ref = np.atleast_2d(np.asarray(ref, float))
    R, T = ref.shape
    out = []
    for r in range(R):
        for s in range(-lags, lags + 1):
            v = np.zeros(T)
            if s >= 0:
                v[s:] = ref[r, : T - s]
            else:
                v[:s] = ref[r, -s:]
            out.append(v)
    return np.stack(out)


def decompose(out, clean, eog, lags=5):
    """BSS-Eval decomposition of one row: out = s_target + e_interf + e_artif.

    s_target = projection of out onto clean (gain only: filtering the brain signal is
    counted as distortion, which is the strict choice for 'neural loss').
    e_interf = projection onto span(clean, lagged EOG) minus s_target (residual ocular).
    e_artif  = remainder (added distortion / over-cleaning that is not ocular).
    Returns g and the three energies.
    """
    out, clean = np.asarray(out, float), np.asarray(clean, float)
    ss = clean @ clean + EPS
    g = (out @ clean) / ss
    s_t = g * clean
    A = np.vstack([clean[None], lagged(eog, lags)])
    coef, *_ = np.linalg.lstsq(A.T, out, rcond=None)
    p_all = A.T @ coef
    e_i = p_all - s_t
    e_a = out - p_all
    return dict(
        g=float(g),
        target=float(s_t @ s_t),
        interf=float(e_i @ e_i),
        artif=float(e_a @ e_a),
        target_plus_interf=float((s_t + e_i) @ (s_t + e_i)),
        clean=float(ss),
        cross=float(out @ clean),
    )


def _pool(parts):
    tot = {k: sum(p[k] for p in parts) for k in parts[0] if k != "g"}
    g = tot["cross"] / tot["clean"]
    return dict(
        g=float(g),
        neural_loss_pct=float(100 * (1 - g)),
        SDR=_db(tot["target"], tot["interf"] + tot["artif"]),
        SIR=_db(tot["target"], tot["interf"]),
        SAR=_db(tot["target_plus_interf"], tot["artif"]),
        distortion_ratio=float(tot["artif"] / tot["clean"]),
    )


def neural_loss_report(out, clean, eog, fs=FS, lags=5, bands=BANDS):
    """Pooled decomposition, broadband and per band.

    out, clean: (W, C, T) or (C, T); eog: (W, R, T) or (R, T) aligned with them.
    Concatenate a record's windows along T before calling if you want record-level
    projections (more samples per regressor; lower chance-fit floor).
    """
    out, clean = np.asarray(out, float), np.asarray(clean, float)
    if out.ndim == 2:
        out, clean, eog = out[None], clean[None], np.asarray(eog, float)[None]
    eog = np.asarray(eog, float)
    report = {}
    views = {"broadband": (out, clean, eog)}
    for b, (lo, hi) in bands.items():
        views[b] = (bandpass(out, lo, hi, fs), bandpass(clean, lo, hi, fs), bandpass(eog, lo, hi, fs))
    for name, (o, c, e) in views.items():
        parts = [decompose(o[w, ch], c[w, ch], e[w], lags) for w in range(o.shape[0]) for ch in range(o.shape[1])]
        report[name] = _pool(parts)
    return report


def artifact_residual_ratio(out, clean, dirty):
    """Fraction of the true artifact energy left: sum((out-clean) . a)^+ / sum a^2 is not
    used; we report the simple projection of the error on the true artifact a = dirty-clean."""
    e = np.asarray(out, float) - np.asarray(clean, float)
    a = np.asarray(dirty, float) - np.asarray(clean, float)
    e, a = _rows(e), _rows(a)
    beta = (e * a).sum(-1) / ((a * a).sum(-1) + EPS)
    return float(np.sum((beta[:, None] * a) ** 2) / (np.sum(a**2) + EPS))


# ----------------------------------------------------------------------------- C
def clean_input_change(f_clean, clean, fs=FS, bands=BANDS):
    """Feed clean EEG through the method: relative change overall and per band (0 = untouched)."""
    f_clean, clean = np.asarray(f_clean, float), np.asarray(clean, float)
    d = f_clean - clean
    res = {"broadband": float(np.sqrt((d**2).sum() / ((clean**2).sum() + EPS)))}
    for b, (lo, hi) in bands.items():
        db, cb = bandpass(d, lo, hi, fs), bandpass(clean, lo, hi, fs)
        res[b] = float(np.sqrt((db**2).sum() / ((cb**2).sum() + EPS)))
    return res


def probe_retention(out_with_probe, out_base, probe):
    """Known small signal p added to the input must survive: (F(x+p)-F(x)) ~ p."""
    d = np.asarray(out_with_probe, float) - np.asarray(out_base, float)
    p = np.asarray(probe, float)
    gain = float((d * p).sum() / ((p * p).sum() + EPS))
    nrmse = float(np.sqrt(((d - p) ** 2).sum() / ((p * p).sum() + EPS)))
    return dict(gain=gain, nrmse=nrmse)


def cov_distance(out, clean):
    """Spatial structure: affine-invariant Riemannian distance and relative Frobenius
    distance between channel covariances. out, clean: (C, T) or (W, C, T) (pooled)."""
    o = np.asarray(out, float)
    c = np.asarray(clean, float)
    if o.ndim == 3:
        o = np.concatenate(list(o), -1)
        c = np.concatenate(list(c), -1)
    Co, Cc = np.cov(o), np.cov(c)
    w, V = np.linalg.eigh(Cc)
    w = np.maximum(w, 1e-12 * w.max())
    isq = V @ np.diag(w**-0.5) @ V.T
    ev = np.linalg.eigvalsh(isq @ Co @ isq)
    ev = np.maximum(ev, 1e-12)
    return dict(
        riemann=float(np.sqrt(np.sum(np.log(ev) ** 2))),
        rel_frobenius=float(np.linalg.norm(Co - Cc) / (np.linalg.norm(Cc) + EPS)),
    )


# ----------------------------------------------------------------------------- D
def _psd(x, fs=FS, nperseg=256):
    x = _rows(x)
    return welch(x, fs, nperseg=min(nperseg, x.shape[-1]), axis=-1)


def band_power_error_db(out, clean, fs=FS, bands=BANDS):
    """Mean absolute band-power error in dB per band (rows averaged)."""
    f, po = _psd(out, fs)
    _, pc = _psd(clean, fs)
    res = {}
    for b, (lo, hi) in bands.items():
        k = (f >= lo) & (f < hi)
        res[b] = float(np.mean(np.abs(10 * np.log10((po[:, k].sum(-1) + EPS) / (pc[:, k].sum(-1) + EPS)))))
    return res


def log_spectral_distance(out, clean, fs=FS):
    f, po = _psd(out, fs)
    _, pc = _psd(clean, fs)
    k = (f >= 0.5) & (f <= 40)
    d = 10 * np.log10((po[:, k] + EPS) / (pc[:, k] + EPS))
    return float(np.mean(np.sqrt((d**2).mean(-1))))


def band_coherence(out, clean, fs=FS, bands=BANDS, nperseg=256):
    o, c = _rows(out), _rows(clean)
    f, msc = coherence(o, c, fs=fs, nperseg=min(nperseg, o.shape[-1]), axis=-1)
    return {b: float(np.mean(msc[:, (f >= lo) & (f < hi)])) for b, (lo, hi) in bands.items()}


# ----------------------------------------------------------------------------- E
def eog_abs_corr(out, eog_ref):
    """|corr(channel, EOG)| per row of out (C, T) against one EOG trace (T,)."""
    x = _rows(out)
    x = x - x.mean(-1, keepdims=True)
    e = np.asarray(eog_ref, float) - np.mean(eog_ref)
    return np.abs(x @ e) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(e) + EPS)


def waveform_change(out, inp):
    """||out - in|| / ||in|| (OSF rest-trial preservation proxy)."""
    out, inp = np.asarray(out, float), np.asarray(inp, float)
    return float(np.sqrt(((out - inp) ** 2).sum() / ((inp**2).sum() + EPS)))


def eye_decodability(features, labels, groups=None, folds=5, seed=0):
    """Cross-validated LDA accuracy for eye-movement class from cleaned EEG features.
    Lower = less ocular information left (chance = 1/n_classes). Needs scikit-learn."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

    cv = GroupKFold(folds) if groups is not None else StratifiedKFold(folds, shuffle=True, random_state=seed)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return float(np.mean(cross_val_score(lda, features, labels, cv=cv, groups=groups)))


# ----------------------------------------------------------------------------- H
def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a[:, None] - b[None, :]
    return float(((diff > 0).sum() - (diff < 0).sum()) / diff.size)


def bootstrap_ci(diff, n=10000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, float)
    means = rng.choice(diff, (n, len(diff)), replace=True).mean(-1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_holm(scores, reference):
    """scores: {method: per-unit array}; paired Wilcoxon of each method vs `reference`,
    Holm-corrected. Units = recordings (Klados) or participants (OSF)."""
    from scipy.stats import wilcoxon

    ref = np.asarray(scores[reference], float)
    rows = []
    for name, v in scores.items():
        if name == reference:
            continue
        v = np.asarray(v, float)
        p = float(wilcoxon(v, ref).pvalue) if np.any(v != ref) else 1.0
        rows.append(dict(method=name, median_diff=float(np.median(v - ref)), p=p,
                         ci=bootstrap_ci(v - ref), cliffs=cliffs_delta(v, ref)))
    rows.sort(key=lambda r: r["p"])
    m = len(rows)
    running = 0.0
    for i, r in enumerate(rows):
        running = max(running, min(1.0, (m - i) * r["p"]))
        r["p_holm"] = running
    return rows


# ----------------------------------------------------------------------------- self-test
def _selftest(seed=0):
    """Synthetic sanity check: the decomposition must separate residual artifact from
    neural loss. Prints one row per toy 'method'."""
    rng = np.random.default_rng(seed)
    fs, T, C = FS, 3072, 6
    t = np.arange(T) / fs
    clean = np.stack([
        8 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6)) * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * t))
        + 5 * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 6))
        + 6 * np.sin(2 * np.pi * 2 * t + rng.uniform(0, 6))
        + 3 * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6))
        + 2 * rng.standard_normal(T)
        for _ in range(C)
    ])
    heog = np.zeros(T)
    for k in range(4):  # saccade steps, high-passed shape
        heog[600 + 700 * k:] += (-1) ** k * 60
    heog = bandpass(heog, 0.5, 40, fs)
    veog = np.zeros(T)
    for c0 in [300, 1300, 2400]:  # blinks
        veog += 150 * np.exp(-0.5 * ((np.arange(T) - c0) / 25) ** 2)
    eog = np.stack([heog, veog])
    B = np.array([[0.6, 0.5], [-0.6, 0.5], [0.3, 0.2], [-0.3, 0.2], [0.05, 0.05], [-0.05, 0.05]])
    dirty = clean + B @ eog
    low = bandpass(dirty, 0.5, 4, fs)
    toys = {
        "perfect": clean,
        "raw (no cleaning)": dirty,
        "half artifact left": clean + 0.5 * (B @ eog),
        "over-clean (70% brain kept)": 0.7 * clean,
        "delete <4 Hz band (mode deletion)": dirty - low,
    }
    print(f"{'toy method':36s} {'SNR':>6s} {'SIR':>6s} {'SAR':>6s} {'NL%':>6s} {'NLd%':>6s} {'NLa%':>6s}")
    for name, out in toys.items():
        r = neural_loss_report(out, clean, eog, fs)
        print(f"{name:36s} {snr_db(out, clean):6.1f} {r['broadband']['SIR']:6.1f} {r['broadband']['SAR']:6.1f} "
              f"{r['broadband']['neural_loss_pct']:6.1f} {r['delta']['neural_loss_pct']:6.1f} {r['alpha']['neural_loss_pct']:6.1f}")
    return toys


if __name__ == "__main__":
    _selftest()
