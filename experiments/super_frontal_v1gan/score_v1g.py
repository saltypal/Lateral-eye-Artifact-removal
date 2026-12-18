"""Metrics (numpy), identical for every method.

Higuchi fractal dimension (k_max 10): Klados |HFD(s_hat) - HFD(s)|, OSF rest |HFD(s_hat) - HFD(x)|.
Klados (ground truth), frontal channels, per window and channel, then channel-first mean, then mean per recording:
  SNR = 10 log10(sum s^2 / sum (s_hat - s)^2), RRMSE = rms(s_hat - s) / rms(s), CC = Pearson(s_hat, s),
  band error = |10 log10 P_b(s_hat) / P_b(s)| for delta, theta, alpha, beta, gamma (neural preservation).
OSF (no ground truth), frontal channels present, evaluation EOG (HEOG for horizontal, VEOG for vertical and blink):
  |corr| of the output with the EOG (lower = less eye left), RF = sum |cov(s_hat, e)| / sum |cov(x, e)|,
  rest change = rms(s_hat - x) / rms(x) on rest windows, alpha/beta (8-30 Hz) power change in dB.
Everything is averaged per participant first, then over participants.
"""
import numpy as np

FS = 200
BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 40))


def band_power(x):
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    P = np.abs(np.fft.rfft(x - x.mean(-1, keepdims=True), axis=-1)) ** 2
    return {b: P[..., (f >= lo) & (f < hi)].mean(-1) for b, (lo, hi) in BANDS.items()}


def higuchi(x, kmax=10):
    """Higuchi fractal dimension of each row of x (..., T)."""
    x = np.asarray(x, float)
    T = x.shape[-1]
    ks = np.arange(1, kmax + 1)
    lk = []
    for k in ks:
        Lm = []
        for m in range(k):
            idx = np.arange(m, T, k)
            n = len(idx) - 1
            Lm.append(np.abs(np.diff(x[..., idx], axis=-1)).sum(-1) * (T - 1) / (n * k) / k)
        lk.append(np.mean(Lm, 0))
    lk = np.log(np.stack(lk, -1) + 1e-20)
    A = np.vstack([np.log(1 / ks), np.ones(kmax)]).T
    return np.linalg.lstsq(A, lk.reshape(-1, kmax).T, rcond=None)[0][0].reshape(x.shape[:-1])


def _corr(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1) + 1e-20)


def klados(clean, s, x, mask, rec):
    """arrays (W,7,T), mask (W,7), rec (W,) -> dict of means and per-recording values."""
    m = mask.astype(bool)
    snr = 10 * np.log10((s ** 2).sum(-1) / (((clean - s) ** 2).sum(-1) + 1e-20) + 1e-20)
    snr_in = 10 * np.log10((s ** 2).sum(-1) / (((x - s) ** 2).sum(-1) + 1e-20) + 1e-20)
    rr = np.sqrt(((clean - s) ** 2).mean(-1)) / np.sqrt((s ** 2).mean(-1) + 1e-20)
    cc = _corr(clean, s)
    Pc, Ps = band_power(clean), band_power(s)
    be = {b: np.abs(10 * np.log10((Pc[b] + 1e-20) / (Ps[b] + 1e-20))) for b in BANDS}
    hfd = np.abs(higuchi(clean) - higuchi(s))
    def cf(v):
        return np.array([v[w][m[w]].mean() for w in range(len(v))])
    per = dict(snr=cf(snr), snr_in=cf(snr_in), rrmse=cf(rr), cc=cf(cc), hfd_dev=cf(hfd), **{f"band_{b}": cf(be[b]) for b in BANDS})
    recs = np.unique(rec)
    by_rec = {k: [float(v[rec == r].mean()) for r in recs] for k, v in per.items()}
    out = {k: float(np.mean(v)) for k, v in by_rec.items()}
    out["band_mean"] = float(np.mean([out[f"band_{b}"] for b in BANDS]))
    out["per_recording"] = dict(recs=[int(r) for r in recs], **by_rec)
    return out


def osf(clean, x, eev, cond, mask, part):
    m = mask.astype(bool)
    d = np.where(cond == 2, 0, 1)
    e = eev[np.arange(len(eev)), d]                         # (W,T)
    c_out = np.abs(_corr(clean, e[:, None]))                # (W,7)
    c_in = np.abs(_corr(x, e[:, None]))
    def cov(a):
        return np.abs(((a - a.mean(-1, keepdims=True)) * (e - e.mean(-1, keepdims=True))[:, None]).mean(-1))
    rf_num, rf_den = cov(clean), cov(x)
    rest_ch = np.sqrt(((clean - x) ** 2).sum(-1)) / np.sqrt((x ** 2).sum(-1) + 1e-20)
    Pc, Px = band_power(clean), band_power(x)
    ab = lambda P: P["alpha"] * 5 + P["beta"] * 17      # noqa: E731  (8-30 Hz power, width weighted)
    abd = np.abs(10 * np.log10((ab(Pc) + 1e-20) / (ab(Px) + 1e-20)))
    hfd = np.abs(higuchi(clean) - higuchi(x))
    rc = {a: (np.abs(_corr(clean, eev[:, i][:, None])), np.abs(_corr(x, eev[:, i][:, None]))) for i, a in enumerate("HV")}
    rows = {}
    for w in range(len(x)):
        c = int(cond[w]); mm = m[w]
        r = rows.setdefault(part[w], {})
        if c == 1:
            r.setdefault("rest_change", []).append(float(np.sqrt((((clean[w] - x[w]) ** 2)[mm]).sum() / ((x[w] ** 2)[mm].sum() + 1e-20))))
            r.setdefault("rest_ab_db", []).append(float(abd[w][mm].mean()))
            r.setdefault("rest_hfd", []).append(float(hfd[w][mm].mean()))
            for a, (co, ci) in rc.items():                  # rest-trial EOG correlation (eye drift at rest)
                r.setdefault(f"rest_corr_{a}", []).append(float(co[w][mm].mean()))
                r.setdefault(f"rest_raw_{a}", []).append(float(ci[w][mm].mean()))
            r.setdefault("rest_corr_max", []).append(float(np.maximum(rc["H"][0][w], rc["V"][0][w])[mm].mean()))
            r.setdefault("rest_raw_max", []).append(float(np.maximum(rc["H"][1][w], rc["V"][1][w])[mm].mean()))
        else:
            name = {2: "H", 3: "V", 4: "B"}[c]
            r.setdefault(f"corr_{name}", []).append(float(c_out[w][mm].mean()))
            r.setdefault(f"raw_{name}", []).append(float(c_in[w][mm].mean()))
            r.setdefault("rf", []).append(float(rf_num[w][mm].sum() / (rf_den[w][mm].sum() + 1e-20)))
            r.setdefault("eye_ab_db", []).append(float(abd[w][mm].mean()))
    parts = sorted(rows)
    keys = sorted({k for r in rows.values() for k in r})
    by_part = {k: [float(np.mean(rows[p][k])) if k in rows[p] else float("nan") for p in parts] for k in keys}
    out = {k: float(np.nanmean(v)) for k, v in by_part.items()}
    out["rest_change_median_window"] = float(np.median([v for p in parts for v in rows[p].get("rest_change", [])] or [np.nan]))
    out["per_participant"] = dict(participants=list(parts), **by_part)
    return out
