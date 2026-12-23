"""1-D total-variation denoising (Condat 2013) and GMETV (Selesnick et al. 2020).

tv1d: exact direct algorithm, Condat, IEEE SPL 20 (2013), doi:10.1109/LSP.2013.2278339.
gmetv: same iteration as src/eog_clean/paper_methods.gmetv (Selesnick, Lanza, Morigi,
Sgallari 2020, Algorithm 3, minimax-concave member B = cD, c^2 = gamma/(4 lambda)), but
with tv1d instead of the external condat_tv package. numba is used when available
(it is on Kaggle); otherwise the same code runs as plain Python.
"""

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - local fallback
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


@njit(cache=True)
def _tv1d(y, lam):
    n = y.shape[0]
    out = np.empty(n)
    if n == 0:
        return out
    k = 0
    k0 = 0
    kplus = 0
    kminus = 0
    umin = lam
    umax = -lam
    vmin = y[0] - lam
    vmax = y[0] + lam
    twolam = 2.0 * lam
    while True:
        while k == n - 1:
            if umin < 0.0:
                while True:
                    out[k0] = vmin
                    k0 += 1
                    if k0 > kminus:
                        break
                kminus = k0
                k = k0
                vmin = y[k0]
                umin = lam
                umax = vmin + umin - vmax
            elif umax > 0.0:
                while True:
                    out[k0] = vmax
                    k0 += 1
                    if k0 > kplus:
                        break
                kplus = k0
                k = k0
                vmax = y[k0]
                umax = -lam
                umin = vmax + umax - vmin
            else:
                vmin += umin / (k - k0 + 1)
                while True:
                    out[k0] = vmin
                    k0 += 1
                    if k0 > k:
                        break
                return out
        umin += y[k + 1] - vmin
        if umin < -lam:
            while True:
                out[k0] = vmin
                k0 += 1
                if k0 > kminus:
                    break
            kplus = k0
            kminus = k0
            k = k0
            vmin = y[k0]
            vmax = vmin + twolam
            umin = lam
            umax = -lam
        else:
            umax += y[k + 1] - vmax
            if umax > lam:
                while True:
                    out[k0] = vmax
                    k0 += 1
                    if k0 > kplus:
                        break
                kplus = k0
                kminus = k0
                k = k0
                vmax = y[k0]
                vmin = vmax - twolam
                umin = lam
                umax = -lam
            else:
                k += 1
                if umin >= lam:
                    kminus = k
                    vmin += (umin - lam) / (kminus - k0 + 1)
                    umin = lam
                if umax <= -lam:
                    kplus = k
                    vmax += (umax + lam) / (kplus - k0 + 1)
                    umax = -lam


def tv1d(y, lam):
    """argmin_x 0.5||y-x||^2 + lam*||Dx||_1 (exact)."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    if lam <= 0:
        return y.copy()
    return _tv1d(y, float(lam))


def _dt(v):
    """D^T v for forward differences with non-periodic boundaries."""
    return np.concatenate([-v[:1], v[:-1] - v[1:], v[-1:]])


def gmetv(y, lam, gamma=0.8, tol=1e-5, max_iter=100):
    """Non-convex (GME/minimax-concave) TV denoising with an overall convex cost."""
    if not (lam > 0 and 0 <= gamma < 1):
        raise ValueError("need lam > 0 and 0 <= gamma < 1")
    y = np.ascontiguousarray(y, dtype=np.float64)
    x = tv1d(y, lam)
    if gamma == 0:
        return x, 1
    c = gamma / (4 * lam)
    it = 0
    for it in range(1, max_iter + 1):
        g = np.diff(x)
        inner = np.sign(g) * np.maximum(np.abs(g) - 1 / c, 0)
        xn = tv1d(y + lam * c * _dt(g - inner), lam)
        rel = np.linalg.norm(xn - x) / max(np.linalg.norm(x), 1e-12)
        x = xn
        if rel < tol:
            break
    return x, it


def _tv_dual_reference(y, lam, iters=20000):
    """Slow projected-gradient dual solver, only for testing tv1d."""
    u = np.zeros(len(y) - 1)
    for _ in range(iters):
        x = y - _dt(u)
        u = np.clip(u + 0.25 * np.diff(x), -lam, lam)
    return y - _dt(u)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(20):
        y = np.cumsum(rng.standard_normal(60)) + 3 * (np.arange(60) > 30)
        lam = rng.uniform(0.1, 3)
        a, b = tv1d(y, lam), _tv_dual_reference(y, lam)
        worst = max(worst, np.max(np.abs(a - b)))
    print("tv1d vs dual reference, max abs diff over 20 cases:", worst)
    t = np.arange(1536) / 200
    step = 40 * (t > 3) - 40 * (t > 5)
    noisy = step + 8 * np.sin(2 * np.pi * 2 * t) + rng.standard_normal(1536)
    est_tv = tv1d(noisy, 30)
    est_g, it = gmetv(noisy, 30, 0.8)
    print("step height recovered: TV %.1f  GMETV %.1f (true 40), iterations %d" % (
        est_tv[800] - est_tv[300], est_g[800] - est_g[300], it))
