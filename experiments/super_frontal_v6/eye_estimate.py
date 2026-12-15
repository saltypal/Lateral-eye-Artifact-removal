"""EEG-only eye estimate (ADR-005 §5.2): v5 SF-Linear, unchanged, cross-fitted on session halves.

OSF: fitted on block 1, applied to block 2 and vice versa (no block labels: chronological halves of the trials).
Klados / physics mixtures (27 s): fitted on the recording itself (as v5).
"""
import numpy as np

from common6 import NAMES19
from sf_linear import SFLinear


def fit(pieces, mask):
    rows = np.where(mask)[0]
    return SFLinear([NAMES19[r] for r in rows]).fit([p[rows] for p in pieces]), rows


def apply(model, rows, x):
    """x (19, T) -> e (2, T) virtual eye sources, A (19, 2) patterns (zero on absent rows)."""
    e = model._sources(np.asarray(x, float)[rows]).astype(np.float32)
    A = np.zeros((19, 2), np.float32)
    A[rows] = model.A
    return e, A


def halves(cond, block):
    """Half index per trial (0/1) and the policy used."""
    b = np.asarray(block)
    if {1, 2}.issubset(set(b.tolist())):
        return (b == 2).astype(int), "block 1 <-> block 2"
    n = len(cond)
    return (np.arange(n) >= n // 2).astype(int), "chronological halves"


def crossfit_models(x, mask, half):
    """One SF-Linear per half, each fitted on the OTHER half's trials: models[h] is applied to trials of half h."""
    models, meta = {}, {}
    for h in (0, 1):
        m, rows = fit(list(x[half != h]), mask)
        models[h] = (m, rows)
        meta[h] = dict(eigs=[float(v) for v in m.eigs[:3]], fallback=bool(m.fallback), n_fit=int((half != h).sum()))
    return models, meta


def apply_trials(models, half, x):
    e = np.zeros((len(x), 2, x.shape[-1]), np.float32)
    A = np.zeros((len(x), 19, 2), np.float32)
    for i, xi in enumerate(x):
        m, rows = models[int(half[i])]
        e[i], A[i] = apply(m, rows, xi)
    return e, A


def r2(est, ref):
    """Best linear fit R^2 of ref (T,) from est (2, T) (sign/scale free)."""
    X = np.vstack([est, np.ones(est.shape[-1])]).T
    coef, *_ = np.linalg.lstsq(X, ref, rcond=None)
    res = ref - X @ coef
    return float(1 - res.var() / (ref.var() + 1e-12))
