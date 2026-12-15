"""OSF teacher weights beta (ADR-005 §10). Training only (uses EOG).

Per participant x frontal channel x stream: joint least squares of the EEG stream m_{c,k} = H_k(x_c) on
[H_k(BP(HEOG)), H_k(BP(VEOG))] over the participant's labelled eye-event samples (eye trials). Kept only where it
beats the calm floor: the R^2 of the same regression fitted on calm rest samples (brain activity that the EOG
electrodes also pick up).
"""
import numpy as np

from common6 import FRONT, NS
from vmd_templates import mode_filters, apply_filters


def stream_pairs(x, eog, centres, rows):
    """x (N,19,T), eog (N,2,T), centres (N,7,K) -> m (N,7,S,T), reg (N,7,S,2,T)."""
    N, _, T = x.shape
    m = np.zeros((N, len(FRONT), NS, T), np.float32)
    reg = np.zeros((N, len(FRONT), NS, 2, T), np.float32)
    for i in range(N):
        for j, r in enumerate(FRONT):
            if r not in rows:
                continue
            H = mode_filters(centres[i, j], T)
            m[i, j] = apply_filters(x[i, r], H)
            reg[i, j] = np.moveaxis(apply_filters(eog[i], H), 0, 1)       # (S, 2, T)
    return m, reg


def _fit(y, X):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, float(1 - np.mean((y - X @ coef) ** 2) / (np.var(y) + 1e-12))


def betas(x, eog, centres, lab, cond, mask):
    """Returns beta (7,S,2), ok (7,S) bool, r2 event / calm (7,S)."""
    rows = set(np.where(mask)[0])
    m, reg = stream_pairs(x, eog, centres, rows)
    ev = lab & np.isin(cond, [2, 3, 4])[:, None]
    calm = (~lab) & (cond == 1)[:, None]
    beta = np.zeros((len(FRONT), NS, 2), np.float32)
    ok = np.zeros((len(FRONT), NS), bool)
    r2e = np.zeros((len(FRONT), NS)); r2c = np.zeros((len(FRONT), NS))
    for j, r in enumerate(FRONT):
        if r not in rows or ev.sum() < 200 or calm.sum() < 200:
            continue
        for k in range(NS):
            y = m[:, j, k]
            X = np.moveaxis(reg[:, j, k], 1, -1)                       # (N, T, 2)
            b, r2e[j, k] = _fit(y[ev], X[ev])
            _, r2c[j, k] = _fit(y[calm], X[calm])
            beta[j, k] = b
            ok[j, k] = r2e[j, k] > r2c[j, k]
    return beta, ok, r2e, r2c
