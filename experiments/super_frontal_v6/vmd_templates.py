"""VMD streams and eye templates from vmdpy (ADR-005 §5.1, §5.3).

vmdpy picks the centre frequencies; the streams are vmdpy's own mode filters at those centres (its update line
1/(1 + alpha (f - w_k)^2) solved at the fixed point, tau = 0):
    q_j = alpha (f - w_j)^2,  P = prod_j q_j,  P_notk = prod_{j!=k} q_j,  Z = P + sum_j P_notj
    H_k = P_notk / Z (modes, sorted by centre),  H_rem = P / Z (remainder);  sum of all H = 1.
Filtering uses vmdpy's own mirroring (half a window each side) and frequency grid (freqs = (1..T)/T - 0.5 - 1/T),
filter evaluated on |f|. numpy version for caches/tests/baselines, torch version for training on GPU.
"""
import numpy as np
from vmdpy import VMD

from common6 import ALPHA, K, TOL


def run_vmd(x, alpha=ALPHA, k=K, tol=TOL):
    """vmdpy on one window (unit RMS). Returns sorted centres (cycles/sample), vmdpy modes in that order, iterations."""
    x = np.asarray(x, float)
    r = np.sqrt(np.mean(x ** 2)) + 1e-12
    u, _, omega = VMD(x / r, alpha, 0.0, k, 0, 1, tol)
    c = omega[-1]
    order = np.argsort(c)
    return c[order], u[order] * r, len(omega)


def grid(T):
    """vmdpy's mirrored grid length and |freqs| for a window of T samples (T even)."""
    Tm = 2 * T
    return Tm, np.abs(np.arange(1, Tm + 1) / Tm - 0.5 - 1.0 / Tm)


def mode_filters(centres, T, alpha=ALPHA):
    """centres (..., K) -> H (..., K+1, 2T) on vmdpy's fftshifted mirrored grid (last = remainder)."""
    _, f = grid(T)
    c = np.asarray(centres, float)[..., :, None]
    q = alpha * (f - c) ** 2                                        # (..., K, 2T)
    P = np.prod(q, -2)
    Pn = np.stack([np.prod(np.delete(q, j, -2), -2) for j in range(q.shape[-2])], -2)
    Z = P + Pn.sum(-2)
    return np.concatenate([Pn / Z[..., None, :], (P / Z)[..., None, :]], -2)


def mirror(x):
    T = x.shape[-1]
    h = T // 2
    return np.concatenate([np.flip(x[..., :h], -1), x, np.flip(x[..., -h:], -1)], -1)


def apply_filters(sig, H):
    """sig (..., T), H (..., S, 2T) -> (..., S, T): vmdpy mirroring, FFT, filter on |f|, inverse, crop."""
    sig = np.asarray(sig, np.float64)
    T = sig.shape[-1]
    F = np.fft.fftshift(np.fft.fft(mirror(sig), axis=-1), axes=-1)[..., None, :]
    y = np.real(np.fft.ifft(np.fft.ifftshift(F * H, axes=-1), axis=-1))
    return y[..., T // 2: T // 2 + T]


def streams(x, centres, alpha=ALPHA):
    """x (..., T), centres (..., K) -> (..., K+1, T)."""
    return apply_filters(x, mode_filters(centres, x.shape[-1], alpha))


def templates(A, e, centres, alpha=ALPHA):
    """A (C, 2) patterns, e (2, T) eye sources, centres (C, K) -> T_{c,k,d}: (C, K+1, 2, T)."""
    H = mode_filters(centres, e.shape[-1], alpha)                    # (C, S, 2T)
    eye = A[:, :, None] * e[None]                                     # (C, 2, T)
    return np.stack([apply_filters(eye[:, d], H) for d in range(2)], 2)


# ----------------------------------------------------------------------------- torch (GPU) version
def torch_filters(centres, T, alpha=ALPHA):
    """centres (B, C, K) tensor -> H (B, C, K+1, 2T)."""
    import torch
    Tm = 2 * T
    f = torch.abs(torch.arange(1, Tm + 1, device=centres.device, dtype=torch.float64) / Tm - 0.5 - 1.0 / Tm)
    q = alpha * (f - centres.double()[..., None]) ** 2                # (B, C, K, 2T)
    P = q.prod(-2)
    Pn = torch.stack([torch.cat([q[..., :j, :], q[..., j + 1:, :]], -2).prod(-2) for j in range(q.shape[-2])], -2)
    Z = P + Pn.sum(-2)
    return torch.cat([Pn / Z[..., None, :], (P / Z)[..., None, :]], -2).float()


def torch_apply(sig, H):
    """sig (B, C, ..., T) float, H (B, C, S, 2T) -> (B, C, S, ..., T). Extra dims in sig (e.g. 2 directions) kept."""
    import torch
    T = sig.shape[-1]
    h = T // 2
    m = torch.cat([sig[..., :h].flip(-1), sig, sig[..., -h:].flip(-1)], -1)
    F = torch.fft.fftshift(torch.fft.fft(m.double(), dim=-1), dim=-1)
    extra = sig.dim() - 3
    Hx = H.double().reshape(H.shape[:3] + (1,) * extra + H.shape[-1:])
    y = torch.fft.ifft(torch.fft.ifftshift(F.unsqueeze(2) * Hx, dim=-1), dim=-1).real
    return y[..., h:h + T].float()
