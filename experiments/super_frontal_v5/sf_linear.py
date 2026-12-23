"""SF-Linear: per-recording, EEG-only, unsupervised core of Super Frontal v5 (nothing learned across recordings).

1. Split the recording into 1 s segments; score each for lateral (LP(F8-F7)) and vertical
   (LP(frontal mean - posterior mean)) eye activity; active = top 25% of either, quiet = bottom 30% of both.
2. GEVD of <4 Hz covariance, active vs quiet -> r eye filters V and patterns A (= R_active V).
3. Complement U = orthonormal basis of the space orthogonal to A's columns (rows where the eyes do not project).
4. Leakage canceller fitted on the quiet segments: virtual eye channels V'x predicted from lagged U'x.
5. Eye sources o = (V'A)^-1 (V'x - canceller(U'x)); optional EEG-only time gate from the source envelope
   relative to its quiet-segment level; output x - A (g * o).
"""

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.signal import butter, sosfiltfilt

FS = 200
LP4 = butter(4, 4, fs=FS, output="sos")
FRONT = ("F3", "F4", "F7", "F8", "FZ", "FP1", "FP2")
POST = ("P3", "P4", "PZ", "O1", "O2")
HORIZONTAL_TEMPLATE = {"F7": -1.0, "F8": 1.0, "FP1": -0.6, "FP2": 0.6, "F3": -0.3, "F4": 0.3, "T3": -0.4, "T4": 0.4}


def _segments(x, seg):
    n = x.shape[-1] // seg
    return np.stack([x[:, i * seg:(i + 1) * seg] for i in range(n)])


def _lagged(z, L):
    zp = np.pad(z, ((0, 0), (L, L)), mode="reflect")
    T = z.shape[-1]
    return np.concatenate([zp[:, L + l:L + l + T] for l in range(-L, L + 1)], 0)


def _envelope(o, win=20):
    k = np.ones(win) / win
    return np.sqrt(np.stack([np.convolve(v ** 2, k, "same") for v in o]))


class SFLinear:
    def __init__(self, names, r=2, L=20, seg=FS, act_frac=0.25, quiet_frac=0.30, ridge=1e-3, gate=True, weak=3.0):
        self.names, self.r, self.L, self.seg = list(names), r, L, seg
        self.act_frac, self.quiet_frac, self.ridge, self.gate, self.weak = act_frac, quiet_frac, ridge, gate, weak

    def fit(self, pieces):
        """pieces: list of (C, T) arrays from ONE recording (trials or the whole recording)."""
        segs = np.concatenate([_segments(p, self.seg) for p in pieces if p.shape[-1] >= self.seg])
        low = sosfiltfilt(LP4, segs, axis=-1)
        n = self.names
        fr = [n.index(c) for c in FRONT if c in n]
        po = [n.index(c) for c in POST if c in n]
        lat = np.mean((low[:, n.index("F8")] - low[:, n.index("F7")]) ** 2, -1)
        ver = np.mean((low[:, fr].mean(1) - low[:, po].mean(1)) ** 2, -1)
        zl, zv = lat / np.median(lat), ver / np.median(ver)
        k = max(3, int(self.act_frac * len(segs)))
        act = np.union1d(np.argsort(zl)[-k:], np.argsort(zv)[-k:])
        qui = np.setdiff1d(np.argsort(zl + zv)[: max(3, int(self.quiet_frac * len(segs)))], act)
        Ra = np.mean([np.cov(s) for s in low[act]], 0)
        Rq = np.mean([np.cov(s) for s in low[qui]], 0)
        Rq = Rq + 1e-6 * np.trace(Rq) / len(Rq) * np.eye(len(Rq))
        w, V = eigh(Ra, Rq)
        order = np.argsort(w)[::-1]
        self.eigs = w[order]
        self.V = V[:, order[: self.r]]
        self.A = Ra @ self.V
        self.fallback = bool(self.r >= 2 and self.eigs[1] <= self.weak)
        if self.fallback:  # weak 2nd eye direction: physiological horizontal template (F7/F8 antisymmetric)
            t = np.zeros(len(n))
            for ch, w_ in HORIZONTAL_TEMPLATE.items():
                if ch in n:
                    t[n.index(ch)] = w_
            a1 = self.A[:, 0] / np.linalg.norm(self.A[:, 0])
            t = t - (t @ a1) * a1
            self.A[:, 1] = t / np.linalg.norm(t) * np.linalg.norm(self.A[:, 0]) * 0.5
            self.V = np.linalg.solve(Rq, self.A)
        self.quiet_segments, self.active_segments = segs[qui], segs[act]
        self.U = null_space(self.A.T)
        self.M = np.linalg.inv(self.V.T @ self.A)
        Y = np.concatenate([self.V.T @ s for s in segs[qui]], -1)
        Z = np.concatenate([_lagged(self.U.T @ s, self.L) for s in segs[qui]], -1)
        G = Z @ Z.T
        self.W = np.linalg.solve(G + self.ridge * np.trace(G) / len(G) * np.eye(len(G)), Z @ Y.T)
        o_q = [self._sources(s) for s in segs[qui]]
        self.tau = np.median(np.concatenate([_envelope(o) for o in o_q], -1), -1) * 3.0
        self.n_active, self.n_quiet = len(act), len(qui)
        return self

    def _sources(self, x):
        y = self.V.T @ x - self.W.T @ _lagged(self.U.T @ x, self.L)
        return self.M @ y

    def __call__(self, x, gate=None):
        o = self._sources(x)
        if self.gate if gate is None else gate:
            env = _envelope(o)
            g = np.clip(env / self.tau[:, None] - 1.0, 0.0, 1.0)
            k = np.ones(20) / 20
            g = np.stack([np.convolve(v, k, "same") for v in g])
            o = g * o
        return x - self.A @ o
