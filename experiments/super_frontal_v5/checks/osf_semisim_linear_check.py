"""SF-Linear on OSF-SemiSim, train participants only, fully per-recording and EEG-only (no training data at all):
eye subspace by per-direction GEVD on the session's own EEG; brain-leakage canceller fitted on the session's own
rest trials (where the virtual eye channels are mostly brain); 4 Hz low-pass source prior.

python osf_semisim_linear_check.py DATASET_DIR SPLIT_JSON N_SESSIONS
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, null_space
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE / "super_frontal_v3"), str(HERE.parent / "src")]
from common import map_to_19, NAMES19  # noqa: E402
from eog_clean.data import osf_trials  # noqa: E402

root, split, n = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["participants"], int(sys.argv[3])
train = sorted(p for p in sorted(root.rglob("*_prep.set")) if split.get(p.stem.split("_")[1]) == "train")[:n]
lp = butter(4, 4, fs=200, output="sos")
REG = {"frontal": ["F3", "F4", "F7", "F8", "FZ"], "middle": ["C3", "C4", "CZ", "T3", "T4", "T5", "T6"],
       "posterior": ["P3", "P4", "PZ", "O1", "O2"]}
L = 20
rng = np.random.default_rng(2026)
agg = {}
for path in train:
    trials, meta = osf_trials(path)
    m = map_to_19(meta["channel_names"]); keep = [i for i, r in enumerate(m) if r is not None]
    names = [NAMES19[i] for i in keep]
    X = np.stack([t["eeg"][[m[i] for i in keep]] for t in trials]).astype(float)
    E = np.stack([t["eyes"] for t in trials]).astype(float)
    cond = np.array([t["condition"] for t in trials])
    eye, rest = np.isin(cond, [2, 3, 4]), np.where(cond == 1)[0]
    cat = lambda A: A.transpose(1, 0, 2).reshape(A.shape[1], -1)
    B, *_ = np.linalg.lstsq(cat(E[eye]).T, cat(X[eye]).T, rcond=None); B = B.T          # (C, 2) only to BUILD SemiSim
    base, dirty = [], []
    for r in rest:
        b = X[r] - B @ E[r]
        for kind in (2, 3, 4):
            pool = np.where(cond == kind)[0]
            if len(pool):
                j = rng.choice(pool); base.append(b); dirty.append(b + B @ E[j])
    S, D = np.array(base), np.array(dirty)
    # ---- EEG-only from here: per-direction GEVD on the session's real trials ----
    fi = [names.index(c) for c in REG["frontal"]]; post = [names.index(c) for c in REG["posterior"]]
    lat = np.array([np.mean(sosfiltfilt(lp, x[names.index("F8")] - x[names.index("F7")]) ** 2) for x in X])
    ver = np.array([np.mean(sosfiltfilt(lp, x[fi].mean(0) - x[post].mean(0)) ** 2) for x in X])
    zl, zv = lat / np.median(lat), ver / np.median(ver); k = max(3, int(0.25 * len(X)))
    act = np.union1d(np.argsort(zl)[-k:], np.argsort(zv)[-k:]); qui = np.argsort(zl + zv)[: int(0.3 * len(X))]
    Ra = np.mean([np.cov(sosfiltfilt(lp, x, axis=-1)) for x in X[act]], 0)
    Rq = np.mean([np.cov(sosfiltfilt(lp, x, axis=-1)) for x in X[qui]], 0)
    w, V = eigh(Ra, Rq + 1e-6 * np.trace(Rq) / len(Rq) * np.eye(len(Rq)))
    V = V[:, np.argsort(w)[::-1][:2]]; A = Ra @ V                                     # filters V, patterns A
    Uc = null_space(A.T)                                                              # complement: rows orthogonal to A
    M = np.linalg.inv(V.T @ A)                                                        # y = V'x = V's + (V'A) o
    # leakage canceller fitted on the session's quiet trials (EEG-only): predict y from lagged complement
    def lagged(Z):
        return np.concatenate([np.roll(Z, l, axis=-1) for l in range(-L, L + 1)], 0)[..., L:-L]
    Yq = np.concatenate([(V.T @ x)[..., L:-L] for x in X[qui]], -1)
    Cq = np.concatenate([lagged(Uc.T @ x) for x in X[qui]], -1)
    Wc = np.linalg.solve(Cq @ Cq.T + 1e-3 * np.trace(Cq @ Cq.T) / len(Cq) * np.eye(len(Cq)), Cq @ Yq.T)
    def run(x, cancel, low):
        y = (V.T @ x)[..., L:-L]
        if cancel:
            y = y - Wc.T @ lagged(Uc.T @ x)
        o = M @ y
        if low:
            o = sosfiltfilt(lp, o, axis=-1)
        return x[..., L:-L] - A @ o
    def snr(O, rows):
        return np.mean([10 * np.log10((s[rows, L:-L] ** 2).sum() / ((o[rows] - s[rows, L:-L]) ** 2).sum()) for o, s in zip(O, S)])
    rows_all = list(range(len(names)))
    res = {"raw": [d[..., L:-L] for d in D]}
    for name, c, l in (("projection", False, False), ("+canceller", True, False), ("+canceller+LP4", True, True)):
        res[name] = [run(d, c, l) for d in D]
    line = {}
    for name, O in res.items():
        line[name] = [round(snr(O, rows_all), 2)] + [round(snr(O, [names.index(c) for c in REG[g]]), 2) for g in REG]
        agg.setdefault(name, []).append(line[name])
    print(path.stem[:16], json.dumps(line), flush=True)
print("MEAN whole/frontal/middle/posterior:", {k: np.round(np.mean(v, 0), 2).tolist() for k, v in agg.items()})
