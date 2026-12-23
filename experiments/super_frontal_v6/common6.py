"""Super Frontal v6 shared constants and helpers (ADR-005 §2-3).

Channel contract = v3/v5 NAMES19 (Klados row order). OSF has no FP1/FP2 (masked).
Pre-processing = v5: 0.5-40 Hz zero-phase Butterworth (order 4), no re-referencing (decided 15 Dec, see KAGGLE.md).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "src", HERE.parents[1] / "src", HERE.parent / "super_frontal_v5", HERE.parent / "super_frontal_v3"):
    if p.exists() and str(p) not in sys.path:
        sys.path.append(str(p))

FS, WIN, SEED = 200, 1600, 2026
K, ALPHA, TOL = 4, 2000.0, 1e-7          # vmdpy settings (ADR-005 §5.1)
NS = K + 1                                # streams per frontal channel (4 modes + remainder)
NAMES19 = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
IDX = {n: i for i, n in enumerate(NAMES19)}
FRONT = [IDX[n] for n in ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ")]          # 7 frontal rows
FRONT5 = [IDX[n] for n in ("F3", "F4", "F7", "F8", "FZ")]                         # present in every dataset
MIDDLE = [IDX[n] for n in ("C3", "C4", "CZ", "T3", "T4", "T5", "T6")]
POST = [IDX[n] for n in ("P3", "P4", "PZ", "O1", "O2")]
BACK = MIDDLE + POST
REGIONS = {"F": FRONT, "M": MIDDLE, "P": POST}
# lateral pair id per frontal row (0 = midline): FP1/FP2 -> 1, F3/F4 -> 2, F7/F8 -> 3; sign: left -1, right +1
PAIR = {IDX["FP1"]: (1, -1), IDX["FP2"]: (1, 1), IDX["F3"]: (2, -1), IDX["F4"]: (2, 1),
        IDX["F7"]: (3, -1), IDX["F8"]: (3, 1), IDX["FZ"]: (0, 0)}
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}
BP = butter(4, [0.5, 40], fs=FS, btype="bandpass", output="sos")
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def bandpass(x, axis=-1):
    return sosfiltfilt(BP, np.asarray(x, float), axis=axis)


def contrasts(x, mask):
    """Global EEG-only contrasts (3, T): F8-F7, F4-F3, mean(F present) - mean(P present). x: (19, T)."""
    f = [r for r in FRONT if mask[r]]
    p = [r for r in POST if mask[r]]
    return np.stack([x[IDX["F8"]] - x[IDX["F7"]], x[IDX["F4"]] - x[IDX["F3"]],
                     x[f].mean(0) - x[p].mean(0)]).astype(np.float32)


def eeg_scale(x, mask):
    """EEG-only robust amplitude scale of a recording/session: 1.4826 * median |x| over present frontal rows."""
    f = [r for r in FRONT if mask[r]]
    return float(1.4826 * np.median(np.abs(np.asarray(x)[..., f, :])) + 1e-9)


def window_starts(T, win=WIN, hop=WIN // 2):
    s = list(range(0, max(T - win, 0) + 1, hop))
    if s[-1] + win < T:
        s.append(T - win)
    return s


def overlap_add(windows, starts, T, win=WIN):
    """Central half of each window kept (edges at the recording borders kept too). windows: (W, ..., win)."""
    out = np.zeros(windows.shape[1:-1] + (T,), np.float64)
    wsum = np.zeros(T)
    q = win // 4
    for i, (w, s) in enumerate(zip(windows, starts)):
        wt = np.full(win, 1e-3)
        lo = 0 if i == 0 else q
        hi = win if i == len(starts) - 1 else win - q
        wt[lo:hi] = 1.0
        out[..., s:s + win] += w * wt
        wsum[s:s + win] += wt
    return out / wsum


def to19(eeg, rows, T):
    x = np.zeros((19, T), np.float32)
    for i, r in enumerate(rows):
        if r is not None:
            x[i] = eeg[r]
    return x


def load_osf_session(path):
    """Raw OSF .set -> dict (19-row EEG per trial, masked; training EOG; evaluation EOG band-passed; labels)."""
    from common import map_to_19          # v3 channel contract (T7/T8/P7/P8 aliases)
    from eog_clean.data import osf_trials
    trials, meta = osf_trials(Path(path))
    rows = map_to_19(meta["channel_names"])
    mask = np.array([r is not None for r in rows])
    T = trials[0]["eeg"].shape[-1]
    assert T == WIN, T
    X = np.stack([to19(t["eeg"], rows, T) for t in trials])
    return dict(
        session=meta["record"], participant=meta["participant"], study=meta["study"], mask=mask,
        x=X, eog=np.stack([t["eyes"] for t in trials]).astype(np.float32),                     # BP(HEOG, VEOG)
        eog_eval=bandpass(np.stack([t["evaluation_eyes"] for t in trials])).astype(np.float32),  # BP(HEOG_LPF, VEOG_LPF)
        cond=np.array([t["condition"] for t in trials], np.int8),
        block=np.array([t["block"] if t["block"] is not None else -1 for t in trials], np.int8),
        classes=np.stack([t["artifact_classes"] if t["artifact_classes"] is not None else np.full(T, -1)
                          for t in trials]).astype(np.int8))


def load_klados(root):
    root = Path(root)
    X = bandpass(np.load(root / "klados_contaminated_eeg.npy"))
    S = bandpass(np.load(root / "klados_pure_eeg.npy"))
    E = bandpass(np.stack([np.load(root / f"klados_{c}.npy").reshape(len(X), -1) for c in ("heog", "veog")], 1))
    return X.astype(np.float32), S.astype(np.float32), E.astype(np.float32)
