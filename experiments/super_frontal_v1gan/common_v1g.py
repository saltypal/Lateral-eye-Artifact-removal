"""Shared constants for Super Frontal V1-GAN (frontal-only EOG removal, improved faculty V1 system)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FS = 200
WIN = 1024                      # 5.12 s, the faculty-report window
NAMES19 = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
FRONT = [0, 1, 2, 3, 10, 11, 16]            # FP1 FP2 F3 F4 F7 F8 Fz (Klados row order)
FRONT_NAMES = [NAMES19[i] for i in FRONT]
BACK = [i for i in range(19) if i not in FRONT]   # 12 non-frontal channels: context only (v3), never corrected
F7, F8 = FRONT.index(10), FRONT.index(11)   # positions inside the 7 frontal slots
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}


def map_to_19(names):
    upper = [n.strip().upper() for n in names]
    rows = []
    for n in NAMES19:
        alt = ALIASES.get(n)
        rows.append(upper.index(n) if n in upper else (upper.index(alt) if alt and alt in upper else None))
    return rows


def osf_split():
    """Participant-level OSF split (v3/v4, seed 2026): 17 train / 3 val / 7 test participants."""
    return json.loads((HERE / "osf_split.json").read_text())["participants"]


def lagged(e, lags=5):
    """[e(t-L) ... e(t+L), 1] design matrix (2L+2, T), zero padded."""
    rows = []
    for L in range(-lags, lags + 1):
        r = np.zeros_like(e)
        if L >= 0:
            r[L:] = e[:len(e) - L]
        else:
            r[:L] = e[-L:]
        rows.append(r)
    rows.append(np.ones_like(e))
    return np.vstack(rows)


def r2(sig, A):
    c, *_ = np.linalg.lstsq(A.T, sig, rcond=None)
    res = sig - A.T @ c
    return float(1 - (res ** 2).sum() / (((sig - sig.mean()) ** 2).sum() + 1e-20))
