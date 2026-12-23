"""E2: SF-Linear on all 53 Klados recordings, per recording, EEG-only, nothing learned across recordings.
Variants: 17 channels (FP1/FP2 dropped, as OSF) and all 19. Whole recording, 0.5-40 Hz.

python e2_klados_sflinear.py KLADOS_DIR
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import subspace_angles
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "super_frontal_v3")]
from sf_linear import SFLinear  # noqa: E402
from common import NAMES19  # noqa: E402

root = Path(sys.argv[1])
bp = butter(4, [0.5, 40], fs=200, btype="bandpass", output="sos")
X = sosfiltfilt(bp, np.load(root / "klados_contaminated_eeg.npy").astype(float), axis=-1)
S = sosfiltfilt(bp, np.load(root / "klados_pure_eeg.npy").astype(float), axis=-1)
Ecat = np.stack([np.load(root / f"klados_{a}.npy").reshape(len(X), -1) for a in ("heog", "veog")], 1)
Ecat = sosfiltfilt(bp, Ecat.astype(float), axis=-1)
REG = {"frontal": ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"), "middle": ("C3", "C4", "CZ", "T3", "T4", "T5", "T6"),
       "posterior": ("P3", "P4", "PZ", "O1", "O2")}


def snr(o, s):
    return 10 * np.log10((s ** 2).sum() / ((o - s) ** 2).sum())


for label, keep in (("17ch (no FP1/FP2)", [i for i, n in enumerate(NAMES19) if n not in ("FP1", "FP2")]),
                    ("19ch", list(range(19)))):
    names = [NAMES19[i] for i in keep]
    rows = {g: [names.index(c) for c in cs if c in names] for g, cs in REG.items()}
    rows["whole"] = list(range(len(names)))
    res = {k: {g: [] for g in rows} for k in ("raw", "ungated", "gated")}
    clean_change, angles = [], []
    for x, s, e in zip(X[:, keep], S[:, keep], Ecat):
        m = SFLinear(names).fit([x])
        B, *_ = np.linalg.lstsq(e.T, (x - s).T, rcond=None)
        angles.append(np.degrees(subspace_angles(B.T, m.A)).max())
        for k, o in (("raw", x), ("ungated", m(x, gate=False)), ("gated", m(x, gate=True))):
            for g, r in rows.items():
                res[k][g].append(snr(o[r], s[r]))
        clean_change.append(np.linalg.norm(m(s, gate=True) - s) / np.linalg.norm(s))
    print(f"== {label}: eye-subspace angle to true B, median {np.median(angles):.1f} deg, max {np.max(angles):.1f}")
    for k, v in res.items():
        print(f"  {k:8s} " + "  ".join(f"{g} {np.mean(v[g]):6.2f}" for g in ("whole", "frontal", "middle", "posterior")))
    print(f"  clean-input change (gated, model fitted on contaminated): median {np.median(clean_change):.3f}")
