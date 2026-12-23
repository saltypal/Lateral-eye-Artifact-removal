import sys
from pathlib import Path
import numpy as np
from scipy.linalg import subspace_angles, eigh
from scipy.signal import butter, sosfiltfilt
sys.path[:0] = [sys.argv[2], sys.argv[3]]
from sf_linear import SFLinear, _segments, LP4
from common import NAMES19
root = Path(sys.argv[1])
bp = butter(4, [0.5, 40], fs=200, btype="bandpass", output="sos")
X = sosfiltfilt(bp, np.load(root / "klados_contaminated_eeg.npy").astype(float), axis=-1)
S = sosfiltfilt(bp, np.load(root / "klados_pure_eeg.npy").astype(float), axis=-1)
E = sosfiltfilt(bp, np.stack([np.load(root / f"klados_{a}.npy").reshape(len(X), -1) for a in ("heog", "veog")], 1).astype(float), axis=-1)
F = X - S
B, *_ = np.linalg.lstsq(E.transpose(1,0,2).reshape(2,-1).T, F.transpose(1,0,2).reshape(19,-1).T, rcond=None); B = B.T
names = NAMES19
print("Klados B (HEOG, VEOG) at F7,F8,FP1,FP2,FZ,O1:", np.round(B[[10,11,0,1,16,8]], 3).tolist())
print("angle between B columns (deg):", round(float(np.degrees(np.arccos(abs(B[:,0]@B[:,1])/np.linalg.norm(B[:,0])/np.linalg.norm(B[:,1])))), 1))
print("artifact/brain energy ratio per recording, median:", round(float(np.median([(f**2).sum()/(s**2).sum() for f, s in zip(F, S)])), 3))
# oracle segmentation by true EOG energy, same GEVD
angs_det, angs_or, eig = [], [], []
for x, e in zip(X, E):
    m = SFLinear(names).fit([x]); angs_det.append(np.degrees(subspace_angles(B, m.A)))
    eig.append(m.eigs[:3])
    segs = _segments(x, 200); el = _segments(e, 200)
    low = sosfiltfilt(LP4, segs, axis=-1); en = (sosfiltfilt(LP4, el, axis=-1) ** 2).mean((1, 2))
    o = np.argsort(en); q, a = o[: int(.3 * len(o))], o[-int(.4 * len(o)):]
    Ra = np.mean([np.cov(s) for s in low[a]], 0); Rq = np.mean([np.cov(s) for s in low[q]], 0)
    w, V = eigh(Ra, Rq); V = V[:, np.argsort(w)[::-1][:2]]
    angs_or.append(np.degrees(subspace_angles(B, Ra @ V)))
print("angles (big, small) EEG-only detection median:", np.round(np.median(angs_det, 0), 1).tolist())
print("angles (big, small) oracle EOG segmentation median:", np.round(np.median(angs_or, 0), 1).tolist())
print("GEVD eigs median:", np.round(np.median(eig, 0), 2).tolist())
