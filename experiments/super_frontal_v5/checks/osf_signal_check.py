"""OSF train participants only: is the eye artifact low-rank and instantaneous, and can its subspace be found from EEG alone?

python osf_signal_check.py DATASET_DIR SPLIT_JSON N_SESSIONS
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, subspace_angles
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE / "super_frontal_v3"), str(HERE.parent / "src")]
from common import map_to_19, NAMES19  # noqa: E402
from eog_clean.data import osf_trials  # noqa: E402

root, split, n = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["participants"], int(sys.argv[3])
train = sorted(p for p in sorted(root.rglob("*_prep.set")) if split.get(p.stem.split("_")[1]) == "train")[:n]
lp = butter(4, 4, fs=200, output="sos")
FRONT = ["F7", "F8", "F3", "F4", "FZ"]
rows = []
for path in train:
    trials, meta = osf_trials(path)
    m = map_to_19(meta["channel_names"]); keep = [i for i, r in enumerate(m) if r is not None]
    names = [NAMES19[i] for i in keep]
    X = np.stack([t["eeg"][[m[i] for i in keep]] for t in trials]).astype(float)          # (n, C, T)
    E = np.stack([t["eyes"] for t in trials]).astype(float)                                 # (n, 2, T) HEOG, VEOG
    cond = np.array([t["condition"] for t in trials])
    eye, rest = np.isin(cond, [2, 3, 4]), cond == 1
    cat = lambda A: A.transpose(1, 0, 2).reshape(A.shape[1], -1)
    Xe, Ee = cat(X[eye]), cat(E[eye])
    def r2(feats):
        B, *_ = np.linalg.lstsq(feats.T, Xe.T, rcond=None)
        return 1 - ((Xe - B.T @ feats) ** 2).sum() / (Xe ** 2).sum(), B.T
    r2_inst, B = r2(Ee)
    dE = np.gradient(E[eye], axis=-1)
    r2_deriv, _ = r2(np.vstack([Ee, cat(dE)]))
    lag = np.concatenate([np.roll(E[eye], l, axis=-1) for l in range(-5, 6)], 1)
    r2_lag, _ = r2(cat(lag))
    # EEG-only eye subspace: GEVD of low-band covariance, eye-active vs quiet trials
    def gevd(active, quiet, r):
        Ra = np.mean([np.cov(sosfiltfilt(lp, x, axis=-1)) for x in active], 0)
        Rq = np.mean([np.cov(sosfiltfilt(lp, x, axis=-1)) for x in quiet], 0)
        w, V = eigh(Ra, Rq + 1e-6 * np.trace(Rq) / len(Rq) * np.eye(len(Rq)))
        order = np.argsort(w)[::-1]
        return w[order], Ra @ V[:, order[:r]]
    w_lab, A_lab = gevd(X[eye], X[rest], 3)
    # unsupervised: rank trials by frontal <4 Hz energy (EEG only), top 40% active, bottom 30% quiet
    fi = [names.index(c) for c in FRONT if c in names]
    score = np.array([np.mean(sosfiltfilt(lp, x[fi], axis=-1) ** 2) for x in X])
    o = np.argsort(score); q, a = o[: int(0.3 * len(o))], o[-int(0.4 * len(o)):]
    w_uns, A_uns = gevd(X[a], X[q], 3)
    # EEG-only, per direction: lateral score from LP(F8-F7), vertical from LP(frontal mean - posterior mean)
    post = [names.index(c) for c in ("P3", "P4", "PZ", "O1", "O2") if c in names]
    lat = np.array([np.mean(sosfiltfilt(lp, x[names.index("F8")] - x[names.index("F7")]) ** 2) for x in X])
    ver = np.array([np.mean(sosfiltfilt(lp, x[fi].mean(0) - x[post].mean(0)) ** 2) for x in X])
    zl, zv = lat / np.median(lat), ver / np.median(ver)
    k = max(3, int(0.25 * len(X)))
    a2 = np.union1d(np.argsort(zl)[-k:], np.argsort(zv)[-k:]); q2 = np.argsort(zl + zv)[: int(0.3 * len(X))]
    w_dir, A_dir = gevd(X[a2], X[q2], 3)
    ang = lambda A, k: np.degrees(subspace_angles(B, A[:, :k])).round(1).tolist()
    rows.append(dict(session=path.stem, n_trials=len(trials), channels=len(keep),
                     r2_inst=round(r2_inst, 3), r2_inst_deriv=round(r2_deriv, 3), r2_lag5=round(r2_lag, 3),
                     gevd_eigs_labeled=np.round(w_lab[:6], 1).tolist(), gevd_eigs_eegonly=np.round(w_uns[:6], 1).tolist(),
                     angle_B_vs_gevd_labeled_r2=ang(A_lab, 2), angle_B_vs_gevd_labeled_r3=ang(A_lab, 3),
                     angle_B_vs_gevd_eegonly_r2=ang(A_uns, 2), angle_B_vs_gevd_eegonly_r3=ang(A_uns, 3),
                     angle_B_vs_gevd_perdir_r2=ang(A_dir, 2), perdir_active_is_eye=float(eye[a2].mean()),
                     perdir_quiet_is_rest=float(rest[q2].mean()), gevd_eigs_perdir=np.round(w_dir[:4], 1).tolist(),
                     unsup_active_is_eye=float(eye[a].mean()), unsup_quiet_is_rest=float(rest[q].mean()),
                     B_F7_F8_heog=[round(float(B[names.index("F7"), 0]), 3), round(float(B[names.index("F8"), 0]), 3)]))
    print(json.dumps(rows[-1]), flush=True)
