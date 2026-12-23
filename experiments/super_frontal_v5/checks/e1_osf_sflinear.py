"""E1: SF-Linear on OSF real trials (train participants only). Per session, EEG-only, nothing learned elsewhere.
Reports frontal leftover |corr| with HEOG/VEOG, rest change (gated/ungated), complement leakage, EOG <4 Hz share.

python e1_osf_sflinear.py DATASET_DIR SPLIT_JSON N_SESSIONS
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "super_frontal_v3"), str(HERE.parents[1] / "src")]
from sf_linear import SFLinear, LP4  # noqa: E402
from common import map_to_19, NAMES19  # noqa: E402
from eog_clean.data import osf_trials  # noqa: E402

root, split, n = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["participants"], int(sys.argv[3])
paths = sorted(p for p in sorted(root.rglob("*_prep.set")) if split.get(p.stem.split("_")[1]) == "train")[:n]
FR = ("F3", "F4", "F7", "F8", "FZ")
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}
AX = {2: 0, 3: 1, 4: 1}
corr = lambda a, b: abs(np.corrcoef(a, b)[0, 1])
tab = {}
for path in paths:
    trials, meta = osf_trials(path)
    m = map_to_19(meta["channel_names"]); keep = [i for i, r in enumerate(m) if r is not None]
    names = [NAMES19[i] for i in keep]; fr = [names.index(c) for c in FR]
    X = [t["eeg"][[m[i] for i in keep]].astype(float) for t in trials]
    E = [t["eyes"].astype(float) for t in trials]
    cond = np.array([t["condition"] for t in trials])
    model = SFLinear(names).fit(X)
    row = {}
    for c, name in COND.items():
        idx = np.where(cond == c)[0]
        if c in AX:
            for k, gate in (("raw", None), ("ungated", False), ("gated", True)):
                vals = [np.mean([corr((X[i] if gate is None else model(X[i], gate=gate))[ch], E[i][AX[c]]) for ch in fr]) for i in idx]
                row[f"{name}_corr_{k}"] = float(np.median(vals))
        comp = [np.mean(sosfiltfilt(LP4, model.U.T @ X[i], axis=-1) ** 2) for i in idx]
        row[f"{name}_complement_lowband"] = float(np.median(comp))
        f, p = welch(np.concatenate([E[i] for i in idx], -1), fs=200, nperseg=512)
        row[f"{name}_eog_below4Hz"] = float(p[:, f < 4].sum() / p.sum())
    rest = np.where(cond == 1)[0]
    for k, gate in (("ungated", False), ("gated", True)):
        row[f"rest_change_frontal_{k}"] = float(np.median([np.linalg.norm(model(X[i], gate=gate)[fr] - X[i][fr]) / np.linalg.norm(X[i][fr]) for i in rest]))
        row[f"rest_change_whole_{k}"] = float(np.median([np.linalg.norm(model(X[i], gate=gate) - X[i]) / np.linalg.norm(X[i]) for i in rest]))
    base = row["rest_complement_lowband"]
    for nm in ("horizontal", "vertical", "blink"):
        row[f"{nm}_complement_excess"] = row[f"{nm}_complement_lowband"] / base
    tab[path.stem] = row
    print(path.stem[:16], {k: round(v, 3) for k, v in row.items() if "lowband" not in k}, flush=True)
keys = [k for k in next(iter(tab.values())) if "lowband" not in k]
print("MEDIAN over sessions:", {k: round(float(np.median([r[k] for r in tab.values()])), 3) for k in keys})
