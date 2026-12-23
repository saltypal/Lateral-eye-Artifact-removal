"""E4 (OSF train sessions): how close is the EEG-only virtual eye to the real EOG, and what does real-EOG regression give?

python e4_virtual_vs_real_eog.py DATASET_DIR SPLIT_JSON N_SESSIONS
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "super_frontal_v3"), str(HERE.parents[1] / "src")]
from sf_linear import SFLinear  # noqa: E402
from common import map_to_19, NAMES19  # noqa: E402
from eog_clean.data import osf_trials  # noqa: E402

root, split, n = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["participants"], int(sys.argv[3])
paths = sorted(p for p in sorted(root.rglob("*_prep.set")) if split.get(p.stem.split("_")[1]) == "train")[:n]
FR = ("F3", "F4", "F7", "F8", "FZ")
AX = {2: 0, 3: 1, 4: 1}
cat = lambda L: np.concatenate(L, -1)
corr = lambda a, b: abs(np.corrcoef(a, b)[0, 1])
out = []
for path in paths:
    trials, meta = osf_trials(path)
    m = map_to_19(meta["channel_names"]); keep = [i for i, r in enumerate(m) if r is not None]
    names = [NAMES19[i] for i in keep]; fr = [names.index(c) for c in FR]
    X = [t["eeg"][[m[i] for i in keep]].astype(float) for t in trials]
    E = [t["eyes"].astype(float) for t in trials]
    cond = np.array([t["condition"] for t in trials]); eye = np.where(np.isin(cond, [2, 3, 4]))[0]; rest = np.where(cond == 1)[0]
    model = SFLinear(names).fit(X)
    Xe, Ee = cat([X[i] for i in eye]), cat([E[i] for i in eye])
    # 1. virtual eye (EEG-only sources, ungated) vs real EOG: best 2x2 linear map, R2 per EOG channel
    Oe = cat([model._sources(X[i]) for i in eye])
    Mp, *_ = np.linalg.lstsq(Oe.T, Ee.T, rcond=None)
    r2_virtual = 1 - ((Ee - Mp.T @ Oe) ** 2).sum(1) / ((Ee - Ee.mean(1, keepdims=True)) ** 2).sum(1)
    # 2. best possible linear EEG->EOG estimate (in-sample, uses EOG to fit: an upper bound)
    W, *_ = np.linalg.lstsq(Xe.T, Ee.T, rcond=None)
    r2_linear_oracle = 1 - ((Ee - W.T @ Xe) ** 2).sum(1) / ((Ee - Ee.mean(1, keepdims=True)) ** 2).sum(1)
    # 3. real-EOG regression (B fitted on eye trials) applied to eye and rest trials
    B, *_ = np.linalg.lstsq(Ee.T, Xe.T, rcond=None); B = B.T
    eog_reg = lambda i: X[i] - B @ E[i]
    # 4. "estimated EOG then regression": h = W'x (oracle linear EEG->EOG), then regress x on h
    H = W.T @ Xe; Bh, *_ = np.linalg.lstsq(H.T, Xe.T, rcond=None); Bh = Bh.T
    est_reg = lambda i: X[i] - Bh @ (W.T @ X[i])
    def leftover(f):
        return {c: float(np.median([np.mean([corr(f(i)[ch], E[i][AX[c]]) for ch in fr]) for i in np.where(cond == c)[0]])) for c in (2, 3, 4)}
    def rest_change(f):
        return float(np.median([np.linalg.norm(f(i)[fr] - X[i][fr]) / np.linalg.norm(X[i][fr]) for i in rest]))
    row = dict(session=path.stem[:16],
               r2_virtual_HEOG=round(r2_virtual[0], 3), r2_virtual_VEOG=round(r2_virtual[1], 3),
               r2_linear_oracle_HEOG=round(r2_linear_oracle[0], 3), r2_linear_oracle_VEOG=round(r2_linear_oracle[1], 3),
               raw=leftover(lambda i: X[i]),
               real_eog_regression=leftover(eog_reg), real_eog_rest_change=round(rest_change(eog_reg), 3),
               est_eog_regression=leftover(est_reg), est_eog_rest_change=round(rest_change(est_reg), 3),
               virtual_ungated=leftover(lambda i: model(X[i], gate=False)), virtual_rest_change=round(rest_change(lambda i: model(X[i], gate=False)), 3))
    out.append(row); print(json.dumps(row), flush=True)
med = lambda k: round(float(np.median([r[k] for r in out])), 3)
medc = lambda k: {c: round(float(np.median([r[k][c] for r in out])), 3) for c in (2, 3, 4)}
print("MEDIAN", json.dumps(dict(
    r2_virtual=[med("r2_virtual_HEOG"), med("r2_virtual_VEOG")], r2_linear_oracle=[med("r2_linear_oracle_HEOG"), med("r2_linear_oracle_VEOG")],
    raw=medc("raw"), real_eog_regression=medc("real_eog_regression"), real_eog_rest_change=med("real_eog_rest_change"),
    est_eog_regression=medc("est_eog_regression"), est_eog_rest_change=med("est_eog_rest_change"),
    virtual_ungated=medc("virtual_ungated"), virtual_rest_change=med("virtual_rest_change"))))
