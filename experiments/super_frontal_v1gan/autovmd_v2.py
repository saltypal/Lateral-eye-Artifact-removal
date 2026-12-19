"""Auto-VMD v2: pick VMD (K, alpha) for the frontal channels with the averaged EOG-correlation threshold.

The user's rule (pre-registered here, 18 Dec 2026), EOG used at design time only, OSF TRAIN participants only:
 1. Threshold. tau = average over every train-session trial (all four conditions) and every frontal channel of
    max(r_H, r_V), where r_H (r_V) is the correlation of the raw EEG channel with HEOG (VEOG). We use the lagged
    multiple correlation (+-5 samples), the same statistic stored for the modes; plain Pearson is reported too.
 2. Mode labels. In each decomposition, mode k is an EYE mode when max(r_kH, r_kV) >= tau ("whichever is higher").
 3. Score per (K, alpha):
      capture = sum_eye E_k r_k^2 / sum_all E_k r_k^2   on eye trials  (EOG-explained energy that lands in eye modes)
      false   = sum_eye E_k                              on rest trials (calm EEG energy that would be flagged)
      J = median(capture) - mean(false)
    Constraints: VMD iteration-cap rate <= 5 % and median remainder energy <= 5 %. Winner = highest J.
The per-mode statistics come from the v4 AutoVMD Kaggle run (22 settings, 20 train sessions, 4 trials per condition,
frontal channels); only the threshold needs the raw OSF data.

  python autovmd_v2.py --osf DIR/Dataset1_OSF --grid DIR/autovmd --out results/autovmd_v2.json
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from common_v1g import FRONT, lagged, map_to_19, osf_split, r2
from sfdata.data import osf_trials


def threshold(osf_dir, sessions):
    lag_r, plain_r, per_cond = [], [], {}
    for s in sessions:
        path = next(Path(osf_dir).glob(f"*/{s}.set"))
        trials, meta = osf_trials(path)
        rows = [r for r in (map_to_19(meta["channel_names"])[i] for i in FRONT) if r is not None]
        for t in trials:
            AH, AV = lagged(t["eyes"][0]), lagged(t["eyes"][1])
            for r in rows:
                x = t["eeg"][r].astype(np.float64)
                v = max(np.sqrt(max(r2(x, AH), 0)), np.sqrt(max(r2(x, AV), 0)))
                p = max(abs(np.corrcoef(x, t["eyes"][0])[0, 1]), abs(np.corrcoef(x, t["eyes"][1])[0, 1]))
                lag_r.append(v); plain_r.append(p); per_cond.setdefault(t["condition"], []).append(v)
    return dict(tau=float(np.mean(lag_r)), tau_plain=float(np.mean(plain_r)), n=len(lag_r),
                tau_by_condition={int(k): float(np.mean(v)) for k, v in per_cond.items()})


def score(grid_files, tau):
    table = {}
    keys = json.loads(Path(grid_files[0]).read_text())["grid"].keys()
    sess = [json.loads(Path(f).read_text()) for f in grid_files]
    for key in keys:
        cap, false, resid, hits, n, n_eye_modes, det = [], [], [], 0, 0, [], []
        for s in sess:
            g = s["grid"][key]; hits += g["hits"]; n += g["n"]
            for rec in g["recs"]:
                E = np.array(rec["energy"])
                r = np.sqrt(np.clip(np.maximum(rec["r2H"], rec["r2V"]), 0, None))
                eye = r >= tau
                resid.append(E[-1])
                if rec["cond"] == 1:
                    false.append(float(E[eye].sum()))
                else:
                    w = E * r ** 2
                    cap.append(float(w[eye].sum() / max(w.sum(), 1e-12)))
                    n_eye_modes.append(int(eye.sum())); det.append(bool(eye.any()))
        K, a = map(int, key.split("_"))
        table[key] = dict(K=K, alpha=a, capture=float(np.median(cap)), false_rest=float(np.mean(false)),
                          J=float(np.median(cap) - np.mean(false)), residual=float(np.median(resid)),
                          cap_rate=hits / max(n, 1), eye_modes_mean=float(np.mean(n_eye_modes)),
                          eye_trials_detected=float(np.mean(det)))
    ok = {k: v for k, v in table.items() if v["cap_rate"] <= 0.05 and v["residual"] <= 0.05}
    win = max(ok, key=lambda k: ok[k]["J"])
    return table, win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osf", required=True); ap.add_argument("--grid", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(str(Path(a.grid) / "session_*.json")))
    sessions = [Path(f).stem.replace("session_", "") for f in files]
    split = osf_split()
    assert all(split[s.split("_")[1]] == "train" for s in sessions), "AutoVMD must use train participants only"
    th = threshold(a.osf, sessions)
    table, win = score(files, th["tau"])
    res = dict(stage="autovmd_v2", rule=__doc__.split("\n\n")[1], threshold=th, sessions=sessions,
               winner=table[win], faculty_v1=table.get("3_2000"), v4=table.get("4_2000"), table=table)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(threshold=th, winner=table[win], faculty_v1=table.get("3_2000"), v4=table.get("4_2000")), indent=1))
    for k, v in sorted(table.items(), key=lambda kv: -kv[1]["J"]):
        print(f"{k:>8}  J {v['J']:.3f}  capture {v['capture']:.3f}  false {v['false_rest']:.3f}  "
              f"resid {v['residual']:.3f}  cap {v['cap_rate']:.3f}  eye-modes {v['eye_modes_mean']:.2f}")


if __name__ == "__main__":
    main()
