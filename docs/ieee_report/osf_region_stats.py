"""How strongly eye activity reaches each scalp region in the raw OSF recordings (no cleaning; studies 1-3, the 27 participants of the paper).

Per trial and electrode: |Pearson r| with the EOG that matches the condition (HEOG for horizontal, VEOG for vertical and
blink trials), and the standard deviation in microvolts. Trials are averaged per electrode, electrodes per region,
sessions per participant, then participants. Writes osf_region_stats.json; rerun only if the OSF data change.

  python osf_region_stats.py --osf DIR/Dataset1_OSF [--jobs 4]
"""
import argparse
import json
import sys
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "super_frontal_v1gan"))
from common_v1g import NAMES19, map_to_19  # noqa: E402
from sfdata.data import osf_trials  # noqa: E402

REGIONS = {"frontal": ["F3", "F4", "F7", "F8", "FZ"], "central": ["C3", "CZ", "C4"],
           "temporal": ["T3", "T4", "T5", "T6"], "parietal": ["P3", "PZ", "P4"], "occipital": ["O1", "O2"]}
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}


def session(path):
    warnings.simplefilter("ignore")
    trials, meta = osf_trials(Path(path))
    rows = map_to_19(meta["channel_names"])
    acc = defaultdict(list)
    for t in trials:
        c = COND[t["condition"]]
        for n, i in zip(NAMES19, rows):
            if i is None:
                continue
            x = t["eeg"][i]; acc[c, n, "sd"].append(float(x.std()))
            if c != "rest":
                acc[c, n, "r"].append(abs(float(np.corrcoef(x, t["eyes"][0 if c == "horizontal" else 1])[0, 1])))
    return Path(path).stem.split("_")[1], {"|".join(k): float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--osf", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    files = sorted(map(str, Path(a.osf).glob("study0[123]/*_prep.set")))
    with Pool(a.jobs) as p:
        res = p.map(session, files, chunksize=1)
    by_p = defaultdict(list)
    for part, d in res:
        by_p[part].append(d)
    parts = {p_: {k: float(np.mean([d[k] for d in ds if k in d])) for k in set().union(*ds)} for p_, ds in by_p.items()}
    out = dict(n_participants=len(parts), n_sessions=len(files), region={}, channel={})
    for c in COND.values():
        for m in ("r", "sd"):
            if c == "rest" and m == "r":
                continue
            for n in NAMES19:
                v = [d[f"{c}|{n}|{m}"] for d in parts.values() if f"{c}|{n}|{m}" in d]
                if v:
                    out["channel"][f"{c}|{n}|{m}"] = float(np.mean(v))
            for g, chs in REGIONS.items():
                v = [np.mean([d[f"{c}|{n}|{m}"] for n in chs if f"{c}|{n}|{m}" in d]) for d in parts.values()
                     if any(f"{c}|{n}|{m}" in d for n in chs)]
                out["region"][f"{c}|{g}|{m}"] = [float(np.mean(v)), float(np.std(v, ddof=1)), len(v)]
    (HERE / "osf_region_stats.json").write_text(json.dumps(out, indent=1))
    print(out["n_participants"], out["n_sessions"])
    for k, v in out["region"].items():
        print(k, np.round(v, 3))


if __name__ == "__main__":
    main()
