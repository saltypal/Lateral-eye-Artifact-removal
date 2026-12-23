"""E2: OSF (Kobler) preparation: 19-channel contract, VMD of every trial, OSF-SemiSim.

Per readable session:
  real   every 8 s trial mapped to the 19-channel 10-20 contract (FP1/FP2 absent -> masked),
         VMD per available channel (same settings as the Klados caches), plus EOG and labels
         kept ONLY for scoring.
  semi   OSF-SemiSim: clean base = each fixation-rest trial with residual ocular activity
         removed by that participant's EOG regression (fitted on their eye-movement trials);
         contaminated = base + B_participant @ EOG of one horizontal, one vertical and one
         blink trial of the same participant. Ground truth = base. EOG is used only here,
         to BUILD the data; no method sees it.
Also writes split.json: participants (not sessions) split 17 train / 3 val / 7 test.

  python osf_prep_stage.py --osf DIR/Dataset1_OSF --out DIR [--workers N] [--limit N]
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common  # noqa: F401
from common import ALPHA, FS, K, MAX_IT, NAMES19, map_to_19
from eog_clean.data import osf_trials
from eog_clean.vmd import rolling_decompose

SEED = 2026
SPLIT_SIZES = dict(test=7, val=3)          # remaining participants train


def vmd_rows(x, mask):
    C, T = x.shape
    streams = np.zeros((C, K + 1, T), np.float32)
    centres = np.zeros((C, K), np.float32)
    hits = 0
    for c in range(C):
        if not mask[c]:
            continue
        modes, remainder, info = rolling_decompose(x[c].astype(np.float64), modes=K, alpha=ALPHA,
                                                   fs=FS, max_iterations=MAX_IT)
        streams[c, :K], streams[c, K] = modes, remainder
        centres[c] = info["centers_hz"]
        hits += int(info["hit_iteration_limit"])
    return streams, centres, hits


def session_job(args):
    path, out, max_per_condition = args
    t0 = time.time()
    try:
        trials, meta = osf_trials(Path(path))
    except (FileNotFoundError, ValueError) as error:
        return dict(session=Path(path).stem, unreadable=repr(error))
    if max_per_condition:  # smoke tests only
        keep, seen = [], {}
        for t in trials:
            if seen.get(t["condition"], 0) < max_per_condition:
                keep.append(t); seen[t["condition"]] = seen.get(t["condition"], 0) + 1
        trials = keep
    rows = map_to_19(meta["channel_names"])
    mask = np.array([r is not None for r in rows])
    T = trials[0]["eeg"].shape[-1]

    def to19(eeg):
        x = np.zeros((19, T), np.float32)
        for i, r in enumerate(rows):
            if r is not None:
                x[i] = eeg[r]
        return x

    X = np.stack([to19(t["eeg"]) for t in trials])
    eyes = np.stack([t["eyes"] for t in trials]).astype(np.float32)
    cond = np.array([t["condition"] for t in trials], np.int8)
    block = np.array([t["block"] if t["block"] is not None else -1 for t in trials], np.int8)
    classes = np.stack([t["artifact_classes"] if t["artifact_classes"] is not None
                        else np.zeros(T) for t in trials]).astype(np.int8)
    hits = 0
    real_vmd, real_cen = [], []
    for x in X:
        s, c, h = vmd_rows(x, mask)
        real_vmd.append(s.astype(np.float16)); real_cen.append(c); hits += h

    # OSF-SemiSim (ground truth by construction)
    eye = np.isin(cond, [2, 3, 4])
    xe = np.concatenate(list(X[eye][:, mask]), -1).astype(np.float64)
    ee = np.concatenate(list(eyes[eye]), -1).astype(np.float64)
    B = np.zeros((19, 2))
    B[mask] = np.linalg.solve(ee @ ee.T, ee @ xe.T).T
    rng = np.random.default_rng(SEED + int(meta["participant"].lstrip("p") or 0) * 100 + len(trials))
    semi_dirty, semi_clean, semi_eyes, semi_type, semi_src = [], [], [], [], []
    for r in np.where(cond == 1)[0]:
        base = X[r] - (B @ eyes[r]).astype(np.float32)
        base[~mask] = 0
        for kind in (2, 3, 4):
            pool = np.where(cond == kind)[0]
            if len(pool) == 0:
                continue
            j = int(rng.choice(pool))
            art = (B @ eyes[j]).astype(np.float32)
            art[~mask] = 0
            semi_dirty.append(base + art); semi_clean.append(base)
            semi_eyes.append(eyes[j]); semi_type.append(kind); semi_src.append((int(r), j))
    semi_vmd, semi_cvmd, semi_cen = [], [], []
    for d, c in zip(semi_dirty, semi_clean):
        s, cen, h = vmd_rows(d, mask); semi_vmd.append(s.astype(np.float16)); semi_cen.append(cen); hits += h
        s, _, h = vmd_rows(c, mask); semi_cvmd.append(s.astype(np.float16)); hits += h
    rec = meta["record"]
    np.savez(Path(out) / f"osf_{rec}.npz",
             mask=mask, B=B, real_x=X, real_vmd=np.stack(real_vmd), real_centres=np.stack(real_cen),
             real_eyes=eyes, real_eval_eyes=np.stack([t["evaluation_eyes"] for t in trials]),
             real_condition=cond, real_block=block, real_classes=classes,
             semi_dirty=np.stack(semi_dirty), semi_clean=np.stack(semi_clean),
             semi_vmd=np.stack(semi_vmd), semi_clean_vmd=np.stack(semi_cvmd),
             semi_centres=np.stack(semi_cen), semi_eyes=np.stack(semi_eyes),
             semi_type=np.array(semi_type, np.int8), semi_source=np.array(semi_src, np.int32))
    info = dict(session=rec, participant=meta["participant"], study=meta["study"],
                channels_present=int(mask.sum()), missing=[NAMES19[i] for i in range(19) if not mask[i]],
                trials=int(len(trials)), conditions={int(k): int((cond == k).sum()) for k in np.unique(cond)},
                semi_windows=len(semi_dirty), vmd_iteration_cap_hits=hits,
                seconds=round(time.time() - t0, 1))
    print(json.dumps(info), flush=True)
    return info


def make_split(infos):
    parts = sorted({i["participant"] for i in infos if "participant" in i})
    order = [parts[k] for k in np.random.default_rng(SEED).permutation(len(parts))]
    n_test, n_val = SPLIT_SIZES["test"], SPLIT_SIZES["val"]
    split = {p: "test" for p in order[:n_test]}
    split.update({p: "val" for p in order[n_test:n_test + n_val]})
    split.update({p: "train" for p in order[n_test + n_val:]})
    sessions = {i["session"]: split[i["participant"]] for i in infos if "participant" in i}
    counts = {s: sum(v == s for v in sessions.values()) for s in ("train", "val", "test")}
    return dict(seed=SEED, unit="participant", participants=split, sessions=sessions,
                session_counts=counts,
                participant_counts={s: sum(v == s for v in split.values()) for s in ("train", "val", "test")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--osf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max_per_condition", type=int, default=0, help="smoke tests only")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(str(Path(a.osf) / "study0*/*_prep.set")))[: a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool:
        infos = pool.map(session_job, [(p_, str(out), a.max_per_condition) for p_ in paths], chunksize=1)
    readable = [i for i in infos if "unreadable" not in i]
    split = make_split(readable)
    (out / "split.json").write_text(json.dumps(split, indent=1))
    summary = dict(stage="E2-osf-prep", seconds=round(time.time() - t0, 1), sessions=infos,
                   readable=len(readable), unreadable=[i for i in infos if "unreadable" in i],
                   split_counts=split["session_counts"], participant_counts=split["participant_counts"],
                   semi_windows=sum(i["semi_windows"] for i in readable),
                   real_trials=sum(i["trials"] for i in readable),
                   vmd=dict(K=K, alpha=ALPHA, max_iterations=MAX_IT))
    (out / "osf_prep.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "sessions"}), flush=True)


if __name__ == "__main__":
    main()
