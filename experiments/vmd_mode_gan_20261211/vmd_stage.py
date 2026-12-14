"""Stage 1: VMD decomposition caches for 5-fold Klados cross-validation.

For each fold, using TRAIN recordings only:
  * fit the ocular topography B (dirty vs EOG, no clean labels);
  * synthesise N training windows: clean crop + B_jitter @ (gain * EOG crop), random
    offsets/gains, horizontal sign flip, +/-25% topography jitter;
  * add the original fixed windows of the training recordings.
Val/test windows are the original fixed windows (512 context + 1024 scored).
Every window stores VMD (K modes + remainder, float16) of the CONTAMINATED signal, which
is the model's runtime input, and VMD of the clean signal for a subset (identity loss)
and for all val/test windows (clean-input preservation metric).
Also stores, per fold, the median VMD centre per mode on training windows; the matched
filterbank control uses band edges at the midpoints between these centres.

  python vmd_stage.py --klados DIR --out DIR [--n_synth 3000] [--workers 4] [--folds 0,1,2,3,4]
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))  # Kaggle layout
sys.path.insert(0, str(HERE.parents[1] / "src"))  # repository layout
from eog_clean.vmd import rolling_decompose  # noqa: E402
from folds import CONTEXT, SCORED, STARTS, WINDOW, folds  # noqa: E402

K, ALPHA, MAX_IT, FS = 4, 2000, 1000, 200
IDENTITY_N = 600


def load(klados):
    klados = Path(klados)
    sos = butter(4, [0.5, 40], fs=FS, btype="bandpass", output="sos")
    filt = lambda x: sosfiltfilt(sos, x.astype(np.float64), axis=-1)  # noqa: E731
    dirty = filt(np.load(klados / "klados_contaminated_eeg.npy"))
    clean = filt(np.load(klados / "klados_pure_eeg.npy"))
    eog = filt(np.concatenate([np.load(klados / "klados_heog.npy"),
                               np.load(klados / "klados_veog.npy")], 1))
    return dirty, clean, eog


def vmd_window(x):
    streams = np.empty((x.shape[0], K + 1, x.shape[1]), np.float32)
    centres = np.empty((x.shape[0], K), np.float32)
    flags = 0
    for c in range(x.shape[0]):
        modes, remainder, info = rolling_decompose(x[c], modes=K, alpha=ALPHA, fs=FS,
                                                   max_iterations=MAX_IT)
        streams[c, :K], streams[c, K] = modes, remainder
        centres[c] = info["centers_hz"]
        flags += int(info["hit_iteration_limit"])
    return streams, centres, flags


def _job(x):
    return vmd_window(x)


def windows_fixed(dirty, clean, eog, recs):
    items, keys = [], []
    for n in recs:
        for s in STARTS:
            sl = slice(s - CONTEXT, s + SCORED)
            items.append((dirty[n][:, sl], clean[n][:, sl], eog[n][:, sl]))
            keys.append((n, s))
    return items, keys


def build_fold(spec, dirty, clean, eog, n_synth, pool, out):
    t0 = time.time()
    f = spec["fold"]
    rng = np.random.default_rng(1000 + f)
    x = np.concatenate([dirty[n] for n in spec["train"]], -1)
    e = np.concatenate([eog[n] for n in spec["train"]], -1)
    B = np.linalg.solve(e @ e.T, e @ x.T).T
    synth = []
    for _ in range(n_synth):
        n, m = rng.choice(spec["train"]), rng.choice(spec["train"])
        s, t = rng.integers(0, dirty.shape[-1] - WINDOW, 2)
        c = clean[n][:, s:s + WINDOW]
        ee = eog[m][:, t:t + WINDOW] * rng.uniform(0.5, 1.5, (2, 1))
        if rng.random() < 0.5:
            ee[0] *= -1
        Bj = B * (1 + 0.25 * rng.standard_normal(B.shape))
        synth.append((c + Bj @ ee, c, ee))
    fixed, fixed_keys = windows_fixed(dirty, clean, eog, spec["train"])
    train = synth + fixed
    payload, cap_hits = {}, {}
    for name, items, keys in (("train", train, [(-1, -1)] * len(synth) + fixed_keys),
                              ("val",) + windows_fixed(dirty, clean, eog, spec["val"]),
                              ("test",) + windows_fixed(dirty, clean, eog, spec["test"])):
        d = np.stack([i[0] for i in items])
        c = np.stack([i[1] for i in items])
        res = pool.map(_job, list(d), chunksize=4)
        n_id = IDENTITY_N if name == "train" else len(items)
        cres = pool.map(_job, list(c[:n_id]), chunksize=4)
        payload.update({
            f"{name}_dirty": d.astype(np.float32),
            f"{name}_clean": c.astype(np.float32),
            f"{name}_eog": np.stack([i[2] for i in items]).astype(np.float32),
            f"{name}_vmd": np.stack([r[0] for r in res]).astype(np.float16),
            f"{name}_centres": np.stack([r[1] for r in res]),
            f"{name}_clean_vmd": np.stack([r[0] for r in cres]).astype(np.float16),
            f"{name}_keys": np.array(keys, np.int32),
        })
        flags = sum(r[2] for r in res)
        cap_hits[name] = dict(hits=int(flags), decompositions=len(res) * d.shape[1])
        print(f"fold {f} {name}: {len(items)} windows, VMD iteration-cap hits {flags}", flush=True)
    centre_median = np.median(payload["train_centres"].reshape(-1, K), 0)
    np.savez(out / f"fold{f}.npz", topography=B, centre_median=centre_median, **payload)
    meta = dict(fold=f, train=spec["train"], val=spec["val"], test=spec["test"], n_synth=n_synth,
                vmd=dict(K=K, alpha=ALPHA, max_iterations=MAX_IT), iteration_cap_hits=cap_hits, centre_median_hz=centre_median.tolist(),
                seconds=round(time.time() - t0, 1))
    (out / f"fold{f}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klados", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_synth", type=int, default=3000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--folds", default="0,1,2,3,4")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirty, clean, eog = load(a.klados)
    specs = folds()
    with Pool(a.workers) as pool:
        for f in map(int, a.folds.split(",")):
            build_fold(specs[f], dirty, clean, eog, a.n_synth, pool, out)


if __name__ == "__main__":
    main()
