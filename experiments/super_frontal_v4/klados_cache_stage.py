"""Klados VMD caches for v4: subject-grouped 5-fold CV (G1) + lateralised training re-mix (G2).

Same file format as the v3/E0 caches (`fold{f}.npz`, keys train_/val_/test_ dirty, clean, eog, vmd,
centres, clean_vmd, keys), so the student data loader is unchanged. Differences from E0:
  * folds come from klados_folds.grouped_folds (no subject pair on both sides of a split);
  * half of the synthetic training windows use a LATERALISED topography: the HEOG weight of
    left-hemisphere channels is made negative and of right-hemisphere channels positive, as measured
    on real OSF (Klados ships left = right); the other half keep the fitted Klados topography;
  * K / alpha come from the AutoVMD choice (default 4 / 2000 = E0 settings);
  * a finished fold is skipped on rerun (cache by fold).
Val/test windows are the published Klados windows, untouched.

  python klados_cache_stage.py --klados DIR --out DIR [--K 4 --alpha 2000] [--n_synth 3000] [--folds 0,1,2,3,4]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common4  # noqa: F401
from common4 import LEFT19, RIGHT19
import vmd_stage as vs
from klados_folds import check, grouped_folds, subject_groups


def _job(x):
    return vs.vmd_window(x)


def lateralise(B):
    Bl = B.copy()
    Bl[LEFT19, 0] = -np.abs(B[LEFT19, 0])
    Bl[RIGHT19, 0] = np.abs(B[RIGHT19, 0])
    return Bl


def build_fold(spec, dirty, clean, eog, n_synth, pool, out):
    t0 = time.time()
    f = spec["fold"]
    rng = np.random.default_rng(4000 + f)
    x = np.concatenate([dirty[n] for n in spec["train"]], -1)
    e = np.concatenate([eog[n] for n in spec["train"]], -1)
    B = np.linalg.solve(e @ e.T, e @ x.T).T
    Blat = lateralise(B)
    synth, lat = [], []
    for _ in range(n_synth):
        n, m = rng.choice(spec["train"]), rng.choice(spec["train"])
        s, t = rng.integers(0, dirty.shape[-1] - vs.WINDOW, 2)
        c = clean[n][:, s:s + vs.WINDOW]
        ee = eog[m][:, t:t + vs.WINDOW] * rng.uniform(0.5, 1.5, (2, 1))
        if rng.random() < 0.5:
            ee[0] *= -1
        is_lat = rng.random() < 0.5
        Bj = (Blat if is_lat else B) * (1 + 0.25 * rng.standard_normal(B.shape))
        synth.append((c + Bj @ ee, c, ee)); lat.append(is_lat)
    fixed, fixed_keys = vs.windows_fixed(dirty, clean, eog, spec["train"])
    payload, cap_hits = {}, {}
    for name, items, keys in (("train", synth + fixed, [(-1, -1)] * len(synth) + fixed_keys),
                              ("val",) + vs.windows_fixed(dirty, clean, eog, spec["val"]),
                              ("test",) + vs.windows_fixed(dirty, clean, eog, spec["test"])):
        d = np.stack([i[0] for i in items]); c = np.stack([i[1] for i in items])
        res = pool.map(_job, list(d), chunksize=4)
        n_id = vs.IDENTITY_N if name == "train" else len(items)
        cres = pool.map(_job, list(c[:n_id]), chunksize=4)
        payload.update({
            f"{name}_dirty": d.astype(np.float32), f"{name}_clean": c.astype(np.float32),
            f"{name}_eog": np.stack([i[2] for i in items]).astype(np.float32),
            f"{name}_vmd": np.stack([r[0] for r in res]).astype(np.float16),
            f"{name}_centres": np.stack([r[1] for r in res]),
            f"{name}_clean_vmd": np.stack([r[0] for r in cres]).astype(np.float16),
            f"{name}_keys": np.array(keys, np.int32)})
        cap_hits[name] = dict(hits=int(sum(r[2] for r in res)), decompositions=len(res) * d.shape[1])
        print(f"fold {f} {name}: {len(items)} windows, cap hits {cap_hits[name]['hits']}", flush=True)
    payload["train_lateralised"] = np.array(lat + [False] * len(fixed))
    centre_median = np.median(payload["train_centres"].reshape(-1, vs.K), 0)
    tmp = out / f"fold{f}.tmp.npz"
    np.savez(tmp, topography=B, topography_lateralised=Blat, centre_median=centre_median, **payload)
    tmp.rename(out / f"fold{f}.npz")
    meta = dict(fold=f, train=spec["train"], val=spec["val"], test=spec["test"], n_synth=n_synth,
                lateralised_fraction=float(np.mean(lat)), vmd=dict(K=vs.K, alpha=vs.ALPHA, max_iterations=vs.MAX_IT),
                iteration_cap_hits=cap_hits, centre_median_hz=centre_median.tolist(), seconds=round(time.time() - t0, 1))
    (out / f"fold{f}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klados", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--alpha", type=float, default=2000)
    p.add_argument("--n_synth", type=int, default=3000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--smoke", action="store_true", help="2 recordings per split, local tests only")
    a = p.parse_args()
    vs.K, vs.ALPHA = a.K, a.alpha                       # set before the pool forks
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dirty, clean, eog = vs.load(a.klados)
    groups, mutual = subject_groups(clean)
    specs = grouped_folds(groups)
    check(specs, groups)
    (out / "folds.json").write_text(json.dumps(dict(groups=groups, mutual_pairs=mutual, folds=specs,
                                                    rule="components of mutual-NN clean covariance pairs + (2k,2k+1)"), indent=1))
    print("groups", len(groups), "sizes", sorted(map(len, groups)), flush=True)
    with Pool(a.workers) as pool:
        for f in map(int, a.folds.split(",")):
            if (out / f"fold{f}.npz").exists() and (out / f"fold{f}.json").exists():
                print("fold", f, "cached, skipped", flush=True); continue
            spec = {k: (v[:2] if a.smoke and isinstance(v, list) else v) for k, v in specs[f].items()}
            build_fold(spec, dirty, clean, eog, a.n_synth, pool, out)


if __name__ == "__main__":
    main()
