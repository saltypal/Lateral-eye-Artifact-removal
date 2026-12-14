"""Tiny fold0.npz with the same layout as the Kaggle VMD caches, for local smoke tests only.
Synthetic windows use an exact copy of vmd_stage.build_fold's generator (first n draws)."""
import sys
from pathlib import Path
import numpy as np
import common  # noqa: F401
from folds import CONTEXT, SCORED, WINDOW, folds
from vmd_stage import load, vmd_window

def main(klados, out, n_synth=2, n_test=1):
    dirty, clean, eog = load(klados)
    spec = folds()[0]
    rng = np.random.default_rng(1000)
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
    def fixed(recs):
        items, keys = [], []
        for n in recs:
            for s in [2000, 3024, 4048]:
                sl = slice(s - CONTEXT, s + SCORED)
                items.append((dirty[n][:, sl], clean[n][:, sl], eog[n][:, sl])); keys.append((n, s))
        return items, keys
    payload = {}
    for name, (items, keys) in (("train", (synth, [(-1, -1)] * n_synth)),
                                ("val", fixed(spec["val"][:1])), ("test", fixed(spec["test"][:n_test]))):
        d = np.stack([i[0] for i in items]); c = np.stack([i[1] for i in items])
        res = [vmd_window(w) for w in d]; cres = [vmd_window(w) for w in c]
        payload.update({f"{name}_dirty": d.astype(np.float32), f"{name}_clean": c.astype(np.float32),
                        f"{name}_eog": np.stack([i[2] for i in items]).astype(np.float32),
                        f"{name}_vmd": np.stack([r[0] for r in res]).astype(np.float16),
                        f"{name}_centres": np.stack([r[1] for r in res]),
                        f"{name}_clean_vmd": np.stack([r[0] for r in cres]).astype(np.float16),
                        f"{name}_keys": np.array(keys, np.int32)})
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "fold0.npz", topography=B, centre_median=np.zeros(4), **payload)
    print("smoke cache written", {k: v.shape for k, v in payload.items() if k.endswith("_vmd")})

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
