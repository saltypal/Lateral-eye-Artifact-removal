"""Job 7: per-mode EOG corr / spike residual / Higuchi on the student's saved OSF real-test outputs.

Window order matches Data4._osf (sorted osf_*.npz, test sessions, real_* concatenated).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common4 import FRONTAL19
import score_lib as sl


def load_test(osf):
    split = json.loads((Path(osf) / "split.json").read_text())["sessions"]
    out = []
    for path in sorted(Path(osf).glob("osf_*.npz")):
        rec = path.stem[4:]
        if split.get(rec) != "test":
            continue
        z = np.load(path)
        out.append(dict(rec=rec, mask=z["mask"].astype(bool), x=z["real_x"].astype(float),
                        ev=z["real_eval_eyes"].astype(float), cond=z["real_condition"], block=z["real_block"]))
    return out


def run_job(args):
    run_dir, osf = args
    t0 = time.time()
    f = Path(run_dir) / "osf_real_test_outputs.npz"
    if not f.is_file():
        return Path(run_dir).name, dict(error="no osf_real_test_outputs.npz")
    z = np.load(f)
    O, S = z["out"].astype(float), z["session"]
    res, off = {}, 0
    for d in load_test(osf):
        n = len(d["x"])
        Os = O[off:off + n]
        assert (S[off:off + n] == d["rec"]).all(), f"order mismatch at {d['rec']}"
        off += n
        idx = np.where(d["block"] == 2)[0]
        if len(idx) == 0:
            idx = np.arange(n)
        X, Y, ev, cnd, m = d["x"][idx], Os[idx], d["ev"][idx], d["cond"][idx], d["mask"]
        fr = [c for c in FRONTAL19 if m[c]]
        rest = np.where(cnd == 1)[0]
        res[d["rec"]] = dict(
            per_mode=sl.per_mode_eog_corr(list(Y), list(ev), cnd, m),
            per_mode_input=sl.per_mode_eog_corr(list(X), list(ev), cnd, m),
            spike=sl.spike_residual(list(X), list(Y), list(ev), cnd, m),
            higuchi_rest_change=float(np.mean([abs(sl.higuchi_rows(Y[i], fr) - sl.higuchi_rows(X[i], fr)) for i in rest]))
            if len(rest) else None)
    assert off == len(O), f"{off} windows matched, {len(O)} saved"
    print(f"{Path(run_dir).name} done {time.time() - t0:.0f}s", flush=True)
    return Path(run_dir).name, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--osf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    dirs = sorted({str(q.parent) for r in a.runs for q in Path(r).rglob("osf_real_test_outputs.npz")})
    print(len(dirs), "runs", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        allres = dict(ex.map(run_job, [(d, a.osf) for d in dirs]))
    (out / "student_extra.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
