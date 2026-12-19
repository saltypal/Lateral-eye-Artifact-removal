"""Baselines on exactly the test windows used for the trained arms (frontal channels).

  raw          no cleaning
  vme_gmetv    VME (alpha 20000, 0 Hz mode) + GMETV on each frontal channel and window (single-channel, EEG only)
  eog_reg      per-window least-squares regression on the REAL HEOG/VEOG (oracle: needs EOG at inference;
               circular on Klados, whose contamination is exactly linear in that EOG)
Klados: each recording is scored in the fold where it is a test recording. OSF: the 7 test participants.

  python baselines_v1g.py --prep DIR --out DIR [--workers N] [--smoke]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import score_v1g as sc


def vme_window(args):
    x, mask = args
    from sfdata.vme_gmetv import vme_gmetv
    y = x.copy()
    for c in range(len(x)):
        if mask[c]:
            try:
                y[c] = vme_gmetv(x[c].astype(np.float64))[0]
            except Exception:          # noqa: BLE001  (solver failure -> leave channel unchanged, counted below)
                y[c] = np.nan
    return y


def eog_reg(x, e, mask):
    y = x.copy()
    for w in range(len(x)):
        A = np.vstack([e[w], np.ones(x.shape[-1])]).T
        coef, *_ = np.linalg.lstsq(A, x[w].T, rcond=None)
        y[w] = x[w] - (A[:, :2] @ coef[:2]).T
    return y * mask[..., None]


def methods(x, e, mask, workers):
    t0 = time.time()
    with Pool(workers) as p:
        v = np.stack(p.map(vme_window, list(zip(x, mask)), chunksize=4))
    fails = int(np.isnan(v).any(-1).sum())
    v = np.where(np.isnan(v), x, v)
    return dict(raw=x, vme_gmetv=v, eog_reg=eog_reg(x, e, mask)), dict(vme_failures=fails, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    meta = json.loads((Path(a.prep) / "prep.json").read_text())
    kl = np.load(Path(a.prep) / "klados.npz"); of = np.load(Path(a.prep) / "osf.npz")
    res = dict(klados={}, osf={}, info={})
    km = kl["mask"].astype(bool)
    outs, info = methods(kl["x"], kl["e"], km, a.workers)
    res["info"]["klados"] = info
    phys = kl["phys"].astype(bool) if "phys" in kl else np.zeros(len(kl["rec"]), bool)
    res["kphys"] = {}
    for f in meta["klados_folds"]:
        for key, sel in (("klados", ~phys), ("kphys", phys)):
            idx = np.where(np.isin(kl["rec"], f["test"]) & sel)[0]
            if a.smoke and len(idx) == 0:
                idx = np.where(sel)[0]
            if len(idx):
                res[key][f["fold"]] = {m: sc.klados(y[idx], kl["s"][idx], kl["x"][idx], km[idx], kl["rec"][idx]) for m, y in outs.items()}
    split = of["split"]
    idx = np.where(split == "test")[0] if not a.smoke else np.arange(len(split))
    om = of["mask"][idx].astype(bool)
    outs, info = methods(of["x"][idx], of["e"][idx], om, a.workers)
    res["info"]["osf"] = info
    res["osf"] = {m: sc.osf(y, of["x"][idx], of["eev"][idx], of["cond"][idx], om, of["part"][idx]) for m, y in outs.items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "baselines.json").write_text(json.dumps(res))
    for m in outs:
        k = np.mean([res["klados"][f][m]["snr"] for f in res["klados"]]); o = res["osf"][m]
        print(f"{m:>10} Klados SNR {k:.2f} | OSF H/V/B {o.get('corr_H', np.nan):.3f}/{o.get('corr_V', np.nan):.3f}/"
              f"{o.get('corr_B', np.nan):.3f} rest {o.get('rest_change', np.nan):.3f}", flush=True)
    print(json.dumps(res["info"]))


if __name__ == "__main__":
    main()
