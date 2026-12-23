"""Baseline rows on a fold's test units (CPU), scored by score_v6 (ADR-005 §13).

  raw | asrpy 5/10/20 (whole head, ungated) | gated asrpy (x + g (ASR10 - x)) | SVMD-FCM | VME-GMETV |
  gated VME-GMETV | SF-Gate (rho = 1, w = 1: front x - g A e, back x + g (ASR10 - x))
SVMD-FCM / VME-GMETV are single-channel blink/EOG methods (src/eog_clean/paper_methods.py, pysdkit): applied to
the present frontal channels, back channels left raw. They run on the base and probe inputs; the cheap rows also on
the robustness inputs.

  python baselines_v6.py --cache DIR --stage0 DIR --folds osf_folds_v6.json --fold 0 --out DIR [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data_v6 as dv
import score_v6 as sc
from common6 import FRONT

ROWS_CHEAP = ["raw", "asr10", "gated_asr", "sf_gate"]
ROWS_BASE = ["asr5", "asr20"]
ROWS_VMD = ["svmd_fcm", "vme_gmetv", "gated_vme"]


def sf_gate_np(x, g, A, e, asr, mask):
    """x (...,19,T), g (...,T), A (...,19,2), e (...,2,T)."""
    out = x.copy()
    eye = np.einsum("...cd,...dt->...ct", A, e)
    out[..., FRONT, :] = x[..., FRONT, :] - g[..., None, :] * eye[..., FRONT, :]
    back = [r for r in range(19) if r not in FRONT]
    out[..., back, :] = x[..., back, :] + g[..., None, :] * (asr[..., back, :] - x[..., back, :])
    return out * mask[:, None]


def _single(args):
    """one channel series -> cleaned series by method."""
    method, sig = args
    from eog_clean.paper_methods import svmd_fcm, vme_gmetv
    sig = np.asarray(sig, float)
    odd = len(sig) % 2                              # pysdkit truncates odd lengths: run on an even length
    try:
        y = (svmd_fcm if method == "svmd_fcm" else vme_gmetv)(sig[: len(sig) - odd], fs=200)[0]
        y = np.concatenate([y, sig[len(sig) - odd:]])
        return np.asarray(y, np.float32), None
    except Exception as err:                       # reported, row falls back to raw for that series
        return np.asarray(sig, np.float32), repr(err)[:120]


def vmd_rows(units, pool):
    """SVMD-FCM and VME-GMETV on present frontal rows of every series (OSF trials, Klados continuous)."""
    jobs, where = [], []
    for ui, u in enumerate(units):
        xs = u["x"] if u["x"].ndim == 3 else u["x"][None]
        for i, xi in enumerate(xs):
            for r in FRONT:
                if u["mask"][r]:
                    for m in ("svmd_fcm", "vme_gmetv"):
                        jobs.append((m, xi[r])); where.append((ui, i, r, m))
    res = pool.map(_single, jobs, chunksize=4)
    outs = {m: [(u["x"] if u["x"].ndim == 3 else u["x"][None]).copy() for u in units] for m in ("svmd_fcm", "vme_gmetv")}
    errs = {}
    for (ui, i, r, m), (y, err) in zip(where, res):
        outs[m][ui][i, r] = y
        if err:
            errs[f"{units[ui]['key']}/{i}/{r}/{m}"] = err
    return outs, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--no_vmd", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    f = a.fold
    folds = dv.load_folds(a.folds)
    S = dv.fold_sets(folds, f)
    have = {p.stem for p in (Path(a.cache) / "osf").glob("*.npz")}
    osf_test = [s for s in S["osf_test"] if s in have]
    kl_test = [r for r in S["kl_test"] if (Path(a.cache) / "klados" / f"rec_{r:02d}.npz").exists()]
    if a.smoke:
        osf_test, kl_test = sorted(have)[-1:], sorted(int(q.stem[4:]) for q in (Path(a.cache) / "klados").glob("rec_*.npz"))[-1:]
    Uo = dv.osf_units(a.cache, osf_test, dv.OSF_VARIANTS)
    Uk = dv.klados_units(a.cache, kl_test, f)
    ex = dv.stage0_extra(a.stage0, f, Uo + Uk, cuts=(10, 5, 20))
    outputs = {r: {} for r in ROWS_CHEAP + ROWS_BASE + ROWS_VMD}
    for u in Uo + Uk:
        e = ex[u["key"]]
        x, g, asr = u["x"], e["g"], e["asr"]
        m = u["mask"][:, None]
        outputs["raw"][u["key"]] = x
        outputs["asr10"][u["key"]] = asr * m
        outputs["gated_asr"][u["key"]] = (x + g[..., None, :] * (asr - x)) * m
        outputs["sf_gate"][u["key"]] = sf_gate_np(x, g, u["A"], u["e"], asr, u["mask"])
        if "asr5" in e:
            outputs["asr5"][u["key"]] = e["asr5"] * m
            outputs["asr20"][u["key"]] = e["asr20"] * m
    errs = {}
    if not a.no_vmd:
        vu = [u for u in Uo if u["variant"] == "base" or u["variant"].startswith("p_")] + Uk
        with Pool(a.workers) as pool:
            outs, errs = vmd_rows(vu, pool)
        for ui, u in enumerate(vu):
            sq = (lambda y: y if u["x"].ndim == 3 else y[0])  # noqa: E731
            outputs["svmd_fcm"][u["key"]] = sq(outs["svmd_fcm"][ui])
            vme = sq(outs["vme_gmetv"][ui])
            outputs["vme_gmetv"][u["key"]] = vme
            g = ex[u["key"]]["g"]
            outputs["gated_vme"][u["key"]] = u["x"] + g[..., None, :] * (vme - u["x"])
    rep = dict(fold=f, rows={}, vmd_errors=len(errs), vmd_error_examples=dict(list(errs.items())[:10]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for row, o in outputs.items():
        if not o:
            continue
        res = sc.score_fold(Uo, Uk, o)
        (out / f"score_{row}_fold{f}.json").write_text(json.dumps(res))
        rep["rows"][row] = sc.summary(res)
        print(row, json.dumps(rep["rows"][row]), flush=True)
    rep["seconds"] = round(time.time() - t0)
    (out / f"baselines_fold{f}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
