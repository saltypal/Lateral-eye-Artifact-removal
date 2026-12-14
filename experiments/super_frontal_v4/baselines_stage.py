"""v4 scoring, part 1 (account B, dataset only): every comparison method on the same test material,
with the v4 metric suite. Part 2 (merge) adds the trained corrector's saved outputs.

Test material
  Klados   all 53 recordings x 3 published windows (each recording is a test recording in exactly one
           grouped fold, so pooled over folds = all windows); scored segment 512:1536
  OSF      the 7 test participants: OSF-SemiSim windows (ground truth) and real trials (block 2)
Methods (EEG only at run time)
  raw | asr_all_10 | asr_all_20 (whole-head ASR) | asr_back_10 (ASR on non-frontal only = our back stage)
  svmd_fcm_front | vme_gmetv_front (published VMD-family methods, EEG-only adaptations, frontal channels)
ASR calibration: Klados = the recording itself (meegkit clean-window selection); OSF = block-1 rest.

  python baselines_stage.py --klados DIR --osf DIR --out DIR [--workers N] [--methods a,b] [--smoke]
"""

import argparse
import glob
import json
import os
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common4  # noqa: F401
from common4 import FRONTAL19, NONFRONTAL19, osf_split
import score_lib as sl
import vmd_stage as vs
from metrics import clean_input_change, neural_loss_report, snr_db, rrmse_t, rrmse_f, cc
from teacher import BlockASR, calibrate
from teacher_klados_stage import full_metrics
from teacher_osf_stage import real_score

METHODS = ["raw", "asr_all_10", "asr_all_20", "asr_back_10", "svmd_fcm_front", "vme_gmetv_front"]
SC = slice(512, 1536)


def make_ctx(calib_x, mask):
    """ASR calibrations (all present rows / non-frontal present rows) from calibration data (C, T)."""
    rows_all = [c for c in range(19) if mask[c]]
    rows_back = [c for c in NONFRONTAL19 if mask[c]]
    ctx = dict(mask=mask, rows_all=rows_all, rows_back=rows_back)
    try:
        ctx["cal_all"] = calibrate(calib_x[rows_all], 200, 0.5)
        ctx["cal_back"] = calibrate(calib_x[rows_back], 200, 0.5)
    except Exception as e:
        ctx["cal_error"] = repr(e)
    return ctx


def apply(method, x, ctx):
    y = np.array(x, float, copy=True)
    if method == "raw":
        return y
    if method.startswith("asr_"):
        which, cut = ("all", 10) if method == "asr_all_10" else ("all", 20) if method == "asr_all_20" else ("back", 10)
        cal = ctx.get(f"cal_{which}")
        rows = ctx[f"rows_{which}"]
        if cal is None:
            raise RuntimeError("ASR calibration failed: " + ctx.get("cal_error", "?"))
        y[rows] = BlockASR(cal, cut, 200, 32).transform(x[rows])
        return y
    from eog_clean.paper_methods import svmd_fcm, vme_gmetv
    fn = svmd_fcm if method == "svmd_fcm_front" else vme_gmetv
    for c in FRONTAL19:
        if ctx["mask"][c]:
            y[c] = fn(x[c], 200)[0]
    return y


def run_methods(items, ctx, methods):
    """items: list of (C, T) arrays -> {method: (n, C, T) or error string}."""
    out = {}
    for m in methods:
        try:
            out[m] = np.stack([apply(m, x, ctx) for x in items]).astype(np.float32)
        except Exception:
            out[m] = "error: " + traceback.format_exc(limit=2)
    return out


def klados_job(args):
    n, dirty, clean, eog, methods = args
    ctx = make_ctx(dirty, np.ones(19, bool))
    W = [(dirty[:, s - vs.CONTEXT:s + vs.SCORED], clean[:, s - vs.CONTEXT:s + vs.SCORED], eog[:, s - vs.CONTEXT:s + vs.SCORED])
         for s in vs.STARTS]
    return dict(n=n, d=run_methods([w[0] for w in W], ctx, methods), c=run_methods([w[1] for w in W], ctx, methods),
                y=np.stack([w[1] for w in W]), x=np.stack([w[0] for w in W]), e=np.stack([w[2] for w in W]),
                calibration=ctx.get("cal_all", {}).get("status", ctx.get("cal_error")))


def osf_job(args):
    npz, methods, out = args
    t0 = time.time()
    d = dict(np.load(npz))
    rec = Path(npz).stem[4:]
    mask, cond, block = d["mask"].astype(bool), d["real_condition"], d["real_block"]
    cal_idx = np.where((cond == 1) & (block == 1))[0]
    sc_idx = np.where(block == 2)[0]
    if len(cal_idx) < 3 or len(sc_idx) == 0:
        rest = np.where(cond == 1)[0]
        cal_idx = rest[: max(3, len(rest) // 2)]
        sc_idx = np.setdiff1d(np.arange(len(cond)), cal_idx)
    ctx = make_ctx(np.concatenate(list(d["real_x"][cal_idx].astype(float)), -1), mask)
    X = d["real_x"][sc_idx].astype(float)
    real = run_methods(list(X), ctx, methods)
    semi = run_methods(list(d["semi_dirty"].astype(float)), ctx, methods)
    semi_c = run_methods(list(d["semi_clean"].astype(float)), ctx, methods)
    rows = [c for c in range(19) if mask[c]]
    fr, nf = [rows.index(c) for c in FRONTAL19 if mask[c]], [rows.index(c) for c in NONFRONTAL19 if mask[c]]
    ev, cnd = d["real_eval_eyes"][sc_idx].astype(float), cond[sc_idx]
    Ys = d["semi_clean"].astype(float)
    res = dict(session=rec, calibration=ctx.get("cal_all", {}).get("status", ctx.get("cal_error")), methods={})
    for m in methods:
        if isinstance(real[m], str) or isinstance(semi[m], str):
            res["methods"][m] = dict(error=real[m] if isinstance(real[m], str) else semi[m]); continue
        O, S = real[m], semi[m]
        r = dict(real=real_score([x[rows] for x in X], [o[rows] for o in O], list(ev), cnd, fr, nf),
                 per_mode=sl.per_mode_eog_corr(O, ev, cnd, mask), spike=sl.spike_residual(X, O, ev, cnd, mask),
                 higuchi_rest_change=float(np.mean([abs(sl.higuchi_rows(O[i], [c for c in FRONTAL19 if mask[c]])
                                                        - sl.higuchi_rows(X[i], [c for c in FRONTAL19 if mask[c]]))
                                                    for i in np.where(cnd == 1)[0]])) if (cnd == 1).any() else None)
        fr19, nf19 = [c for c in FRONTAL19 if mask[c]], [c for c in NONFRONTAL19 if mask[c]]
        r["semi"] = dict(snr_whole=snr_db(S[:, rows], Ys[:, rows]), snr_frontal=snr_db(S[:, fr19], Ys[:, fr19]),
                         snr_nonfrontal=snr_db(S[:, nf19], Ys[:, nf19]), rrmse_t=rrmse_t(S[:, rows], Ys[:, rows]),
                         rrmse_f=rrmse_f(S[:, rows], Ys[:, rows]), cc=cc(S[:, rows], Ys[:, rows]),
                         neural_loss=neural_loss_report(S[:, rows], Ys[:, rows], d["semi_eyes"].astype(float)),
                         clean_input_change=None if isinstance(semi_c[m], str) else clean_input_change(semi_c[m][:, rows], Ys[:, rows]),
                         higuchi_dev=float(np.mean([abs(sl.higuchi_rows(S[i], fr19) - sl.higuchi_rows(Ys[i], fr19)) for i in range(len(S))])))
        res["methods"][m] = r
        np.savez_compressed(Path(out) / f"osf_{rec}_{m}.npz", real=O.astype(np.float16), semi=S.astype(np.float16), real_idx=sc_idx)
    res["seconds"] = round(time.time() - t0, 1)
    (Path(out) / f"osf_{rec}.json").write_text(json.dumps(res, default=float))
    print(json.dumps(dict(session=rec, seconds=res["seconds"], errors=[m for m, v in res["methods"].items() if "error" in v])), flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klados", required=True)
    p.add_argument("--osf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    methods = a.methods.split(",")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # ---------- OSF: prep the 7 test sessions (same code and seed as v3 E2), then score
    import osf_prep_stage
    split = osf_split()["sessions"]
    test = [q for q in sorted(glob.glob(str(Path(a.osf) / "study0*/*_prep.set"))) if split.get(Path(q).stem) == "test"]
    test = test[:1] if a.smoke else test
    prep = out / "osf_prep_test"; prep.mkdir(exist_ok=True)
    with Pool(a.workers) as pool:
        todo = [q for q in test if not (prep / f"osf_{Path(q).stem}.npz").exists()]
        pool.map(osf_prep_stage.session_job, [(q, str(prep), 2 if a.smoke else 0) for q in todo], chunksize=1)
        jobs = [(str(z), methods, str(out)) for z in sorted(prep.glob("osf_*.npz")) if not (out / f"{z.stem}.json").exists()]
        list(pool.imap_unordered(osf_job, jobs))
    osf = [json.loads(f.read_text()) for f in sorted(out.glob("osf_study*.json"))]
    # ---------- Klados
    dirty, clean, eog = vs.load(a.klados)
    recs = range(3) if a.smoke else range(len(dirty))
    if not (out / "klados.json").exists():
        with Pool(a.workers) as pool:
            R = sorted(pool.map(klados_job, [(n, dirty[n], clean[n], eog[n], methods) for n in recs], chunksize=1), key=lambda r: r["n"])
        Y, Xd, E = np.concatenate([r["y"] for r in R]), np.concatenate([r["x"] for r in R]), np.concatenate([r["e"] for r in R])
        keys = np.array([(r["n"], s) for r in R for s in vs.STARTS])
        kl = dict(calibration={r["n"]: r["calibration"] for r in R}, methods={})
        for m in methods:
            errs = [r["d"][m] for r in R if isinstance(r["d"][m], str)] + [r["c"][m] for r in R if isinstance(r["c"][m], str)]
            if errs:
                kl["methods"][m] = dict(error=errs[0], n_errors=len(errs)); continue
            O, CI = np.concatenate([r["d"][m] for r in R]), np.concatenate([r["c"][m] for r in R])
            met = full_metrics(O, Y, E, CI, Y)
            met["per_record_snr_whole"] = {int(n): snr_db(O[keys[:, 0] == n][..., SC], Y[keys[:, 0] == n][..., SC]) for n in recs}
            met["higuchi_dev_frontal"] = float(np.mean([abs(sl.higuchi_rows(O[i][:, SC], FRONTAL19) - sl.higuchi_rows(Y[i][:, SC], FRONTAL19)) for i in range(len(O))]))
            kl["methods"][m] = met
            np.savez_compressed(out / f"klados_{m}.npz", out=O[..., SC].astype(np.float16), keys=keys)
        (out / "klados.json").write_text(json.dumps(kl, default=float))
    kl = json.loads((out / "klados.json").read_text())
    # ---------- summary
    summ = {}
    for m in methods:
        k = kl["methods"].get(m, {})
        os_ = [s["methods"][m] for s in osf if m in s["methods"] and "error" not in s["methods"][m]]
        med = lambda f: float(np.nanmedian([f(v) for v in os_])) if os_ else None  # noqa: E731
        summ[m] = dict(
            klados=None if "error" in k else dict(snr_whole=k.get("snr_whole"), snr_frontal=k.get("snr_frontal"),
                                                  snr_nonfrontal=k.get("snr_nonfrontal"), higuchi_dev_frontal=k.get("higuchi_dev_frontal")),
            klados_error=k.get("error"),
            osf_semi=dict(snr_whole=med(lambda v: v["semi"]["snr_whole"]), snr_frontal=med(lambda v: v["semi"]["snr_frontal"]),
                          snr_nonfrontal=med(lambda v: v["semi"]["snr_nonfrontal"])),
            osf_real=dict(horizontal_frontal=med(lambda v: v["real"].get("horizontal", {}).get("frontal", np.nan)),
                          blink_frontal=med(lambda v: v["real"].get("blink", {}).get("frontal", np.nan)),
                          vertical_frontal=med(lambda v: v["real"].get("vertical", {}).get("frontal", np.nan)),
                          rest_waveform_change=med(lambda v: v["real"]["rest"].get("waveform_change", np.nan)),
                          spike_output_ratio=med(lambda v: (v["spike"] or {}).get("output_ratio", np.nan)),
                          spike_input_ratio=med(lambda v: (v["spike"] or {}).get("input_ratio", np.nan))),
            osf_sessions_ok=len(os_))
    res = dict(stage="baselines", methods=methods, summary=summ, seconds=round(time.time() - t0, 1))
    (out / "baselines.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
