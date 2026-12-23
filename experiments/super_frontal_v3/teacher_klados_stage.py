"""E3 (Klados): develop the regional VMD-ASR teacher and write teacher streams for the student.

EEG only at every step that produces an output; clean EEG and EOG are used only to SCORE
configurations and to learn the ocular basis used by the confidence score (training folds).

Steps
 A  per recording: VMD of the full 27 s dirty record (4 windows, same VMD settings as the
    caches) -> calibration streams [broadband, mode 1, mode 2]; one ASR calibration per
    (region, stream). Regions: frontal, non-frontal, and 'all' (whole-head control only).
 B  all 159 fixed windows (53 recordings x 3) from the fold caches' test parts.
 C  ASR removals for every (region, stream, cutoff) block, on dirty and on clean windows;
    GMETV refinement for the regional mode blocks.
 D  score ~200 configurations (raw; broadband whole-head / regional; mode whole-head;
    regional mode = ours; regional mode + GMETV = VMD-RASR) on the scored 1024 samples.
 E  per fold: pick each family's best configuration on the fold's NON-test recordings
    (pooled whole-head SNR); score it on the fold's test recordings; pool over folds
    (every recording tested once) -> full metric suite incl. neural loss.
 F  per fold: apply the fold's selected VMD-RASR to every cached window (train incl.
    synthetic, val, test) -> teacher removal (modes 1-2) + confidence kappa.

  python teacher_klados_stage.py --klados DIR --cache DIR --out DIR [--workers N] [--tiny]
"""

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common  # noqa: F401  (sets sys.path)
from common import FRONTAL19, FS, NONFRONTAL19
from folds import CONTEXT, SCORED, WINDOW, folds
from metrics import (band_power_error_db, cc, clean_input_change, neural_loss_report,
                     rrmse_f, rrmse_t, snr_db, wilcoxon_holm)
from teacher import (WIN_LEN, BlockASR, calibrate, confidence, ocular_basis, refine,
                     robust_sigma)
from vmd_stage import load as load_klados
from vmd_stage import vmd_window

REGIONS = {"frontal": FRONTAL19, "nonfrontal": NONFRONTAL19, "all": list(range(19))}
GRID_CUT = {0: [5, 10, 20, 30], 1: [3, 5, 10, 20], 2: [10, 20]}
LAMBDAS = [1.0, 3.0]
CHUNK = 32
SC = slice(CONTEXT, WINDOW)          # scored part of a 1536-sample window
G = {}                               # fork-shared globals for workers


# ---------------------------------------------------------------- A: calibration
def calib_streams(x):
    """Full 27 s record -> (19, 3, T) [broadband, u1, u2] via 4 cache-identical windows."""
    T = x.shape[-1]
    starts = [0, WINDOW, 2 * WINDOW, T - WINDOW]
    parts = []
    for i, s in enumerate(starts):
        streams, _, _ = vmd_window(x[:, s:s + WINDOW])
        if i < 3:
            parts.append(streams[:, :2])
        else:
            parts.append(streams[:, :2, 3 * WINDOW - s:])
    modes = np.concatenate(parts, -1)
    return np.concatenate([x[:, None, :], modes], 1)


def calib_job(n):
    cal_streams = calib_streams(G["dirty"][n])
    cals, status = {}, {}
    for region, rows in REGIONS.items():
        for stream in (0, 1, 2):
            try:
                cals[(region, stream)] = calibrate(cal_streams[rows, stream], FS, WIN_LEN[stream])
                status[f"{region}/{stream}"] = cals[(region, stream)]["status"]
            except Exception as error:
                cals[(region, stream)] = None
                status[f"{region}/{stream}"] = f"failed: {type(error).__name__}"
    sigma = np.array([[robust_sigma(cal_streams[c, s]) for s in range(3)] for c in range(19)])
    return n, cals, sigma, status


# ---------------------------------------------------------------- C: grid removals
def streams_of(signal, vmd):
    return np.stack([signal.astype(float), vmd[:, 0].astype(float), vmd[:, 1].astype(float)], 1)


def window_job(i):
    """All block removals (+ GMETV for regional mode blocks) for fixed window i."""
    w = G["fixed"][i]
    cals, sigma = G["cals"][w["rec"]], G["sigma"][w["rec"]]
    out = {}
    for tag, streams in (("dirty", streams_of(w["dirty"], w["vmd"])),
                         ("clean", streams_of(w["clean"], w["clean_vmd"]))):
        for region, rows in REGIONS.items():
            for stream, cuts in G["grid"].items():
                for cut in cuts:
                    b = BlockASR(cals[(region, stream)], cut, FS, CHUNK)
                    X = streams[rows, stream]
                    rem = X - b.transform(X)
                    out[(tag, region, stream, cut, 0.0)] = rem.astype(np.float32)
                    if region != "all" and stream in (1, 2):
                        for lam in G["lambdas"]:
                            d = np.zeros((len(rows), 3, X.shape[1]))
                            d[:, stream] = rem
                            r = refine(d, sigma[rows], lam, streams=(stream,))
                            out[(tag, region, stream, cut, lam)] = r[:, stream].astype(np.float32)
    return i, out


# ---------------------------------------------------------------- D: configurations
def configurations(grid, lambdas):
    cfgs = [dict(name="raw", family="raw", cut={}, lam=0.0)]
    for c in grid[0]:
        cfgs.append(dict(name=f"bb_whole_{c}", family="broadband_whole", cut={("all", 0): c}, lam=0.0))
        cfgs.append(dict(name=f"bb_regional_{c}", family="broadband_regional",
                         cut={("frontal", 0): c, ("nonfrontal", 0): c}, lam=0.0))
    for c1, c2 in itertools.product(grid[1], grid[2] + [None]):
        cfgs.append(dict(name=f"mode_whole_{c1}_{c2}", family="mode_whole",
                         cut={("all", 1): c1, ("all", 2): c2}, lam=0.0))
    for cF, cP, c2 in itertools.product(grid[1], grid[1] + [None], grid[2] + [None]):
        cut = {("frontal", 1): cF, ("nonfrontal", 1): cP, ("frontal", 2): c2, ("nonfrontal", 2): c2}
        cfgs.append(dict(name=f"mode_regional_{cF}_{cP}_{c2}", family="mode_regional", cut=cut, lam=0.0))
        for lam in lambdas:
            cfgs.append(dict(name=f"vmd_rasr_{cF}_{cP}_{c2}_l{lam:g}", family="vmd_rasr", cut=cut, lam=lam))
    return cfgs


def removal(rem, cfg, tag, T):
    """Total removal (19, T) for one configuration from the cached block removals."""
    d = np.zeros((19, T))
    for (region, stream), cut in cfg["cut"].items():
        if cut is None:
            continue
        lam = cfg["lam"] if (region != "all" and stream in (1, 2)) else 0.0
        key = (tag, region, stream, cut, lam)
        if key in rem:
            d[REGIONS[region]] += rem[key]
    return d


# ---------------------------------------------------------------- F: teacher streams
def teacher_job(task):
    """Teacher removal + kappa for a group of cached windows sharing one calibration record."""
    n, items = task
    cals, sigma = G["cals"][n], G["sigma"][n]
    cfg, basis = G["cfg"], G["basis"]
    res = []
    for split, idx in items:
        arr = G["cache"]
        x, vmd = arr[f"{split}_dirty"][idx], arr[f"{split}_vmd"][idx]
        streams = streams_of(x, vmd)
        d_raw = np.zeros((19, 3, x.shape[-1]))
        for (region, stream), cut in cfg["cut"].items():
            if cut is None:
                continue
            rows = REGIONS[region]
            X = streams[rows, stream]
            d_raw[rows, stream] = X - BlockASR(cals[(region, stream)], cut, FS, CHUNK).transform(X)
        d_ref = refine(d_raw, sigma, cfg["lam"])
        kappa = confidence(d_raw, d_ref, sigma, basis, np.ones(19, bool))
        res.append((split, idx, d_ref[:, 1:3].astype(np.float16), kappa.astype(np.float16)))
    return res


def synth_plan(spec, dirty, eog, n_synth):
    """Replays vmd_stage.build_fold's RNG to recover each synthetic window's clean record."""
    rng = np.random.default_rng(1000 + spec["fold"])
    x = np.concatenate([dirty[n] for n in spec["train"]], -1)
    e = np.concatenate([eog[n] for n in spec["train"]], -1)
    B = np.linalg.solve(e @ e.T, e @ x.T).T
    plan = []
    for _ in range(n_synth):
        n, m = rng.choice(spec["train"]), rng.choice(spec["train"])
        s, t = rng.integers(0, dirty.shape[-1] - WINDOW, 2)
        rng.uniform(0.5, 1.5, (2, 1))
        rng.random()
        rng.standard_normal(B.shape)
        plan.append((int(n), int(s)))
    return plan


# ---------------------------------------------------------------- main
def full_metrics(O, Y, E, CI, Ycl):
    nl = neural_loss_report(O[..., SC], Y[..., SC], E[..., SC])
    cic = clean_input_change(CI[..., SC], Ycl[..., SC])
    return dict(
        snr_frontal=snr_db(O[:, FRONTAL19][..., SC], Y[:, FRONTAL19][..., SC]),
        snr_nonfrontal=snr_db(O[:, NONFRONTAL19][..., SC], Y[:, NONFRONTAL19][..., SC]),
        snr_whole=snr_db(O[..., SC], Y[..., SC]),
        rrmse_t=rrmse_t(O[..., SC], Y[..., SC]), rrmse_f=rrmse_f(O[..., SC], Y[..., SC]),
        cc=cc(O[..., SC], Y[..., SC]),
        band_power_error_db=band_power_error_db(O[..., SC], Y[..., SC]),
        neural_loss=nl, clean_input_change=cic)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klados", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--tiny", action="store_true", help="smoke test: small grid, few windows")
    p.add_argument("--skip_streams", action="store_true")
    p.add_argument("--stream_teacher", default="vmd_rasr", choices=["vmd_rasr", "vmd_rasr_safe"])
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fold_ids = [int(f) for f in a.folds.split(",")]
    specs = folds()
    dirty, clean, eog = load_klados(a.klados)
    G.update(dirty=dirty, grid=GRID_CUT, lambdas=LAMBDAS)
    if a.tiny:
        import teacher
        teacher.FIT_STEPS = [0.05, 0.05]
        G.update(grid={0: [20], 1: [5, 20], 2: [20]}, lambdas=[1.0])

    # B: fixed windows from the caches' test parts
    fixed = []
    for f in fold_ids:
        z = np.load(Path(a.cache) / f"fold{f}.npz")
        for i, (n, s) in enumerate(z["test_keys"]):
            fixed.append(dict(rec=int(n), start=int(s), fold=f, dirty=z["test_dirty"][i].astype(float),
                              clean=z["test_clean"][i].astype(float), eog=z["test_eog"][i].astype(float),
                              vmd=z["test_vmd"][i], clean_vmd=z["test_clean_vmd"][i]))
    recs = sorted({w["rec"] for w in fixed})
    print(f"fixed windows: {len(fixed)} from {len(recs)} recordings", flush=True)

    # A: calibrations for every recording that any step needs
    need = set(recs)
    plans = {}
    if not a.skip_streams:
        for f in fold_ids:
            z = np.load(Path(a.cache) / f"fold{f}.npz")
            n_synth = int((z["train_keys"][:, 0] < 0).sum())
            plan = synth_plan(specs[f], dirty, eog, n_synth)
            tc = z["train_clean"]
            bad = sum(not np.array_equal(clean[n][:, s:s + WINDOW].astype(np.float32), tc[i])
                      for i, (n, s) in enumerate(plan))
            if bad:
                raise RuntimeError(f"fold {f}: synthetic replay mismatch in {bad}/{n_synth} windows")
            plans[f] = plan
            need |= {n for n, _ in plan} | {int(k[0]) for k in z["train_keys"] if k[0] >= 0}
            need |= {int(k[0]) for k in z["val_keys"]} | {int(k[0]) for k in z["test_keys"]}
    with Pool(a.workers) as pool:
        res = pool.map(calib_job, sorted(need), chunksize=1)
    G["cals"] = {n: c for n, c, _, _ in res}
    G["sigma"] = {n: s for n, _, s, _ in res}
    cal_status = {str(n): st for n, _, _, st in res}
    print(f"calibrated {len(need)} recordings in {time.time() - t0:.0f}s", flush=True)

    # C: block removals for the fixed windows
    G["fixed"] = fixed
    with Pool(a.workers) as pool:
        rems = dict(pool.map(window_job, range(len(fixed)), chunksize=1))
    print(f"grid removals done in {time.time() - t0:.0f}s", flush=True)

    # D: score all configurations on every fixed window (scored part)
    cfgs = configurations(G["grid"], G["lambdas"])
    Y = np.stack([w["clean"] for w in fixed])
    X = np.stack([w["dirty"] for w in fixed])
    E = np.stack([w["eog"] for w in fixed])
    rec_of = np.array([w["rec"] for w in fixed])
    T = X.shape[-1]
    sig_e = {r: (Y[:, rows][..., SC] ** 2).sum((1, 2)) for r, rows in (("F", FRONTAL19), ("NF", NONFRONTAL19))}
    grid_rows = []
    err = {}
    for cfg in cfgs:
        O = np.stack([X[i] - removal(rems[i], cfg, "dirty", T) for i in range(len(fixed))])
        CI = np.stack([Y[i] - removal(rems[i], cfg, "clean", T) for i in range(len(fixed))])
        e = {r: ((O[:, rows] - Y[:, rows])[..., SC] ** 2).sum((1, 2)) for r, rows in (("F", FRONTAL19), ("NF", NONFRONTAL19))}
        ce = ((CI - Y)[..., SC] ** 2).sum((1, 2))
        err[cfg["name"]] = (e["F"], e["NF"], ce)
        grid_rows.append(dict(name=cfg["name"], family=cfg["family"],
                              snr_whole=float(10 * np.log10((sig_e["F"].sum() + sig_e["NF"].sum()) / (e["F"].sum() + e["NF"].sum()))),
                              snr_frontal=float(10 * np.log10(sig_e["F"].sum() / e["F"].sum())),
                              snr_nonfrontal=float(10 * np.log10(sig_e["NF"].sum() / e["NF"].sum())),
                              clean_input_change=float(np.sqrt(ce.sum() / (sig_e["F"].sum() + sig_e["NF"].sum())))))
    print(f"scored {len(cfgs)} configurations in {time.time() - t0:.0f}s", flush=True)

    # E: per-fold selection on non-test recordings, scoring on test recordings
    families = ["raw", "broadband_whole", "broadband_regional", "mode_whole", "mode_regional", "vmd_rasr"]
    by_family = {fam: [c for c in cfgs if c["family"] == fam] for fam in families}
    selected = {fam: {} for fam in families + ["vmd_rasr_safe"]}
    for f in fold_ids:
        test = set(specs[f]["test"])
        sel = np.array([r not in test for r in rec_of])
        if not sel.any():           # tiny mode only
            sel = np.ones(len(rec_of), bool)
        for fam, cs in by_family.items():
            def score(c):
                eF, eNF, _ = err[c["name"]]
                return 10 * np.log10((sig_e["F"][sel].sum() + sig_e["NF"][sel].sum()) / (eF[sel].sum() + eNF[sel].sum()))
            selected[fam][f] = max(cs, key=score)
        # conservative teacher: same family, clean-input change <= 5% on the selection set
        def cic(c):
            ce = err[c["name"]][2]
            return np.sqrt(ce[sel].sum() / (sig_e["F"][sel].sum() + sig_e["NF"][sel].sum()))
        safe = [c for c in by_family["vmd_rasr"] if cic(c) <= 0.05] or by_family["raw"]
        selected["vmd_rasr_safe"][f] = max(safe, key=lambda c: 10 * np.log10(
            (sig_e["F"][sel].sum() + sig_e["NF"][sel].sum()) / (err[c["name"]][0][sel].sum() + err[c["name"]][1][sel].sum())))
    results, per_rec = {}, {}
    for fam in families + ["vmd_rasr_safe"]:
        O, CI, idx = [], [], []
        for i, w in enumerate(fixed):
            cfg = selected[fam][w["fold"]]
            O.append(X[i] - removal(rems[i], cfg, "dirty", T))
            CI.append(Y[i] - removal(rems[i], cfg, "clean", T))
            idx.append(i)
        O, CI = np.stack(O), np.stack(CI)
        results[fam] = full_metrics(O, Y, E, CI, Y)
        results[fam]["selected_per_fold"] = {str(f): selected[fam][f]["name"] for f in fold_ids}
        per_rec[fam] = [snr_db(O[rec_of == r][..., SC], Y[rec_of == r][..., SC]) for r in recs]
        print(fam, json.dumps({k: round(v, 3) for k, v in results[fam].items() if isinstance(v, float)}), flush=True)
    stats = wilcoxon_holm(per_rec, "vmd_rasr") if len(recs) > 5 else []
    report = dict(stage="E3-klados", seconds=round(time.time() - t0, 1), recordings=recs,
                  calibration_status=cal_status, grid=grid_rows, results=results,
                  per_recording_snr_whole=per_rec, wilcoxon_vs_vmd_rasr=stats,
                  settings=dict(grid={str(k): v for k, v in G["grid"].items()}, lambdas=G["lambdas"],
                                chunk=CHUNK, win_len={str(k): v for k, v in WIN_LEN.items()},
                                selection="pooled whole-head SNR on the fold's non-test recordings"))
    (out / "e3_klados.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote e3_klados.json ({time.time() - t0:.0f}s)", flush=True)
    if a.skip_streams:
        return

    # F: teacher streams with each fold's selected VMD-RASR configuration
    for f in fold_ids:
        z = np.load(Path(a.cache) / f"fold{f}.npz")
        cache = {k: z[k] for k in z.files if k.endswith(("_dirty", "_vmd", "_keys", "_clean"))}
        tr = cache["train_dirty"] - cache["train_clean"]
        basis = ocular_basis(np.concatenate(list(tr[..., SC]), -1))
        cfg = selected[a.stream_teacher][f]
        G.update(cache=cache, cfg=cfg, basis=basis)
        groups = {}
        for split in ("train", "val", "test"):
            keys = cache[f"{split}_keys"]
            for idx, (n, s) in enumerate(keys):
                n = plans[f][idx][0] if (split == "train" and n < 0) else int(n)
                groups.setdefault(n, []).append((split, idx))
        tasks = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        payload = {f"{s}_{k}": None for s in ("train", "val", "test") for k in ("teacher", "kappa")}
        shapes = {s: len(cache[f"{s}_keys"]) for s in ("train", "val", "test")}
        for s in ("train", "val", "test"):
            payload[f"{s}_teacher"] = np.zeros((shapes[s], 19, 2, WINDOW), np.float16)
            payload[f"{s}_kappa"] = np.zeros((shapes[s], 19, WINDOW), np.float16)
            payload[f"{s}_calib_rec"] = np.full(shapes[s], -1, np.int32)
        with Pool(a.workers) as pool:
            for res in pool.imap_unordered(teacher_job, tasks, chunksize=1):
                for split, idx, d, k in res:
                    payload[f"{split}_teacher"][idx] = d
                    payload[f"{split}_kappa"][idx] = k
        for n, items in groups.items():
            for split, idx in items:
                payload[f"{split}_calib_rec"][idx] = n
        np.savez(out / f"teacher_fold{f}.npz", basis=basis, **payload)
        meta = dict(fold=f, config=dict(name=cfg["name"], cut={f"{r}/{s}": c for (r, s), c in cfg["cut"].items()},
                                        lam=cfg["lam"]), windows=shapes, seconds=round(time.time() - t0, 1))
        (out / f"teacher_fold{f}.json").write_text(json.dumps(meta, indent=1))
        print("teacher streams", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
