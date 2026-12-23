"""E3c: evaluation-only inputs for the neural-loss tests (CPU, after both teacher jobs).

The deployed pipeline is VMD -> VMD-RASR teacher -> student, so a fair clean-input or probe
test must run the TEACHER on the test input too. This stage computes, with each fold's /
OSF's selected teacher configuration:
  Klados test windows (all 5 folds):
    clean input   teacher removal + kappa when the CLEAN window is the input
    probes        x + p for p in {alpha burst 10 Hz, theta burst 6 Hz, ERP-like wave}, each at
                  5% of the channel's clean RMS: VMD of x + p, teacher removal + kappa
  OSF-SemiSim clean windows (every session): teacher removal + kappa on clean input.
It also scores the teacher itself on these tests (clean-input change, probe retention).

  python eval_inputs_stage.py --klados D --cache D --teacher D --osf D --osf_teacher D --out D
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common  # noqa: F401
from common import FS, regions_present
from folds import CONTEXT, WINDOW, folds
from metrics import clean_input_change, probe_retention
from teacher import WIN_LEN, BlockASR, calibrate, confidence, ocular_basis, refine, robust_sigma
from teacher_klados_stage import REGIONS, calib_streams, streams_of
from teacher_osf_stage import load_session
from vmd_stage import load as load_klados
from vmd_stage import vmd_window

CHUNK = 32
SC = slice(CONTEXT, WINDOW)
PROBES = ("alpha_burst_10Hz", "theta_burst_6Hz", "erp_like")
G = {}


def parse_cut(cut):
    """{'frontal/1': 5, ...} or a config name 'vmd_rasr_5_10_20_l1' -> ({(region, stream): c}, lam)."""
    if isinstance(cut, str):
        parts = cut.split("_")
        val = lambda s: None if s == "None" else float(s)  # noqa: E731
        cF, cP, c2, lam = val(parts[2]), val(parts[3]), val(parts[4]), float(parts[5][1:])
        return {("frontal", 1): cF, ("nonfrontal", 1): cP, ("frontal", 2): c2, ("nonfrontal", 2): c2}, lam
    return {(k.split("/")[0], int(k.split("/")[1])): v for k, v in cut.items()}, None


def fit_needed(calib, regions, cut, sigma_rows=None):
    blocks = {}
    for (region, stream), c in cut.items():
        rows = regions[region]
        if c is None or len(rows) < 2:
            continue
        try:
            cal = calibrate(calib[rows, stream], FS, WIN_LEN[stream])
        except Exception:
            cal = None
        blocks[(region, stream)] = BlockASR(cal, c, FS, CHUNK)
    return blocks


def teacher_apply(streams, cut, lam, regions, blocks, sigma, basis, mask):
    T = streams.shape[-1]
    d_raw = np.zeros((19, 3, T))
    for (region, stream), b in blocks.items():
        rows = regions[region]
        X = streams[rows, stream]
        d_raw[rows, stream] = X - b.transform(X)
    d_ref = refine(d_raw, sigma, lam)
    return d_ref, confidence(d_raw, d_ref, sigma, basis, mask)


def probe_set(clean, rng):
    """Three known signals at 5% of each channel's clean RMS, inside the scored part."""
    T = clean.shape[-1]
    t = np.arange(T) / FS
    amp = 0.05 * np.sqrt((clean[:, SC] ** 2).mean(-1, keepdims=True))
    c0 = CONTEXT + int(rng.integers(150, 1024 - 350))
    win = np.zeros(T)
    win[c0 - 100:c0 + 100] = np.hanning(200)
    ph = rng.uniform(0, 2 * np.pi)
    alpha = win * np.sin(2 * np.pi * 10 * t + ph)
    theta = win * np.sin(2 * np.pi * 6 * t + ph)
    erp = np.exp(-0.5 * ((np.arange(T) - c0) / 20) ** 2) - 0.6 * np.exp(-0.5 * ((np.arange(T) - c0 - 50) / 30) ** 2)
    out = []
    for w in (alpha, theta, erp):
        w = w / (np.sqrt((w[SC] ** 2).mean()) + 1e-12)
        out.append(amp * w[None])
    return np.stack(out).astype(np.float32)          # (P, 19, T)


def klados_job(task):
    f, n, items = task
    cfg = G["cfg"][f]
    cal_streams = calib_streams(G["dirty"][n])
    blocks = fit_needed(cal_streams, REGIONS, cfg["cut"])
    sigma = np.array([[robust_sigma(cal_streams[c, s]) for s in range(3)] for c in range(19)])
    basis, mask = G["basis"][f], np.ones(19, bool)
    rng = np.random.default_rng(1000 * f + n)
    res = []
    for i, x, y, cvmd in items:
        d_c, k_c = teacher_apply(streams_of(y, cvmd), cfg["cut"], cfg["lam"], REGIONS, blocks, sigma, basis, mask)
        P = probe_set(y, rng)
        ps, pc, ph, pk = [], [], [], []
        for p in P:
            st, cen, _ = vmd_window(x + p)
            d_p, k_p = teacher_apply(streams_of(x + p, st), cfg["cut"], cfg["lam"], REGIONS, blocks, sigma, basis, mask)
            ps.append(st.astype(np.float16))
            pc.append(np.concatenate([cen, np.zeros((19, 1), np.float32)], 1))
            ph.append(d_p[:, 1:3].astype(np.float16))
            pk.append(k_p.astype(np.float16))
        res.append((i, d_c[:, 1:3].astype(np.float16), k_c.astype(np.float16), P,
                    np.stack(ps), np.stack(pc), np.stack(ph), np.stack(pk)))
    return f, res


def osf_job(path):
    d = load_session(path)
    mask = d["mask"]
    present = regions_present(mask)
    regions = {"frontal": present["frontal"], "nonfrontal": present["nonfrontal"]}
    cut, lam = G["osf_cut"], G["osf_lam"]
    calib = np.concatenate([np.stack([d["real_x"][i].astype(float), d["real_vmd"][i][:, 0].astype(float),
                                      d["real_vmd"][i][:, 1].astype(float)], 1) for i in d["calib_idx"]], -1)
    blocks = fit_needed(calib, regions, cut)
    sigma = np.ones((19, 3))
    for c in np.where(mask)[0]:
        sigma[c] = [robust_sigma(calib[c, s]) for s in range(3)]
    n = len(d["semi_clean"])
    T = d["semi_clean"].shape[-1]
    hint = np.zeros((n, 19, 2, T), np.float16)
    kap = np.zeros((n, 19, T), np.float16)
    for j in range(n):
        streams = np.stack([d["semi_clean"][j].astype(float), d["semi_clean_vmd"][j][:, 0].astype(float),
                            d["semi_clean_vmd"][j][:, 1].astype(float)], 1)
        d_ref, k = teacher_apply(streams, cut, lam, regions, blocks, sigma, G["osf_basis"], mask)
        hint[j], kap[j] = d_ref[:, 1:3].astype(np.float16), k.astype(np.float16)
    rec = Path(path).stem.replace("osf_", "")
    np.savez(Path(G["out"]) / f"eval_osf_{rec}.npz", clean_hint=hint, clean_kappa=kap)
    rows = np.where(mask)[0]
    Y = d["semi_clean"].astype(float)
    TC = Y - hint.astype(float).sum(2)
    return rec, clean_input_change(TC[:, rows], Y[:, rows])


def main():
    p = argparse.ArgumentParser()
    for k in ("klados", "cache", "teacher", "osf", "osf_teacher", "out"):
        p.add_argument("--" + k, required=k in ("klados", "cache", "teacher", "out"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    G["out"] = str(out)
    if a.tiny:
        import teacher
        teacher.FIT_STEPS = [0.05, 0.05]
    fold_ids = [int(f) for f in a.folds.split(",")]
    dirty, _, _ = load_klados(a.klados)
    G["dirty"], G["cfg"], G["basis"] = dirty, {}, {}
    tasks, caches = [], {}
    for f in fold_ids:
        meta = json.loads((Path(a.teacher) / f"teacher_fold{f}.json").read_text())
        cut, _ = parse_cut(meta["config"]["cut"])
        G["cfg"][f] = dict(cut=cut, lam=float(meta["config"]["lam"]))
        tz = np.load(Path(a.teacher) / f"teacher_fold{f}.npz")
        G["basis"][f] = tz["basis"]
        z = np.load(Path(a.cache) / f"fold{f}.npz")
        caches[f] = dict(x=z["test_dirty"], y=z["test_clean"], keys=z["test_keys"], teacher=tz["test_teacher"])
        groups = {}
        for i, (n, s) in enumerate(z["test_keys"]):
            groups.setdefault(int(n), []).append((i, z["test_dirty"][i].astype(float), z["test_clean"][i].astype(float),
                                                   z["test_clean_vmd"][i]))
        if a.tiny:
            groups = dict(list(groups.items())[:1])
        tasks += [(f, n, items) for n, items in groups.items()]
    with Pool(a.workers) as pool:
        results = pool.map(klados_job, tasks, chunksize=1)
    report = dict(stage="E3c-eval-inputs", klados={}, osf={})
    for f in fold_ids:
        c = caches[f]
        nwin, T = len(c["keys"]), c["x"].shape[-1]
        P = len(PROBES)
        arr = dict(clean_hint=np.zeros((nwin, 19, 2, T), np.float16), clean_kappa=np.zeros((nwin, 19, T), np.float16),
                   probe=np.zeros((nwin, P, 19, T), np.float32), probe_streams=np.zeros((nwin, P, 19, 5, T), np.float16),
                   probe_centres=np.zeros((nwin, P, 19, 5), np.float32), probe_hint=np.zeros((nwin, P, 19, 2, T), np.float16),
                   probe_kappa=np.zeros((nwin, P, 19, T), np.float16))
        done = np.zeros(nwin, bool)
        for ff, res in results:
            if ff != f:
                continue
            for i, ch, ck, pr, ps, pc, ph, pk in res:
                arr["clean_hint"][i], arr["clean_kappa"][i], arr["probe"][i] = ch, ck, pr
                arr["probe_streams"][i], arr["probe_centres"][i], arr["probe_hint"][i], arr["probe_kappa"][i] = ps, pc, ph, pk
                done[i] = True
        np.savez(out / f"eval_klados_fold{f}.npz", probe_names=np.array(PROBES), done=done, **arr)
        # the teacher's own clean-input change and probe retention on these windows
        idx = np.where(done)[0]
        Y, X = c["y"][idx].astype(float), c["x"][idx].astype(float)
        TC = Y - arr["clean_hint"][idx].astype(float).sum(2)
        TX = X - c["teacher"][idx].astype(float).sum(2)
        probes = {}
        for j, name in enumerate(PROBES):
            TP = X + arr["probe"][idx, j] - arr["probe_hint"][idx, j].astype(float).sum(2)
            probes[name] = probe_retention(TP[..., SC], TX[..., SC], arr["probe"][idx, j][..., SC])
        report["klados"][str(f)] = dict(windows=int(done.sum()), teacher_clean_input_change=clean_input_change(TC[..., SC], Y[..., SC]),
                                        teacher_probe_retention=probes, config=str(G["cfg"][f]))
        print(f"fold {f}: {int(done.sum())} windows", json.dumps(report["klados"][str(f)]["teacher_clean_input_change"]), flush=True)
    if a.osf and a.osf_teacher:
        e3 = json.loads((Path(a.osf_teacher) / "e3_osf.json").read_text())
        name = e3["selected"]["vmd_rasr"]
        G["osf_cut"], G["osf_lam"] = parse_cut(name)
        split = json.loads((Path(a.osf) / "split.json").read_text())["sessions"]
        paths = sorted(str(q) for q in Path(a.osf).glob("osf_*.npz"))
        arts = []
        for q in paths:
            if split.get(Path(q).stem.replace("osf_", "")) == "train" or not any(v == "train" for v in split.values()):
                z = np.load(q)
                arts.append(np.concatenate(list(z["semi_dirty"] - z["semi_clean"]), -1))
        G["osf_basis"] = ocular_basis(np.concatenate(arts, -1))
        if a.tiny:
            paths = paths[:1]
        with Pool(a.workers) as pool:
            for rec, cic in pool.imap_unordered(osf_job, paths):
                report["osf"][rec] = dict(teacher_clean_input_change=cic)
        report["osf_config"] = name
    report["seconds"] = round(time.time() - t0, 1)
    (out / "eval_inputs.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"done in {report['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
