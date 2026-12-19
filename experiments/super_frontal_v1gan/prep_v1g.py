"""Prep for Super Frontal V1-GAN: frontal windows of Klados and OSF, with runtime-equivalent VMD of every window.

Window = 1024 samples (5.12 s at 200 Hz), the faculty-report window. VMD (vmdpy, uniform init, tol 1e-6) runs on each
frontal channel of each window exactly as it would at inference (EEG only). Streams = K modes + remainder.
Scale = per recording, median over frontal channels of the robust SD (1.4826 MAD) of the whole recording (EEG only).

  python prep_v1g.py --klados DIR --osf DIR/Dataset1_OSF --out DIR --configs 3_500,3_2000 [--workers N] [--smoke]
Outputs: klados.npz, osf.npz, prep.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common_v1g import BACK, FRONT, WIN, map_to_19, osf_split
from klados_folds import subject_groups, grouped_folds, check

TOL = 1e-6


def vmd_streams(x, K, alpha):
    from vmdpy import VMD
    rms = max(float(np.sqrt(np.mean(x ** 2))), 1e-9)
    u, _, omega = VMD(x / rms, alpha, 0.0, K, 0, 1, TOL)
    u = u * rms
    order = np.argsort(omega[-1])
    u = u[order]
    return np.vstack([u, (x - u.sum(0))[None]]).astype(np.float32), (np.sort(omega[-1]) * 200).astype(np.float32), len(omega)


def job(args):
    x, mask, configs = args            # x (7, T)
    out = {}
    for key in configs:
        K, a = map(int, key.split("_"))
        S = np.zeros((7, K + 1, x.shape[-1]), np.float32); C = np.zeros((7, K), np.float32); its = []
        for c in range(7):
            if mask[c]:
                S[c], C[c], n = vmd_streams(x[c].astype(np.float64), K, a); its.append(n)
        out[key] = (S, C, max(its) if its else 0)
    return out


def robust_scale(x, mask):
    xs = x[mask.astype(bool)]
    mad = np.median(np.abs(xs - np.median(xs, axis=-1, keepdims=True)), axis=-1) * 1.4826
    return float(np.median(mad))


def starts(T):
    return list(range(0, T - WIN + 1, WIN // 2)) if T > WIN * 1.5 else [0, T - WIN]


# v2 physics mixtures: Klados clean EEG + a physiological frontal eye field (lateral column antisymmetric: F7/Fp1/F3
# negative, F8/Fp2/F4 positive, as measured on OSF; vertical column positive, largest at Fp) x the window's Klados EOG.
H_FIELD = np.array([-0.30, 0.30, -0.15, 0.15, -0.45, 0.45, 0.0])      # Fp1 Fp2 F3 F4 F7 F8 Fz
V_FIELD = np.array([1.00, 1.00, 0.50, 0.50, 0.45, 0.45, 0.55])


def phys_mix(s, e, rng):
    A = np.stack([H_FIELD * rng.uniform(0.6, 1.4, 7), V_FIELD * rng.uniform(0.6, 1.4, 7)], 1)
    en = e / (e.std(-1, keepdims=True) + 1e-9)
    w = rng.dirichlet([1.0, 1.0])
    art = A @ (en * w[:, None])
    art *= rng.uniform(0.3, 3.0) * s.std() / (art.std() + 1e-9)
    return (s + art).astype(np.float32)


def klados(d, smoke, n_phys=2):
    X = np.load(Path(d) / "klados_contaminated_eeg.npy").astype(np.float32)
    S = np.load(Path(d) / "klados_pure_eeg.npy").astype(np.float32)
    E = np.concatenate([np.load(Path(d) / "klados_heog.npy"), np.load(Path(d) / "klados_veog.npy")], 1).astype(np.float32)
    groups, _ = subject_groups(S.astype(np.float64)); folds = grouped_folds(groups); check(folds, groups)
    recs = range(4) if smoke else range(len(X))
    w = dict(x=[], s=[], e=[], rec=[], scale=[], phys=[], xb=[], sb=[])
    rng = np.random.default_rng(2026)
    for r in recs:
        m = np.ones(7, bool); sc = robust_scale(X[r][FRONT], m)
        for t0 in starts(X.shape[-1]):
            sw, ew = S[r][FRONT, t0:t0 + WIN], E[r][:, t0:t0 + WIN]
            for p in range(1 + n_phys):
                w["x"].append(X[r][FRONT, t0:t0 + WIN] if p == 0 else phys_mix(sw, ew, rng)); w["s"].append(sw)
                w["e"].append(ew); w["rec"].append(r); w["scale"].append(sc); w["phys"].append(p > 0)
                w["xb"].append(X[r][BACK, t0:t0 + WIN]); w["sb"].append(S[r][BACK, t0:t0 + WIN])
    out = {k: np.array(v) for k, v in w.items()}
    out["mask"] = np.ones((len(out["x"]), 7), bool); out["mask_b"] = np.ones((len(out["x"]), 12), bool)
    return out, folds


def osf(d, smoke):
    from sfdata.data import osf_trials
    split = osf_split()
    sets = sorted(Path(d).glob("study*/*.set"))
    if smoke:
        sets = [p for p in sets if split.get(p.stem.split("_")[1]) in ("train", "val", "test")][:2]
    w = dict(x=[], mask=[], e=[], eev=[], cond=[], sess=[], part=[], split=[], scale=[], trial=[], xb=[], mask_b=[])
    sessions = []
    for p in sets:
        try:
            trials, meta = osf_trials(p)
        except (FileNotFoundError, ValueError, OSError) as err:
            print("skip", p.stem, repr(err)[:120], flush=True); continue
        rows = map_to_19(meta["channel_names"]); fr = [rows[i] for i in FRONT]
        mask = np.array([r is not None for r in fr])
        def front(a):
            o = np.zeros((7, a.shape[-1]), np.float32)
            for c, r in enumerate(fr):
                if r is not None:
                    o[c] = a[r]
            return o
        bk = [rows[i] for i in BACK]; mask_b = np.array([r is not None for r in bk])
        def back(a):
            o = np.zeros((12, a.shape[-1]), np.float32)
            for c, r in enumerate(bk):
                if r is not None:
                    o[c] = a[r]
            return o
        xs = [front(t["eeg"]) for t in trials]
        xbs = [back(t["eeg"]) for t in trials]
        sc = robust_scale(np.concatenate(xs, -1), mask)
        part = meta["participant"]; sp = split.get(part, "none")
        if smoke:
            trials = trials[:12]; sp = ["train", "val"][len(sessions) % 2]
        sessions.append(dict(session=p.stem, participant=part, split=sp, trials=len(trials), present=int(mask.sum())))
        for i, t in enumerate(trials):
            T = t["eeg"].shape[-1]
            ev = t["evaluation_eyes"]
            for t0 in starts(T):
                w["x"].append(xs[i][:, t0:t0 + WIN]); w["mask"].append(mask)
                w["xb"].append(xbs[i][:, t0:t0 + WIN]); w["mask_b"].append(mask_b)
                w["e"].append(t["eyes"][:, t0:t0 + WIN]); w["eev"].append(ev[:, t0:t0 + WIN])
                w["cond"].append(t["condition"]); w["sess"].append(len(sessions) - 1); w["part"].append(part)
                w["split"].append(sp); w["scale"].append(sc); w["trial"].append(i)
    out = {k: np.array(v) for k, v in w.items()}
    return out, sessions


def add_vmd(data, configs, workers):
    t0 = time.time()
    with Pool(workers) as pool:
        res = pool.map(job, [(x, m, configs) for x, m in zip(data["x"], data["mask"])], chunksize=4)
    stats = {}
    for key in configs:
        data[f"vmd_{key}"] = np.stack([r[key][0] for r in res]).astype(np.float16)
        data[f"cen_{key}"] = np.stack([r[key][1] for r in res])
        its = np.array([r[key][2] for r in res])
        stats[key] = dict(cap_rate=float(np.mean(its >= 499)), median_iterations=float(np.median(its)))
    return stats, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klados", required=True); ap.add_argument("--osf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="3_500,3_2000"); ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no_vmd", action="store_true")
    ap.add_argument("--clean_vmd", type=int, default=1, help="also decompose the Klados CLEAN windows (identity loss, replay)")
    ap.add_argument("--n_phys", type=int, default=2, help="physics mixtures per Klados window (v2)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    configs = [] if a.no_vmd else a.configs.split(",")
    kl, folds = klados(a.klados, a.smoke, a.n_phys)
    ks, kt = add_vmd(kl, configs, a.workers) if configs else ({}, 0)
    if a.clean_vmd and configs:
        orig = ~kl["phys"]                       # clean windows repeat across physics copies: decompose once
        tmp = dict(x=kl["s"][orig], mask=kl["mask"][orig])
        add_vmd(tmp, configs, a.workers)
        src = np.cumsum(orig) - 1                # index of each window's original copy
        for key in configs:
            kl[f"svmd_{key}"] = tmp[f"vmd_{key}"][src]
    np.savez(out / "klados.npz", **kl)
    print("klados windows", len(kl["x"]), "vmd seconds", kt, ks, flush=True)
    of, sessions = osf(a.osf, a.smoke)
    os_, ot = add_vmd(of, configs, a.workers) if configs else ({}, 0)
    np.savez(out / "osf.npz", **of)
    print("osf windows", len(of["x"]), "sessions", len(sessions), "vmd seconds", ot, os_, flush=True)
    meta = dict(configs=configs, klados_windows=len(kl["x"]), osf_windows=len(of["x"]), klados_folds=folds,
                vmd_klados=ks, vmd_osf=os_, seconds=dict(klados=kt, osf=ot), sessions=sessions, smoke=a.smoke)
    (out / "prep.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
