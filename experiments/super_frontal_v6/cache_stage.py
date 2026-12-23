"""Stage 0a (CPU): fold-independent caches + OSF-EOG physics mixtures per fold (ADR-005 §4 steps 1-4, §12).

Streams and templates are NOT stored: they are the vmdpy filters at the cached centres, applied on the fly
(vmd_templates.torch_apply). Stored per window: pre-processed EEG, vmdpy centres of each frontal channel, EEG-only eye
estimate (e, A), and - for training/scoring only - EOG, clean EEG, labels, teacher beta.

OSF input variants (all through the full EEG-only pipeline: VMD centres and eye estimate recomputed):
  base; probes p_slow / p_theta / p_alpha (probe retention, ADR-005 §11); robustness r_white, r_emg, r_amp05,
  r_amp2, r_line, r_drop (§13).

  python cache_stage.py --osf DIR/Dataset1_OSF --klados DIR/klados --folds osf_folds_v6.json --out DIR [--workers N]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common6 import (BACK, FRONT, FS, IDX, K, SEED, WIN, bandpass, eeg_scale, load_klados, load_osf_session,
                     window_starts)
import eye_estimate as ee
import labels_v6 as lb
import physics_v6 as ph
import teacher_v6 as tv
from vmd_templates import run_vmd

CAP = 499
VARIANTS = ["base", "p_slow", "p_theta", "p_alpha", "r_white", "r_emg", "r_amp05", "r_amp2", "r_line", "r_drop"]
N_KPHYS, N_OPHYS = 5, 5
TOPO = {
    "p_slow": {"FP1": 1, "FP2": 1, "F3": .6, "F4": .6, "FZ": .6, "F7": .4, "F8": .4, "C3": .2, "C4": .2, "CZ": .2},
    "p_theta": {"FZ": 1, "F3": .7, "F4": .7, "FP1": .5, "FP2": .5, "F7": .4, "F8": .4, "CZ": .6, "C3": .4, "C4": .4},
    "p_alpha": {"O1": 1, "O2": 1, "PZ": 1, "P3": .8, "P4": .8, "CZ": .4, "C3": .4, "C4": .4, "FZ": .3, "F3": .3,
                "F4": .3, "FP1": .2, "FP2": .2},
}
FREQ = {"p_slow": (2.0, 0.5), "p_theta": (6.0, 0.3), "p_alpha": (10.0, 0.3)}       # Hz, Gaussian sigma (s)


def centres_of(x, mask):
    """x (19, T) one window -> centres (7, K), iterations (7,)."""
    c = np.zeros((len(FRONT), K), np.float32)
    it = np.zeros(len(FRONT), np.int16)
    for j, r in enumerate(FRONT):
        if mask[r]:
            c[j], _, it[j] = run_vmd(x[r])
    return c, it


def probe(kind, T, centre, amp):
    f, sig = FREQ[kind]
    t = (np.arange(T) - centre) / FS
    w = amp * np.exp(-0.5 * (t / sig) ** 2) * np.sin(2 * np.pi * f * t)
    topo = np.zeros(19)
    for n, v in TOPO[kind].items():
        topo[IDX[n]] = v
    return (topo[:, None] * w[None]).astype(np.float32)


def variant(kind, x, mask, lab, cond, rng, scale):
    """-> (x_v (N,19,T), mask_v (19,), meta)."""
    N, C, T = x.shape
    if kind == "base":
        return x, mask, {}
    if kind.startswith("p_"):
        d = np.zeros_like(x)
        where = []
        for i in range(N):
            ev = np.where(lab[i])[0]
            calm = np.where(~lab[i][400:T - 400])[0] + 400
            if cond[i] > 1 and len(ev):          # eye trial: probe overlaps an eye event
                c = int(rng.choice(ev))
            else:                                 # rest trial: probe in a calm stretch
                c = int(rng.choice(calm)) if len(calm) else T // 2
            c = int(np.clip(c, 300, T - 300))
            d[i] = probe(kind, T, c, 0.2 * scale)
            where.append(bool(lab[i][c]))
        d[:, ~mask] = 0
        return x + d, mask, dict(probe=d, on_event=np.array(where))
    if kind == "r_white":
        return x + np.where(mask[:, None], bandpass(rng.normal(0, 0.1 * scale, x.shape)), 0).astype(np.float32), mask, {}
    if kind == "r_emg":
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, [20, 40], fs=FS, btype="bandpass", output="sos")
        n = sosfiltfilt(sos, rng.normal(0, 1, x.shape), axis=-1)
        env = np.abs(sosfiltfilt(butter(2, 1, fs=FS, output="sos"), rng.normal(0, 1, (N, 1, T)), axis=-1))
        sites = np.zeros(19); sites[[IDX[c] for c in ("F7", "F8", "T3", "T4", "T5", "T6")]] = 1
        n = n * env / (n.std() * env.mean() + 1e-12) * 0.3 * scale * sites[:, None]
        return (x + np.where(mask[:, None], n, 0)).astype(np.float32), mask, {}
    if kind == "r_amp05":
        return (x * 0.5).astype(np.float32), mask, {}
    if kind == "r_amp2":
        return (x * 2.0).astype(np.float32), mask, {}
    if kind == "r_line":
        t = np.arange(T) / FS
        line = 0.5 * scale * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi, (N, 19, 1)))
        return bandpass(x + np.where(mask[:, None], line, 0)).astype(np.float32), mask, {}
    if kind == "r_drop":
        m = mask.copy()
        present = [r for r in BACK if mask[r]]
        m[rng.choice(present, int(rng.integers(1, 4)), replace=False)] = False
        return np.where(m[:, None], x, 0).astype(np.float32), m, {}
    raise ValueError(kind)


def osf_job(args):
    path, out, smoke = args
    t0 = time.time()
    s = load_osf_session(path)
    if smoke:                                  # smoke test: 3-5 trials per condition per block (unequal across sessions)
        n_keep = 3 + sum(map(ord, Path(path).stem)) % 3
        keep = np.concatenate([np.where((s["cond"] == c) & (s["block"] == b))[0][:n_keep] for c in (1, 2, 3, 4)
                               for b in np.unique(s["block"])])
        s = {k: (v[np.sort(keep)] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(s["cond"]) and k != "mask"
                 else v) for k, v in s.items()}
    x, mask, cond = s["x"], s["mask"], s["cond"]
    lab = lb.expert_labels(s["classes"], cond)
    half, policy = ee.halves(cond, s["block"])
    base_models, fit_meta = ee.crossfit_models(x, mask, half)
    scale = eeg_scale(x, mask)
    rng = np.random.default_rng(SEED + int(s["participant"][1:]) * 7 + len(x))
    save = dict(x=x, mask=mask, eog=s["eog"], eog_eval=s["eog_eval"], cond=cond, block=s["block"],
                classes=s["classes"], lab=lab, half=half, scale=np.float32(scale))
    caps = {}
    for v in VARIANTS:
        xv, mv, extra = variant(v, x, mask, lab, cond, rng, scale)
        models = base_models if (mv == mask).all() else ee.crossfit_models(x, mv, half)[0]
        e, A = ee.apply_trials(models, half, xv)
        cen = np.zeros((len(x), len(FRONT), K), np.float32)
        its = np.zeros((len(x), len(FRONT)), np.int16)
        for i in range(len(x)):
            cen[i], its[i] = centres_of(xv[i], mv)
        save.update({f"{v}_centres": cen, f"{v}_its": its, f"{v}_e": e, f"{v}_A": A, f"{v}_mask": mv})
        if v != "base":
            save[f"{v}_delta"] = (xv - x).astype(np.float32)
        if "on_event" in extra:
            save[f"{v}_on_event"] = extra["on_event"]
        caps[v] = int((its >= CAP).sum())
    beta, ok, r2e, r2c = tv.betas(x, s["eog"], save["base_centres"], lab, cond, mask)
    save.update(beta=beta, beta_ok=ok)
    eyes = cond > 1
    q = dict(R2_H=ee.r2(np.concatenate(list(save["base_e"][eyes]), -1), np.concatenate(list(s["eog"][eyes, 0]))),
             R2_V=ee.r2(np.concatenate(list(save["base_e"][eyes]), -1), np.concatenate(list(s["eog"][eyes, 1]))))
    np.savez_compressed(Path(out) / "osf" / f"{s['session']}.npz", **save)
    pool = dict(eog=s["eog"][eyes], lab=lab[eyes])
    np.savez_compressed(Path(out) / "eogpool" / f"{s['session']}.npz", **pool)
    return dict(session=s["session"], participant=s["participant"], trials=int(len(x)),
                conditions={int(c): int((cond == c).sum()) for c in np.unique(cond)}, half_policy=policy,
                sflinear=fit_meta, eye_r2=q, vmd_cap_hits=caps, vmd_windows=int(mask[FRONT].sum() * len(x)),
                teacher_kept=int(ok.sum()), teacher_r2_event=r2e.round(3).tolist(), teacher_r2_calm=r2c.round(3).tolist(),
                labels=lb.agreement(s["eog"], s["classes"], cond), seconds=round(time.time() - t0, 1))


def klados_unit(x, s, e_true, mask, lab, kind):
    """One continuous 27 s recording/mixture -> dict of arrays (windows of 8 s, 50 % overlap)."""
    T = x.shape[-1]
    starts = window_starts(T)
    cen = np.zeros((len(starts), len(FRONT), K), np.float32)
    its = np.zeros((len(starts), len(FRONT)), np.int16)
    for w, st in enumerate(starts):
        cen[w], its[w] = centres_of(x[:, st:st + WIN], mask)
    m, rows = ee.fit([x], mask)
    e, A = ee.apply(m, rows, x)
    return dict(x=x.astype(np.float32), s=s.astype(np.float32), e_true=e_true.astype(np.float32), mask=mask,
                lab=lab, centres=cen, its=its, e=e, A=A, kind=kind, fallback=bool(m.fallback))


def save_units(path, units):
    keys = units[0].keys()
    np.savez_compressed(path, **{k: np.stack([u[k] for u in units]) for k in keys})


def klados_job(args):
    i, X, S, E, out = args
    t0 = time.time()
    rng = np.random.default_rng(SEED + i)
    full = np.ones(19, bool)
    units = [klados_unit(X, S, E, full, lb.source_labels(E), "klados"),
             klados_unit(S, S, np.zeros_like(E), full, np.zeros(X.shape[-1], bool), "clean")]
    for k in range(N_KPHYS):
        x, mask, _, e = ph.mix(S, E, rng)
        units.append(klados_unit(x, S * mask[:, None], e, mask, lb.source_labels(e), f"kphys{k}"))
    save_units(Path(out) / "klados" / f"rec_{i:02d}.npz", units)
    return dict(recording=i, kinds=[u["kind"] for u in units], cap_hits=int(sum((u["its"] >= CAP).sum() for u in units)),
                fallback=[u["fallback"] for u in units], seconds=round(time.time() - t0, 1))


def ophys_job(args):
    i, fold, S, sessions, out = args
    t0 = time.time()
    pool_eog, pool_lab = [], []
    for sname in sessions:                                  # the fold's OSF TRAINING participants only
        d = np.load(Path(out) / "eogpool" / f"{sname}.npz")
        pool_eog += list(d["eog"]); pool_lab += list(d["lab"])
    rng = np.random.default_rng(SEED + 1000 * (fold + 1) + i)
    units = []
    for k in range(N_OPHYS):
        T = S.shape[-1]
        idx = rng.integers(len(pool_eog), size=8)
        src = ph.osf_source([pool_eog[j] for j in idx], T)
        evl = ph.osf_source([pool_lab[j][None].astype(float) for j in idx], T, demean=False)[0] > 0.5
        x, mask, _, e = ph.mix(S, src, rng)
        units.append(klados_unit(x, S * mask[:, None], e, mask, evl, f"ophys{k}"))
    save_units(Path(out) / "ophys" / f"fold{fold}_rec_{i:02d}.npz", units)
    return dict(fold=fold, recording=i, cap_hits=int(sum((u["its"] >= CAP).sum() for u in units)),
                seconds=round(time.time() - t0, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--osf", required=True)
    p.add_argument("--klados", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--smoke", action="store_true", help="2 sessions, 2 recordings, fold 0 only")
    a = p.parse_args()
    out = Path(a.out)
    for d in ("osf", "eogpool", "klados", "ophys"):
        (out / d).mkdir(parents=True, exist_ok=True)
    folds = json.loads(Path(a.folds).read_text())
    paths = [q for q in sorted(Path(a.osf).glob("study0*/*_prep.set")) if q.stem in folds["sessions"]]
    assert len(paths) == len(folds["sessions"]), "session list differs from osf_folds_v6.json"
    X, S, E = load_klados(a.klados)
    n_kl = len(X)
    fold_ids = range(len(folds["folds"]))
    if a.smoke:
        paths, n_kl, fold_ids = paths[:2], 2, [0]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res_o = pool.map(osf_job, [(str(q), str(out), a.smoke) for q in paths], chunksize=1)
        res_k = pool.map(klados_job, [(i, X[i], S[i], E[i], str(out)) for i in range(n_kl)], chunksize=1)
        jobs = []
        for f in fold_ids:
            train = set(folds["folds"][f]["train"])
            sess = [q.stem for q in paths if folds["sessions"][q.stem] in train]
            assert sess and all(folds["sessions"][s_] in train for s_ in sess)   # eye sources: training participants only
            jobs += [(i, f, S[i], sess, str(out)) for i in range(n_kl)]
        res_p = pool.map(ophys_job, jobs, chunksize=1)
    for r in res_o + res_k + res_p:
        print(json.dumps({k: v for k, v in r.items() if k not in ("teacher_r2_event", "teacher_r2_calm")}), flush=True)
    summary = dict(stage="v6-cache", osf=res_o, klados=res_k, ophys=res_p, variants=VARIANTS, n_kphys=N_KPHYS,
                   n_ophys=N_OPHYS, vmd=dict(package="vmdpy==0.2", K=K, alpha=2000, tol=1e-7, init=1, cap=500),
                   seconds=round(time.time() - t0), smoke=a.smoke)
    tot = sum(r["vmd_windows"] for r in res_o)
    summary["vmd_cap_fraction_osf_base"] = sum(r["vmd_cap_hits"]["base"] for r in res_o) / max(tot, 1)
    (out / "cache.json").write_text(json.dumps(summary, indent=1))
    print("cache done", round(time.time() - t0), "s; OSF base cap fraction", summary["vmd_cap_fraction_osf_base"])


if __name__ == "__main__":
    main()
