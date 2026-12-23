"""Stage 0b (GPU + CPU), per fold: detector, theta, gates, asrpy (ADR-005 §6, §7).

1. CNN-LSTM detector on OSF training participants + OSF-EOG physics mixtures of the fold's training recordings
   (labels = expert ARTIFACTCLASSES carried with the eye source; original Klados never used). Three input versions
   for the VMD figure: 'vmd' (streams; the one used), 'raw', 'fixed' (filterbank at the training-median centres).
2. theta (v6.1) = grid value maximising sample-level kappa of the gate against expert labels on the validation
   participants. (v6: smallest theta with SF-Gate rest change <= 0.5 %; that pinned theta at 0.95 and the gate
   missed most saccades.) SF-Gate rest curve still reported; rest is enforced on the output in training (1 %).
3. gate for every window (EEG only): p > theta, runs < 50 ms removed, gaps < 100 ms merged, +-100 ms padding,
   50 ms raised-cosine edges, exactly 0 elsewhere.
4. asrpy cutoff 10 on all channels (5 and 20 on test units for the baseline rows): OSF cross-fitted calibration on
   detector-quiet samples of the other half (>= 60 s) else fold population; Klados always population.

  python stage0_v6.py --cache DIR --folds osf_folds_v6.json --out DIR --fold 0 [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label

import asr_v6
import data_v6 as dv
from common6 import FRONT, FS, WIN, overlap_add, window_starts
from model_v6 import Detector

KEYS = ["x", "mask", "centres", "scale", "lab"]
MIN_RUN, GAP, PAD, EDGE = int(0.05 * FS), int(0.1 * FS), int(0.1 * FS), int(0.05 * FS)
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
REST_TARGET = 0.01
POP_S = 300


def gate_from_p(p, th):
    """p (..., T) probabilities -> gate in [0, 1]."""
    p = np.asarray(p)
    out = np.zeros(p.shape, np.float32)
    for idx in np.ndindex(p.shape[:-1]):
        b = p[idx] > th
        lab_, n = label(b)
        for j in range(1, n + 1):
            if (lab_ == j).sum() < MIN_RUN:
                b[lab_ == j] = False
        if not b.any():
            continue
        b = binary_closing(np.pad(b, GAP), np.ones(GAP, bool))[GAP:-GAP] | b
        b = binary_dilation(b, np.ones(2 * PAD + 1, bool))
        d = distance_transform_edt(~b)
        out[idx] = np.where(b, 1.0, np.where(d <= EDGE, 0.5 * (1 + np.cos(np.pi * d / EDGE)), 0.0))
    return out


def to_dev(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def batches(W, keys, bs, shuffle=False, rng=None):
    idx = rng.permutation(len(W)) if shuffle else np.arange(len(W))
    for i in range(0, len(W), bs):
        yield dv.collate([W[j] for j in idx[i:i + bs]], keys)


def auroc(p, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).ravel().astype(bool)
    return float(roc_auc_score(y, np.asarray(p).ravel())) if 0 < y.mean() < 1 else None


def event_f1(gate, lab):
    tp_t = n_t = tp_p = n_p = 0
    for g, l in zip(gate, lab):
        lt, nt = label(l > 0)
        lp, np_ = label(g > 0)
        n_t += nt; n_p += np_
        tp_t += sum(bool((g[lt == j] > 0).any()) for j in range(1, nt + 1))
        tp_p += sum(bool((l[lp == j] > 0).any()) for j in range(1, np_ + 1))
    prec, rec = tp_p / max(n_p, 1), tp_t / max(n_t, 1)
    return dict(f1=2 * prec * rec / max(prec + rec, 1e-9), precision=prec, recall=rec, n_true=n_t, n_pred=n_p)


def train_detector(mode, Wtr, Wva, dev, seed, epochs, fixed=None):
    torch.manual_seed(seed)
    m = Detector(mode).to(dev)
    if fixed is not None:
        m.fixed_centres.copy_(torch.as_tensor(fixed))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        m.train()
        for b in batches(Wtr, KEYS, 64, True, rng):
            b = to_dev(b, dev)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(b), b["lab"].float())
            opt.zero_grad(); loss.backward(); opt.step()
        p, y = predict(m, Wva, dev), np.stack([w["lab"] for w in Wva])
        a = auroc(p, y)
        hist.append(dict(epoch=ep, loss=float(loss), val_auroc=a))
        if a is not None and a > best:
            best, best_state = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m, dict(best_val_auroc=best, history=hist)


@torch.no_grad()
def predict(m, W, dev, bs=64):
    m.eval()
    out = []
    for b in batches(W, KEYS, bs):
        out.append(torch.sigmoid(m(to_dev(b, dev))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, WIN))


def unit_p(m, units, dev):
    """Probabilities per unit: OSF (N,T); Klados continuous (T,) via overlap-add of 8 s windows."""
    out = {}
    for u in units:
        W = dv.windows([u])
        p = predict(m, W, dev)
        if u["key"].startswith("osf/"):
            out[u["key"]] = p
        else:
            T = u["x"].shape[-1]
            out[u["key"]] = overlap_add(p, window_starts(T), T).astype(np.float32)
    return out


def sfgate_rest_change(units, P, th):
    """Frontal ||s_hat - x|| / ||x|| of SF-Gate on calm samples of rest trials (pooled)."""
    num = den = 0.0
    for u in units:
        g = gate_from_p(P[u["key"]], th)
        r = u["cond"] == 1
        calm = (~u["lab"][r]).astype(float)
        eye = np.einsum("ncd,ndt->nct", u["A"][r][:, FRONT], u["e"][r])
        num += ((g[r][:, None] * eye) ** 2 * calm[:, None]).sum()
        den += ((u["x"][r][:, FRONT]) ** 2 * calm[:, None]).sum()
    return float(np.sqrt(num / max(den, 1e-12)))


# ----------------------------------------------------------------------------- asrpy (CPU pool)
def _asr_osf(args):
    key, x, mask, half, g, cut_list, pop = args
    rows = np.where(mask)[0]
    res, src = {}, {}
    for cut in cut_list:
        y = np.zeros_like(x)
        for h in (0, 1):
            other = half != h
            cal = asr_v6.quiet_concat(x[other], g[other] == 0, rows)
            if cal.shape[-1] >= asr_v6.MIN_CAL_S * FS:
                MT, src[h] = asr_v6.calibrate(cal, cut), "cross-fitted"
            else:
                MT, src[h] = asr_v6.calibrate(pop[rows], cut), "population"
            for i in np.where(half == h)[0]:
                y[i, rows] = asr_v6.process(x[i, rows], MT)
        res[cut] = y
    return key, res, src


def _asr_kl(args):
    key, x, mask, cut_list, pop = args
    rows = np.where(mask)[0]
    res = {}
    for cut in cut_list:
        y = np.zeros_like(x)
        y[rows] = asr_v6.process(x[rows], asr_v6.calibrate(pop[rows], cut))
        res[cut] = y
    return key, res, "population"


def population(units, P, th, rng, kind="osf"):
    pieces = []
    for u in units:
        g = gate_from_p(P[u["key"]], th)
        x = u["x"] if u["x"].ndim == 3 else u["x"][None]
        gg = g if g.ndim == 2 else g[None]
        q = asr_v6.quiet_concat(x, gg == 0, np.arange(19))
        if q.shape[-1]:
            pieces.append(q)
    cal = np.concatenate(pieces, -1) if pieces else np.zeros((19, 0))
    if cal.shape[-1] < asr_v6.MIN_CAL_S * FS:          # too few detector-quiet samples: use all samples
        cal = np.concatenate([u["x"].reshape(19, -1) if u["x"].ndim == 2 else np.concatenate(list(u["x"]), -1)
                              for u in units], -1)
    n = POP_S * FS
    if cal.shape[-1] > n:
        st = rng.integers(0, cal.shape[-1] - n)
        cal = cal[:, st:st + n]
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    f = a.fold
    t0 = time.time()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    folds = dv.load_folds(a.folds)
    S = dv.fold_sets(folds, f)
    have = {p.stem for p in (Path(a.cache) / "osf").glob("*.npz")}
    S = {k: ([s for s in v if s in have] if k.startswith("osf") else
             [r for r in v if (Path(a.cache) / "klados" / f"rec_{r:02d}.npz").exists()]) for k, v in S.items()}
    if a.smoke:                                # tiny local caches: fill empty splits from what exists
        allo = sorted(have)
        allk = sorted(int(q.stem[4:]) for q in (Path(a.cache) / "klados").glob("rec_*.npz"))
        S = dict(osf_train=allo, osf_val=allo[:1], osf_test=allo[-1:], kl_train=allk, kl_val=allk[:1], kl_test=allk[-1:])
    out = Path(a.out) / f"fold{f}"
    out.mkdir(parents=True, exist_ok=True)
    U = dict(osf_train=dv.osf_units(a.cache, S["osf_train"]), osf_val=dv.osf_units(a.cache, S["osf_val"]),
             osf_test=dv.osf_units(a.cache, S["osf_test"], dv.OSF_VARIANTS),
             kl_train=dv.klados_units(a.cache, S["kl_train"], f), kl_val=dv.klados_units(a.cache, S["kl_val"], f),
             kl_test=dv.klados_units(a.cache, S["kl_test"], f))
    det_tr = dv.windows(U["osf_train"] + [u for u in U["kl_train"] if u["kind"].startswith("ophys")])
    det_va = dv.windows(U["osf_val"])
    test_base = [u for u in U["osf_test"] if u["variant"] == "base"]
    det_te = dv.windows(test_base)
    rep = dict(fold=f, n_train_windows=len(det_tr), n_val_windows=len(det_va), device=dev, detectors={})
    fixed = np.median(np.stack([w["centres"] for w in det_tr if w["mask"][FRONT[2]]]), 0)  # F3 present in all
    models = {}
    for mode in ("vmd", "raw", "fixed"):
        m, info = train_detector(mode, det_tr, det_va, dev, seed=f, epochs=2 if a.smoke else a.epochs,
                                 fixed=fixed if mode == "fixed" else None)
        pt = predict(m, det_te, dev)
        info["test_auroc"] = auroc(pt, np.stack([w["lab"] for w in det_te]))
        rep["detectors"][mode] = info
        models[mode] = m
        torch.save(m.state_dict(), out / f"detector_{mode}.pt")
    det = models["vmd"]
    # theta on validation participants
    Pva = unit_p(det, U["osf_val"], dev)
    curve = {float(th): sfgate_rest_change(U["osf_val"], Pva, th) for th in GRID}
    # v6.1: theta = argmax sample-level kappa of the gate vs expert labels on validation participants (base variant).
    # Rest protection is enforced on the cleaned output in training (rest hinge 1 %, selection penalty), the P2 endpoint.
    from labels_v6 import kappa
    vb = [u for u in U["osf_val"] if u["variant"] == "base"] or U["osf_val"]
    lv = np.concatenate([u["lab"] for u in vb])
    kcurve = {float(th): float(kappa(np.concatenate([gate_from_p(Pva[u["key"]], th) for u in vb]) > 0, lv)) for th in GRID}
    theta = max(kcurve, key=kcurve.get)
    rep.update(theta=theta, theta_curve=curve, kappa_curve=kcurve, theta_rule="v6.1 max val kappa",
               theta_met=bool(curve[theta] <= REST_TARGET))
    # gates for every unit
    allu = [u for k in U for u in U[k]]
    P = {}
    for k in U:
        P.update(unit_p(det, U[k], dev))
    G = {key: gate_from_p(p, theta) for key, p in P.items()}
    gt = np.concatenate([G[u["key"]] for u in test_base]) if test_base else None
    if gt is not None:
        lt = np.concatenate([u["lab"] for u in test_base])
        from labels_v6 import kappa
        rep["gate_test"] = dict(event=event_f1(gt, lt), kappa=kappa(gt > 0, lt), auroc=rep["detectors"]["vmd"]["test_auroc"],
                                gate_on_fraction=float((gt > 0).mean()),
                                sfgate_rest_change_test=sfgate_rest_change(test_base, P, theta))
    # asrpy
    rng = np.random.default_rng(f)
    pop_osf = population(U["osf_train"], P, theta, rng)
    pop_kl = population([u for u in U["kl_train"] if u["kind"] == "klados"], P, theta, rng)
    jobs_o, jobs_k = [], []
    for k in ("osf_train", "osf_val", "osf_test"):
        for u in U[k]:
            cuts = [10, 5, 20] if (k == "osf_test" and u["variant"] == "base") else [10]
            jobs_o.append((u["key"], u["x"], u["mask"], u["half"], G[u["key"]], cuts, pop_osf))
    for k in ("kl_train", "kl_val", "kl_test"):
        for u in U[k]:
            jobs_k.append((u["key"], u["x"], u["mask"], [10, 5, 20] if k == "kl_test" else [10], pop_kl))
    with Pool(a.workers) as pool:
        res = pool.map(_asr_osf, jobs_o, chunksize=1) + pool.map(_asr_kl, jobs_k, chunksize=1)
    calib = {}
    files = {}
    for key, ys, src in res:
        kind, unit, var = key.split("/")
        fname = f"osf_{unit}" if kind == "osf" else f"kl_{unit}"
        d = files.setdefault(fname, {})
        d[f"{var}_g"] = G[key].astype(np.float16)
        d[f"{var}_p"] = P[key].astype(np.float16)
        for cut, y in ys.items():
            d[f"{var}_asr{cut}"] = y.astype(np.float32)
        calib[key] = src
    for fname, d in files.items():
        np.savez_compressed(out / f"{fname}.npz", **d)
    n_pop = sum(1 for v in calib.values() if isinstance(v, dict) and "population" in v.values())
    rep.update(asr=dict(cutoff=10, sensitivity=[5, 20], osf_sessions_with_population_half=n_pop,
                        calibration=calib, population_seconds=dict(osf=pop_osf.shape[-1] / FS, klados=pop_kl.shape[-1] / FS)),
               fixed_centres_hz=(fixed * FS).round(2).tolist(), seconds=round(time.time() - t0))
    (out / "stage0.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("theta_curve", "detectors", "asr")}), flush=True)
    print(json.dumps({m_: dict(val=i["best_val_auroc"], test=i["test_auroc"]) for m_, i in rep["detectors"].items()}))


if __name__ == "__main__":
    main()
