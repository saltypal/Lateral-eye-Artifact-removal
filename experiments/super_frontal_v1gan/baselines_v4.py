"""EEG-only baselines on exactly the windows, folds and scorer used for SF-GAN; one JSON per method in the
BASELINES_HANDOFF.md section-5 format (the report builder picks them up from results/baselines_out/).

  vmd_plain    VMD with SF-GAN's own setting (K = 3, alpha = 500, vmdpy) on each frontal channel and window;
               the lowest-frequency mode is removed. Shows what the GAN adds on top of its own decomposition.
  svmd_fcm     successive VMD (pysdkit SVMD, defaults) on each frontal channel; every mode of the window is described
               by (centre frequency, kurtosis, log energy); fuzzy c-means (scikit-fuzzy, c = 2, m = 2) splits the
               window's modes; the cluster with the lower mean centre frequency is ocular, and its modes below 4 Hz
               are removed.
  vme_gmetv    VME (alpha 20000, 0 Hz mode) + GMETV, as before, now with the full scorer (rest |r|, clean input,
               physics mixtures, run time).
  ica_iclabel  extended Infomax ICA on all available channels (7 frontal + 12 back), fitted per Klados recording
               (per mixture type) and per OSF session on its concatenated windows, average reference, 1 Hz high-pass
               for the fit; components that ICLabel (mne-icalabel) labels "eye blink" are removed.
No EOG is used by any method. Klados: each recording is scored in the fold where it is a test recording.

  python baselines_v4.py --prep DIR --out DIR [--methods vmd_plain,svmd_fcm,vme_gmetv,ica_iclabel] [--workers N]
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import score_v1g as sc
from common_v1g import BACK, FRONT, FS, NAMES19

INFO = {
    "vmd_plain": dict(paper="Dragomiretskiy & Zosso, IEEE TSP 2014 (VMD)", code_or_weights="pypi: vmdpy",
                      settings=dict(K=3, alpha=500, removed="lowest-frequency mode")),
    "svmd_fcm": dict(paper="Successive VMD: Nazari & Sakhaei, Signal Processing 2020; FCM: Bezdek 1984",
                     code_or_weights="pypi: pysdkit 0.5.0 (SVMD), scikit-fuzzy (cmeans)",
                     settings=dict(svmd="pysdkit defaults", features="centre Hz, kurtosis, log energy", c=2, m=2,
                                   removed="lower-frequency cluster, modes < 4 Hz")),
    "vme_gmetv": dict(paper="VME-GMETV (see report reference)", code_or_weights="sfdata/vme_gmetv.py",
                      settings=dict(alpha=20000, omega_d=0)),
    "ica_iclabel": dict(paper="ICLabel: Pion-Tonachini et al., NeuroImage 2019; mne-icalabel: Li et al., JOSS 2022",
                        code_or_weights="pypi: mne, mne-icalabel", settings=dict(ica="extended infomax",
                        fit="per recording/session, avg ref, 1 Hz high-pass", removed='ICLabel argmax == "eye blink"')),
}


# ---------------------------------------------------------------- single-channel methods (one window at a time)
def _vmd_plain(x):
    from vmdpy import VMD
    u, _, om = VMD(x.astype(np.float64), 500, 0, 3, 0, 1, 1e-7)
    return x - u[int(np.argmin(om[-1]))][: len(x)]


def _svmd_fcm_window(X):
    """X: (C, T) frontal channels of one window (masked channels already skipped). Returns cleaned (C, T)."""
    import skfuzzy
    from pysdkit import SVMD
    from scipy.stats import kurtosis
    modes, feats, owner = [], [], []
    for c, x in enumerate(X):
        u = np.atleast_2d(SVMD(random_seed=0).fit_transform(x.astype(np.float64)))
        for m in u:
            P = np.abs(np.fft.rfft(m)) ** 2; f = np.fft.rfftfreq(len(m), 1 / FS)
            feats.append([float((f * P).sum() / max(P.sum(), 1e-20)), float(kurtosis(m)), float(np.log((m ** 2).sum() + 1e-12))])
            modes.append(m); owner.append(c)
    F = np.array(feats); Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
    Y = X.astype(np.float64).copy()
    if len(F) < 3:
        return Y
    cntr, U, *_ = skfuzzy.cmeans(Fz.T, 2, 2.0, error=1e-5, maxiter=300, seed=0)
    lab = U.argmax(0)
    eye = int(np.argmin([F[lab == k, 0].mean() if (lab == k).any() else np.inf for k in range(2)]))
    for i, m in enumerate(modes):
        if lab[i] == eye and F[i, 0] < 4.0:
            Y[owner[i]] -= m
    return Y


def _vme(x):
    from sfdata.vme_gmetv import vme_gmetv
    return vme_gmetv(x.astype(np.float64))[0]


def _window(args):
    name, x, mask = args
    y = x.astype(np.float64).copy()
    try:
        if name == "svmd_fcm":
            y[mask] = _svmd_fcm_window(x[mask])
        else:
            f = dict(vmd_plain=_vmd_plain, vme_gmetv=_vme)[name]
            for c in np.where(mask)[0]:
                y[c] = f(x[c])
        return y, 0
    except Exception:  # noqa: BLE001  solver failure: leave the window unchanged, counted
        return x.astype(np.float64), 1


def per_window(name, X, M, workers):
    t = time.time()
    with Pool(workers) as p:
        out = p.map(_window, [(name, x, m) for x, m in zip(X, M)], chunksize=4)
    Y = np.stack([o[0] for o in out]).astype(np.float32)
    return Y, sum(o[1] for o in out), (time.time() - t) * 1000 * workers / max(len(X), 1)


# ---------------------------------------------------------------- ICA + ICLabel (multichannel, grouped windows)
def _ica_group(args):
    """xf (W,7,T) xb (W,12,T) in uV, mf/mb channel masks (all windows of the group share them). Returns cleaned xf."""
    xf, xb, mf, mb = args
    import mne
    from mne.preprocessing import ICA
    from mne_icalabel import label_components
    mne.set_log_level("ERROR")
    chans = [i for i, ok in zip(FRONT, mf) if ok] + [i for i, ok in zip(BACK, mb) if ok]
    full = np.concatenate([xf, xb], 1)                       # (W, 19, T) in FRONT+BACK order
    order = list(FRONT) + list(BACK)
    keep = [order.index(i) for i in chans]
    D = np.concatenate(list(full[:, keep]), -1).astype(np.float64)   # (C, W*T)
    info = mne.create_info([NAMES19[i] for i in chans], FS, "eeg")
    raw = mne.io.RawArray(D * 1e-6, info); raw.set_montage("standard_1020", match_case=False)
    raw.set_eeg_reference("average", projection=False)
    fit = raw.copy().filter(1.0, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica = ICA(n_components=len(chans) - 1, method="infomax", fit_params=dict(extended=True), random_state=0, max_iter="auto")
        ica.fit(fit)
        lab = label_components(fit, ica, method="iclabel")["labels"]
    bad = [i for i, l in enumerate(lab) if l == "eye blink"]
    A = raw.get_data()
    removed = A - ica.apply(raw.copy(), exclude=bad).get_data()    # artifact part (linear), subtracted from the input
    Y = (D - removed * 1e6).reshape(len(chans), len(xf), -1).transpose(1, 0, 2)
    out = xf.astype(np.float64).copy()
    for j, i in enumerate(chans):
        if i in FRONT:
            out[:, FRONT.index(i)] = Y[:, j]
    return out, len(bad)


def ica_iclabel(X, XB, M, MB, scale, groups, workers):
    t = time.time(); Y = X.astype(np.float32).copy(); nb = {}
    jobs, idxs = [], []
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        s = scale[i][:, None, None]
        jobs.append((X[i] * s, XB[i] * s, M[i].all(0), MB[i].all(0))); idxs.append(i)
    with Pool(workers) as p:
        res = p.map(_ica_group, jobs)
    for i, (y, n), g in zip(idxs, res, np.unique(groups)):
        Y[i] = (y / scale[i][:, None, None]).astype(np.float32); nb[str(g)] = n
    return Y, nb, (time.time() - t) * 1000 * workers / max(len(X), 1)


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="vmd_plain,svmd_fcm,vme_gmetv,ica_iclabel")
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    meta = json.loads((Path(a.prep) / "prep.json").read_text())
    K = np.load(Path(a.prep) / "klados.npz"); O = np.load(Path(a.prep) / "osf.npz")
    km, kmb = K["mask"].astype(bool), K["mask_b"].astype(bool)
    phys = K["phys"].astype(bool)
    t = np.where(O["split"] == "test")[0] if (O["split"] == "test").any() else np.arange(len(O["split"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name in a.methods.split(","):
        t0 = time.time()
        if name == "ica_iclabel":
            kgrp = K["rec"].astype(np.int64) * 2 + phys
            Yk, nk, ms = ica_iclabel(K["x"], K["xb"], km, kmb, K["scale"], kgrp, a.workers)
            Ys, _, _ = ica_iclabel(K["s"], K["sb"], km, kmb, K["scale"], kgrp, a.workers)
            Yo, no, _ = ica_iclabel(O["x"][t], O["xb"][t], O["mask"][t].astype(bool), O["mask_b"][t].astype(bool),
                                    O["scale"][t], O["sess"][t], a.workers)
            extra = dict(eye_components_klados=nk, eye_components_osf=no); fails = 0
        else:
            Yk, f1, ms = per_window(name, K["x"], km, a.workers)
            Ys, f2, _ = per_window(name, K["s"], km, a.workers)
            Yo, f3, _ = per_window(name, O["x"][t], O["mask"][t].astype(bool), a.workers)
            extra = {}; fails = f1 + f2 + f3
        res = dict(method=name, **INFO[name], deviations="none; run on our windows and folds", eog_at_runtime=False,
                   params=0, runtime_ms_per_window=round(ms, 1), failures=fails, seconds=round(time.time() - t0, 1),
                   klados={}, klados_phys={}, **extra)
        ci_all = []
        for f in meta["klados_folds"]:
            for key, sel in (("klados", ~phys), ("klados_phys", phys)):
                i = np.where(np.isin(K["rec"], f["test"]) & sel)[0]
                if a.smoke and len(i) == 0:
                    i = np.where(sel)[0]
                if len(i):
                    res[key][str(f["fold"])] = sc.klados(Yk[i], K["s"][i], K["x"][i], km[i], K["rec"][i])
                    if key == "klados":
                        d = (Ys[i] - K["s"][i]) * km[i][..., None]; s_ = K["s"][i] * km[i][..., None]
                        ci_all += list(np.sqrt((d ** 2).sum((1, 2)) / (s_ ** 2).sum((1, 2))))
        res["clean_input"] = dict(mean=float(np.mean(ci_all)), max=float(np.max(ci_all)))
        res["osf"] = sc.osf(Yo, O["x"][t], O["eev"][t], O["cond"][t], O["mask"][t].astype(bool), O["part"][t])
        (Path(a.out) / f"{name}.json").write_text(json.dumps(res))
        kl = np.mean([v["snr"] for v in res["klados"].values()]); o = res["osf"]
        print(f"{name:>12} Klados SNR {kl:.2f} | clean-input {res['clean_input']['mean']:.3f} | OSF H/V/B "
              f"{o.get('corr_H', np.nan):.3f}/{o.get('corr_V', np.nan):.3f}/{o.get('corr_B', np.nan):.3f} rest "
              f"{o.get('rest_change', np.nan):.3f} rest|r| {o.get('rest_corr_max', np.nan):.3f} | "
              f"{res['runtime_ms_per_window']} ms/window | fails {fails} | {res['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
