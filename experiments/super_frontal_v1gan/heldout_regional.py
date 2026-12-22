"""Held-out whole-head comparison: each fold's SF-GAN + every back-channel method, on recordings that fold never saw.

Completes the teammate's study (experiments/teammate_asr_20261222), which had only the final, in-sample model.
Two protocols:
  raw  the recordings as they are (as in wholehead_v3.py)
  hp   0.5 Hz high-pass (4th-order Butterworth, zero phase) on contaminated, clean and EOG signals first, as in the
       teammate's ASR runs. SF-GAN is NOT retrained: it sees filtered input for the first time. The raw protocol can
       also score the reverse order, SF-GAN and then the same high-pass (--hp_klados).

  python heldout_regional.py filter --klados DIR --prep DIR --out DIR      make <out>/klados and <out>/prep (hp only)
  python heldout_regional.py asr    --klados DIR --out asr.npz             asrpy + Juggler on all 53 recordings
  python heldout_regional.py eval   --klados DIR --prep DIR --asr asr.npz --run FOLD_DIR --fold F --out FILE.json

Back methods: ASR variants (k = 10, 15, 20, 30; E-ASR only its paper's k = 17) on whole 19-channel recordings; EOG regression per window on
EOGNet's estimate (no EOG at run time) or on the recorded EOG ("real": oracle). "gated" = the output is used only in
windows where the fold's eye detector fires. Settings must be picked on the "val" block, never on the test block.
"""
import argparse
import json
import os
import shutil
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

KS = (10, 15, 20, 30)


# ------------------------------------------------------------------------------------------------ filter (hp protocol)
def highpass(x):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 0.5, btype="highpass", fs=200, output="sos")
    return sosfiltfilt(sos, np.asarray(x, np.float64), axis=-1).astype(np.float32)


def cmd_filter(a):
    from prep_v1g import add_vmd, klados
    kd, pd = Path(a.out) / "klados", Path(a.out) / "prep"
    kd.mkdir(parents=True, exist_ok=True); pd.mkdir(parents=True, exist_ok=True)
    for n in ("contaminated_eeg", "pure_eeg", "heog", "veog"):
        x = np.load(Path(a.klados) / f"klados_{n}.npy")
        np.save(kd / f"klados_{n}.npy", highpass(x))
    kl, folds = klados(kd, a.smoke, n_phys=1)
    meta = json.loads((Path(a.prep) / "prep.json").read_text())
    print("folds from filtered data equal the original folds:", folds == meta["klados_folds"], "(originals are used)", flush=True)
    add_vmd(kl, ["3_500"], a.workers)
    orig = ~kl["phys"]; tmp = dict(x=kl["s"][orig], mask=kl["mask"][orig]); add_vmd(tmp, ["3_500"], a.workers)
    kl["svmd_3_500"] = tmp["vmd_3_500"][np.cumsum(orig) - 1]
    np.savez(pd / "klados.npz", **kl)
    for n in ("osf.npz", "prep.json"):
        shutil.copy(Path(a.prep) / n, pd / n)


# ---------------------------------------------------------------------------------------------------- ASR on recordings
def one_asr(job):
    name, k, kind, r, x = job
    os.environ["OMP_NUM_THREADS"] = "1"
    t = time.time()
    if name == "ASR":
        from wholehead_v3 import asr_recording
        y = asr_recording(x, k)
    else:
        from mne_denoise.asr import ASR, AdaptiveASR, JugglerASR
        k_ = float(k)
        make = {"Juggler ASR": lambda: JugglerASR(sfreq=200, cutoff=k_, random_state=0),
                "ASR (clean_rawdata)": lambda: ASR(sfreq=200, cutoff=k_, method="standard"),
                "rASR": lambda: ASR(sfreq=200, cutoff=k_, method="riemannian", experimental=True),
                "rASR-windowed": lambda: ASR(sfreq=200, cutoff=k_, method="riemannian_windowed"),
                "Adaptive ASR": lambda: AdaptiveASR(sfreq=200, cutoff=k_, variant="psw")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = (np.stack([embedded_asr(c, k_) for c in x.astype(np.float64)]) if name == "E-ASR" else
                 make[name]().fit_transform(x.astype(np.float64)))
    y = np.asarray(y, np.float32)
    assert y.shape == x.shape and np.isfinite(y).all(), job[:4]
    return f"{name}|{k}|{kind}|{r}", y, time.time() - t


def embedded_asr(c, k, M=36):
    """E-ASR (Hazarika et al., Sensors 2024): one channel -> M delayed copies -> standard ASR -> average the copies back."""
    from mne_denoise.asr import ASR
    H = np.lib.stride_tricks.sliding_window_view(c, len(c) - M + 1).copy()      # (M, T-M+1), row m starts at sample m
    Y = ASR(sfreq=200, cutoff=k, method="standard", regularization=1e-4).fit_transform(H)  # copies are nearly collinear: 1e-8 blows up
    out, n = np.zeros(len(c)), np.zeros(len(c))
    for m in range(M):
        out[m:m + Y.shape[1]] += Y[m]; n[m:m + Y.shape[1]] += 1
    return out / n


def cmd_asr(a):
    from wholehead_v3 import patch_asrpy
    patch_asrpy()
    A = {"x": np.load(Path(a.klados) / "klados_contaminated_eeg.npy"), "s": np.load(Path(a.klados) / "klados_pure_eeg.npy")}
    recs = [int(r) for r in a.recs.split(",")] if a.recs else range(len(A["x"]))
    jobs = [(n, k, kind, r, A[kind][r].astype(np.float32)) for n in a.methods.split(",") for k in ((17,) if n == "E-ASR" else a.ks)
            for kind in a.kinds.split(",") for r in recs]
    jobs.sort(key=lambda j: j[0] != "E-ASR")  # slowest first, so no worker is left with one at the end
    out, secs = {}, {}
    with Pool(a.workers) as p:
        for i, (key, y, s) in enumerate(p.imap_unordered(one_asr, jobs)):
            out[key] = y; secs.setdefault(key.split("|")[0], []).append(s)
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    np.savez(a.out, **out)
    print("seconds per recording", {k: round(float(np.mean(v)), 2) for k, v in secs.items()})


# ----------------------------------------------------------------------------------------------------- one fold, scored
def regress(x, e):
    """Per window: least-squares fit of every channel on the two eye signals + a constant; subtract the eye part."""
    y = np.empty_like(x)
    for w in range(len(x)):
        A = np.vstack([e[w], np.ones(x.shape[-1])]).T
        c, *_ = np.linalg.lstsq(A, x[w].T, rcond=None)
        y[w] = x[w] - (A[:, :2] @ c[:2]).T
    return y


def cmd_eval(a):
    import torch

    from common_v1g import BACK, FRONT
    from models_v1g import Detector
    from models_v3 import EOGNet, GeneratorV3
    from train_v1g import detect
    from train_v2 import Data, raw_units, run_model
    from train_v3 import ARMS, install_estimates
    from wholehead_v3 import scores

    dev = torch.device("cpu"); run = Path(a.run); spec = {**ARMS["gan3"], "name": "gan3"}
    load = lambda m, f: (m.load_state_dict(torch.load(run / f, map_location=dev)), m.eval())[1]  # noqa: E731
    data = Data(a.prep, a.fold, dev, ["3_500"])
    net, det = load(EOGNet(), "eognet.pt"), load(Detector(), "detector.pt")
    theta = json.loads((run / "detector.json").read_text())["theta"]
    G = load(GeneratorV3(data.k["test"]["vmd_3_500"].shape[2], eog_path=spec["eog_path"]), "gan3_snrbest.pt")
    Xr = np.load(Path(a.klados) / "klados_contaminated_eeg.npy").astype(np.float32)
    Sr = np.load(Path(a.klados) / "klados_pure_eeg.npy").astype(np.float32)
    asr = np.load(a.asr)
    if a.hp_klados:
        hpx, hps = (np.load(Path(a.hp_klados) / f"klados_{n}_eeg.npy") for n in ("contaminated", "pure"))

    def block(D):
        rec = D["rec"]; recs = np.unique(rec); W = D["raw_x"].shape[-1]
        t0 = [min(range(0, Xr.shape[-1] - W + 1, W // 2), key=lambda t: np.abs(Xr[r][FRONT, t:t + W] - D["raw_x"][i]).mean())
              for i, r in enumerate(rec)]
        cut = lambda get: np.stack([get(int(r))[:, t:t + W] for r, t in zip(rec, t0)])  # noqa: E731
        X, S = cut(lambda r: Xr[r]), cut(lambda r: Sr[r])
        assert np.allclose(X[:, FRONT], D["raw_x"], atol=1e-3) and np.allclose(S[:, FRONT], D["raw_s"], atol=1e-3)
        def then_hp(y):
            """SF-GAN output windows -> cross-faded recording -> 0.5 Hz high-pass -> the same windows (frontal, uV)."""
            out = np.empty_like(y)
            for r in recs:
                ix = np.where(rec == r)[0]; n = max(t0[i] for i in ix) + W
                num, den = np.zeros((7, n)), np.zeros(n); w = np.bartlett(W + 2)[1:-1]
                for i in ix:
                    num[:, t0[i]:t0[i] + W] += y[i] * w; den[t0[i]:t0[i] + W] += w
                f = highpass(num / den)
                for i in ix:
                    out[i] = f[:, t0[i]:t0[i] + W]
            return out

        with torch.no_grad():
            fire = detect(det, D) >= theta; fire_s = detect(det, dict(x=D["s"], mask=D["mask"])) >= theta
            gan = {m: (raw_units(run_model(G, D, spec, m)[0], D), raw_units(run_model(G, D, spec, m, clean=True)[0], D))
                   for m in ("none", "est", "real")}
        E = {"est": (D["est_full"].numpy(), D["sest_full"].numpy()), "real": (D["e"].numpy(), D["e"].numpy())}
        meth = {f"EOG regression [{m}]": (regress(X, e), regress(S, es)) for m, (e, es) in E.items()}
        for n, k in sorted({(q.split("|")[0], int(q.split("|")[1])) for q in asr.files}):
            meth[f"{n} k={k}"] = tuple(cut(lambda r, q=q: asr[f"{n}|{k}|{q}|{r}"]) for q in ("x", "s"))
        for n in list(meth):
            y, ys = meth[n]
            meth["gated " + n] = (np.where(fire[:, None, None], y, X), np.where(fire_s[:, None, None], ys, S))

        def sc(Y, S=S):
            snr = 10 * np.log10((S ** 2).sum(-1) / np.maximum(((Y - S) ** 2).sum(-1), 1e-12))
            return dict(**scores(Y, S), per_recording={g: [float(snr[rec == q][:, c].mean()) for q in recs]
                                                       for g, c in (("frontal", FRONT), ("back", BACK), ("whole", list(range(19))))})
        ch = lambda Y, c: float(np.mean(np.linalg.norm(Y[:, c] - S[:, c], axis=-1) / np.linalg.norm(S[:, c], axis=-1)))  # noqa: E731
        rows, clean = {"raw": sc(X)}, {}
        for n, (y, ys) in meth.items():
            rows[f"{n} whole head"] = sc(y); clean[n] = dict(front=ch(ys, FRONT), back=ch(ys, BACK))
        for m, (y, ys) in gan.items():
            Y = X.copy(); Y[:, FRONT] = y; rows[f"SF-GAN [{m}] + back unchanged"] = sc(Y)
            C = S.copy(); C[:, FRONT] = ys; clean[f"SF-GAN [{m}]"] = dict(front=ch(C, FRONT), back=0.0)
            for n, (b, _) in meth.items():
                Y = Y.copy(); Y[:, BACK] = b[:, BACK]; rows[f"SF-GAN [{m}] + {n} back"] = sc(Y)
        if a.hp_klados:  # reverse order: SF-GAN on the recording as it is, then the high-pass; scored against filtered clean EEG
            Xh = cut(lambda r: hpx[r]); Sh = cut(lambda r: hps[r]); rows["raw, then high-pass"] = sc(Xh, Sh)
            for m, y in [("check: raw windows joined", X[:, FRONT])] + [(f"SF-GAN [{m}]", y) for m, (y, _) in gan.items()]:
                Y = Xh.copy(); Y[:, FRONT] = then_hp(y); rows[f"{m}, then high-pass"] = sc(Y, Sh)
        return dict(recordings=[int(r) for r in recs], windows=len(rec), rows=rows, clean_input_change=clean,
                    detector=dict(theta=theta, fires_contaminated=float(fire.mean()), fires_clean=float(fire_s.mean())))

    with torch.no_grad():
        install_estimates(data, net)
    res = dict(fold=a.fold, protocol=a.protocol, ks=list(a.ks),
               note="IN-SAMPLE final model" if a.fold < 0 else "test recordings held out from this fold's SF-GAN, EOGNet and detector")
    if not a.test_only:
        res["val"] = block(data.k["val"])
    res.update(block(data.k["test"]))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for n, r in res["rows"].items():
        if "real" not in n and "[est] +" not in n:
            print(f"fold {a.fold} {n:52s} " + " ".join(f"{g} {r[g]['snr']:.2f}" for g in ("frontal", "non-frontal", "whole")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("filter", "asr", "eval")); ap.add_argument("--klados", required=True)
    ap.add_argument("--prep"); ap.add_argument("--asr"); ap.add_argument("--run"); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int); ap.add_argument("--protocol", default="raw"); ap.add_argument("--recs", default="")
    ap.add_argument("--ks", type=lambda s: tuple(int(k) for k in s.split(",")), default=KS)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--methods", default="ASR,Juggler ASR", help="also: ASR (clean_rawdata),rASR,rASR-windowed,Adaptive ASR,E-ASR (k = 17 only)")
    ap.add_argument("--kinds", default="x,s"); ap.add_argument("--test_only", action="store_true")
    ap.add_argument("--hp_klados", default="", help="raw protocol: also score SF-GAN followed by the high-pass, against this filtered set")
    a = ap.parse_args()
    dict(filter=cmd_filter, asr=cmd_asr, eval=cmd_eval)[a.cmd](a)
