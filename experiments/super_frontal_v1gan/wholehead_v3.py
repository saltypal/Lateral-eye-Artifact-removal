"""Whole-head Klados result: SF-GAN v3 on the 7 frontal channels + basic ASR (asrpy) on the 12 non-frontal channels.

ASR is the plain setup used before: asrpy on all 19 channels of each whole recording (so eye activity is in its
covariance), calibrated on that recording, cutoff k (default 20, also 10 and 30); the 12 non-frontal outputs are
kept and cut into the same windows the GAN sees. Nothing else changes.

  python wholehead_v3.py --prep DIR --klados DIR --run DIR --out wholehead.json
--run holds gan3_snrbest.pt, eognet.pt (the final model). Klados test = fold-0 test recordings (in-sample for the
final model, labelled so).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from common_v1g import BACK, FRONT, FS, NAMES19
from models_v3 import EOGNet, GeneratorV3
from train_v2 import Data, raw_units, run_model
from train_v3 import ARMS, install_estimates

REGIONS = {"frontal": FRONT, "central": [4, 5, 17], "temporal": [12, 13, 14, 15], "parietal": [6, 7, 18],
           "occipital": [8, 9], "non-frontal": BACK, "whole": list(range(19))}


def patch_asrpy():
    """asrpy 0.0.x calls int() on a 1-element array, which numpy >= 2 rejects; make it a scalar (no maths change)."""
    import importlib.util
    f = Path(importlib.util.find_spec("asrpy.asr_utils").origin)
    t = f.read_text()
    for old, new in (("max_width = np.diff(quants)\n", "max_width = float(np.diff(quants)[0])\n"),
                     ("alpha = (opt_lu[1] - opt_lu[0]) / np.diff(opt_bounds)\n",
                      "alpha = float((opt_lu[1] - opt_lu[0]) / np.diff(opt_bounds)[0])\n")):
        t = t.replace(old, new)
    f.write_text(t)


def asr_recording(x19, k):
    import mne
    from asrpy import ASR
    raw = mne.io.RawArray(x19.astype(np.float64) * 1e-6, mne.create_info(NAMES19, FS, "eeg"), verbose=False)
    asr = ASR(sfreq=FS, cutoff=k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asr.fit(raw)
        return asr.transform(raw).get_data() * 1e6


def scores(Y, S):
    """Y, S: (N, 19, T) in uV -> per-region SNR / RRMSE / CC, averaged over windows and channels."""
    err = ((Y - S) ** 2).sum(-1); pw = (S ** 2).sum(-1)
    snr = 10 * np.log10(pw / np.maximum(err, 1e-12))
    rr = np.sqrt(err / pw)
    Yc, Sc = Y - Y.mean(-1, keepdims=True), S - S.mean(-1, keepdims=True)
    cc = (Yc * Sc).sum(-1) / np.sqrt((Yc ** 2).sum(-1) * (Sc ** 2).sum(-1))
    return {r: dict(snr=float(snr[:, c].mean()), rrmse=float(rr[:, c].mean()), cc=float(cc[:, c].mean()))
            for r, c in REGIONS.items()}


def load_method(spec):
    """"file.py:func" -> func(x19 uV (19, T) float32 array, fs) -> cleaned (19, T) array in uV. Used for extra ASR variants."""
    import importlib.util
    path, fn = spec.rsplit(":", 1)
    m = importlib.util.spec_from_file_location(Path(path).stem, path); mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return getattr(mod, fn)


def evaluate(D, X, Sx, G, spec, methods, log):
    """All whole-head rows on one split D (19-ch windows cut from the full recordings at the same place the GAN sees)."""
    rec = D["rec"]; sc_ = D["scale"].cpu().numpy()[:, None, None]
    xb_raw = D["xb"].cpu().numpy() * sc_; W = xb_raw.shape[-1]
    t0 = []  # window start of every row, found by matching its raw non-frontal block in the recording
    for i, r in enumerate(rec):
        cand = range(0, X.shape[-1] - W + 1, W // 2)
        t0.append(min(cand, key=lambda t: np.abs(X[r][BACK, t:t + W] - xb_raw[i]).mean()))
    cut = lambda A: np.stack([A[r][:, t:t + W] for r, t in zip(rec, t0)])  # noqa: E731
    S19, X19 = cut(Sx), cut(X)
    rows, cic, secs = {"raw": scores(X19, S19)}, {}, {}
    asr, recs = {}, sorted({int(r) for r in rec})
    for k, fn in methods.items():  # k: label, e.g. "ASR k=20" or a teammate's "rASR"
        t = time.time(); Ax = {r: fn(X[r]) for r in recs}
        secs[f"{k}_per_recording"] = (time.time() - t) / len(recs)
        As = {r: fn(Sx[r]) for r in recs}
        asr[k] = (cut(Ax), cut(As))
        rows[f"{k} whole head (all 19 ch)"] = scores(asr[k][0], S19)  # the traditional single-method baseline
        Y = X19.copy(); Y[:, BACK] = asr[k][0][:, BACK]
        rows[f"raw front + {k} back"] = scores(Y, S19)
        cic[f"{k} back"] = float(np.mean(np.linalg.norm(asr[k][1][:, BACK] - S19[:, BACK], axis=-1)
                                                 / np.linalg.norm(S19[:, BACK], axis=-1)))
        cic[f"{k} front"] = float(np.mean(np.linalg.norm(asr[k][1][:, FRONT] - S19[:, FRONT], axis=-1)
                                                  / np.linalg.norm(S19[:, FRONT], axis=-1)))
        log(f"{k} whole {rows[f'{k} whole head (all 19 ch)']['whole']['snr']:.2f} "
            f"back {rows[f'raw front + {k} back']['non-frontal']['snr']:.2f}")
    with torch.no_grad():
        for mode in ("real", "est", "none"):
            t = time.time(); yf = raw_units(run_model(G, D, spec, mode)[0], D)
            if D["x"].is_cuda:
                torch.cuda.synchronize()
            secs[f"sfgan_{mode}_per_window"] = (time.time() - t) / len(rec)
            Y = X19.copy(); Y[:, FRONT] = yf
            rows[f"SF-GAN [{mode}] + back unchanged"] = scores(Y, S19)
            for k, (ax, _) in asr.items():
                Y2 = Y.copy(); Y2[:, BACK] = ax[:, BACK]
                rows[f"SF-GAN [{mode}] + {k} back"] = scores(Y2, S19)
    return dict(recordings=recs, windows=int(len(rec)), rows=rows, clean_input_change=cic, seconds=secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--klados", required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=-1, help="-1: final model (fold-0 test, in-sample); 0-4: held-out fold model")
    ap.add_argument("--ckpt", default="gan3_snrbest.pt")
    ap.add_argument("--cutoffs", default="10,15,20,30")
    ap.add_argument("--method", action="append", default=[],
                    help='extra cleaning method "Label=path/file.py:func"; func(x19_uV, fs) -> x19_uV, one whole recording')
    a = ap.parse_args(); patch_asrpy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = ARMS["gan3"]; data = Data(a.prep, a.fold, dev, [spec["cfg"]])
    run = Path(a.run)
    net = EOGNet().to(dev); net.load_state_dict(torch.load(run / "eognet.pt", map_location=dev)); net.eval()
    with torch.no_grad():
        install_estimates(data, net)
    G = GeneratorV3(data.k["test"][f"vmd_{spec['cfg']}"].shape[2], eog_path=spec["eog_path"]).to(dev)
    G.load_state_dict(torch.load(run / a.ckpt, map_location=dev)); G.eval()
    X = np.load(Path(a.klados) / "klados_contaminated_eeg.npy").astype(np.float32)
    Sx = np.load(Path(a.klados) / "klados_pure_eeg.npy").astype(np.float32)
    ks = [float(k) for k in a.cutoffs.split(",")]
    methods = {f"ASR k={k:g}": (lambda x, k=k: asr_recording(x, k)) for k in ks}
    for m in a.method:  # extra variants: --method "My ASR=path/file.py:clean"
        label, target = m.split("=", 1); f_ = load_method(target)
        methods[label] = lambda x, f_=f_: np.asarray(f_(x.astype(np.float32), FS), dtype=np.float32)
    log = lambda m: print(f"fold {a.fold} " + m, flush=True)  # noqa: E731
    res = dict(fold=a.fold, ckpt=a.ckpt, device=str(dev),
               note=("final model: Klados test = fold-0 test recordings, IN-SAMPLE" if a.fold < 0 else
                     f"fold-{a.fold} model: Klados test recordings HELD OUT from its training") +
                    "; window = 1024 samples; ASR = asrpy on whole 19-ch recordings, calibrated per recording; "
                    "k chosen on the validation recordings (best whole-head SNR of SF-GAN [none] + ASR back).")
    res["val"] = evaluate(data.k["val"], X, Sx, G, spec, methods, lambda m: log("val " + m))
    res["k_val"] = max(ks, key=lambda k: res["val"]["rows"][f"SF-GAN [none] + ASR k={k:g} back"]["whole"]["snr"])
    log(f"k chosen on validation: {res['k_val']:g}")
    res.update(evaluate(data.k["test"], X, Sx, G, spec, methods, lambda m: log("test " + m)))
    for name, r in res["rows"].items():
        print(f"{name:42s} " + " ".join(f"{g} {r[g]['snr']:.2f}" for g in ("frontal", "non-frontal", "whole")), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
