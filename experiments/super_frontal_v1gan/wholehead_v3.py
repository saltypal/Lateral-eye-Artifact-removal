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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--klados", required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cutoffs", default="20,10,30")
    a = ap.parse_args(); patch_asrpy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = ARMS["gan3"]; data = Data(a.prep, -1, dev, [spec["cfg"]]); KT = data.k["test"]
    run = Path(a.run)
    net = EOGNet().to(dev); net.load_state_dict(torch.load(run / "eognet.pt", map_location=dev)); net.eval()
    with torch.no_grad():
        install_estimates(data, net)
    G = GeneratorV3(KT[f"vmd_{spec['cfg']}"].shape[2], eog_path=spec["eog_path"]).to(dev)
    G.load_state_dict(torch.load(run / "gan3_snrbest.pt", map_location=dev)); G.eval()

    X = np.load(Path(a.klados) / "klados_contaminated_eeg.npy").astype(np.float32)
    Sx = np.load(Path(a.klados) / "klados_pure_eeg.npy").astype(np.float32)
    rec = KT["rec"]; sc_ = KT["scale"].cpu().numpy()[:, None, None]
    xb_raw = KT["xb"].cpu().numpy() * sc_
    # window start of every test row, found by matching its raw non-frontal block in the recording
    t0 = []
    for i, r in enumerate(rec):
        cand = range(0, X.shape[-1] - xb_raw.shape[-1] + 1, xb_raw.shape[-1] // 2)
        t0.append(min(cand, key=lambda t: np.abs(X[r][BACK, t:t + xb_raw.shape[-1]] - xb_raw[i]).mean()))
    W = xb_raw.shape[-1]
    cut = lambda A: np.stack([A[r][:, t:t + W] for r, t in zip(rec, t0)])  # noqa: E731
    S19, X19 = cut(Sx), cut(X)

    res = dict(note="Klados fold-0 test recordings (in-sample for the final model); window = 1024 samples; "
                    "ASR = asrpy on whole 19-ch recordings, calibrated per recording.",
               recordings=sorted({int(r) for r in rec}), windows=int(len(rec)), rows={})
    res["rows"]["raw"] = scores(X19, S19)
    asr = {}
    for k in map(float, a.cutoffs.split(",")):
        recs = sorted(set(rec.tolist()))
        Ax = {r: asr_recording(X[r], k) for r in recs}; As = {r: asr_recording(Sx[r], k) for r in recs}
        asr[k] = (cut(Ax), cut(As))
        Y = X19.copy(); Y[:, BACK] = asr[k][0][:, BACK]
        res["rows"][f"raw front + ASR k={k:g} back"] = scores(Y, S19)
        Yc = S19.copy(); Yc[:, BACK] = asr[k][1][:, BACK]
        res.setdefault("clean_input_change_back", {})[f"k={k:g}"] = float(
            np.mean(np.linalg.norm(Yc[:, BACK] - S19[:, BACK], axis=-1) / np.linalg.norm(S19[:, BACK], axis=-1)))
        print("ASR", k, "back SNR", round(res["rows"][f"raw front + ASR k={k:g} back"]["non-frontal"]["snr"], 2), flush=True)
    with torch.no_grad():
        for mode in ("real", "est", "none"):
            yf = raw_units(run_model(G, KT, spec, mode)[0], KT)
            Y = X19.copy(); Y[:, FRONT] = yf
            res["rows"][f"SF-GAN [{mode}] + back unchanged"] = scores(Y, S19)
            for k, (ax, _) in asr.items():
                Y2 = Y.copy(); Y2[:, BACK] = ax[:, BACK]
                res["rows"][f"SF-GAN [{mode}] + ASR k={k:g} back"] = scores(Y2, S19)
    for name, r in res["rows"].items():
        print(f"{name:40s} " + " ".join(f"{g} {r[g]['snr']:.2f}" for g in ("frontal", "non-frontal", "whole")), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
