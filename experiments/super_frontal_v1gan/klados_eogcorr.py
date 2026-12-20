"""Residual eye activity on Klados: |r| between each method's frontal output and HEOG / VEOG.

  python klados_eogcorr.py --prep DIR --run DIR(final r3c) --cnnlstm FILE.pt --out klados_eogcorr.json

Set: the 11 fold-0 test recordings, real contamination only (no physics-mixture windows). Per window, |Pearson r|
between each of the 7 frontal channels and HEOG (and VEOG), averaged over channels; then averaged per recording;
then over recordings. "clean" (the pure EEG) is the floor: the EEG's own correlation with the eye channels.
Klados is in-sample for the final r3c model; CNN-LSTM is the fold-0 model (held out).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baselines_v1g import eog_reg
from baselines_v4 import ica_iclabel, per_window
from models_v1g import Detector, Generator
from models_v3 import EOGNet, GeneratorV3
from train_v1g import detect
from train_v2 import ARMS as ARMS2, Data, raw_units, run_model
from train_v3 import ARMS, install_estimates


def eogcorr(Y, E, rec):
    Yc = Y - Y.mean(-1, keepdims=True); Ec = E - E.mean(-1, keepdims=True)
    num = np.einsum("wct,wjt->wcj", Yc, Ec)
    den = np.sqrt((Yc ** 2).sum(-1))[..., None] * np.sqrt((Ec ** 2).sum(-1))[:, None, :] + 1e-12
    r = np.abs(num / den).mean(1)                                  # (W, 2): mean over the 7 frontal channels
    recs = np.unique(rec); per = np.stack([r[rec == q].mean(0) for q in recs])
    return dict(corr_H=float(per[:, 0].mean()), corr_V=float(per[:, 1].mean()),
                per_recording={str(int(q)): dict(H=round(float(h), 4), V=round(float(v), 4)) for q, (h, v) in zip(recs, per)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--cnnlstm", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--methods", default="vmd_plain,svmd_fcm,vme_gmetv,ica_iclabel")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((Path(a.prep) / "prep.json").read_text()); K = np.load(Path(a.prep) / "klados.npz")
    test = meta["klados_folds"][0]["test"]
    i = np.where(np.isin(K["rec"], test) & ~K["phys"].astype(bool))[0]
    if len(i) == 0:  # smoke prep
        i = np.where(~K["phys"].astype(bool))[0]
    X, S, E, rec, M = K["x"][i], K["s"][i], K["e"][i], K["rec"][i], K["mask"][i].astype(bool)
    res = dict(note="Klados fold-0 test recordings, real contamination; mean |r| of the 7 frontal outputs with HEOG/VEOG, "
                    "per recording then averaged. Final r3c is IN-SAMPLE on Klados; CNN-LSTM is the held-out fold-0 model; "
                    "eog_reg uses the real EOG at runtime (oracle).",
               recordings=sorted(int(q) for q in np.unique(rec)), windows=int(len(i)), methods={})
    put = lambda m, tag, Y: res["methods"].setdefault(m, {}).__setitem__(tag, eogcorr(Y, E, rec))  # noqa: E731
    print("windows", len(i), flush=True); put("clean", "-", S); put("raw", "-", X)
    put("eog_reg", "real", eog_reg(X, E, M))

    data = Data(a.prep, -1, dev, ["3_500"]); KT = data.k["test"]
    assert np.allclose(KT["raw_x"], X), "window order differs from klados.npz"
    with torch.no_grad():
        spec2 = {**ARMS2["cnnlstm2"], "name": "cnnlstm2"}  # ridge EOG estimates, as it was trained
        C = Generator(KT["vmd_3_500"].shape[2], n_ref=2).to(dev)
        C.load_state_dict(torch.load(a.cnnlstm, map_location=dev)); C.eval()
        for md in ("none", "est", "real"):
            put("cnnlstm", md, raw_units(run_model(C, KT, spec2, md)[0], KT))
        run = Path(a.run); spec = {**ARMS["gan3"], "name": "gan3"}
        net = EOGNet().to(dev); net.load_state_dict(torch.load(run / "eognet.pt", map_location=dev)); net.eval()
        install_estimates(data, net)
        G = GeneratorV3(KT["vmd_3_500"].shape[2], eog_path=spec["eog_path"]).to(dev)
        G.load_state_dict(torch.load(run / "gan3_snrbest.pt", map_location=dev)); G.eval()
        det = Detector().to(dev); det.load_state_dict(torch.load(run / "detector.pt", map_location=dev)); det.eval()
        theta = json.loads((run / "detector.json").read_text())["theta"]; fire = detect(det, KT) >= theta
        res["detector_fire_rate"] = float(fire.mean()); print("models start", flush=True)
        for md in ("none", "est", "real"):
            Y = raw_units(run_model(G, KT, spec, md)[0], KT)
            put("sfgan_r3c", f"{md}_always", Y)
            put("sfgan_r3c", f"{md}_gated", np.where(fire[:, None, None], Y, X))
    for name in a.methods.split(","):
        if name == "ica_iclabel":
            Y, _, _ = ica_iclabel(X, K["xb"][i], M, K["mask_b"][i].astype(bool), K["scale"][i], rec.astype(np.int64), a.workers)
        else:
            Y, fails, _ = per_window(name, X, M, a.workers)
            res.setdefault("failures", {})[name] = int(fails)
            if fails:
                raise SystemExit(f"{name}: {fails} of {len(X)} windows failed (missing package?)")
        put(name, "-", Y); print("done", name, flush=True)
    for m, d in res["methods"].items():
        for tag, v in d.items():
            print(f"{m:>10} {tag:>12}  |r| HEOG {v['corr_H']:.3f}  VEOG {v['corr_V']:.3f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
