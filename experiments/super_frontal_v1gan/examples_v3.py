"""Example traces of the final SF-GAN v3 for the report's before/after signal plots.

  python examples_v3.py --prep DIR --run DIR --out examples.json

Same windows and format as test_arm() in train_v2.py (pilot gan3.json, modes[md]["examples"]):
  klados: the Klados test window with the largest artifact (x, s, y: 7x1024, uV)
  osf_rest/H/V/B: the middle OSF test window of each condition (x, y: 7x1024, eog: 2x1024, mask: 7)
Extra windows go in modes[md]["extra"]: klados = 2 more windows (largest artifact in other recordings),
osf_* = windows at 1/4 and 3/4 of each condition. Klados test = fold-0 test recordings (IN-SAMPLE for the
final model); the OSF test participants are held out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models_v3 import EOGNet, GeneratorV3
from train_v2 import Data, raw_units, run_model
from train_v3 import ARMS, install_estimates

CONDS = {1: "rest", 2: "H", 3: "V", 4: "B"}


def kl(KT, Y, w):
    return dict(window=int(w), rec=int(KT["rec"][w]), x=KT["raw_x"][w].round(3).tolist(),
                s=KT["raw_s"][w].round(3).tolist(), y=Y[w].round(3).tolist())


def os_(OT, Y, mo, j):
    return dict(window=int(j), x=OT["raw_x"][j].round(3).tolist(), y=Y[j].round(3).tolist(),
                eog=OT["eev"][j].round(3).tolist(), mask=mo[j].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="gan3_snrbest.pt")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = ARMS["gan3"]; data = Data(a.prep, -1, dev, [spec["cfg"]])
    run = Path(a.run)
    net = EOGNet().to(dev); net.load_state_dict(torch.load(run / "eognet.pt", map_location=dev)); net.eval()
    G = GeneratorV3(data.k["test"][f"vmd_{spec['cfg']}"].shape[2], eog_path=spec["eog_path"]).to(dev)
    G.load_state_dict(torch.load(run / a.ckpt, map_location=dev)); G.eval()
    KT, OT = data.k["test"], data.o["test"]
    mo = OT["mask"].cpu().numpy(); cond = OT["cond"].cpu().numpy()
    art = ((KT["raw_x"] - KT["raw_s"]) ** 2).sum((1, 2))
    order = np.argsort(-art); w0 = int(order[0])
    kx, seen = [], {int(KT["rec"][w0])}
    for w in order[1:]:  # largest-artifact window of the next recordings
        if int(KT["rec"][w]) not in seen and len(kx) < 2:
            kx.append(int(w)); seen.add(int(KT["rec"][w]))
    res = dict(ckpt=a.ckpt, note="final model r3c; Klados windows = fold-0 test recordings, IN-SAMPLE for the final "
                                 "model; OSF windows = held-out test participants; units uV", modes={})
    with torch.no_grad():
        install_estimates(data, net)
        for md in ("none", "est", "real"):
            Yk = raw_units(run_model(G, KT, spec, md)[0], KT); Yo = raw_units(run_model(G, OT, spec, md)[0], OT)
            ex, extra = dict(klados=kl(KT, Yk, w0)), dict(klados=[kl(KT, Yk, w) for w in kx])
            for k, c in CONDS.items():
                idx = np.where(cond == k)[0]
                if len(idx):
                    ex[f"osf_{c}"] = os_(OT, Yo, mo, int(idx[len(idx) // 2]))
                    extra[f"osf_{c}"] = [os_(OT, Yo, mo, int(idx[len(idx) * q // 4])) for q in (1, 3)]
            res["modes"][md] = dict(examples=ex, extra=extra)
            print(md, "klados windows", [w0] + kx, "osf conds", sorted(c for c in ex if c.startswith("osf")), flush=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
