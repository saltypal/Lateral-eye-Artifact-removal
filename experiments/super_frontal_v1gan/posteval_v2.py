"""Post-evaluation of trained v2 models on OSF test participants: rest-trial EOG correlation (and every other OSF
metric), for each eye-reference source, always-on and Detector-gated; plus raw / VME-GMETV / EOG regression.

  python posteval_v2.py --prep DIR --runs DIR [DIR ...] --arms gan2,cnnlstm2 --out OUT.json [--baselines]
Model weights are read from <runs>/runs/fold{f}/{arm}.pt and detector.pt / detector.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import score_v1g as sc
from models_v1g import SF21, Detector, Generator, MLPGate
from train_v1g import detect
from train_v2 import ARMS, Data, modes_of, raw_units, run_model


def find(roots, rel):
    for r in roots:
        hits = sorted(Path(r).rglob(rel))
        if hits:
            return hits[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--arms", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(","); cfgs = sorted({ARMS[n]["cfg"] for n in arms})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for f in map(int, a.folds.split(",")):
        data = Data(a.prep, f, dev, cfgs); OT = data.o["test"]
        mo = OT["mask"].cpu().numpy(); cond = OT["cond"].cpu().numpy()
        if a.baselines and f == 0:
            from baselines_v1g import methods
            outs, _ = methods(OT["raw_x"], OT["eev"], mo, 4)
            for m, y in outs.items():
                res.setdefault(m, {})["base"] = sc.osf(y, OT["raw_x"], OT["eev"], cond, mo, OT["part"])
                print(m, {k: round(v, 3) for k, v in res[m]["base"].items() if k.startswith("rest_")}, flush=True)
        dj = find(a.runs, f"fold{f}/detector.json"); dp = find(a.runs, f"fold{f}/detector.pt")
        det = Detector().to(dev); det.load_state_dict(torch.load(dp, map_location=dev)); det.eval()
        theta = json.loads(dj.read_text())["theta"]; po = detect(det, OT)
        for name in arms:
            pt = find(a.runs, f"fold{f}/{name}.pt")
            if pt is None:
                print("missing", name, f); continue
            spec = ARMS[name]; S = OT[f"vmd_{spec['cfg']}"].shape[2]
            G = {"gen": lambda: Generator(S, n_ref=2 if spec["ref"] else 0), "mlp": lambda: MLPGate(S),
                 "sf21": lambda: SF21(S)}[spec["model"]]().to(dev)
            G.load_state_dict(torch.load(pt, map_location=dev)); G.eval()
            for mode in modes_of(spec):
                yo, _ = run_model(G, OT, spec, mode); Yo = raw_units(yo, OT)
                r = {"always": sc.osf(Yo, OT["raw_x"], OT["eev"], cond, mo, OT["part"]),
                     "gated": sc.osf(np.where((po >= theta)[:, None, None], Yo, OT["raw_x"]), OT["raw_x"], OT["eev"], cond, mo, OT["part"])}
                res.setdefault(name, {}).setdefault(mode, {})[f] = r
                t = r["always"]
                print(f"fold {f} {name} [{mode}] rest |r| H {t['rest_corr_H']:.3f} V {t['rest_corr_V']:.3f} "
                      f"(raw {t['rest_raw_H']:.3f}/{t['rest_raw_V']:.3f}) gated H {r['gated']['rest_corr_H']:.3f} "
                      f"V {r['gated']['rest_corr_V']:.3f}", flush=True)
        Path(a.out).write_text(json.dumps(res))
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
