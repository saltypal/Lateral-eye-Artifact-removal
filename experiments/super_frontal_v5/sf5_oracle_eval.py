"""Oracle test: what if the real EOG were available at inference time? (diagnostic only, never the method)

For every trained fold (best_G.pt + result.json) and its never-seen OSF test sessions, compare on the same trials:
  est      Super Frontal as trained: EEG-estimated eye sources (numbers copied from result.json)
  gan_eog  same trained generator, but its eye input is the REAL EOG (VMD/ASR features recomputed), subtraction
           matrix = per-session EOG regression B (fitted on that session's eye trials)
  reg_eog  plain EOG regression x - B.E (classic real-EOG method, no network)

Metrics are the ones in eval_osf: |corr| of frontal channels with the evaluation EOG (horizontal/vertical/blink, raw and
out), rest-trial frontal change, and OSF-SemiSim region SNR. Caveats (also written into the JSON):
  * the regression uses `eyes`, evaluation uses `evaluation_eyes`; if they are the same derivation the residual corr
    of reg_eog is close to 0 by construction;
  * SemiSim was built as base + B.EOG with a per-participant B, so with the real EOG it is near-circular (upper bound).

python sf5_oracle_eval.py --prep DIR --runs DIR --out DIR [--workers 4]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sf5_train_stage import FR5, Generator, corr, features, region_snr, run_full  # noqa: E402
from sf5_prep_stage import vmd2  # noqa: E402

KEYS = ("whole", "frontal", "middle", "posterior")


def vmd_job(e):
    return vmd2(e.astype(np.float64)).astype(np.float16)


def session_oracle(d, pool):
    """Real-EOG inputs for one OSF session: B (19,2), VMD of eyes for real and semi trials, sig."""
    mask = d["mask"].astype(bool)
    cond = d["real_condition"]
    eye = np.where(np.isin(cond, [2, 3, 4]))[0]
    E = d["real_eyes"].astype(np.float64)
    X = d["real_x"].astype(np.float64)
    Ee = np.concatenate([E[i] for i in eye], -1)
    Xe = np.concatenate([X[i] for i in eye], -1)
    B = np.zeros((19, 2))
    Bm, *_ = np.linalg.lstsq(Ee.T, Xe[mask].T, rcond=None)
    B[mask] = Bm.T
    SE = d["semi_eyes"].astype(np.float64)
    vm = pool.map(vmd_job, list(E) + list(SE), chunksize=4)
    sig = np.std(np.moveaxis(E, 1, 0).reshape(2, -1), axis=-1) + 1e-6
    return dict(B=B.astype(np.float32), vr=vm[: len(E)], vs=vm[len(E):], sig=sig.astype(np.float32))


def score(d, outs_real, outs_semi):
    mask = d["mask"].astype(bool)
    fr = [c for c in FR5 if mask[c]]
    X, E, cond = d["real_x"].astype(np.float32), d["real_eval_eyes"], d["real_condition"]
    r = {}
    for c, name, ax in ((2, "horizontal", 0), (3, "vertical", 1), (4, "blink", 1)):
        idx = np.where(cond == c)[0]
        r[name] = dict(raw=float(np.median([np.mean([corr(X[i][ch], E[i][ax]) for ch in fr]) for i in idx])),
                       out=float(np.median([np.mean([corr(outs_real[i][ch], E[i][ax]) for ch in fr]) for i in idx]))) if len(idx) else None
    rest = np.where(cond == 1)[0]
    r["rest_change_frontal"] = float(np.median([np.linalg.norm(outs_real[i][fr] - X[i][fr]) / np.linalg.norm(X[i][fr])
                                                for i in rest])) if len(rest) else None
    sem = [region_snr(o, d["semi_s"][t].astype(np.float32), mask) for t, o in enumerate(outs_semi)]
    r["semi"] = {k: float(np.mean([s[k] for s in sem if s[k] is not None])) for k in KEYS}
    return r


@torch.no_grad()
def gan_eog(G, d, o, dev):
    mask = d["mask"].astype(bool)
    outs = []
    for xs, es, vms, asr in ((d["real_x"], d["real_eyes"], o["vr"], d["real_asr"]), (d["semi_x"], d["semi_eyes"], o["vs"], d["semi_asr"])):
        cur = []
        for t in range(len(xs)):
            y = es[t].astype(np.float32)
            it = dict(x=xs[t].astype(np.float32), f=features(y, vms[t], asr[t], o["sig"]), y=y, sig=o["sig"], A=o["B"],
                      mask=mask.astype(np.float32))
            cur.append(run_full(G, it, dev)[0])
        outs.append(cur)
    return outs


def reg_eog(d, o):
    m = d["mask"].astype(np.float32)[:, None]
    return [[(x - o["B"] @ e) * m for x, e in zip(d[k + "_x"].astype(np.float32), d[k + "_eyes"].astype(np.float32))]
            for k in ("real", "semi")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = sorted(f.parent for f in Path(a.runs).rglob("best_G.pt") if (f.parent / "result.json").is_file())
    print("folds", [f.name for f in folds], flush=True)
    cache, report = {}, dict(caveats=__doc__.split("Caveats (also written into the JSON):")[1].split("python ")[0].strip(), folds={})
    with Pool(a.workers) as pool:
        for fd in folds:
            t0 = time.time()
            res = json.loads((fd / "result.json").read_text())
            G = Generator(w=res["args"].get("width", 32)).to(dev)
            G.load_state_dict(torch.load(fd / "best_G.pt", map_location=dev)); G.eval()
            per = {}
            for rec, est in res["osf_test"].items():
                d = dict(np.load(Path(a.prep) / f"osf_{rec}.npz"))
                if rec not in cache:
                    cache[rec] = session_oracle(d, pool)
                o = cache[rec]
                per[rec] = dict(est=est, gan_eog=score(d, *gan_eog(G, d, o, dev)), reg_eog=score(d, *reg_eog(d, o)))
            summ = {}
            for v in ("est", "gan_eog", "reg_eog"):
                s = {k: float(np.median([r[v][k]["out"] for r in per.values() if r[v].get(k)])) for k in ("horizontal", "vertical", "blink")}
                s["raw"] = {k: float(np.median([r["est"][k]["raw"] for r in per.values() if r["est"].get(k)])) for k in ("horizontal", "vertical", "blink")}
                s["rest_change_frontal"] = float(np.median([r[v]["rest_change_frontal"] for r in per.values() if r[v]["rest_change_frontal"] is not None]))
                s["semi"] = {k: float(np.mean([r[v]["semi"][k] for r in per.values()])) for k in KEYS}
                summ[v] = s
            report["folds"][fd.name] = dict(summary=summ, sessions=per, seconds=round(time.time() - t0))
            line = " | ".join(f"{v} H/V/B {s['horizontal']:.3f}/{s['vertical']:.3f}/{s['blink']:.3f} rest {s['rest_change_frontal']:.3f} "
                              f"semi {s['semi']['whole']:.2f}" for v, s in summ.items())
            print(f"ORACLE {fd.name}: {line} ({time.time() - t0:.0f}s)", flush=True)
            (out / "sf5_oracle_eval.json").write_text(json.dumps(report, indent=1, default=float))
    print("oracle eval finished", flush=True)


if __name__ == "__main__":
    main()
