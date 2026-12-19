"""Post-evaluation of trained arms (neural preservation), from saved checkpoints.

For every <runs>/fold*/<arm>.pt (+ detector.pt):
  clean-input replay  Klados test CLEAN EEG through the full pipeline (VMD recomputed on the clean windows);
                      frontal pooled RMS change per recording, corrector always on and Detector-gated (21/10 Table 15)
  Higuchi FD          |HFD(output) - HFD(clean)| on Klados test (k_max 10), and |HFD(output) - HFD(input)| on OSF
                      rest windows (a change on calm EEG)
With --baselines it also scores the uncorrected input and VME-GMETV with the same Higuchi measures.

  python posteval_v1g.py --prep DIR --runs DIR --out DIR [--baselines]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from models_v1g import Detector
from train_v1g import ARMS, SF21, Data, Generator, MLPGate, detect, run_model  # noqa: F401


def higuchi(x, kmax=10):
    """Higuchi fractal dimension of each row of x (..., T)."""
    x = np.asarray(x, float)
    T = x.shape[-1]
    lk = []
    ks = np.arange(1, kmax + 1)
    for k in ks:
        Lm = []
        for m in range(k):
            idx = np.arange(m, T, k)
            n = len(idx) - 1
            if n < 1:
                continue
            Lm.append(np.abs(np.diff(x[..., idx], axis=-1)).sum(-1) * (T - 1) / (n * k) / k)
        lk.append(np.mean(Lm, 0))
    lk = np.log(np.stack(lk, -1) + 1e-20)
    A = np.vstack([np.log(1 / ks), np.ones(kmax)]).T
    coef = np.linalg.lstsq(A, lk.reshape(-1, kmax).T, rcond=None)[0][0]
    return coef.reshape(x.shape[:-1])


def hfd_scores(y, ref, mask, rec):
    d = np.abs(higuchi(y) - higuchi(ref))
    m = mask.astype(bool)
    per_w = np.array([d[w][m[w]].mean() for w in range(len(d))])
    recs = np.unique(rec)
    return float(np.mean([per_w[rec == r].mean() for r in recs]))


def vme_job(args):
    from baselines_v1g import vme_window
    return vme_window(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for fdir in sorted(Path(a.runs).glob("fold*")):
        fold = int(fdir.name[4:])
        arms = [p.stem for p in fdir.glob("*.pt") if p.stem in ARMS]
        if not arms:
            continue
        cfgs = sorted({ARMS[n]["cfg"] for n in arms})
        data = Data(a.prep, fold, dev, cfgs)
        KT, OT = data.k["test"], data.o["test"]
        det = Detector().to(dev); det.load_state_dict(torch.load(fdir / "detector.pt", map_location=dev)); det.eval()
        rest = OT["cond"].cpu().numpy() == 1
        mk = KT["mask"].cpu().numpy(); mo = OT["mask"].cpu().numpy()
        for n in arms:
            spec = ARMS[n]; cfg = spec["cfg"]
            S = KT[f"vmd_{cfg}"].shape[2]
            G = {"gen": Generator, "mlp": MLPGate, "sf21": SF21}[spec["model"]](S).to(dev)
            G.load_state_dict(torch.load(fdir / f"{n}.pt", map_location=dev)); G.eval()
            theta = json.loads((fdir / f"{n}.json").read_text())["detector_theta"]
            r = res.setdefault(n, {})[fold] = {}
            yk, _ = run_model(G, KT, cfg); yk = yk.cpu().numpy()
            s_ = KT["s"].cpu().numpy(); x_ = KT["x"].cpu().numpy()
            pk = detect(det, KT)
            ykg = np.where((pk >= theta)[:, None, None], yk, x_)
            r["klados_hfd_dev"] = hfd_scores(yk, s_, mk, KT["rec"]); r["klados_hfd_dev_gated"] = hfd_scores(ykg, s_, mk, KT["rec"])
            yo, _ = run_model(G, OT, cfg); yo = yo.cpu().numpy(); xo = OT["x"].cpu().numpy()
            po = detect(det, OT)
            yog = np.where((po >= theta)[:, None, None], yo, xo)
            r["osf_rest_hfd_change"] = hfd_scores(yo[rest], xo[rest], mo[rest], OT["part"][rest])
            r["osf_rest_hfd_change_gated"] = hfd_scores(yog[rest], xo[rest], mo[rest], OT["part"][rest])
            if f"svmd_{cfg}" in KT:
                ys, _ = run_model(G, dict(x=KT["s"], mask=KT["mask"], e=KT["e"], **{f"vmd_{cfg}": KT[f"svmd_{cfg}"]}), cfg)
                ys = ys.cpu().numpy(); ps = detect(det, dict(x=KT["s"], mask=KT["mask"]))
                m3 = mk[..., None]
                def change(y):
                    return np.sqrt((((y - s_) ** 2) * m3).sum((1, 2)) / ((s_ ** 2 * m3).sum((1, 2)) + 1e-12))
                recs = np.unique(KT["rec"])
                per = lambda v: [float(v[KT["rec"] == q].mean()) for q in recs]  # noqa: E731
                ca, cg = change(ys), change(np.where((ps >= theta)[:, None, None], ys, s_))
                r["clean_input"] = dict(always_mean=float(np.mean(per(ca))), always_max=float(np.max(per(ca))),
                                        gated_mean=float(np.mean(per(cg))), gated_max=float(np.max(per(cg))),
                                        detector_fire_on_clean=float((ps >= theta).mean()))
            print(fold, n, json.dumps(r), flush=True)
        if a.baselines:
            r = res.setdefault("raw", {})[fold] = {}
            r["klados_hfd_dev"] = hfd_scores(x_, s_, mk, KT["rec"]); r["osf_rest_hfd_change"] = 0.0
            raw_k, raw_o = KT["raw_x"], OT["raw_x"]
            with Pool() as p:
                vk = np.stack(p.map(vme_job, list(zip(raw_k, mk)), chunksize=4))
                vo = np.stack(p.map(vme_job, list(zip(raw_o[rest], mo[rest])), chunksize=4))
            vk = np.where(np.isnan(vk), raw_k, vk); vo = np.where(np.isnan(vo), raw_o[rest], vo)
            r = res.setdefault("vme_gmetv", {})[fold] = {}
            r["klados_hfd_dev"] = hfd_scores(vk, KT["raw_s"], mk, KT["rec"])
            r["osf_rest_hfd_change"] = hfd_scores(vo, raw_o[rest], mo[rest], OT["part"][rest])
            print(fold, "baselines", json.dumps({k: res[k][fold] for k in ("raw", "vme_gmetv")}), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "posteval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
