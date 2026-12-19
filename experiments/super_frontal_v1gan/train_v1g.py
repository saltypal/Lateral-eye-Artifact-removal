"""Train and test Super Frontal V1-GAN arms on one Klados fold (OSF participant split fixed).

Per fold: (1) the Detector (CNN-LSTM, EEG only) on OSF train participants + Klados train recordings;
(2) every requested corrector arm; (3) test on the fold's Klados test recordings (ground truth) and on the OSF test
participants (no ground truth), each with the corrector always on and gated by the Detector.

Arms (name: model, VMD config, judges, OSF-EOG training term):
  gan          Generator  3_500   yes  yes      <- Super Frontal GAN (main)
  gan_k3a2000  Generator  3_2000  yes  yes      faculty VMD parameters
  gan_noeog    Generator  3_500   yes  no       no EOG anywhere in training on OSF
  cnnlstm      Generator  3_500   no   yes      same network without the judges
  mlp          MLPGate    3_500   no   yes      faculty-size 2.6 k-parameter head, EEG-only
  mlp_k3a2000  MLPGate    3_2000  no   yes      faculty size + faculty VMD
  sf21_*       SF21       3_2000 / 3_500  no  yes  the 21 Oct Super Frontal (4,899 parameters, MEASURED EOG input)

Losses (EOG and clean EEG are targets only, never inputs):
  Klados   L1 + multi-resolution log-STFT to the clean EEG, band-power error (neural preservation)
  OSF rest output = input (L1) + band-power error (neural preservation on calm EEG)
  OSF eye  alpha/beta/gamma power unchanged (neural preservation); RF = |cov(out, EOG)| / |cov(in, EOG)| (optional)
  judges   hinge GAN, three judges (waveform, slow waveform, spectrogram); real = Klados clean + OSF rest,
           fake = outputs on Klados, OSF eye and OSF rest windows; lambda 0.05, ramp epochs 2-8
Model selection (pre-registered, same for all arms): Klados-val SNR/10 + (1 - OSF-val RF) - 2 x OSF-val rest change.

  python train_v1g.py --prep DIR --out DIR --fold 0 --arms gan,cnnlstm [--epochs 30] [--smoke]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import score_v1g as sc
from models_v1g import SF21, Detector, Generator, MLPGate, judges, n_params

ARMS = {
    "gan": dict(model="gen", cfg="3_500", adv=0.05, w_eog=1.0),
    "gan_k3a2000": dict(model="gen", cfg="3_2000", adv=0.05, w_eog=1.0),
    "gan_noeog": dict(model="gen", cfg="3_500", adv=0.05, w_eog=0.0),
    "cnnlstm": dict(model="gen", cfg="3_500", adv=0.0, w_eog=1.0),
    "mlp": dict(model="mlp", cfg="3_500", adv=0.0, w_eog=1.0),
    "mlp_k3a2000": dict(model="mlp", cfg="3_2000", adv=0.0, w_eog=1.0),
    # the 21 Oct 2026 system (measured EOG at inference), retrained with the faculty and the Auto-VMD v2 settings
    "sf21_k3a2000": dict(model="sf21", cfg="3_2000", adv=0.0, w_eog=1.0),
    "sf21_k3a500": dict(model="sf21", cfg="3_500", adv=0.0, w_eog=1.0),
}
BANDS_T = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 40))


# ----------------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, prep, fold, dev, cfgs):
        meta = json.loads((Path(prep) / "prep.json").read_text())
        f = meta["klados_folds"][fold]
        kl = np.load(Path(prep) / "klados.npz"); of = np.load(Path(prep) / "osf.npz")
        self.dev = dev
        rec = kl["rec"]
        self.k = {}
        for part in ("train", "val", "test"):
            idx = np.where(np.isin(rec, f[part]))[0]
            if len(idx) == 0:                                   # smoke: tiny prep
                idx = np.arange(len(rec))
            self.k[part] = self._pack(kl, idx, cfgs, gt=True)
        split = of["split"]
        self.o = {}
        for part in ("train", "val", "test"):
            idx = np.where(split == part)[0]
            if len(idx) == 0:
                idx = np.arange(len(split))
            self.o[part] = self._pack(of, idx, cfgs, gt=False)
        self.meta = dict(klados={p: len(v["x"]) for p, v in self.k.items()}, osf={p: len(v["x"]) for p, v in self.o.items()},
                         klados_test_recs=f["test"])

    def _pack(self, d, idx, cfgs, gt):
        sc_ = d["scale"][idx].astype(np.float32)[:, None, None]
        out = dict(x=d["x"][idx] / sc_, mask=d["mask"][idx].astype(bool), scale=d["scale"][idx].astype(np.float32),
                   raw_x=d["x"][idx])
        for c in cfgs:
            out[f"vmd_{c}"] = d[f"vmd_{c}"][idx].astype(np.float32) / sc_[..., None]
        if gt:
            out.update(s=d["s"][idx] / sc_, e=d["e"][idx], rec=d["rec"][idx], raw_s=d["s"][idx])
            for c in cfgs:
                if f"svmd_{c}" in d:
                    out[f"svmd_{c}"] = d[f"svmd_{c}"][idx].astype(np.float32) / sc_[..., None]
        else:
            out.update(e=d["e"][idx], eev=d["eev"][idx], cond=d["cond"][idx], part=d["part"][idx])
        t = {k: (torch.from_numpy(np.ascontiguousarray(v)).to(self.dev) if k not in ("part", "raw_x", "raw_s", "rec", "eev")
                 else v) for k, v in out.items()}
        return t


def batch(D, n, rng, cfg, keys=("x", "mask", "s", "e", "cond"), where=None):
    pool = np.arange(len(D["x"])) if where is None else where
    i = torch.from_numpy(rng.choice(pool, n, replace=len(pool) < n)).to(D["x"].device)
    b = {k: D[k][i] for k in keys if k in D}
    b["vmd"] = D[f"vmd_{cfg}"][i]
    return b


def augment(b, rng, drop_fp):
    B = b["x"].shape[0]
    a = torch.from_numpy(rng.uniform(0.7, 1.4, B).astype(np.float32)).to(b["x"].device)
    for k in ("x", "s", "vmd"):
        if k in b:
            b[k] = b[k] * (a.view(-1, 1, 1, 1) if b[k].dim() == 4 else a.view(-1, 1, 1))
    if drop_fp:
        drop = torch.from_numpy(rng.random(B) < 0.5).to(b["x"].device)
        m = b["mask"].clone(); m[drop, 0] = False; m[drop, 1] = False
        b["mask"] = m
        keep = m.float()
        b["x"] = b["x"] * keep[..., None]; b["vmd"] = b["vmd"] * keep[..., None, None]
        if "s" in b:
            b["s"] = b["s"] * keep[..., None]
    return b


# --------------------------------------------------------------------------------------------------- losses
def bandpow(x):
    X = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1).abs().pow(2)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / 200).to(x.device)
    return {b: X[..., (f >= lo) & (f < hi)].mean(-1) for b, (lo, hi) in BANDS_T.items()}


def band_loss(a, b, mask, bands=tuple(BANDS_T)):
    Pa, Pb = bandpow(a), bandpow(b)
    m = mask.float()
    err = sum(((Pa[k] + 1e-6).log() - (Pb[k] + 1e-6).log()).abs() for k in bands) / len(bands)
    return (err * m).sum() / m.sum().clamp_min(1)


def stft_loss(a, b, mask):
    m = mask.flatten()
    a = a.flatten(0, 1)[m]; b = b.flatten(0, 1)[m]
    loss = 0
    for n in (64, 128, 256):
        w = torch.hann_window(n, device=a.device)
        A = torch.stft(a, n, n // 4, window=w, return_complex=True).abs()
        Bm = torch.stft(b, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (A.add(1e-3).log() - Bm.add(1e-3).log()).abs().mean()
    return loss / 3


def l1(a, b, mask):
    m = mask.float()[..., None]
    return ((a - b).abs() * m).sum() / (m.sum() * a.shape[-1]).clamp_min(1)


def rf_loss(out, x, e, cond, mask):
    d = (cond != 2).long()
    ee = e[torch.arange(len(e)), d]
    ee = ee - ee.mean(-1, keepdim=True)
    cov = lambda a: ((a - a.mean(-1, keepdim=True)) * ee[:, None]).mean(-1).abs() * mask.float()  # noqa: E731
    return (cov(out).sum(1) / cov(x).sum(1).clamp_min(1e-6)).mean()


def waves(y, mask, n, rng):
    w = y[mask][:, None]
    if len(w) > n:
        w = w[torch.from_numpy(rng.choice(len(w), n, replace=False)).to(y.device)]
    return w


# ------------------------------------------------------------------------------------------------ inference
@torch.no_grad()
def run_model(G, D, cfg, bs=32):
    outs, gates = [], []
    for i in range(0, len(D["x"]), bs):
        y, g = G(D["x"][i:i + bs], D[f"vmd_{cfg}"][i:i + bs], D["mask"][i:i + bs], D["e"][i:i + bs])
        outs.append(y); gates.append(g.mean(-1))
    return torch.cat(outs), torch.cat(gates)


@torch.no_grad()
def detect(det, D, bs=64):
    return torch.cat([torch.sigmoid(det(D["x"][i:i + bs], D["mask"][i:i + bs])) for i in range(0, len(D["x"]), bs)]).cpu().numpy()


def osf_val_score(y, D):
    yc = y.cpu().numpy(); x = D["x"].cpu().numpy(); m = D["mask"].cpu().numpy(); cond = D["cond"].cpu().numpy()
    eev = D["eev"]
    eye = cond > 1
    d = np.where(cond == 2, 0, 1); e = eev[np.arange(len(eev)), d]
    e = e - e.mean(-1, keepdims=True)
    cov = lambda a: np.abs(((a - a.mean(-1, keepdims=True)) * e[:, None]).mean(-1)) * m  # noqa: E731
    rf = float((cov(yc).sum(1) / (cov(x).sum(1) + 1e-9))[eye].mean())
    rest = ~eye
    ch = np.sqrt(((yc - x) ** 2 * m[..., None]).sum((1, 2)) / ((x ** 2 * m[..., None]).sum((1, 2)) + 1e-9))
    return rf, float(ch[rest].mean())


def klados_val_snr(y, D):
    s = D["s"]; m = D["mask"].float()
    snr = 10 * torch.log10(s.pow(2).sum(-1) / (y - s).pow(2).sum(-1).clamp_min(1e-9))
    return float(((snr * m).sum(1) / m.sum(1)).mean())


# ------------------------------------------------------------------------------------------------- training
def train_detector(data, args, rng, log):
    dev = data.dev
    det = Detector().to(dev)
    opt = torch.optim.AdamW(det.parameters(), 1e-3, weight_decay=1e-4)
    K, O = data.k["train"], data.o["train"]
    # Klados: contaminated windows labelled 1 when the true artifact is >= 5 % of frontal energy; clean windows 0
    art = ((K["x"] - K["s"]).pow(2).sum((1, 2)) / K["x"].pow(2).sum((1, 2))).cpu().numpy()
    best, best_state, t0 = -1, None, time.time()
    for ep in range(args.det_epochs):
        det.train()
        for _ in range(args.steps):
            ob = batch(O, 48, rng, args.cfgs[0], keys=("x", "mask", "cond"))
            kb = batch(K, 8, rng, args.cfgs[0], keys=("x", "s", "mask"))
            ki = torch.from_numpy(rng.choice(len(K["x"]), 8)).to(dev)
            kx = torch.cat([K["x"][ki], K["s"][ki]]); km = torch.cat([K["mask"][ki], K["mask"][ki]])
            ky = torch.cat([torch.from_numpy((art[ki.cpu().numpy()] >= 0.05).astype(np.float32)).to(dev),
                            torch.zeros(8, device=dev)])
            kb = augment(dict(x=kx, mask=km, vmd=torch.zeros(1, device=dev).expand(16, 1, 1, 1)), rng, True)
            ob = augment(ob, rng, False)
            x = torch.cat([ob["x"], kb["x"]]); m = torch.cat([ob["mask"], kb["mask"]])
            y = torch.cat([(ob["cond"] > 1).float(), ky])
            loss = F.binary_cross_entropy_with_logits(det(x, m), y)
            opt.zero_grad(); loss.backward(); opt.step()
        det.eval()
        pv = detect(det, data.o["val"]); yv = (data.o["val"]["cond"].cpu().numpy() > 1)
        auc = auroc(pv, yv)
        if auc > best:
            best, best_state = auc, copy.deepcopy(det.state_dict())
        log(f"detector ep {ep} loss {loss.item():.3f} val AUROC {auc:.3f}")
    det.load_state_dict(best_state); det.eval()
    pv = detect(det, data.o["val"]); yv = data.o["val"]["cond"].cpu().numpy() > 1
    grid = np.linspace(0.05, 0.95, 91)
    youden = [((pv >= t) & yv).sum() / max(yv.sum(), 1) - ((pv >= t) & ~yv).sum() / max((~yv).sum(), 1) for t in grid]
    theta = float(grid[int(np.argmax(youden))])
    res = dict(params=n_params(det), val_auroc=best, theta=theta, seconds=round(time.time() - t0, 1))
    pt = detect(det, data.o["test"]); yt = data.o["test"]["cond"].cpu().numpy()
    res["osf_test"] = dict(auroc=auroc(pt, yt > 1), fire_rate={c: float((pt[yt == k] >= theta).mean())
                                                               for k, c in {1: "rest", 2: "H", 3: "V", 4: "B"}.items() if (yt == k).any()},
                           balanced_acc=float(((pt >= theta) == (yt > 1))[yt > 1].mean() / 2 + ((pt >= theta) == (yt > 1))[yt == 1].mean() / 2))
    KT = data.k["test"]
    pk = detect(det, KT); pkc = detect(det, dict(x=KT["s"], mask=KT["mask"]))
    res["klados_test"] = dict(fire_contaminated=float((pk >= theta).mean()), fire_clean=float((pkc >= theta).mean()),
                              auroc=auroc(np.concatenate([pk, pkc]), np.r_[np.ones(len(pk)), np.zeros(len(pkc))] > 0))
    log("detector " + json.dumps(res))
    return det, theta, res, dict(osf=pt, klados=pk)


def auroc(p, y):
    y = np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p); r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def train_arm(name, data, args, rng, log):
    spec = ARMS[name]; cfg = spec["cfg"]; dev = data.dev
    S = data.k["train"][f"vmd_{cfg}"].shape[2]
    G = {"gen": Generator, "mlp": MLPGate, "sf21": SF21}[spec["model"]](S).to(dev)
    optG = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.9))
    use_adv = spec["adv"] > 0
    if use_adv:
        J = judges().to(dev)
        optD = torch.optim.Adam(J.parameters(), 2e-4, betas=(0.5, 0.9))
    K, O = data.k["train"], data.o["train"]
    ocond = O["cond"].cpu().numpy()
    rest_i, eye_i = np.where(ocond == 1)[0], np.where(ocond > 1)[0]
    best, best_state, bad, hist, t0 = -1e9, None, 0, [], time.time()
    for ep in range(args.epochs):
        G.train()
        ramp = float(np.clip((ep - 2 + 1) / 6, 0, 1)) if use_adv else 0.0
        agg = {}
        for _ in range(args.steps):
            kb = augment(batch(K, 12, rng, cfg), rng, True)
            ob_e = augment(batch(O, 12, rng, cfg, where=eye_i), rng, False)
            ob_r = augment(batch(O, 8, rng, cfg, where=rest_i), rng, False)
            yk, _ = G(kb["x"], kb["vmd"], kb["mask"], kb["e"])
            ye, _ = G(ob_e["x"], ob_e["vmd"], ob_e["mask"], ob_e["e"])
            yr, _ = G(ob_r["x"], ob_r["vmd"], ob_r["mask"], ob_r["e"])
            L = dict(sup=l1(yk, kb["s"], kb["mask"]) + stft_loss(yk, kb["s"], kb["mask"]),
                     band=0.5 * band_loss(yk, kb["s"], kb["mask"]),
                     rest=2.0 * l1(yr, ob_r["x"], ob_r["mask"]) + 0.5 * band_loss(yr, ob_r["x"], ob_r["mask"]),
                     keep=0.5 * band_loss(ye, ob_e["x"], ob_e["mask"], ("alpha", "beta", "gamma")))
            if spec["w_eog"] > 0:
                L["eog"] = spec["w_eog"] * rf_loss(ye, ob_e["x"], ob_e["e"], ob_e["cond"], ob_e["mask"])
            if use_adv and ramp > 0:
                fakes = torch.cat([waves(yk, kb["mask"], 48, rng), waves(ye, ob_e["mask"], 48, rng), waves(yr, ob_r["mask"], 32, rng)])
                L["adv"] = spec["adv"] * ramp * -sum(j(fakes).mean() for j in J) / len(J)
            loss = sum(L.values())
            optG.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); optG.step()
            if use_adv:
                real = torch.cat([waves(kb["s"], kb["mask"], 64, rng), waves(ob_r["x"], ob_r["mask"], 64, rng)])
                fake = fakes.detach() if ramp > 0 else torch.cat([waves(yk, kb["mask"], 48, rng), waves(ye, ob_e["mask"], 48, rng)]).detach()
                ld = sum(F.relu(1 - j(real)).mean() + F.relu(1 + j(fake)).mean() for j in J)
                optD.zero_grad(); ld.backward(); optD.step()
                agg["d_hinge"] = agg.get("d_hinge", 0) + ld.item() / args.steps
            for k, v in L.items():
                agg[k] = agg.get(k, 0) + v.item() / args.steps
        G.eval()
        ykv, _ = run_model(G, data.k["val"], cfg); yov, _ = run_model(G, data.o["val"], cfg)
        snr = klados_val_snr(ykv, data.k["val"]); rf, rest = osf_val_score(yov, data.o["val"])
        score = snr / 10 + (1 - rf) - 2 * rest
        hist.append(dict(ep=ep, score=score, kl_val_snr=snr, osf_val_rf=rf, osf_val_rest=rest, **{k: round(v, 4) for k, v in agg.items()}))
        log(f"{name} ep {ep} " + " ".join(f"{k} {v:.3f}" for k, v in hist[-1].items() if k != "ep"))
        if score > best:
            best, best_state, bad = score, copy.deepcopy(G.state_dict()), 0
        else:
            bad += 1
        if (bad >= args.patience and ep + 1 >= args.min_epochs) or time.time() - t0 > args.budget_min * 60:
            break
    G.load_state_dict(best_state); G.eval()
    best_ep = max(hist, key=lambda h: h["score"])["ep"]
    return G, dict(arm=name, **spec, params=n_params(G), epochs_run=len(hist), best_epoch=best_ep,
                   seconds=round(time.time() - t0, 1), history=hist)


# -------------------------------------------------------------------------------------------------- testing
def to_raw(y, D):
    return y.cpu().numpy() * D["scale"][:, None, None].cpu().numpy()


def evaluate(y, D_k, D_o, yo, p_k, p_o, theta):
    xk, xo = D_k["raw_x"], D_o["raw_x"]
    out = {}
    for gated in (False, True):
        ck = np.where((p_k >= theta)[:, None, None], y, xk) if gated else y
        co = np.where((p_o >= theta)[:, None, None], yo, xo) if gated else yo
        tag = "gated" if gated else "always"
        out[f"klados_{tag}"] = sc.klados(ck, D_k["raw_s"], xk, D_k["mask"].cpu().numpy(), D_k["rec"])
        out[f"osf_{tag}"] = sc.osf(co, xo, D_o["eev"], D_o["cond"].cpu().numpy(), D_o["mask"].cpu().numpy(), D_o["part"])
    return out


def examples(y, D_k, yo, D_o, gk, go):
    """A few raw traces for the report figures (fold 0 only): one Klados window, one OSF window per condition."""
    ex = {}
    w = int(np.argmax(((D_k["raw_x"] - D_k["raw_s"]) ** 2).sum((1, 2))))
    ex["klados"] = dict(x=D_k["raw_x"][w].round(3).tolist(), s=D_k["raw_s"][w].round(3).tolist(), y=y[w].round(3).tolist(),
                        gates=gk[w].cpu().numpy().round(3).tolist())
    cond = D_o["cond"].cpu().numpy()
    for c, n in {1: "rest", 2: "H", 3: "V", 4: "B"}.items():
        idx = np.where(cond == c)[0]
        if len(idx):
            w = int(idx[len(idx) // 2])
            ex[f"osf_{n}"] = dict(x=D_o["raw_x"][w].round(3).tolist(), y=yo[w].round(3).tolist(), eog=D_o["eev"][w].round(3).tolist(),
                                  mask=D_o["mask"][w].cpu().numpy().tolist(), gates=go[w].cpu().numpy().round(3).tolist())
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--arms", default="gan,cnnlstm")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--min_epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--det_epochs", type=int, default=12); ap.add_argument("--budget_min", type=float, default=25)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")
    a.cfgs = sorted({ARMS[n]["cfg"] for n in arms})
    if a.smoke:
        a.epochs, a.min_epochs, a.steps, a.det_epochs = 2, 1, 3, 1
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out) / f"fold{a.fold}"; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    data = Data(a.prep, a.fold, dev, a.cfgs)
    log(f"fold {a.fold} data {json.dumps(data.meta)} device {dev}")
    det, theta, det_res, probs = train_detector(data, a, rng, log)
    (out / "detector.json").write_text(json.dumps(det_res, indent=1))
    torch.save(det.state_dict(), out / "detector.pt")
    for name in arms:
        G, res = train_arm(name, data, a, rng, log)
        cfg = ARMS[name]["cfg"]
        yk, gk = run_model(G, data.k["test"], cfg); yo, go = run_model(G, data.o["test"], cfg)
        res["test"] = evaluate(to_raw(yk, data.k["test"]), data.k["test"], data.o["test"], to_raw(yo, data.o["test"]),
                               probs["klados"], probs["osf"], theta)
        res["mean_gate_osf"] = {c: go[data.o["test"]["cond"] == k].mean((0, 1)).cpu().numpy().round(4).tolist()
                                for k, c in {1: "rest", 2: "H", 3: "V", 4: "B"}.items()}
        res["detector_theta"] = theta
        KT = data.k["test"]
        if f"svmd_{cfg}" in KT:          # clean-input replay (21 Oct report, Table 15): feed clean EEG, measure change
            ys, _ = run_model(G, dict(x=KT["s"], mask=KT["mask"], e=KT["e"], **{f"vmd_{cfg}": KT[f"svmd_{cfg}"]}), cfg)
            ps = detect(det, dict(x=KT["s"], mask=KT["mask"]))
            ys = ys.cpu().numpy(); s_ = KT["s"].cpu().numpy(); m = KT["mask"].cpu().numpy()[..., None]
            def change(y):
                return np.sqrt((((y - s_) ** 2) * m).sum((1, 2)) / ((s_ ** 2 * m).sum((1, 2)) + 1e-12))
            ch_a = change(ys); ch_g = change(np.where((ps >= theta)[:, None, None], ys, s_))
            recs = np.unique(KT["rec"])
            per = lambda v: [float(v[KT["rec"] == r].mean()) for r in recs]  # noqa: E731
            res["clean_input"] = dict(always_mean=float(np.mean(per(ch_a))), always_max=float(np.max(per(ch_a))),
                                      gated_mean=float(np.mean(per(ch_g))), gated_max=float(np.max(per(ch_g))),
                                      detector_fire_on_clean=float((ps >= theta).mean()))
        if a.fold == 0:
            res["examples"] = examples(to_raw(yk, data.k["test"]), data.k["test"], to_raw(yo, data.o["test"]), data.o["test"], gk, go)
        (out / f"{name}.json").write_text(json.dumps(res))
        torch.save(G.state_dict(), out / f"{name}.pt")
        t = res["test"]
        log(f"TEST {name} klados SNR {t['klados_always']['snr']:.2f} (gated {t['klados_gated']['snr']:.2f}) | OSF H/V/B "
            f"{t['osf_always'].get('corr_H', np.nan):.3f}/{t['osf_always'].get('corr_V', np.nan):.3f}/{t['osf_always'].get('corr_B', np.nan):.3f} "
            f"rest {t['osf_always'].get('rest_change', np.nan):.3f} | gated H/V/B {t['osf_gated'].get('corr_H', np.nan):.3f}/"
            f"{t['osf_gated'].get('corr_V', np.nan):.3f}/{t['osf_gated'].get('corr_B', np.nan):.3f} rest {t['osf_gated'].get('rest_change', np.nan):.3f}")


if __name__ == "__main__":
    main()
