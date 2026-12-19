"""Super Frontal GAN v2: EOG-optional inputs, clean-reference judge, identity and Higuchi losses, physics mixtures.

Changes from train_v1g.py (18 Dec 2026, user request):
  * EOG is OPTIONAL at run time. The generator gets two reference signals (HEOG, VEOG, RMS-normalised) and a
    3-way flag [real EOG, estimated EOG, none]. Training draws the mode at random per window (modality dropout),
    so one model runs with measured EOG, with an EEG-only estimate, or with nothing. Estimated EOG = ridge regression
    from lagged frontal EEG (lags -6..6 step 2), fitted per fold on training windows, one variant with and one
    without Fp1/Fp2. Every arm is tested in every mode it supports.
  * Fourth judge D_pair, only where clean EEG exists (Klados, physics mixtures): real (input, clean), fake (input, output).
  * Identity loss: clean Klados EEG through the model must come out unchanged (VMD of the clean window).
  * Higuchi loss: |HFD(output) - HFD(clean)| on Klados and |HFD(output) - HFD(input)| on OSF rest.
  * Training also uses physics mixtures: Klados clean EEG + a physiological eye field (lateral column antisymmetric).

Arms                                   model   VMD     judges  pair  EOG in  OSF-EOG loss
  gan2 (main)                          gen     3_500   3       yes   opt     yes
  cnnlstm2                             gen     3_500   0       no    opt     yes
  gan2_k3a2000                         gen     3_2000  3       yes   opt     yes
  gan2_nopair                          gen     3_500   3       no    opt     yes
  gan2_noeog                           gen     3_500   3       yes   none    no      (no EOG anywhere in training)
  mlp2 / mlp2_k3a2000                  MLP     3_500 / 3_2000  0  no  none    yes     (faculty-size head, EEG only)
  sf21_k3a2000 / sf21_k3a500           21/10   3_2000 / 3_500  0  no  real    yes     (tested with real and estimated EOG)

  python train_v2.py --prep DIR --out DIR --fold 0 --arms gan2,cnnlstm2 [--smoke]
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
from models_v1g import SF21, Generator, JPair, MLPGate, judges, n_params
from train_v1g import auroc, band_loss, detect, l1, rf_loss, stft_loss, train_detector, waves

BASE = dict(adv=0.0, pair=False, ref=False, w_eog=1.0)
ARMS = {
    "gan2": dict(model="gen", cfg="3_500", adv=0.05, pair=True, ref=True),
    "cnnlstm2": dict(model="gen", cfg="3_500", ref=True),
    "gan2_k3a2000": dict(model="gen", cfg="3_2000", adv=0.05, pair=True, ref=True),
    "gan2_nopair": dict(model="gen", cfg="3_500", adv=0.05, ref=True),
    "gan2_noeog": dict(model="gen", cfg="3_500", adv=0.05, pair=True, w_eog=0.0),
    "mlp2": dict(model="mlp", cfg="3_500"),
    "mlp2_k3a2000": dict(model="mlp", cfg="3_2000"),
    "sf21_k3a2000": dict(model="sf21", cfg="3_2000"),
    "sf21_k3a500": dict(model="sf21", cfg="3_500"),
}
ARMS = {k: {**BASE, **v} for k, v in ARMS.items()}
MODES = {"real": 0, "est": 1, "none": 2}
LAGS = list(range(-6, 7, 2))
W_IDT, W_HFD = 1.0, 2.0


def modes_of(spec):
    if spec["model"] == "sf21":
        return ["real", "est"]
    return ["real", "est", "none"] if spec["ref"] else ["none"]


def main_mode(spec):
    return "real" if spec["model"] == "sf21" else "none"


def norm_ref(e):
    e = e - e.mean(-1, keepdim=True)
    return e / e.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)


# ------------------------------------------------------------------------------------------- EOG estimator
def lagfeat(x, mask):
    xm = x * mask.float()[..., None]
    f = torch.cat([torch.roll(xm, l, -1) for l in LAGS], 1)
    return torch.cat([f, torch.ones_like(f[:, :1])], 1)            # (B, 7*len(LAGS)+1, T)


class EOGEstimator:
    """Ridge regression frontal EEG -> normalised HEOG/VEOG; variant 'full' (Fp1/Fp2 present) and 'nofp'."""

    def fit(self, sets, lam=1e-1):
        self.W = {}
        for var in ("full", "nofp"):
            XtX, XtY = 0, 0
            for D in sets:
                m = D["mask"].clone()
                if var == "nofp":
                    m[:, :2] = False
                else:
                    keep = m[:, 0] & m[:, 1]
                    if not keep.any():
                        continue
                for i in range(0, len(D["x"]), 64):
                    sl = slice(i, i + 64)
                    mm = m[sl] if var == "nofp" else m[sl][keep[sl]]
                    xx = D["x"][sl] if var == "nofp" else D["x"][sl][keep[sl]]
                    ee = D["e"][sl] if var == "nofp" else D["e"][sl][keep[sl]]
                    if len(xx) == 0:
                        continue
                    Fm = lagfeat(xx, mm)[..., ::4]; Y = norm_ref(ee)[..., ::4]
                    XtX = XtX + torch.einsum("bft,bgt->fg", Fm, Fm).double(); XtY = XtY + torch.einsum("bft,bct->fc", Fm, Y).double()
            if isinstance(XtX, int):
                continue
            n = XtX.shape[0]
            self.W[var] = torch.linalg.solve(XtX + lam * torch.trace(XtX) / n * torch.eye(n, device=XtX.device, dtype=XtX.dtype), XtY).float()
        return self

    @torch.no_grad()
    def predict(self, x, mask):
        out = torch.zeros(x.shape[0], 2, x.shape[-1], device=x.device)
        full = mask[:, 0] & mask[:, 1]
        for var, sel in (("full", full), ("nofp", ~full)):
            if sel.any() and var in self.W:
                m = mask[sel].clone()
                if var == "nofp":
                    m[:, :2] = False
                out[sel] = norm_ref(torch.einsum("bft,fc->bct", lagfeat(x[sel], m), self.W[var]))
        return out

    @torch.no_grad()
    def quality(self, D):
        """Correlation of the estimate with the real EOG (H, V), mean over windows."""
        p = self.predict(D["x"], D["mask"]); r = norm_ref(D["e"])
        return [float((p[:, c] * r[:, c]).mean(-1).mean()) for c in (0, 1)]


# ------------------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self, prep, fold, dev, cfgs):
        meta = json.loads((Path(prep) / "prep.json").read_text())
        kl = np.load(Path(prep) / "klados.npz"); of = np.load(Path(prep) / "osf.npz")
        if fold < 0:
            # final model: train on all Klados recordings. Klados val/test reuse fold 0's lists, so they are
            # in-sample (checkpoint picking only). OSF val/test participants stay held out as usual.
            f0 = meta["klados_folds"][0]
            f = dict(train=sorted({int(r) for r in np.unique(kl["rec"])}), val=f0["val"], test=f0["test"])
        else:
            f = meta["klados_folds"][fold]
        self.dev = dev
        rec, phys = kl["rec"], kl["phys"].astype(bool)
        self.k = {}
        for part, sel in (("train", None), ("val", False), ("test", False), ("test_phys", True)):
            src = "test" if part == "test_phys" else part
            idx = np.where(np.isin(rec, f[src]) & ((phys == sel) if sel is not None else True))[0]
            if len(idx) == 0:
                idx = np.where((phys == sel) if sel is not None else np.ones(len(rec), bool))[0]
            self.k[part] = self._pack(kl, idx, cfgs, True)
        split = of["split"]
        self.o = {}
        for part in ("train", "val", "test"):
            idx = np.where(split == part)[0]
            if len(idx) == 0:
                idx = np.arange(len(split))
            self.o[part] = self._pack(of, idx, cfgs, False)
        self.est = EOGEstimator().fit([self.k["train"], self.o["train"]])
        for D in list(self.k.values()) + list(self.o.values()):
            self._add_est(D)
        self.meta = dict(klados={p: len(v["x"]) for p, v in self.k.items()}, osf={p: len(v["x"]) for p, v in self.o.items()},
                         klados_test_recs=f["test"],
                         est_quality=dict(osf_val=self.est.quality(self.o["val"]), klados_val=self.est.quality(self.k["val"])))

    def _add_est(self, D):
        full = torch.ones_like(D["mask"]); nofp = D["mask"].clone(); nofp[:, :2] = False
        D["est_full"] = self.est.predict(D["x"], D["mask"] | full) if "s" in D else torch.zeros_like(D["e"])
        D["est_nofp"] = self.est.predict(D["x"], nofp)
        if "s" in D:
            D["sest_full"] = self.est.predict(D["s"], D["mask"] | full); D["sest_nofp"] = self.est.predict(D["s"], nofp)
        D["e_n"] = norm_ref(D["e"])

    def _pack(self, d, idx, cfgs, gt):
        sc_ = d["scale"][idx].astype(np.float32)[:, None, None]
        out = dict(x=d["x"][idx] / sc_, mask=d["mask"][idx].astype(bool), scale=d["scale"][idx].astype(np.float32),
                   raw_x=d["x"][idx], e=d["e"][idx].astype(np.float32))
        for c in cfgs:
            out[f"vmd_{c}"] = d[f"vmd_{c}"][idx].astype(np.float32) / sc_[..., None]
        if "xb" in d:                                           # v3: 12 non-frontal channels as context
            out.update(xb=d["xb"][idx] / sc_, mask_b=d["mask_b"][idx].astype(bool))
            if gt:
                out["sb"] = d["sb"][idx] / sc_
        if gt:
            out.update(s=d["s"][idx] / sc_, rec=d["rec"][idx], raw_s=d["s"][idx])
            for c in cfgs:
                if f"svmd_{c}" in d:
                    out[f"svmd_{c}"] = d[f"svmd_{c}"][idx].astype(np.float32) / sc_[..., None]
        else:
            out.update(eev=d["eev"][idx], cond=d["cond"][idx], part=d["part"][idx])
        keep_np = ("part", "raw_x", "raw_s", "rec", "eev")
        return {k: (torch.from_numpy(np.ascontiguousarray(v)).to(self.dev) if k not in keep_np else v) for k, v in out.items()}


def est_for(D, i, mask, clean=False):
    """Estimated reference for rows i of D, matching the (possibly augmented) montage."""
    pre = "sest" if clean else "est"
    full = mask[:, 0] & mask[:, 1]
    return torch.where(full[:, None, None], D[f"{pre}_full"][i], D[f"{pre}_nofp"][i])


def batch(D, n, rng, cfg, where=None):
    pool = np.arange(len(D["x"])) if where is None else where
    i = torch.from_numpy(rng.choice(pool, n, replace=len(pool) < n)).to(D["x"].device)
    b = {k: D[k][i] for k in ("x", "mask", "s", "e_n", "cond", "xb", "sb", "mask_b") if k in D}
    b["vmd"] = D[f"vmd_{cfg}"][i]
    if f"svmd_{cfg}" in D:
        b["svmd"] = D[f"svmd_{cfg}"][i]
    b["_i"] = i
    return b


def augment(b, rng, drop_fp):
    B = b["x"].shape[0]
    a = torch.from_numpy(rng.uniform(0.7, 1.4, B).astype(np.float32)).to(b["x"].device)
    for k in ("x", "s", "vmd", "svmd", "xb", "sb"):
        if k in b:
            b[k] = b[k] * (a.view(-1, 1, 1, 1) if b[k].dim() == 4 else a.view(-1, 1, 1))
    if drop_fp:
        drop = torch.from_numpy(rng.random(B) < 0.5).to(b["x"].device)
        m = b["mask"].clone(); m[drop, 0] = False; m[drop, 1] = False
        b["mask"] = m; keep = m.float()
        for k in ("x", "s"):
            if k in b:
                b[k] = b[k] * keep[..., None]
        for k in ("vmd", "svmd"):
            if k in b:
                b[k] = b[k] * keep[..., None, None]
    return b


def refs(D, b, spec, rng, clean=False, mode=None):
    """-> (eyes (B,2,T), src (B,3)) for this arm; mode None = random per window (training)."""
    B = b["x"].shape[0]; dev = b["x"].device
    if spec["model"] == "sf21":
        m = np.full(B, MODES[mode or "real"])
    elif not spec["ref"]:
        m = np.full(B, 2)
    else:
        m = rng.integers(0, 3, B) if mode is None else np.full(B, MODES[mode])
    mt = torch.from_numpy(m).to(dev)
    est = est_for(D, b["_i"], b["mask"], clean)
    real = b["e_n"]
    eyes = torch.where((mt == 0)[:, None, None], real, torch.where((mt == 1)[:, None, None], est, torch.zeros_like(real)))
    return eyes, F.one_hot(mt, 3).float()


# ---------------------------------------------------------------------------------------------- Higuchi
def hfd_t(x, kmax=10):
    T = x.shape[-1]; L = []
    for k in range(1, kmax + 1):
        Lm = []
        for m in range(k):
            xs = x[:, m::k]; n = xs.shape[-1] - 1
            Lm.append(xs.diff(dim=-1).abs().sum(-1) * (T - 1) / (n * k) / k)
        L.append(torch.stack(Lm, 0).mean(0))
    lk = torch.log(torch.stack(L, -1) + 1e-12)
    lx = torch.log(1 / torch.arange(1, kmax + 1, device=x.device, dtype=x.dtype)); lxc = lx - lx.mean()
    return ((lk - lk.mean(-1, keepdim=True)) * lxc).sum(-1) / lxc.pow(2).sum()


def hfd_loss(a, b, mask):
    m = mask.flatten()
    return (hfd_t(a.flatten(0, 1)[m]) - hfd_t(b.flatten(0, 1)[m])).abs().mean()


# -------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def run_model(G, D, spec, mode, clean=False, bs=32):
    cfg = spec["cfg"]; outs, gates = [], []
    rng = np.random.default_rng(0)
    for i0 in range(0, len(D["x"]), bs):
        i = torch.arange(i0, min(i0 + bs, len(D["x"])), device=D["x"].device)
        b = dict(x=(D["s"] if clean else D["x"])[i], mask=D["mask"][i], e_n=D["e_n"][i], _i=i)
        vm = D[f"svmd_{cfg}" if clean else f"vmd_{cfg}"][i]
        eyes, src = refs(D, b, spec, rng, clean, mode)
        if getattr(G, "uses_back", False):
            y, g = G(b["x"], vm, b["mask"], eyes, src, xb=D["sb" if clean else "xb"][i], mb=D["mask_b"][i])
        else:
            y, g = G(b["x"], vm, b["mask"], eyes, src)
        outs.append(y); gates.append(g.mean(-1))
    return torch.cat(outs), torch.cat(gates)


def osf_val(y, D):
    yc = y.cpu().numpy(); x = D["x"].cpu().numpy(); m = D["mask"].cpu().numpy(); cond = D["cond"].cpu().numpy()
    eev = D["eev"]; eye = cond > 1
    e = eev[np.arange(len(eev)), np.where(cond == 2, 0, 1)]; e = e - e.mean(-1, keepdims=True)
    cov = lambda a: np.abs(((a - a.mean(-1, keepdims=True)) * e[:, None]).mean(-1)) * m  # noqa: E731
    rf = float((cov(yc).sum(1) / (cov(x).sum(1) + 1e-9))[eye].mean())
    ch = np.sqrt(((yc - x) ** 2 * m[..., None]).sum((1, 2)) / ((x ** 2 * m[..., None]).sum((1, 2)) + 1e-9))
    return rf, float(ch[~eye].mean())


def kl_snr(y, D):
    s = D["s"]; m = D["mask"].float()
    snr = 10 * torch.log10(s.pow(2).sum(-1) / (y - s).pow(2).sum(-1).clamp_min(1e-9))
    return float(((snr * m).sum(1) / m.sum(1)).mean())


# --------------------------------------------------------------------------------------------- training
def train_arm(name, data, args, rng, log):
    spec = ARMS[name]; cfg = spec["cfg"]; dev = data.dev
    S = data.k["train"][f"vmd_{cfg}"].shape[2]
    G = {"gen": lambda: Generator(S, n_ref=2 if spec["ref"] else 0), "mlp": lambda: MLPGate(S), "sf21": lambda: SF21(S)}[spec["model"]]().to(dev)
    optG = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.9))
    use_adv = spec["adv"] > 0
    if use_adv:
        J = judges().to(dev); JP = JPair().to(dev) if spec["pair"] else None
        params = list(J.parameters()) + (list(JP.parameters()) if JP is not None else [])
        optD = torch.optim.Adam(params, 2e-4, betas=(0.5, 0.9))
    K, O = data.k["train"], data.o["train"]
    ocond = O["cond"].cpu().numpy()
    rest_i, eye_i = np.where(ocond == 1)[0], np.where(ocond > 1)[0]
    best, best_state, bad, hist, t0 = -1e9, None, 0, [], time.time()
    for ep in range(args.epochs):
        G.train()
        ramp = float(np.clip((ep - 1) / 6, 0, 1)) if use_adv else 0.0
        agg = {}
        for _ in range(args.steps):
            kb = augment(batch(K, 12, rng, cfg), rng, True)
            ob_e = augment(batch(O, 12, rng, cfg, eye_i), rng, False)
            ob_r = augment(batch(O, 8, rng, cfg, rest_i), rng, False)
            yk, _ = G(kb["x"], kb["vmd"], kb["mask"], *refs(K, kb, spec, rng))
            ye, _ = G(ob_e["x"], ob_e["vmd"], ob_e["mask"], *refs(O, ob_e, spec, rng))
            yr, _ = G(ob_r["x"], ob_r["vmd"], ob_r["mask"], *refs(O, ob_r, spec, rng))
            ys, _ = G(kb["s"], kb["svmd"], kb["mask"], *refs(K, kb, spec, rng, clean=True))
            L = dict(sup=l1(yk, kb["s"], kb["mask"]) + stft_loss(yk, kb["s"], kb["mask"]),
                     band=0.5 * band_loss(yk, kb["s"], kb["mask"]),
                     idt=W_IDT * l1(ys, kb["s"], kb["mask"]),
                     hfd=W_HFD * (hfd_loss(yk, kb["s"], kb["mask"]) + hfd_loss(yr, ob_r["x"], ob_r["mask"])),
                     rest=2.0 * l1(yr, ob_r["x"], ob_r["mask"]) + 0.5 * band_loss(yr, ob_r["x"], ob_r["mask"]),
                     keep=0.5 * band_loss(ye, ob_e["x"], ob_e["mask"], ("alpha", "beta", "gamma")))
            if spec["w_eog"] > 0:
                L["eog"] = spec["w_eog"] * rf_loss(ye, ob_e["x"], O["e"][ob_e["_i"]], ob_e["cond"], ob_e["mask"])
            if use_adv and ramp > 0:
                fakes = torch.cat([waves(yk, kb["mask"], 48, rng), waves(ye, ob_e["mask"], 48, rng), waves(yr, ob_r["mask"], 32, rng)])
                adv = sum(j(fakes).mean() for j in J)
                if JP is not None:
                    sel = kb["mask"]
                    adv = adv + JP(kb["x"][sel][:, None], yk[sel][:, None]).mean()
                L["adv"] = -spec["adv"] * ramp * adv / (len(J) + (JP is not None))
            loss = sum(L.values())
            optG.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); optG.step()
            if use_adv:
                real = torch.cat([waves(kb["s"], kb["mask"], 64, rng), waves(ob_r["x"], ob_r["mask"], 64, rng)])
                fk = torch.cat([waves(yk, kb["mask"], 48, rng), waves(ye, ob_e["mask"], 48, rng), waves(yr, ob_r["mask"], 32, rng)]).detach()
                ld = sum(F.relu(1 - j(real)).mean() + F.relu(1 + j(fk)).mean() for j in J)
                if JP is not None:
                    sel = kb["mask"]; xs = kb["x"][sel][:, None]
                    ld = ld + F.relu(1 - JP(xs, kb["s"][sel][:, None])).mean() + F.relu(1 + JP(xs, yk.detach()[sel][:, None])).mean()
                optD.zero_grad(); ld.backward(); optD.step()
                agg["d_hinge"] = agg.get("d_hinge", 0) + ld.item() / args.steps
            for k, v in L.items():
                agg[k] = agg.get(k, 0) + v.item() / args.steps
        G.eval()
        sc_m = []
        for mode in modes_of(spec):
            ykv, _ = run_model(G, data.k["val"], spec, mode); yov, _ = run_model(G, data.o["val"], spec, mode)
            snr = kl_snr(ykv, data.k["val"]); rf, rest = osf_val(yov, data.o["val"])
            sc_m.append((mode, snr, rf, rest, snr / 10 + (1 - rf) - 2 * rest))
        score = float(np.mean([s[-1] for s in sc_m]))
        h = dict(ep=ep, score=score, **{f"{m}_{k}": v for m, *vals in sc_m for k, v in zip(("snr", "rf", "rest"), vals[:3])},
                 **{k: round(v, 4) for k, v in agg.items()})
        hist.append(h)
        log(f"{name} ep {ep} " + " ".join(f"{k} {v:.3f}" for k, v in h.items() if k != "ep"))
        if score > best:
            best, best_state, bad = score, copy.deepcopy(G.state_dict()), 0
        else:
            bad += 1
        if (bad >= args.patience and ep + 1 >= args.min_epochs) or time.time() - t0 > args.budget_min * 60:
            break
    G.load_state_dict(best_state); G.eval()
    return G, dict(arm=name, **spec, params=n_params(G), epochs_run=len(hist), best_epoch=max(hist, key=lambda h: h["score"])["ep"],
                   seconds=round(time.time() - t0, 1), history=hist)


# ---------------------------------------------------------------------------------------------- testing
def raw_units(y, D):
    return y.cpu().numpy() * D["scale"][:, None, None].cpu().numpy()


def test_arm(G, spec, data, det, theta, fold):
    KT, KP, OT = data.k["test"], data.k["test_phys"], data.o["test"]
    pk = detect(det, KT); po = detect(det, OT); pp = detect(det, KP)
    ps = detect(det, dict(x=KT["s"], mask=KT["mask"]))
    mk = KT["mask"].cpu().numpy(); mo = OT["mask"].cpu().numpy(); cond = OT["cond"].cpu().numpy()
    out = {}
    for mode in modes_of(spec):
        yk, gk = run_model(G, KT, spec, mode); yo, go = run_model(G, OT, spec, mode); yp, _ = run_model(G, KP, spec, mode)
        ys, _ = run_model(G, KT, spec, mode, clean=True)
        Yk, Yo, Yp, Ys = raw_units(yk, KT), raw_units(yo, OT), raw_units(yp, KP), raw_units(ys, KT)
        r = {}
        for gated in (False, True):
            tag = "gated" if gated else "always"
            ck = np.where((pk >= theta)[:, None, None], Yk, KT["raw_x"]) if gated else Yk
            co = np.where((po >= theta)[:, None, None], Yo, OT["raw_x"]) if gated else Yo
            cp = np.where((pp >= theta)[:, None, None], Yp, KP["raw_x"]) if gated else Yp
            cs = np.where((ps >= theta)[:, None, None], Ys, KT["raw_s"]) if gated else Ys
            r[f"klados_{tag}"] = sc.klados(ck, KT["raw_s"], KT["raw_x"], mk, KT["rec"])
            r[f"kphys_{tag}"] = sc.klados(cp, KP["raw_s"], KP["raw_x"], KP["mask"].cpu().numpy(), KP["rec"])
            r[f"osf_{tag}"] = sc.osf(co, OT["raw_x"], OT["eev"], cond, mo, OT["part"])
            ch = np.sqrt((((cs - KT["raw_s"]) ** 2) * mk[..., None]).sum((1, 2)) / ((KT["raw_s"] ** 2 * mk[..., None]).sum((1, 2)) + 1e-12))
            recs = np.unique(KT["rec"]); per = [float(ch[KT["rec"] == q].mean()) for q in recs]
            r[f"clean_input_{tag}"] = dict(mean=float(np.mean(per)), max=float(np.max(per)))
        r["mean_gate_osf"] = {c: go[torch.from_numpy(cond == k).to(go.device)].mean((0, 1)).cpu().numpy().round(4).tolist()
                              for k, c in {1: "rest", 2: "H", 3: "V", 4: "B"}.items() if (cond == k).any()}
        if fold == 0:
            w = int(np.argmax(((KT["raw_x"] - KT["raw_s"]) ** 2).sum((1, 2))))
            ex = dict(klados=dict(x=KT["raw_x"][w].round(3).tolist(), s=KT["raw_s"][w].round(3).tolist(), y=Yk[w].round(3).tolist()))
            for k, c in {1: "rest", 2: "H", 3: "V", 4: "B"}.items():
                idx = np.where(cond == k)[0]
                if len(idx):
                    j = int(idx[len(idx) // 2])
                    ex[f"osf_{c}"] = dict(x=OT["raw_x"][j].round(3).tolist(), y=Yo[j].round(3).tolist(),
                                         eog=OT["eev"][j].round(3).tolist(), mask=mo[j].tolist())
            r["examples"] = ex
        out[mode] = r
    out["detector_fire_on_clean"] = float((ps >= theta).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--arms", default="gan2,cnnlstm2")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--min_epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--det_epochs", type=int, default=12); ap.add_argument("--budget_min", type=float, default=20)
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
    det, theta, det_res, _ = train_detector(data, a, rng, log)
    det_res["fire_klados_phys"] = float((detect(det, data.k["test_phys"]) >= theta).mean())
    (out / "detector.json").write_text(json.dumps(det_res, indent=1))
    torch.save(det.state_dict(), out / "detector.pt")
    for name in arms:
        G, res = train_arm(name, data, a, rng, log)
        spec = ARMS[name]
        res["modes"] = test_arm(G, spec, data, det, theta, a.fold)
        res["main_mode"] = main_mode(spec)
        res["test"] = res["modes"][res["main_mode"]]          # headline numbers (EEG only, except the 21/10 model)
        res["detector_theta"] = theta; res["est_quality"] = data.meta["est_quality"]
        (out / f"{name}.json").write_text(json.dumps(res))
        torch.save(G.state_dict(), out / f"{name}.pt")
        for mode in modes_of(spec):
            t = res["modes"][mode]
            log(f"TEST {name} [{mode}] klados {t['klados_always']['snr']:.2f} dB (gated {t['klados_gated']['snr']:.2f}, phys "
                f"{t['kphys_always']['snr']:.2f}) | OSF H/V/B {t['osf_always'].get('corr_H', np.nan):.3f}/"
                f"{t['osf_always'].get('corr_V', np.nan):.3f}/{t['osf_always'].get('corr_B', np.nan):.3f} rest "
                f"{t['osf_always'].get('rest_change', np.nan):.3f} (gated {t['osf_gated'].get('rest_change', np.nan):.3f}) | "
                f"clean-input {t['clean_input_always']['mean']:.3f} (gated {t['clean_input_gated']['mean']:.3f})")


if __name__ == "__main__":
    main()
