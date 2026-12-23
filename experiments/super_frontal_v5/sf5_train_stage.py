"""Super Frontal v5 GAN (ADR-003 §11, option B). EEG-only at inference; EOG never enters the model.

Per recording, sf5_prep gives the EEG-estimated EOG ŷ (2 ch), its VMD (2 x 5 streams), an asrpy activity score
and the eye lead field Â. The generator G outputs a removal amount g(t) ∈ [0,1] per eye channel plus a small
bounded correction δ:   ô = g ⊙ ŷ + 0.1·tanh(δ)·σ,   ŝ = x − Â ô.

Setting X1 (headline): G trains on Klados (own mixture + physics-randomised mixtures, grouped fold f) with
ground truth; the GAN adapts on UNLABELED real EEG of one OSF participant half; tests on the other half
(never seen) and on the Klados test fold. Half = fold % 2, so every OSF participant is tested.

Losses: region-balanced field loss, negative SNR (per region), band-power / Higuchi curve-length / covariance
preservation (GT data); silence on real rest trials; D_quiet + D_spec (quiet-referenced, per session) and
D_dom (gradient reversal, Klados vs real) adversarial terms.

v5.1 (after the first X1 runs, see KAGGLE.md "Why no-GAN looked better"), identical for every arm:
  * the 3 OSF participants of the v3 split's "val" part are held out of the GAN pool AND of the test half; their
    SemiSim windows join Klados val in model selection (score = mean of the two whole-head SNRs). X1-strict keeps
    Klados-only selection but the same test set.
  * early stopping cannot fire before --min_epochs; the GAN ramps in over epochs [ramp_start, ramp_start+ramp_len)
    instead of after 20 % of the epoch budget (it used to switch on only at epoch 30-45, just as selection stopped).
  * the judges also see cleaned REST trials as fakes (a change to quiet EEG is caught), and D takes --d_steps updates
    per generator step.

  python sf5_train_stage.py --prep DIR --out DIR [--gpus 2] [--queue 0,1,2,3,4] [--epochs 150]
"""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from klados_folds import grouped_folds, subject_groups  # noqa: E402

FS = 200
REGIONS = {"frontal": [0, 1, 2, 3, 10, 11, 16], "middle": [4, 5, 17, 12, 13, 14, 15], "posterior": [6, 7, 8, 9, 18]}
RMASK = torch.zeros(3, 19)
for _i, _rows in enumerate(REGIONS.values()):
    RMASK[_i, _rows] = 1
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
FR5 = [2, 3, 10, 11, 16]  # frontal rows present in OSF (no FP1/FP2)


# ----------------------------------------------------------------------------------------------- data
def load_prep(prep):
    prep = Path(prep)
    kl = [dict(np.load(f)) for f in sorted(prep.glob("klados_*.npz"))]
    osf = {}
    for f in sorted(prep.glob("osf_*.npz")):
        d = dict(np.load(f))
        osf[f.stem[4:]] = d
    split = json.loads((prep / "split.json").read_text())["sessions"]
    return kl, osf, split


def participant(rec):
    return rec.split("_")[1]


def osf_halves(osf):
    parts = sorted({participant(r) for r in osf})
    h = {p: int(hashlib.sha256(p.encode()).hexdigest(), 16) % 2 for p in parts}
    return h


def features(y, vmd, asr, sig):
    """(2,T), (2,5,T), (T,), (2,) -> (13,T) float32 normalised inputs."""
    return np.concatenate([y / sig[:, None], (vmd.astype(np.float32) / sig[:, None, None]).reshape(10, -1),
                           np.log1p(asr.astype(np.float32))[None]], 0).astype(np.float32)


class Pools:
    def __init__(self, kl, osf, fold_spec, gan_half, halves, smoke=False, held=()):
        self.gt = []                     # (x, s, feat, y, sig, A, mask) per Klados recording-variant
        self.val, self.test = [], []
        idx = {"train": fold_spec["train"], "val": fold_spec["val"], "test": fold_spec["test"]}
        if smoke:
            idx = {k: list(range(len(kl))) for k in idx}
        for part, ids in idx.items():
            for i in ids:
                d = kl[i]
                for v in range(len(d["x"])):
                    y = d["y"][v]; sig = np.std(y, axis=-1) + 1e-6
                    item = dict(x=d["x"][v], s=d["s"] * d["mask"][v][:, None], f=features(y, d["vmd"][v], d["asr"][v], sig),
                                y=y, sig=sig, A=d["A"][v], mask=d["mask"][v].astype(np.float32), kind=str(d["kind"][v]), rec=i)
                    {"train": self.gt, "val": self.val, "test": self.test}[part].append(item)
        self.real_eye, self.real_rest, self.osf_test, self.osf_val = [], {}, {}, []
        for rec, d in osf.items():
            sig = np.std(np.moveaxis(d["real_y"], 1, 0).reshape(2, -1), axis=-1) + 1e-6
            cond = d["real_condition"]
            if rec in held and not smoke:                               # selection only: SemiSim windows
                self.osf_val += [dict(x=d["semi_x"][t].astype(np.float32), s=d["semi_s"][t].astype(np.float32),
                                      f=features(d["semi_y"][t], d["semi_vmd"][t], d["semi_asr"][t], sig), y=d["semi_y"][t],
                                      sig=sig, A=d["A"], mask=d["mask"].astype(np.float32), kind="osfv", rec=rec)
                                 for t in range(len(d["semi_x"]))]
                continue
            trials = [dict(x=d["real_x"][t].astype(np.float32), f=features(d["real_y"][t], d["real_vmd"][t], d["real_asr"][t], sig),
                           y=d["real_y"][t], sig=sig, A=d["A"], mask=d["mask"].astype(np.float32), rec=rec, cond=int(cond[t]))
                      for t in range(len(cond))]
            if smoke or halves[participant(rec)] == gan_half:          # unlabeled GAN pool: EEG only
                self.real_rest[rec] = [t for t in trials if t["cond"] == 1]
                self.real_eye += [t for t in trials if t["cond"] != 1]
            if smoke or halves[participant(rec)] != gan_half:          # never-seen test half
                self.osf_test[rec] = d
        self.real_rest = {k: v for k, v in self.real_rest.items() if v}
        self.real_eye = [t for t in self.real_eye if t["rec"] in self.real_rest]


def crop(item, keys, L, rng, start=None):
    T = item["x"].shape[-1]
    s = rng.integers(0, T - L + 1) if start is None else start
    return {k: (item[k][..., s:s + L] if isinstance(item[k], np.ndarray) and item[k].shape[-1] == T else item[k]) for k in keys}


def batch(items, dev):
    out = {}
    for k in items[0]:
        if isinstance(items[0][k], np.ndarray):
            out[k] = torch.as_tensor(np.stack([it[k] for it in items]), dtype=torch.float32, device=dev)
    return out


# ---------------------------------------------------------------------------------------------- model
def block(ci, co, k=7, d=1):
    return nn.Sequential(nn.Conv1d(ci, co, k, padding=d * (k // 2), dilation=d), nn.GroupNorm(8, co), nn.GELU())


class Generator(nn.Module):
    def __init__(self, cin=13, w=32):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 4 * w]
        self.inp = block(cin, ch[0])
        self.down = nn.ModuleList([nn.Sequential(nn.Conv1d(ch[i], ch[i + 1], 4, 2, 1), nn.GroupNorm(8, ch[i + 1]), nn.GELU(),
                                                 block(ch[i + 1], ch[i + 1])) for i in range(3)])
        self.mid = nn.Sequential(block(ch[3], ch[3], 3, 2), block(ch[3], ch[3], 3, 4), block(ch[3], ch[3], 3, 8))
        self.up = nn.ModuleList([nn.ConvTranspose1d(ch[i + 1], ch[i], 4, 2, 1) for i in reversed(range(3))])
        self.fuse = nn.ModuleList([block(2 * ch[i], ch[i]) for i in reversed(range(3))])
        self.head = nn.Conv1d(ch[0], 4, 1)
        self.feat_dim = ch[3]

    def forward(self, f):
        T = f.shape[-1]
        pad = (-T) % 8
        h = F.pad(f, (0, pad), mode="reflect") if pad else f
        skips = [self.inp(h)]
        for d in self.down:
            skips.append(d(skips[-1]))
        z = self.mid(skips[-1])
        h = z
        for up, fuse, sk in zip(self.up, self.fuse, reversed(skips[:-1])):
            h = fuse(torch.cat([up(h), sk], 1))
        out = self.head(h)[..., :T]
        return torch.sigmoid(out[:, :2]), 0.1 * torch.tanh(out[:, 2:]), z


def apply(G, b):
    g, d, z = G(b["f"])
    o = g * b["y"] + d * b["sig"][..., None]
    shat = b["x"] - torch.einsum("bck,bkt->bct", b["A"], o)
    return shat * b["mask"][..., None], o, g, z


class Grl(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def sn(m):
    return nn.utils.parametrizations.spectral_norm(m)


class DQuiet(nn.Module):                       # input: candidate (2) + same-session quiet reference (2)
    def __init__(self, w=32):
        super().__init__()
        self.net = nn.Sequential(sn(nn.Conv1d(4, w, 9, 2, 4)), nn.LeakyReLU(0.2), sn(nn.Conv1d(w, 2 * w, 9, 2, 4)),
                                 nn.LeakyReLU(0.2), sn(nn.Conv1d(2 * w, 4 * w, 9, 2, 4)), nn.LeakyReLU(0.2),
                                 sn(nn.Conv1d(4 * w, 1, 9, 1, 4)))

    def forward(self, cand, ref):
        return self.net(torch.cat([cand, ref], 1)).mean((1, 2))


class DSpec(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.net = nn.Sequential(sn(nn.Conv2d(4, w, 3, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(w, 2 * w, 3, 2, 1)),
                                 nn.LeakyReLU(0.2), sn(nn.Conv2d(2 * w, 1, 3, 1, 1)))

    def forward(self, cand, ref):
        return self.net(torch.cat([logspec(cand), logspec(ref)], 1)).mean((1, 2, 3))


def logspec(x):
    B, C, T = x.shape
    S = torch.stft(x.reshape(B * C, T), n_fft=128, hop_length=32, window=torch.hann_window(128, device=x.device),
                   return_complex=True).abs()
    return torch.log1p(S).reshape(B, C, S.shape[-2], S.shape[-1])


class DDom(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 1))

    def forward(self, z):
        return self.net(Grl.apply(z)).squeeze(-1)


# --------------------------------------------------------------------------------------------- losses
def region_w(mask):
    return RMASK.to(mask.device)[None] * mask[:, None]                                     # (B,3,19)


def renergy(z, w):
    return torch.einsum("bct,brc->br", z ** 2, w)


def gt_losses(shat, b):
    w = region_w(b["mask"])
    f, fhat = b["x"] - b["s"], b["x"] - shat
    es = renergy(b["s"], w)
    field = (renergy(fhat - f, w) / (renergy(f, w) + 1e-3 * es + 1e-8)).mean()
    snr = 10 * torch.log10((es + 1e-8) / (renergy(shat - b["s"], w) + 1e-8))
    l_snr = -snr.clamp(max=40).mean()
    Ps, Po = torch.fft.rfft(b["s"]).abs() ** 2, torch.fft.rfft(shat).abs() ** 2
    fr = torch.fft.rfftfreq(b["s"].shape[-1], 1 / FS).to(shat.device)
    band = 0
    for lo, hi in BANDS:
        m = ((fr >= lo) & (fr < hi)).float()
        bs, bo = torch.einsum("bcf,f,brc->br", Ps, m, w), torch.einsum("bcf,f,brc->br", Po, m, w)
        band = band + (torch.log(bo + 1e-8) - torch.log(bs + 1e-8)).abs().mean()
    hig = 0
    for k in range(1, 11):
        ls = torch.einsum("bct,brc->br", (b["s"][..., k:] - b["s"][..., :-k]).abs(), w)
        lo = torch.einsum("bct,brc->br", (shat[..., k:] - shat[..., :-k]).abs(), w)
        hig = hig + (torch.log(lo + 1e-8) - torch.log(ls + 1e-8)).abs().mean() / 10
    Cs = torch.einsum("bct,bdt->bcd", b["s"], b["s"]); Co = torch.einsum("bct,bdt->bcd", shat, shat)
    cov = (torch.linalg.matrix_norm(Co - Cs) / (torch.linalg.matrix_norm(Cs) + 1e-8)).mean()
    return dict(field=field, snr=l_snr, band=band / len(BANDS), higuchi=hig, cov=cov), snr.detach()


# ------------------------------------------------------------------------------------------- evaluate
@torch.no_grad()
def run_full(G, item, dev):
    b = batch([{k: item[k] for k in ("x", "f", "y", "sig", "A", "mask")}], dev)
    shat, o, g, _ = apply(G, b)
    return shat[0].cpu().numpy(), g[0].cpu().numpy()


def snr_db(o, s):
    return float(10 * np.log10((s ** 2).sum() / max(((o - s) ** 2).sum(), 1e-20)))


def region_snr(o, s, mask):
    out = {}
    for name, rows in list(REGIONS.items()) + [("whole", list(range(19)))]:
        r = [c for c in rows if mask[c]]
        out[name] = snr_db(o[r], s[r]) if r else None
    return out


def eval_gt(G, items, dev):
    per = [region_snr(run_full(G, it, dev)[0], it["s"], it["mask"]) | dict(kind=it["kind"], rec=it["rec"]) for it in items]
    keys = ["whole", "frontal", "middle", "posterior"]
    summ = {}
    for kind in sorted({p["kind"][:4] for p in per}):
        sel = [p for p in per if p["kind"].startswith(kind)]
        summ[kind] = {k: float(np.mean([p[k] for p in sel if p[k] is not None])) for k in keys}
    return per, summ


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(abs((a * b).sum()) / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-20))


@torch.no_grad()
def eval_osf(G, osf_test, dev, out_dir):
    res, saved = {}, {}
    for rec, d in osf_test.items():
        sig = np.std(np.moveaxis(d["real_y"], 1, 0).reshape(2, -1), axis=-1) + 1e-6
        mask = d["mask"].astype(bool)
        fr = [c for c in FR5 if mask[c]]
        outs = []
        for t in range(len(d["real_x"])):
            it = dict(x=d["real_x"][t].astype(np.float32), f=features(d["real_y"][t], d["real_vmd"][t], d["real_asr"][t], sig),
                      y=d["real_y"][t], sig=sig, A=d["A"], mask=mask.astype(np.float32))
            outs.append(run_full(G, it, dev)[0])
        O, X, E, cond = np.stack(outs), d["real_x"].astype(np.float32), d["real_eval_eyes"], d["real_condition"]
        r = {}
        for c, name, ax in ((2, "horizontal", 0), (3, "vertical", 1), (4, "blink", 1)):
            idx = np.where(cond == c)[0]
            r[name] = dict(raw=float(np.median([np.mean([corr(X[i][ch], E[i][ax]) for ch in fr]) for i in idx])),
                           out=float(np.median([np.mean([corr(O[i][ch], E[i][ax]) for ch in fr]) for i in idx]))) if len(idx) else None
        rest = np.where(cond == 1)[0]
        r["rest_change_frontal"] = float(np.median([np.linalg.norm(O[i][fr] - X[i][fr]) / np.linalg.norm(X[i][fr]) for i in rest])) if len(rest) else None
        sem = []
        for t in range(len(d["semi_x"])):
            it = dict(x=d["semi_x"][t].astype(np.float32), f=features(d["semi_y"][t], d["semi_vmd"][t], d["semi_asr"][t], sig),
                      y=d["semi_y"][t], sig=sig, A=d["A"], mask=mask.astype(np.float32))
            sem.append(region_snr(run_full(G, it, dev)[0], d["semi_s"][t].astype(np.float32), mask))
        r["semi"] = {k: float(np.mean([s[k] for s in sem if s[k] is not None])) for k in ("whole", "frontal", "middle", "posterior")}
        r["semi_raw"] = {k: float(np.mean([v for v in [region_snr(d["semi_x"][t].astype(np.float32), d["semi_s"][t].astype(np.float32), mask)[k]
                                                       for t in range(len(d["semi_x"]))] if v is not None])) for k in ("whole", "frontal", "middle", "posterior")}
        res[rec] = r
        saved[rec] = O.astype(np.float16)
    np.savez_compressed(Path(out_dir) / "osf_test_outputs.npz", **saved)
    return res


# ---------------------------------------------------------------------------------------------- train
def train_run(pools, a, out, dev, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G = Generator(w=a.width).to(dev)
    Dq, Ds, Dd = DQuiet().to(dev), DSpec().to(dev), DDom(G.feat_dim).to(dev)
    has_real = len(pools.real_eye) > 0
    use_gan = a.adv > 0 and has_real
    opt_g = torch.optim.AdamW(list(G.parameters()) + list(Dd.parameters()), lr=a.lr, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(list(Dq.parameters()) + list(Ds.parameters()), lr=a.lr, betas=(0.5, 0.9))
    keys = ("x", "s", "f", "y", "sig", "A", "mask")
    rkeys = ("x", "f", "y", "sig", "A", "mask")
    steps_per_epoch = max(1, len(pools.gt) * (pools.gt[0]["x"].shape[-1] // a.crop) // a.batch)
    best, best_ep, bad, hist = -1e9, 0, 0, []
    t0 = time.time()
    for ep in range(a.epochs):
        G.train()
        ramp = float(np.clip((ep - a.ramp_start + 1) / max(a.ramp_len, 1), 0, 1)) if use_gan else 0.0
        acc = {}
        for _ in range(steps_per_epoch):
            gb = batch([crop(pools.gt[i], keys, a.crop, rng) for i in rng.integers(0, len(pools.gt), a.batch)], dev)
            shat, o, g, z = apply(G, gb)
            L, _ = gt_losses(shat, gb)
            loss = (a.w_field * L["field"] + a.w_snr * L["snr"] + a.w_band * L["band"] + a.w_hig * L["higuchi"]
                    + a.w_cov * L["cov"])
            if has_real:
                eyes = [pools.real_eye[i] for i in rng.integers(0, len(pools.real_eye), a.n_real)]
                rL = min(a.crop, eyes[0]["x"].shape[-1])
                eb = batch([crop(e, rkeys, rL, rng) for e in eyes], dev)
                refs = [pools.real_rest[e["rec"]] for e in eyes]
                q1 = batch([crop(r[rng.integers(0, len(r))], rkeys, rL, rng) for r in refs], dev)
                q2 = batch([crop(r[rng.integers(0, len(r))], rkeys, rL, rng) for r in refs], dev)
                es_, eo, _, ez = apply(G, eb)
                qs, qo, _, _ = apply(G, q1)
                silence = (torch.einsum("bct->b", (q1["x"] - qs) ** 2) / torch.einsum("bct->b", q1["x"] ** 2)).mean()
                cand = (eb["y"] - eo) / eb["sig"][..., None]
                ref = q2["y"] / q2["sig"][..., None]
                qcand = (q1["y"] - qo) / q1["sig"][..., None]            # cleaned rest trial: should stay untouched
                fakes = [cand, qcand] if a.judge_rest else [cand]
                adv = (-sum(Dq(c, ref).mean() + Ds(c, ref).mean() for c in fakes) / len(fakes) if use_gan
                       else torch.zeros((), device=dev))
                n_t = min(z.shape[-1], ez.shape[-1])
                dom = F.binary_cross_entropy_with_logits(Dd(torch.cat([z[..., :n_t], ez[..., :n_t]], 0)),
                                                         torch.cat([torch.zeros(len(z)), torch.ones(len(ez))]).to(dev))
                loss = loss + a.w_sil * silence + ramp * a.adv * adv + a.w_dom * dom
                L |= dict(silence=silence, adv=adv, dom=dom)
            opt_g.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt_g.step()
            if use_gan and ramp > 0:
                real = q1["y"] / q1["sig"][..., None]
                fk = [c.detach() for c in fakes]
                for _ in range(a.d_steps):
                    ld = (F.relu(1 - Dq(real, ref)).mean() + F.relu(1 - Ds(real, ref)).mean()
                          + sum(F.relu(1 + Dq(c, ref)).mean() + F.relu(1 + Ds(c, ref)).mean() for c in fk) / len(fk))
                    opt_d.zero_grad(set_to_none=True); ld.backward(); opt_d.step()
                L["d"] = ld
            for k, v in L.items():
                acc[k] = acc.get(k, 0.0) + float(v) / steps_per_epoch
        G.eval()
        _, vs = eval_gt(G, pools.val, dev)
        score = kl_score = float(np.mean([v["whole"] for v in vs.values()]))
        osf_score = None
        if a.val_osf and pools.osf_val:
            osf_score = eval_gt(G, pools.osf_val, dev)[1]["osfv"]["whole"]
            score = 0.5 * (kl_score + osf_score)
        hist.append(dict(epoch=ep, val=vs, kl_score=kl_score, osf_score=osf_score, score=score, ramp=ramp,
                         minutes=round((time.time() - t0) / 60, 1),
                         **{k: round(v, 4) for k, v in acc.items()}))
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save(G.state_dict(), out / "best_G.pt")
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"  ep {ep:3d} val {score:6.2f} best {best:6.2f}@{best_ep} " +
                  " ".join(f"{k} {v:.3f}" for k, v in acc.items()), flush=True)
        (out / "progress.json").write_text(json.dumps(hist[-1]))
        if bad >= a.patience and ep + 1 >= a.min_epochs:
            break
    G.load_state_dict(torch.load(out / "best_G.pt", map_location=dev))
    G.eval()
    per, summ = eval_gt(G, pools.test, dev)
    raw = {}
    for kind in sorted({it["kind"][:4] for it in pools.test}):
        sel = [it for it in pools.test if it["kind"].startswith(kind)]
        raw[kind] = {k: float(np.mean([region_snr(it["x"], it["s"], it["mask"])[k] for it in sel
                                        if region_snr(it["x"], it["s"], it["mask"])[k] is not None]))
                     for k in ("whole", "frontal", "middle", "posterior")}
    osf = eval_osf(G, pools.osf_test, dev, out)
    return dict(best_epoch=best_ep, best_val=best, epochs_run=len(hist), history=hist, klados_test=summ,
                klados_test_raw=raw, klados_test_per=per, osf_test=osf, seconds=round(time.time() - t0),
                n_gt=len(pools.gt), n_real_eye=len(pools.real_eye), gan=use_gan, real_pool=has_real,
                osf_val_sessions=sorted({it["rec"] for it in pools.osf_val}), osf_test_sessions=sorted(pools.osf_test))


def worker(a, queue):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kl, osf, split = load_prep(a.prep)
    halves = osf_halves(osf)
    groups, _ = subject_groups([d["s"].astype(np.float64) for d in kl]) if not a.smoke else ([[0]], None)
    specs = grouped_folds(groups) if not a.smoke else [dict(train=[0], val=[0], test=[0])] * 5
    start, durations = time.time(), []
    for f in queue:
        out = Path(a.out) / f"x1_fold{f}_s{a.seed}{a.tag}"
        if (out / "result.json").is_file():
            print("skip finished", out.name, flush=True); continue
        if durations and time.time() - start + 1.15 * max(durations) > a.budget_hours * 3600:
            print("budget reached before", out.name, flush=True); break
        out.mkdir(parents=True, exist_ok=True)
        held = {r for r, part in split.items() if part == "val"} if a.hold_val else set()
        pools = Pools(kl, osf, specs[f], f % 2, halves, a.smoke, held)
        if not a.osf_gan:
            pools.real_eye, pools.real_rest = [], {}
        t0 = time.time()
        r = train_run(pools, a, out, dev, a.seed + f)
        r |= dict(fold=f, gan_half=f % 2, spec=specs[f], args=vars(a))
        (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
        durations.append(time.time() - t0)
        kt = r["klados_test"]
        med = lambda key: float(np.median([v[key]["out"] for v in r["osf_test"].values() if v.get(key)]))  # noqa: E731
        print(f"DONE {out.name} ep {r['best_epoch']}/{r['epochs_run']} klados {json.dumps({k: round(v['whole'], 2) for k, v in kt.items()})} "
              f"OSF corr H/V/B {med('horizontal'):.3f}/{med('vertical'):.3f}/{med('blink'):.3f} "
              f"rest {np.median([v['rest_change_frontal'] for v in r['osf_test'].values() if v['rest_change_frontal'] is not None]):.3f} "
              f"semi whole {np.mean([v['semi']['whole'] for v in r['osf_test'].values()]):.2f} ({durations[-1] / 60:.1f} min)", flush=True)
    print("worker finished", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--queue", default="0,1,2,3,4")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n_real", type=int, default=16)
    p.add_argument("--crop", type=int, default=1024)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w_field", type=float, default=1.0)
    p.add_argument("--w_snr", type=float, default=0.05)
    p.add_argument("--w_band", type=float, default=0.2)
    p.add_argument("--w_hig", type=float, default=0.2)
    p.add_argument("--w_cov", type=float, default=0.2)
    p.add_argument("--w_sil", type=float, default=1.0)
    p.add_argument("--adv", type=float, default=0.05)
    p.add_argument("--w_dom", type=float, default=0.05)
    p.add_argument("--ramp_start", type=int, default=5, help="epoch at which the GAN starts ramping in")
    p.add_argument("--ramp_len", type=int, default=10)
    p.add_argument("--min_epochs", type=int, default=40, help="early stopping cannot fire before this")
    p.add_argument("--d_steps", type=int, default=2)
    p.add_argument("--judge_rest", type=int, default=1, help="judges also see cleaned rest trials as fakes")
    p.add_argument("--hold_val", type=int, default=1, help="hold the split's OSF val participants out of GAN pool and test")
    p.add_argument("--val_osf", type=int, default=1, help="select on Klados val + held-out OSF SemiSim (0: Klados only)")
    p.add_argument("--osf_gan", type=int, default=1, help="1: GAN adapts on unlabeled OSF half; 0: X1-strict")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--budget_hours", type=float, default=10.5)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--worker", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    queue = [int(q) for q in a.queue.split(",")]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.worker is not None or a.gpus <= 1:
        worker(a, queue if a.worker is None else queue[a.worker::a.gpus])
        return
    procs = []
    for g in range(a.gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), MALLOC_ARENA_MAX="2")
        pr = subprocess.Popen([sys.executable, "-u", "-W", "ignore", __file__, *sys.argv[1:], "--worker", str(g)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs.append(pr)

        def pump(pr=pr, g=g):
            with open(Path(a.out) / f"gpu{g}.log", "a") as fh:
                for line in pr.stdout:
                    print(f"[gpu{g}] {line}", end="", flush=True); fh.write(line); fh.flush()
        threading.Thread(target=pump, daemon=True).start()
    codes = [pr.wait() for pr in procs]
    time.sleep(2)
    print("worker exit codes", codes, flush=True)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
