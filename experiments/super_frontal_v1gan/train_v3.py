"""Super Frontal GAN v3 training (19 Dec 2026).

Changes from v2 (train_v2.py):
  * EOG estimator: EOGNet (CNN-BiLSTM, frontal EEG -> unit-RMS HEOG/VEOG), trained per fold on training windows with
    the real EOG as target (1 - correlation + 0.5 L1), then frozen. Replaces the ridge regression.
  * Generator: GeneratorV3 = gated VMD modes + EOG path (least-squares fit of the eye reference, rescaled per sample)
    + small residual. Wider U-Net, BiLSTM 96. Weights averaged over training (EMA 0.998) for evaluation.
  * Losses (added / changed): SNR loss (-SNR/10, the Klados metric itself), artifact spectral loss, identity loss x5,
    rest loss x1.5, EOG decorrelation with vertical trials weighted x2, feature matching on all judges.
  * Context: the generator and EOGNet also read the 12 non-frontal channels of the window (only the 7 frontal
    channels are corrected), as the companion 19-channel CNN suggested.
  * Judges: waveform at 200 / 100 / 50 Hz and spectrogram (unpaired) + paired artifact judge (x, x - s).
  * Training: up to 150 epochs x 120 steps, batch 16 Klados / 12 OSF eye / 8 OSF rest, cosine learning rate.
    Two checkpoints are kept: best pre-registered score (headline) and best Klados validation SNR.

  python train_v3.py --prep DIR --out DIR --folds 0,1 --arms gan3 [--smoke]
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models_v1g import n_params
from models_v3 import EOGNet, GeneratorV3, JArt, judges3, unit_rms
from train_v1g import band_loss, l1, stft_loss, train_detector, waves
from train_v2 import Data, augment, batch, hfd_loss, kl_snr, modes_of, osf_val, refs, run_model, test_arm
from train_v1g import detect

ARMS = {
    "gan3": dict(model="gen3", cfg="3_500", adv=0.05, ref=True, eog_path=True),
    "gan3_noeogpath": dict(model="gen3", cfg="3_500", adv=0.05, ref=True, eog_path=False),
    "gan3_k3a2000": dict(model="gen3", cfg="3_2000", adv=0.05, ref=True, eog_path=True),
}
W = dict(sup=1.0, snr=1.0, art=0.5, band=0.5, idt=5.0, hfd=2.0, rest=1.5, keep=0.5, eog=1.0, fm=1.0)


# --------------------------------------------------------------------------------------------- EOG estimator
def train_eognet(data, args, rng, log):
    dev = data.dev
    net = EOGNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    K, O = data.k["train"], data.o["train"]

    def loss_fn(p, e):
        p, e = unit_rms(p), unit_rms(e)
        return (1 - (p * e).mean(-1)).mean() + 0.5 * (p - e).abs().mean()

    def quality(D):
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(D["x"][i:i + 64], D["mask"][i:i + 64], D["xb"][i:i + 64], D["mask_b"][i:i + 64]) for i in range(0, len(D["x"]), 64)])
        net.train()
        return [float((unit_rms(p)[:, c] * unit_rms(D["e"])[:, c]).mean(-1).mean()) for c in (0, 1)]

    best, state, t0 = -1, None, time.time()
    for ep in range(args.eog_epochs):
        for _ in range(args.eog_steps):
            kb = augment(batch(K, 24, rng, args.cfg0), rng, True)
            ob = augment(batch(O, 24, rng, args.cfg0), rng, False)
            e_k = data.k["train"]["e"][kb["_i"]]; e_o = data.o["train"]["e"][ob["_i"]]
            loss = loss_fn(net(kb["x"], kb["mask"], kb["xb"], kb["mask_b"]), e_k) + loss_fn(net(ob["x"], ob["mask"], ob["xb"], ob["mask_b"]), e_o)
            opt.zero_grad(); loss.backward(); opt.step()
        qo, qk = quality(data.o["val"]), quality(data.k["val"])
        score = np.mean(qo) + np.mean(qk)
        log(f"eognet ep {ep} loss {loss.item():.3f} OSF-val H/V {qo[0]:.3f}/{qo[1]:.3f} Klados-val H/V {qk[0]:.3f}/{qk[1]:.3f}")
        if score > best:
            best, state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(state); net.eval()
    q = dict(osf_val=quality(data.o["val"]), klados_val=quality(data.k["val"]), osf_test=quality(data.o["test"]),
             klados_test=quality(data.k["test"]), params=n_params(net), seconds=round(time.time() - t0, 1))
    log(f"eognet {json.dumps(q)}")
    return net, q


@torch.no_grad()
def install_estimates(data, net):
    """Replace the ridge estimates in every set with EOGNet's (full montage and without Fp1/Fp2)."""
    for D in list(data.k.values()) + list(data.o.values()):
        nofp = D["mask"].clone(); nofp[:, :2] = False
        for key, x, xb in (("est", D["x"], D["xb"]), ("sest", D.get("s"), D.get("sb"))):
            if x is None:
                continue
            mb = D["mask_b"]
            full = torch.cat([unit_rms(net(x[i:i + 64], D["mask"][i:i + 64], xb[i:i + 64], mb[i:i + 64])) for i in range(0, len(x), 64)])
            nf = torch.cat([unit_rms(net(x[i:i + 64], nofp[i:i + 64], xb[i:i + 64], mb[i:i + 64])) for i in range(0, len(x), 64)])
            D[f"{key}_full"], D[f"{key}_nofp"] = full, nf


# ---------------------------------------------------------------------------------------------------- losses
def snr_loss(y, s, mask):
    """-SNR/10 per channel (masked mean): log10(sum err^2 / sum s^2)."""
    m = mask.float()
    sig = s.pow(2).sum(-1)
    v = torch.log10(((y - s).pow(2).sum(-1) + 1e-4 * sig + 1e-8) / (sig + 1e-8))
    return (v * m).sum() / m.sum().clamp_min(1)


def rf_loss_w(out, x, e, cond, mask):
    d = (cond != 2).long()
    ee = e[torch.arange(len(e)), d]; ee = ee - ee.mean(-1, keepdim=True)
    cov = lambda a: ((a - a.mean(-1, keepdim=True)) * ee[:, None]).mean(-1).abs() * mask.float()  # noqa: E731
    r = cov(out).sum(1) / cov(x).sum(1).clamp_min(1e-6)
    w = 1.0 + (cond == 3).float()                                                 # vertical trials x2
    return (r * w).sum() / w.sum()


def fm(fr, ff):
    return sum((a.detach().mean(0) - b.mean(0)).abs().mean() for a, b in zip(fr, ff)) / len(fr)


def fm_paired(fr, ff):
    return sum((a.detach() - b).abs().mean() for a, b in zip(fr, ff)) / len(fr)


# --------------------------------------------------------------------------------------------------- training
def train_arm(name, data, args, rng, log):
    spec = {**ARMS[name], "name": name}; cfg = spec["cfg"]; dev = data.dev
    S = data.k["train"][f"vmd_{cfg}"].shape[2]
    G = GeneratorV3(S, eog_path=spec["eog_path"]).to(dev)
    if args.resume:  # continue from a previous run's latest (best-SNR) EMA weights
        G.load_state_dict(torch.load(Path(args.resume) / f"{name}_snrbest.pt", map_location=dev))
        log(f"{name} resumed from {args.resume}")
    E = copy.deepcopy(G).eval()
    Gp = G  # forward wrapper: splits each batch over all visible GPUs when --multi_gpu
    if args.multi_gpu and torch.cuda.device_count() > 1:
        Gp = torch.nn.DataParallel(G); log(f"{name} DataParallel on {torch.cuda.device_count()} GPUs")
    for p in E.parameters():
        p.requires_grad_(False)
    optG = torch.optim.Adam(G.parameters(), args.lr, betas=(0.5, 0.9))
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.LambdaLR(optG, lambda i: 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(i, total) / total)))
    J = judges3().to(dev); JA = JArt().to(dev)
    optD = torch.optim.Adam(list(J.parameters()) + list(JA.parameters()), 2e-4, betas=(0.5, 0.9))
    K, O = data.k["train"], data.o["train"]
    ocond = O["cond"].cpu().numpy()
    rest_i, eye_i = np.where(ocond == 1)[0], np.where(ocond > 1)[0]
    best = dict(score=(-1e9, None, -1), snr=(-1e9, None, -1))
    bad, hist, t0 = 0, [], time.time()
    start = 0
    sp = Path(getattr(args, "ckpt_dir", None) or ".") / f"{name}_state.pt"
    if args.auto_resume and sp.exists():  # pick up a broken session (Colab) exactly where it stopped
        st = torch.load(sp, map_location=dev, weights_only=False)
        for m, k in ((G, "G"), (E, "E"), (J, "J"), (JA, "JA"), (optG, "optG"), (optD, "optD"), (sched, "sched")):
            m.load_state_dict(st[k])
        best, bad, hist, start = st["best"], st["bad"], st["hist"], st["ep"] + 1
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"])
        log(f"{name} auto-resumed full state at epoch {start}")
    ep = start - 1
    def fwd(*a, **k):
        nonlocal Gp
        try:
            return Gp(*a, **k)
        except Exception as ex:  # any multi-GPU problem: fall back to one GPU, keep training
            if Gp is G:
                raise
            log(f"DataParallel failed ({type(ex).__name__}: {ex}); single GPU from now on"); Gp = G
            return G(*a, **k)
    for ep in range(start, args.epochs):
        G.train()
        ramp = float(np.clip((ep - 2) / 10, 0, 1))
        agg = {}
        for _ in range(args.steps):
            kb = augment(batch(K, args.bk, rng, cfg), rng, True)
            ob_e = augment(batch(O, args.be, rng, cfg, eye_i), rng, False)
            ob_r = augment(batch(O, args.br, rng, cfg, rest_i), rng, False)
            yk, _ = fwd(kb["x"], kb["vmd"], kb["mask"], *refs(K, kb, spec, rng), xb=kb["xb"], mb=kb["mask_b"])
            ye, _ = fwd(ob_e["x"], ob_e["vmd"], ob_e["mask"], *refs(O, ob_e, spec, rng), xb=ob_e["xb"], mb=ob_e["mask_b"])
            yr, _ = fwd(ob_r["x"], ob_r["vmd"], ob_r["mask"], *refs(O, ob_r, spec, rng), xb=ob_r["xb"], mb=ob_r["mask_b"])
            ys, _ = fwd(kb["s"], kb["svmd"], kb["mask"], *refs(K, kb, spec, rng, clean=True), xb=kb["sb"], mb=kb["mask_b"])
            mk = kb["mask"]
            L = dict(sup=W["sup"] * (l1(yk, kb["s"], mk) + stft_loss(yk, kb["s"], mk)),
                     snr=W["snr"] * snr_loss(yk, kb["s"], mk),
                     art=W["art"] * stft_loss(kb["x"] - yk, kb["x"] - kb["s"], mk),
                     band=W["band"] * band_loss(yk, kb["s"], mk),
                     idt=W["idt"] * l1(ys, kb["s"], mk),
                     hfd=W["hfd"] * (hfd_loss(yk, kb["s"], mk) + hfd_loss(yr, ob_r["x"], ob_r["mask"])),
                     rest=W["rest"] * (2.0 * l1(yr, ob_r["x"], ob_r["mask"]) + 0.5 * band_loss(yr, ob_r["x"], ob_r["mask"])),
                     keep=W["keep"] * band_loss(ye, ob_e["x"], ob_e["mask"], ("alpha", "beta", "gamma")),
                     eog=W["eog"] * rf_loss_w(ye, ob_e["x"], O["e"][ob_e["_i"]], ob_e["cond"], ob_e["mask"]))
            real = torch.cat([waves(kb["s"], mk, 64, rng), waves(ob_r["x"], ob_r["mask"], 64, rng)])
            sel = mk
            xs_, a_real = kb["x"][sel][:, None], (kb["x"] - kb["s"])[sel][:, None]
            if ramp > 0:
                fakes = torch.cat([waves(yk, mk, 48, rng), waves(ye, ob_e["mask"], 48, rng), waves(yr, ob_r["mask"], 32, rng)])
                adv, fml = 0, 0
                for j in J:
                    o, ff = j(fakes); _, fr = j(real)
                    adv = adv - o.mean(); fml = fml + fm(fr, ff)
                oa, fa = JA(xs_, (kb["x"] - yk)[sel][:, None]); _, fra = JA(xs_, a_real)
                adv = adv - oa.mean(); fml = fml + fm_paired(fra, fa)
                L["adv"] = spec["adv"] * ramp * adv / (len(J) + 1)
                L["fm"] = W["fm"] * ramp * fml / (len(J) + 1)
            loss = sum(L.values())
            optG.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); optG.step(); sched.step()
            with torch.no_grad():
                for pe, pg in zip(E.parameters(), G.parameters()):
                    pe.mul_(args.ema).add_(pg.detach(), alpha=1 - args.ema)
                for be, bg in zip(E.buffers(), G.buffers()):
                    be.copy_(bg)
            fk = torch.cat([waves(yk, mk, 48, rng), waves(ye, ob_e["mask"], 48, rng), waves(yr, ob_r["mask"], 32, rng)]).detach()
            ld = sum(F.relu(1 - j(real)[0]).mean() + F.relu(1 + j(fk)[0]).mean() for j in J)
            ld = ld + F.relu(1 - JA(xs_, a_real)[0]).mean() + F.relu(1 + JA(xs_, (kb["x"] - yk).detach()[sel][:, None])[0]).mean()
            optD.zero_grad(); ld.backward(); optD.step()
            agg["d_hinge"] = agg.get("d_hinge", 0) + ld.item() / args.steps
            for k, v in L.items():
                agg[k] = agg.get(k, 0) + v.item() / args.steps
        sc_m = []
        for mode in modes_of(spec):
            ykv, _ = run_model(E, data.k["val"], spec, mode); yov, _ = run_model(E, data.o["val"], spec, mode)
            snr = kl_snr(ykv, data.k["val"]); rf, rest = osf_val(yov, data.o["val"])
            sc_m.append((mode, snr, rf, rest, snr / 10 + (1 - rf) - 2 * rest))
        score = float(np.mean([s[-1] for s in sc_m]))
        msnr = float(np.mean([s[1] for s in sc_m if args.snr_mode in ("mean", s[0])]))
        h = dict(ep=ep, score=score, **{f"{m}_{k}": v for m, *vals in sc_m for k, v in zip(("snr", "rf", "rest"), vals[:3])},
                 lr=sched.get_last_lr()[0], **{k: round(v, 4) for k, v in agg.items()})
        hist.append(h)
        log(f"{name} ep {ep} " + " ".join(f"{k} {v:.3f}" for k, v in h.items() if k != "ep"))
        if score > best["score"][0]:
            best["score"] = (score, copy.deepcopy(E.state_dict()), ep); bad = 0
        else:
            bad += 1
        if msnr > best["snr"][0]:
            best["snr"] = (msnr, copy.deepcopy(E.state_dict()), ep)
        cd = getattr(args, "ckpt_dir", None)
        if cd is not None and (ep + 1) % 10 == 0:  # crash insurance: latest EMA + best-SNR weights every 10 epochs
            torch.save(E.state_dict(), Path(cd) / f"{name}_last.pt")
            if best["snr"][1] is not None:
                torch.save(best["snr"][1], Path(cd) / f"{name}_snrbest.pt")
            st = dict(ep=ep, G=G.state_dict(), E=E.state_dict(), J=J.state_dict(), JA=JA.state_dict(), optG=optG.state_dict(),
                      optD=optD.state_dict(), sched=sched.state_dict(), best=best, bad=bad, hist=hist,
                      rng=rng.bit_generator.state, torch_rng=torch.get_rng_state())
            torch.save(st, str(sp) + ".tmp"); os.replace(str(sp) + ".tmp", sp)  # atomic: a disconnect mid-save keeps the old file
            log(f"{name} checkpoint saved at epoch {ep}")
        if (bad >= args.patience and ep + 1 >= args.min_epochs) or time.time() - t0 > args.budget_min * 60:
            break
    best["last"] = (None, copy.deepcopy(E.state_dict()), ep)
    out = {}
    for tag, (_, state, ep_) in best.items():
        M = GeneratorV3(S, eog_path=spec["eog_path"]).to(dev); M.load_state_dict(state); M.eval()
        out[tag] = (M, ep_)
    return out, dict(arm=name, **spec, params=n_params(G), epochs_run=len(hist), best_epoch=best["score"][2],
                     best_epoch_snr=best["snr"][2], seconds=round(time.time() - t0, 1), history=hist, weights=W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="0"); ap.add_argument("--arms", default="gan3")
    ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--min_epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=30); ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--bk", type=int, default=16); ap.add_argument("--be", type=int, default=12); ap.add_argument("--br", type=int, default=8)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--det_epochs", type=int, default=12); ap.add_argument("--eog_epochs", type=int, default=30)
    ap.add_argument("--eog_steps", type=int, default=100)
    ap.add_argument("--budget_min", type=float, default=270); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", default="", help="run dir with gan3_snrbest.pt, eognet.pt, detector.pt to continue from")
    ap.add_argument("--lr", type=float, default=1e-3, help="peak generator learning rate (cosine)")
    ap.add_argument("--auto_resume", action="store_true", help="continue from <out>/<arm>_state.pt if present")
    ap.add_argument("--multi_gpu", action="store_true", help="split generator batches over all GPUs")
    ap.add_argument("--snr_mode", default="mean", help="SNR checkpoint picks on: mean | real | est | none")
    a = ap.parse_args()
    arms = a.arms.split(",")
    a.cfgs = sorted({ARMS[n]["cfg"] for n in arms}); a.cfg0 = a.cfgs[0]
    if a.smoke:
        a.epochs, a.min_epochs, a.steps, a.det_epochs, a.eog_epochs, a.eog_steps = 2, 1, 3, 1, 2, 3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold in map(int, a.folds.split(",")):
        sd = a.seed + (fold if fold >= 0 else 100); torch.manual_seed(sd); rng = np.random.default_rng(sd)
        out = Path(a.out) / (f"fold{fold}" if fold >= 0 else "final"); out.mkdir(parents=True, exist_ok=True)
        logf = open(out / "train.log", "a")

        def log(msg):
            print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

        try:
            data = Data(a.prep, fold, dev, a.cfgs)
            log(f"fold {fold} data {json.dumps(data.meta)} device {dev}")
            if a.resume:  # reuse the frozen EOGNet and Detector of the run we continue
                R = Path(a.resume)
                net = EOGNet().to(dev); net.load_state_dict(torch.load(R / "eognet.pt", map_location=dev)); net.eval()
                eq = json.loads((R / "eognet.json").read_text())
            else:
                net, eq = train_eognet(data, a, rng, log)
            install_estimates(data, net)
            (out / "eognet.json").write_text(json.dumps(eq)); torch.save(net.state_dict(), out / "eognet.pt")
            if a.resume:
                from models_v1g import Detector
                det = Detector().to(dev); det.load_state_dict(torch.load(R / "detector.pt", map_location=dev)); det.eval()
                det_res = json.loads((R / "detector.json").read_text()); theta = det_res["theta"]
            else:
                det, theta, det_res, _ = train_detector(data, a, rng, log)
            det_res["fire_klados_phys"] = float((detect(det, data.k["test_phys"]) >= theta).mean())
            (out / "detector.json").write_text(json.dumps(det_res, indent=1)); torch.save(det.state_dict(), out / "detector.pt")
            for name in arms:
                a.ckpt_dir = out
                models, res = train_arm(name, data, a, rng, log)
                spec = {**ARMS[name], "name": name}
                for tag, (M, ep_) in models.items():
                    key = {"score": "modes", "snr": "modes_snrbest", "last": "modes_last"}[tag]
                    res[key] = test_arm(M, spec, data, det, theta, fold)
                    torch.save(M.state_dict(), out / f"{name}{dict(score='', snr='_snrbest', last='_last')[tag]}.pt")
                res["main_mode"] = "none"; res["test"] = res["modes"]["none"]
                res["detector_theta"] = theta; res["est_quality"] = eq
                (out / f"{name}.json").write_text(json.dumps(res))
                for key in ("modes", "modes_snrbest", "modes_last"):
                    for mode in modes_of(spec):
                        t = res[key][mode]; o = t["osf_always"]
                        log(f"TEST {name} {key} [{mode}] klados {t['klados_always']['snr']:.2f} dB (gated "
                            f"{t['klados_gated']['snr']:.2f}, phys {t['kphys_always']['snr']:.2f}) | OSF H/V/B "
                            f"{o.get('corr_H', np.nan):.3f}/{o.get('corr_V', np.nan):.3f}/{o.get('corr_B', np.nan):.3f} "
                            f"rest {o.get('rest_change', np.nan):.3f} rest|r| {o.get('rest_corr_max', np.nan):.3f} "
                            f"(raw {o.get('rest_raw_max', np.nan):.3f}) | clean-input {t['clean_input_always']['mean']:.3f}")
        except RuntimeError as err:
            log(f"FOLD FAILED {fold}: {err!r}")


if __name__ == "__main__":
    main()
