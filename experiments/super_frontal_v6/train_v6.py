"""Stage 1 -> Stage 2 training of the Super Frontal v6 generator (ADR-005 §8-§12), one run = one fold x arm x seed.

Arms: main (CNN U-Net) | swin | filterbank (centres frozen at training medians: H-VMD) | gateoff (g = 1) |
      ganoff (lambda_adv = 0) | teacheroff | cnnlstm (plain deep denoiser, GT only) | cnnlstm_osf (+ teacher, rest hinge)
Stage 1: Klados + physics, GT losses (mode, region SNR, band power, silence) + pull to SF-Gate.
Stage 2: + OSF training participants: teacher, rest hinge, judges D_eog and D_calm (ramp epochs 5-15, 2 judge steps
         per generator step), EMA of generator weights; >= 40 epochs.
Selection (validation only, EMA weights): physics-val SNR/40 - OSF-val mean RF - 10 max(0, rest change - 0.01).
Test outputs are produced after training and scored by score_v6 (the model is not in the scorer's loop).

  python train_v6.py --cache DIR --stage0 DIR --folds osf_folds_v6.json --fold 0 --arm main --seed 0 --out DIR
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data_v6 as dv
import judges_v6 as J
import score_v6 as sc
from common6 import BACK, FRONT, FRONT5, FS, NS, REGIONS, WIN, overlap_add, window_starts
from model_v6 import CNNLSTMDenoiser, Generator, frontal_pack, remove
from vmd_templates import torch_apply, torch_filters

KEYS = ["x", "mask", "centres", "e", "A", "scale", "g", "asr", "lab", "s", "has_s", "eye", "eye_scale", "beta",
        "beta_ok", "cond", "src", "half"]
ARMS = {
    "main": dict(), "swin": dict(arch="swin"), "filterbank": dict(fixed=True), "gateoff": dict(gate_off=True),
    "ganoff": dict(adv=0.0), "teacheroff": dict(teacher=0.0),
    "cnnlstm": dict(net="cnnlstm", stage2=False), "cnnlstm_osf": dict(net="cnnlstm", adv=0.0),
}
REGION_ROWS = {R: torch.tensor(rows) for R, rows in REGIONS.items()}
BANDS_HZ = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40)]


# ----------------------------------------------------------------------------- losses
def region_snr(out, s, mask):
    """mean over GT windows and regions of min(SNR_R, 40 dB)."""
    vals = []
    for R, rows in REGION_ROWS.items():
        m = mask[:, rows].float()[..., None]
        num = (s[:, rows] ** 2 * m).sum((1, 2))
        den = ((out[:, rows] - s[:, rows]) ** 2 * m).sum((1, 2))
        vals.append(torch.clamp(10 * torch.log10((num + 1e-9) / (den + 1e-9)), max=40.0))
    return torch.stack(vals, 1)                                             # (B,3)


def band_loss(out, s, mask):
    f = torch.fft.rfftfreq(out.shape[-1], 1 / FS).to(out.device)
    Po, Ps = torch.fft.rfft(out).abs() ** 2, torch.fft.rfft(s).abs() ** 2
    tot = 0.0
    for rows in REGION_ROWS.values():
        m = mask[:, rows].float()[..., None]
        for lo, hi in BANDS_HZ:
            sel = ((f >= lo) & (f < hi)).float()
            po = (Po[:, rows] * m * sel).sum((1, 2)) + 1e-6
            ps = (Ps[:, rows] * m * sel).sum((1, 2)) + 1e-6
            tot = tot + (torch.log(po) - torch.log(ps)).abs()
    return tot / len(REGION_ROWS)                                           # (B,)


def rest_change(out, x, mask, calm):
    """per region pooled ||out - x|| / ||x|| over calm samples (B,T) of rest windows."""
    rc = {}
    for R, rows in REGION_ROWS.items():
        m = mask[:, rows].float()[..., None] * calm[:, None, :]
        rc[R] = torch.sqrt(((out[:, rows] - x[:, rows]) ** 2 * m).sum() / ((x[:, rows] ** 2 * m).sum() + 1e-9) + 1e-10)
    return rc


def sel(b, idx):
    return {k: v[idx] for k, v in b.items()}


class Runner:
    def __init__(self, a):
        self.a = a
        cfg = dict(arch="unet", fixed=False, gate_off=False, adv=a.adv, teacher=1.0, net="sf", stage2=True)
        cfg.update(ARMS[a.arm])
        self.cfg = cfg
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(a.seed)
        self.rng = np.random.default_rng(a.seed)
        if cfg["net"] == "cnnlstm":
            self.G = CNNLSTMDenoiser().to(self.dev)
        else:
            self.G = Generator(cfg["arch"]).to(self.dev)
        self.ema = copy.deepcopy(self.G).eval()
        self.optG = torch.optim.AdamW(self.G.parameters(), a.lr, betas=(0.5, 0.9), weight_decay=1e-4)
        self.De = J.DEog().to(self.dev)
        self.Dc = J.DCalm().to(self.dev)
        self.optD = torch.optim.AdamW(list(self.De.parameters()) + list(self.Dc.parameters()), a.lr, betas=(0.5, 0.9))
        self.fixed = None
        if cfg["fixed"]:
            s0 = json.loads((Path(a.stage0) / f"fold{a.fold}" / "stage0.json").read_text())
            self.fixed = torch.tensor(np.array(s0["fixed_centres_hz"]) / FS, dtype=torch.float32, device=self.dev)

    # ------------------------------------------------------------------ forward
    def to_dev(self, b):
        b = {k: v.to(self.dev, non_blocking=True) for k, v in b.items()}
        if self.cfg["gate_off"]:
            b["g"] = torch.ones_like(b["g"])
        return b

    def forward(self, net, b):
        """-> out (B,19,T), r (B,7,S,T) per-stream removal or None, rho_bar, H."""
        if self.cfg["net"] == "cnnlstm":
            return net(b), None, None, None
        c = self.fixed[None].expand(len(b["x"]), -1, -1) if self.fixed is not None else b["centres"]
        bb = dict(b, centres=c)
        st, tp, H = frontal_pack(bb, centres=c)
        rho, w = net(bb, st, tp)
        out, r, rbar = remove(bb, rho, w, tp)
        return out, r, rbar, H

    # ------------------------------------------------------------------ losses
    def gt_losses(self, b, out, r, rbar, H):
        L = {}
        gt = b["has_s"] > 0
        x, s, m = b["x"], b["s"], b["mask"]
        art = (b["src"] != 2) & gt
        if art.any():
            if r is not None:
                a = (x - s)[:, FRONT][art]
                ak = torch_apply(a, H[art])                                        # (n,7,S,T)
                L["mode"] = ((r[art] - ak) ** 2).sum() / ((ak ** 2).sum() + 1e-9)
            else:
                a, rr = (x - s)[art], (x - out)[art]
                L["mode"] = ((rr - a) ** 2 * m[art][..., None]).sum() / ((a ** 2).sum() + 1e-9)
            snr = region_snr(out[art], s[art], m[art])
            L["snr"] = -snr.mean() / 40
            L["band"] = 0.1 * band_loss(out[art], s[art], m[art]).mean()
        cl = b["src"] == 2
        if cl.any():
            L["silence"] = ((out[cl] - s[cl]) ** 2).sum() / ((s[cl] ** 2).sum() + 1e-9)
        if rbar is not None:
            gg = b["g"][:, None, None, None, :]
            L["pull"] = 0.01 * (((rbar - 1) ** 2) * gg).sum() / (gg.sum() * rbar.shape[1] * rbar.shape[2] * 2 + 1e-9)
        return L

    def osf_losses(self, b, out, r, H):
        L = {}
        ev = b["lab"].float() * (b["cond"] > 1).float()[:, None]               # (B,T)
        if self.cfg["teacher"] > 0 and ev.sum() > 0:
            eye = b["eye"][:, None].expand(-1, len(FRONT), -1, -1)              # (B,7,2,T)
            if H is None:                    # cnnlstm: same per-stream teacher, compared after summing the streams
                Hb = torch_filters(b["centres"], WIN)
                rr = (b["x"] - out)[:, FRONT]
            else:
                Hb, rr = H, None
            ek = torch_apply(eye, Hb)                                           # (B,7,S,2,T)
            tgt = torch.einsum("bcsd,bcsdt->bcst", b["beta"], ek)
            ok = b["beta_ok"] * b["mask"][:, FRONT].float()[..., None]          # (B,7,S)
            w = ok[..., None] * ev[:, None, None, :]
            if rr is None:
                L["teacher"] = self.cfg["teacher"] * ((r - tgt) ** 2 * w).sum() / ((tgt ** 2 * w).sum() + 1e-9)
            else:
                tg = (tgt * ok[..., None]).sum(2)
                w1 = ev[:, None, :] * (ok.sum(-1) > 0).float()[..., None]
                L["teacher"] = self.cfg["teacher"] * ((rr - tg) ** 2 * w1).sum() / ((tg ** 2 * w1).sum() + 1e-9)
        rest = (b["cond"] == 1)
        if rest.any():
            calm = (~b["lab"][rest]).float()
            rc = rest_change(out[rest], b["x"][rest], b["mask"][rest], calm)
            L["rest"] = 10 * sum(F.relu(v - 0.01) for v in rc.values()) / len(rc)
        return L

    def crops(self, b, out):
        """event crops (cleaned) + calm crops (raw) with eye targets for D_eog; OSF pieces for D_calm."""
        sc_ = b["scale"][:, None, None]
        z_out = out[:, FRONT5] / sc_
        z_x = b["x"][:, FRONT5] / sc_
        t = b["eye"] / b["eye_scale"][:, None, None]
        judged = (b["src"] == 0) | (b["src"] >= 3)
        has_ev = judged & b["lab"].any(-1) & ((b["cond"] > 1) | (b["src"] >= 3))
        has_calm = judged & (~b["lab"]).any(-1) & ((b["cond"] == 1) | (b["src"] >= 3))
        res = {}
        if has_ev.any():
            c = J.pick(b["lab"][has_ev], self.rng)
            res["s_ev"] = J.crop_at(z_out[has_ev], c)
            res["t_ev"] = J.crop_at(t[has_ev], c)
        if has_calm.any():
            c = J.pick(~b["lab"][has_calm], self.rng)
            res["x_calm"] = J.crop_at(z_x[has_calm], c)
            res["t_calm"] = J.crop_at(t[has_calm], c)
        # D_calm fakes: cleaned OSF eye-trial crops (event-centred) and cleaned half-B rest crops (calm-centred)
        fe = (b["src"] == 0) & (b["cond"] > 1) & b["lab"].any(-1)
        fr = (b["src"] == 0) & (b["cond"] == 1) & (b["half"] == 1)
        fake, pid = [], []
        if fe.any():
            fake.append(J.crop_at(z_out[fe], J.pick(b["lab"][fe], self.rng))); pid.append(b["pidx"][fe])
        if fr.any():
            fake.append(J.crop_at(z_out[fr], J.pick(~b["lab"][fr], self.rng))); pid.append(b["pidx"][fr])
        if fake:
            res["fake"] = torch.cat(fake)
            res["fake_pid"] = torch.cat(pid)
        return res

    def calm_pool_crops(self, pids, n_per=1):
        """real calm crops from half-A rest trials of the given participants (raw, scaled) + references."""
        reals, refs = [], []
        for p in pids.tolist():
            pool = self.calm_pool[p]
            for _ in range(n_per):
                for lst in (reals, refs):
                    wi, c = pool[int(self.rng.integers(len(pool)))]
                    w = self.Wosf[wi]
                    st = int(np.clip(c - J.CROP // 2, 0, WIN - J.CROP))
                    lst.append(w["x"][FRONT5, st:st + J.CROP] / w["scale"])
        f = lambda l: torch.as_tensor(np.stack(l), device=self.dev, dtype=torch.float32)  # noqa: E731
        return f(reals), f(refs)

    # ------------------------------------------------------------------ data
    def load(self):
        a = self.a
        folds = dv.load_folds(a.folds)
        S = dv.fold_sets(folds, a.fold)
        have = {p.stem for p in (Path(a.cache) / "osf").glob("*.npz")}
        S = {k: ([s for s in v if s in have] if k.startswith("osf") else
                 [r for r in v if (Path(a.cache) / "klados" / f"rec_{r:02d}.npz").exists()]) for k, v in S.items()}
        if a.smoke:
            allo, allk = sorted(have), sorted(int(q.stem[4:]) for q in (Path(a.cache) / "klados").glob("rec_*.npz"))
            S = dict(osf_train=allo, osf_val=allo[:1], osf_test=allo[-1:], kl_train=allk, kl_val=allk[:1], kl_test=allk[-1:])
        self.S = S
        U = dict(osf_train=dv.osf_units(a.cache, S["osf_train"]), osf_val=dv.osf_units(a.cache, S["osf_val"]),
                 osf_test=dv.osf_units(a.cache, S["osf_test"], dv.OSF_VARIANTS),
                 kl_train=dv.klados_units(a.cache, S["kl_train"], a.fold),
                 kl_val=dv.klados_units(a.cache, S["kl_val"], a.fold, kinds=("kphys", "ophys")),
                 kl_test=dv.klados_units(a.cache, S["kl_test"], a.fold))
        self.U = U
        ex = dv.stage0_extra(a.stage0, a.fold, [u for k in U for u in U[k]])
        self.ex = ex
        self.Wgt = dv.windows(U["kl_train"], ex)
        self.Wosf = dv.windows(U["osf_train"], ex)
        parts = sorted({u["participant"] for u in U["osf_train"]})
        pid = {p: i for i, p in enumerate(parts)}
        for w in self.Wosf:
            w["pidx"] = np.int64(pid[U["osf_train"][w["unit"]]["participant"]])
        for w in self.Wgt:
            w["pidx"] = np.int64(-1)
        # D_calm real pool: calm crops of half-A rest trials, per participant (disjoint from the fakes: half B)
        self.calm_pool = {i: [] for i in range(len(parts))}
        for wi, w in enumerate(self.Wosf):
            if w["cond"] == 1 and w["half"] == 0:
                calm = np.where(~w["lab"][J.CROP // 2: WIN - J.CROP // 2])[0] + J.CROP // 2
                for c in calm[:: 100]:
                    self.calm_pool[int(w["pidx"])].append((wi, int(c)))
        real_w = {wi for p in self.calm_pool.values() for wi, _ in p}
        fake_w = {wi for wi, w in enumerate(self.Wosf) if w["cond"] > 1 or (w["cond"] == 1 and w["half"] == 1)}
        assert not (real_w & fake_w), "D_calm real and fake crops must come from disjoint trials"
        for p in list(self.calm_pool):
            if not self.calm_pool[p]:                       # no half-A rest trial: borrow none, drop from fakes
                self.calm_pool[p] = [(wi, WIN // 2) for wi in sorted(real_w)[:1]] or [(0, WIN // 2)]
        self.Wval_gt = dv.windows(U["kl_val"], ex)
        self.info = dict(n_gt=len(self.Wgt), n_osf=len(self.Wosf), n_val_gt=len(self.Wval_gt),
                         osf_val=S["osf_val"], osf_test=S["osf_test"], kl_test=S["kl_test"])

    def batch(self, W, n):
        idx = self.rng.integers(len(W), size=n)
        return self.to_dev(dv.collate([W[i] for i in idx], KEYS + ["pidx"]))

    # ------------------------------------------------------------------ steps
    def g_step(self, stage, lam):
        bg = self.batch(self.Wgt, self.a.bs)
        out, r, rbar, H = self.forward(self.G, bg)
        L = self.gt_losses(bg, out, r, rbar, H)
        if stage == 2:
            bo = self.batch(self.Wosf, self.a.bs)
            out_o, r_o, rbar_o, H_o = self.forward(self.G, bo)
            L.update({k + "_osf" if k in L else k: v for k, v in self.osf_losses(bo, out_o, r_o, H_o).items()})
            if rbar_o is not None:
                gg = bo["g"][:, None, None, None, :]
                L["pull_osf"] = 0.01 * (((rbar_o - 1) ** 2) * gg).sum() / (gg.sum() * 70 + 1e-9)
            if lam > 0:
                cg, co = self.crops(bg, out), self.crops(bo, out_o)
                ce = {k: torch.cat([c[k] for c in (cg, co) if k in c]) for k in ("s_ev", "t_ev", "x_calm", "t_calm")
                      if any(k in c for c in (cg, co))}
                if "s_ev" in ce:
                    L["adv_eog"] = lam * J.l_eog(self.De, ce["s_ev"], ce["t_ev"], ce.get("x_calm"), ce.get("t_calm"))
                if "fake" in co:
                    _, ref = self.calm_pool_crops(co["fake_pid"])
                    L["adv_calm"] = lam * (-self.Dc(co["fake"], ref).mean())
                self._last = (ce, co)
        loss = sum(L.values())
        self.optG.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.G.parameters(), 5.0)
        self.optG.step()
        with torch.no_grad():
            for pe, p in zip(self.ema.parameters(), self.G.parameters()):
                pe.mul_(self.a.ema).add_(p.detach(), alpha=1 - self.a.ema)
            for be, b_ in zip(self.ema.buffers(), self.G.buffers()):
                be.copy_(b_)
        return {k: float(v) for k, v in L.items()}

    def d_step(self):
        """2 judge steps on fresh generator outputs (no generator gradient)."""
        logs = {}
        for _ in range(2):
            with torch.no_grad():
                bg, bo = self.batch(self.Wgt, self.a.bs), self.batch(self.Wosf, self.a.bs)
                og, oo = self.forward(self.G, bg)[0], self.forward(self.G, bo)[0]
                cg, co = self.crops(bg, og), self.crops(bo, oo)
            ld = 0.0
            pe = [(c["s_ev"], c["t_ev"]) for c in (cg, co) if "s_ev" in c] + \
                 [(c["x_calm"], c["t_calm"]) for c in (cg, co) if "x_calm" in c]
            if pe:
                le = sum(F.mse_loss(self.De(z), t) for z, t in pe) / len(pe)
                ld = ld + le; logs["D_eog_mse"] = float(le)
            if "fake" in co:
                real, ref1 = self.calm_pool_crops(co["fake_pid"])
                _, ref2 = self.calm_pool_crops(co["fake_pid"])
                lc = F.relu(1 - self.Dc(real, ref1)).mean() + F.relu(1 + self.Dc(co["fake"], ref2)).mean()
                ld = ld + lc + J.r1(self.Dc, real, ref1); logs["D_calm_hinge"] = float(lc)
            if torch.is_tensor(ld):
                self.optD.zero_grad(set_to_none=True); ld.backward(); self.optD.step()
        return logs

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def outputs(self, net, units, bs=32):
        net.eval()
        res = {}
        for u in units:
            W = dv.windows([u], {u["key"]: self.ex[u["key"]]})
            outs = []
            for i in range(0, len(W), bs):
                b = self.to_dev(dv.collate(W[i:i + bs], KEYS))
                outs.append(self.forward(net, b)[0].float().cpu().numpy())
            o = np.concatenate(outs)
            if u["key"].startswith("osf/"):
                res[u["key"]] = o
            else:
                T = u["x"].shape[-1]
                res[u["key"]] = (overlap_add(o, window_starts(T), T) * u["mask"][:, None]).astype(np.float32)
        net.train()
        return res

    @torch.no_grad()
    def validate(self, net):
        net.eval()
        snr = []
        for i in range(0, len(self.Wval_gt), 32):
            b = self.to_dev(dv.collate(self.Wval_gt[i:i + 32], KEYS))
            out = self.forward(net, b)[0]
            rows = [r for r in range(19)]
            m = b["mask"].float()[..., None]
            num, den = (b["s"] ** 2 * m).sum((1, 2)), ((out - b["s"]) ** 2 * m).sum((1, 2))
            snr += (10 * torch.log10(num / (den + 1e-9))).cpu().tolist()
        o = self.outputs(net, self.U["osf_val"])
        rf, rc = [], []
        for u in self.U["osf_val"]:
            m = sc.osf_metrics(u, o[u["key"]], light=True)
            if m.get("RF_mean") is not None:
                rf.append(m["RF_mean"])
            rc.append(m.get("rest_change_F", 0.0))
        net.train()
        s_ = float(np.mean(snr)) if snr else 0.0
        r_, c_ = float(np.mean(rf)) if rf else 1.0, float(np.mean(rc)) if rc else 0.0
        return dict(score=s_ / 40 - r_ - 10 * max(0.0, c_ - 0.01), snr=s_, rf=r_, rest=c_)

    # ------------------------------------------------------------------ main loop
    def run(self):
        a = self.a
        t0 = time.time()
        self.load()
        out = Path(a.out) / f"{a.arm}_fold{a.fold}_s{a.seed}"
        out.mkdir(parents=True, exist_ok=True)
        hist, best, best_state, stage1_state = [], -1e9, None, None
        n2 = a.epochs2 if self.cfg["stage2"] else 0
        total = a.epochs1 + n2
        for ep in range(total):
            stage = 1 if ep < a.epochs1 else 2
            e2 = ep - a.epochs1
            lam = self.cfg["adv"] * float(np.clip((e2 - 5) / 10, 0, 1)) if stage == 2 and self.cfg["net"] == "sf" else 0.0
            logs = []
            for _ in range(a.steps):
                if lam > 0:
                    logs.append(self.d_step())
                logs.append(self.g_step(stage, lam))
            v = self.validate(self.ema)
            rec = dict(epoch=ep, stage=stage, lam=lam, val=v, minutes=round((time.time() - t0) / 60, 1),
                       loss={k: float(np.mean([l[k] for l in logs if k in l])) for k in set().union(*logs)})
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            if ep == a.epochs1 - 1:
                stage1_state = copy.deepcopy(self.ema.state_dict())
            if (stage == 2 or n2 == 0) and v["score"] > best:
                best, best_state = v["score"], copy.deepcopy(self.ema.state_dict())
            (out / "progress.json").write_text(json.dumps(hist))
            if (time.time() - t0) / 3600 > a.budget_hours:   # hard cap; epochs actually run are reported
                print("budget reached", flush=True)
                break
        res = dict(arm=a.arm, fold=a.fold, seed=a.seed, cfg=self.cfg, args=vars(a), info=self.info, best_val=best,
                   best_epoch=int(np.argmax([h["val"]["score"] if (h["stage"] == 2 or n2 == 0) else -1e9 for h in hist])),
                   epochs_run=len(hist), minutes=round((time.time() - t0) / 60, 1))
        rows = {a.arm: best_state}
        if a.arm == "main" and stage1_state is not None and n2:
            rows["stage1"] = stage1_state
        test_units = self.U["osf_test"] + self.U["kl_test"]
        for row, state in rows.items():
            self.ema.load_state_dict(state)
            o = self.outputs(self.ema, test_units)
            scores = sc.score_fold(self.U["osf_test"], self.U["kl_test"], o)
            (out / f"score_{row}.json").write_text(json.dumps(scores))
            res[f"test_{row}"] = sc.summary(scores)
            if a.save_outputs:
                np.savez_compressed(out / f"outputs_{row}.npz", **{k.replace("/", "|"): v.astype(np.float16) for k, v in o.items()})
        torch.save(best_state, out / "G_ema.pt")
        (out / "result.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k.startswith("test_") or k in ("best_val", "minutes")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", default="main", choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs1", type=int, default=15)
    ap.add_argument("--epochs2", type=int, default=45)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--adv", type=float, default=0.05)          # v5.1 pre-registered winner (.05 vs .2)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--budget_hours", type=float, default=3.0)
    ap.add_argument("--save_outputs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    Runner(a).run()


if __name__ == "__main__":
    main()
