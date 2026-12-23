"""Super Frontal v4 corrector training (GPU). EEG-only at inference; EOG only as a training teacher.

Model: the v3 mode-gated generator (SFStudent) with the teacher-hint inputs permanently zero, plus a
REGIONAL output constraint (ADR-001): frontal channels may remove from every VMD stream and use the
free-form delta; non-frontal channels may remove only from mode 1 (the propagated eye signal).
`regional=False` at inference gives the same weights applied whole-head (claim R1).

Supervision per step
  GT batch    Klados fold-train (grouped folds, lateralised re-mix) + OSF-SemiSim train participants:
              L1 + STFT + band + EOG decorrelation vs the clean signal's level + gate BCE
  real batch  OSF real, train participants: per-stream distillation of the EOG MODE TEACHER
              (eog_teacher_stage: per-participant, per-mode, rest-relative, event-gated), rest-referenced
              decorrelation, mean-teacher consistency under electrode dropout
  identity    clean EEG in -> unchanged out
Arms: full | no_teacher (no real-data EOG terms) | no_gan | filterbank (matched filterbank front end).

Engineering (fixes the v3 crash at step 4000): one process per GPU (no DataParallel threads),
MALLOC_ARENA_MAX=2, Klados caches memory-mapped, mixed precision, discriminator every 2nd step,
best generator + progress saved at every validation, RSS logged.

  python student4_stage.py --cache D --osf D --eog_teacher D --out D [--gpus 2] [--queue fold:arm:seed,...]
"""

import argparse
import copy
import gc
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common4  # noqa: F401
from common4 import FRONTAL19, NONFRONTAL19
from metrics import clean_input_change, neural_loss_report, snr_db, rrmse_t, rrmse_f, cc
from student_data import _cen, filterbank, rest_corr_level
from student_model import DPair, SFStudent, band_loss, corr, hinge_d, stft_loss
from student_stage import cat, gate_target, masked_l1, to_t
from teacher_klados_stage import full_metrics
from teacher_osf_stage import real_score

ARMS = {
    "full": dict(frontend="vmd", teacher=True, adv=True),
    "no_teacher": dict(frontend="vmd", teacher=False, adv=True),
    "no_gan": dict(frontend="vmd", teacher=True, adv=False),
    "filterbank": dict(frontend="filterbank", teacher=True, adv=True),
}
ORDER = ("full", "no_teacher", "no_gan", "filterbank")
SC = slice(512, 1536)


def default_queue():
    return [(f, arm, 0) for arm in ORDER for f in range(5)]


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ---------------------------------------------------------------- model
class SF4(SFStudent):
    def __init__(self, width=32, n_streams=5):
        super().__init__(width=width)
        R = torch.ones(19, n_streams)
        R[NONFRONTAL19, 1:] = 0
        D = torch.ones(19, 1)
        D[NONFRONTAL19] = 0
        self.register_buffer("region", R)
        self.register_buffer("dfront", D)
        self.regional = True

    def forward(self, streams, mask):
        B, C, M, T = streams.shape
        o = super().forward(streams, streams.new_zeros(B, C, 2, T), streams.new_zeros(B, C, T), mask, self._cen)
        if not self.regional:
            return o
        m = mask[:, :, None]
        ps = (1 - o["masks"]) * streams * self.region[None, :, :, None]
        delta = o["delta"] * self.dfront[None, :, :, None]
        artifact = (ps + delta).sum(2) * m
        removal = o["gate"][:, None] * artifact
        return dict(o, clean=streams.sum(2) - removal, removal=removal, artifact=artifact, delta=delta,
                    per_stream=o["gate"][:, None, None] * ps * m[..., None])

    def run(self, streams, mask, centres):
        self._cen = centres
        return self.forward(streams, mask)


def G_run(G, s, m, cen):
    with torch.autocast("cuda", dtype=torch.float16, enabled=s.is_cuda):
        o = G.run(s, m, cen)
    return {k: v.float() for k, v in o.items()}


# ---------------------------------------------------------------- data
def mmap_npz(npz, tmp):
    """Unpack an .npz once into .npy files and memory-map them (shared page cache, no RAM growth)."""
    d = Path(tmp) / Path(npz).stem
    d.mkdir(parents=True, exist_ok=True)
    z = np.load(npz)
    out = {}
    for k in z.files:
        f = d / f"{k}.npy"
        if not f.exists():
            np.save(d / f"{k}.tmp.npy", z[k]); (d / f"{k}.tmp.npy").rename(f)
        out[k] = np.load(f, mmap_mode="r")
    return out


def zeros_like_hint(n, T):
    return np.broadcast_to(np.zeros((), np.float16), (n, 19, 5, T))


class Data4:
    def __init__(self, fold, cache, osf, eog_teacher, tmp, frontend="vmd", max_osf=None):
        self.fold, self.frontend, self.meta, self.src = fold, frontend, {}, {}
        z = mmap_npz(Path(cache) / f"fold{fold}.npz", tmp)
        self.centre_median = np.asarray(z["centre_median"], float)
        for sp in ("train", "val", "test"):
            n = len(z[f"{sp}_keys"])
            self.src[f"kl_{sp}"] = dict(streams=z[f"{sp}_vmd"], mask=np.ones((n, 19), bool),
                                        centres=_cen(np.asarray(z[f"{sp}_centres"])), x=z[f"{sp}_dirty"],
                                        y=z[f"{sp}_clean"], eog=z[f"{sp}_eog"], keys=np.asarray(z[f"{sp}_keys"]))
        nid = len(z["train_clean_vmd"])
        tr = self.src["kl_train"]
        self.src["kl_id"] = dict(streams=z["train_clean_vmd"], mask=np.ones((nid, 19), bool), centres=tr["centres"][:nid],
                                 x=tr["y"][:nid], y=tr["y"][:nid], eog=tr["eog"][:nid])
        self.src["kl_test"]["clean_streams"] = z["test_clean_vmd"]
        if osf:
            self._osf(osf, eog_teacher, max_osf)
        if frontend == "filterbank":
            for s in self.src.values():
                s["streams"], s["centres"], edges = filterbank(np.asarray(s["x"], np.float64), self.centre_median)
                if "clean_streams" in s:
                    s["clean_streams"], _, _ = filterbank(np.asarray(s["y"], np.float64), self.centre_median)
                self.meta["filterbank_edges_hz"] = edges

    def _osf(self, osf, eog_teacher, max_osf):
        split = json.loads((Path(osf) / "split.json").read_text())["sessions"]
        acc = {}
        for path in sorted(Path(osf).glob("osf_*.npz"))[:max_osf]:
            rec = path.stem[4:]
            part = split.get(rec)
            if part is None:
                continue
            z = np.load(path)
            mask = z["mask"].astype(bool)
            ns, nr = len(z["semi_dirty"]), len(z["real_x"])
            sess = np.array([rec] * ns)
            acc.setdefault(f"osf_semi_{part}", []).append(dict(
                streams=z["semi_vmd"], mask=np.repeat(mask[None], ns, 0), centres=_cen(z["semi_centres"]),
                x=z["semi_dirty"], y=z["semi_clean"], eog=z["semi_eyes"], session=sess))
            acc.setdefault(f"osf_semiid_{part}", []).append(dict(
                streams=z["semi_clean_vmd"], mask=np.repeat(mask[None], ns, 0), centres=_cen(z["semi_centres"]),
                x=z["semi_clean"], y=z["semi_clean"], eog=z["semi_eyes"], session=sess))
            real = dict(streams=z["real_vmd"], mask=np.repeat(mask[None], nr, 0), centres=_cen(z["real_centres"]),
                        x=z["real_x"], y=None, eog=z["real_eyes"], eval_eog=z["real_eval_eyes"],
                        rho=np.repeat(rest_corr_level(z["real_x"], z["real_eyes"], z["real_condition"], mask)[None], nr, 0),
                        condition=z["real_condition"], block=z["real_block"], session=np.array([rec] * nr))
            tf = Path(eog_teacher) / f"teacher_{rec}.npz" if eog_teacher else None
            if tf is not None and tf.is_file():
                real["teach"] = np.load(tf)["eye"]
            elif part == "train":
                raise FileNotFoundError(f"EOG teacher missing for train session {rec}")
            acc.setdefault(f"osf_real_{part}", []).append(real)
        for name, parts in acc.items():
            keys = [k for k in parts[0] if all(k in p for p in parts)]
            self.src[name] = {k: (None if parts[0][k] is None else np.concatenate([p[k] for p in parts])) for k in keys}

    def size(self, name):
        return 0 if name not in self.src else len(self.src[name]["x"])


def take(src, idx, L, rng, edrop=0.0, keep_full=False, teach=False):
    T = src["x"].shape[-1]
    st = int(rng.integers(0, T - L + 1)) if T > L else 0
    sl = slice(st, st + L)
    s = np.asarray(src["streams"][idx][..., sl], np.float32)
    x = np.asarray(src["x"][idx][..., sl], np.float32)
    m = src["mask"][idx].copy()
    y = None if src.get("y") is None else np.asarray(src["y"][idx][..., sl], np.float32)
    tt = np.asarray(src["teach"][idx][..., sl], np.float32) if teach else None
    full = dict(s=s.copy(), m=m.copy(), x=x.copy()) if keep_full else None
    if edrop:
        for i in np.where(rng.random(len(idx)) < edrop)[0]:
            av = np.where(m[i])[0]
            n = int(rng.integers(1, 4))
            if len(av) > n + 4:
                m[i, rng.choice(av, n, replace=False)] = False

    def norm(d):
        mm = d["m"][:, :, None]
        d["s"] *= mm[..., None]; d["x"] *= mm
        sc = np.sqrt((d["x"] ** 2).sum((1, 2)) / (mm.sum((1, 2)) * L) + 1e-12)[:, None, None] + 1e-8
        d["s"] /= sc[..., None]; d["x"] /= sc
        return sc

    d = dict(s=s, m=m, x=x)
    sc = norm(d)
    out = dict(d, cen=np.asarray(src["centres"][idx], np.float32), e=np.asarray(src["eog"][idx][..., sl], np.float32),
               y=None if y is None else y * d["m"][:, :, None] / sc,
               t=None if tt is None else tt * d["m"][:, :, None, None] / sc[..., None],
               rho=src["rho"][idx] if "rho" in src else None)
    if keep_full:
        fsc = norm(full)
        out["full"] = dict(full, cen=out["cen"], scale_ratio=fsc / sc)
    return out


# ---------------------------------------------------------------- inference and scoring
@torch.no_grad()
def infer(G, streams, mask, centres, x, dev, regional=True, batch=32):
    net = G
    net.regional = regional
    out = []
    for i in range(0, len(x), batch):
        m = mask[i:i + batch]
        xx = np.asarray(x[i:i + batch], np.float32) * m[:, :, None]
        sc = np.sqrt((xx ** 2).sum((1, 2)) / (m.sum(1) * xx.shape[-1]) + 1e-12)[:, None, None] + 1e-8
        s = np.asarray(streams[i:i + batch], np.float32) * m[:, :, None, None] / sc[..., None]
        o = G_run(net, to_t(s, dev), to_t(m, dev), to_t(centres[i:i + batch], dev))
        out.append(xx - o["removal"].cpu().numpy() * sc)
    net.regional = True
    return np.concatenate(out)


def val_score(G, data, dev):
    G.eval()
    v = data.src["kl_val"]
    o = infer(G, v["streams"], v["mask"], v["centres"], v["x"], dev)
    sc = {"klados_val_snr": snr_db(o[..., SC], np.asarray(v["y"])[..., SC])}
    if data.size("osf_semi_val"):
        s = data.src["osf_semi_val"]
        o = infer(G, s["streams"], s["mask"], s["centres"], s["x"], dev)
        rows = np.where(s["mask"].all(0))[0]
        sc["osf_semi_val_snr"] = snr_db(o[:, rows], s["y"][:, rows])
    G.train()
    sc["select"] = float(np.mean(list(sc.values())))
    return sc


def test_report(G, data, dev, out_dir):
    G.eval()
    rep = {}
    te = data.src["kl_test"]
    Y, E = np.asarray(te["y"], float), np.asarray(te["eog"], float)
    for tag, regional in (("regional", True), ("whole_head", False)):
        O = infer(G, te["streams"], te["mask"], te["centres"], te["x"], dev, regional)
        CI = infer(G, te["clean_streams"], te["mask"], te["centres"], te["y"], dev, regional)
        kl = full_metrics(O, Y, E, CI, Y)
        recs = sorted(set(int(r) for r in te["keys"][:, 0]))
        kl["per_record_snr_whole"] = {r: snr_db(O[te["keys"][:, 0] == r][..., SC], Y[te["keys"][:, 0] == r][..., SC]) for r in recs}
        rep[f"klados_test_{tag}"] = kl
        if regional:
            np.savez_compressed(out_dir / "test_outputs.npz", klados=O[..., SC].astype(np.float16), keys=te["keys"])
    if data.size("osf_semi_test"):
        s, sid = data.src["osf_semi_test"], data.src["osf_semiid_test"]
        rows = list(np.where(s["mask"].all(0))[0])
        fr, nf = [c for c in FRONTAL19 if c in rows], [c for c in NONFRONTAL19 if c in rows]
        Ys = s["y"].astype(float)
        for tag, regional in (("regional", True), ("whole_head", False)):
            O = infer(G, s["streams"], s["mask"], s["centres"], s["x"], dev, regional)
            CI = infer(G, sid["streams"], sid["mask"], sid["centres"], sid["x"], dev, regional)
            rep[f"osf_semi_test_{tag}"] = dict(
                snr_whole=snr_db(O[:, rows], Ys[:, rows]), snr_frontal=snr_db(O[:, fr], Ys[:, fr]),
                snr_nonfrontal=snr_db(O[:, nf], Ys[:, nf]), rrmse_t=rrmse_t(O[:, rows], Ys[:, rows]),
                rrmse_f=rrmse_f(O[:, rows], Ys[:, rows]), cc=cc(O[:, rows], Ys[:, rows]),
                neural_loss=neural_loss_report(O[:, rows], Ys[:, rows], s["eog"].astype(float)),
                clean_input_change=clean_input_change(CI[:, rows], sid["y"][:, rows].astype(float)))
    if data.size("osf_real_test"):
        r = data.src["osf_real_test"]
        O = infer(G, r["streams"], r["mask"], r["centres"], r["x"], dev)
        np.savez_compressed(out_dir / "osf_real_test_outputs.npz", out=O.astype(np.float16), session=r["session"])
        per = {}
        for sess in sorted(set(r["session"])):
            idx = np.where((r["session"] == sess) & (r["block"] == 2))[0]
            if len(idx) == 0:
                idx = np.where(r["session"] == sess)[0]
            rows = list(np.where(r["mask"][idx[0]])[0])
            fr = [rows.index(c) for c in FRONTAL19 if c in rows]
            nf = [rows.index(c) for c in NONFRONTAL19 if c in rows]
            per[str(sess)] = real_score([r["x"][i][rows] for i in idx], [O[i][rows] for i in idx],
                                        [r["eval_eog"][i] for i in idx], r["condition"][idx], fr, nf)
        med = lambda f: float(np.nanmedian([f(v) for v in per.values()]))  # noqa: E731
        rep["osf_real_test"] = dict(per_session=per, median=dict(
            horizontal_frontal=med(lambda q: q.get("horizontal", {}).get("frontal", np.nan)),
            vertical_frontal=med(lambda q: q.get("vertical", {}).get("frontal", np.nan)),
            blink_frontal=med(lambda q: q.get("blink", {}).get("frontal", np.nan)),
            rest_waveform_change=med(lambda q: q["rest"].get("waveform_change", np.nan)),
            rest_alpha_change_db=med(lambda q: q["rest"].get("alpha", np.nan))))
    G.train()
    return rep


# ---------------------------------------------------------------- training
def train_run(data, arm, seed, a, out, dev):
    spec = ARMS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = SF4(width=a.width).to(dev)
    ema = copy.deepcopy(G).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    use_adv = spec["adv"] and a.adv > 0
    Dc = DPair().to(dev) if use_adv else None
    Da = DPair().to(dev) if use_adv else None
    optG = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    optD = torch.optim.AdamW(list(Dc.parameters()) + list(Da.parameters()), a.lr / 5, betas=(0.5, 0.99)) if use_adv else None
    sched = torch.optim.lr_scheduler.OneCycleLR(optG, a.lr, total_steps=a.steps)
    scG = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    scD = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    has_osf = data.size("osf_semi_train") > 0 and data.size("osf_real_train") > 0
    n_kl = int(round(a.n_gt * 0.6)) if has_osf else a.n_gt
    n_semi, n_real = a.n_gt - n_kl, (a.n_real if has_osf else 0)
    best, history, t0 = (-1e9, None, 0, None), [], time.time()
    log = (out / "train_log.jsonl").open("w")
    for step in range(1, a.steps + 1):
        L = a.crop
        pick = lambda name, n: np.sort(rng.integers(0, data.size(name), n))  # noqa: E731
        gt = [take(data.src["kl_train"], pick("kl_train", n_kl), L, rng, a.edrop)]
        if n_semi:
            gt.append(take(data.src["osf_semi_train"], pick("osf_semi_train", n_semi), L, rng, a.edrop))
        real = take(data.src["osf_real_train"], pick("osf_real_train", n_real), L, rng, a.edrop, keep_full=True,
                    teach=spec["teacher"]) if n_real else None
        idp = [take(data.src["kl_id"], pick("kl_id", a.n_id // 2 if has_osf else a.n_id), L, rng)]
        if has_osf and data.size("osf_semiid_train"):
            idp.append(take(data.src["osf_semiid_train"], pick("osf_semiid_train", a.n_id - a.n_id // 2), L, rng))
        parts = gt + ([real] if real else []) + idp
        ng, nr = sum(len(p["x"]) for p in gt), (len(real["x"]) if real else 0)
        S, M, CEN, X = (to_t(cat(parts, k), dev) for k in ("s", "m", "cen", "x"))
        o = G_run(G, S, M, CEN)
        yhat = X - o["removal"]
        Yg, Eg, Mg = to_t(cat(gt, "y"), dev), to_t(cat(gt, "e"), dev), M[:ng]
        Xg, yg = X[:ng], yhat[:ng]
        terms = {}
        terms["rec"] = masked_l1(yg, Yg, Mg)
        terms["stft"] = stft_loss(yg, Yg)
        terms["band"] = 0.5 * band_loss(yg, Yg)
        mg = Mg[:, :, None]
        terms["decor"] = 0.5 * (F.relu(corr(yg, Eg).abs() - corr(Yg, Eg).abs()) * mg).sum() / mg.sum().clamp_min(1) / 2
        terms["gate"] = 0.1 * F.binary_cross_entropy(o["gate"][:ng].clamp(1e-4, 1 - 1e-4), gate_target(Xg, Yg, Mg))
        if nr:
            sl = slice(ng, ng + nr)
            mr = M[sl][:, :, None]
            if spec["teacher"]:
                Tt = to_t(real["t"], dev)
                w = mr[..., None] * G.region[None, :, :, None]
                scale = X[sl].abs().mean().clamp_min(1e-6)
                terms["eog_teacher"] = a.w_teach * ((o["per_stream"][sl] - Tt).abs() * w).sum() / (w.sum() * Tt.shape[-1]).clamp_min(1) / scale
                yr, Er = yhat[sl], to_t(real["e"], dev)
                terms["rest_decor"] = 0.5 * (F.relu(corr(yr, Er).abs() - to_t(real["rho"], dev)) ** 2 * mr).sum() / mr.sum().clamp_min(1)
            with torch.no_grad():
                f = real["full"]
                oe = G_run(ema, to_t(f["s"], dev), to_t(f["m"], dev), to_t(f["cen"], dev))
                target = (to_t(f["x"], dev) - oe["removal"]) * to_t(f["scale_ratio"], dev)
            terms["cons"] = a.w_cons * masked_l1(yhat[sl], target * mr, M[sl])
        Yi = to_t(cat(idp, "y"), dev)
        terms["ident"] = 0.5 * masked_l1(yhat[ng + nr:], Yi, M[ng + nr:])
        terms["delta"] = 0.01 * o["delta"].abs().mean()
        lossG = sum(terms.values())
        gan_on = use_adv and step > a.warmup * a.steps
        if gan_on:
            fake_c, real_c = yhat[:ng + nr], torch.cat([Yg, Yi])
            if step % 2 == 0:                                       # discriminators every 2nd step
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    lossD = hinge_d(Dc(real_c)[0], Dc(fake_c.detach())[0]) + \
                        hinge_d(Da(Xg - Yg)[0], Da(o["removal"][:ng + nr].detach())[0])
                optD.zero_grad(set_to_none=True)
                scD.scale(lossD.float()).backward()
                scD.step(optD); scD.update()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                fo, _ = Dc(fake_c)
                with torch.no_grad():
                    _, rf = Dc(Yg)
                _, gf = Dc(yg)
                ao, _ = Da(o["removal"][:ng + nr])
                adv = sum(-q.float().mean() for q in fo) + 2 * sum(F.l1_loss(p_.float(), q_.float()) for p_, q_ in zip(gf, rf)) / len(gf) \
                    + sum(-q.float().mean() for q in ao)
            terms["adv"] = a.adv * adv
            lossG = lossG + terms["adv"]
        optG.zero_grad(set_to_none=True)
        scG.scale(lossG).backward()
        scG.unscale_(optG)
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
        scG.step(optG); scG.update()
        sched.step()
        with torch.no_grad():
            for pe, pg in zip(ema.parameters(), G.parameters()):
                pe.mul_(a.ema).add_(pg.detach(), alpha=1 - a.ema)
        if step % a.eval_every == 0 or step == a.steps:
            v = val_score(G, data, dev)
            r = dict(step=step, seconds=round(time.time() - t0), gan_on=gan_on, val=v, rss_gb=round(rss_gb(), 2),
                     **{k: float(q) for k, q in terms.items()})
            history.append(r)
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"  {arm} f{data.fold} s{seed} step {step} val {json.dumps({k: round(q, 2) for k, q in v.items()})} "
                  f"rss {r['rss_gb']} GB ({r['seconds']}s)", flush=True)
            if v["select"] > best[0]:
                best = (v["select"], {k: q.detach().cpu().clone() for k, q in G.state_dict().items()}, step, v)
                torch.save(dict(model=best[1], width=a.width, arm=arm, fold=data.fold, seed=seed, step=step),
                           out / "generator.pt")
            (out / "progress.json").write_text(json.dumps(dict(best_step=best[2], best_val=best[3], history=history)))
            gc.collect()
    G.load_state_dict(best[1])
    test = test_report(G, data, dev, out)
    result = dict(arm=arm, fold=data.fold, seed=seed, spec=spec, best_step=best[2], best_val=best[3],
                  seconds=round(time.time() - t0), args=vars(a), data_meta=data.meta,
                  sizes={k: data.size(k) for k in data.src}, test=test, history=history,
                  device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def worker(a, queue):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    out_root = Path(a.out)
    start, durations, cache = time.time(), [], {}
    for f, arm, seed in queue:
        out = out_root / f"fold{f}_{arm}_s{seed}"
        if (out / "result.json").is_file():
            print("skip finished", out.name, flush=True); continue
        est = max(durations) if durations else 0
        if time.time() - start + 1.15 * est > a.budget_hours * 3600:
            print("budget reached; stopping before", out.name, flush=True); break
        key = (f, ARMS[arm]["frontend"])
        if key not in cache:
            cache.clear(); gc.collect()
            t0 = time.time()
            cache[key] = Data4(f, a.cache, a.osf, a.eog_teacher, a.tmp, ARMS[arm]["frontend"], a.max_osf_sessions)
            print(f"loaded fold {f} ({key[1]}) in {time.time() - t0:.0f}s rss {rss_gb():.1f} GB:",
                  {k: cache[key].size(k) for k in cache[key].src}, flush=True)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        r = train_run(cache[key], arm, seed, a, out, dev)
        durations.append(time.time() - t0)
        kt = r["test"]["klados_test_regional"]
        print(f"DONE {out.name} step {r['best_step']} klados whole {kt['snr_whole']:.2f} frontal {kt['snr_frontal']:.2f} "
              f"whole-head-mode {r['test']['klados_test_whole_head']['snr_whole']:.2f} ({durations[-1] / 60:.1f} min)", flush=True)
    print("worker finished", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--osf", default=None)
    p.add_argument("--eog_teacher", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--tmp", default="/kaggle/tmp/mm")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--n_gt", type=int, default=40)
    p.add_argument("--n_real", type=int, default=16)
    p.add_argument("--n_id", type=int, default=8)
    p.add_argument("--crop", type=int, default=768)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adv", type=float, default=0.003)
    p.add_argument("--warmup", type=float, default=0.3)
    p.add_argument("--edrop", type=float, default=0.3)
    p.add_argument("--w_cons", type=float, default=0.2)
    p.add_argument("--w_teach", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--budget_hours", type=float, default=11.0)
    p.add_argument("--queue", default="default", help="'default' or 'fold:arm:seed,...'")
    p.add_argument("--max_osf_sessions", type=int, default=None)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--worker", type=int, default=None)
    a = p.parse_args()
    queue = default_queue() if a.queue == "default" else [(int(f), arm, int(s)) for f, arm, s in (q.split(":") for q in a.queue.split(","))]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.worker is not None or a.gpus <= 1:
        worker(a, queue if a.worker is None else queue[a.worker::a.gpus])
        return
    for f in sorted({f for f, _, _ in queue}):                     # unpack caches once, before forking
        mmap_npz(Path(a.cache) / f"fold{f}.npz", a.tmp)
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
