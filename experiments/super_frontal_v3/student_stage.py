"""E5: train and score the Super Frontal v3 student (GPU, T4 x2 DataParallel).

Arms (same generator, data, steps, seeds, selection rule):
  full        VMD front end + teacher streams + ground truth + D_clean + D_artifact  <- proposed
  no_gt       no paired ground truth: GT windows are used like real ones (teacher distillation)
  no_gan      adversarial weight 0 (no discriminators)
  filterbank  matched filterbank instead of VMD for the student's input (teacher unchanged)
  lite        no teacher streams in training or testing
  no_dart     no artifact discriminator
Supervision per step: GT batch (Klados fold-train + OSF-SemiSim train participants),
real batch (OSF real, train participants: kappa-weighted teacher distillation, identity on
modes 3-4/remainder, rest-referenced EOG decorrelation, mean-teacher consistency under
electrode dropout), identity batch (clean EEG in -> unchanged out).
Checkpoint selection: mean validation SNR over Klados fold-val and OSF-SemiSim val participants.
Test: Klados fold test (full metric suite incl. neural loss, clean-input change, probes),
OSF-SemiSim test participants, OSF real test participants (E1 metrics). The teacher's own
output on the same windows is scored alongside (H4: student vs teacher).

  python student_stage.py --cache D --teacher D --osf D --osf_teacher D [--eval D] --out D
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common  # noqa: F401
from common import FRONTAL19, NONFRONTAL19
from metrics import clean_input_change, neural_loss_report, probe_retention, snr_db, rrmse_t, rrmse_f, cc
from student_data import Data
from student_model import DPair, SFStudent, band_loss, corr, hinge_d, stft_loss
from teacher_klados_stage import full_metrics
from teacher_osf_stage import real_score

ARMS = {
    "full": dict(frontend="vmd", gt=True, teacher=True, adv=True, dart=True),
    "no_gt": dict(frontend="vmd", gt=False, teacher=True, adv=True, dart=True),
    "no_gan": dict(frontend="vmd", gt=True, teacher=True, adv=False, dart=False),
    "filterbank": dict(frontend="filterbank", gt=True, teacher=True, adv=True, dart=True),
    "lite": dict(frontend="vmd", gt=True, teacher=False, adv=True, dart=True),
    "no_dart": dict(frontend="vmd", gt=True, teacher=True, adv=True, dart=False),
}
GROUPS = (("full", "no_gt", "no_gan", "filterbank"), ("lite", "no_dart"))
SC = slice(512, 1536)


def default_queue(seeds=(0,)):
    q = []
    for group in GROUPS:
        for seed in seeds:
            for f in range(5):
                q += [(f, a, seed) for a in group]
    return q


# ---------------------------------------------------------------- batches
def take(src, idx, L, rng, teacher_on, tdrop=0.0, edrop=0.0, keep_full=False):
    T = src["x"].shape[-1]
    st = int(rng.integers(0, T - L + 1)) if T > L else 0
    sl = slice(st, st + L)
    s = src["streams"][idx][..., sl].astype(np.float32)
    h = src["hint"][idx][..., sl].astype(np.float32)
    k = src["kappa"][idx][..., sl].astype(np.float32)
    m = src["mask"][idx].copy()
    x = src["x"][idx][..., sl].astype(np.float32)
    y = None if src.get("y") is None else src["y"][idx][..., sl].astype(np.float32)
    e = src["eog"][idx][..., sl].astype(np.float32)
    cen = src["centres"][idx].astype(np.float32)
    if not teacher_on:
        h[:] = 0
        k[:] = 0
    elif tdrop:
        off = rng.random(len(idx)) < tdrop
        h[off] = 0
        k[off] = 0
    full = None
    if keep_full:
        full = dict(s=s.copy(), h=h.copy(), k=k.copy(), m=m.copy(), x=x.copy())
    if edrop:
        for i in np.where(rng.random(len(idx)) < edrop)[0]:
            av = np.where(m[i])[0]
            n = int(rng.integers(1, 4))
            if len(av) > n + 4:
                m[i, rng.choice(av, n, replace=False)] = False
    def norm(d):
        mm = d["m"][:, :, None]
        d["s"] *= mm[..., None]; d["h"] *= mm[..., None]; d["k"] *= mm; d["x"] *= mm
        sc = np.sqrt((d["x"] ** 2).sum((1, 2)) / (mm.sum((1, 2)) * L) + 1e-12)[:, None, None] + 1e-8
        d["s"] /= sc[..., None]; d["h"] /= sc[..., None]; d["x"] /= sc
        return sc
    d = dict(s=s, h=h, k=k, m=m, x=x)
    sc = norm(d)
    out = dict(d, cen=cen, e=e, y=None if y is None else y * d["m"][:, :, None] / sc,
               rho=src["rho"][idx] if "rho" in src else None)
    if keep_full:
        fsc = norm(full)
        out["full"] = dict(full, cen=cen, scale_ratio=fsc / sc)   # EMA units -> student units
    return out


def cat(parts, key):
    vals = [p[key] for p in parts if p is not None and p.get(key) is not None]
    return np.concatenate(vals) if vals else None


def to_t(v, dev):
    return torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(dev, non_blocking=True)


def masked_l1(a, b, m):
    w = m[:, :, None].expand_as(a)
    return ((a - b).abs() * w).sum() / w.sum().clamp_min(1) / (b.abs() * w).sum().div(w.sum().clamp_min(1)).clamp_min(1e-6)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def infer(G, streams, hint, kappa, mask, centres, x, dev, teacher_on=True, batch=24):
    out = []
    for i in range(0, len(x), batch):
        s = streams[i:i + batch].astype(np.float32)
        h = hint[i:i + batch].astype(np.float32) if teacher_on else np.zeros(s.shape[:2] + (2, s.shape[-1]), np.float32)
        k = kappa[i:i + batch].astype(np.float32) if teacher_on else np.zeros((len(s), 19, s.shape[-1]), np.float32)
        m = mask[i:i + batch]
        xx = x[i:i + batch].astype(np.float32) * m[:, :, None]
        sc = np.sqrt((xx ** 2).sum((1, 2)) / (m.sum(1) * xx.shape[-1]) + 1e-12)[:, None, None] + 1e-8
        o = G(to_t(s / sc[..., None], dev), to_t(h / sc[..., None], dev), to_t(k, dev), to_t(m, dev),
              to_t(centres[i:i + batch], dev))
        out.append(xx - o["removal"].float().cpu().numpy() * sc)
    return np.concatenate(out)


def val_score(G, data, dev, teacher_on):
    G.eval()
    scores = {}
    v = data.src["kl_val"]
    o = infer(G, v["streams"], v["hint"], v["kappa"], v["mask"], v["centres"], v["x"], dev, teacher_on)
    scores["klados_val_snr"] = snr_db(o[..., SC], v["y"][..., SC])
    if data.size("osf_semi_val"):
        s = data.src["osf_semi_val"]
        o = infer(G, s["streams"], s["hint"], s["kappa"], s["mask"], s["centres"], s["x"], dev, teacher_on)
        rows = np.where(s["mask"].all(0))[0]
        scores["osf_semi_val_snr"] = snr_db(o[:, rows], s["y"][:, rows])
    G.train()
    scores["select"] = float(np.mean(list(scores.values())))
    return scores


def test_report(G, data, dev, teacher_on, out_dir):
    G.eval()
    rep = {}
    te = data.src["kl_test"]
    O = infer(G, te["streams"], te["hint"], te["kappa"], te["mask"], te["centres"], te["x"], dev, teacher_on)
    have_clean_hint = "clean_hint" in te
    ch = te["clean_hint"] if have_clean_hint else np.zeros_like(te["hint"])
    ck = te["clean_kappa"] if have_clean_hint else np.zeros_like(te["kappa"])
    CI = infer(G, te["clean_streams"], ch, ck, te["mask"], te["centres"], te["y"], dev, teacher_on)
    kl = full_metrics(O, te["y"].astype(float), te["eog"].astype(float), CI, te["y"].astype(float))
    kl["clean_input_hint_source"] = "eval stage (teacher on clean input)" if have_clean_hint else "zeros (eval stage missing)"
    if "probe" in te:
        kl["probes"] = {}
        for j, name in enumerate(te["probe_names"]):
            Op = infer(G, te["probe_streams"][:, j], te["probe_hint"][:, j], te["probe_kappa"][:, j], te["mask"],
                       te["probe_centres"][:, j] if te["probe_centres"].ndim == 4 else te["centres"],
                       te["x"] + te["probe"][:, j], dev, teacher_on)
            kl["probes"][name] = probe_retention(Op[..., SC], O[..., SC], te["probe"][:, j][..., SC])
    recs = sorted(set(int(r) for r in te["keys"][:, 0]))
    kl["per_record_snr_whole"] = {r: snr_db(O[te["keys"][:, 0] == r][..., SC], te["y"][te["keys"][:, 0] == r][..., SC]) for r in recs}
    # the teacher on the same windows (H4)
    Tt = te["x"] - te["hint"].astype(np.float32).sum(2)
    rep["teacher_klados"] = dict(snr_whole=snr_db(Tt[..., SC], te["y"][..., SC]),
                                 snr_frontal=snr_db(Tt[:, FRONTAL19][..., SC], te["y"][:, FRONTAL19][..., SC]),
                                 neural_loss=neural_loss_report(Tt[..., SC], te["y"][..., SC].astype(float), te["eog"][..., SC].astype(float)),
                                 per_record_snr_whole={r: snr_db(Tt[te["keys"][:, 0] == r][..., SC], te["y"][te["keys"][:, 0] == r][..., SC]) for r in recs})
    rep["klados_test"] = kl
    np.savez_compressed(out_dir / "test_outputs.npz", klados=O[..., SC].astype(np.float16), keys=te["keys"])
    if data.size("osf_semi_test"):
        s = data.src["osf_semi_test"]
        rows = list(np.where(s["mask"].all(0))[0])
        fr = [c for c in FRONTAL19 if c in rows]
        nf = [c for c in NONFRONTAL19 if c in rows]
        O = infer(G, s["streams"], s["hint"], s["kappa"], s["mask"], s["centres"], s["x"], dev, teacher_on)
        Y = s["y"].astype(float)
        sid = data.src["osf_semiid_test"]
        eh = sid.get("eval_hint", np.zeros_like(sid["hint"]))
        ek = sid.get("eval_kappa", np.zeros_like(sid["kappa"]))
        CI = infer(G, sid["streams"], eh, ek, sid["mask"], sid["centres"], sid["x"], dev, teacher_on)
        Tt = s["x"] - s["hint"].astype(np.float32).sum(2)
        rep["osf_semi_test"] = dict(
            snr_whole=snr_db(O[:, rows], Y[:, rows]), snr_frontal=snr_db(O[:, fr], Y[:, fr]),
            snr_nonfrontal=snr_db(O[:, nf], Y[:, nf]), rrmse_t=rrmse_t(O[:, rows], Y[:, rows]),
            rrmse_f=rrmse_f(O[:, rows], Y[:, rows]), cc=cc(O[:, rows], Y[:, rows]),
            neural_loss=neural_loss_report(O[:, rows], Y[:, rows], s["eog"].astype(float)),
            clean_input_change=clean_input_change(CI[:, rows], sid["y"][:, rows].astype(float)),
            clean_input_hint_source="eval stage" if "eval_hint" in sid else "zeros (eval stage missing)",
            teacher_snr_whole=snr_db(Tt[:, rows], Y[:, rows]))
    if data.size("osf_real_test"):
        r = data.src["osf_real_test"]
        O = infer(G, r["streams"], r["hint"], r["kappa"], r["mask"], r["centres"], r["x"], dev, teacher_on)
        Tt = r["x"] - r["hint"].astype(np.float32).sum(2)
        per = {}
        for sess in sorted(set(r["session"])):
            idx = np.where((r["session"] == sess) & (r["block"] == 2))[0]
            if len(idx) == 0:
                idx = np.where(r["session"] == sess)[0]
            rows = list(np.where(r["mask"][idx[0]])[0])
            fr = [rows.index(c) for c in FRONTAL19 if c in rows]
            nf = [rows.index(c) for c in NONFRONTAL19 if c in rows]
            X = [r["x"][i][rows] for i in idx]
            per[str(sess)] = dict(
                student=real_score(X, [O[i][rows] for i in idx], [r["eog"][i] for i in idx], r["condition"][idx], fr, nf),
                teacher=real_score(X, [Tt[i][rows] for i in idx], [r["eog"][i] for i in idx], r["condition"][idx], fr, nf))
        med = lambda who, f: float(np.nanmedian([f(v[who]) for v in per.values()]))  # noqa: E731
        rep["osf_real_test"] = dict(per_session=per, median={
            who: dict(horizontal_frontal=med(who, lambda q: q.get("horizontal", {}).get("frontal", np.nan)),
                      vertical_frontal=med(who, lambda q: q.get("vertical", {}).get("frontal", np.nan)),
                      blink_frontal=med(who, lambda q: q.get("blink", {}).get("frontal", np.nan)),
                      rest_waveform_change=med(who, lambda q: q["rest"].get("waveform_change", np.nan)),
                      rest_alpha_change_db=med(who, lambda q: q["rest"].get("alpha", np.nan)))
            for who in ("student", "teacher")})
    G.train()
    return rep


# ---------------------------------------------------------------- training
def wrap(module, dev):
    module = module.to(dev)
    if dev.type == "cuda" and torch.cuda.device_count() > 1:
        module = torch.nn.DataParallel(module)
    return module


def core(m):
    return m.module if isinstance(m, torch.nn.DataParallel) else m


def gate_target(x, y, m):
    a = (x - y) ** 2 * m[:, :, None]
    en = F.avg_pool1d(a.sum(1, keepdim=True), 51, 1, 25)[:, 0] / m.sum(1, keepdim=True).clamp_min(1)
    ref = (y ** 2 * m[:, :, None]).sum((1, 2)) / (m.sum(1) * y.shape[-1]).clamp_min(1)
    return (en / ref[:, None].clamp_min(1e-8) > 0.15 ** 2).float()


def train_run(data, arm, seed, a, out, dev):
    spec = ARMS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = wrap(SFStudent(width=a.width), dev)
    ema = copy.deepcopy(core(G)).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    use_adv = spec["adv"] and a.adv > 0
    Dc = wrap(DPair(), dev) if use_adv else None
    Da = wrap(DPair(), dev) if (use_adv and spec["dart"]) else None
    optG = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    dparams = (list(Dc.parameters()) if Dc else []) + (list(Da.parameters()) if Da else [])
    optD = torch.optim.AdamW(dparams, a.lr / 5, betas=(0.5, 0.99)) if dparams else None
    sched = torch.optim.lr_scheduler.OneCycleLR(optG, a.lr, total_steps=a.steps)
    has_osf = data.size("osf_semi_train") > 0 and data.size("osf_real_train") > 0
    n_kl = a.n_gt if not has_osf else int(round(a.n_gt * 0.7))
    n_semi = a.n_gt - n_kl
    n_real = a.n_real if has_osf else 0
    tdrop = a.teacher_dropout if spec["teacher"] else 0.0
    best, history, t0 = (-1e9, None, 0, None), [], time.time()
    log = (out / "train_log.jsonl").open("w")
    for step in range(1, a.steps + 1):
        L = a.crop
        pick = lambda name, n: np.sort(rng.integers(0, data.size(name), n))  # noqa: E731
        gt = [take(data.src["kl_train"], pick("kl_train", n_kl), L, rng, spec["teacher"], tdrop, a.edrop)]
        if n_semi:
            gt.append(take(data.src["osf_semi_train"], pick("osf_semi_train", n_semi), L, rng, spec["teacher"], tdrop, a.edrop))
        real = take(data.src["osf_real_train"], pick("osf_real_train", n_real), L, rng, spec["teacher"], tdrop,
                    a.edrop, keep_full=True) if n_real else None
        idp = [take(data.src["kl_id"], pick("kl_id", a.n_id // 2 if has_osf else a.n_id), L, rng, False)]
        if has_osf and data.size("osf_semiid_train"):
            idp.append(take(data.src["osf_semiid_train"], pick("osf_semiid_train", a.n_id - a.n_id // 2), L, rng, False))
        parts = gt + ([real] if real else []) + idp
        ng, nr = sum(len(p["x"]) for p in gt), (len(real["x"]) if real else 0)
        S, H, K, M, CEN, X = (to_t(cat(parts, k), dev) for k in ("s", "h", "k", "m", "cen", "x"))
        o = G(S, H, K, M, CEN)
        yhat = X - o["removal"]
        Yg, Eg, Mg = to_t(cat(gt, "y"), dev), to_t(cat(gt, "e"), dev), M[:ng]
        Xg, yg = X[:ng], yhat[:ng]
        zero = torch.zeros((), device=dev)
        terms = {}
        if spec["gt"]:
            terms["rec"] = masked_l1(yg, Yg, Mg)
            terms["stft"] = stft_loss(yg, Yg)
            terms["band"] = 0.5 * band_loss(yg, Yg)
            mg = Mg[:, :, None]
            terms["decor"] = 0.5 * (F.relu(corr(yg, Eg).abs() - corr(Yg, Eg).abs()) * mg).sum() / mg.sum().clamp_min(1) / 2
            terms["gate"] = 0.1 * F.binary_cross_entropy(o["gate"][:ng].clamp(1e-4, 1 - 1e-4), gate_target(Xg, Yg, Mg))
        # teacher distillation: real windows, plus GT windows in the no_gt arm
        kd_sl = slice(ng, ng + nr) if spec["gt"] else slice(0, ng + nr)
        if (kd_sl.stop - kd_sl.start) > 0 and spec["teacher"]:
            ps, Hk, Kk = o["per_stream"][kd_sl], H[kd_sl], K[kd_sl]
            scale = X[kd_sl].abs().mean().clamp_min(1e-6)
            kw = Kk[:, :, None]
            terms["kd"] = (kw * (ps[:, :, :2] - Hk).abs()).sum() / (2 * kw.sum()).clamp_min(1) / scale
            terms["keep"] = 0.5 * (ps[:, :, 2:].abs().mean() + (o["gate"][kd_sl, None, None] * o["delta"][kd_sl]).abs().mean()) / scale
        if nr:
            yr, Er = yhat[ng:ng + nr], to_t(real["e"], dev)
            rho = to_t(real["rho"], dev)
            mr = M[ng:ng + nr][:, :, None]
            terms["rest_decor"] = 0.5 * (F.relu(corr(yr, Er).abs() - rho) ** 2 * mr).sum() / mr.sum().clamp_min(1)
            with torch.no_grad():
                f = real["full"]
                oe = ema(to_t(f["s"], dev), to_t(f["h"], dev), to_t(f["k"], dev), to_t(f["m"], dev), to_t(f["cen"], dev))
                target = (to_t(f["x"], dev) - oe["removal"]) * to_t(f["scale_ratio"], dev)
            terms["cons"] = a.w_cons * masked_l1(yr, target * M[ng:ng + nr][:, :, None], M[ng:ng + nr])
        Yi = to_t(cat(idp, "y"), dev)
        terms["ident"] = 0.5 * masked_l1(yhat[ng + nr:], Yi, M[ng + nr:])
        terms["delta"] = 0.01 * o["delta"].abs().mean()
        lossG = sum(terms.values())
        gan_on = use_adv and step > a.warmup * a.steps
        if gan_on:
            fake_c = yhat[:ng + nr]
            real_c = torch.cat([Yg, Yi])
            Ag = Xg - Yg
            lossD = hinge_d(Dc(real_c)[0], Dc(fake_c.detach())[0])
            if Da is not None:
                lossD = lossD + hinge_d(Da(Ag)[0], Da(o["removal"][:ng + nr].detach())[0])
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
            fo, ff = Dc(fake_c)
            adv = sum(-q.mean() for q in fo)
            if spec["gt"]:
                with torch.no_grad():
                    _, rf = Dc(Yg)
                _, gf = Dc(yg)
                adv = adv + 2 * sum(F.l1_loss(p_, q_) for p_, q_ in zip(gf, rf)) / len(gf)
            if Da is not None:
                ao, _ = Da(o["removal"][:ng + nr])
                adv = adv + sum(-q.mean() for q in ao)
            terms["adv"] = a.adv * adv
            lossG = lossG + terms["adv"]
        optG.zero_grad(set_to_none=True)
        lossG.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
        optG.step()
        sched.step()
        with torch.no_grad():
            for pe, pg in zip(ema.parameters(), core(G).parameters()):
                pe.mul_(a.ema).add_(pg.detach(), alpha=1 - a.ema)
            for be, bg in zip(ema.buffers(), core(G).buffers()):
                be.copy_(bg)
        if step % a.eval_every == 0 or step == a.steps:
            v = val_score(G, data, dev, spec["teacher"])
            r = dict(step=step, seconds=round(time.time() - t0), gan_on=gan_on, val=v,
                     **{k: float(q) for k, q in terms.items()})
            history.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"  {arm} f{data.fold} s{seed} step {step} val {json.dumps({k: round(q, 2) for k, q in v.items()})} ({r['seconds']}s)", flush=True)
            if v["select"] > best[0]:
                best = (v["select"], {k: q.detach().clone() for k, q in core(G).state_dict().items()}, step, v)
    core(G).load_state_dict(best[1])
    torch.save(dict(model=best[1], width=a.width, arm=arm, fold=data.fold, seed=seed), out / "generator.pt")
    test = test_report(G, data, dev, spec["teacher"], out)
    result = dict(arm=arm, fold=data.fold, seed=seed, spec=spec, best_step=best[2], best_val=best[3],
                  seconds=round(time.time() - t0), args=vars(a), data_meta=data.meta,
                  sizes={k: data.size(k) for k in data.src}, test=test, history=history,
                  devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--osf", default=None)
    p.add_argument("--osf_teacher", default=None)
    p.add_argument("--eval", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--n_gt", type=int, default=40)
    p.add_argument("--n_real", type=int, default=16)
    p.add_argument("--n_id", type=int, default=8)
    p.add_argument("--crop", type=int, default=768)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adv", type=float, default=0.003)
    p.add_argument("--warmup", type=float, default=0.3)
    p.add_argument("--teacher_dropout", type=float, default=0.3)
    p.add_argument("--edrop", type=float, default=0.3)
    p.add_argument("--w_cons", type=float, default=0.2)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--budget_hours", type=float, default=11.0)
    p.add_argument("--queue", default="default", help="'default' or 'fold:arm:seed,...'")
    p.add_argument("--seeds", default="0")
    p.add_argument("--max_osf_sessions", type=int, default=None)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print("device", dev, "gpus", torch.cuda.device_count(), flush=True)
    queue = default_queue(tuple(map(int, a.seeds.split(",")))) if a.queue == "default" else [
        (int(f), arm, int(s)) for f, arm, s in (q.split(":") for q in a.queue.split(","))]
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    start, durations, cache = time.time(), [], {}
    for f, arm, seed in queue:
        out = out_root / f"fold{f}_{arm}_s{seed}"
        if (out / "result.json").is_file():
            print("skip finished", out.name, flush=True)
            continue
        est = max(durations) if durations else 0
        if time.time() - start + 1.15 * est > a.budget_hours * 3600:
            print("budget reached; stopping before", out.name, flush=True)
            break
        key = (f, ARMS[arm]["frontend"])
        if key not in cache:
            cache.clear()
            t0 = time.time()
            cache[key] = Data(f, a.cache, a.teacher, a.osf, a.osf_teacher, a.eval, ARMS[arm]["frontend"],
                              a.max_osf_sessions)
            print(f"loaded fold {f} ({key[1]}) in {time.time() - t0:.0f}s:",
                  {k: cache[key].size(k) for k in cache[key].src}, flush=True)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        r = train_run(cache[key], arm, seed, a, out, dev)
        durations.append(time.time() - t0)
        kt = r["test"]["klados_test"]
        print(f"DONE {out.name} step {r['best_step']} klados test whole {kt['snr_whole']:.2f} frontal "
              f"{kt['snr_frontal']:.2f} NL% {kt['neural_loss']['broadband']['neural_loss_pct']:.1f} "
              f"teacher {r['test']['teacher_klados']['snr_whole']:.2f} ({durations[-1] / 60:.1f} min)", flush=True)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
