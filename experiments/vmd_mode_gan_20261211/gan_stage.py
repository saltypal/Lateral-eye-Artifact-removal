"""Stage 3: VMD mode-gated GAN vs matched filterbank, 5-fold CV, multi-GPU DataParallel.

Arms (identical generator, data, steps, seeds and selection rule):
  vmd_gan  VMD streams (K=4 + remainder), adversarial training      <- proposed
  fb_gan   matched filterbank streams (band edges at midpoints between the fold's median
           VMD centres, + remainder), adversarial training           <- key control
  vmd_sup  VMD streams, adversarial weight 0                          <- GAN ablation
  fb_sup   filterbank streams, adversarial weight 0
  raw_gan  raw EEG as a single stream                                 <- decomposition ablation
Inference input is contaminated EEG only. EOG enters one training loss and nothing else.
Checkpoints are selected on the fold's validation recordings; test is scored once.

Runs execute in priority order until the wall-clock budget would be exceeded; finished
runs are skipped on restart (result.json present).

  python gan_stage.py --cache DIR --out DIR [--budget_hours 11] [--steps 8000] [--queue default]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt, welch

from folds import FRONTAL
from model import ModeGatedGenerator, SpecDisc, WaveDisc, stft_loss

NONFRONTAL = [i for i in range(19) if i not in FRONTAL]
ARMS = {
    "vmd_gan": ("vmd", True), "fb_gan": ("filterbank", True),
    "vmd_sup": ("vmd", False), "fb_sup": ("filterbank", False), "raw_gan": ("raw", True),
}


def default_queue(seeds=(0,)):
    q = []
    for arms in (("vmd_gan", "fb_gan"), ("vmd_sup", "fb_sup"), ("raw_gan",)):
        for seed in seeds:
            for f in range(5):
                q += [(f, a, seed) for a in arms]
    return q


# ---------------------------------------------------------------- data
def filterbank(x, centres):
    """Contiguous Butterworth bands with edges at midpoints of the VMD centres + remainder."""
    c = np.sort(np.asarray(centres, float))
    edges = [0.5] + [float((c[i] + c[i + 1]) / 2) for i in range(len(c) - 1)] + [40.0]
    out = np.empty(x.shape[:2] + (len(c) + 1, x.shape[-1]), np.float32)
    for k in range(len(c)):
        sos = butter(4, [edges[k], edges[k + 1]], fs=200, btype="bandpass", output="sos")
        out[:, :, k] = sosfiltfilt(sos, x, axis=-1)
    out[:, :, -1] = x - out[:, :, :-1].sum(2)
    cen = np.broadcast_to(np.array(list(c) + [0.0], np.float32), x.shape[:2] + (len(c) + 1,))
    return out, np.ascontiguousarray(cen), edges


class Fold:
    def __init__(self, path, mode):
        z = np.load(path)
        self.mode, self.meta = mode, {}
        centre_median = z["centre_median"]
        for split in ("train", "val", "test"):
            d = dict(dirty=z[f"{split}_dirty"], clean=z[f"{split}_clean"], eog=z[f"{split}_eog"],
                     keys=z[f"{split}_keys"])
            if mode == "vmd":
                d["streams"] = z[f"{split}_vmd"]  # float16, cast per batch
                cen = z[f"{split}_centres"]
                d["centres"] = np.concatenate([cen, np.zeros(cen.shape[:2] + (1,), np.float32)], 2)
                d["clean_streams"] = z[f"{split}_clean_vmd"]
            elif mode == "filterbank":
                d["streams"], d["centres"], edges = filterbank(d["dirty"], centre_median)
                d["clean_streams"], _, _ = filterbank(d["clean"][: len(z[f"{split}_clean_vmd"])], centre_median)
                self.meta["filterbank_edges_hz"] = edges
            else:
                d["streams"] = d["dirty"][:, :, None]
                d["centres"] = np.zeros(d["dirty"].shape[:2] + (1,), np.float32)
                d["clean_streams"] = d["clean"][: len(z[f"{split}_clean_vmd"]), :, None]
            setattr(self, split, d)
        self.meta["centre_median_hz"] = centre_median.tolist()


def scale_of(x):
    return np.sqrt((x.astype(np.float32) ** 2).mean((1, 2), keepdims=True)) + 1e-8


# ---------------------------------------------------------------- metrics
def snr(o, c):
    return float(10 * np.log10((c ** 2).sum() / ((o - c) ** 2).sum()))


def metrics(o, c):
    o, c = o[..., -1024:].astype(np.float64), c[..., -1024:].astype(np.float64)
    _, po = welch(o, 200, nperseg=256, axis=-1)
    _, pc = welch(c, 200, nperseg=256, axis=-1)
    cc = np.mean([np.corrcoef(o[i, j], c[i, j])[0, 1] for i in range(len(o)) for j in range(19)])
    return dict(snr_frontal=snr(o[:, FRONTAL], c[:, FRONTAL]),
                snr_nonfrontal=snr(o[:, NONFRONTAL], c[:, NONFRONTAL]), snr_whole=snr(o, c),
                rrmse_t=float(np.sqrt(((o - c) ** 2).sum() / (c ** 2).sum())),
                rrmse_f=float(np.sqrt(((po - pc) ** 2).sum() / (pc ** 2).sum())), cc=float(cc))


@torch.no_grad()
def infer(G, streams, centres, device, batch=32):
    outs = []
    for i in range(0, len(streams), batch):
        s = streams[i:i + batch].astype(np.float32)
        sc = scale_of(s.sum(2))
        o = G(torch.from_numpy(s / sc[:, :, None]).to(device), torch.from_numpy(centres[i:i + batch]).float().to(device))
        outs.append(o["clean"].float().cpu().numpy() * sc)
    return np.concatenate(outs)


def evaluate(G, d, device, per_record=False):
    G.eval()
    out = infer(G, d["streams"], d["centres"], device)
    m = metrics(out, d["clean"])
    n = len(d["clean_streams"])
    ident = infer(G, d["clean_streams"], d["centres"][:n], device)
    c = d["clean"][:n, :, -1024:]
    m["clean_input_change"] = float(np.sqrt(((ident[..., -1024:] - c) ** 2).sum() / (c ** 2).sum()))
    if per_record:
        recs = {}
        for r in sorted(set(int(k) for k in d["keys"][:, 0])):
            idx = np.where(d["keys"][:, 0] == r)[0]
            recs[r] = metrics(out[idx], d["clean"][idx])
            ci = ident[idx][..., -1024:]
            cr = d["clean"][idx][..., -1024:]
            recs[r]["clean_input_change"] = float(np.sqrt(((ci - cr) ** 2).sum() / (cr ** 2).sum()))
            recs[r]["raw_snr_whole"] = snr(d["dirty"][idx][..., -1024:], cr)
        m["per_record"] = recs
    G.train()
    return (m, out) if per_record else m


# ---------------------------------------------------------------- training
def hinge_d(real, fake):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real, fake))


def corr(x, e):
    x = x - x.mean(-1, keepdim=True)
    e = e - e.mean(-1, keepdim=True)
    return torch.einsum("bct,bat->bca", x, e) / (x.norm(dim=-1)[..., None] * e.norm(dim=-1)[:, None] + 1e-8)


def wrap(module, device):
    module = module.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        module = torch.nn.DataParallel(module)
    return module


def train_run(fold, arm, seed, a, out, device):
    mode, adversarial = ARMS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = fold.train, fold.val
    M = tr["streams"].shape[2]
    G = wrap(ModeGatedGenerator(modes=M, width=a.width), device)
    Dw, Ds = wrap(WaveDisc(), device), wrap(SpecDisc(), device)
    optG = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    optD = torch.optim.AdamW(list(Dw.parameters()) + list(Ds.parameters()), a.lr / 5, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(optG, a.lr, total_steps=a.steps)
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(device, non_blocking=True)  # noqa: E731

    def batch():
        idx = np.sort(rng.integers(0, len(tr["dirty"]), a.batch))
        st = int(rng.integers(0, tr["dirty"].shape[-1] - a.crop + 1))
        sl = slice(st, st + a.crop)
        s = tr["streams"][idx][..., sl].astype(np.float32)
        sc = scale_of(s.sum(2))
        ident = np.sort(rng.integers(0, len(tr["clean_streams"]), max(2, a.batch // 4)))
        cs = tr["clean_streams"][ident][..., sl].astype(np.float32)
        csc = scale_of(cs.sum(2))
        return (t(s / sc[:, :, None]), t(tr["centres"][idx]), t(tr["clean"][idx][..., sl] / sc),
                t(tr["eog"][idx][..., sl]), t(cs / csc[:, :, None]), t(tr["centres"][ident]),
                t(tr["clean"][ident][..., sl] / csc))

    best, history, t0 = (-1e9, None, 0), [], time.time()
    log = (out / "train_log.jsonl").open("w")
    for step in range(1, a.steps + 1):
        s, cen, y, e, cs, ccen, cy = batch()
        x = s.sum(2)
        o = G(s, cen)
        yhat = o["clean"]
        gan_on = adversarial and step > a.warmup * a.steps
        if gan_on:
            rw, _ = Dw(x, y)
            fw, _ = Dw(x, yhat.detach())
            rs, _ = Ds(x, y)
            fs, _ = Ds(x, yhat.detach())
            lossD = hinge_d(rw, fw) + hinge_d(rs, fs)
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
        rec = F.l1_loss(yhat, y) / y.abs().mean()
        spec = stft_loss(yhat, y)
        ocular = F.relu(corr(yhat, e).abs() - corr(y, e).abs()).mean()
        ident = F.l1_loss(G(cs, ccen)["clean"], cy) / cy.abs().mean()
        lossG = rec + spec + 0.5 * ocular + 0.2 * ident + 0.01 * o["delta"].abs().mean()
        adv = torch.zeros((), device=device)
        if gan_on:
            fw, ffw = Dw(x, yhat)
            fs, ffs = Ds(x, yhat)
            with torch.no_grad():
                _, rfw = Dw(x, y)
                _, rfs = Ds(x, y)
            adv = sum(-f.mean() for f in fw + fs)
            fm = sum(F.l1_loss(p, q) for p, q in zip(ffw + ffs, rfw + rfs)) / len(ffw + ffs)
            lossG = lossG + a.adv * adv + 2 * a.adv * fm
        optG.zero_grad(set_to_none=True)
        lossG.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
        optG.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(G, va, device)
            r = dict(step=step, seconds=round(time.time() - t0), rec=float(rec), spec=float(spec),
                     ocular=float(ocular), ident=float(ident), adv=float(adv), gan_on=gan_on, val=v)
            history.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"  {arm} f{fold.index} s{seed} step {step} val whole {v['snr_whole']:.2f} "
                  f"frontal {v['snr_frontal']:.2f} rrmse_f {v['rrmse_f']:.3f} ({r['seconds']}s)", flush=True)
            if v["snr_whole"] > best[0]:
                core = G.module if isinstance(G, torch.nn.DataParallel) else G
                best = (v["snr_whole"], {k: q.detach().clone() for k, q in core.state_dict().items()}, step)
    core = G.module if isinstance(G, torch.nn.DataParallel) else G
    core.load_state_dict(best[1])
    torch.save(dict(model=best[1], modes=M, width=a.width, arm=arm, fold=fold.index, seed=seed), out / "generator.pt")
    test, test_out = evaluate(G, fold.test, device, per_record=True)
    np.savez_compressed(out / "test_outputs.npz", cleaned=test_out[..., -1024:].astype(np.float32),
                        keys=fold.test["keys"])
    result = dict(arm=arm, fold=fold.index, seed=seed, mode=mode, adversarial=adversarial,
                  best_step=best[2], seconds=round(time.time() - t0), args=vars(a), fold_meta=fold.meta,
                  val=evaluate(G, va, device), test=test, history=history,
                  devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, help="directory with fold{f}.npz from vmd_stage.py")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--crop", type=int, default=768)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adv", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.3)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--budget_hours", type=float, default=11.0)
    p.add_argument("--queue", default="default", help="'default' or e.g. '0:vmd_gan:0,0:fb_gan:0'")
    p.add_argument("--seeds", default="0")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print("device", device, "gpus", torch.cuda.device_count(),
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    queue = default_queue(tuple(map(int, a.seeds.split(",")))) if a.queue == "default" else [
        (int(f), arm, int(s)) for f, arm, s in (x.split(":") for x in a.queue.split(","))]
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    start, durations, cache = time.time(), [], {}
    for f, arm, seed in queue:
        out = out_root / f"fold{f}_{arm}_s{seed}"
        if (out / "result.json").is_file():
            print("skip finished", out.name, flush=True)
            continue
        elapsed = time.time() - start
        estimate = max(durations) if durations else 0
        if elapsed + 1.15 * estimate > a.budget_hours * 3600:
            print("budget reached; stopping before", out.name, flush=True)
            break
        mode = ARMS[arm][0]
        key = (f, mode)
        if key not in cache:
            cache.clear()  # keep at most one fold/mode in memory
            fold = Fold(Path(a.cache) / f"fold{f}.npz", mode)
            fold.index = f
            cache[key] = fold
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        r = train_run(cache[key], arm, seed, a, out, device)
        durations.append(time.time() - t0)
        print(f"DONE {out.name} best_step {r['best_step']} test whole {r['test']['snr_whole']:.2f} "
              f"frontal {r['test']['snr_frontal']:.2f} ({durations[-1] / 60:.1f} min)", flush=True)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
