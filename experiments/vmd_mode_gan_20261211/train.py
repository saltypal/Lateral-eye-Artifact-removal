"""Train/evaluate the VMD mode-gated GAN on Klados (EEG-only inference).

  python train.py --data ~/.cache/eoggan/klados_k4 --input vmd --adv 0.05 --steps 1500 --out runs/x

--input vmd | filterbank | raw    (filterbank and raw are the controls VMD must beat)
--adv 0 gives the identical generator trained without the GAN (the adversarial ablation).
EOG is used only inside a training loss (target-relative EOG correlation); the generator
never sees it. The checkpoint is selected on validation SNR; test is scored once at the end.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt, welch

from model import ModeGatedGenerator, SpecDisc, WaveDisc, stft_loss

FRONTAL = [0, 1, 2, 3, 10, 11, 16]
NONFRONTAL = [i for i in range(19) if i not in FRONTAL]
FB_BANDS = [(0.5, 4), (4, 12), (12, 20), (20, 40)]  # matched to typical K=4 VMD centres


def filterbank(x):
    out = np.empty(x.shape[:2] + (len(FB_BANDS) + 1, x.shape[-1]), np.float32)
    for k, (lo, hi) in enumerate(FB_BANDS):
        sos = butter(4, [lo, hi], fs=200, btype="bandpass", output="sos")
        out[:, :, k] = sosfiltfilt(sos, x, axis=-1)
    out[:, :, -1] = x - out[:, :, :-1].sum(2)
    centres = np.broadcast_to(np.array([np.sqrt(lo * hi) for lo, hi in FB_BANDS] + [0.0],
                                       np.float32), x.shape[:2] + (len(FB_BANDS) + 1,))
    return out, np.ascontiguousarray(centres)


def load(path, split, mode, identity_n=None):
    z = np.load(Path(path) / f"{split}.npz")
    d = dict(dirty=z["dirty"], clean=z["clean"], eog=z["eog"])
    if mode == "vmd":
        d["streams"] = z["vmd"]
        cen = z["centres"]
        d["centres"] = np.concatenate([cen, np.zeros(cen.shape[:2] + (1,), np.float32)], 2)
        n = len(d["dirty"]) if identity_n is None else identity_n
        d["clean_streams"] = np.array(z["clean_vmd"][:n])
    elif mode == "filterbank":
        d["streams"], d["centres"] = filterbank(d["dirty"])
        n = len(d["dirty"]) if identity_n is None else identity_n
        d["clean_streams"], _ = filterbank(d["clean"][:n])
    else:
        d["streams"] = d["dirty"][:, :, None]
        d["centres"] = np.zeros(d["dirty"].shape[:2] + (1,), np.float32)
        n = len(d["dirty"]) if identity_n is None else identity_n
        d["clean_streams"] = d["clean"][:n, :, None]
    return d


def scale_of(x):  # shared RMS across electrodes keeps inter-electrode ratios
    return np.sqrt((x ** 2).mean((1, 2), keepdims=True)) + 1e-8


def snr(o, c):
    return float(10 * np.log10((c ** 2).sum() / ((o - c) ** 2).sum()))


def metrics(out, clean):
    o, c = out[..., -1024:].astype(np.float64), clean[..., -1024:].astype(np.float64)
    f, po = welch(o, 200, nperseg=256, axis=-1)
    _, pc = welch(c, 200, nperseg=256, axis=-1)
    cc = np.mean([np.corrcoef(o[i, j], c[i, j])[0, 1] for i in range(len(o)) for j in range(19)])
    return dict(
        snr_frontal=snr(o[:, FRONTAL], c[:, FRONTAL]),
        snr_nonfrontal=snr(o[:, NONFRONTAL], c[:, NONFRONTAL]),
        snr_whole=snr(o, c),
        rrmse_t=float(np.sqrt(((o - c) ** 2).sum()) / np.sqrt((c ** 2).sum())),
        rrmse_f=float(np.sqrt(((po - pc) ** 2).sum()) / np.sqrt((pc ** 2).sum())),
        cc=float(cc),
    )


@torch.no_grad()
def run(G, streams, centres, batch=12):
    outs = []
    for i in range(0, len(streams), batch):
        s = streams[i:i + batch]
        sc = scale_of(s.sum(2))
        o = G(torch.from_numpy(s / sc[:, :, None]).float(), torch.from_numpy(centres[i:i + batch]).float())
        outs.append(o["clean"].numpy() * sc)
    return np.concatenate(outs)


def evaluate(G, d):
    G.eval()
    m = metrics(run(G, d["streams"], d["centres"]), d["clean"])
    ident = run(G, d["clean_streams"], d["centres"][: len(d["clean_streams"])])
    c = d["clean"][: len(ident), :, -1024:]
    m["clean_input_change"] = float(np.sqrt(((ident[..., -1024:] - c) ** 2).sum() / (c ** 2).sum()))
    G.train()
    return m


def hinge_d(real, fake):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real, fake))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--input", default="vmd", choices=["vmd", "filterbank", "raw"])
    p.add_argument("--adv", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--warmup", type=float, default=0.3, help="fraction of steps before GAN loss")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--crop", type=int, default=768)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr = load(a.data, "train", a.input, identity_n=600)
    va, te = load(a.data, "val", a.input), load(a.data, "test", a.input)
    M = tr["streams"].shape[2]
    G = ModeGatedGenerator(modes=M, width=a.width)
    Dw, Ds = WaveDisc(), SpecDisc()
    optG = torch.optim.AdamW(G.parameters(), 1e-3, betas=(0.8, 0.99), weight_decay=1e-4)
    optD = torch.optim.AdamW(list(Dw.parameters()) + list(Ds.parameters()), 2e-4, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(optG, 1e-3, total_steps=a.steps)
    print("params G", sum(q.numel() for q in G.parameters()),
          "D", sum(q.numel() for q in Dw.parameters()) + sum(q.numel() for q in Ds.parameters()), flush=True)

    def batch():
        idx = rng.integers(0, len(tr["dirty"]), a.batch)
        st = rng.integers(0, tr["dirty"].shape[-1] - a.crop + 1)
        sl = slice(st, st + a.crop)
        s = tr["streams"][idx][..., sl]
        sc = scale_of(s.sum(2))
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v)).float()  # noqa: E731
        ident = rng.integers(0, len(tr["clean_streams"]), max(2, a.batch // 4))
        cs = tr["clean_streams"][ident][..., sl]
        csc = scale_of(cs.sum(2))
        return (t(s / sc[:, :, None]), t(tr["centres"][idx]), t(tr["clean"][idx][..., sl] / sc),
                t(tr["eog"][idx][..., sl]), t(cs / csc[:, :, None]), t(tr["centres"][ident]),
                t(tr["clean"][ident][..., sl] / csc))

    def corr(x, e):  # (B,C,T),(B,2,T) -> (B,C,2)
        x = x - x.mean(-1, keepdim=True)
        e = e - e.mean(-1, keepdim=True)
        return torch.einsum("bct,bat->bca", x, e) / (x.norm(dim=-1)[..., None] * e.norm(dim=-1)[:, None] + 1e-8)

    best, history, t0 = (-1e9, None, 0), [], time.time()
    for step in range(1, a.steps + 1):
        s, cen, y, e, cs, ccen, cy = batch()
        x = s.sum(2)
        o = G(s, cen)
        yhat = o["clean"]
        gan_on = a.adv > 0 and step > a.warmup * a.steps
        if gan_on:
            rw, _ = Dw(x, y)
            fw, _ = Dw(x, yhat.detach())
            rs, _ = Ds(x, y)
            fs, _ = Ds(x, yhat.detach())
            lossD = hinge_d(rw, fw) + hinge_d(rs, fs)
            optD.zero_grad()
            lossD.backward()
            optD.step()
        rec = F.l1_loss(yhat, y) / y.abs().mean()
        spec = stft_loss(yhat, y)
        # training-only EOG term: output may not correlate with true EOG more than clean EEG does
        ocular = F.relu(corr(yhat, e).abs() - corr(y, e).abs()).mean()
        ident = F.l1_loss(G(cs, ccen)["clean"], cy) / cy.abs().mean()
        lossG = rec + spec + 0.5 * ocular + 0.2 * ident + 0.01 * o["delta"].abs().mean()
        adv = torch.tensor(0.0)
        if gan_on:
            fw, ffw = Dw(x, yhat)
            fs, ffs = Ds(x, yhat)
            with torch.no_grad():
                _, rfw = Dw(x, y)
                _, rfs = Ds(x, y)
            adv = sum(-f.mean() for f in fw + fs)
            fm = sum(F.l1_loss(a_, b_) for a_, b_ in zip(ffw + ffs, rfw + rfs)) / len(ffw + ffs)
            lossG = lossG + a.adv * adv + 2 * a.adv * fm
        optG.zero_grad()
        lossG.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
        optG.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(G, va)
            rec_ = dict(step=step, t=round(time.time() - t0), rec=float(rec), spec=float(spec),
                        ocular=float(ocular), ident=float(ident), adv=float(adv), val=v)
            history.append(rec_)
            print(json.dumps(rec_), flush=True)
            if v["snr_whole"] > best[0]:
                best = (v["snr_whole"], {k: q.clone() for k, q in G.state_dict().items()}, step)
    G.load_state_dict(best[1])
    torch.save(dict(model=best[1], args=vars(a), modes=M), out / "generator.pt")
    final = dict(args=vars(a), best_step=best[2], val=evaluate(G, va), test=evaluate(G, te), history=history)
    (out / "result.json").write_text(json.dumps(final, indent=1))
    print("FINAL", json.dumps(dict(best_step=best[2], val=final["val"], test=final["test"])), flush=True)


if __name__ == "__main__":
    main()
