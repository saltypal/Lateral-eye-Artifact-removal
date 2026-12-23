"""Super Frontal v6 networks (ADR-005 §5.4, §7, §8) and the fixed removal formulas.

  frontal_pack   streams (vmdpy filters at the cached centres) and eye templates, computed on the GPU
  Detector       CNN-LSTM -> p(t) (input: VMD streams | raw | fixed filterbank)
  Generator      token encoder-decoder: 'unet' (A, main) or 'swin' (B, arm); heads rho (per channel, stream,
                 direction; averaged per eye event) and back trusts w_M, w_P
  remove         s_c = x_c - g * sum_k sum_d rho_ckd T_ckd ;  s_b = x_b + g w_R (ASR_b - x_b)
  CNNLSTMDenoiser  plain deep baseline (predicts the artefact of all channels)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common6 import BACK, FRONT, IDX, MIDDLE, NS, PAIR, POST, K, FS
from vmd_templates import torch_filters, torch_apply

NF, NB = len(FRONT), len(BACK)
FRONT_T = torch.tensor(FRONT)
BACK_T = torch.tensor(BACK)
IS_M = torch.tensor([r in MIDDLE for r in BACK])


def contrasts_t(x, mask):
    """x (B,19,T), mask (B,19) -> (B,3,T): F8-F7, F4-F3, mean(F present) - mean(P present)."""
    m = mask.float()
    f = x[:, FRONT] * m[:, FRONT, None]
    p = x[:, POST] * m[:, POST, None]
    mf = f.sum(1) / m[:, FRONT].sum(1, keepdim=True).clamp(min=1)
    mp = p.sum(1) / m[:, POST].sum(1, keepdim=True).clamp(min=1)
    return torch.stack([x[:, IDX["F8"]] - x[:, IDX["F7"]], x[:, IDX["F4"]] - x[:, IDX["F3"]], mf - mp], 1)


def frontal_pack(b, centres=None, need_templates=True):
    """b: batch dict (tensors on device). Returns streams (B,7,S,T), templates (B,7,S,2,T) or None, H."""
    x = b["x"][:, FRONT]
    c = b["centres"] if centres is None else centres
    H = torch_filters(c, x.shape[-1])
    st = torch_apply(x, H)                                                  # (B,7,S,T)
    tp = None
    if need_templates:
        eye = b["A"][:, FRONT, :, None] * b["e"][:, None]                   # (B,7,2,T)
        tp = torch_apply(eye, H)                                            # (B,7,S,2,T)
    return st, tp, H


def event_ids(g):
    """g (B,T) -> run index per sample (0 = no event, 1..R) and R."""
    on = g > 0
    start = on & ~F.pad(on, (1, 0))[:, :-1]
    ids = torch.cumsum(start.long(), -1) * on.long()
    return ids, int(ids.max().item()) if ids.numel() else 0


def event_mean(rho, g):
    """rho (B,C,J,T) -> same shape, constant within each eye event (mean over its samples); 1 outside events."""
    ids, R = event_ids(g)
    if R == 0:
        return torch.ones_like(rho)
    B, C, J, T = rho.shape
    idx = ids[:, None, None, :].expand(B, C, J, T)
    s = torch.zeros(B, C, J, R + 1, device=rho.device, dtype=rho.dtype).scatter_add_(-1, idx, rho)
    n = torch.zeros(B, 1, 1, R + 1, device=rho.device, dtype=rho.dtype).scatter_add_(
        -1, ids[:, None, None, :], torch.ones_like(g)[:, None, None, :])
    m = s / n.clamp(min=1)
    out = torch.gather(m, -1, idx)
    return torch.where(ids[:, None, None, :] > 0, out, torch.ones_like(rho))


def remove(b, rho, w, tp, g=None):
    """Fixed formulas. rho (B,7,S,2) per sample -> (B,7,S,2,T) after event averaging; w (B,2) = (w_M, w_P)."""
    g = b["g"] if g is None else g
    x = b["x"]
    B, _, S, D, T = tp.shape
    rbar = event_mean(rho.reshape(B, NF, S * D, T), g).reshape(B, NF, S, D, T)
    r = g[:, None, None, :] * (rbar * tp).sum(3)                            # (B,7,S,T) removal per stream
    out = x.clone()
    out[:, FRONT] = x[:, FRONT] - r.sum(2)
    wr = torch.where(IS_M.to(x.device)[None, :], w[:, :1], w[:, 1:2])       # (B,12)
    out[:, BACK] = x[:, BACK] + g[:, None, :] * wr[..., None] * (b["asr"][:, BACK] - x[:, BACK])
    return out * b["mask"][..., None].float(), r, rbar


def sf_gate(b, tp, g=None):
    """rho == 1, w == 1 (SF-Gate)."""
    B, _, S, D, T = tp.shape
    return remove(b, torch.ones(B, NF, S, D, T, device=tp.device), torch.ones(B, 2, device=tp.device), tp, g)


# ----------------------------------------------------------------------------- detector
class Detector(nn.Module):
    """CNN (3 blocks, 32 filters, k 7) -> BiLSTM(64) -> sigmoid per sample."""

    def __init__(self, mode="vmd", width=32):
        super().__init__()
        self.mode = mode
        cin = (NF * NS if mode in ("vmd", "fixed") else NF) + NF + 3
        layers = []
        for i in range(3):
            layers += [nn.Conv1d(cin if i == 0 else width, width, 7, padding=3), nn.BatchNorm1d(width), nn.GELU()]
        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(width, 64, batch_first=True, bidirectional=True)
        self.out = nn.Linear(128, 1)
        self.register_buffer("fixed_centres", torch.zeros(NF, K))

    def features(self, b):
        sc = b["scale"][:, None, None]
        m = b["mask"][:, FRONT].float()
        if self.mode == "raw":
            z = b["x"][:, FRONT] / sc
        else:
            c = self.fixed_centres[None].expand(len(b["x"]), -1, -1) if self.mode == "fixed" else b["centres"]
            st, _, _ = frontal_pack(b, centres=c, need_templates=False)
            z = st.flatten(1, 2) / sc
        T = z.shape[-1]
        return torch.cat([z, m[..., None].expand(-1, -1, T), contrasts_t(b["x"], b["mask"]) / sc], 1)

    def forward(self, b):
        h = self.cnn(self.features(b)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.out(h).squeeze(-1)                                      # logits (B,T)


# ----------------------------------------------------------------------------- generator blocks
class CB(nn.Module):
    def __init__(self, ci, co, d=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ci, co, 7, padding=3 * d, dilation=d), nn.GroupNorm(4, co), nn.GELU(),
                                 nn.Conv1d(co, co, 7, padding=3 * d, dilation=d), nn.GroupNorm(4, co), nn.GELU())
        self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class TokenMix(nn.Module):
    """Cross-token attention at every time step (F7 sees F8, front sees back)."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.att = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, h, n):                 # h (B*n, C, T)
        BN, C, T = h.shape
        z = h.view(BN // n, n, C, T).permute(0, 3, 1, 2).reshape(-1, n, C)
        y = self.norm(z)
        z = z + self.att(y, y, y, need_weights=False)[0]
        return z.view(BN // n, T, n, C).permute(0, 2, 3, 1).reshape(BN, C, T)


class TokenEmbed(nn.Module):
    """Per-type input projection + FiLM (centres, channel id, lateral pair, side, presence)."""

    def __init__(self, w):
        super().__init__()
        self.inF = nn.Conv1d(NS + 2 * NS, w, 7, padding=3)
        self.inB = nn.Conv1d(2, w, 7, padding=3)
        self.inG = nn.Conv1d(6, w, 7, padding=3)
        self.filmF = nn.Sequential(nn.Linear(K + NF + 6 + 1, 64), nn.GELU(), nn.Linear(64, 2 * w))
        self.filmB = nn.Sequential(nn.Linear(NB + 1, 64), nn.GELU(), nn.Linear(64, 2 * w))
        pair = torch.zeros(NF, 4 + 2)
        for j, r in enumerate(FRONT):
            pid, side = PAIR[r]
            pair[j, pid] = 1
            pair[j, 4 + (side > 0)] = float(side != 0)
        self.register_buffer("pair", pair)

    def forward(self, b, st, tp):
        B, _, S, T = st.shape
        sc = b["scale"][:, None, None, None]
        m = b["mask"].float()
        zF = torch.cat([st, tp.flatten(2, 3)], 2) / sc                    # (B,7,15,T)
        hF = self.inF(zF.flatten(0, 1)).view(B, NF, -1, T)
        idF = torch.eye(NF, device=st.device)[None].expand(B, -1, -1)
        fF = torch.cat([b["centres"] * 10, idF, self.pair[None].expand(B, -1, -1), m[:, FRONT, None]], -1)
        ga, be = self.filmF(fF).chunk(2, -1)
        hF = hF * (1 + ga[..., None]) + be[..., None]
        zB = torch.stack([b["x"][:, BACK], b["asr"][:, BACK]], 2) / sc     # (B,12,2,T)
        hB = self.inB(zB.flatten(0, 1)).view(B, NB, -1, T)
        idB = torch.eye(NB, device=st.device)[None].expand(B, -1, -1)
        ga, be = self.filmB(torch.cat([idB, m[:, BACK, None]], -1)).chunk(2, -1)
        hB = hB * (1 + ga[..., None]) + be[..., None]
        zG = torch.cat([b["e"] / b["scale"][:, None, None], b["g"][:, None], contrasts_t(b["x"], b["mask"]) /
                        b["scale"][:, None, None]], 1)
        hG = self.inG(zG)[:, None]
        return torch.cat([hF, hB, hG], 1)                                    # (B, 20, w, T)


class UNetCore(nn.Module):
    def __init__(self, w=32, n=NF + NB + 1):
        super().__init__()
        ws = [w, 2 * w, 3 * w, 4 * w]
        self.n = n
        self.enc = nn.ModuleList([CB(ws[i], ws[i]) for i in range(3)])
        self.down = nn.ModuleList([nn.Conv1d(ws[i], ws[i + 1], 4, stride=2, padding=1) for i in range(3)])
        self.mix = nn.ModuleList([TokenMix(ws[i + 1]) for i in range(3)])
        self.mid = nn.Sequential(CB(ws[3], ws[3], 2), CB(ws[3], ws[3], 4), CB(ws[3], ws[3], 8))
        self.up = nn.ModuleList([nn.ConvTranspose1d(ws[i + 1], ws[i], 4, stride=2, padding=1) for i in range(3)])
        self.dec = nn.ModuleList([CB(2 * ws[i], ws[i]) for i in range(3)])

    def forward(self, h):                    # h (B*n, w, T), T divisible by 8
        skips = []
        for i in range(3):
            h = self.enc[i](h); skips.append(h)
            h = self.mix[i](self.down[i](h), self.n)
        h = self.mid(h)
        for i in reversed(range(3)):
            h = self.dec[i](torch.cat([self.up[i](h), skips[i]], 1))
        return h


class SwinBlock(nn.Module):
    def __init__(self, c, win=32, shift=0, heads=4):
        super().__init__()
        self.win, self.shift = win, shift
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.att = nn.MultiheadAttention(c, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, z):                    # z (N, L, C), L divisible by win
        N, L, C = z.shape
        y = torch.roll(self.n1(z), -self.shift, 1) if self.shift else self.n1(z)
        y = y.reshape(N * L // self.win, self.win, C)
        y = self.att(y, y, y, need_weights=False)[0].reshape(N, L, C)
        if self.shift:
            y = torch.roll(y, self.shift, 1)
        z = z + y
        return z + self.mlp(self.n2(z))


class SwinCore(nn.Module):
    """Swin-1D U-Net: patch 8 (40 ms), window 32 patches, shifted windows every 2nd block, 3 stages x 2 blocks."""

    def __init__(self, w=32, d=56, n=NF + NB + 1, patch=8, win=32):
        super().__init__()
        self.n, self.patch, self.win = n, patch, win
        ds = [d, 2 * d, 3 * d]
        self.embed = nn.Conv1d(w, ds[0], patch, stride=patch)
        self.stages = nn.ModuleList([nn.ModuleList([SwinBlock(c, win, 0), SwinBlock(c, win, win // 2)]) for c in ds])
        self.mix = nn.ModuleList([TokenMix(c) for c in ds])
        self.merge = nn.ModuleList([nn.Linear(2 * ds[i], ds[i + 1]) for i in range(2)])
        self.expand = nn.ModuleList([nn.Linear(ds[i + 1], 2 * ds[i]) for i in range(2)])
        self.fuse = nn.ModuleList([nn.Linear(2 * ds[i], ds[i]) for i in range(2)])
        self.unpatch = nn.ConvTranspose1d(ds[0], w, patch, stride=patch)
        self.out = CB(2 * w, w)

    def _stage(self, i, z):                 # z (N, L, C)
        L = z.shape[1]
        pad = (-L) % self.win
        z = F.pad(z, (0, 0, 0, pad))
        for blk in self.stages[i]:
            z = blk(z)
        z = z[:, :L]
        return self.mix[i](z.transpose(1, 2), self.n).transpose(1, 2)

    def forward(self, h):                    # h (B*n, w, T)
        z = self.embed(h).transpose(1, 2)    # (N, T/8, d)
        skips = []
        for i in range(3):
            z = self._stage(i, z)
            if i < 2:
                skips.append(z)
                N, L, C = z.shape
                z = self.merge[i](F.pad(z, (0, 0, 0, L % 2)).reshape(N, -1, 2 * C))
        for i in reversed(range(2)):
            N, L, C = z.shape
            z = self.expand[i](z).reshape(N, 2 * L, -1)[:, : skips[i].shape[1]]
            z = self.fuse[i](torch.cat([z, skips[i]], -1))
        y = self.unpatch(z.transpose(1, 2))[..., : h.shape[-1]]
        return self.out(torch.cat([y, h], 1))


class Generator(nn.Module):
    def __init__(self, arch="unet", w=32):
        super().__init__()
        self.embed = TokenEmbed(w)
        self.core = UNetCore(w) if arch == "unet" else SwinCore(w)
        self.headF = nn.Conv1d(w, NS * 2, 1)
        self.headB = nn.Conv1d(w, 1, 1)
        nn.init.zeros_(self.headF.weight); nn.init.zeros_(self.headF.bias)          # start at rho = 1 (SF-Gate)
        nn.init.zeros_(self.headB.weight); nn.init.constant_(self.headB.bias, 2.0)  # start at w ~ 0.88

    def forward(self, b, st, tp):
        B, _, S, T = st.shape
        h = self.embed(b, st, tp)                                            # (B,20,w,T)
        n = h.shape[1]
        h = self.core(h.flatten(0, 1)).view(B, n, -1, T)
        rho = 2 * torch.sigmoid(self.headF(h[:, :NF].flatten(0, 1))).view(B, NF, S, 2, T)
        lb = self.headB(h[:, NF:NF + NB].flatten(0, 1)).view(B, NB, T).mean(-1)
        m = b["mask"][:, BACK].float()
        im = IS_M.to(st.device)[None].float()
        wM = (lb * m * im).sum(1) / (m * im).sum(1).clamp(min=1)
        wP = (lb * m * (1 - im)).sum(1) / (m * (1 - im)).sum(1).clamp(min=1)
        return rho, torch.sigmoid(torch.stack([wM, wP], 1))


class CNNLSTMDenoiser(nn.Module):
    """Plain deep baseline: all 19 channels in, artefact of all channels out (s_hat = x - f(x))."""

    def __init__(self, width=64):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(19 + 19, width, 7, padding=3), nn.GELU(),
                                 nn.Conv1d(width, width, 7, padding=3), nn.GELU(),
                                 nn.Conv1d(width, width, 7, padding=3), nn.GELU())
        self.lstm = nn.LSTM(width, 128, batch_first=True, bidirectional=True)
        self.out = nn.Conv1d(256, 19, 1)

    def forward(self, b):
        sc = b["scale"][:, None, None]
        m = b["mask"].float()[..., None]
        z = torch.cat([b["x"] / sc, m.expand_as(b["x"])], 1)
        h, _ = self.lstm(self.cnn(z).transpose(1, 2))
        a = self.out(h.transpose(1, 2)) * sc
        return (b["x"] - a) * m


def n_params(m):
    return sum(p.numel() for p in m.parameters())
