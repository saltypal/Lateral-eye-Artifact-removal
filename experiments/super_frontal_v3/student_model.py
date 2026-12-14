"""Super Frontal GAN student (v3): mode-gated generator with teacher inputs, gate, and two
unconditional discriminators (clean realism, artifact realism).

Generator input, per window (all amplitudes divided by the window's RMS):
  streams  (B, C, 5, T)  VMD modes 1-4 + remainder of the contaminated EEG
  hint     (B, C, 2, T)  teacher (VMD-RASR) removal in modes 1-2 (zeros = no teacher)
  kappa    (B, C, T)     teacher confidence in [0, 1]
  mask     (B, C)        channel available (1) / missing (0)
  centres  (B, C, 5)     mode centre frequencies in Hz (remainder 0)
Output:
  artifact A = sum_k (1 - M_k) * u_k + sum_k delta_k     (zero on missing channels)
  clean    y = x - g * A,   g(t) in [0,1] a contamination gate shared by all channels
Masks start at "keep" (sigmoid(4) = 0.98) and delta at 0, so an untrained model is ~identity.
EOG never enters the model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm as SN

N_STREAMS, N_HINT = 5, 2


class Res(nn.Module):
    def __init__(self, ch, dil, k=7):
        super().__init__()
        self.a = nn.Conv1d(ch, ch, k, padding=dil * (k // 2), dilation=dil)
        self.b = nn.Conv1d(ch, ch, k, padding=dil * (k // 2), dilation=dil)
        self.n = nn.GroupNorm(8, ch)

    def forward(self, x):
        return x + self.b(F.gelu(self.n(self.a(F.gelu(x)))))


class MultiScaleIn(nn.Module):
    """Parallel 3/7/15-sample spatial-temporal input convolutions (blinks fast, saccades slow)."""

    def __init__(self, cin, w):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(cin, w, k, padding=k // 2) for k in (3, 7, 15)])
        self.mix = nn.Conv1d(3 * w, w, 1)

    def forward(self, x):
        return self.mix(torch.cat([F.gelu(c(x)) for c in self.convs], 1))


class WindowAttention(nn.Module):
    """Self-attention inside non-overlapping windows of `win` steps (local-global context)."""

    def __init__(self, ch, win=64, heads=4):
        super().__init__()
        self.win = win
        self.norm = nn.LayerNorm(ch)
        self.att = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))

    def forward(self, x):                      # (B, ch, L)
        B, ch, L = x.shape
        pad = (-L) % self.win
        h = F.pad(x, (0, pad)).transpose(1, 2)  # (B, L', ch)
        n = h.shape[1] // self.win
        w = h.reshape(B * n, self.win, ch)
        q = self.norm(w)
        w = w + self.att(q, q, q, need_weights=False)[0]
        w = w + self.ff(w)
        return w.reshape(B, n * self.win, ch)[:, :L].transpose(1, 2)


class SFStudent(nn.Module):
    def __init__(self, channels=19, width=32, attn_window=64):
        super().__init__()
        C, W, M = channels, width, N_STREAMS
        self.C, self.M = C, M
        self.mode_emb = nn.Embedding(M, 16)
        self.film = nn.Sequential(nn.Linear(17, 64), nn.GELU(), nn.Linear(64, 2 * W))
        self.inp = MultiScaleIn(4 * C, W)       # [u_k, hint_k, kappa, mask] per mode
        self.enc1 = nn.Sequential(Res(W, 1), Res(W, 2))
        self.down1 = nn.Conv1d(W, 2 * W, 4, 2, 1)
        self.enc2 = nn.Sequential(Res(2 * W, 1), Res(2 * W, 2))
        self.down2 = nn.Conv1d(2 * W, 2 * W, 4, 2, 1)
        self.fuse = nn.Conv1d(M * 2 * W, 4 * W, 1)
        self.ctx = nn.Sequential(*[Res(4 * W, d) for d in (1, 2, 4, 8, 16)])
        self.attn = WindowAttention(4 * W, attn_window)
        self.unfuse = nn.Conv1d(4 * W, 2 * W, 1)
        self.up2 = nn.ConvTranspose1d(4 * W, 2 * W, 4, 2, 1)
        self.dec2 = nn.Sequential(nn.Conv1d(4 * W, 2 * W, 1), Res(2 * W, 1))
        self.up1 = nn.ConvTranspose1d(2 * W, W, 4, 2, 1)
        self.dec1 = nn.Sequential(nn.Conv1d(2 * W, W, 1), Res(W, 1))
        self.mask_head = nn.Conv1d(W, C, 1)
        self.delta_head = nn.Conv1d(W, C, 1)
        self.gate_head = nn.Conv1d(4 * W, 1, 1)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.constant_(self.mask_head.bias, 4.0)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, 2.0)

    def forward(self, streams, hint, kappa, mask, centres):
        B, C, M, T = streams.shape
        if T % 4:
            raise ValueError("window length must be a multiple of 4")
        m = mask[:, :, None]                                        # (B, C, 1)
        hint_full = torch.zeros_like(streams)
        hint_full[:, :, :N_HINT] = hint
        per_mode = torch.stack([streams, hint_full,
                                kappa[:, :, None].expand(-1, -1, M, -1),
                                m[..., None].expand(-1, -1, M, T)], 2)   # (B, C, 4, M, T)
        z = (per_mode * m[:, :, None, None]).permute(0, 3, 2, 1, 4).reshape(B * M, 4 * C, T)
        avail = mask.sum(1, keepdim=True).clamp_min(1)
        logf = torch.log1p((centres * m).sum(1) / avail).reshape(B * M, 1)
        ids = torch.arange(M, device=z.device).repeat(B)
        gamma, beta = self.film(torch.cat([self.mode_emb(ids), logf], 1)).chunk(2, 1)
        h0 = self.enc1(self.inp(z) * (1 + gamma[..., None]) + beta[..., None])
        h1 = self.enc2(self.down1(h0))
        h2 = self.down2(h1)                                         # (B*M, 2W, T/4)
        fused = self.attn(self.ctx(self.fuse(h2.reshape(B, M * h2.shape[1], -1))))
        gate = torch.sigmoid(F.interpolate(self.gate_head(fused), size=T, mode="linear",
                                           align_corners=False))   # (B, 1, T)
        back = self.unfuse(fused).repeat_interleave(M, 0)
        h = torch.cat([h2, back], 1)
        h = self.dec2(torch.cat([self.up2(h), h1], 1))
        h = self.dec1(torch.cat([self.up1(h), h0], 1))
        masks = torch.sigmoid(self.mask_head(h)).reshape(B, M, C, T).permute(0, 2, 1, 3)
        delta = self.delta_head(h).reshape(B, M, C, T).permute(0, 2, 1, 3)
        per_stream = (1 - masks) * streams                          # (B, C, M, T)
        artifact = (per_stream + delta).sum(2) * m                  # zero on missing channels
        removal = gate * artifact
        clean = streams.sum(2) - removal
        return dict(clean=clean, removal=removal, artifact=artifact, gate=gate[:, 0],
                    masks=masks, delta=delta, per_stream=gate[:, :, None] * per_stream * m[..., None])


class WaveD(nn.Module):
    """Unconditional multi-scale waveform discriminator (spectral norm, PatchGAN)."""

    def __init__(self, channels=19, width=48, scales=3):
        super().__init__()
        self.nets = nn.ModuleList()
        for _ in range(scales):
            self.nets.append(nn.ModuleList([
                SN(nn.Conv1d(channels, width, 15, padding=7)),
                SN(nn.Conv1d(width, width, 41, stride=4, padding=20, groups=4)),
                SN(nn.Conv1d(width, 2 * width, 41, stride=4, padding=20, groups=8)),
                SN(nn.Conv1d(2 * width, 2 * width, 5, padding=2)),
                SN(nn.Conv1d(2 * width, 1, 3, padding=1)),
            ]))

    def forward(self, x):
        outs, feats = [], []
        for i, net in enumerate(self.nets):
            y = F.avg_pool1d(x, 2 ** i) if i else x
            for j, layer in enumerate(net):
                y = layer(y)
                if j < len(net) - 1:
                    y = F.leaky_relu(y, 0.2)
                    feats.append(y)
            outs.append(y)
        return outs, feats


class SpecD(nn.Module):
    """Unconditional log-STFT discriminator."""

    def __init__(self, channels=19, width=32, n_fft=128, hop=32):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.net = nn.ModuleList([
            SN(nn.Conv2d(channels, width, 3, padding=1)),
            SN(nn.Conv2d(width, width, 3, stride=(2, 1), padding=1)),
            SN(nn.Conv2d(width, width, 3, stride=(2, 2), padding=1)),
            SN(nn.Conv2d(width, 1, 3, padding=1)),
        ])

    def forward(self, x):
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T).float(), self.n_fft, self.hop,
                       window=torch.hann_window(self.n_fft, device=x.device), return_complex=True)
        y = torch.log1p(s.abs()).reshape(B, C, *s.shape[-2:])
        feats = []
        for j, layer in enumerate(self.net):
            y = layer(y)
            if j < len(self.net) - 1:
                y = F.leaky_relu(y, 0.2)
                feats.append(y)
        return [y], feats


class DPair(nn.Module):
    """Waveform + spectral discriminator judged together."""

    def __init__(self, channels=19):
        super().__init__()
        self.w, self.s = WaveD(channels), SpecD(channels)

    def forward(self, x):
        ow, fw = self.w(x)
        os_, fs = self.s(x)
        return ow + os_, fw + fs


def stft_loss(a, b, ffts=(64, 128, 256)):
    loss = 0.0
    B, C, T = a.shape
    for n in ffts:
        w = torch.hann_window(n, device=a.device)
        A = torch.stft(a.reshape(B * C, T), n, n // 4, window=w, return_complex=True).abs()
        Bm = torch.stft(b.reshape(B * C, T), n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (A - Bm).norm() / Bm.norm().clamp_min(1e-8) + F.l1_loss(torch.log1p(A), torch.log1p(Bm))
    return loss / len(ffts)


BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40))


def band_loss(yhat, y, fs=200):
    """Band-normalised waveform loss: each band's error relative to its own energy, so the
    low-energy alpha/beta bands count as much as the large delta band."""
    T = y.shape[-1]
    f = torch.fft.rfftfreq(T, 1 / fs).to(y.device)
    E, Y = torch.fft.rfft(yhat - y), torch.fft.rfft(y)
    total = (Y.abs() ** 2).sum(-1)
    loss = 0.0
    for lo, hi in BANDS:
        k = (f >= lo) & (f < hi)
        num = (E[..., k].abs() ** 2).sum(-1)
        den = torch.maximum((Y[..., k].abs() ** 2).sum(-1), 0.01 * total) + 1e-8
        loss = loss + (num / den).mean()
    return loss / len(BANDS)


def hinge_d(real, fake):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real, fake))


def corr(x, e):
    x = x - x.mean(-1, keepdim=True)
    e = e - e.mean(-1, keepdim=True)
    return torch.einsum("bct,bat->bca", x, e) / (x.norm(dim=-1)[..., None] * e.norm(dim=-1)[:, None] + 1e-8)
