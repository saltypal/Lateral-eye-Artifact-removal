"""VMD mode-gated GAN (working name: Salty Eye GAN).

Generator input: VMD streams of the contaminated EEG only, shape (B, C=19, M=K+1, T),
plus each mode's centre frequency. No EOG input, no EOG-estimation head.

For every electrode, mode and sample, the generator predicts how much of that VMD mode
is ocular (soft mask) plus a small correction for content that shares a mode with
neural activity:
    artifact_m = (1 - mask_m) * S_m + delta_m,    clean_hat = x - sum_m artifact_m
The decomposition is therefore part of the operator itself, not a side feature.

Three structural choices make the generator suited to ocular artifacts:
1. a mode-wise spatial encoder (shared weights, FiLM-conditioned on centre frequency)
   learns each mode's spatial topography, because ocular fields share one frontal-dominant
   topography across electrodes;
2. cross-mode temporal fusion with long dilations, because saccade steps and blinks last
   100 ms to 1 s and spread over several low modes;
3. masks start near 1 (keep everything), so the default behaviour is preservation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm as SN


class Res(nn.Module):
    def __init__(self, ch, dil, k=7):
        super().__init__()
        self.a = nn.Conv1d(ch, ch, k, padding=dil * (k // 2), dilation=dil)
        self.b = nn.Conv1d(ch, ch, k, padding=dil * (k // 2), dilation=dil)
        self.n = nn.GroupNorm(8, ch)

    def forward(self, x):
        return x + self.b(F.gelu(self.n(self.a(F.gelu(x)))))


class ModeGatedGenerator(nn.Module):
    def __init__(self, channels=19, modes=5, width=32, use_mask=True):
        super().__init__()
        self.C, self.M, self.use_mask = channels, modes, use_mask
        W = width
        # mode identity + log centre frequency -> FiLM
        self.mode_emb = nn.Embedding(modes, 16)
        self.film = nn.Sequential(nn.Linear(17, 64), nn.GELU(), nn.Linear(64, 2 * W))
        self.inp = nn.Conv1d(channels, W, 7, padding=3)  # spatial mixing per mode
        self.enc1 = nn.Sequential(Res(W, 1), Res(W, 2))
        self.down1 = nn.Conv1d(W, 2 * W, 4, 2, 1)
        self.enc2 = nn.Sequential(Res(2 * W, 1), Res(2 * W, 2))
        self.down2 = nn.Conv1d(2 * W, 2 * W, 4, 2, 1)
        # cross-mode fusion at T/4 with long temporal context
        self.fuse = nn.Conv1d(modes * 2 * W, 4 * W, 1)
        self.ctx = nn.Sequential(*[Res(4 * W, d) for d in (1, 2, 4, 8, 16)])
        self.unfuse = nn.Conv1d(4 * W, 2 * W, 1)
        # per-mode decoder (shared weights)
        self.up2 = nn.ConvTranspose1d(4 * W, 2 * W, 4, 2, 1)
        self.dec2 = nn.Sequential(nn.Conv1d(4 * W, 2 * W, 1), Res(2 * W, 1))
        self.up1 = nn.ConvTranspose1d(2 * W, W, 4, 2, 1)
        self.dec1 = nn.Sequential(nn.Conv1d(2 * W, W, 1), Res(W, 1))
        self.mask_head = nn.Conv1d(W, channels, 1)
        self.delta_head = nn.Conv1d(W, channels, 1)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.constant_(self.mask_head.bias, 4.0)  # sigmoid(4)=0.98: start by keeping
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, streams, centres_hz):
        """streams (B,C,M,T) normalised; centres_hz (B,C,M) (remainder given 0)."""
        B, C, M, T = streams.shape
        z = streams.permute(0, 2, 1, 3).reshape(B * M, C, T)
        logf = torch.log1p(centres_hz.mean(1)).reshape(B * M, 1)  # mean over electrodes
        ids = torch.arange(M, device=z.device).repeat(B)
        gamma, beta = self.film(torch.cat([self.mode_emb(ids), logf], 1)).chunk(2, 1)
        h0 = self.inp(z) * (1 + gamma[..., None]) + beta[..., None]
        h0 = self.enc1(h0)
        h1 = self.enc2(self.down1(h0))
        h2 = self.down2(h1)  # (B*M, 2W, T/4)
        fused = self.ctx(self.fuse(h2.reshape(B, M * h2.shape[1], -1)))
        back = self.unfuse(fused).repeat_interleave(M, 0)  # broadcast context to each mode
        h = torch.cat([h2, back], 1)
        h = self.dec2(torch.cat([self.up2(h), h1], 1))
        h = self.dec1(torch.cat([self.up1(h), h0], 1))
        mask = torch.sigmoid(self.mask_head(h)).reshape(B, M, C, T).permute(0, 2, 1, 3)
        delta = self.delta_head(h).reshape(B, M, C, T).permute(0, 2, 1, 3)
        if not self.use_mask:
            mask = torch.ones_like(mask)
        artifact = ((1 - mask) * streams + delta).sum(2)
        clean = streams.sum(2) - artifact
        return dict(clean=clean, artifact=artifact, mask=mask, delta=delta)


class WaveDisc(nn.Module):
    """Conditional multi-scale waveform discriminator (PatchGAN, spectral norm)."""

    def __init__(self, channels=19, width=48, scales=3):
        super().__init__()
        self.nets = nn.ModuleList()
        for _ in range(scales):
            self.nets.append(nn.ModuleList([
                SN(nn.Conv1d(2 * channels, width, 15, padding=7)),
                SN(nn.Conv1d(width, width, 41, stride=4, padding=20, groups=4)),
                SN(nn.Conv1d(width, 2 * width, 41, stride=4, padding=20, groups=8)),
                SN(nn.Conv1d(2 * width, 2 * width, 5, padding=2)),
                SN(nn.Conv1d(2 * width, 1, 3, padding=1)),
            ]))

    def forward(self, cond, x):
        h = torch.cat([cond, x], 1)
        outs, feats = [], []
        for i, net in enumerate(self.nets):
            y = F.avg_pool1d(h, 2 ** i) if i else h
            for j, layer in enumerate(net):
                y = layer(y)
                if j < len(net) - 1:
                    y = F.leaky_relu(y, 0.2)
                    feats.append(y)
            outs.append(y)
        return outs, feats


class SpecDisc(nn.Module):
    """Conditional log-STFT discriminator: judges spectral realism per electrode."""

    def __init__(self, channels=19, width=32, n_fft=128, hop=32):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.net = nn.ModuleList([
            SN(nn.Conv2d(2 * channels, width, 3, padding=1)),
            SN(nn.Conv2d(width, width, 3, stride=(2, 1), padding=1)),
            SN(nn.Conv2d(width, width, 3, stride=(2, 2), padding=1)),
            SN(nn.Conv2d(width, 1, 3, padding=1)),
        ])

    def spec(self, x):
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), self.n_fft, self.hop,
                       window=torch.hann_window(self.n_fft, device=x.device), return_complex=True)
        s = torch.log1p(s.abs())
        return s.reshape(B, C, *s.shape[-2:])

    def forward(self, cond, x):
        y = torch.cat([self.spec(cond), self.spec(x)], 1)
        feats = []
        for j, layer in enumerate(self.net):
            y = layer(y)
            if j < len(self.net) - 1:
                y = F.leaky_relu(y, 0.2)
                feats.append(y)
        return [y], feats


def stft_loss(a, b, ffts=(64, 128, 256)):
    loss = 0.0
    B, C, T = a.shape
    for n in ffts:
        w = torch.hann_window(n, device=a.device)
        A = torch.stft(a.reshape(B * C, T), n, n // 4, window=w, return_complex=True).abs()
        Bm = torch.stft(b.reshape(B * C, T), n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (A - Bm).norm() / Bm.norm().clamp_min(1e-8) + F.l1_loss(
            torch.log1p(A), torch.log1p(Bm))
    return loss / len(ffts)
