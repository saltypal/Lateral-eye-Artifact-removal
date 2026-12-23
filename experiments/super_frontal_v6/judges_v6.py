"""The two judges of the Super Frontal GAN (ADR-005 §9). Training only.

D_eog  (HEOG/VEOG judge): 1-D CNN regressor, 5 frontal channels (F3 F4 F7 F8 Fz) -> 2 eye signals, 2 s crops.
       Trained on cleaned eye-event crops and raw calm crops. Generator loss in explained-power units:
       EP = var(EOG) - MSE;  L_eog = max(0, EP(s_hat, events) - EP(x, calm)) / var(EOG, events).
D_calm (CNN-LSTM judge): candidate + one calm reference crop of the same person; waveform view (CNN -> BiLSTM)
       and log-spectrogram view; spectral norm on conv/linear layers; hinge loss + R1 on real crops.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as SN

from common6 import FRONT5

CROP = 400


class DEog(nn.Module):
    def __init__(self, w=48):
        super().__init__()
        layers, ci = [], len(FRONT5)
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(ci, w, 7, padding=3 * d, dilation=d), nn.GELU()]
            ci = w
        self.net = nn.Sequential(*layers, nn.Conv1d(w, 2, 1))

    def forward(self, z):                    # z (B,5,L) already scaled
        return self.net(z)


class DCalm(nn.Module):
    def __init__(self, w=48):
        super().__init__()
        c = 2 * len(FRONT5)
        self.wave = nn.Sequential(SN(nn.Conv1d(c, w, 7, stride=2, padding=3)), nn.LeakyReLU(0.2),
                                  SN(nn.Conv1d(w, w, 7, stride=2, padding=3)), nn.LeakyReLU(0.2),
                                  SN(nn.Conv1d(w, w, 7, stride=2, padding=3)), nn.LeakyReLU(0.2))
        self.lstm = nn.LSTM(w, 32, batch_first=True, bidirectional=True)
        self.nfft = 64
        self.spec = nn.Sequential(SN(nn.Conv1d(c * (self.nfft // 2 + 1), w, 3, padding=1)), nn.LeakyReLU(0.2),
                                  SN(nn.Conv1d(w, w, 3, padding=1)), nn.LeakyReLU(0.2))
        self.out = SN(nn.Linear(64 + w, 1))

    def forward(self, cand, ref):            # (B,5,L) each, scaled
        z = torch.cat([cand, ref], 1)
        h, _ = self.lstm(self.wave(z).transpose(1, 2))
        hw = h.mean(1)
        B, C, L = z.shape
        S = torch.stft(z.reshape(B * C, L), self.nfft, hop_length=16, window=torch.hann_window(self.nfft, device=z.device),
                       return_complex=True).abs()
        S = torch.log(S ** 2 + 1e-6).reshape(B, C * (self.nfft // 2 + 1), -1)
        hs = self.spec(S).mean(-1)
        return self.out(torch.cat([hw, hs], 1)).squeeze(-1)


def crop_at(x, centres, L=CROP):
    """x (B,C,T), centres (B,) sample index -> (B,C,L) crops clipped inside the window."""
    T = x.shape[-1]
    st = (centres - L // 2).clamp(0, T - L)
    idx = st[:, None] + torch.arange(L, device=x.device)[None]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def pick(mask, rng, fallback_any=True):
    """mask (B,T) bool tensor -> one random True index per row (random index if none)."""
    m = mask.cpu().numpy()
    out = []
    for row in m:
        w = np.where(row)[0]
        out.append(int(rng.choice(w)) if len(w) else int(rng.integers(len(row))))
    return torch.tensor(out, device=mask.device)


def ep(pred, tgt):
    """explained power (pooled): var(tgt) - MSE(pred, tgt)."""
    return tgt.var() - F.mse_loss(pred, tgt)


def l_eog(D, s_ev, t_ev, x_calm, t_calm):
    """Generator loss from the HEOG/VEOG judge (calm floor from raw calm crops, no gradient)."""
    with torch.no_grad():
        floor = ep(D(x_calm), t_calm) if x_calm is not None and len(x_calm) else torch.zeros((), device=s_ev.device)
    return F.relu(ep(D(s_ev), t_ev) - floor) / (t_ev.var() + 1e-6)


def r1(D, real, ref, gamma=1.0):
    real = real.detach().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):   # CuDNN LSTM has no double backward
        out = D(real, ref)
    g, = torch.autograd.grad(out.sum(), real, create_graph=True)
    return gamma * 0.5 * g.pow(2).flatten(1).sum(1).mean()
