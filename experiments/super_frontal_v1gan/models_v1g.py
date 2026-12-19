"""Super Frontal V1-GAN networks.

Detector    CNN-LSTM, EEG only: 7 frontal slots of one window -> probability that an eye artifact is present.
Generator   CNN-BiLSTM "mode gate" network, EEG only, shared over the 7 frontal channels. Per channel it reads the
            VMD streams (K modes + remainder), the channel itself and two frontal context signals (mean frontal,
            F8 - F7 for lateral direction) and outputs a gate m_k(t) in [0, 1] for every stream and sample.
            artifact = sum_k m_k(t) u_k(t);  clean = x - artifact.  (m = 0 everywhere returns the input exactly.)
MLPGate     the faculty V1 head size (17 -> 48 -> 32 -> K+1, ~2.6 k parameters), EEG-only re-implementation:
            one constant gain in [0, 1] per stream and window, from 17 hand-made features.
Judges      three discriminators with one goal (is this clean frontal EEG?): waveform, slow (x4 down-sampled)
            waveform, and log-spectrogram. Hinge loss, spectral normalisation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as SN

from common_v1g import F7, F8


def context(x, mask):
    """x (B,7,T), mask (B,7) -> (B,2,T): mean of present frontal channels and F8 - F7."""
    m = mask.float()[..., None]
    mean = (x * m).sum(1) / m.sum(1).clamp_min(1)
    lat = (x[:, F8] - x[:, F7]) * (mask[:, F7] & mask[:, F8]).float()[:, None]
    return torch.stack([mean, lat], 1)


class Detector(nn.Module):
    def __init__(self, w=32, h=64):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv1d(i, o, 7, 2, 3), nn.BatchNorm1d(o), nn.GELU())  # noqa: E731
        self.cnn = nn.Sequential(blk(16, w), blk(w, 2 * w), blk(2 * w, 2 * w))
        self.lstm = nn.LSTM(2 * w, h, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(4 * h, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, mask):
        """x (B,7,T) already divided by the recording scale."""
        inp = torch.cat([x * mask.float()[..., None], context(x, mask), mask.float()[..., None].expand(-1, -1, x.shape[-1])], 1)
        z = self.cnn(inp).transpose(1, 2)
        z, _ = self.lstm(z)
        return self.head(torch.cat([z.mean(1), z.amax(1)], -1))[:, 0]


class Generator(nn.Module):
    def __init__(self, n_streams=4, w=48, h=64, n_ref=0):
        super().__init__()
        self.n_ref = n_ref                            # v2: 2 reference signals (HEOG, VEOG) + 3-way source flag
        cin = n_streams + 3 + 7 + (n_ref + 3 if n_ref else 0)   # streams, x, 2 context, slot one-hot [, refs, flag]
        self.e1 = nn.Sequential(nn.Conv1d(cin, w, 9, 1, 4), nn.GELU(), nn.Conv1d(w, w, 9, 1, 4), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv1d(w, 64, 9, 2, 4), nn.GELU(), nn.Conv1d(64, 64, 9, 1, 4), nn.GELU())
        self.e3 = nn.Sequential(nn.Conv1d(64, 96, 9, 2, 4), nn.GELU())
        self.lstm = nn.LSTM(96, h, batch_first=True, bidirectional=True)
        self.u2 = nn.Sequential(nn.ConvTranspose1d(2 * h, 64, 4, 2, 1), nn.GELU())
        self.d2 = nn.Sequential(nn.Conv1d(128, 64, 9, 1, 4), nn.GELU())
        self.u1 = nn.Sequential(nn.ConvTranspose1d(64, w, 4, 2, 1), nn.GELU())
        self.d1 = nn.Sequential(nn.Conv1d(2 * w, w, 9, 1, 4), nn.GELU(), nn.Conv1d(w, n_streams, 5, 1, 2))
        nn.init.zeros_(self.d1[-1].weight); nn.init.constant_(self.d1[-1].bias, -2.0)

    def forward(self, x, streams, mask, eyes=None, src=None):
        """x (B,7,T), streams (B,7,S,T), mask (B,7) bool; all scaled. -> clean (B,7,T), gates (B,7,S,T).
        v2 (n_ref > 0): eyes (B,2,T) reference HEOG/VEOG, RMS-normalised (zeros when absent); src (B,3) one-hot
        source flag [real EOG, estimated EOG, none]. EOG is optional: the flag says what the reference is."""
        B, C, S, T = streams.shape
        ctx = context(x, mask)[:, None].expand(-1, C, -1, -1)
        slot = torch.eye(C, device=x.device)[None, :, :, None].expand(B, -1, -1, T)
        parts = [streams, x[:, :, None], ctx, slot]
        if self.n_ref:
            ref = eyes if eyes is not None else torch.zeros(B, 2, T, device=x.device)
            fl = src if src is not None else torch.tensor([0., 0., 1.], device=x.device).expand(B, 3)
            parts += [ref[:, None].expand(-1, C, -1, -1), fl[:, None, :, None].expand(-1, C, -1, T)]
        inp = torch.cat(parts, 2).reshape(B * C, -1, T)
        a = self.e1(inp); b = self.e2(a); z = self.e3(b)
        z, _ = self.lstm(z.transpose(1, 2))
        z = self.u2(z.transpose(1, 2)); z = self.d2(torch.cat([z, b], 1))
        z = self.u1(z); g = torch.sigmoid(self.d1(torch.cat([z, a], 1))).reshape(B, C, S, T)
        g = g * mask.float()[:, :, None, None]
        art = (g * streams).sum(2)
        return x - art, g


def mlp_features(x, streams, mask):
    """17 features per (window, channel): stream energy shares (S), |corr| of each stream with the two context
    signals (2S), kurtosis and max |x| of the slow mode, max |x|, log RMS of x, and a lateral-slot flag."""
    B, C, S, T = streams.shape
    ctx = context(x, mask)
    xc = x - x.mean(-1, keepdim=True)
    e = streams.pow(2).mean(-1) / xc.pow(2).mean(-1, keepdim=True).clamp_min(1e-8)
    sc = streams - streams.mean(-1, keepdim=True)
    cc = ctx - ctx.mean(-1, keepdim=True)
    corr = torch.einsum("bcst,bkt->bcsk", sc, cc) / (sc.pow(2).sum(-1).sqrt()[..., None] * cc.pow(2).sum(-1).sqrt()[:, None, None] + 1e-8)
    s0 = sc[:, :, 0] / sc[:, :, 0].pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    kurt = (s0.pow(4).mean(-1) / 10).clamp_max(10)
    peak = sc[:, :, 0].abs().amax(-1) / 5
    rms = xc.pow(2).mean(-1).sqrt().clamp_min(1e-6).log()
    xpeak = xc.abs().amax(-1) / 5
    lat = torch.zeros(B, C, device=x.device); lat[:, F7] = 1; lat[:, F8] = 1
    return torch.cat([e, corr.abs().flatten(2), kurt[..., None], peak[..., None], xpeak[..., None], rms[..., None],
                      lat[..., None]], -1)


class MLPGate(nn.Module):
    def __init__(self, n_streams=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_streams * 3 + 5, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU(),
                                 nn.Linear(32, n_streams))
        nn.init.zeros_(self.net[-1].weight); nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, x, streams, mask, eyes=None, src=None):
        f = mlp_features(x, streams, mask)
        g = torch.sigmoid(self.net(f)) * mask.float()[..., None]
        g = g[..., None].expand(-1, -1, -1, x.shape[-1])
        return x - (g * streams).sum(2), g


class JWave(nn.Module):
    def __init__(self, pool=1):
        super().__init__()
        self.pool = pool
        self.net = nn.Sequential(
            SN(nn.Conv1d(1, 32, 15, 1, 7)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(32, 64, 41, 4, 20, groups=4)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(64, 128, 41, 4, 20, groups=16)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(128, 128, 5, 1, 2)), nn.LeakyReLU(0.2), SN(nn.Conv1d(128, 1, 3, 1, 1)))

    def forward(self, w):
        if self.pool > 1:
            w = F.avg_pool1d(w, self.pool)
        return self.net(w).flatten(1)


class JSpec(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SN(nn.Conv2d(1, 32, 3, (2, 1), 1)), nn.LeakyReLU(0.2), SN(nn.Conv2d(32, 64, 3, 2, 1)), nn.LeakyReLU(0.2),
            SN(nn.Conv2d(64, 64, 3, 2, 1)), nn.LeakyReLU(0.2), SN(nn.Conv2d(64, 1, 3, 1, 1)))
        self.register_buffer("win", torch.hann_window(128))

    def forward(self, w):
        s = torch.stft(w[:, 0], 128, 32, window=self.win, return_complex=True).abs().add(1e-3).log()
        return self.net(s[:, None]).flatten(1)


class JPair(nn.Module):
    """Clean-reference judge (v2, only where clean EEG exists): sees (contaminated input, candidate);
    real = (input, clean EEG), fake = (input, output)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SN(nn.Conv1d(2, 32, 15, 1, 7)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(32, 64, 41, 4, 20, groups=4)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(64, 128, 41, 4, 20, groups=16)), nn.LeakyReLU(0.2),
            SN(nn.Conv1d(128, 1, 3, 1, 1)))

    def forward(self, x, cand):
        return self.net(torch.cat([x, cand], 1)).flatten(1)


def judges():
    return nn.ModuleList([JWave(1), JWave(4), JSpec()])


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class SF21(nn.Module):
    """The 21 Oct 2026 Super Frontal (ModeTeacher, 4,899 parameters), unchanged: VMD-mode evidence and measured
    HEOG/VEOG -> two bounded gains per channel on the EOG projection. Needs measured EOG at inference."""

    def __init__(self, n_streams=4):
        super().__init__()
        from sfdata.sf21_model import ModeTeacher
        self.m = ModeTeacher(k=n_streams - 1)

    def forward(self, x, streams, mask, eyes=None, src=None):
        out = self.m(x, streams[:, :, :-1], eyes)
        y = torch.where(mask[..., None], out["cleaned"], x)
        g = out["gains"].abs()[..., :1, None].expand(-1, -1, streams.shape[2], x.shape[-1]) * out["gate"][:, None, None, None]
        return y, g
