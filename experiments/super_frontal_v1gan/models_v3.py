"""Super Frontal GAN v3 networks.

EOGNet       CNN-BiLSTM eye-signal estimator: masked frontal EEG (+ mask, context) -> unit-RMS HEOG / VEOG shapes.
             Trained first (real EOG as target), then frozen; replaces the v2 ridge estimator.
GeneratorV3  wider U-Net + BiLSTM, shared over the 7 frontal channels. The artifact estimate has three parts:
               modes     sum_k m_k(t) u_k(t)                         gated VMD streams (as in v2)
               EOG path  sum_a beta_a * 2 sigmoid(h_a(t)) * e_a(t)    beta = least-squares fit of the eye reference
                         to the channel (the 21/10 / EOG-regression solution), rescaled per sample; zero when no
                         reference is given
               residual  0.1 rms(x) tanh(h_r(t))                      small bounded correction
             clean = x - artifact. Mode gates start almost closed and the EOG path starts at the least-squares fit,
             so with measured EOG training starts from EOG regression and learns from there.
Judges       multi-scale waveform judges (200 / 100 / 50 Hz) and a spectrogram judge (unpaired, all data), and an
             artifact judge (paired, only where clean EEG exists): real (x, x - s), fake (x, x - s_hat).
             All return intermediate features for feature matching.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as SN

from models_v1g import context


def unit_rms(e):
    e = e - e.mean(-1, keepdim=True)
    return e / e.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)


def back_in(xb, mb, B, T, dev):
    if xb is None:
        return torch.zeros(B, 24, T, device=dev)
    m = mb.float()[..., None]
    return torch.cat([xb * m, m.expand(-1, -1, T)], 1)


class EOGNet(nn.Module):
    """v3: reads the 7 frontal and the 12 non-frontal channels (context) of the window."""

    def __init__(self, w=64, h=96):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv1d(16 + 24, w, 9, 1, 4), nn.GELU(), nn.Conv1d(w, w, 9, 1, 4), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv1d(w, 96, 9, 2, 4), nn.GELU())
        self.e3 = nn.Sequential(nn.Conv1d(96, 128, 9, 2, 4), nn.GELU())
        self.lstm = nn.LSTM(128, h, batch_first=True, bidirectional=True)
        self.u2 = nn.Sequential(nn.ConvTranspose1d(2 * h, 96, 4, 2, 1), nn.GELU(), nn.Conv1d(96, 96, 9, 1, 4), nn.GELU())
        self.u1 = nn.Sequential(nn.ConvTranspose1d(192, w, 4, 2, 1), nn.GELU(), nn.Conv1d(w, w, 9, 1, 4), nn.GELU())
        self.out = nn.Conv1d(2 * w, 2, 5, 1, 2)

    def forward(self, x, mask, xb=None, mb=None):
        m = mask.float()[..., None]
        inp = torch.cat([x * m, context(x * m, mask), m.expand(-1, -1, x.shape[-1]),
                         back_in(xb, mb, x.shape[0], x.shape[-1], x.device)], 1)
        a = self.e1(inp); b = self.e2(a); z = self.e3(b)
        z, _ = self.lstm(z.transpose(1, 2))
        z = self.u2(z.transpose(1, 2)); z = self.u1(torch.cat([z, b], 1))
        return self.out(torch.cat([z, a], 1))


def ls_beta(x, ref, lam=1e-3):
    """Joint least-squares fit of the 2 reference signals to every channel: x (B,C,T), ref (B,2,T) -> (B,C,2)."""
    G = torch.einsum("bat,bct->bac", ref, ref)
    G = G + lam * (G.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None] / 2 + 1e-6) * torch.eye(2, device=x.device)
    b = torch.einsum("bct,bat->bca", x, ref)
    return torch.linalg.solve(G[:, None].expand(-1, x.shape[1], -1, -1), b[..., None])[..., 0]


class GeneratorV3(nn.Module):
    def __init__(self, n_streams=4, w=64, h=96, eog_path=True):
        super().__init__()
        self.eog_path = eog_path; self.uses_back = True
        # spatial context: all 19 channels of the window -> 8 signals shared by every frontal channel
        self.spatial = nn.Sequential(nn.Conv1d(7 + 24, 32, 1), nn.GELU(), nn.Conv1d(32, 8, 1))
        cin = n_streams + 3 + 7 + 2 + 3 + 8              # streams, x, 2 context, slot, eye ref (2), flag (3), spatial (8)
        self.e1 = nn.Sequential(nn.Conv1d(cin, w, 9, 1, 4), nn.GELU(), nn.Conv1d(w, w, 9, 1, 4), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv1d(w, 96, 9, 2, 4), nn.GELU(), nn.Conv1d(96, 96, 9, 1, 4), nn.GELU())
        self.e3 = nn.Sequential(nn.Conv1d(96, 128, 9, 2, 4), nn.GELU(), nn.Conv1d(128, 128, 9, 1, 4), nn.GELU())
        self.lstm = nn.LSTM(128, h, batch_first=True, bidirectional=True)
        self.u2 = nn.Sequential(nn.ConvTranspose1d(2 * h, 96, 4, 2, 1), nn.GELU())
        self.d2 = nn.Sequential(nn.Conv1d(192, 96, 9, 1, 4), nn.GELU())
        self.u1 = nn.Sequential(nn.ConvTranspose1d(96, w, 4, 2, 1), nn.GELU())
        self.d1 = nn.Sequential(nn.Conv1d(2 * w, w, 9, 1, 4), nn.GELU())
        self.head_g = nn.Conv1d(w, n_streams, 5, 1, 2)
        self.head_k = nn.Conv1d(w, 2, 5, 1, 2)
        self.head_r = nn.Conv1d(w, 1, 5, 1, 2)
        for hd, b in ((self.head_g, -4.0), (self.head_k, 0.0), (self.head_r, 0.0)):
            nn.init.zeros_(hd.weight); nn.init.constant_(hd.bias, b)

    def forward(self, x, streams, mask, eyes=None, src=None, parts=False, xb=None, mb=None):
        B, C, S, T = streams.shape
        sp = self.spatial(torch.cat([x * mask.float()[..., None], back_in(xb, mb, B, T, x.device)], 1))
        ref = eyes if eyes is not None else torch.zeros(B, 2, T, device=x.device)
        fl = src if src is not None else torch.tensor([0., 0., 1.], device=x.device).expand(B, 3)
        ctx = context(x, mask)[:, None].expand(-1, C, -1, -1)
        slot = torch.eye(C, device=x.device)[None, :, :, None].expand(B, -1, -1, T)
        inp = torch.cat([streams, x[:, :, None], ctx, slot, ref[:, None].expand(-1, C, -1, -1),
                         fl[:, None, :, None].expand(-1, C, -1, T), sp[:, None].expand(-1, C, -1, -1)], 2).reshape(B * C, -1, T)
        a = self.e1(inp); b = self.e2(a); z = self.e3(b)
        z, _ = self.lstm(z.transpose(1, 2))
        z = self.u2(z.transpose(1, 2)); z = self.d2(torch.cat([z, b], 1))
        z = self.d1(torch.cat([self.u1(z), a], 1))
        m = mask.float()
        g = torch.sigmoid(self.head_g(z)).reshape(B, C, S, T) * m[:, :, None, None]
        art_modes = (g * streams).sum(2)
        if self.eog_path:
            beta = ls_beta(x, ref)                                               # (B,C,2)
            k = 2 * torch.sigmoid(self.head_k(z)).reshape(B, C, 2, T)
            art_eog = (beta[..., None] * k * ref[:, None]).sum(2)
        else:
            art_eog = torch.zeros_like(x)
        xr = x.pow(2).mean(-1, keepdim=True).sqrt()
        art_res = 0.1 * xr * torch.tanh(self.head_r(z)).reshape(B, C, T)
        art = (art_modes + art_eog + art_res) * m[..., None]
        if parts:
            return x - art, g, dict(modes=art_modes, eog=art_eog, res=art_res)
        return x - art, g


# ----------------------------------------------------------------------------------------------------- judges
class _FeatNet(nn.Module):
    """Sequential of SN conv + LeakyReLU; returns (logits, [features])."""

    def run(self, z):
        feats = []
        for layer in self.net:
            z = layer(z)
            if isinstance(layer, nn.LeakyReLU):
                feats.append(z)
        return z.flatten(1), feats


def _wave_net(cin):
    return nn.Sequential(
        SN(nn.Conv1d(cin, 32, 15, 1, 7)), nn.LeakyReLU(0.2),
        SN(nn.Conv1d(32, 64, 41, 4, 20, groups=4)), nn.LeakyReLU(0.2),
        SN(nn.Conv1d(64, 128, 41, 4, 20, groups=16)), nn.LeakyReLU(0.2),
        SN(nn.Conv1d(128, 128, 5, 1, 2)), nn.LeakyReLU(0.2), SN(nn.Conv1d(128, 1, 3, 1, 1)))


class JWave3(_FeatNet):
    def __init__(self, pool=1):
        super().__init__()
        self.pool = pool; self.net = _wave_net(1)

    def forward(self, w):
        return self.run(F.avg_pool1d(w, self.pool) if self.pool > 1 else w)


class JSpec3(_FeatNet):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SN(nn.Conv2d(1, 32, 3, (2, 1), 1)), nn.LeakyReLU(0.2), SN(nn.Conv2d(32, 64, 3, 2, 1)), nn.LeakyReLU(0.2),
            SN(nn.Conv2d(64, 64, 3, 2, 1)), nn.LeakyReLU(0.2), SN(nn.Conv2d(64, 1, 3, 1, 1)))
        self.register_buffer("win", torch.hann_window(128))

    def forward(self, w):
        s = torch.stft(w[:, 0], 128, 32, window=self.win, return_complex=True).abs().add(1e-3).log()
        return self.run(s[:, None])


class JArt(_FeatNet):
    """Paired artifact judge: (contaminated input, removed part)."""

    def __init__(self):
        super().__init__()
        self.net = _wave_net(2)

    def forward(self, x, art):
        return self.run(torch.cat([x, art], 1))


def judges3():
    return nn.ModuleList([JWave3(1), JWave3(2), JWave3(4), JSpec3()])
