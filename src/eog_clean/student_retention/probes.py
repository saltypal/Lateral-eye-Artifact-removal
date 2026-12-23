"""Known signal-addition probes, not biological certification of preservation."""

from __future__ import annotations

import torch
from .models import clone_state
from .losses import BANDS


def make_probe(
    eeg,
    *,
    sample_rate=200.0,
    relative_rms=0.05,
    band=2,
    family="packet",
    reference=None,
    generator=None,
):
    """Create a B,C,T training probe from training-only EEG or an oscillation.

    Callers own split provenance for ``reference``. No clean/evaluation reference
    is accessed implicitly. Independent generators must be used for confirmation.
    """
    if eeg.ndim != 3 or eeg.shape[-1] < 2 or not 0 < relative_rms <= 0.1:
        raise ValueError("Expected B,C,T and relative RMS in (0, .1]")
    if not 0 <= band < len(BANDS):
        raise ValueError("Unknown analysis band")
    length = eeg.shape[-1]
    low, high = BANDS[band]
    if family == "packet":
        frequency = low + (high - low) * torch.rand(
            (*eeg.shape[:2], 1), device=eeg.device, generator=generator
        )
        phase = (
            2 * torch.pi * torch.rand((*eeg.shape[:2], 1), device=eeg.device, generator=generator)
        )
        times = torch.arange(length, device=eeg.device, dtype=eeg.dtype) / sample_rate
        # Windowed oscillations intentionally test signal packets as well as tones.
        envelope = torch.hann_window(length, periodic=False, device=eeg.device, dtype=eeg.dtype)
        probe = torch.sin(2 * torch.pi * frequency * times + phase) * envelope
    elif family == "reference":
        if reference is None or reference.shape != eeg.shape or not torch.isfinite(reference).all():
            raise ValueError("Reference probes require finite, shape-aligned training-only EEG")
        frequencies = torch.fft.rfftfreq(length, 1 / sample_rate).to(eeg.device)
        selected = (frequencies >= low) & (frequencies <= high)
        probe = torch.fft.irfft(torch.fft.rfft(reference, dim=-1) * selected, n=length, dim=-1)
    else:
        raise ValueError("Probe family must be packet or reference")
    probe_rms = probe.square().mean(-1, keepdim=True).sqrt()
    scale = eeg.square().mean(-1, keepdim=True).sqrt() * relative_rms
    return probe * scale / probe_rms.clamp_min(1e-12)


def matched_probe_forward(model, eeg, probe, state=None, channel_mask=None):
    """Run two branches from identical state and restore identical RNG masks.

    The returned baseline state is the stream continuation. The probe branch
    never changes it. Gradients flow through both branches. The model contains
    no stochastic layers by default, but RNG replay protects future additions.
    """
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if eeg.is_cuda else None
    parallel = isinstance(model, torch.nn.DataParallel)
    if parallel and state is not None:
        raise ValueError("DataParallel training probes require independent stateless windows")
    if parallel:
        baseline, baseline_state = model(eeg, channel_mask), None
    else:
        baseline, baseline_state = model.step(eeg, clone_state(state), channel_mask)
    after_cpu = torch.get_rng_state()
    after_cuda = torch.cuda.get_rng_state_all() if eeg.is_cuda else None
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    try:
        if parallel:
            prediction = model(eeg + probe, channel_mask)
        else:
            prediction, _ = model.step(eeg + probe, clone_state(state), channel_mask)
    finally:
        torch.set_rng_state(after_cpu)
        if after_cuda is not None:
            torch.cuda.set_rng_state_all(after_cuda)
    return baseline, prediction, baseline_state


def probe_metrics(prediction, baseline, probe):
    """Per-example/channel metrics and sufficient statistics for record pooling.

    Sum energies and gain_numerator over a record before forming record-level
    ratios. Averaging window gains or NRMSE is not energy-pooled evaluation.
    """
    response = prediction.double() - baseline.double()
    known = probe.double()
    energy = known.square().sum(-1)
    gain_numerator = (response * known).sum(-1)
    error_energy = (response - known).square().sum(-1)
    gain = gain_numerator / energy.clamp_min(1e-30)
    nrmse = (error_energy / energy.clamp_min(1e-30)).sqrt()
    undefined = torch.full_like(gain, float("nan"))
    return {
        "gain": torch.where(energy > 1e-20, gain, undefined),
        "nrmse": torch.where(energy > 1e-20, nrmse, undefined),
        "probe_energy": energy,
        "error_energy": error_energy,
        "gain_numerator": gain_numerator,
    }
