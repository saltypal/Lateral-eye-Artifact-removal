"""Known additions for sensitivity tests; these are not biological certificates."""

from __future__ import annotations
import numpy as np
from .protocol import off_ocular_probe

BANDS = ((0.5, 4), (4, 8), (8, 12), (12, 30), (30, 40))


def make_probe(reference, rng, family, band, amplitude, basis=None, donor=None, fs=200):
    reference = np.asarray(reference, float)
    if (
        reference.ndim != 2
        or not np.isfinite(reference).all()
        or amplitude not in (0.02, 0.05, 0.10)
    ):
        raise ValueError("Finite C,T reference and declared RMS amplitude required")
    channels, samples = reference.shape
    low, high = band
    if family == "packet":
        t = np.arange(samples) / fs
        center = rng.uniform(t[-1] * 0.25, t[-1] * 0.75)
        width = max(2 / ((low + high) / 2), 0.2)
        temporal = np.sin(
            2 * np.pi * rng.uniform(low, high) * t + rng.uniform(0, 2 * np.pi)
        ) * np.exp(-0.5 * ((t - center) / width) ** 2)
        probe = rng.normal(size=(channels, 1)) * temporal[None]
    elif family == "reference":
        if donor is None:
            raise ValueError("Reference probes require an explicit training-only donor")
        donor = np.asarray(donor, float)
        if (
            donor.ndim != 2
            or donor.shape[0] != channels
            or donor.shape[1] < samples
            or not np.isfinite(donor).all()
        ):
            raise ValueError("Training donor axes/length invalid")
        start = int(rng.integers(donor.shape[1] - samples + 1))
        probe = donor[:, start : start + samples].copy()
    else:
        raise ValueError("Unknown probe family")
    # Limit both packet and donor additions to the declared analysis band.
    frequencies = np.fft.rfftfreq(samples, 1 / fs)
    spectrum = np.fft.rfft(probe - probe.mean(-1, keepdims=True), axis=-1)
    spectrum[:, ~((frequencies >= low) & (frequencies < high))] = 0
    probe = np.fft.irfft(spectrum, n=samples, axis=-1)
    if basis is not None:
        probe = off_ocular_probe(probe, basis)
    norm = np.linalg.norm(probe)
    if norm <= 1e-20:
        raise ValueError("Degenerate probe after band/subspace projection")
    return (probe * (amplitude * np.linalg.norm(reference) / norm)).astype(np.float32)


def probe_bank(reference, basis, donors, seed=20261021):
    if not donors:
        raise ValueError("Independent probe evaluation requires fit-only donors")
    rng = np.random.default_rng(seed)
    for family in ("packet", "reference"):
        for band_index, band in enumerate(BANDS):
            for amplitude in (0.02, 0.05, 0.10):
                donor = donors[int(rng.integers(len(donors)))]
                # Record-level arrays are three consecutive scored windows. Donor
                # recordings must supply at least the same temporal extent.
                probe = make_probe(reference, rng, family, band, amplitude, basis, donor)
                yield dict(
                    family=family,
                    band=list(band),
                    band_index=band_index,
                    amplitude=amplitude,
                    seed=seed,
                ), probe
