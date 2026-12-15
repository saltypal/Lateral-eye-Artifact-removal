"""Physics mixtures (ADR-005 §1): Klados clean EEG + random physiological lead field x eye source.

Eye sources: Klados HEOG/VEOG of the same recording, or band-passed HEOG/VEOG trials of the fold's OSF TRAINING
participants (concatenated with 0.25 s cross-fades). FP1/FP2 dropped with p = 0.5. Energy ratio eye:EEG drawn
log-uniform in [0.3, 3] (v5).
"""
import numpy as np

from sf5_prep_stage import physio_lead_field  # noqa: F401  (v5, unchanged)

XF = 50


def mix(S, E, rng):
    """S (19, T) clean, E (2, T) eye source -> x, mask, A (19, 2), scaled source e (2, T)."""
    A = physio_lead_field(rng)
    art = A @ E
    k = np.sqrt(10 ** rng.uniform(np.log10(0.3), np.log10(3.0)) * (S ** 2).sum() / ((art ** 2).sum() + 1e-12))
    mask = np.ones(19, bool)
    if rng.random() < 0.5:
        mask[[0, 1]] = False
    x = np.where(mask[:, None], S + k * art, 0.0)
    return x.astype(np.float32), mask, A.astype(np.float32), (k * E).astype(np.float32)


def osf_source(segs, T, demean=True):
    """segs: list of (R, 1600) BP EOG eye trials (in order) -> (R, T) continuous source with 0.25 s cross-fades."""
    out = np.zeros((segs[0].shape[0], 0))
    ramp = np.linspace(0, 1, XF)
    for seg in segs:
        if out.shape[-1] >= T:
            break
        seg = np.asarray(seg, float)
        if demean:
            seg = seg - seg.mean(-1, keepdims=True)
        if out.shape[-1] == 0:
            out = seg
        else:
            mid = out[:, -XF:] * (1 - ramp) + seg[:, :XF] * ramp
            out = np.concatenate([out[:, :-XF], mid, seg[:, XF:]], -1)
    return out[:, :T].astype(np.float32)
