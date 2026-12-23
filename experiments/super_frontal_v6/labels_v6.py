"""Eye-event labels (training/scoring only; ADR-005 §7, revised 15 Dec after the Stage-0 check).

OSF: the authors' expert ARTIFACTCLASSES (shipped in every one of the 30 sessions): codes 1-5 = eye events,
code 0 inside a rest trial = blink/artefact (VEOG 2-23x larger than code 6 there), code 6 = rest, code 0 inside an
eye trial = fixation. Runs < 50 ms dropped, padded +-100 ms. An EOG-amplitude rule was tested first and failed:
band-passed EOG keeps long post-blink tails, so even 20 x MAD flags > 80 % of blink trials (authors: 19-31 %).
The amplitude rule below is kept only for Klados-EOG physics mixtures (no expert labels; diagnostics only).

Amplitude rule: eye event where |BP(HEOG) - med| or |BP(VEOG) - med| exceeds 3 x MAD of a calm reference; runs < 50 ms dropped;
padded +-100 ms. Reference = the person's rest trials (OSF) or the calmest 30 % of 1 s segments of the injected
source (physics mixtures).
"""
import numpy as np
from scipy.ndimage import binary_dilation, label

from common6 import FS

MIN_RUN, PAD, MULT = int(0.05 * FS), int(0.1 * FS), 3.0


def ref_stats(e):
    """e (2, N) calm reference samples -> (median, MAD) per direction."""
    med = np.median(e, -1)
    return med, np.median(np.abs(e - med[:, None]), -1) + 1e-12


def clean_runs(b):
    """drop runs shorter than MIN_RUN, then pad by PAD. b (..., T) bool."""
    b = np.asarray(b, bool)
    out = np.zeros_like(b)
    for idx in np.ndindex(b.shape[:-1]):
        lab, n = label(b[idx])
        keep = np.zeros(b.shape[-1], bool)
        for j in range(1, n + 1):
            r = lab == j
            if r.sum() >= MIN_RUN:
                keep |= r
        out[idx] = binary_dilation(keep, np.ones(2 * PAD + 1, bool)) if keep.any() else keep
    return out


def events(e, med, mad):
    """e (..., 2, T) -> bool (..., T)."""
    z = np.abs(e - med[:, None]) / mad[:, None]
    return clean_runs((z > MULT).any(-2))


def expert_labels(classes, cond):
    """classes (N, T) ARTIFACTCLASSES, cond (N,) -> bool events (N, T)."""
    C = np.asarray(classes)
    ev = ((C >= 1) & (C <= 5)) | ((C == 0) & (np.asarray(cond) == 1)[:, None])
    return clean_runs(ev)


def osf_labels(eog, cond):
    rest = np.concatenate(list(eog[cond == 1]), -1)
    med, mad = ref_stats(rest)
    return events(eog, med, mad), dict(med=med.tolist(), mad=mad.tolist())


def source_labels(e, seg=FS):
    """injected eye source e (2, T): reference = calmest 30 % of 1 s segments."""
    n = e.shape[-1] // seg
    rms = np.array([np.sqrt(np.mean(e[:, i * seg:(i + 1) * seg] ** 2)) for i in range(n)])
    calm = np.argsort(rms)[: max(1, int(0.3 * n))]
    med, mad = ref_stats(np.concatenate([e[:, i * seg:(i + 1) * seg] for i in calm], -1))
    return events(e, med, mad)


def kappa(a, b):
    a, b = np.asarray(a, bool).ravel(), np.asarray(b, bool).ravel()
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe + 1e-12))


def agreement(eog, classes, cond):
    """Diagnostic: Cohen's kappa of the EOG amplitude rule vs the expert labels, plus label fractions per condition."""
    exp = expert_labels(classes, cond)
    rule, _ = osf_labels(eog, cond)
    return dict(kappa_amplitude_rule_vs_expert=kappa(rule, exp),
                expert_fraction={c: float(exp[cond == c].mean()) for c in (1, 2, 3, 4) if (cond == c).any()},
                rule_fraction={c: float(rule[cond == c].mean()) for c in (1, 2, 3, 4) if (cond == c).any()})
