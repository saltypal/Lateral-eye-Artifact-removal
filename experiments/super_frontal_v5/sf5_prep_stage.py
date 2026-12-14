"""SF5 prep (ADR-003 §11, option B): per recording, EEG-estimated EOG (sf_linear), VMD of it, asrpy activity score.

Klados: each recording -> its own Klados mixture + N_PHYS physics-randomised mixtures (clean EEG + random
physiological lead field x Klados EOG, FP1/FP2 dropped with p = 0.5).
OSF: each session (sf3-osf-prep npz) -> real trials + OSF-SemiSim windows, model fitted on the session's real trials.
EOG is stored only for training losses and scoring; it never enters the estimate.

  python sf5_prep_stage.py --klados DIR --osf DIR --out DIR [--workers N] [--n_phys 4] [--smoke]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "super_frontal_v3", HERE.parents[1] / "src", HERE / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.append(str(p))
from sf_linear import SFLinear, FRONT  # noqa: E402
from eog_clean.vmd import rolling_decompose  # noqa: E402

FS, K, ALPHA, MAX_IT = 200, 4, 2000, 1000
NAMES19 = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
BP = butter(4, [0.5, 40], fs=FS, btype="bandpass", output="sos")
SEED = 2026


def physio_lead_field(rng):
    """Random physiological eye lead field (19 x 2: horizontal, vertical) in the NAMES19 layout."""
    A = np.zeros((19, 2))
    i = {n: k for k, n in enumerate(NAMES19)}
    h = rng.uniform(0.3, 0.6)
    for (l, r), (lo, hi) in {("F7", "F8"): (1.0, 1.0), ("FP1", "FP2"): (0.3, 0.8), ("F3", "F4"): (0.1, 0.4),
                             ("T3", "T4"): (0.1, 0.4), ("C3", "C4"): (0.02, 0.15), ("T5", "T6"): (0.02, 0.15),
                             ("P3", "P4"): (0.0, 0.08), ("O1", "O2"): (0.0, 0.05)}.items():
        g = h * rng.uniform(lo, hi)
        A[i[l], 0], A[i[r], 0] = -g * rng.uniform(0.85, 1.15), g * rng.uniform(0.85, 1.15)
    v = rng.uniform(0.6, 1.0)
    for chans, (lo, hi) in {("FP1", "FP2"): (1.0, 1.0), ("F3", "F4", "FZ"): (0.3, 0.6), ("F7", "F8"): (0.2, 0.5),
                            ("C3", "C4", "CZ"): (0.05, 0.2), ("T3", "T4"): (0.05, 0.15),
                            ("T5", "T6", "P3", "P4", "PZ"): (0.0, 0.06), ("O1", "O2"): (0.0, 0.04)}.items():
        base = v * rng.uniform(lo, hi)
        for c in chans:
            A[i[c], 1] = base * rng.uniform(0.9, 1.1)
    A += rng.normal(0, 0.01, A.shape)
    if rng.random() < 0.5:
        A[:, 0] *= -1
    return A


def asr_score(x, quiet, fr):
    """asrpy (EEGLAB clean_rawdata port): calibrate on quiet segments, frontal change per sample / quiet RMS."""
    from asrpy import asr_calibrate, asr_process
    cal = np.concatenate(list(quiet), -1)
    M, T = asr_calibrate(cal, FS, cutoff=20)
    P = int(np.round(0.25 * FS))
    y = asr_process(np.pad(x, ((0, 0), (0, P)), mode="reflect").copy(), FS, M, T)[:, : x.shape[-1]]
    ref = np.sqrt(np.mean(cal[fr] ** 2)) + 1e-12
    return (np.sqrt(np.mean((x[fr] - y[fr]) ** 2, 0)) / ref).astype(np.float32)


def vmd2(y):
    out = np.zeros((len(y), K + 1, y.shape[-1]), np.float32)
    for c, v in enumerate(y):
        modes, rem, _ = rolling_decompose(v.astype(np.float64), modes=K, alpha=ALPHA, fs=FS, max_iterations=MAX_IT)
        out[c, :K], out[c, K] = modes, rem
    return out


def process(x19, mask, pieces_for_fit, targets):
    """Fit the EEG-only EOG estimator on pieces (list of (19,T)) and transform each target (19,T)."""
    rows = np.where(mask)[0]
    names = [NAMES19[r] for r in rows]
    m = SFLinear(names).fit([p[rows] for p in pieces_for_fit])
    fr = [names.index(c) for c in FRONT if c in names]
    A = np.zeros((19, m.r)); A[rows] = m.A
    ys, vm, asr = [], [], []
    for t in targets:
        y = m._sources(t[rows]).astype(np.float32)
        ys.append(y); vm.append(vmd2(y)); asr.append(asr_score(t[rows], m.quiet_segments, fr))
    meta = dict(eigs=[float(e) for e in m.eigs[:4]], fallback=m.fallback, channels=len(rows))
    return np.stack(ys), np.stack(vm).astype(np.float16), np.stack(asr).astype(np.float16), A.astype(np.float32), meta


def klados_job(args):
    i, X, S, E, out, n_phys = args
    t0 = time.time()
    rng = np.random.default_rng(SEED + i)
    xs, masks, kinds, As, ys, vms, asrs, metas = [], [], [], [], [], [], [], []
    variants = [("klados", X, np.ones(19, bool))]
    for k in range(n_phys):
        A = physio_lead_field(rng)
        art = A @ E
        ratio = 10 ** rng.uniform(np.log10(0.3), np.log10(3.0))
        art *= np.sqrt(ratio * (S ** 2).sum() / (art ** 2).sum())
        mask = np.ones(19, bool)
        if rng.random() < 0.5:
            mask[[0, 1]] = False
        variants.append((f"phys{k}", S + art, mask))
    for kind, x, mask in variants:
        x = np.where(mask[:, None], x, 0.0)
        y, vm, asr, A, meta = process(x, mask, [x], [x])
        xs.append(x); masks.append(mask); kinds.append(kind); As.append(A)
        ys.append(y[0]); vms.append(vm[0]); asrs.append(asr[0]); metas.append(meta)
    np.savez_compressed(Path(out) / f"klados_{i:02d}.npz", x=np.stack(xs).astype(np.float32), s=S.astype(np.float32),
                        eog=E.astype(np.float32), mask=np.stack(masks), A=np.stack(As), y=np.stack(ys),
                        vmd=np.stack(vms), asr=np.stack(asrs), kind=np.array(kinds))
    return dict(recording=i, variants=kinds, meta=metas, seconds=round(time.time() - t0, 1))


def osf_job(args):
    path, out, part = args
    t0 = time.time()
    d = np.load(path)
    mask = d["mask"].astype(bool)
    real = d["real_x"].astype(np.float64)
    semi = d["semi_dirty"].astype(np.float64)
    y, v, a, A, meta = process(real, mask, list(real), list(real) + list(semi))
    nr = len(real)
    yr, vr, ar, ys, vs, as_ = y[:nr], v[:nr], a[:nr], y[nr:], v[nr:], a[nr:]
    rec = Path(path).stem[4:]
    np.savez_compressed(Path(out) / f"osf_{rec}.npz", mask=mask, A=A,
                        real_x=d["real_x"].astype(np.float32), real_y=yr, real_vmd=vr, real_asr=ar,
                        real_eyes=d["real_eyes"], real_eval_eyes=d["real_eval_eyes"],
                        real_condition=d["real_condition"], real_block=d["real_block"],
                        semi_x=d["semi_dirty"].astype(np.float32), semi_s=d["semi_clean"].astype(np.float32),
                        semi_y=ys, semi_vmd=vs, semi_asr=as_, semi_eyes=d["semi_eyes"], semi_type=d["semi_type"])
    return dict(session=rec, part=part, meta=meta, seconds=round(time.time() - t0, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klados", required=True)
    p.add_argument("--osf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--n_phys", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kl = Path(a.klados)
    X = sosfiltfilt(BP, np.load(kl / "klados_contaminated_eeg.npy").astype(float), axis=-1)
    S = sosfiltfilt(BP, np.load(kl / "klados_pure_eeg.npy").astype(float), axis=-1)
    E = sosfiltfilt(BP, np.stack([np.load(kl / f"klados_{c}.npy").reshape(len(X), -1) for c in ("heog", "veog")], 1)
                    .astype(float), axis=-1)
    n_kl = 1 if a.smoke else len(X)
    split = json.loads((Path(a.osf) / "split.json").read_text())["sessions"]
    sessions = [q for q in sorted(Path(a.osf).glob("osf_*.npz")) if q.stem[4:] in split][: 1 if a.smoke else None]
    jobs_k = [(i, X[i], S[i], E[i], str(out), a.n_phys) for i in range(n_kl)]
    jobs_o = [(str(q), str(out), split[q.stem[4:]]) for q in sessions]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res_k = pool.map(klados_job, jobs_k, chunksize=1)
        res_o = pool.map(osf_job, jobs_o, chunksize=1)
    for r in res_k + res_o:
        print(json.dumps(r), flush=True)
    (out / "split.json").write_text(json.dumps({"sessions": split}))
    (out / "sf5_prep.json").write_text(json.dumps(dict(stage="sf5-prep", klados=res_k, osf=res_o, n_phys=a.n_phys,
                                                        vmd=dict(K=K, alpha=ALPHA, max_iterations=MAX_IT),
                                                        asr="asrpy asr_calibrate/asr_process cutoff 20",
                                                        seconds=round(time.time() - t0)), indent=1))


if __name__ == "__main__":
    main()
