"""Build the Klados training pool for the VMD mode-gated GAN.

Training windows are re-mixed from TRAIN recordings only:
    dirty = clean_crop(rec n) + B_jitter @ (gain * EOG_crop(rec m))
B is the ocular topography fitted on TRAIN dirty vs TRAIN EOG (no clean labels).
Each window stores its VMD decomposition (K modes + remainder), because VMD is
part of the model's runtime input. Val/test windows are the project's original
fixed windows (context 512 + scored 1024), with VMD computed on that window only.

EOG is stored for training losses and analysis only. The model never receives it.

Usage: python prepare_klados.py OUT_DIR N_SYNTH [WORKERS]
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eog_clean.vmd import rolling_decompose  # noqa: E402

KLADOS = ROOT.parent / "complete_dataset" / "klados"
TRAIN = [1, 11, 13, 15, 18, 19, 2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 3, 32, 33, 34,
         35, 36, 39, 4, 40, 42, 43, 46, 47, 50, 51, 52, 6, 7, 8, 9]
VAL = [0, 10, 12, 17, 31, 37, 38, 44]
TEST = [14, 16, 30, 41, 45, 48, 49, 5]
FRONTAL = [0, 1, 2, 3, 10, 11, 16]
STARTS = [2000, 3024, 4048]
CONTEXT, SCORED = 512, 1024
WINDOW = CONTEXT + SCORED
K, ALPHA, MAX_IT = 4, 2000, 300
FS = 200


def load():
    sos = butter(4, [0.5, 40], fs=FS, btype="bandpass", output="sos")
    filt = lambda x: sosfiltfilt(sos, x.astype(np.float64), axis=-1)  # noqa: E731
    dirty = filt(np.load(KLADOS / "klados_contaminated_eeg.npy"))
    clean = filt(np.load(KLADOS / "klados_pure_eeg.npy"))
    eog = filt(np.concatenate([np.load(KLADOS / "klados_heog.npy"),
                               np.load(KLADOS / "klados_veog.npy")], 1))
    return dirty, clean, eog


def topography(dirty, eog):
    x = np.concatenate([dirty[n] for n in TRAIN], -1)
    e = np.concatenate([eog[n] for n in TRAIN], -1)
    return np.linalg.solve(e @ e.T, e @ x.T).T  # (19, 2), blind, train only


def vmd_window(x):
    """x: (C, T) -> streams (C, K+1, T) ordered by centre frequency, centres (C, K) in Hz."""
    streams = np.empty((x.shape[0], K + 1, x.shape[1]), np.float32)
    centres = np.empty((x.shape[0], K), np.float32)
    for c in range(x.shape[0]):
        modes, remainder, info = rolling_decompose(x[c], modes=K, alpha=ALPHA, fs=FS,
                                                   max_iterations=MAX_IT)
        streams[c, :K], streams[c, K] = modes, remainder
        centres[c] = info["centers_hz"]
    return streams, centres


def _job(args):
    dirty, clean, eog = args
    streams, centres = vmd_window(dirty)
    clean_streams, _ = vmd_window(clean)  # target modes for the mode-domain loss
    return streams, centres, clean_streams


def main(out, n_synth, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dirty, clean, eog = load()
    B = topography(dirty, eog)
    rng = np.random.default_rng(0)
    sets = {}
    # synthetic pool from train recordings
    items = []
    for _ in range(n_synth):
        n, m = rng.choice(TRAIN), rng.choice(TRAIN)
        s, t = rng.integers(0, dirty.shape[-1] - WINDOW, 2)
        c = clean[n][:, s:s + WINDOW]
        e = eog[m][:, t:t + WINDOW] * rng.uniform(0.5, 1.5, (2, 1))
        if rng.random() < 0.5:
            e[0] *= -1  # left/right lateral symmetry
        Bj = B * (1 + 0.25 * rng.standard_normal(B.shape))
        items.append((c + Bj @ e, c, e))
    # original fixed train windows too
    for n in TRAIN:
        for s in STARTS:
            sl = slice(s - CONTEXT, s + SCORED)
            items.append((dirty[n][:, sl], clean[n][:, sl], eog[n][:, sl]))
    sets["train"] = items
    for name, recs in (("val", VAL), ("test", TEST)):
        sets[name] = [(dirty[n][:, s - CONTEXT:s + SCORED], clean[n][:, s - CONTEXT:s + SCORED],
                       eog[n][:, s - CONTEXT:s + SCORED]) for n in recs for s in STARTS]
    with Pool(workers) as pool:
        for name, items in sets.items():
            res = pool.map(_job, items, chunksize=8)
            np.savez(
                out / f"{name}.npz",
                dirty=np.stack([i[0] for i in items]).astype(np.float32),
                clean=np.stack([i[1] for i in items]).astype(np.float32),
                eog=np.stack([i[2] for i in items]).astype(np.float32),
                vmd=np.stack([r[0] for r in res]),
                centres=np.stack([r[1] for r in res]),
                clean_vmd=np.stack([r[2] for r in res]),
            )
            print(name, len(items), "windows", flush=True)
    np.save(out / "topography_train.npy", B)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8)
