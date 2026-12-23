"""Neural-loss check on the Klados test split (8 recordings x 3 contiguous windows).

Scores simple methods with the v3 metric suite to show what the decomposition reveals:
residual artifact (SIR) vs neural loss (NL%, per band) vs added distortion (SAR).
Seconds of numpy; no VMD, no training beyond closed-form least squares on the train split.

  python neural_loss_check.py > neural_loss_check.txt
"""

from pathlib import Path

import numpy as np

from metrics import bandpass, clean_input_change, neural_loss_report, snr_db

ROOT = Path(__file__).resolve().parents[3] / "complete_dataset" / "klados"
TRAIN = [1, 11, 13, 15, 18, 19, 2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 3, 32, 33, 34, 35,
         36, 39, 4, 40, 42, 43, 46, 47, 50, 51, 52, 6, 7, 8, 9]
TEST = [14, 16, 30, 41, 45, 48, 49, 5]
FR = [0, 1, 2, 3, 10, 11, 16]
NF = [i for i in range(19) if i not in FR]
SEG = slice(2000, 2000 + 3 * 1024)  # the three scored windows are contiguous


def load():
    D = np.load(ROOT / "klados_contaminated_eeg.npy").astype(float)
    C = np.load(ROOT / "klados_pure_eeg.npy").astype(float)
    E = np.concatenate([np.load(ROOT / "klados_heog.npy"), np.load(ROOT / "klados_veog.npy")], 1).astype(float)
    f = lambda x: bandpass(x, 0.5, 40)
    return f(D), f(C), f(E)


def main():
    D, C, E = load()
    Dt = np.concatenate([D[n][:, SEG] for n in TRAIN], -1)
    Ct = np.concatenate([C[n][:, SEG] for n in TRAIN], -1)
    Et = np.concatenate([E[n][:, SEG] for n in TRAIN], -1)
    Wf = np.linalg.solve(Dt @ Dt.T, Dt @ Ct.T).T                 # supervised 19x19 (EEG-only at test)
    Bblind = np.linalg.solve(Et @ Et.T, Et @ Dt.T).T             # train-learned ocular topography
    P = np.eye(19) - Bblind @ np.linalg.pinv(Bblind)             # SSP: project it out (EEG-only at test)

    def low_delete(x, rows):
        y = x.copy()
        y[rows] = x[rows] - bandpass(x[rows], 0.5, 4)
        return y

    methods = {
        "Raw (no cleaning)": lambda x, e: x,
        "Delete <4 Hz, all channels": lambda x, e: low_delete(x, list(range(19))),
        "Delete <4 Hz, frontal only": lambda x, e: low_delete(x, FR),
        "SSP of train-learned ocular topography": lambda x, e: P @ x,
        "Supervised static 19x19 filter": lambda x, e: Wf @ x,
        "[needs EOG] train-pooled EOG regression": lambda x, e: x - Bblind @ e,
    }
    Xs = np.stack([D[n][:, SEG] for n in TEST])
    Ys = np.stack([C[n][:, SEG] for n in TEST])
    Es = np.stack([E[n][:, SEG] for n in TEST])
    print("Klados TEST split, 8 recordings, 3 x 1024 contiguous samples each, 0.5-40 Hz.")
    print("SNR in dB (pooled). SIR/SAR in dB, NL% = neural loss (100*(1-g)); whole head.\n")
    hdr = f"{'method':42s} {'SNR F':>6s} {'SNR NF':>6s} {'SNR all':>7s} {'SIR':>6s} {'SAR':>6s} {'NL%':>6s} {'NLd':>6s} {'NLt':>6s} {'NLa':>6s} {'NLb':>6s} {'CIC%':>6s}"
    print(hdr)
    for name, fn in methods.items():
        O = np.stack([fn(Xs[i], Es[i]) for i in range(len(TEST))])
        r = neural_loss_report(O, Ys, Es)
        cic = clean_input_change(np.stack([fn(Ys[i], np.zeros_like(Es[i])) for i in range(len(TEST))]), Ys)
        print(f"{name:42s} {snr_db(O[:, FR], Ys[:, FR]):6.2f} {snr_db(O[:, NF], Ys[:, NF]):6.2f} {snr_db(O, Ys):7.2f} "
              f"{r['broadband']['SIR']:6.1f} {r['broadband']['SAR']:6.1f} {r['broadband']['neural_loss_pct']:6.1f} "
              f"{r['delta']['neural_loss_pct']:6.1f} {r['theta']['neural_loss_pct']:6.1f} {r['alpha']['neural_loss_pct']:6.1f} "
              f"{r['beta']['neural_loss_pct']:6.1f} {100 * cic['broadband']:6.1f}")
    print("\nCIC% = clean-input change: the method applied to the clean EEG (0 = untouched).")
    print("The EOG-regression row uses EOG at inference: reference only, not a competitor.")


if __name__ == "__main__":
    main()
