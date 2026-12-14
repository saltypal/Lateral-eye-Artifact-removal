"""Fixed 5-fold recording-level cross-validation over all 53 Klados recordings.

Each fold: ~10-11 test recordings, 5 validation recordings (checkpoint selection only),
the rest for training. Every recording is tested exactly once across the 5 folds.
Subject identity is unknown in this copy of Klados (54 recordings / 27 subjects in the
original paper), so two recordings of one subject may fall on both sides of a split.
That limitation is stated in the paper; it applies equally to every compared arm.
"""

import numpy as np

N_RECORDINGS = 53
N_FOLDS = 5
SEED = 2026
FRONTAL = [0, 1, 2, 3, 10, 11, 16]
STARTS = [2000, 3024, 4048]  # project's original scored windows
CONTEXT, SCORED = 512, 1024
WINDOW = CONTEXT + SCORED


def folds():
    order = np.random.default_rng(SEED).permutation(N_RECORDINGS)
    groups = np.array_split(order, N_FOLDS)
    out = []
    for f in range(N_FOLDS):
        test = sorted(int(i) for i in groups[f])
        rest = [int(i) for i in order if int(i) not in test]
        val = sorted(rest[:5])
        train = sorted(rest[5:])
        out.append(dict(fold=f, train=train, val=val, test=test))
    return out


if __name__ == "__main__":
    for f in folds():
        print(f["fold"], len(f["train"]), len(f["val"]), len(f["test"]), f["test"])
