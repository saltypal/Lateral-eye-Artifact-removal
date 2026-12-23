"""(copied from super_frontal_v4 for the flat Kaggle layout) Klados 5-fold CV grouped by recovered subject pair (ADR-001, G1).

Klados = 54 recordings from 27 subjects (53 in our copy). Subject IDs are not shipped, so groups are
the connected components of
  (a) mutual nearest neighbours of clean-EEG spatial covariance (log-Euclidean distance), and
  (b) adjacent index pairs (2k, 2k+1) -- 14 of the 17 mutual pairs are adjacent.
Over-grouping only removes leakage; it never adds it.
"""

import numpy as np

N_FOLDS, SEED, N_VAL = 5, 2026, 5


def logm_cov(x):
    S = np.cov(x)
    S = S + 1e-6 * np.trace(S) / len(S) * np.eye(len(S))
    w, U = np.linalg.eigh(S)
    return (U * np.log(w)) @ U.T


def subject_groups(clean):
    n = len(clean)
    L = np.array([logm_cov(c).ravel() for c in clean])
    D = np.linalg.norm(L[:, None] - L[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mutual = [(i, int(nn[i])) for i in range(n) if nn[nn[i]] == i and i < nn[i]]
    adjacent = [(2 * k, 2 * k + 1) for k in range(n // 2)]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in mutual + adjacent:
        parent[find(a)] = find(b)
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    groups = sorted(sorted(g) for g in comps.values())
    return groups, mutual


def grouped_folds(groups):
    rng = np.random.default_rng(SEED)
    order = [groups[i] for i in rng.permutation(len(groups))]
    bins = [[] for _ in range(N_FOLDS)]
    for g in sorted(order, key=len, reverse=True):          # largest first, stable on the permuted order
        min(bins, key=lambda b: sum(map(len, b))).append(g)
    out = []
    for f in range(N_FOLDS):
        test = sorted(i for g in bins[f] for i in g)
        rest = [g for b in range(N_FOLDS) if b != f for g in bins[b]]
        rest = [rest[i] for i in np.random.default_rng(SEED + f).permutation(len(rest))]
        val = []
        while len(val) < N_VAL:
            val += rest.pop(0)
        train = sorted(i for g in rest for i in g)
        out.append(dict(fold=f, train=train, val=sorted(val), test=test))
    return out


def check(folds, groups):
    for f in folds:
        sets = [set(f["train"]), set(f["val"]), set(f["test"])]
        for g in groups:
            assert sum(bool(s & set(g)) for s in sets) == 1, (f["fold"], g)
    tests = sorted(i for f in folds for i in f["test"])
    assert tests == sorted(i for g in groups for i in g), "every recording tested exactly once"
