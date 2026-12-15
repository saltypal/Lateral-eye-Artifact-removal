"""5 participant folds for OSF + grouped Klados folds paired by index (ADR-005 §1).

OSF: 27 participants (30 sessions; p02, p03 recorded in several studies -> one participant, sessions kept together),
seed 2026; per fold 3 validation participants drawn from the non-test ones. Klados: v5 klados_folds (subject pairs).

  python folds_v6.py --osf DIR/Dataset1_OSF --klados DIR/klados --out osf_folds_v6.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common6 import SEED, load_klados
import klados_folds as kf

N_FOLDS, N_VAL = 5, 3


def session_participant(name):
    return name.split("_")[1]                     # study02_p03_prep -> p03


def osf_folds(sessions):
    parts = sorted({session_participant(s) for s in sessions})
    order = [parts[i] for i in np.random.default_rng(SEED).permutation(len(parts))]
    bins = [order[f::N_FOLDS] for f in range(N_FOLDS)]
    out = []
    for f in range(N_FOLDS):
        test = sorted(bins[f])
        rest = [p for p in order if p not in test]
        rest = [rest[i] for i in np.random.default_rng(SEED + f).permutation(len(rest))]
        out.append(dict(fold=f, test=test, val=sorted(rest[:N_VAL]), train=sorted(rest[N_VAL:])))
    return parts, out


def check(folds, parts, kl_folds, groups):
    for f in folds:
        a, b, c = set(f["train"]), set(f["val"]), set(f["test"])
        assert not (a & b or a & c or b & c), f["fold"]
        assert a | b | c == set(parts), f["fold"]
    assert sorted(p for f in folds for p in f["test"]) == sorted(parts), "every participant tested exactly once"
    kf.check(kl_folds, groups)


def make(sessions, klados_clean):
    parts, folds = osf_folds(sessions)
    groups, mutual = kf.subject_groups(klados_clean)
    kl = kf.grouped_folds(groups)
    check(folds, parts, kl, groups)
    for f, k in zip(folds, kl):
        f["klados"] = dict(train=k["train"], val=k["val"], test=k["test"])
    sess = {s: session_participant(s) for s in sorted(sessions)}
    return dict(seed=SEED, unit="participant", participants=parts, sessions=sess, folds=folds,
                klados_groups=groups, klados_mutual_pairs=mutual)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--osf", required=True)
    p.add_argument("--klados", required=True)
    p.add_argument("--out", default=str(Path(__file__).with_name("osf_folds_v6.json")))
    a = p.parse_args()
    sessions = [q.stem for q in sorted(Path(a.osf).glob("study0*/*_prep.set")) if q.with_suffix(".fdt").exists()]
    _, S, _ = load_klados(a.klados)
    d = make(sessions, S.astype(float))
    Path(a.out).write_text(json.dumps(d, indent=1))
    print(json.dumps({f["fold"]: dict(test=len(f["test"]), val=len(f["val"]), train=len(f["train"]),
                                       kl_test=len(f["klados"]["test"])) for f in d["folds"]}))


if __name__ == "__main__":
    main()
