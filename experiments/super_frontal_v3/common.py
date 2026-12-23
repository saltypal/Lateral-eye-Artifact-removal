"""Shared constants for Super Frontal v3 (channel contract, regions, VMD settings)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "src", HERE.parents[1] / "src", HERE.parent / "vmd_mode_gan_20261211"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FS = 200
K, ALPHA, MAX_IT = 4, 2000, 1000          # identical to the existing Klados VMD caches

# 19-channel 10-20 contract in Klados row order (FRONTAL rows 0,1,2,3,10,11,16).
NAMES19 = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}   # modern names used by OSF
FRONTAL19 = [0, 1, 2, 3, 10, 11, 16]
NONFRONTAL19 = [i for i in range(19) if i not in FRONTAL19]
REGIONS19 = {"frontal": FRONTAL19, "nonfrontal": NONFRONTAL19}


def map_to_19(names):
    """Row index in `names` for each of the 19 contract channels (None if absent)."""
    upper = [n.strip().upper() for n in names]
    rows = []
    for n in NAMES19:
        alt = ALIASES.get(n)
        if n in upper:
            rows.append(upper.index(n))
        elif alt and alt in upper:
            rows.append(upper.index(alt))
        else:
            rows.append(None)
    return rows


def regions_present(mask):
    """Region -> available contract rows, given a boolean availability mask of length 19."""
    return {r: [i for i in rows if mask[i]] for r, rows in REGIONS19.items()}
