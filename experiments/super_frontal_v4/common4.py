"""Shared setup for Super Frontal v4 (paths, channel groups, OSF split). Works in the repo and flat on Kaggle."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "src", HERE.parent / "super_frontal_v3", HERE.parent / "vmd_mode_gan_20261211",
          HERE.parents[1] / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import FRONTAL19, NAMES19, NONFRONTAL19, map_to_19  # noqa: E402,F401  (v3 contract)

FS = 200
# left-hemisphere rows of the 19-channel contract (odd 10-20 numbers); midline excluded
LEFT19 = [NAMES19.index(n) for n in ("FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5")]
RIGHT19 = [NAMES19.index(n) for n in ("FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6")]


def osf_split():
    """Participant-level OSF split fixed by v3 E2 (seed 2026): 17 train / 3 val / 7 test."""
    return json.loads((HERE / "osf_split.json").read_text())
