"""Rebuild the v3 OSF prep (real trials + OSF-SemiSim, same seeds and participant split) from the raw dataset,
skipping the 19-channel VMD that SF5 does not use. Lets accounts without access to account A's sf3-osf-prep
output run the SF5 pipeline end to end.

  python osf_raw_prep.py --osf DIR/Dataset1_OSF --out DIR [--workers N]
"""
import numpy as np

import osf_prep_stage as op


def no_vmd(x, mask):
    C, T = x.shape
    return np.zeros((C, op.K + 1, T), np.float32), np.zeros((C, op.K), np.float32), 0


op.vmd_rows = no_vmd

if __name__ == "__main__":
    op.main()
