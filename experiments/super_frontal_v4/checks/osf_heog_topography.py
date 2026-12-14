"""Sign of the HEOG coefficient at F7 vs F8 on real OSF horizontal trials (vs Klados: both +0.22)."""
import sys, glob, numpy as np
from pathlib import Path
sys.path.insert(0, '../../super_frontal_v3')
import common  # noqa
from common import map_to_19, NAMES19
from eog_clean.data import osf_trials
paths = sorted(glob.glob('../../../../complete_dataset/Dataset1_OSF/study0[123]/*_prep.set'))[::3][:8]
iF7, iF8, iF3, iF4 = [NAMES19.index(n) for n in ('F7', 'F8', 'F3', 'F4')]
out = []
for p in paths:
    tr, meta = osf_trials(Path(p)); rows = map_to_19(meta['channel_names'])
    hz = [t for t in tr if t['condition'] == 2]
    X = np.concatenate([t['eeg'] for t in hz], 1).astype(float); E = np.concatenate([t['eyes'] for t in hz], 1).astype(float)
    E = E - E.mean(1, keepdims=True)
    def coef(i):
        if rows[i] is None: return np.nan
        y = X[rows[i]] - X[rows[i]].mean(); c, *_ = np.linalg.lstsq(E.T, y, rcond=None); return c[0]
    out.append([coef(i) for i in (iF7, iF8, iF3, iF4)])
    print(Path(p).stem, 'HEOG coef F7 %+.3f F8 %+.3f F3 %+.3f F4 %+.3f' % tuple(out[-1]))
o = np.array(out); print('sessions with opposite F7/F8 sign:', int(np.sum(np.sign(o[:, 0]) != np.sign(o[:, 1]))), 'of', len(o))
