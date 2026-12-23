import sys, glob, numpy as np
from pathlib import Path
sys.path.insert(0, '../super_frontal_v3')
import common  # noqa
from common import map_to_19, FRONTAL19, NONFRONTAL19
from eog_clean.data import osf_trials
from metrics import lagged
from vmd_stage import vmd_window
paths = sorted(glob.glob('../../../complete_dataset/Dataset1_OSF/study0[123]/*_prep.set'))[::7][:4]
def r2(sig, eog, L=5):
    A = lagged(eog, L); c, *_ = np.linalg.lstsq(A.T, sig, rcond=None); f = A.T @ c
    return 1 - ((sig-f)**2).sum()/((sig-sig.mean())**2).sum()
res = {}
for p in paths:
    tr, meta = osf_trials(Path(p)); rows = map_to_19(meta['channel_names'])
    for cond, name in [(2, 'horizontal'), (3, 'vertical'), (4, 'blink'), (1, 'rest')]:
        for t in [t for t in tr if t['condition'] == cond][:4]:
            x = np.stack([t['eeg'][r] if r is not None else np.zeros(t['eeg'].shape[1]) for r in rows])
            from osf_prep_stage import vmd_rows; V = vmd_rows(x.astype(float), np.array([r is not None for r in rows]))[0].astype(float)
            ref = t['eyes'][[0]] if cond == 2 else t['eyes'][[1]] if cond in (3, 4) else t['eyes']
            for reg, chans in [('F', FRONTAL19), ('NF', NONFRONTAL19)]:
                for k in range(5):
                    vals = [r2(V[c, k], ref) for c in chans if rows[c] is not None]
                    res.setdefault((name, reg, k), []).extend(vals)
                en = [(V[c, :4]**2).sum(-1)/ (x[c]**2).sum() for c in chans if rows[c] is not None]
                res.setdefault((name, reg, 'energy'), []).extend(en)
print("median R^2 of each VMD mode on the trial's EOG (OSF real, 4 sessions x 4 trials)")
for name in ['horizontal', 'vertical', 'blink', 'rest']:
    for reg in ['F', 'NF']:
        e = np.median(np.array(res[(name, reg, 'energy')]), 0)
        print(f"{name:10s} {reg:2s} R2 per mode", ' '.join('%.2f' % np.median(res[(name, reg, k)]) for k in range(5)), '| energy share m1-4', ' '.join('%.2f' % v for v in e))
