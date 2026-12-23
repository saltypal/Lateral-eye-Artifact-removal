import sys, numpy as np
sys.path.insert(0, '../super_frontal_v3')
import common  # noqa
from neural_loss_check import load, TEST, FR, NF
from metrics import lagged, neural_loss_report, snr_db
from vmd_stage import vmd_window
D, C, E = load()
W = 1536; starts = [1488, 2512, 3536]   # cache windows: 512 context + 1024 scored
SC = slice(512, 1536)
X = np.stack([D[n][:, s:s+W] for n in TEST for s in starts]); Y = np.stack([C[n][:, s:s+W] for n in TEST for s in starts]); EO = np.stack([E[n][:, s:s+W] for n in TEST for s in starts])
V = np.stack([vmd_window(x)[0] for x in X]).astype(float)   # (24,19,5,T)
def fit_remove(sig, eog, L=5):
    A = lagged(eog, L); coef, *_ = np.linalg.lstsq(A.T, sig, rcond=None); return A.T @ coef
# per-mode ocular share (R^2 of mode on lagged EOG) and share of true artifact energy per mode
art = X - Y
print("mode  R2(frontal)  R2(nonfrontal)  energy share of dirty (frontal)")
for k in range(5):
    r2f, r2n, en = [], [], []
    for w in range(len(X)):
        for c in range(19):
            m = V[w, c, k]; f = fit_remove(m, EO[w]); r2 = 1 - ((m-f)**2).sum()/((m-m.mean())**2).sum()
            (r2f if c in FR else r2n).append(r2)
    en = (V[:, FR, k]**2).sum() / (X[:, FR]**2).sum()
    print(k+1, '%.3f'%np.median(r2f), '%.3f'%np.median(r2n), '%.3f'%en)
# oracle (EOG at hand) per-window removal: broadband vs per-mode
Ob, Om = X.copy(), X.copy()
for w in range(len(X)):
    for c in range(19):
        Ob[w, c] = X[w, c] - fit_remove(X[w, c], EO[w])
        Om[w, c] = X[w, c] - sum(fit_remove(V[w, c, k], EO[w]) for k in range(5))
for name, O in [('raw', X), ('oracle broadband per-window regression', Ob), ('oracle per-mode per-window regression', Om)]:
    r = neural_loss_report(O[..., SC], Y[..., SC], EO[..., SC])
    print(f"{name:42s} F {snr_db(O[:,FR][...,SC],Y[:,FR][...,SC]):6.2f} NF {snr_db(O[:,NF][...,SC],Y[:,NF][...,SC]):6.2f} SIR {r['broadband']['SIR']:5.1f} NL {r['broadband']['neural_loss_pct']:5.1f} NLd {r['delta']['neural_loss_pct']:5.1f} NLt {r['theta']['neural_loss_pct']:5.1f} NLa {r['alpha']['neural_loss_pct']:5.1f}")
