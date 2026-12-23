"""Signal-model check on Klados: rank of the artifact field, instantaneous mixing, oracle ceilings."""
import sys, numpy as np
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, sys.argv[2])  # super_frontal_v3 (tv.py)
import tv
root = sys.argv[1]
X = np.load(f"{root}/klados_contaminated_eeg.npy").astype(float)
S = np.load(f"{root}/klados_pure_eeg.npy").astype(float)
E = np.stack([np.load(f"{root}/klados_{a}.npy").reshape(len(X), -1) for a in ("heog", "veog")], 1).astype(float)
print("shapes", X.shape, E.shape)
F = X - S
FR = [0, 1, 2, 3, 10, 11, 16]; MID = [4, 5, 17, 12, 13, 14, 15]; POST = [6, 7, 8, 9, 18]
Fc = F.transpose(1, 0, 2).reshape(19, -1)
sv = np.linalg.svd(Fc, compute_uv=False) ** 2
print("artifact-field energy in top 1..4 spatial components:", np.round(np.cumsum(sv)[:4] / sv.sum(), 6))
Ec = E.transpose(1, 0, 2).reshape(2, -1)
B, *_ = np.linalg.lstsq(Ec.T, Fc.T, rcond=None)
r2 = 1 - ((Fc - B.T @ Ec) ** 2).sum() / (Fc ** 2).sum()
print("instantaneous global F = B*[HEOG,VEOG] R2:", round(r2, 6))
U, _, _ = np.linalg.svd(Fc, full_matrices=False); U2 = U[:, :2]

def snr(o, s, rows=slice(None)):
    return np.mean([10 * np.log10((s[i][rows] ** 2).sum() / ((o[i][rows] - s[i][rows]) ** 2).sum()) for i in range(len(s))])

def report(name, O):
    print(f"{name:44s} whole {snr(O, S):6.2f}  frontal {snr(O, S, FR):6.2f}  middle {snr(O, S, MID):6.2f}  posterior {snr(O, S, POST):6.2f}")

report("raw", X)
P = np.eye(19) - U2 @ U2.T
report("oracle subspace projection (I-UU')x", np.einsum("ij,njt->nit", P, X))
O = []
for x, f in zip(X, F):
    Rxx, Rff = x @ x.T, f @ f.T
    O.append(x - Rff @ np.linalg.solve(Rxx, x))
report("oracle spatial MWF (true covariances)", np.array(O))
src = np.einsum("ik,nit->nkt", U2, X)          # virtual ocular channels (neural leakage included)
sos = butter(4, 4, fs=200, output="sos")
report("oracle subspace + low-pass 4 Hz sources", X - np.einsum("ik,nkt->nit", U2, sosfiltfilt(sos, src, axis=-1)))
for lam in (5.0, 20.0, 50.0):
    tvs = np.array([[tv.tv1d(np.ascontiguousarray(r), lam) for r in s_] for s_ in src])
    report(f"oracle subspace + TV(lam={lam}) sources", X - np.einsum("ik,nkt->nit", U2, tvs))
leak = np.einsum("ik,nit->nkt", U2, S)
print("neural leakage into the 2-dim ocular subspace: energy ratio leak/artifact =",
      round(float((leak ** 2).sum() / (np.einsum('ik,nit->nkt', U2, F) ** 2).sum()), 4))
Bt = B.T
report("oracle EOG regression (circular ceiling)", X - np.einsum("ik,nkt->nit", Bt, E))
