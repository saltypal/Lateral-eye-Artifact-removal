"""0.5-40 Hz filtered Klados: spatial subspace + complement-reference leakage cancellation + low-pass source prior."""
import sys, numpy as np
from scipy.signal import butter, sosfiltfilt
root = sys.argv[1]
bp = butter(4, [0.5, 40], fs=200, btype="bandpass", output="sos")
X = sosfiltfilt(bp, np.load(f"{root}/klados_contaminated_eeg.npy").astype(float), axis=-1)
S = sosfiltfilt(bp, np.load(f"{root}/klados_pure_eeg.npy").astype(float), axis=-1)
F = X - S
FR = [0, 1, 2, 3, 10, 11, 16]
U, sv, _ = np.linalg.svd(F.transpose(1, 0, 2).reshape(19, -1), full_matrices=False)
print("filtered field energy top1/top2:", np.round(np.cumsum(sv**2)[:2] / (sv**2).sum(), 5))
U2, Uc = U[:, :2], U[:, 2:]
y, leak, ref = (np.einsum("ik,nit->nkt", M, D) for M, D in ((U2, X), (U2, S), (Uc, X)))
print("leakage/artifact energy in subspace (filtered):", round(float((leak**2).sum() / (np.einsum('ik,nit->nkt', U2, F)**2).sum()), 3))
rng = np.random.default_rng(0); idx = rng.permutation(len(X)); tr, te = idx[:40], idx[40:]
def snr(o, s, rows=slice(None)):
    return np.mean([10 * np.log10((s[i][rows] ** 2).sum() / ((o[i][rows] - s[i][rows]) ** 2).sum()) for i in range(len(s))])
L = 20; T = X.shape[-1] - 2 * L; cut = lambda a: a[..., L:L + T]
Z = np.concatenate([np.roll(ref, l, axis=-1) for l in range(-L, L + 1)], 1)[..., L:L + T]
A = Z[tr].transpose(1, 0, 2).reshape(Z.shape[1], -1); b = cut(leak[tr]).transpose(1, 0, 2).reshape(2, -1)
W = np.linalg.solve(A @ A.T + 1e-3 * np.trace(A @ A.T) / len(A) * np.eye(len(A)), A @ b.T)
lhat = np.einsum("fk,nft->nkt", W, Z[te])
Xt, St = cut(X[te]), cut(S[te])
print(f"{'raw':40s} whole {snr(Xt, St):6.2f} frontal {snr(Xt, St, FR):6.2f}")
for name, art in [("projection only", cut(y[te])),
                  ("complement cancel", cut(y[te]) - lhat)] + \
                 [(f"complement cancel + LP {fc} Hz", sosfiltfilt(butter(4, fc, fs=200, output='sos'), cut(y[te]) - lhat, axis=-1)) for fc in (4, 6, 8, 12)] + \
                 [("oracle artifact source (upper bound)", cut(np.einsum('ik,nit->nkt', U2, F[te])))]:
    out = Xt - np.einsum("ik,nkt->nit", U2, art)
    print(f"{name:40s} whole {snr(out, St):6.2f} frontal {snr(out, St, FR):6.2f}")
