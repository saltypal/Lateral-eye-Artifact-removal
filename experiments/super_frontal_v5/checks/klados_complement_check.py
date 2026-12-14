"""Does the artifact-free complement subspace predict neural leakage in the ocular subspace? (train 40 / test 13 recordings)"""
import sys, numpy as np
root = sys.argv[1]
X = np.load(f"{root}/klados_contaminated_eeg.npy").astype(float)
S = np.load(f"{root}/klados_pure_eeg.npy").astype(float)
F = X - S
U, _, _ = np.linalg.svd(F.transpose(1, 0, 2).reshape(19, -1), full_matrices=False)
U2, Uc = U[:, :2], U[:, 2:]
y = np.einsum("ik,nit->nkt", U2, X)            # virtual ocular channels = artifact + leakage
leak = np.einsum("ik,nit->nkt", U2, S)
ref = np.einsum("ik,nit->nkt", Uc, X)          # complement: artifact-free on Klados
assert np.allclose(np.einsum("ik,nit->nkt", Uc, F), 0, atol=1e-6 * np.abs(F).max())
rng = np.random.default_rng(0); idx = rng.permutation(len(X)); tr, te = idx[:40], idx[40:]
def feats(R, L):
    T = R.shape[-1]; cols = []
    for l in range(-L, L + 1):
        cols.append(np.roll(R, l, axis=-1))
    Z = np.concatenate(cols, 1)                  # (n, 17*(2L+1), T)
    return Z[..., L:T - L], L
def snr(o, s):
    return np.mean([10 * np.log10((s[i] ** 2).sum() / ((o[i] - s[i]) ** 2).sum()) for i in range(len(s))])
print("test raw whole SNR", round(snr(X[te], S[te]), 2))
for L in (0, 5, 20, 50):
    Z, L = feats(ref, L); T = Z.shape[-1]
    A = Z[tr].transpose(1, 0, 2).reshape(Z.shape[1], -1); b = leak[tr][..., L:L + T].transpose(1, 0, 2).reshape(2, -1)
    W = np.linalg.solve(A @ A.T + 1e-3 * np.trace(A @ A.T) / len(A) * np.eye(len(A)), A @ b.T)
    lhat = np.einsum("fk,nft->nkt", W, Z[te])
    art = y[te][..., L:L + T] - lhat
    out = X[te][..., L:L + T] - np.einsum("ik,nkt->nit", U2, art)
    rem = 1 - ((leak[te][..., L:L + T] - lhat) ** 2).sum() / (leak[te][..., L:L + T] ** 2).sum()
    print(f"lags +-{L:3d}: leakage explained {rem:6.3f}  test whole SNR {snr(out, S[te][..., L:L + T]):6.2f}")
