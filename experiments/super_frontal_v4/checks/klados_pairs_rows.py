"""Klados: verify the channel row order from contamination weights, and find subject pairs (clean-EEG covariance)."""
import numpy as np
r="/mnt/DataBunker/DataBunker_D_Backup/Bunker/BrainComputerInterface/Lateral Eye Dataset/complete_dataset/klados/"
d=np.load(r+"klados_contaminated_eeg.npy").astype(float); c=np.load(r+"klados_pure_eeg.npy").astype(float)
n,C,T=d.shape
h=np.load(r+"klados_heog.npy").reshape(n,-1)[:,:T].astype(float); v=np.load(r+"klados_veog.npy").reshape(n,-1)[:,:T].astype(float)
names="FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()
X=np.stack([h[0],v[0]],1); B,_,_,_=np.linalg.lstsq(X,(d[0]-c[0]).T,rcond=None)
print("row  name  b_HEOG  a_VEOG  |coef|")
for i in np.argsort(-np.hypot(B[0],B[1])): print(f"{i:3d} {names[i]:4s} {B[0,i]:+.3f} {B[1,i]:+.3f} {np.hypot(B[0,i],B[1,i]):.3f}")
# pairing evidence
def zc(a): a=a-a.mean(1,keepdims=True); return a/np.linalg.norm(a,axis=1,keepdims=True)
for nm,sig in [("HEOG",h),("VEOG",v)]:
    R=zc(sig)@zc(sig).T; np.fill_diagonal(R,0)
    print(nm,"max |corr| between different recordings:",np.round(np.sort(np.abs(R).max(1))[::-1][:6],3))
# clean-EEG covariance similarity (log-Euclidean) for subject pairs
from scipy.linalg import logm
L=[]
for k in range(n):
    S=np.cov(c[k]); S=S+1e-6*np.trace(S)/C*np.eye(C); w,U=np.linalg.eigh(S); L.append((U*np.log(w))@U.T)
L=np.array(L).reshape(n,-1); D=np.linalg.norm(L[:,None]-L[None],axis=2); np.fill_diagonal(D,np.inf)
nn=D.argmin(1); mutual=[(i,nn[i]) for i in range(n) if nn[nn[i]]==i and i<nn[i]]
print("mutual nearest-neighbour pairs:",len(mutual)); print(mutual)
srt=np.sort(D,1); print("median ratio 1st/2nd NN distance:",np.round(np.median(srt[:,0]/srt[:,1]),3))
# alpha peak per recording (O1,O2 mean)
from scipy.signal import welch
f,P=welch(c[:,[8,9]].mean(1),fs=200,nperseg=1024); m=(f>=7)&(f<=13); ap=f[m][P[:,m].argmax(1)]
print("pairs alpha peaks:",[(i,j,round(ap[i],2),round(ap[j],2)) for i,j in mutual][:30])
