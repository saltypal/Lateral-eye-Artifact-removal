import numpy as np
from scipy.signal import butter, sosfiltfilt
r="/mnt/DataBunker/DataBunker_D_Backup/Bunker/BrainComputerInterface/Lateral Eye Dataset/complete_dataset/klados/"
d=np.load(r+"klados_contaminated_eeg.npy"); c=np.load(r+"klados_pure_eeg.npy")
h=np.load(r+"klados_heog.npy"); v=np.load(r+"klados_veog.npy")
print(d.shape,d.dtype,c.shape,c.dtype,h.shape,v.shape)
d=d.astype(float); c=c.astype(float); h=h.reshape(len(d),-1)[:, :d.shape[-1]].astype(float); v=v.reshape(len(d),-1)[:, :d.shape[-1]].astype(float)
def snr(o,c): return 10*np.log10((c**2).sum()/((o-c)**2).sum())
print("raw input SNR pooled all:", snr(d,c))
print("per-channel raw SNR:", np.round([snr(d[:,i],c[:,i]) for i in range(19)],1))
# oracle: per recording per channel LS of (d-c) on [h,v,1]
res=[];res2=[];res3=[]
out_or=np.empty_like(d); out_reg=np.empty_like(d)
for n in range(len(d)):
    X=np.stack([h[n],v[n],np.ones_like(h[n])],1)
    B,_,_,_=np.linalg.lstsq(X,(d[n]-c[n]).T,rcond=None)
    out_or[n]=d[n]-(X@B).T
    # blind regression: d on [h,v] (classic Gratton/Croft), no clean
    Xc=np.stack([h[n]-h[n].mean(),v[n]-v[n].mean()],1)
    B2,_,_,_=np.linalg.lstsq(Xc,(d[n]-d[n].mean(1,keepdims=True)).T,rcond=None)
    out_reg[n]=d[n]-(Xc@B2).T
print("oracle-LS (uses clean) SNR:", snr(out_or,c))
print("blind per-record EOG regression SNR (no clean used):", snr(out_reg,c))
fr=[0,1,2,3,4,5,6]
print("blind reg per channel:", np.round([snr(out_reg[:,i],c[:,i]) for i in range(19)],1))
# residual of construction: is d-c exactly in span of h,v?
r2=1-((out_or-c)**2).sum()/((d-c)**2).sum(); print("R2 of (d-c) explained by H,V linear:",r2)
print("h-v corr mean", np.mean([np.corrcoef(h[n],v[n])[0,1] for n in range(len(d))]))
print("clean-EOG corr (leak) mean abs:", np.mean([abs(np.corrcoef(c[n,0],v[n])[0,1]) for n in range(len(d))]))
