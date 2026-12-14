import numpy as np
from scipy.signal import butter, sosfiltfilt
r="/mnt/DataBunker/DataBunker_D_Backup/Bunker/BrainComputerInterface/Lateral Eye Dataset/complete_dataset/klados/"
D=np.load(r+"klados_contaminated_eeg.npy").astype(float); C=np.load(r+"klados_pure_eeg.npy").astype(float)
E=np.concatenate([np.load(r+"klados_heog.npy"),np.load(r+"klados_veog.npy")],1).astype(float)
sos=butter(4,[0.5,40],fs=200,btype="bandpass",output="sos")
f=lambda x: sosfiltfilt(sos,x,axis=-1)
D,C,E=f(D),f(C),f(E)
train=[1,11,13,15,18,19,2,20,21,22,23,24,25,26,27,28,29,3,32,33,34,35,36,39,4,40,42,43,46,47,50,51,52,6,7,8,9]
val=[0,10,12,17,31,37,38,44]; test=[14,16,30,41,45,48,49,5]
FR=[0,1,2,3,10,11,16]; NF=[i for i in range(19) if i not in FR]
starts=[2000,3024,4048]; W=1024
def win(X,recs): return np.stack([X[n][...,s:s+W] for n in recs for s in starts])
def snr(o,c): return 10*np.log10((c**2).sum()/((o-c)**2).sum())
def report(name,O,Cc):
    print(f"{name:55s} F={snr(O[:,FR],Cc[:,FR]):6.2f} NF={snr(O[:,NF],Cc[:,NF]):6.2f} ALL={snr(O,Cc):6.2f}")
def reg_apply(x,e,B): 
    xc=x-x.mean(-1,keepdims=True); ec=e-e.mean(-1,keepdims=True); return x-(B@ec)
def ols(x,e,ridge=0):
    xc=x-x.mean(-1,keepdims=True); ec=e-e.mean(-1,keepdims=True)
    return np.linalg.solve(ec@ec.T+ridge*np.eye(2), ec@xc.T).T
for split,recs in [("VAL",val),("TEST",test)]:
    print("=====",split)
    Dw,Cw,Ew=win(D,recs),win(C,recs),win(E,recs)
    report("identity (raw)",Dw,Cw)
    # per-window blind regression (=ModeTeacher gains=1 gate=1)
    O=np.stack([reg_apply(Dw[i],Ew[i],ols(Dw[i],Ew[i])) for i in range(len(Dw))]); report("per-window blind OLS regression (no clean, no training)",O,Cw)
    # prefix calibration: fit on samples 0..2000 of same record
    O=[]
    for n in recs:
        B=ols(D[n][:, :2000],E[n][:, :2000])
        for s in starts: O.append(reg_apply(D[n][:,s:s+W],E[n][:,s:s+W],B))
    report("same-record 10s-prefix blind OLS (causal calibration)",np.stack(O),Cw)
    # pooled training blind coefficients (dirty vs eog on training records)
    Dt,Et=win(D,train),win(E,train)
    xt=np.concatenate([x-x.mean(-1,keepdims=True) for x in Dt],-1); et=np.concatenate([e-e.mean(-1,keepdims=True) for e in Et],-1)
    B=np.linalg.solve(et@et.T,et@xt.T).T
    O=np.stack([reg_apply(Dw[i],Ew[i],B) for i in range(len(Dw))]); report("train-pooled blind OLS coefficients",O,Cw)
    # supervised: fit (d-c) on eog over train (uses clean on train only)
    Ct=win(C,train); at=np.concatenate([ (x-c)-(x-c).mean(-1,keepdims=True) for x,c in zip(Dt,Ct)],-1)
    Bs=np.linalg.solve(et@et.T,et@at.T).T
    O=np.stack([reg_apply(Dw[i],Ew[i],Bs) for i in range(len(Dw))]); report("train-supervised linear (clean used on TRAIN only)",O,Cw)
# coefficient variability across records
Bs=np.stack([np.linalg.lstsq(np.stack([E[n,0],E[n,1],np.ones(5401)],1),(D[n]-C[n]).T,rcond=None)[0][:2].T for n in range(53)])
print("true mixing coef FP1 H,V across records: mean",Bs[:,0].mean(0)," std",Bs[:,0].std(0))
print("true coef CV per channel (V axis):",np.round(Bs[:,:,1].std(0)/abs(Bs[:,:,1].mean(0)),2))
print("\n##### UNCENTERED application (no per-window mean removal; data already high-passed)")
def apply_nc(x,e,B): return x-B@e
def ols_nc(x,e): return np.linalg.solve(e@e.T,e@x.T).T
for split,recs in [("VAL",val),("TEST",test)]:
    print("=====",split)
    Dw,Cw,Ew=win(D,recs),win(C,recs),win(E,recs)
    O=np.stack([apply_nc(Dw[i],Ew[i],ols_nc(Dw[i],Ew[i])) for i in range(len(Dw))]); report("per-window blind OLS, uncentered",O,Cw)
    O=[]
    for n in recs:
        B=ols_nc(D[n][:, 200:2000],E[n][:, 200:2000])
        for s in starts: O.append(apply_nc(D[n][:,s:s+W],E[n][:,s:s+W],B))
    report("same-record 9s-prefix blind OLS, uncentered",np.stack(O),Cw)
    Dt,Et,Ct=win(D,train),win(E,train),win(C,train)
    xt=np.concatenate(list(Dt),-1); et=np.concatenate(list(Et),-1); ct=np.concatenate(list(Ct),-1)
    B=np.linalg.solve(et@et.T,et@xt.T).T
    O=np.stack([apply_nc(Dw[i],Ew[i],B) for i in range(len(Dw))]); report("train-pooled blind OLS, uncentered (no clean labels)",O,Cw)
    Bs=np.linalg.solve(et@et.T,et@(xt-ct).T).T
    O=np.stack([apply_nc(Dw[i],Ew[i],Bs) for i in range(len(Dw))]); report("train-supervised linear, uncentered",O,Cw)
print("\n##### EEG-ONLY at runtime (EOG used only in training to learn the ocular spatial subspace)")
Dt,Et=win(D,train),win(E,train)
xt=np.concatenate(list(Dt),-1); et=np.concatenate(list(Et),-1)
B=np.linalg.solve(et@et.T,et@xt.T).T          # 19x2 learned blind on train (no clean)
P=np.eye(19)-B@np.linalg.pinv(B)                # project out ocular subspace (SSP-like)
for split,recs in [("VAL",val),("TEST",test)]:
    Dw,Cw=win(D,recs),win(C,recs)
    report(f"{split} EEG-only SSP: project out train-learned 2D ocular topography",np.einsum('ij,njt->nit',P,Dw),Cw)
    # regularised: estimate e_hat by ridge from EEG, then subtract B e_hat
    lam=np.trace(B.T@B)*0.05
    Wr=np.linalg.solve(B.T@B+lam*np.eye(2),B.T)
    report(f"{split} EEG-only ridge-reconstructed EOG then subtract",np.einsum('ij,njt->nit',np.eye(19)-B@Wr,Dw),Cw)
    # EEG-only linear Wiener spatial filter trained on train with clean targets (upper bound for static linear EEG-only)
Ct=win(C,train); ct=np.concatenate(list(Ct),-1)
Wf=np.linalg.solve(xt@xt.T, xt@ct.T).T
for split,recs in [("VAL",val),("TEST",test)]:
    Dw,Cw=win(D,recs),win(C,recs)
    report(f"{split} EEG-only supervised static spatial filter 19x19",np.einsum('ij,njt->nit',Wf,Dw),Cw)
