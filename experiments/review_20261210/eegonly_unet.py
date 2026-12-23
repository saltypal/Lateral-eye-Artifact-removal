"""EEG-only (no EOG at inference) artifact-removal baseline on Klados.
Training may use EOG + clean from TRAIN recordings only, to synthesise
unlimited semi-simulated pairs. Val selects checkpoint; test reported once."""
import sys, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
mode=sys.argv[1]   # 'aug' | 'fixed'
steps=int(sys.argv[2]); torch.set_num_threads(int(sys.argv[3])); torch.manual_seed(0); rng=np.random.default_rng(0)
r="/mnt/DataBunker/DataBunker_D_Backup/Bunker/BrainComputerInterface/Lateral Eye Dataset/complete_dataset/klados/"
D=np.load(r+"klados_contaminated_eeg.npy").astype(float); C=np.load(r+"klados_pure_eeg.npy").astype(float)
E=np.concatenate([np.load(r+"klados_heog.npy"),np.load(r+"klados_veog.npy")],1).astype(float)
sos=butter(4,[0.5,40],fs=200,btype="bandpass",output="sos"); f=lambda x: sosfiltfilt(sos,x,axis=-1)
D,C,E=f(D),f(C),f(E)
train=[1,11,13,15,18,19,2,20,21,22,23,24,25,26,27,28,29,3,32,33,34,35,36,39,4,40,42,43,46,47,50,51,52,6,7,8,9]
val=[0,10,12,17,31,37,38,44]; test=[14,16,30,41,45,48,49,5]
FR=[0,1,2,3,10,11,16]; NF=[i for i in range(19) if i not in FR]
L=768; S=1024; starts=[2000,3024,4048]
# ocular topography learned from TRAIN dirty vs EOG only (no clean labels needed)
xt=np.concatenate([D[n] for n in train],-1); et=np.concatenate([E[n] for n in train],-1)
B=np.linalg.solve(et@et.T,et@xt.T).T
def batch(bs):
    X=np.empty((bs,19,L)); Y=np.empty((bs,19,L))
    for i in range(bs):
        if mode=="fixed":   # only the original 111 fixed training windows (like current project)
            n=train[rng.integers(len(train))]; s=starts[rng.integers(3)]-512+rng.integers(0,1536-L)
            X[i]=D[n][:,s:s+L]; Y[i]=C[n][:,s:s+L]; continue
        n=train[rng.integers(len(train))]; s=rng.integers(0,5401-L); c=C[n][:,s:s+L]
        m=train[rng.integers(len(train))]; t=rng.integers(0,5401-L); e=E[m][:,t:t+L]*rng.uniform(0.5,1.5,(2,1))
        Bj=B*(1+0.25*rng.standard_normal(B.shape))   # topography jitter -> not tied to one mixing matrix
        X[i]=c+Bj@e; Y[i]=c
    return X,Y
def norm(X):
    s=np.sqrt((X**2).mean((1,2),keepdims=True))+1e-8; return X/s,s
class Res(nn.Module):
    def __init__(s,c,d): super().__init__(); s.a=nn.Conv1d(c,c,7,padding=3*d,dilation=d); s.b=nn.Conv1d(c,c,7,padding=3*d,dilation=d); s.n=nn.GroupNorm(8,c)
    def forward(s,x): return x+s.b(F.gelu(s.n(s.a(F.gelu(x)))))
class UNet(nn.Module):
    def __init__(s,w=32):
        super().__init__()
        s.inp=nn.Conv1d(19,w,7,padding=3)
        s.e1=nn.Sequential(Res(w,1),Res(w,2)); s.d1=nn.Conv1d(w,2*w,4,2,1)
        s.e2=nn.Sequential(Res(2*w,1),Res(2*w,4)); s.d2=nn.Conv1d(2*w,4*w,4,2,1)
        s.mid=nn.Sequential(Res(4*w,1),Res(4*w,4),Res(4*w,8))
        s.u2=nn.ConvTranspose1d(4*w,2*w,4,2,1); s.f2=nn.Sequential(nn.Conv1d(4*w,2*w,1),Res(2*w,1))
        s.u1=nn.ConvTranspose1d(2*w,w,4,2,1); s.f1=nn.Sequential(nn.Conv1d(2*w,w,1),Res(w,1))
        s.out=nn.Conv1d(w,19,1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s,x):
        h0=s.e1(s.inp(x)); h1=s.e2(s.d1(h0)); h=s.mid(s.d2(h1))
        h=s.f2(torch.cat([s.u2(h),h1],1)); h=s.f1(torch.cat([s.u1(h),h0],1))
        return x-s.out(h)      # predict artifact, subtract (residual)
def snr(o,c): return 10*np.log10((c**2).sum()/((o-c)**2).sum())
def evaluate(model,recs):
    X=np.stack([D[n][:,s-512:s+S] for n in recs for s in starts]); Cw=np.stack([C[n][:,s:s+S] for n in recs for s in starts])
    Xn,sc=norm(X)
    with torch.no_grad(): O=model(torch.tensor(Xn,dtype=torch.float32)).numpy()*sc
    O=O[...,-S:]; return dict(F=snr(O[:,FR],Cw[:,FR]),NF=snr(O[:,NF],Cw[:,NF]),ALL=snr(O,Cw)),O
model=UNet(); print("params",sum(p.numel() for p in model.parameters()))
opt=torch.optim.AdamW(model.parameters(),2e-3,weight_decay=1e-4); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
best=(-1e9,None); t0=time.time(); log=[]
for it in range(1,steps+1):
    X,Y=batch(16); Xn,sc=norm(X); Yn=Y/sc
    xb=torch.tensor(Xn,dtype=torch.float32); yb=torch.tensor(Yn,dtype=torch.float32)
    loss=F.mse_loss(model(xb),yb); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    if it%200==0 or it==steps:
        model.eval(); v,_=evaluate(model,val); model.train()
        if v["ALL"]>best[0]: best=(v["ALL"],{k:x.clone() for k,x in model.state_dict().items()},it)
        log.append(dict(step=it,loss=float(loss),val=v,t=time.time()-t0)); print(log[-1],flush=True)
model.load_state_dict(best[1]); model.eval()
v,_=evaluate(model,val); t,O=evaluate(model,test)
# clean-input preservation: feed clean EEG, measure relative change
Xc=np.stack([C[n][:,s-512:s+S] for n in test for s in starts]); Xn,sc=norm(Xc)
with torch.no_grad(): Oc=model(torch.tensor(Xn,dtype=torch.float32)).numpy()*sc
Cw=Xc[...,-S:]; pres=float(np.sqrt(((Oc[...,-S:]-Cw)**2).sum()/(Cw**2).sum()))
res=dict(mode=mode,best_step=best[2],val=v,test=t,clean_input_rel_change=pres)
print("FINAL",json.dumps(res)); json.dump(res,open(f"result_{mode}.json","w"),indent=1)
