"""Matched comparison (27 posterior sites, k=3,4) as step6r, with cached class statistics.
arms: selection features = full | clean_cpz | native_avg | native ; always refit+test on native features, shared mask C."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; REPO=HERE.parent; FEAT=Path(os.environ.get("STEP6T_FEATURES",HERE/"features"))
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
import numpy as np,json,glob,time
from sklearn.model_selection import GroupKFold
P=str(FEAT)+os.sep
MAP=open(REPO/'audit/STAGE_1_DATASET_QUALIFICATION/EEG_CHANNEL_MAPPING.csv')
import pandas as pd
m=pd.read_csv(MAP); SITES=m[(m.dataset_id=="SOCIAL_MEMORY_VR")&(m.signal_role=="EEG")].drop_duplicates("native_label").native_label.tolist()
CH=SITES+["CPz"]; POOL=[i for i,c in enumerate(CH) if c.startswith(("CP","TP","P","O")) and c!="CPz"]; assert len(POOL)==27
PN=[CH[i] for i in POOL]
ARMS=["full","clean_cpz","native_avg","native"]
subs=sorted(f[len(P):-4] for f in glob.glob(P+"*.npz"))
def zs(X): s=X.std(0); return (X-X.mean(0))/np.where(s>0,s,1)
def load(maskfn=None):
    D={}
    for s in subs:
        z=np.load(P+s+".npz"); fl=z["flat"][:,POOL].any(1)|(z["ptp"][:,POOL]>150).any(1); k=z["keep"]&~fl
        d=dict(k=k,ptp=z["eog_ptp"],sess=z["sess"],cue=z["cue"])
        if maskfn is not None: k=k&maskfn(z)
        kk=np.repeat(k,2); d["n"]=int(k.sum())
        d["y"]=np.tile([0,1],k.sum()); d["s"]=np.repeat(z["sess"][k],2); d["c"]=np.repeat(z["cue"][k],2); d["row"]=np.where(k)[0]
        for a in ARMS: d[a]=zs(z[a][kk][:,POOL].reshape(kk.sum(),-1).astype(float)) if k.sum()>1 else None
        E=zs(np.nan_to_num(z["eog_pre"][kk].reshape(kk.sum(),-1).astype(float))) if k.sum()>1 else None; d["E"]=E
        D[s]=d
    return D
def suff(X,yy):   # n, sum, cross-product per class
    return [((yy==c).sum(),X[yy==c].sum(0),X[yy==c].T@X[yy==c]) for c in (0,1)]
def add(L): return [tuple(sum(l[c][j] for l in L) for j in range(3)) for c in (0,1)]
def stat(S): 
    n=np.array([S[c][0] for c in (0,1)],float); M=np.stack([S[c][1]/n[c] for c in (0,1)]); C=[S[c][2]/n[c]-np.outer(M[c],M[c]) for c in (0,1)]
    return n,M,C
def oas(S,n):
    p=len(S); al=(S*S).mean(); mu=np.trace(S)/p; den=(n+1)*(al-mu*mu/p); sh=1. if den==0 else min((al+mu*mu)/den,1.)
    o=(1-sh)*S; o.flat[::p+1]+=sh*mu; return o
def fit(st,ix):
    n,M,C=st; pr=n/n.sum(); g=np.ix_(ix,ix); K=pr[0]*oas(C[0][g],n[0])+pr[1]*oas(C[1][g],n[1]); Mi=M[:,ix]
    w=np.linalg.solve(K,Mi[1]-Mi[0]); return w,-.5*(w@(Mi[1]+Mi[0]))+np.log(pr[1]/pr[0])
def ba(y,p): return .5*(p[y==1].mean()+1-p[y==0].mean())
IX=lambda sel:np.concatenate([np.arange(9*c,9*c+9) for c in sel])
class Arm:
    def __init__(s,D,a):
        s.D=D;s.a=a;s.S={p:suff(D[p][a],D[p]["y"]) for p in D}; s.ch={}; s.memo={}
        for p in D:
            d=D[p];X=d[a];ch=np.full(len(X),-1)
            for ss in (0,1):
                for i,t in enumerate(np.array_split(np.unique(d["c"][d["s"]==ss]),5)): ch[(d["s"]==ss)&np.isin(d["c"],t)]=i
            L=[]
            for i in range(5):
                tr,te=ch!=i,ch==i
                if len(set(d["s"][tr]))<2 or len(set(d["s"][te]))<2: continue
                L.append((stat(suff(X[tr],d["s"][tr])),X[te],d["s"][te]))
            s.ch[p]=L
    def ses(s,key):    # per-participant block BA; independent of the partition, so cached
        if key not in s.memo:
            ix=IX(key);o={}
            for p in s.D:
                v=[]
                for st,X,q in s.ch[p]:
                    w,b=fit(st,ix); v.append(ba(q,X[:,ix]@w+b>0))
                o[p]=np.mean(v) if v else np.nan
            s.memo[key]=o
        return s.memo[key]
def inner(trs,D,mainrows):
    # as step6: GroupKFold over rows of the full-montage-kept windows, groups = participants
    g=np.concatenate([[p]*mainrows[p] for p in trs])
    return [(sorted(set(g[a])),sorted(set(g[b]))) for a,b in GroupKFold(5,shuffle=True,random_state=0).split(g,groups=g)]
def sfs(A,inn,trs,K=4):
    D=A.D; st=[stat(add([A.S[p] for p in a])) for a,_ in inn]; wp={p:0. for p in trs}
    for a,_ in inn:
        for p in a: wp[p]+=1/(len(a)*5)
    def F(sel):
        key=tuple(sorted(sel)); ix=IX(key); b=[]
        for (_,te),s in zip(inn,st):
            w,b0=fit(s,ix); b.append(np.mean([ba(D[p]["y"],D[p][A.a][:,ix]@w+b0>0) for p in te]))
        o=A.ses(key); ws=[(wp[p],o[p]) for p in trs if np.isfinite(o[p])]
        bs=sum(x*y for x,y in ws)/sum(x for x,_ in ws)
        return 1-np.mean(b)+.05*len(key)/60+.5*max(0,bs-.5)
    cur=[]
    while len(cur)<K:
        c=[i for i in range(27) if i not in cur]; cur.append(c[int(np.argmin([F(cur+[i]) for i in c]))])
    return cur
def test(D,trs,tes,sel,reg=False,a="native"):
    ix=IX(sel)
    if reg:
        X=np.concatenate([D[p][a][:,ix] for p in trs]);E=np.concatenate([D[p]["E"] for p in trs]);y=np.concatenate([D[p]["y"] for p in trs])
        B=np.linalg.lstsq(np.c_[np.ones(len(E)),E],X,rcond=None)[0]; f=lambda p:D[p][a][:,ix]-np.c_[np.ones(len(D[p]["E"])),D[p]["E"]]@B
        w,b=fit(stat(suff(X-np.c_[np.ones(len(E)),E]@B,y)),np.arange(len(ix)))
        return {p:float(ba(D[p]["y"],f(p)@w+b>0)) for p in tes}
    w,b=fit(stat(add([suff(D[p][a][:,ix],D[p]["y"]) for p in trs])),np.arange(len(ix)))
    return {p:float(ba(D[p]["y"],D[p][a][:,ix]@w+b>0)) for p in tes}
def outer(seed): 
    u=np.array(subs); return [(list(u[a]),list(u[b])) for a,b in GroupKFold(10,shuffle=True,random_state=seed).split(np.zeros(len(u)),groups=u)]
