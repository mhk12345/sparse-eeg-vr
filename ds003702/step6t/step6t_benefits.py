"""Post hoc, 20 outer partitions, shared trial mask: (1) eye proxies alone, EEG alone and both together, for 3-4 selected or random posterior sites and for whole montages;
(2) correct decisions per 100 recorded windows of each headset montage (rejected windows count as no decision), from the saved step 6n and 6q results."""
from step6t_common import *
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
D=load(); C60={}
for p in subs:
    z=np.load(P+p+".npz"); kk=np.repeat(D[p]["k"],2); C60[p]=zs(z["full"][kk].reshape(kk.sum(),-1).astype(float))
SEL=pd.read_csv(HERE/"step6t_partitions.csv"); SEL=SEL[SEL.testfeat=="native"].drop_duplicates(["arm","seed","fold","k"]).set_index(["arm","seed","fold","k"]).channels
JOINT={(s,p):np.hstack([D[p]["E"],D[p][s]]) for s in ("native","clean_cpz") for p in subs}; SJ={k:suff(X,D[k[1]]["y"]) for k,X in JOINT.items()}
E60={p:np.hstack([D[p]["E"],C60[p]]) for p in subs}; S60={p:suff(E60[p],D[p]["y"]) for p in subs}
def job(sd):
    o=[]; rg=np.random.default_rng(2000+sd); e=np.arange(18)
    for f,(tr,te) in enumerate(outer(sd)):
        st={s:stat(add([SJ[s,p] for p in tr])) for s in ("native","clean_cpz")}; s60=stat(add([S60[p] for p in tr]))
        def sc(s,ix): w,b=fit(st[s],ix); return np.array([ba(D[p]["y"],JOINT[s,p][:,ix]@w+b>0) for p in te])
        def put(sig,sites,k,both,v): o.extend((sd,f,sig,sites,k,both,p,x) for p,x in zip(te,v))
        put("eye","none",0,1,sc("native",e))
        for s in ("native","clean_cpz"):
            put(s,"all27",27,0,sc(s,18+np.arange(243))); put(s,"all27",27,1,sc(s,np.arange(261)))
            for k in (3,4):
                for a in ("full","native"):
                    ix=18+IX([PN.index(c) for c in SEL[(a,sd,f,k)].split("-")]); put(s,a,k,0,sc(s,ix)); put(s,a,k,1,sc(s,np.r_[e,ix]))
                R=[18+IX(rg.choice(27,k,False)) for _ in range(50)]
                put(s,"random",k,0,np.mean([sc(s,i) for i in R],0)); put(s,"random",k,1,np.mean([sc(s,np.r_[e,i]) for i in R],0))
        for both,ix in ((0,np.arange(18,558)),(1,np.arange(558))):
            w,b=fit(s60,ix); put("clean60","all60",60,both,[ba(D[p]["y"],E60[p][:,ix]@w+b>0) for p in te])
    return o
def ci(x):
    x=np.asarray(x,float)*100; h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return dict(diff=x.mean(),ci_low=x.mean()-h,ci_high=x.mean()+h,n_higher=int((x>1e-7).sum()),n_lower=int((x<-1e-7).sum()),p_wilcoxon=stats.wilcoxon(x).pvalue,n=len(x))
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: L=sum(ex.map(job,range(20)),[])
    d=pd.DataFrame(L,columns="seed fold signal sites k with_eye participant BA".split()); d.to_csv(HERE/"step6t_eye_plus_eeg.csv.gz",index=False)
    M=d.groupby(["signal","sites","k","with_eye","participant"]).BA.mean(); S=d.groupby(["signal","sites","k","with_eye","seed"]).BA.mean(); eye=("eye","none",0,1); T=[]
    for key in M.index.droplevel(-1).unique():
        if key==eye or key[3]==0: continue
        g=(S[key]-S[eye])*100; T.append(dict(signal=key[0],sites=key[1],k=key[2],eeg_alone=M[key[:3]+(0,)].mean()*100,eye_alone=M[eye].mean()*100,eye_plus_eeg=M[key].mean()*100,**ci(M[key]-M[eye]),split_min=g.min(),split_max=g.max()))
    T=pd.DataFrame(T); T.to_csv(HERE/"step6t_eye_plus_eeg_summary.csv",index=False); print(T.round(3).to_string())
    for s in ("native","clean_cpz"):
        for k in (3,4):
            for a in ("full","native"): print("with eye,",s,k,a,"- random",ci(M[s,a,k,1]-M[s,"random",k,1]))
            print("with eye,",s,k,"native - full",ci(M[s,"native",k,1]-M[s,"full",k,1]))
    print("eye - clean60",ci(M[eye]-M["clean60","all60",60,0]))
    q=pd.read_csv(REPO/"step6q_per_participant.csv"); q=q[q.version=="R"].pivot(index="participant",columns="layout"); n=pd.read_csv(REPO/"step6n_per_participant.csv").set_index("participant")
    el=pd.read_csv(REPO/"trial_masks.csv").groupby("participant").size(); B={"posterior SFS (3.9)":(n[n.pool=="post27"].ba,n[n.pool=="post27"].trials_kept),"59-site SFS (4.9)":(n[n.pool=="all59"].ba,n[n.pool=="all59"].trials_kept)}
    for l in ("DSI7","Unicorn8","EPOC14"): B[l]=(q["ba"][l],q["trials_kept"][l])
    r=B["posterior SFS (3.9)"]; ry=r[0]*r[1]/el; W=[]
    for k,(b,t) in B.items():
        y=b*t/el; row=dict(montage=k,ba=b.mean()*100,kept=(t/el).mean()*100,participants_below_half_kept=int((t/el<.5).sum()),correct_per_100=y.mean()*100)
        if k!="posterior SFS (3.9)": row.update({f"ba_vs_posterior_{a}":v for a,v in ci(b-r[0]).items()}); row.update({f"yield_vs_posterior_{a}":v for a,v in ci(y-ry).items()})
        W.append(row)
    W=pd.DataFrame(W); W.to_csv(HERE/"step6t_decision_yield.csv",index=False); print(W.round(3).T.to_string())
