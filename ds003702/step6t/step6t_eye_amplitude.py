"""Low-eye-movement analysis, 20 outer partitions, plus control: a random third of each participant's trials.
sets: calm (lowest third, max p2p of F7-F8 / Fp2 over both windows), random third, abs75 (<75 uV). retrain = selection+refit+test on the set. tertiles: decoder from all trials, tested per amplitude tertile."""
from step6t_common import *
from concurrent.futures import ProcessPoolExecutor
FK={p:int(np.load(P+p+".npz")["keep"].sum()) for p in subs}
full=load(); SEL=pd.read_csv(HERE/"step6t_partitions.csv"); SEL=SEL[(SEL.testfeat=="native")].drop_duplicates(["arm","seed","fold","k"]).set_index(["arm","seed","fold","k"]).channels
amp={p:np.nanmax(full[p]["ptp"],axis=(1,2)) for p in subs}
def masks(kind):
    T={}
    for i,p in enumerate(subs):
        k=full[p]["k"]
        if kind=="calm": T[p]=amp[p]<=np.quantile(amp[p][k],1/3)
        elif kind=="abs75": T[p]=amp[p]<75
        else:
            r=np.random.default_rng(500+i); w=np.where(k)[0]; m=np.zeros(len(k),bool); m[r.choice(w,int(np.ceil(len(w)/3)),False)]=True; T[p]=m
    return T
def mk(kind):
    T=masks(kind); it=iter(subs); return load(lambda z:T[next(it)])
def job(a):
    kind,arm,sds=a; o=[]
    if kind=="tert":
        for sd in sds:
            for f,(tr,te) in enumerate(outer(sd)):
                for k in (3,4):
                    x=[PN.index(c) for c in SEL[(arm,sd,f,k)].split("-")]; ix=IX(x); w,b=fit(stat(add([suff(full[p]["native"][:,ix],full[p]["y"]) for p in tr])),np.arange(9*k))
                    for p in te:
                        r=amp[p][full[p]["k"]]; q=np.quantile(r,[1/3,2/3]); t=np.digitize(r,q,right=True).repeat(2); pr=full[p]["native"][:,ix]@w+b>0
                        for j in range(3): o.append((f"tertile{j}",arm,sd,f,k,p,float(ba(full[p]["y"][t==j],pr[t==j])),int((t==j).sum()//2)))
        return o
    D=mk(kind); ok=[p for p in subs if D[p]["n"]>=20]; D={p:D[p] for p in ok}; A=Arm(D,arm)
    for sd in sds:
        for f,(tr,te) in enumerate(outer(sd)):
            tl=[p for p in tr if p in D]; el=[p for p in te if p in D]
            if not el: continue
            s=sfs(A,inner(tl,D,{p:2*FK[p] for p in tl}),tl)
            if arm=="native":
                w,b=fit(stat(add([suff(D[p]["E"],D[p]["y"]) for p in tl])),np.arange(18)); o+=[(kind,"eye",sd,f,0,p,float(ba(D[p]["y"],D[p]["E"]@w+b>0)),D[p]["n"]) for p in el]
            for k in (3,4): o+=[(kind,arm,sd,f,k,p,v,D[p]["n"]) for p,v in test(D,tl,el,s[:k]).items()]
    return o
if __name__=="__main__":
    t=time.time(); H=[list(range(0,10)),list(range(10,20))]
    J=[(k,a,h) for k in ("calm","randthird","abs75","tert") for a in ("full","native") for h in H]
    with ProcessPoolExecutor(4) as ex: L=sum(ex.map(job,J),[])
    pd.DataFrame(L,columns="set arm seed fold k participant BA n".split()).to_csv(HERE/"step6t_eye_amplitude.csv",index=False); print(time.time()-t)
