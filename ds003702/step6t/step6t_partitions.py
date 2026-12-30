"""20 outer partitions (seed 0 = published). per arm."""
from step6t_common import *
from concurrent.futures import ProcessPoolExecutor
import pickle
D=load(); FK={p:int(np.load(P+p+".npz")["keep"].sum()) for p in subs}
def job(a):
    A=Arm(D,a);o=[]
    for sd in range(20):
        for f,(tr,te) in enumerate(outer(sd)):
            s=sfs(A,inner(tr,D,{p:2*FK[p] for p in tr}),tr)
            for k in (3,4):
                x=s[:k]
                for nm,kw in (("native",{}),("native_reg",dict(reg=True)),("clean_cpz",dict(a="clean_cpz"))):
                    for p,v in test(D,tr,te,x,**kw).items(): o.append((a,sd,f,k,nm,p,v,"-".join(PN[i] for i in x)))
    return o
def rnd(sds):
    A=Arm(D,"native");o=[]
    for sd in sds:
        r=np.random.default_rng(1000+sd)
        for f,(tr,te) in enumerate(outer(sd)):
            st=stat(add([A.S[p] for p in tr]))
            for k in (3,4):
                B=np.zeros(len(te))
                for _ in range(100):
                    ix=IX(r.choice(27,k,False)); w,b=fit(st,ix); B+=[ba(D[p]["y"],D[p]["native"][:,ix]@w+b>0) for p in te]
                o+=[("random",sd,f,k,"native",p,v/100,"") for p,v in zip(te,B)]
    return o
if __name__=="__main__":
    t=time.time()
    with ProcessPoolExecutor(4) as ex:
        fs=[ex.submit(job,a) for a in ARMS]+[ex.submit(rnd,list(range(i,20,4))) for i in range(4)]; L=sum([f.result() for f in fs],[])
    d=pd.DataFrame(L,columns="arm seed fold k testfeat participant BA channels".split()); d.to_csv(HERE/"step6t_partitions.csv",index=False); print(time.time()-t,len(d))
