"""Reproduces the primary matched comparison (step 6r) and stops if any selected site differs."""
from step6t_common import *
from concurrent.futures import ProcessPoolExecutor
D=load(); FK={p:int(np.load(P+p+".npz")["keep"].sum()) for p in subs}
print("full keep",sum(FK.values()),"mask C",sum(D[p]["n"] for p in subs))
R=pd.read_csv(REPO/"step6r_runs.csv")
def job(a):
    A=Arm(D,a);o=[]
    for f,(tr,te) in enumerate(outer(0)):
        inn=inner(tr,D,{p:2*FK[p] for p in tr}); s=sfs(A,inn,tr)
        for k in (3,4): o.append((a,f,k,[PN[i] for i in s[:k]],test(D,tr,te,s[:k]),test(D,tr,te,s[:k],True)))
    return o
if __name__=="__main__":
    t=time.time()
    with ProcessPoolExecutor(4) as ex: L=sum(ex.map(job,ARMS),[])
    for x in L:
        if x[0] in ("full","native"):
            r=R[(R.arm=={"full":"transfer","native":"reselect"}[x[0]])&(R.fold==x[1])&(R.k==x[2])].channels.iloc[0].split(); assert r==x[3],(x[:4],r)
    print("all 40 selections equal step6r_runs.csv")
    for a in ARMS:
        for k in (3,4):
            r=[x for x in L if x[0]==a and x[2]==k]; b=np.mean([v for x in r for v in x[4].values()]); g=np.mean([v for x in r for v in x[5].values()]); print(a,k,round(b,4),round(g,4),["-".join(x[3]) for x in r])
