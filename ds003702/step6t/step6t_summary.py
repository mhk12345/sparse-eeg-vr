import pandas as pd,numpy as np
from scipy import stats
from pathlib import Path
O=str(Path(__file__).resolve().parent)+"/"; r=pd.read_csv(O+"step6t_partitions.csv"); l=pd.read_csv(O+"step6t_eye_amplitude.csv"); r.BA*=100; l.BA*=100
def ci(x): x=np.asarray(x.dropna());h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return x.mean(),x.mean()-h,x.mean()+h,stats.wilcoxon(x).pvalue,(x>1e-9).sum(),(x<-1e-9).sum(),len(x)
T=[]
for k in (3,4):
    for tf in ("native","clean_cpz","native_reg"):
        m=r[(r.k==k)&(r.testfeat==tf)].groupby(["arm","participant"]).BA.mean().unstack(0); s=r[(r.k==k)&(r.testfeat==tf)].groupby(["arm","seed"]).BA.mean().unstack(0)
        for a,b in [("native","full"),("clean_cpz","full"),("native_avg","full"),("native","clean_cpz"),("native","native_avg")]+([("full","random"),("native","random")] if tf=="native" else []):
            g=s[a]-s[b]; T.append(["20 partitions, all 9,267 trials",tf,k,a,b,m[a].mean(),m[b].mean(),*ci(m[a]-m[b]),g.min(),g.max(),(g>0).sum()])
    for st in ("tertile0","tertile1","tertile2","calm","randthird","abs75"):
        q=l[(l.set==st)&(l.k==k)]; m=q.groupby(["arm","participant"]).BA.mean().unstack(0); s=q.groupby(["arm","seed"]).BA.mean().unstack(0); g=s.native-s.full
        T.append([st,"native",k,"native","full",m.native.mean(),m.full.mean(),*ci(m.native-m.full),g.min(),g.max(),(g>0).sum()])
T=pd.DataFrame(T,columns="trials test_features k selected_on reference ba_sel ba_ref diff ci_low ci_high p_wilcoxon n_higher n_lower n split_min split_max splits_positive".split()); T.to_csv(O+"step6t_summary.csv",index=False); print(T.round(4).to_string())
n=r[(r.testfeat=="native")]; m=n.groupby(["k","arm","participant"]).BA.mean().unstack(1); print("participants <70:",{(k,a):int((m.loc[k][a]<70).sum()) for k in (3,4) for a in ("full","native")})
