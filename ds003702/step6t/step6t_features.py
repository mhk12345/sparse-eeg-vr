"""Per participant: features of the 60 channels under four preprocessing variants (reference x cleaning), eye-proxy features and amplitudes.
Uses the study's own step4 code for filters, bad channels, ICA rules, windows and features."""
import os,sys,time,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; REPO=HERE.parent; FEAT=Path(os.environ.get("STEP6T_FEATURES",HERE/"features"))
for v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[v]="1"
RAWDIR=os.environ.setdefault("DS003702_ROOT",str(HERE/"raw"))   # raw files are downloaded here and deleted participant by participant
sys.path.insert(0,str(REPO)); argv=sys.argv; sys.argv=sys.argv[:1]
import numpy as np,pandas as pd,mne,re
import step4_features as s4
s4.CACHE=str(HERE/"cache")
import step6t_fastica as fastpar,sklearn.decomposition._fastica as _F
_F._ica_par_orig=_F._ica_par
def _p(X,tol,g,fun_args,max_iter,w_init): assert g is _F._logcosh; return fastpar.par(X,tol,g,fun_args,max_iter,w_init)
_F._ica_par=_p; fastpar.B=1024
FS,CH,SITES,WIN=s4.FS,s4.CH,s4.SITES,s4.WIN
def go(sub):
    out=FEAT/f"{sub}.npz"
    if os.path.exists(out): return sub,"cached"
    d=f"{s4.RAW}/{sub}/eeg"; os.makedirs(d,exist_ok=True)
    b=f"{sub}_task-SocialMemoryCuing_eeg"
    t0=time.time()
    for e in ("vhdr","vmrk","eeg"):
        subprocess.run(["curl","-sf","--retry","4","-o",f"{d}/{b}.{e}",f"https://s3.amazonaws.com/openneuro.org/ds003702/{sub}/eeg/{b}.{e}"],check=True)
    td=time.time()-t0
    tr=pd.read_csv(f"{s4.AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    tt=tr[(tr.participant_id==sub)&(tr.phase=="main")&(tr.main_timing_valid==1)]
    cue=tt.cue_sample_0based.astype(int).values
    starts={k:cue+int(a*FS) for k,(a,_) in WIN.items()}; n=250; nt=len(tt)
    raw=s4.open_raw(sub); raw.pick(SITES).load_data()
    mne.add_reference_channels(raw,"CPz",copy=False); raw.set_montage("standard_1005",match_case=False)
    raw.notch_filter([50,100],picks="eeg"); raw.filter(1.,45.,picks="eeg",fir_design="firwin")
    def windows(x): return np.stack([np.stack([x[:,s:s+n] for s in starts[k]]) for k in WIN],1)
    def ft(W):
        with np.errstate(divide="ignore",invalid="ignore"): return s4.spectral_features(W.reshape(nt*2,-1,n))
    data=raw.get_data()*1e6
    Wn=windows(data)
    res=dict(native=ft(Wn), native_avg=ft(Wn-Wn.mean(2,keepdims=True)),
             flat=(~np.isfinite(Wn).all(-1)|(Wn.std(-1)<s4.FLAT_SD_UV)).any(1), ptp=np.ptp(Wn,-1).max(1).astype(np.float32))
    task=(int(cue.min())-5*FS,int(tt.location_probe_sample_0based.max())+5*FS)
    data-=data.mean(0)
    X=data[:59,task[0]:task[1]]; lv=np.log(X.var(1)); z=(lv-np.median(lv))/(1.4826*np.median(np.abs(lv-np.median(lv))))
    W=windows(data[:59]); frac=(np.ptp(W,-1)>150).mean((0,1))
    bads=[SITES[i] for i in range(59) if z[i]>s4.BAD_Z or frac[i]>s4.BAD_FRAC or X[i].std()<s4.FLAT_SD_UV]
    del data,X,W
    raw.info["bads"]=bads
    if bads: raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average")
    e=windows(s4.eog_proxies(raw.get_data(picks="eeg")*1e6)); res["eog_pre"]=ft(e); res["eog_ptp"]=np.ptp(e,-1).astype(np.float32)  # nt,2win,2proxy
    srt=tt.sort_values("cue_sample_0based"); ends=srt[s4.END_COLS].max(axis=1).values.astype(int); cues=srt.cue_sample_0based.values.astype(int)
    g=cues[1:]-ends[:-1]; sel=g>s4.GAP_S*FS
    raw.set_annotations(raw.annotations+mne.Annotations(ends[:-1][sel]/FS+raw.first_time,g[sel]/FS,"BAD_gap",orig_time=raw.annotations.orig_time))
    ica=mne.preprocessing.ICA(n_components=30,method="fastica",random_state=0,max_iter=1000)
    ica.fit(raw,start=task[0]/FS,stop=task[1]/FS,decim=2,reject_by_annotation=True)
    dd=raw.get_data(picks=["F7","F8","Fp2"])
    eog=mne.io.RawArray(np.vstack([dd[0]-dd[1],dd[2]]),mne.create_info(["HEOG","VEOG"],FS,"eog"))
    tmp=raw.copy().add_channels([eog],force_update_info=True)
    ics,sc=ica.find_bads_eog(tmp,ch_name=["HEOG","VEOG"],threshold=3.0,start=task[0]/FS,stop=task[1]/FS,reject_by_annotation=True)
    del tmp,dd
    ics=sorted(set(int(i) for i in ics)|set(np.where(np.abs(np.atleast_2d(sc)).max(0)>=s4.EOG_R)[0].tolist()))
    ica.exclude=ics; ica.apply(raw)
    data=raw.get_data(picks="eeg")*1e6; del raw
    W=windows(data); del data
    flat=~np.isfinite(W).all((1,2,3))|(W.std(-1)<s4.FLAT_SD_UV).any((1,2)); keep=~flat&~(np.ptp(W,-1).max(-1)>150).any(1)
    res.update(full=ft(W),clean_cpz=ft(W-W[:,:,[CH.index("CPz")]]),keep=keep)
    e=windows_e=W[:,:,[CH.index("F7"),CH.index("F8"),CH.index("Fp2")]]
    res["eog_post"]=ft(np.stack([e[:,:,0]-e[:,:,1],e[:,:,2]],2))
    np.savez(out,manifest_index=tt.index.values,sess=(tt.cue.values=="stick").astype(int),cue=cue,bads=np.array(bads,dtype=str),nic=len(ics),**res)
    os.remove(f"{d}/{b}.eeg"); return sub,f"dl {td:.0f}s total {time.time()-t0:.0f}s bads {len(bads)} ics {len(ics)} kept {keep.sum()}/{nt}"
if __name__=="__main__":
    FEAT.mkdir(parents=True,exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    tr=pd.read_csv(f"{s4.AUD}/TRIAL_MANIFEST_SOCIAL_MEMORY.csv")
    subs=sorted(tr[(tr.phase=="main")&(tr.main_timing_valid==1)].participant_id.unique())
    if len(argv)>2: subs=argv[2].split(",")
    with ProcessPoolExecutor(int(argv[1])) as ex:
        for f in [ex.submit(go,s) for s in subs]:
            try: print(*f.result(),flush=True)
            except Exception as e: print("FAIL",repr(e),flush=True)
