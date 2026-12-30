"""Writes Fig1_pipeline.tex from data/fig1_data.json (real data of participant sub-01 and the real folds and selections)."""
import json,re,sys
d=json.load(open("data/fig1_data.json")); ch=d["ch"]; xy=d["xy"]
def mir(c):
    m=re.match(r"([A-Za-z]+)(\d+)$",c); n=int(m[2]); return m[1]+str(n+1 if n%2 else n-1)
fix={"Fpz":(0,.98),"AFz":(0,.76),"Fz":(0,.5),"FCz":(0,.25),"Cz":(0,0),"Pz":(0,-.5),"POz":(0,-.75),"Oz":(0,-1),"CPz":(0,-.25),"Fp2":(.309,.951),"AF7":(-.588,.809),"AF8":(.588,.809)}
miss=[c for c in ch if c not in xy]; print("missing:",miss)
for c in miss: xy[c]=fix[c] if c in fix else [-xy[mir(c)][0],xy[mir(c)][1]]
POST=[c for c in ch if re.match(r"(CP|TP|P|PO|O)(\d|z)",c) and c!="CPz"]; assert len(POST)==27
L=[]; A=L.append
f=lambda *a:"("+",".join(f"{v:.3f}" for v in a)+")"
def head(cx,cy,u,sites=None,sel=(),col="sel",vals=None,lab=(),ref=True,dot=.07,seldot=.13,base="black!28"):
    A(rf"\filldraw[fill=white,draw=ink,line width=.6pt] {f(cx,cy)} circle ({1.25*u:.3f});")
    A(rf"\draw[ink,line width=.6pt] {f(cx-.15*u,cy+1.24*u)} -- {f(cx,cy+1.44*u)} -- {f(cx+.15*u,cy+1.24*u)};")
    for s in (-1,1): A(rf"\draw[ink,line width=.6pt] {f(cx+s*1.245*u,cy+.2*u)} .. controls {f(cx+s*1.42*u,cy+.24*u)} and {f(cx+s*1.42*u,cy-.24*u)} .. {f(cx+s*1.245*u,cy-.2*u)};")
    for i,c in enumerate(ch):
        x,y=xy[c]; p=f(cx+x*u,cy+y*u)
        if vals is not None: A(rf"\fill[{dv(vals[i])}] {p} circle ({dot*u:.3f});"); continue
        if c=="CPz":
            if ref: h=.085*u; A(rf"\filldraw[fill=white,draw=ink,line width=.6pt] {f(cx+x*u-h,cy+y*u-h)} rectangle {f(cx+x*u+h,cy+y*u+h)};")
            continue
        cc=col if c in sel else (sites or {}).get(c,base)
        A((rf"\filldraw[fill={cc},draw=ink,line width=.4pt]" if c in sel else rf"\fill[{cc}]")+rf" {p} circle ({(seldot if c in sel else dot)*u:.3f});")
    for c,a,t in lab: A(rf"\node[lb,anchor={a}] at {f(cx+xy[c][0]*u,cy+xy[c][1]*u)} {{{t}}};")
def dv(v,m=1.0):
    v=max(-1,min(1,v/m)); n=round(abs(v)*100); return f"{'pos' if v>0 else 'neg'}!{n}!white"
def heat(x,y,w,h,M,m,nan="black!12",mark=(),frame="ink"):
    r,c=len(M),len(M[0]); a,b=w/c,h/r
    for i in range(r):
        for j in range(c):
            v=M[i][j]; A(rf"\fill[{nan if v is None else dv(v,m)}] {f(x+j*a,y+h-(i+1)*b)} rectangle {f(x+(j+1)*a+.003,y+h-i*b+.003)};")
    for j in mark: A(rf"\draw[sel,line width=.7pt] {f(x+j*a,y-.03)} rectangle {f(x+(j+1)*a,y+h+.03)};")
    A(rf"\draw[{frame},line width=.7pt] {f(x,y)} rectangle {f(x+w,y+h)};")
def stack(x,y,w,h,frame):
    for k in (2,1): A(rf"\filldraw[fill=white,draw={frame},line width=.5pt] {f(x+.07*k,y+.07*k)} rectangle {f(x+w+.07*k,y+h+.07*k)};")
def tr(x,y,w,rows,dy,sc,cols,names=None,win=True):
    n=len(rows[0]); H=dy*len(rows)
    X=lambda t:x+w*(t-3.2)/2.0
    if win:
        for a,b,c in ((3.5,4.0,"cEnc!35"),(4.4,4.9,"cMai!45")): A(rf"\fill[{c}] {f(X(a),y)} rectangle {f(X(b),y+H)};")
    for i,r in enumerate(rows):
        y0=y+H-(i+.5)*dy; A(rf"\draw[{cols[i]},line width=.45pt,line join=round] "+" -- ".join(f(x+w*j/(n-1),y0+v*sc) for j,v in enumerate(r))+";")
        if names: A(rf"\node[lb,anchor=east] at {f(x-.02,y0)} {{{names[i]}}};")
def T(x,y,s,o=""): A(rf"\node[tx,{o}] at {f(x,y)} {{{s}}};")
def B(x0,y0,x1,y1,st="op"): A(rf"\draw[{st}] {f(x0,y0)} rectangle {f(x1,y1)};")
def arr(*p,st="ar"): A(rf"\draw[{st}] "+" -- ".join(f(*q) for q in p)+";")
def circ(x,y,s,st="nd"): A(rf"\node[{st}] at {f(x,y)} {{{s}}};")
nn=lambda M:[[None if (j==59) else M[j][i] for j in range(60)] for i in range(9)]
ZF=[[d["ZF"][j][i] for j in range(60)] for i in range(9)]; ZH=nn(d["ZH"]); E=[[d["E"][j][i] for j in range(2)] for i in range(9)]
mi=lambda c:ch.index(c)

# ================================================================= (a)
Y=10.95
B(0,6.62,17.85,Y,"pan"); T(.12,Y-.24,r"\textbf{(a) Signal model:} one recording, two processing paths, one feature operator","anchor=west,font=\\small")
eye={"F7":"eye","F8":"eye","Fp2":"eye"}; head(1.25,9.15,.80,sites={**{c:"sel!80" for c in POST},**eye},dot=.085)
T(1.25,7.83,r"59 sites, 500\,Hz"); 
A(r"\fill[sel!80] (.24,7.50) circle (.065);"); T(.36,7.50,"27 posterior","anchor=west"); A(r"\filldraw[fill=white,draw=ink,line width=.5pt] (.18,7.13) rectangle (.30,7.25);"); T(.36,7.19,"reference CPz","anchor=west"); A(r"\fill[eye] (.24,6.88) circle (.065);"); T(.36,6.88,"eye proxies","anchor=west")
# filter
B(2.72,8.55,4.02,9.80,"opF"); T(3.37,9.60,r"$H(f)$"); A(r"\draw[ink,line width=.4pt] (2.86,8.98) -- (3.90,8.98);"); A(r"\draw[ink,line width=.8pt] (2.86,8.98) -- (2.92,8.98) .. controls (2.95,8.98) and (2.95,9.38) .. (2.99,9.38) -- (3.58,9.38) .. controls (3.63,9.38) and (3.63,8.98) .. (3.67,8.98) -- (3.88,8.98);"); T(3.37,8.77,r"1--45\,Hz")
arr((2.42,9.18),(2.72,9.18))
# traces raw
B(4.32,7.72,7.02,10.10,"box"); tr(4.90,7.80,2.04,d["raw"],.56,.0052,["eye","eye","ink","ink"],d["trace_sites"])
arr((4.02,9.18),(4.32,9.18)); T(5.67,10.30,r"$\mathbf{X}\in\mathbb{R}^{60\times T}$, CPz row $=0$")
A(r"\fill[cEnc!60] (4.38,7.36) rectangle (4.54,7.52);"); T(4.60,7.44,"encoding","anchor=west,font=\\scriptsize"); A(r"\fill[cMai!80] (5.72,7.36) rectangle (5.88,7.52);"); T(5.94,7.44,"maintenance","anchor=west,font=\\scriptsize")
A(r"\draw[ink,line width=.8pt] (6.72,7.93) -- (6.72,8.45);") if 0 else None
# lanes
yF,yH,yE=9.62,8.12,7.02
arr((7.02,9.18),(7.22,9.18),(7.22,yF),(7.45,yF),st="arF"); arr((7.02,8.60),(7.22,8.60),(7.22,yH),(7.45,yH),st="arH")
A(rf"\fill[lCre] (7.45,8.88) rectangle (12.72,10.55);"); A(rf"\fill[lPea] (7.45,7.48) rectangle (12.72,8.74);"); A(rf"\fill[lGre] (7.45,6.76) rectangle (12.72,7.34);")
T(7.55,10.37,r"\textbf{Full montage}, $\mathbf{X}^{\mathrm F}=(\mathbf I-\mathbf A_o\mathbf W_o)\,\mathbf C\,\mathbf X$","anchor=west,text=cFM"); T(7.55,8.55,r"\textbf{Headset}, $\mathbf{X}^{\mathrm H}_{\mathbf s}=\mathbf S\,\mathbf X$","anchor=west,text=cHS")
B(7.55,9.14,8.72,10.10,"opF"); T(8.135,9.80,r"interpolate","font=\\scriptsize"); T(8.135,9.46,r"bad sites","font=\\scriptsize")
B(8.92,9.14,10.32,10.10,"opF"); T(9.62,9.80,r"$\mathbf C\!=\!\mathbf I\!-\!\frac{1}{60}\mathbf 1\mathbf 1^{\!\top}$","font=\\scriptsize"); T(9.62,9.40,"average ref.","font=\\scriptsize")
B(10.52,9.02,12.62,10.16,"opF"); 
for q in range(3):
    cx=10.92+q*.65; head(cx,9.74,.215,vals=d["ic"][q],dot=.17); A(rf"\draw[cHS,line width=.9pt] {f(cx-.22,9.52)} -- {f(cx+.22,9.96)};")
T(11.57,9.20,r"ICA: remove $\mathbf A_o$","font=\\scriptsize")
arr((8.72,yF),(8.92,yF),st="arF"); arr((10.32,yF),(10.52,yF),st="arF")
B(7.55,7.60,8.95,8.36,"opH"); T(8.25,8.14,"CPz kept as"); T(8.25,7.82,"reference")
B(9.15,7.60,10.55,8.36,"opH"); T(9.85,8.14,r"sites $\mathbf s$ only,"); T(9.85,7.82,"no ICA")
B(10.75,7.60,12.62,8.36,"opH"); T(11.685,8.14,r"reject if p--p of $\mathbf s$","font=\\scriptsize"); T(11.685,7.82,r"$>150\,\mu$V")
arr((8.95,7.98),(9.15,7.98),st="arH"); arr((10.55,7.98),(10.75,7.98),st="arH")
T(7.55,7.05,r"\textbf{Eye proxies}: F7$-$F8, Fp2; no ICA","anchor=west,text=eye!80!black"); A(r"\draw[arE] (7.22,7.72) -- (7.22,7.05) -- (7.45,7.05);") if 0 else None
arr((7.02,7.86),(7.22,7.86),(7.22,7.05),(7.45,7.05),st="arE")
# phi
B(13.02,6.76,14.92,10.55,"phi"); T(13.97,10.32,r"$\varphi(\cdot)$, shared","font=\\small")
P=d["psd"]; fr=d["fr"]; lo=min(map(min,P)); hi=max(map(max,P)); import math; px=lambda v:13.20+1.56*math.log(v)/math.log(45); py=lambda v:8.98+1.0*(v-lo)/(hi-lo)
for a,b,c in ((1,4,8),(4,8,16),(8,13,24),(13,30,14),(30,45,7)): A(rf"\fill[ink!{c}] {f(px(a),8.92)} rectangle {f(px(b),10.08)};")
for p,c in zip(P,("cEnc!80!black","cMai!70!black")): A(rf"\draw[{c},line width=.9pt] "+" -- ".join(f(px(a),py(b)) for a,b in zip(fr,p))+";")
A(rf"\draw[ink,line width=.5pt] {f(13.20,10.08)} -- {f(13.20,8.92)} -- {f(14.78,8.92)};")
for v,s in ((2,r"\delta"),(5.7,r"\theta"),(10.2,r"\alpha"),(20,r"\beta"),(37,r"\gamma")): T(px(v),8.76,rf"${s}$")
T(13.97,8.40,"5 log powers"); T(13.97,8.08,"3 log ratios"); T(13.97,7.76,"aperiodic slope"); A(r"\draw[ink!50,line width=.4pt] (13.2,7.55) -- (14.74,7.55);"); T(13.97,7.32,r"$z$-score per"); T(13.97,7.02,"participant")
for y,s in ((yF,"arF"),(yH,"arH"),(7.05,"arE")): arr((12.72,y),(13.02,y),st=s); arr((14.92,y),(15.20,y),st=s)
# tensors
stack(15.20,9.28,2.30,.70,"cFM"); heat(15.20,9.28,2.30,.70,ZF,2.2,frame="cFM"); T(16.42,10.33,r"$\mathbf Z^{\mathrm F}$, $60\times 9$ per window","text=cFM"); 
stack(15.20,7.78,2.30,.70,"cHS"); heat(15.20,7.78,2.30,.70,ZH,2.2,frame="cHS"); T(16.42,8.83,r"$\mathbf Z^{\mathrm H}$, no CPz column","text=cHS")
stack(15.20,6.78,.34,.54,"eye"); heat(15.20,6.78,.34,.54,E,2.2,frame="eye"); T(15.86,7.05,r"$\mathbf E$, $2\times 9$","anchor=west,text=eye!80!black")

# ================================================================= (b)
Y=6.48; y0=3.02
B(0,y0,17.85,Y,"pan"); T(.12,Y-.24,r"\textbf{(b) Nested selection:} the search sees training participants only","anchor=west,font=\\small")
order=sorted(range(47),key=lambda i:d["fold"][i]); gx,gy,gw,gh=.42,4.42,2.55,1.35
A(rf"\fill[lGre] {f(gx,gy)} rectangle {f(gx+gw,gy+gh)};")
for j,i in enumerate(order): k=d["fold"][i]; A(rf"\fill[cHS] {f(gx+j*gw/47,gy+gh-(k+1)*gh/10)} rectangle {f(gx+(j+1)*gw/47,gy+gh-k*gh/10)};")
for k in range(1,10): A(rf"\draw[white,line width=.4pt] {f(gx,gy+k*gh/10)} -- {f(gx+gw,gy+k*gh/10)};")
A(rf"\draw[ink,line width=.6pt] {f(gx,gy)} rectangle {f(gx+gw,gy+gh)};"); A(rf"\node[tx,rotate=90] at {f(.22,gy+gh/2)} {{10 folds}};"); T(gx+gw/2,5.92,"47 participants")
A(rf"\fill[lGre] {f(.42,4.06)} rectangle {f(.58,4.22)};"); T(.66,4.14,"train, 42--43","anchor=west"); A(rf"\fill[cHS] {f(.42,3.72)} rectangle {f(.58,3.88)};"); T(.66,3.80,"held out, 4--5","anchor=west"); T(.42,3.36,r"inner: 5 grouped folds","anchor=west")
# search
arr((2.97,5.10),(3.42,5.10))
A(r"\draw[loop] (3.42,3.14) rectangle (12.62,6.02);")
B(3.58,4.52,5.28,5.72,"opS"); T(4.43,5.50,r"\textbf{search}"); T(4.43,5.12,"SFS, BGWO,"); T(4.43,4.79,"GA or BPSO")
# mask
sset=["PO5","PO4","CPz"]; mx,mw=5.62,1.98
for j in range(60): A(rf"\fill[{'sel' if ch[j] in sset else 'white'}] {f(mx+j*mw/60,5.28)} rectangle {f(mx+(j+1)*mw/60,5.52)};")
A(rf"\draw[ink,line width=.6pt] {f(mx,5.28)} rectangle {f(mx+mw,5.52)};"); T(mx+mw/2,5.10,r"$\mathbf s\in\{0,1\}^{60}$, $\|\mathbf s\|_1=k$"); arr((5.28,5.40),(5.62,5.40)); 
o2=sorted(range(60),key=lambda i:(-xy[ch[i]][1],xy[ch[i]][0])); o3=[i for i in o2 if ch[i] in POST or ch[i]=="CPz"]
C=[[d["cov"][i][j] for j in o3] for i in o3]; cx,cy,cw=5.98,3.50,1.26; heat(cx,cy,cw,cw,C,1.0)
for c in sset:
    j=o3.index(mi(c)); a=cw/len(o3)
    A(rf"\draw[sel,line width=.8pt] {f(cx+j*a,cy)} rectangle {f(cx+(j+1)*a,cy+cw)};"); A(rf"\draw[sel,line width=.8pt] {f(cx,cy+cw-(j+1)*a)} rectangle {f(cx+cw,cy+cw-j*a)};")
T(6.61,3.32,r"$\widehat{\boldsymbol\Sigma}_{\mathbf s}$ (OAS)"); arr((6.61,4.98),(6.61,4.78))
# LDA
B(7.52,3.42,9.42,4.80,"opC"); T(8.47,4.56,r"\textbf{LDA}"); T(8.47,4.17,r"$\mathbf w=\widehat{\boldsymbol\Sigma}_{\mathbf s}^{-1}(\boldsymbol\mu_1\!-\!\boldsymbol\mu_0)$","font=\\scriptsize"); T(8.47,3.78,r"$\hat y=[\mathbf w^{\!\top}\mathbf z_{\mathbf s}+b>0]$","font=\\scriptsize"); arr((7.24,4.13),(7.52,4.13))
# estimators
B(9.76,4.98,11.38,5.72,"opT"); T(10.57,5.52,r"$1-\mathrm{BA}_{\mathrm{tgt}}$"); T(10.57,5.18,"task phase")
B(9.76,4.14,11.38,4.82,"opT"); T(10.57,4.64,r"$k/60$"); T(10.57,4.32,"channels")
B(9.76,3.26,11.38,3.98,"opT"); T(10.57,3.79,r"$[\mathrm{BA}_{\mathrm{ses}}-\frac12]_+$"); T(10.57,3.44,"cue block")
arr((9.42,4.30),(9.57,4.30),(9.57,5.35),(9.76,5.35)); arr((9.42,3.62),(9.76,3.62)); 
circ(12.10,4.48,r"$\Sigma$")
for y,s,yy in ((5.35,r"\alpha",4.64),(4.48,r"\beta",4.48),(3.62,r"\gamma",4.32)):
    if y==4.48: arr((11.38,y),(11.90,y))
    else: arr((11.38,y),(12.10,y),(12.10,4.68 if y>4.5 else 4.28))
T(11.60,5.52,r"$\alpha$"); T(11.60,4.62,r"$\beta$"); T(11.60,3.46,r"$\gamma$")
# feedback
A(r"\draw[arS] (12.27,4.62) -- (12.48,4.62) -- (12.48,5.90) -- (4.43,5.90) -- (4.43,5.72);"); A(r"\node[tx,fill=pane,inner xsep=2pt,text=sel] at (8.75,5.90) {$F(\mathbf s)$ to the search, $\min_{\mathbf s}F$};")
T(4.50,4.20,r"SFS: add the site","font=\\scriptsize"); T(4.50,3.90,r"that lowers $F$ most,","font=\\scriptsize"); T(4.50,3.60,r"stop if none does","font=\\scriptsize"); 
# held-out
A(r"\draw[arS] (12.27,4.34) -- (12.95,4.34);"); T(12.80,4.56,r"$\mathbf s^{\star}$","text=sel")
B(12.95,3.72,14.75,5.72,"opC"); T(13.85,5.50,r"\textbf{refit} $\mathbf w,b$"); T(13.85,5.16,"all training"); T(13.85,4.86,"participants"); A(r"\draw[ink!50,line width=.4pt] (13.1,4.66) -- (14.6,4.66);"); T(13.85,4.44,r"\textbf{test}"); T(13.85,4.12,"held-out fold")
arr((14.75,4.72),(15.05,4.72))
B(15.05,3.20,17.70,5.98); T(16.375,5.76,r"\textbf{paired comparison}"); 
for q,(s,v) in enumerate(((r"$\mathrm{BA}(\mathbf s^{\star})$",.78),(r"random, same $k$",.71),(r"MI top-$k$",.75),(r"fixed layouts",.79),(r"all 60",.82))): T(15.17,5.36-q*.40,s,"anchor=west")
T(15.17,3.38,"Wilcoxon, Holm","anchor=west,text=ink!75")
A(r"\draw[decorate,decoration={brace,amplitude=3pt},ink,line width=.6pt] (17.02,5.14) -- (17.02,3.60);"); T(17.42,4.37,r"$\Delta$"); 

# ================================================================= (c)
Y=2.88
B(0,0,11.55,Y,"pan"); T(.12,Y-.24,r"\textbf{(c) Matched experiment:} same 27 candidates, same $k$, same trials","anchor=west,font=\\small")
for y,M,c,nm,se,sg,t in ((1.92,ZF,"cFM",r"\mathbf Z^{\mathrm F}",d["transfer"],"F","transfer"),(.66,ZH,"cHS",r"\mathbf Z^{\mathrm H}",d["reselect"],"H","re-selection")):
    heat(.30,y-.24,1.45,.48,M,2.2,frame=c); T(.30,y+.41,rf"${nm}$, {t}",f"anchor=west,font=\\scriptsize,text={c}"); arr((1.75,y),(2.12,y),st="ar"+sg)
    B(2.12,y-.40,4.22,y+.40,"opS"); T(3.17,y+.17,r"$\min_{\mathbf s}F$ by SFS"); T(3.17,y-.17,r"$\|\mathbf s\|_1=k$; $k=3,4$"); arr((4.22,y),(4.55,y),st="ar"+sg)
    head(5.12,y-.03,.40,sel=se,col=c,dot=.06,seldot=.15,sites={q:"black!45" for q in POST},base="black!15")
    T(5.72,y+.17,", ".join(se[:2])+",","anchor=west"); T(5.72,y-.17,", ".join(se[2:]),"anchor=west")
    arr((6.88,y),(7.20,y),st="ar"+sg)
B(7.20,.26,9.30,2.32,"opC"); T(8.25,2.06,r"\textbf{refit and test}"); T(8.25,1.74,r"both on $\mathbf Z^{\mathrm H}$"); A(r"\draw[ink!60,line width=.4pt] (7.4,1.52) -- (9.1,1.52);"); T(8.25,1.29,"shared mask"); T(8.25,.97,r"9,267 trials"); T(8.25,.60,"10 outer folds")
circ(9.95,1.29,r"$-$"); arr((9.30,1.92),(9.95,1.92),(9.95,1.49),st="arF"); arr((9.30,.66),(9.95,.66),(9.95,1.09),st="arH"); T(9.72,2.10,r"$\mathrm{BA}_{\mathrm T}$","text=cFM"); T(9.72,.46,r"$\mathrm{BA}_{\mathrm R}$","text=cHS")
arr((10.15,1.29),(10.42,1.29)); T(10.95,1.47,r"$\Delta\mathrm{BA}$"); T(10.95,1.12,r"(gain)")

# ================================================================= (d)
B(11.70,0,17.85,Y,"pan"); T(11.82,Y-.24,r"\textbf{(d) Source tests}, 20 partitions","anchor=west,font=\\small")
rows=[(r"$\mathbf X^{\mathrm F}-\mathbf 1\,\mathbf x^{\mathrm F}_{\mathrm{CPz}}$","ICA-cleaned test signal","opF"),(r"$\mathbf Z^{\mathrm H}_{\mathbf s}-\mathbf E\widehat{\mathbf B}$","eye proxies regressed out","opH"),(r"thirds by eye p--p","gain against eye activity","opE"),(r"$[\,\mathbf E\;\;\mathbf Z^{\mathrm H}_{\mathbf s}]$","EEG added to eye signals","opE")]
for q,(a,b,s) in enumerate(rows):
    y=2.13-q*.56; B(11.85,y-.23,14.42,y+.23,s); T(13.135,y,a); T(14.55,y,b,"anchor=west")
pre=r"""\documentclass[border=2pt]{standalone}
% Generated by make_fig1_pipeline.py from fig1_data.json
\input{figstyle}
\usepackage{amssymb}
\usepackage{bm}
\definecolor{ink}{HTML}{1F2A44}
\definecolor{pane}{HTML}{FFFFFF}
\definecolor{edge}{HTML}{1F2A44}
\definecolor{fYel}{HTML}{FFE08C}
\definecolor{fRed}{HTML}{FF5A5A}
\definecolor{fCya}{HTML}{45C4FF}
\definecolor{fPea}{HTML}{F8CBAD}
\definecolor{fGre}{HTML}{8FD6A0}
\definecolor{lCre}{HTML}{FFF2CC}
\definecolor{lPea}{HTML}{FBE5D6}
\definecolor{lGre}{HTML}{E2F0D9}
\definecolor{cFM}{HTML}{1F10B4}
\definecolor{cHS}{HTML}{E00000}
\definecolor{sel}{HTML}{7030A0}
\definecolor{eye}{HTML}{00A04A}
\definecolor{pos}{HTML}{E00000}
\definecolor{neg}{HTML}{1F10B4}
\begin{document}
\begin{tikzpicture}[font=\footnotesize,line cap=round,line join=round,
 pan/.style={draw=black,fill=pane,line width=.8pt,dash pattern=on 6pt off 2pt on 1pt off 2pt},
 op/.style={draw=ink,fill=white,line width=.7pt}, box/.style={draw=ink,fill=white,line width=.7pt},
 opF/.style={op,fill=fYel}, opH/.style={op,fill=fRed}, opE/.style={op,fill=fGre}, opS/.style={op,fill=fPea}, opC/.style={op,fill=fCya}, opT/.style={op,fill=lCre}, phi/.style={op,line width=.8pt},
 loop/.style={draw=ink,dashed,line width=.7pt},
 tx/.style={font=\footnotesize,align=center,inner sep=0pt}, lb/.style={font=\scriptsize,inner sep=1.2pt},
 nd/.style={circle,draw=ink,fill=white,line width=.8pt,minimum size=.40cm,inner sep=0pt,font=\small},
 ar/.style={-{Latex[length=1.7mm,width=1.3mm]},draw=ink,line width=.7pt}, arF/.style={ar,draw=cFM,line width=1pt}, arH/.style={ar,draw=cHS,line width=1pt}, arE/.style={ar,draw=eye,line width=1pt}, arS/.style={ar,draw=sel,line width=1pt}]
\path[use as bounding box] (0,0) rectangle (17.85,10.95);
"""
open("Fig1_pipeline.tex","w").write(pre+"\n".join(x for x in L if x)+"\n\\end{tikzpicture}\n\\end{document}\n")
