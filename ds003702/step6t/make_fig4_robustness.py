import pandas as pd,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
r=pd.read_csv(H/"step6t_partitions.csv"); S=pd.read_csv(H/"step6t_summary.csv")
q=r[r.testfeat=="native"].groupby(["k","arm","seed"]).BA.mean().unstack(1)*100
C={3:"cSFS",4:"cBGWO"}; M={3:"*",4:"square*"}
def pt(x,row,k): return f"\\addplot[only marks,mark={M[k]},mark size=2pt,color={C[k]},mark options={{fill={C[k]},draw=black,line width=0.35pt}},error bars/.cd,y dir=both,y explicit,error bar style={{color={C[k]},line width=0.8pt}},error mark options={{color={C[k]},rotate=90,mark size=2pt}}] coordinates {{({x},{row['diff']:.3f}) += (0,{row.ci_high-row['diff']:.3f}) -= (0,{row['diff']-row.ci_low:.3f})}};\n"
def g(tr,tf,k): return S[(S.trials==tr)&(S.test_features==tf)&(S.k==k)&(S.selected_on=="native")&(S.reference=="full")].iloc[0]
A20="20 partitions, all 9,267 trials"
a=""
for i,k in enumerate((3,4)):
    d=(q.loc[k].native-q.loc[k].full); o=d.drop(0).sort_values().values
    # beeswarm-like even spread: neighbours within 0.12 points sit side by side
    xs=[];last=[]
    for v in o:
        for off in (0,.09,-.09,.18,-.18,.27,-.27):
            if all(abs(v-v2)>.13 or abs(off-o2)>.05 for v2,o2 in last): break
        last.append((v,off)); xs.append((i+off,v))
    a+=f"\\addplot[only marks,mark={M[k]},mark size=1.3pt,color={C[k]},mark options={{fill={C[k]}!45!white,draw={C[k]},line width=0.3pt}}] coordinates {{{' '.join(f'({x:.2f},{v:.3f})' for x,v in xs)}}};\n"
    a+=f"\\addplot[only marks,mark=diamond*,mark size=2.8pt,mark options={{fill=white,draw=black,line width=0.8pt}}] coordinates {{({i},{d[0]:.3f})}};\n"
b="".join(pt(j+(-.13 if k==3 else .13),g(A20,tf,k),k) for j,tf in enumerate(("native","clean_cpz","native_reg")) for k in (3,4))
c="".join(pt(j+(-.13 if k==3 else .13),g(f"tertile{j}","native",k),k) for j in range(3) for k in (3,4))
z="\\draw[black!70,line width=0.5pt,dashed] ({rel axis cs:0,0}|-{axis cs:0,0}) -- ({rel axis cs:1,0}|-{axis cs:0,0});\n"
ax=lambda n,opts,body,letter,title:f"\\begin{{scope}}[xshift={n}cm]\\begin{{axis}}[{opts}]\n{z}{body}\\end{{axis}}\\node[anchor=west,font=\\small] at (-0.95,3.72) {{({letter}) {title}}};\\end{{scope}}\n"
base="scale only axis,height=3.4cm,xmajorgrids=false,xtick style={draw=none},"
t="\\documentclass[border=2pt]{standalone}\n% drawn by make_fig4_robustness.py from step6t_partitions.csv and step6t_summary.csv\n\\input{figstyle}\n\\begin{document}\n\\begin{tikzpicture}\n"
t+=ax(0,base+"width=3.1cm,xmin=-0.55,xmax=1.55,ymin=-0.4,ymax=5,ytick={0,1,2,3,4,5},xtick={0,1},xticklabels={3 channels,4 channels},ylabel={Gain (points)},ylabel style={yshift=-3pt}",a,"a","Twenty splits")
t+=ax(5.0,base+"width=5.2cm,xmin=-0.5,xmax=2.5,ymin=-5,ymax=8,ytick={-4,-2,0,2,4,6,8},xtick={0,1,2},xticklabels={{Headset\\\\signal},{ICA-cleaned\\\\signal},{Regressed on\\\\eye proxies}},xticklabel style={align=center}",b,"b","Signal used to test the decoder")
t+=ax(11.9,base+"width=5.0cm,xmin=-0.5,xmax=2.5,ymin=-7,ymax=12,ytick={-6,-3,0,3,6,9,12},xtick={0,1,2},xticklabels={{Lowest\\\\third},{Middle\\\\third},{Highest\\\\third}},xticklabel style={align=center}",c,"c","Eye-proxy amplitude of the trial")
t+="\\begin{scope}[yshift=-1.35cm,xshift=5.3cm,font=\\footnotesize]"
t+="\\draw plot[mark=*,mark size=2pt,mark options={fill=cSFS,draw=black,line width=0.35pt}] coordinates {(0,0)}; \\node[anchor=west] at (0.08,0) {3 channels};"
t+="\\draw plot[mark=square*,mark size=2pt,mark options={fill=cBGWO,draw=black,line width=0.35pt}] coordinates {(2.1,0)}; \\node[anchor=west] at (2.18,0) {4 channels};"
t+="\\draw plot[mark=diamond*,mark size=2.8pt,mark options={fill=white,draw=black,line width=0.8pt}] coordinates {(4.2,0)}; \\node[anchor=west] at (4.3,0) {split of the primary analysis};\\end{scope}\n"
t+="\\end{tikzpicture}\n\\end{document}\n"
open(H.parents[1]/"paper_figures"/"Fig4_robustness.tex","w").write(t)
