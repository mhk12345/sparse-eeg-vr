"""Writes Fig3_selected_sites.tex: selection frequency per channel over the 10 outer folds, one head per search
(full-montage pipeline). CPz, the restored recording reference, is framed in every panel.
Usage: python make_topo_fullmontage.py data/fig7_channels.dat Fig3_selected_sites.tex"""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], sep=" ")
out = sys.argv[2]
panels = [("sfs", "SFS", 3.2), ("bgwo", "BGWO", 4.4), ("ga", "GA", 7.4), ("bpso", "BPSO", 17.6),
          ("bgwog0", r"BGWO, $\gamma=0$", 16.2)]
U, R, DX = 1.06, 1.25, 3.55
dot = lambda n: 1.0 + 0.30 * n
L = [r"""\documentclass[border=2pt]{standalone}
\input{figstyle}
\begin{document}
\begin{tikzpicture}[font=\footnotesize]"""]
cpz = d[d.label == "CPz"].iloc[0]
for i, (col, name, kbar) in enumerate(panels):
    L.append(rf"\begin{{scope}}[shift={{({i*DX:.3f}cm,0)}}]")
    r = R * U
    L.append(rf"\draw[black!70, line width=0.6pt] (0,0) circle ({r:.3f}cm);")
    L.append(rf"\draw[black!70, line width=0.6pt] ({-0.16*U:.3f}cm,{r*0.993:.3f}cm) -- (0,{r+0.20*U:.3f}cm) -- ({0.16*U:.3f}cm,{r*0.993:.3f}cm);")
    for s in (-1, 1):
        L.append(rf"\draw[black!70, line width=0.6pt] ({s*r:.3f}cm,{0.22*U:.3f}cm) .. controls ({s*(r+0.16*U):.3f}cm,{0.24*U:.3f}cm) and ({s*(r+0.16*U):.3f}cm,{-0.24*U:.3f}cm) .. ({s*r:.3f}cm,{-0.22*U:.3f}cm);")
    for _, row in d.sort_values(col).iterrows():
        n = int(row[col])
        if n:
            L.append(rf"\filldraw[fill=cG1!{10*n}!white, draw=black, line width=0.35pt] ({row.x*U:.3f}cm,{row.y*U:.3f}cm) circle ({dot(n):.2f}pt);")
    # frame CPz (recording reference) whether or not it was selected
    h = max(dot(int(cpz[col])), 1.6) + 1.6
    L.append(rf"\draw[cSFS, line width=0.9pt] ({cpz.x*U:.3f}cm,{cpz.y*U:.3f}cm) ++(-{h:.2f}pt,-{h:.2f}pt) rectangle ++({2*h:.2f}pt,{2*h:.2f}pt);")
    if i == 0:
        L.append(rf"\node[anchor=west, text=cSFS, inner sep=1pt] at ({cpz.x*U:.3f}cm,{cpz.y*U:.3f}cm) [xshift={h+1.5:.2f}pt] {{\textbf{{CPz}}}};")
    L.append(rf"\node[anchor=south, font=\small] at (0,{r+0.26*U:.3f}cm) {{({'abcde'[i]}) {name}, $\bar k={kbar}$}};")
    top = d[d[col] >= 5].sort_values([col, "label"], ascending=[False, True])
    items = [f"{lab}\\,({int(n)})" for lab, n in zip(top.label, top[col])]
    lines = [", ".join(items[j:j+3]) for j in range(0, len(items), 3)]
    txt = r"\\".join(lines) if lines else "none"
    L.append(rf"\node[anchor=north, align=center, font=\footnotesize, text width=3.45cm, inner sep=0pt] at (0,{-r-0.14*U:.3f}cm) {{$\geq$5/10: {txt}}};")
    L.append(r"\end{scope}")
ly = -R * U - 2.62
lx0 = -1.30
L.append(rf"\node[anchor=west, inner sep=0pt] at ({lx0:.3f}cm,{ly:.3f}cm) {{Selected in $n$ of 10 outer folds:}};")
x = lx0 + 4.30
for n in (1, 2, 4, 6, 8, 10):
    L.append(rf"\filldraw[fill=cG1!{10*n}!white, draw=black, line width=0.35pt] ({x:.3f}cm,{ly:.3f}cm) circle ({dot(n):.2f}pt);")
    L.append(rf"\node[anchor=west] at ({x+0.13:.3f}cm,{ly:.3f}cm) {{{n}}};")
    x += 0.85
x += 0.4
L.append(rf"\draw[cSFS, line width=0.9pt] ({x:.3f}cm,{ly:.3f}cm) ++(-4pt,-4pt) rectangle ++(8pt,8pt);")
L.append(rf"\node[anchor=west] at ({x+0.22:.3f}cm,{ly:.3f}cm) {{CPz, the recording reference, restored as a channel}};")
L.append(r"\end{tikzpicture}")
L.append(r"\end{document}")
open(out, "w").write("\n".join(L) + "\n")
