"""Step 8: paper figures (PNG, 300 dpi). Plots computed results only; no model fitting.

Inputs: step5_subset_curves.csv.gz, step5_per_participant.csv, step5c_summary.csv, step6_summary.csv, step6_runs.csv,
        step6_per_participant.csv, step6_convergence.csv, step6c_matched.csv, step6c_random_draws.csv
Outputs:
  fig_a_ba_vs_k.png            target BA vs number of channels: random (mean of 100 draws, 5-95% band of draw means),
                               MI top-k, all-channel B1, Riemannian B2 (low C); BGWO/GA configs at mean k (k range bars)
  fig_b_gamma_tradeoff.png     target BA vs within-participant session BA across gamma settings (BGWO), with the 100
                               random subsets at the same fold-wise k (draw means and their mean)
  fig_c_topography.png         channel selection frequency over the 10 outer folds: BGWO default, GA default, BGWO gamma=0
  fig_d_convergence.png        best fitness vs evaluations, per outer fold, BGWO and GA at default weights
  fig_e_per_participant.png    per-participant BA: BGWO / GA default vs mean of random subsets at matched k
Main feature set (540 features) throughout. Means are over the 47 participants; error bars are t-based 95% CIs.
"""
import os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "lines.linewidth": 2})
def ci(v):
    v = np.asarray(v, float); return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

cur = pd.read_csv(f"{H}/step5_subset_curves.csv.gz"); cur = cur[cur.feature_set == "main"]
s5 = pd.read_csv(f"{H}/step5_per_participant.csv")
b1 = s5[(s5.method == "B1_all_channels_LDA") & (s5.feature_set == "main")].ba
b2 = pd.read_csv(f"{H}/step5c_summary.csv")["mean"].iloc[0]
summ = pd.read_csv(f"{H}/step6_summary.csv").set_index("config")
runs = pd.read_csv(f"{H}/step6_runs.csv"); pp6 = pd.read_csv(f"{H}/step6_per_participant.csv")
conv = pd.read_csv(f"{H}/step6_convergence.csv")
mat = pd.read_csv(f"{H}/step6c_matched.csv"); draws = pd.read_csv(f"{H}/step6c_random_draws.csv")
LABEL = {"bgwo_default": "BGWO (default)", "ga_default": "GA (default)", "bgwo_g0": "BGWO γ=0",
         "bgwo_g0.25": "BGWO γ=0.25", "bgwo_g1": "BGWO γ=1", "bgwo_b0": "BGWO β=0", "bgwo_b0.1": "BGWO β=0.1"}

# ---------------------------------------------------------------- (a) BA vs k
rnd = cur[cur.method == "B3_random"].groupby(["k", "draw"]).ba.mean().groupby("k")
rk = pd.DataFrame(dict(mean=rnd.mean(), lo=rnd.quantile(.05), hi=rnd.quantile(.95)))
mik = cur[cur.method == "B4_MI_topk"].groupby("k").ba.mean()
LABEL_AT = {"bgwo_g0": (21, 0.827), "bgwo_g0.25": (11, 0.836), "bgwo_g1": (9, 0.735), "bgwo_b0": (14, 0.766),
            "bgwo_b0.1": (11, 0.751)}
fig, ax = plt.subplots(figsize=(6.6, 5.2))
ax.fill_between(rk.index, rk.lo, rk.hi, color=GREY, alpha=.25, lw=0, label="Random subsets, 5–95% of 100 draws")
ax.plot(rk.index, rk["mean"], color=GREY, label="Random subsets, mean")
ax.plot(mik.index, mik.values, color=AQUA, label="MI ranking, top-k")
ax.errorbar([60], [b1.mean()], yerr=[ci(b1)], fmt="s", ms=7, color=INK, capsize=3, label="All 60 channels (B1)")
ax.axhline(b2, color=INK2, ls=":", lw=1.5, label="Riemannian TS + LR (B2, all channels)")
for cfg, col in [("bgwo_default", BLUE), ("ga_default", ORANGE)]:
    r = summ.loc[cfg]
    ax.errorbar(r.k_mean, r["mean"], xerr=[[r.k_mean - r.k_min], [r.k_max - r.k_mean]],
                yerr=[[r["mean"] - r.ci_low], [r.ci_high - r["mean"]]], fmt="o", ms=11, color=col,
                mec="white", mew=1.5, capsize=2, elinewidth=1.2, label=LABEL[cfg] + ", mean k")
for cfg in ["bgwo_g0", "bgwo_g0.25", "bgwo_g1", "bgwo_b0", "bgwo_b0.1"]:
    r = summ.loc[cfg]
    ax.errorbar(r.k_mean, r["mean"], xerr=[[r.k_mean - r.k_min], [r.k_max - r.k_mean]], fmt="o", ms=5, mew=1.4,
                mfc="white", mec=BLUE, ecolor=BLUE, elinewidth=1, zorder=6)
    ax.annotate(f"{LABEL[cfg]} (k̄={r.k_mean:.1f})", (r.k_mean, r["mean"]), xytext=LABEL_AT[cfg], textcoords="data", fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=.6, shrinkA=1, shrinkB=4))
ax.plot([], [], "o", mfc="white", mec=BLUE, label="BGWO weight-sensitivity settings")
ax.set(xlabel="Number of channels k", ylabel="Balanced accuracy (encoding vs maintenance)", xlim=(0, 62))
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
fig.savefig(f"{H}/fig_a_ba_vs_k.png"); plt.close(fig)

# ---------------------------------------------------------------- (b) gamma trade-off
GAM = [("bgwo_g0", 0), ("bgwo_g0.25", .25), ("bgwo_default", .5), ("bgwo_g1", 1)]
shades = ["#9dc8f7", "#519ced", "#257de0", "#0f4a96"]
fig, ax = plt.subplots(figsize=(6, 4.4))
for (cfg, g), col in zip(GAM, shades):
    m, d = mat[mat.config == cfg], draws[draws.config == cfg]
    ax.scatter(d.session_ba, d.ba, s=6, color=col, alpha=.35, lw=0)
    rx, ry = m.rnd_session.mean(), m.rnd_ba.mean()
    sx, sy = m.sel_session.mean(), m.sel_ba.mean()
    ax.plot([rx, sx], [ry, sy], color=col, lw=1, alpha=.8)
    ax.scatter(rx, ry, marker="D", s=40, facecolor="white", edgecolor=col, lw=1.5, zorder=3)
    ax.errorbar(sx, sy, xerr=ci(m.sel_session), yerr=ci(m.sel_ba), fmt="o", ms=8, color=col, mec="white", mew=1.5,
                capsize=2, elinewidth=1, zorder=4)
    ax.annotate(f"γ={g:g}  (k̄={summ.loc[cfg].k_mean:.1f})", (sx, sy), xytext=(7, 4), textcoords="offset points",
                fontsize=7.5, color=INK)
ax.scatter([], [], marker="o", color=BLUE, label="BGWO-selected subset (mean ± 95% CI)")
ax.scatter([], [], marker="D", facecolor="white", edgecolor=BLUE, label="Random subsets at same k, mean")
ax.scatter([], [], s=6, color=BLUE, alpha=.35, label="Random subsets, individual draws")
ax.axvline(.5, color=INK2, lw=.8, ls="--"); ax.text(.502, ax.get_ylim()[0] + .002, "session chance", fontsize=7, color=INK2)
ax.set(xlabel="Session decodability (within-participant BA, avatar vs stick)",
       ylabel="Target balanced accuracy (encoding vs maintenance)")
ax.legend(fontsize=7, loc="lower right")
fig.savefig(f"{H}/fig_b_gamma_tradeoff.png"); plt.close(fig)

# ---------------------------------------------------------------- (c) topography
z = np.load(f"{H}/step4_features.npz", allow_pickle=True)
CH = list(dict.fromkeys(n.split("|")[0] for n in z["feature_names"]))
info = mne.create_info(CH, 500., "eeg")
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); info.set_montage(mne.channels.make_standard_montage("standard_1005"))
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
cmap, norm = plt.get_cmap("Blues"), Normalize(0, 1)
fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.6))
for ax, cfg in zip(axes, ["bgwo_default", "ga_default", "bgwo_g0"]):
    sel = runs[runs.config == cfg].channels.str.split().explode().value_counts()
    freq = np.array([sel.get(c, 0) / 10 for c in CH])
    mne.viz.plot_sensors(info, kind="topomap", axes=ax, show=False, pointsize=0, linewidth=0)
    pos = ax.collections[0].get_offsets().data.copy()                 # 2-D electrode positions in the MNE head frame
    ax.collections[0].remove()
    z0 = freq == 0
    ax.scatter(pos[z0, 0], pos[z0, 1], s=6, color="#d0d0d0", zorder=3)
    ax.scatter(pos[~z0, 0], pos[~z0, 1], s=18 + 110 * freq[~z0], c=freq[~z0], cmap=cmap, norm=norm,
               edgecolor=INK, linewidth=.6, zorder=4)
    hi = [f"{c} {int(sel[c])}" for c in sel.index if sel[c] >= 5]
    lines = [", ".join(hi[i:i + 3]) for i in range(0, len(hi), 3)]
    ax.text(.5, -.04, "≥5/10 folds: " + ("\n".join(lines) if lines else "none"), transform=ax.transAxes, ha="center",
            va="top", fontsize=6.5, color=INK)
    ax.set_title(f"{LABEL[cfg]}\nk̄ = {summ.loc[cfg].k_mean:.1f}", fontsize=9)
cb = fig.colorbar(ScalarMappable(norm, cmap), ax=axes, shrink=.7, pad=.02)
cb.set_label("Selected in fraction of 10 outer folds")
fig.text(.02, .02, "Each dot is an electrode (no interpolation); colour and size = fraction of the 10 outer folds in which it "
         "was selected. Grey: never selected. Below each head: channels selected in ≥5 of 10 folds (count).", fontsize=6.5, color=INK2)
fig.savefig(f"{H}/fig_c_topography.png"); plt.close(fig)

# ---------------------------------------------------------------- (d) convergence
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
for ax, (cfg, col) in zip(axes, [("bgwo_default", BLUE), ("ga_default", ORANGE)]):
    c = conv[conv.config == cfg].assign(evals=lambda d: (d.iteration + 1) * 20)
    for f, g in c.groupby("fold"):
        ax.plot(g.evals, g.best_F, color=col, lw=.8, alpha=.35)
    m = c.groupby("evals").best_F.mean()
    ax.plot(m.index, m.values, color=col, lw=2.2, label="mean over 10 outer folds")
    ax.set(title=LABEL[cfg], xlabel="Fitness evaluations (population 20)", xlim=(0, 1000))
    ax.plot([], [], color=col, lw=.8, alpha=.5, label="individual outer folds"); ax.legend(fontsize=7)
axes[0].set_ylabel("Best fitness F so far (lower is better)")
fig.text(.02, -.16, "Note: GA was not converged at the 1,000-evaluation budget. Its last improvement came at 840–1,000 "
         "evaluations in all 10 folds,\nand all 10 folds still improved in the last 200 evaluations (mean drop in F 0.0047). "
         "BGWO's last improvement came at 220–480 evaluations in 9 of 10 folds\n(one fold made a final small improvement at 1,000).", fontsize=7, color=INK2)
fig.savefig(f"{H}/fig_d_convergence.png"); plt.close(fig)

# ---------------------------------------------------------------- (e) per participant
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharex=True, sharey=True)
mm = mat[mat.config.isin(["bgwo_default", "ga_default"])]
lo, hi = min(mm.rnd_ba.min(), mm.sel_ba.min()) - .02, max(mm.rnd_ba.max(), mm.sel_ba.max()) + .02
for ax, (cfg, col) in zip(axes, [("bgwo_default", BLUE), ("ga_default", ORANGE)]):
    m = mat[mat.config == cfg]
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=.8, ls="--")
    ax.scatter(m.rnd_ba, m.sel_ba, s=28, color=col, edgecolor="white", lw=.8, zorder=3)
    nab = int((m.sel_ba > m.rnd_ba).sum())
    ax.text(.04, .94, f"{nab}/{len(m)} participants above the diagonal\nmean difference {(m.sel_ba - m.rnd_ba).mean():+.4f}",
            transform=ax.transAxes, fontsize=7.5, color=INK, va="top")
    ax.set(title=LABEL[cfg], xlabel="Random subsets at same k (mean of 100 draws)", xlim=(lo, hi), ylim=(lo, hi))
    ax.set_aspect("equal")
axes[0].set_ylabel("Selected subset, balanced accuracy")
fig.savefig(f"{H}/fig_e_per_participant.png"); plt.close(fig)
print("figures written")
