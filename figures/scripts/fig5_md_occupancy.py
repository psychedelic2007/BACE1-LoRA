#!/usr/bin/env python3
"""Figure 5 - occupancy, and whether the conclusion survives the cutoff.

Panel (a) is the result. Panel (b) is the honesty check that makes (a)
believable: a conclusion that holds at one arbitrary distance cutoff is not a
conclusion, so the whole 3.0-6.0 A sweep is shown. Panel (c) reports the
equilibration decision rather than asserting it.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")

S.apply_style()
rep = pd.read_csv(os.path.join(DATA, "md_per_replicate.csv"))
lig = pd.read_csv(os.path.join(DATA, "md_per_ligand.csv"))
mech = json.load(open(os.path.join(DATA, "mechanism_stats.json")))

ORDER = ["atabecestat", "lanabecestat", "pre_0080", "pre_0385", "pre_0452",
         "lora_0117", "lora_0342", "lora_0040"]
PRETTY = {"lanabecestat": "Lanabecestat", "atabecestat": "Atabecestat"}
CUTS = np.arange(3.0, 6.01, 0.25)

fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.30)

# ------------------------------------------- (a) per-ligand occupancy, dot plot
ax = fig.add_subplot(gs[0, :])
ypos = {s: len(ORDER) - 1 - i for i, s in enumerate(ORDER)}
for s in ORDER:
    row = lig[lig.system == s].iloc[0]
    y = ypos[s]
    c = S.ARM[row.arm]
    reps = rep[rep.system == s]
    # connector across the replicate spread
    ax.plot([reps["occ_3.00"].min(), reps["occ_3.00"].max()], [y, y],
            color=c, lw=1.4, alpha=0.38, solid_capstyle="round", zorder=2)
    # individual replicates, ringed in surface so overlaps stay readable
    ax.scatter(reps["occ_3.00"], [y] * len(reps), s=46, facecolor=c,
               edgecolor=S.SURFACE, linewidth=1.4, zorder=3, alpha=0.95)
    # ligand mean
    ax.scatter([row["occ_primary"]], [y], s=118, marker="D", facecolor=c,
               edgecolor=S.SURFACE, linewidth=1.6, zorder=4)
    ax.text(103, y, f"{row['occ_primary']:.1f}", va="center", ha="left",
            fontsize=7.6, fontweight="bold", color=S.INK)
    if row.pose_loss:
        ax.text(112, y, f"{int(row.pose_loss)}/3 lost", va="center",
                ha="left", fontsize=6.4, color=S.BAD, style="italic")

ax.set_yticks(list(ypos.values()))
ax.set_yticklabels([PRETTY.get(s, s) for s in ORDER])
for tick, s in zip(ax.get_yticklabels(), ORDER):
    tick.set_color(S.ARM[lig[lig.system == s].iloc[0].arm])
    tick.set_fontweight("bold")
    tick.set_fontsize(8)
ax.set_xlim(-3, 128)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Dyad occupancy over 10–50 ns, cutoff ≤ 3.0 Å (% of frames)")
ax.set_title("Per-ligand dyad occupancy: complete separation between arms")
ax.yaxis.grid(False)
ax.text(105.5, len(ORDER) - 0.35, "mean", fontsize=6.6, color=S.INK_MUTED,
        ha="center")

# band separating the arms visually
ax.axhspan(-0.5, 2.5, color=S.ARM["lora"], alpha=0.045, zorder=0)
ax.axhspan(2.5, 5.5, color=S.ARM["pretrained"], alpha=0.045, zorder=0)
ax.axhspan(5.5, 7.5, color=S.ARM["reference"], alpha=0.045, zorder=0)
for arm, yy in (("lora", 1), ("pretrained", 4), ("reference", 6.5)):
    ax.text(1.5, yy, S.LABEL[arm].replace(" DrugGPT", ""), fontsize=6.8,
            color=S.ARM[arm], alpha=0.85, va="center", fontweight="bold")
S.panel_tag(ax, "a", dx=-0.135, dy=1.10)

# legend for the two mark kinds
from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", mfc=S.INK_MUTED, mec=S.SURFACE, mew=1.2,
           ms=6, label="replicate"),
    Line2D([], [], marker="D", ls="", mfc=S.INK_MUTED, mec=S.SURFACE, mew=1.2,
           ms=8, label="ligand mean")],
    loc="lower left", bbox_to_anchor=(0.005, 0.02), ncol=2, handletextpad=0.3,
    columnspacing=1.2, fontsize=7)

# ------------------------------------------------------- (b) the cutoff sweep
ax = fig.add_subplot(gs[1, 0])
for arm in ("reference", "pretrained", "lora"):
    sub = lig[lig.arm == arm]
    ys = np.array([[r[f"occ_{c:.2f}"] for c in CUTS] for _, r in sub.iterrows()])
    ax.fill_between(CUTS, ys.min(0), ys.max(0), color=S.ARM[arm], alpha=0.16,
                    lw=0, zorder=2)
    ax.plot(CUTS, ys.mean(0), color=S.ARM[arm], lw=2.0, zorder=3,
            label=S.LABEL[arm].replace(" DrugGPT", ""))
ax.axvline(3.0, color=S.INK_MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(3.06, 44, "reported\ncutoff", fontsize=6.4, color=S.INK_MUTED,
        va="bottom", linespacing=1.4)
ax.set_xlabel("Distance cutoff (Å)")
ax.set_ylabel("Dyad occupancy (%)")
ax.set_title("Robust to the cutoff")
ax.set_ylim(0, 104)
ax.set_xlim(3, 6)
ax.legend(loc="lower right", fontsize=6.8, handlelength=1.1,
          bbox_to_anchor=(1.0, 0.09))
ax.text(0.985, 0.022, "band = ligand range within arm", transform=ax.transAxes,
        fontsize=6.2, color=S.INK_MUTED, ha="right")
S.panel_tag(ax, "b", dx=-0.19, dy=1.13)

# -------------------------------------------- (c) effect of the 10 ns discard
ax = fig.add_subplot(gs[1, 1])
delta = (rep["occ_3.50"] - rep["occ_full"]).values
colors = [S.ARM[a] for a in rep.arm]
order_idx = np.argsort(delta)
ax.barh(np.arange(len(rep)), delta[order_idx], 0.74,
        color=[colors[i] for i in order_idx], zorder=3)
ax.axvline(0, color=S.INK_MUTED, lw=0.9, zorder=4)
ax.set_yticks([])
ax.set_xlabel("Change in occupancy from\ndiscarding the first 10 ns (pts)")
ax.set_title("Effect of the discard")
ax.set_xlim(-10.5, 6.5)
ax.yaxis.grid(False)
# name only the two extremes, so the panel stays a shape rather than a table
lo, hi = order_idx[0], order_idx[-1]
ax.annotate(f"{rep.iloc[lo].system} r{int(rep.iloc[lo].replicate)}\n"
            f"dissociating: early bound\nframes removed",
            xy=(delta[lo], 0), xytext=(-10.0, 7.0), fontsize=6.2,
            color=S.INK_SOFT, va="center", ha="left", linespacing=1.5,
            arrowprops=dict(arrowstyle="-|>", color=S.INK_MUTED, lw=0.8,
                            shrinkA=2, shrinkB=2))
ax.annotate(f"{rep.iloc[hi].system} r{int(rep.iloc[hi].replicate)}\n"
            f"stable: pose-relaxation\nframes removed",
            xy=(delta[hi], len(rep) - 1), xytext=(-9.0, 17.5), fontsize=6.2,
            color=S.INK_SOFT, va="center", ha="left", linespacing=1.5,
            arrowprops=dict(arrowstyle="-|>", color=S.INK_MUTED, lw=0.8,
                            connectionstyle="arc3,rad=-0.2",
                            shrinkA=2, shrinkB=2))
ax.text(0.985, 0.015, f"24 replicates  ·  median |Δ| = "
        f"{np.median(np.abs(delta)):.1f} pts",
        transform=ax.transAxes, ha="right", fontsize=6.2, color=S.INK_MUTED)
S.panel_tag(ax, "c", dx=-0.12, dy=1.13)

fig.suptitle("Dyad occupancy separates the arms, and the separation survives "
             "every analysis choice",
             y=0.985, fontsize=10.5, fontweight="bold", x=0.015, ha="left")
S.save(fig, "fig5_md_occupancy", OUT)
