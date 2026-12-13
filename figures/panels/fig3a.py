#!/usr/bin/env python3
"""Fig. 3a - every trajectory, drawn.

Minimum distance from any ligand heavy atom to an Asp32 or Asp228 carboxyl
oxygen against time: ten ligands (rows) x three replicates (columns), all 30
independent 100 ns trajectories with nothing averaged and nothing omitted.

The grid is the honest form for this result. Arm means separate completely, but
four of the ten ligands have a replicate that behaves unlike its siblings
(pre_0452 ranges 2.7-98.6% occupancy, lanabecestat 36.8-98.7%), and a bar chart
would hide exactly that. The reader can see both the separation and its
variance.

The shaded band is the first 10 ns, discarded before any metric is computed.
The dashed line is the 3.0 A criterion; the percentage in each cell is the
occupancy of the retained 10-100 ns window.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
ts = json.load(open(os.path.join(S.DATA, "ts_mindist.json")))
rep = pd.read_csv(os.path.join(S.DATA, "md_per_replicate.csv"))

fig, axes = plt.subplots(len(S.LIGANDS), 3, figsize=(6.9, 9.8),
                         sharex=True, sharey=True)
for i, sysname in enumerate(S.LIGANDS):
    col = S.colour(sysname)
    for j, r in enumerate((1, 2, 3)):
        ax = axes[i, j]
        d = ts[f"{sysname}|{r}"]
        ax.axvspan(0, 10, color=S.GRID, alpha=0.75, lw=0, zorder=1)
        ax.axhline(3.0, color=S.INK_MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.plot(d["t"], d["d"], color=col, lw=0.45, zorder=3)
        occ = float(rep[(rep.system == sysname) & (rep.replicate == r)].occ.iloc[0])
        ax.text(0.975, 0.90, f"{occ:.1f}%", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.4, color=S.INK,
                fontweight="bold")
        ax.set_ylim(1.4, 11)
        ax.set_xlim(0, 100)
        ax.grid(False)
        if j == 0:
            ax.set_ylabel(sysname, fontsize=7.6, color=col,
                          fontweight="bold", rotation=0, ha="right",
                          va="center", labelpad=22)
        if i == 0:
            ax.set_title(f"replicate {r}", fontsize=8, fontweight="normal",
                         color=S.INK_SOFT, loc="center", pad=4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

fig.supxlabel("Time (ns)", fontsize=9, y=0.012)
fig.supylabel("Minimum ligand–dyad distance (Å)", fontsize=9, x=0.018)
fig.subplots_adjust(hspace=0.22, wspace=0.10, left=0.235, right=0.99,
                    top=0.972, bottom=0.062)
S.save(fig, "fig3a")
