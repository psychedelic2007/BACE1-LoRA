#!/usr/bin/env python3
"""Fig. 3b - dyad occupancy by ligand, with every replicate shown.

The unit of replication is the ligand, so the ligand mean is the bar and the
three trajectories behind it are drawn as points. Arm means are marked on the
right. The ligand distributions do not overlap between the adapted arm and
either comparator arm (Cliff's delta = +1.000), but the panel also shows why
the P value cannot go below 0.100: there are three ligands per arm, and the
exact two-sided rank-sum floor at 3 versus 3 is 0.100.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
rep = pd.read_csv(os.path.join(S.DATA, "md_per_replicate.csv"))
lig = pd.read_csv(os.path.join(S.DATA, "md_per_ligand.csv")).set_index("system")

order = S.LIGANDS
y = np.arange(len(order))[::-1]

fig, ax = plt.subplots(figsize=(3.9, 3.1))
for yi, s in zip(y, order):
    c = S.colour(s)
    ax.barh(yi, lig.loc[s, "occ"], height=0.62, color=c, alpha=0.9, zorder=3)
    v = rep[rep.system == s].occ.to_numpy(float)
    off = np.linspace(-0.17, 0.17, len(v))
    ax.scatter(v, yi + off, s=14, facecolor=S.SURFACE, edgecolor=S.INK,
               linewidth=0.9, zorder=6)

for arm in S.ARM_ORDER:
    m = lig[lig.arm == arm].occ.mean()
    ax.axvline(m, color=S.ARM[arm], lw=1.4, ls=(0, (4, 2)), zorder=2)
    ax.annotate(f"{m:.1f}", (m, len(order) - 0.35), ha="center", va="bottom",
                fontsize=7.2, color=S.ARM[arm], fontweight="bold",
                annotation_clip=False)

ax.set_yticks(y, order)
for t, s in zip(ax.get_yticklabels(), order):
    t.set_color(S.colour(s))
ax.set_xlabel("Dyad occupancy over 10–100 ns (%)")
ax.set_xlim(0, 103)
ax.set_ylim(-0.7, len(order) - 0.25)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.text(0.015, 0.045, "arm means  — —",
        transform=ax.transAxes, fontsize=7, color=S.INK_SOFT)
S.save(fig, "fig3b")
