#!/usr/bin/env python3
"""Fig. 3c - dyad hydrogen-bond occupancy, the measure that matters.

Fraction of retained frames carrying at least one ligand-dyad hydrogen bond
(donor-acceptor 3.5 A, D-H...A angle 150 deg), by ligand, with the three
replicates shown.

This is the measure on which the adapted arm's margin is largest (0.755 against
0.214 and 0.152) and the one that distinguishes engaging the pharmacophore from
sitting beside it. pre_0080 is annotated because it is the case that makes the
distinction: 83.6% distance-based occupancy and not one hydrogen bond in 13,503
retained frames.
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
    ax.barh(yi, lig.loc[s, "hb"], height=0.62, color=c, alpha=0.9, zorder=3)
    v = rep[rep.system == s].hb.to_numpy(float)
    off = np.linspace(-0.17, 0.17, len(v))
    ax.scatter(v, yi + off, s=14, facecolor=S.SURFACE, edgecolor=S.INK,
               linewidth=0.9, zorder=6)

for arm in S.ARM_ORDER:
    m = lig[lig.arm == arm].hb.mean()
    ax.axvline(m, color=S.ARM[arm], lw=1.4, ls=(0, (4, 2)), zorder=2)
    ax.annotate(f"{m:.3f}", (m, len(order) - 0.35), ha="center", va="bottom",
                fontsize=7.2, color=S.ARM[arm], fontweight="bold",
                annotation_clip=False)

yi80 = y[order.index("pre_0080")]
ax.annotate("no dyad H-bond in any of\n13,503 retained frames",
            xy=(0.004, yi80), xytext=(0.30, yi80 - 0.15),
            fontsize=7, color=S.INK_SOFT, va="center",
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))

ax.set_yticks(y, order)
for t, s in zip(ax.get_yticklabels(), order):
    t.set_color(S.colour(s))
ax.set_xlabel("Dyad hydrogen-bond occupancy")
ax.set_xlim(0, 1.0)
ax.set_ylim(-0.7, len(order) - 0.25)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
S.save(fig, "fig3c")
