#!/usr/bin/env python3
"""Fig. 4a - ligand internal RMSD: the adapted ligands are the rigid ones.

Internal RMSD is computed after per-frame self-superposition of the ligand, so
rigid-body motion in the pocket is removed and what remains is conformational
change within the molecule. It is measured from the ligand alone, with no
reference to the protein, which is what makes it independent evidence rather
than a restatement of dyad occupancy.

The separation is complete and runs the opposite way to occupancy: arm means
0.959 A (adapted) against 1.913 A (unadapted) and 1.388 A (clinical),
Cliff's delta = -1.000.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
rep = pd.read_csv(os.path.join(S.DATA, "md_per_replicate.csv"))
lig = pd.read_csv(os.path.join(S.DATA, "md_per_ligand.csv")).set_index("system")

order = sorted(S.LIGANDS, key=lambda s: lig.loc[s, "ir"])
y = np.arange(len(order))[::-1]

fig, ax = plt.subplots(figsize=(3.9, 3.0))
for yi, s in zip(y, order):
    c = S.colour(s)
    ax.barh(yi, lig.loc[s, "ir"], height=0.62, color=c, alpha=0.9, zorder=3)
    v = rep[rep.system == s].ir.to_numpy(float)
    off = np.linspace(-0.17, 0.17, len(v))
    ax.scatter(v, yi + off, s=14, facecolor=S.SURFACE, edgecolor=S.INK,
               linewidth=0.9, zorder=6)

for arm in S.ARM_ORDER:
    m = lig[lig.arm == arm].ir.mean()
    ax.axvline(m, color=S.ARM[arm], lw=1.4, ls=(0, (4, 2)), zorder=2)
    ax.annotate(f"{m:.2f}", (m, len(order) - 0.35), ha="center", va="bottom",
                fontsize=7.2, color=S.ARM[arm], fontweight="bold",
                annotation_clip=False)

ax.set_yticks(y, order)
for t, s in zip(ax.get_yticklabels(), order):
    t.set_color(S.colour(s))
ax.set_xlabel("Ligand internal RMSD (Å)\nmore rigid  ←      →  more flexible")
ax.set_xlim(0, 2.45)
ax.set_ylim(-0.7, len(order) - 0.25)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
S.save(fig, "fig4a")
