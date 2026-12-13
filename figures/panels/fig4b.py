#!/usr/bin/env python3
"""Fig. 4b - rigidity tracks spiro content, across the arm boundary.

Spiro atom count against ligand internal RMSD for all ten simulated ligands
(Spearman rho = -0.749, exact permutation P = 0.0214 over all 10! = 3,628,800
label assignments, leave-one-out range -0.89 to -0.64).

Lanabecestat carries the argument. It is a clinical comparator with two spiro
atoms, and it sits with the spiro-bearing molecules rather than with its arm -
fifth most rigid in the set, far from the other comparator atabecestat, which
has none. A descriptor that merely encoded arm membership could not place a
molecule that neither model generated.

The panel pools ligands across arms and is not a between-arm comparison. Spiro
count is effectively binary here (0 for six ligands, 2-3 for four), so the
correlation is a two-group contrast written as a rho, not a dose-response; the
points are drawn with that in mind.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
d = pd.read_csv(os.path.join(S.DATA, "ligand_descriptors.csv"))
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(4.0, 3.1))
for _, r in d.iterrows():
    c = S.colour(r["name"])
    ax.scatter(r.spiro_atoms, r.internal_rmsd, s=46, color=c, zorder=5,
               edgecolor=S.SURFACE, linewidth=0.8)
    # label level with its own point, never above it: an offset label pairs
    # visually with the next point up and mislabels the panel
    ax.annotate(r["name"], (r.spiro_atoms, r.internal_rmsd),
                textcoords="offset points", xytext=(8, 0), fontsize=6.9,
                color=c, ha="left", va="center")

# Both comparators are annotated, because at n = 10 they point opposite ways.
# Lanabecestat supports the relation (2 spiro, rigid, unlike its arm);
# verubecestat contradicts it (0 spiro, yet the third most rigid ligand).
# Showing only the first would make the panel an argument rather than a plot.
lan = d[d.name == "lanabecestat"].iloc[0]
ax.annotate("2 spiro atoms:\nrigid, with\nits chemistry",
            xy=(lan.spiro_atoms, lan.internal_rmsd),
            xytext=(3.25, 1.98), fontsize=6.8, color=S.INK_SOFT,
            ha="left", va="top", linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))
ver = d[d.name == "verubecestat"].iloc[0]
ax.annotate("no spiro atoms, yet\nthird most rigid",
            xy=(ver.spiro_atoms, ver.internal_rmsd),
            xytext=(0.42, 0.90), fontsize=6.8, color=S.INK_SOFT,
            ha="left", va="top", linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))

ax.text(0.97, 0.955, "ρ = −0.749\nP = 0.0214", transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color=S.INK, linespacing=1.4)

ax.set_xlabel("Spiro atoms")
ax.set_ylabel("Ligand internal RMSD (Å)")
ax.set_xticks([0, 1, 2, 3])
ax.set_xlim(-0.30, 4.80)
ax.set_ylim(0.5, 2.35)
S.arm_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17),
             ncol=3, frameon=False, columnspacing=1.4,
             handlelength=1.4, handletextpad=0.5)
fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.26)
S.save(fig, "fig4b")
