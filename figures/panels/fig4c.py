#!/usr/bin/env python3
"""Fig. 4c - fraction of sp3 carbon against internal RMSD.

The second descriptor that adaptation moved and that tracks rigidity
(rho = -0.685, exact permutation P = 0.0347, leave-one-out -0.88 to -0.57).
Unlike spiro count it is continuous across the set, so it shows the same
relation without the two-group caveat - but with a weaker rho, and it does not
separate lanabecestat from the flexible molecules as cleanly.

As in panel b, ligands are pooled across arms and no between-arm test is
implied. Across the full grid of 30 descriptor-behaviour tests nothing survives
Benjamini-Hochberg correction (best q = 0.347), so this is a mechanistic
hypothesis supported at n = 10, not an established quantitative relationship.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
d = pd.read_csv(os.path.join(S.DATA, "ligand_descriptors.csv"))

fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.scatter(d.fraction_csp3, d.internal_rmsd, s=46,
           color=[S.colour(n) for n in d.name], zorder=5,
           edgecolor=S.SURFACE, linewidth=0.8)
for _, r in d.iterrows():
    # level with its own point: see the note in fig4b
    ax.annotate(r["name"], (r.fraction_csp3, r.internal_rmsd),
                textcoords="offset points", xytext=(7, 0), va="center",
                fontsize=6.9, color=S.colour(r["name"]))

ax.text(0.97, 0.955, "ρ = −0.685\nP = 0.0347", transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color=S.INK, linespacing=1.4)

ax.set_xlabel("Fraction sp³ carbon")
ax.set_ylabel("Ligand internal RMSD (Å)")
ax.set_xlim(0.07, 0.78)
ax.set_ylim(0.5, 2.35)
S.arm_legend(ax, loc="lower left", bbox_to_anchor=(-0.02, -0.02))
S.save(fig, "fig4c")
