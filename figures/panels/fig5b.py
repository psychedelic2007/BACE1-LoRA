#!/usr/bin/env python3
"""Fig. 5b - the advantage is one residue: Asp228.

Per-residue MM-GBSA decomposition at the catalytic site, mean of three
replicates, as a heat map over the ten ligands. Residues are given by PDB
numbering (topology indices 34, 222, 73, 74).

The pattern is the result. Asp32 contributes between +0.32 and -1.20 in every
system and the flap residues Tyr71 and Thr72 are flat at about -2 and -0.5
irrespective of arm; the whole between-arm difference sits in the Asp228
column. Two of the three adapted ligands show it (-8.65 and -10.12 against
-3.13 to +1.03 for every comparator) and lora_0342 does not (-1.79), which the
panel shows rather than averages away.

A diverging map is correct here because zero is meaningful - it is the boundary
between a residue that helps binding and one that opposes it - so the midpoint
is pinned to zero and the two poles are a warm/cool pair with a neutral centre.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import panelstyle as S

S.apply_style()
lg = pd.read_csv(os.path.join(S.DATA, "energy_per_ligand.csv")).set_index("system")

RES = ["Asp32", "Asp228", "Tyr71", "Thr72"]
order = S.LIGANDS
M = np.array([[lg.loc[s, r] for r in RES] for s in order], float)

vmax = float(np.nanmax(np.abs(M)))
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

fig, ax = plt.subplots(figsize=(3.6, 3.2))
im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
ax.grid(False)

for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        # U+2212 MINUS, matching the manuscript rather than a hyphen
        ax.text(j, i, f"{v:+.2f}".replace("-", "\u2212"),
                ha="center", va="center", fontsize=7.4,
                color=S.SURFACE if abs(v) > 0.55 * vmax else S.INK)

ax.set_xticks(range(len(RES)), RES)
ax.set_yticks(range(len(order)), order)
for t, s in zip(ax.get_yticklabels(), order):
    t.set_color(S.colour(s))
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)

cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("ΔE per residue (kcal mol⁻¹)", fontsize=8)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7.5, length=2)
S.save(fig, "fig5b")
