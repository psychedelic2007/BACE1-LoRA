#!/usr/bin/env python3
"""Extended Data Fig. 2b - the result does not depend on the equilibration discard.

Dyad occupancy at the 3.0 A criterion computed over the retained 10-100 ns
window (the reported value) against the same quantity computed over the whole
0-100 ns trajectory, one point per ligand.

Points sit close to the identity line, so discarding the first 10 ns is not
what produces the separation. The discard was fixed before analysis and is
applied to every metric in the study; this panel exists so that the choice can
be checked rather than assumed.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
cut = pd.read_csv(os.path.join(S.DATA, "md_cutoff.csv"))
d = (cut[cut.cutoff == 3.0]
     .groupby(["system", "arm"], as_index=False)[["occ", "occ_nodiscard"]].mean())

fig, ax = plt.subplots(figsize=(3.2, 3.0))
ax.plot([0, 100], [0, 100], color=S.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=2)
for _, r in d.iterrows():
    c = S.colour(r.system)
    ax.scatter(r.occ_nodiscard, r.occ, s=44, color=c, zorder=5,
               edgecolor=S.SURFACE, linewidth=0.8)
    ax.annotate(r.system, (r.occ_nodiscard, r.occ), textcoords="offset points",
                xytext=(6, -8), fontsize=6.8, color=c)

ax.set_xlabel("Occupancy, full 0–100 ns (%)")
ax.set_ylabel("Occupancy, retained 10–100 ns (%)")
ax.set_xlim(0, 104)
ax.set_ylim(0, 104)
ax.set_aspect("equal")
S.arm_legend(ax, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
S.save(fig, "figS2b")

d["delta"] = d.occ - d.occ_nodiscard
print(d[["system", "occ_nodiscard", "occ", "delta"]].round(2).to_string(index=False))
