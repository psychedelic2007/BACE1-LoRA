#!/usr/bin/env python3
"""Extended Data Fig. 2a - the result does not depend on the 3.0 A criterion.

Dyad occupancy recomputed across distance criteria from 3.0 to 6.0 A, one line
per ligand, with arm means in bold. The 3.0 A value reproduces the published
occupancy exactly because it is recomputed here from the same minimum-distance
traces rather than copied.

The ordering of the arm means is unchanged at every criterion. The arms
converge at large cutoffs, which they must - at 6 A almost any ligand still in
the cleft counts as engaged - and that convergence is itself the argument for
reporting a strict criterion and a hydrogen-bond criterion alongside it.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
cut = pd.read_csv(os.path.join(S.DATA, "md_cutoff.csv"))
lig = cut.groupby(["system", "arm", "cutoff"], as_index=False).occ.mean()

fig, ax = plt.subplots(figsize=(3.8, 2.8))
for s in S.LIGANDS:
    d = lig[lig.system == s].sort_values("cutoff")
    ax.plot(d.cutoff, d.occ, color=S.colour(s), lw=1.0, alpha=0.55, zorder=3)
for arm in S.ARM_ORDER:
    d = lig[lig.arm == arm].groupby("cutoff").occ.mean().sort_index()
    ax.plot(d.index, d.to_numpy(), color=S.ARM[arm], lw=2.6, zorder=5,
            label=S.LABEL[arm])

ax.axvline(3.0, color=S.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=2)
ax.annotate("primary criterion", (3.0, 12), textcoords="offset points",
            xytext=(5, 0), fontsize=7, color=S.INK_SOFT, va="center")

ax.set_xlabel("Distance criterion (Å)")
ax.set_ylabel("Dyad occupancy over 10–100 ns (%)")
ax.set_xlim(2.9, 6.1)
ax.set_ylim(0, 103)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
S.save(fig, "figS2a")

for c in (3.0, 3.5, 4.0, 5.0, 6.0):
    m = lig[lig.cutoff == c].groupby("arm").occ.mean()
    print(f"    {c:.1f} A   adapted {m['adapted']:6.1f}   "
          f"unadapted {m['unadapted']:6.1f}   clinical {m['clinical']:6.1f}")
