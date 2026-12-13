#!/usr/bin/env python3
"""Extended Data Fig. 3a - the receptor is the same in every system.

Backbone RMSD against time for all 30 trajectories, coloured by arm, with the
first 10 ns shaded. Every trace sits between 1.20 and 1.74 A and the arm means
are 1.38, 1.38 and 1.44 A (P = 1.000, Cliff's delta = -0.111).

This is the control that makes the ligand result interpretable. If the adapted
ligands had simply been sitting in a more rigid protein, the dyad occupancy
difference would be a property of the receptor; the protein behaves
identically across all ten systems, so it is not.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
ts = json.load(open(os.path.join(S.DATA, "ts_bbrmsd.json")))
prot = pd.read_csv(os.path.join(S.DATA, "protein_per_replicate.csv"))

fig, ax = plt.subplots(figsize=(4.3, 2.8))
ax.axvspan(0, 10, color=S.GRID, alpha=0.75, lw=0, zorder=1)
for s in S.LIGANDS:
    for r in (1, 2, 3):
        d = ts[f"{s}|{r}"]
        ax.plot(d["t"], d["y"], color=S.colour(s), lw=0.5, alpha=0.6, zorder=3)

for arm in S.ARM_ORDER:
    m = prot[prot.arm == arm].backbone_rmsd_A_mean.mean()
    ax.axhline(m, color=S.ARM[arm], lw=1.6, ls=(0, (4, 2)), zorder=5)

ax.set_xlabel("Time (ns)")
ax.set_ylabel("Backbone RMSD (Å)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 2.6)
ax.text(0.985, 0.045,
        "arm means  1.38 / 1.38 / 1.44 Å   P = 1.000",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
        color=S.INK_SOFT)
S.arm_legend(ax, loc="upper left", bbox_to_anchor=(0.01, 1.02), ncol=3,
             columnspacing=1.2)
S.save(fig, "figS3a")

print(prot.groupby("arm").backbone_rmsd_A_mean.agg(["mean", "min", "max"]).round(3))
