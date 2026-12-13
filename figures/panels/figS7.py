#!/usr/bin/env python3
"""Extended Data Fig. 7 - the 8AP redocking gate.

POLICY.md section 4 required the docking protocol to reproduce the 2OHM
co-crystal pose before any generated ligand was docked. Section 3.2 reports the
result in one clause -- 1.149 A, all 20 poses below 2.0 A -- and this panel is
the whole of it, because a redock is a gate and a gate should be auditable.

All 20 returned poses are drawn against their Vina rank. Three things matter
and all three are visible:

  the top-ranked pose is also an accurate pose (rank 1, 1.149 A), so the
  protocol does not merely contain a good pose somewhere in its output;
  every returned pose clears the 2.0 A criterion, worst 1.843 A, so there is
  no decoy basin in the box; and
  score does not track accuracy -- the most accurate pose of the 20 (0.797 A)
  is ranked 17th. That is the honest limit of the gate and the reason
  Section 3.2 claims pose reproduction and not scoring accuracy.

Docking started from an ETKDGv3/MMFF94s conformer, not the crystal conformer.
One 200 Da fragment at 2.70 A resolution says nothing about pose accuracy for
the 400-450 Da ligands this study docks, and nothing at all about the ability
to rank different molecules, which is what Section 3.2 depends on.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import panelstyle as S

S.apply_style()
poses = pd.read_csv(os.path.join(S.DATA, "redock_poses.csv"))
st = json.load(open(os.path.join(S.DATA, "sec32_stats.json")))
CRIT = 2.0

fig, ax = plt.subplots(figsize=(4.6, 3.0))

ax.axhspan(CRIT, 2.6, color=S.BAD, alpha=0.07, lw=0, zorder=1)
ax.axhline(CRIT, color=S.BAD, lw=1.3, ls=(0, (4, 2)), zorder=4)
ax.text(20.4, CRIT, "  2.0 Å criterion", color=S.BAD, fontsize=7.2,
        va="center", ha="left")

ax.vlines(poses.pose_rank, 0, poses.rmsd_to_crystal_A, color=S.GRID,
          lw=1.1, zorder=2)
ax.scatter(poses.pose_rank, poses.rmsd_to_crystal_A, s=36,
           color=S.ARM["clinical"], edgecolor=S.SURFACE, linewidth=0.9,
           zorder=6)

top = poses.iloc[0]
best = poses.loc[poses.rmsd_to_crystal_A.idxmin()]
ax.annotate(f"rank 1: {top.rmsd_to_crystal_A:.3f} Å\n(the pose Vina returns)",
            xy=(top.pose_rank, top.rmsd_to_crystal_A),
            xytext=(3.1, 0.40), fontsize=6.9, color=S.INK, ha="left",
            va="center", linespacing=1.45,
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))
ax.annotate(f"most accurate of the 20:\n{best.rmsd_to_crystal_A:.3f} Å, "
            f"ranked {int(best.pose_rank)}",
            xy=(best.pose_rank, best.rmsd_to_crystal_A),
            xytext=(11.4, 0.30), fontsize=6.9, color=S.INK, ha="left",
            va="center", linespacing=1.45,
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))

ax.set_xlabel("Vina pose rank (1 = best score)")
ax.set_ylabel("Symmetry-corrected heavy-atom\nRMSD to the crystal pose (Å)")
ax.set_xlim(0.3, 20.7)
ax.set_ylim(0, 2.6)
ax.set_xticks([1, 5, 10, 15, 20])
ax.grid(axis="x", visible=False)
ax.set_axisbelow(True)
ax.set_title("8AP redocked into 2OHM chain A — PASS", fontsize=9,
             color=S.OK, pad=6)

fig.subplots_adjust(left=0.165, right=0.98, top=0.88, bottom=0.17)
S.save(fig, "figS7")

print(f"    top {st['redock']['top_pose_rmsd_A']} Å, "
      f"worst {st['redock_worst_rmsd_A']} Å, "
      f"best {st['redock']['best_rmsd_over_all_poses_A']} Å "
      f"at rank {st['redock']['rank_of_best_rmsd_pose']}, "
      f"PASSED = {st['redock']['PASSED']}")
