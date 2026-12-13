#!/usr/bin/env python3
"""Figure 4 - every replicate, nothing hidden.

24 trajectories as small multiples, one row per ligand, one column per
replicate. The discarded first 10 ns is shaded rather than cut, so a reader can
see what was removed and judge it. The two pose-loss events are marked, not
buried: they are the honest counterweight to the headline.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")

S.apply_style()
rep = pd.read_csv(os.path.join(DATA, "md_per_replicate.csv"))
ts = json.load(open(os.path.join(DATA, "md_timeseries.json")))

PRETTY = {"lanabecestat": "Lanabecestat", "atabecestat": "Atabecestat",
          "pre_0080": "pre_0080", "pre_0385": "pre_0385", "pre_0452": "pre_0452",
          "lora_0117": "lora_0117", "lora_0342": "lora_0342",
          "lora_0040": "lora_0040"}
ROWS = [("atabecestat", "reference"), ("lanabecestat", "reference"),
        ("pre_0080", "pretrained"), ("pre_0385", "pretrained"),
        ("pre_0452", "pretrained"),
        ("lora_0117", "lora"), ("lora_0342", "lora"), ("lora_0040", "lora")]

fig, axes = plt.subplots(8, 3, figsize=(7.2, 9.0), sharex=True, sharey=True)
# Fix the layout up front: the arm brackets below read axes positions, which
# would otherwise be the pre-adjustment ones.
fig.subplots_adjust(left=0.155, right=0.945, top=0.945, bottom=0.085,
                    hspace=0.30, wspace=0.12)

for i, (sysname, arm) in enumerate(ROWS):
    for j, r in enumerate((1, 2, 3)):
        ax = axes[i, j]
        key = f"{sysname}|{r}"
        t = np.array(ts[key]["t"])
        d = np.array(ts[key]["d"])
        row = rep[(rep.system == sysname) & (rep.replicate == r)].iloc[0]

        # the discarded equilibration window, shown not cut
        ax.axvspan(0, 10, color="#F1F1F3", zorder=0)
        # the 3.0 A occupancy criterion
        ax.axhline(3.0, color=S.INK_MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)

        ax.plot(t, d, color=S.ARM[arm], lw=0.42, alpha=0.9, zorder=2)

        occ = row["occ_3.00"]
        # Pose loss is a dissociation event, judged on the 3.5 A criterion used
        # everywhere else. Judging it on 3.0 A would mislabel a ligand that sits
        # just outside 3.0 A without ever leaving the site (pre_0385 run 1).
        lost = row["occ_3.50"] < 90
        ax.text(0.975, 0.86, f"{occ:.0f}%", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.2, fontweight="bold",
                color=S.BAD if lost else S.INK)
        if lost:
            ax.text(0.975, 0.045, "pose loss", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6.0, color=S.BAD,
                    style="italic")
        if not row["stationary"]:
            ax.text(0.03, 0.86, "▲ non-stationary", transform=ax.transAxes,
                    ha="left", va="top", fontsize=5.8, color=S.BAD)

        ax.set_ylim(1.5, 13)
        ax.set_xlim(0, 50)
        ax.set_yticks([3, 6, 9, 12])
        ax.set_xticks([0, 10, 25, 50])
        ax.grid(axis="x", visible=False)
        if i == 0:
            ax.set_title(f"Replicate {r}", fontsize=8, pad=5,
                         loc="center", fontweight="normal", color=S.INK_SOFT)
        if j == 0:
            ax.text(-0.26, 0.5, PRETTY[sysname], transform=ax.transAxes,
                    rotation=90, ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color=S.ARM[arm])
        if i == 7:
            ax.set_xlabel("Time (ns)", fontsize=8)

# one shared y-label
fig.text(0.022, 0.5, "Minimum ligand–dyad distance (Å)", rotation=90,
         va="center", ha="center", fontsize=9, color=S.INK)

# arm brackets down the right edge
for arm, (i0, i1) in (("reference", (0, 1)), ("pretrained", (2, 4)),
                      ("lora", (5, 7))):
    y0 = axes[i1, 2].get_position().y0
    y1 = axes[i0, 2].get_position().y1
    fig.add_artist(plt.Line2D([0.975, 0.975], [y0, y1], color=S.ARM[arm],
                              lw=2.6, solid_capstyle="round"))
    fig.text(0.9925, (y0 + y1) / 2, S.LABEL[arm].replace(" DrugGPT", ""),
             rotation=90, va="center", ha="center", fontsize=7.6,
             fontweight="bold", color=S.ARM[arm])

fig.text(0.5, 0.022, "Shaded band = first 10 ns, discarded as pose relaxation.   "
         "Dashed line = 3.0 Å engagement criterion.   "
         "Percentages are occupancy over 10–50 ns.",
         ha="center", fontsize=6.8, color=S.INK_MUTED)

fig.suptitle("All 24 trajectories: LoRA ligands never leave the catalytic dyad",
             y=0.985, fontsize=10.5, fontweight="bold", x=0.015, ha="left")
S.save(fig, "fig4_md_timeseries", OUT)
