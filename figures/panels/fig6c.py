#!/usr/bin/env python3
"""Fig. 6c - the interaction residues, docked against simulated.

A docked pose names a set of contact residues, and that set is what a docking
figure usually reports. It is a single static structure from a scoring
function, so on its own it says nothing about whether those contacts survive.
This panel puts both on one grid.

The shading is the MD contact persistence: the fraction of retained frames
(10-100 ns, pooled over three replicates) in which the residue is within 4.0 A
of the ligand, from analysis_tier1_100ns/tier1_all_replicates.json. The ring
marks a residue the DOCKED pose contacts at the same 4.0 A cutoff.

A ring on a pale cell is a docked contact that does not hold. A dark cell with
no ring is an interaction the simulation finds and docking missed. The footer
counts both, because that count is the honest summary of how much the docked
contact map is worth here.

Rows are the union of docked contact residues, ordered by how many of the ten
ligands contact them. Reads data/pose_contacts.csv and the tier-1 JSON.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()

ROOT = os.path.abspath(os.path.join(S.HERE, "..", ".."))
WORK = _os.environ.get("BACE1_ROOT") or ROOT
TIER1 = os.path.join(WORK, "bace1_md", "analysis_tier1_100ns",
                     "tier1_all_replicates.json")
CUTOFF_A = 4.0
ORDER = S.LIGANDS

dock = pd.read_csv(os.path.join(S.DATA, "pose_contacts.csv"))
dock = dock[dock.kind == "pose"]

# ---- MD persistence per ligand per residue label, mean over replicates ----
recs = json.load(open(TIER1))
md = {}
for r in recs:
    for v in r["contacts"]["residues"].values():
        md.setdefault((r["system"], v["label"]), []).append(v["persistence"])
md_mean = {k: float(np.mean(v)) for k, v in md.items()}

rows = (dock.groupby("label").ligand.nunique()
        .sort_values(ascending=False).index.tolist())
# stable secondary order: by mean MD persistence across the ten ligands
rows.sort(key=lambda lab: (-dock[dock.label == lab].ligand.nunique(),
                           -np.mean([md_mean.get((s, lab), 0.0)
                                     for s in ORDER])))

M = np.array([[md_mean.get((s, lab), 0.0) for s in ORDER] for lab in rows])
D = np.array([[((dock.ligand == s) & (dock.label == lab)).any()
               for s in ORDER] for lab in rows])

fig, ax = plt.subplots(figsize=(5.6, 6.4))
im = ax.imshow(M, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto",
               interpolation="nearest")

yy, xx = np.nonzero(D)
ax.plot(xx, yy, marker="o", ms=5.0, lw=0, markerfacecolor="none",
        markeredgecolor="#C1121F", markeredgewidth=1.5, zorder=5)

ax.set_xticks(np.arange(len(ORDER)), [S.NICE[s] for s in ORDER],
              rotation=42, ha="right", fontsize=7.4)
for tick, s in zip(ax.get_xticklabels(), ORDER):
    tick.set_color(S.ARM[S.arm_of(s)])
ax.set_yticks(np.arange(len(rows)), rows, fontsize=7.4)
for tick, lab in zip(ax.get_yticklabels(), rows):
    if lab in ("Asp32", "Asp228"):
        tick.set_color("#C1121F")
        tick.set_fontweight("bold")
ax.set_xticks(np.arange(-0.5, len(ORDER)), minor=True)
ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
ax.grid(which="minor", color="white", lw=1.0)
ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)

cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.03)
cb.set_label(f"MD contact persistence, 10–100 ns (≤ {CUTOFF_A:.1f} Å)",
             fontsize=7.4)
cb.ax.tick_params(labelsize=7)

ax.legend(handles=[Line2D([], [], marker="o", ms=5.0, lw=0,
                          markerfacecolor="none", markeredgecolor="#C1121F",
                          markeredgewidth=1.5,
                          label=f"docked pose contact (≤ {CUTOFF_A:.1f} Å)")],
          loc="upper left", bbox_to_anchor=(0.0, 1.075), fontsize=7.2)

# ---- what the comparison actually says -----------------------------------
persist = M[D]
missed = M[~D]
kept = int((persist >= 0.5).sum())
lost = int((persist < 0.5).sum())
found = int((missed >= 0.5).sum())
fig.text(0.0, -0.005,
         f"Of {D.sum()} docked contacts, {kept} persist in at least half the "
         f"retained frames and {lost} do not.\n"
         f"A further {found} residue–ligand pairs reach that persistence in MD "
         f"without being contacted in the docked pose.",
         ha="left", va="top", fontsize=7.0, color=S.INK_SOFT, linespacing=1.5)

S.save(fig, "fig6c")
print(f"    {len(rows)} residues x {len(ORDER)} ligands; docked contacts "
      f"{D.sum()}, persisting {kept}, lost {lost}, MD-only {found}")
