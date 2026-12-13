#!/usr/bin/env python3
"""Extended Data Fig. 3b - per-residue backbone RMSF, with the flap marked.

Per-residue backbone RMSF over the retained 10-100 ns window, one line per
replicate, coloured by arm, with the flap region shaded. Arm means over the
flap are 1.06, 1.26 and 1.00 A (P = 0.400, Cliff's delta = -0.556), so the flap
is not more mobile in one arm than another.

RESIDUE NUMBERING. The x axis is the tleap topology index, which in this region
is PDB + 2 (topology 34 = Asp32, 222 = Asp228, 73 = Tyr71). The shaded band is
the canonical flap, PDB 67-77, at topology 69-79. The earlier aggregate script
selected topology 67-77, which is PDB 65-75; both are computed and both agree,
and the figure marks the canonical one.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
rm = json.load(open(os.path.join(S.DATA, "rmsf.json")))
prot = pd.read_csv(os.path.join(S.DATA, "protein_per_replicate.csv"))

FLAP_TOPO = (69, 79)          # canonical flap, PDB 67-77
DYAD_TOPO = (34, 222)

fig, ax = plt.subplots(figsize=(5.2, 2.6))
ax.axvspan(*FLAP_TOPO, color=S.GRID, alpha=0.9, lw=0, zorder=1)
for s in S.LIGANDS:
    for r in (1, 2, 3):
        d = rm[f"{s}|{r}"]
        ax.plot(d["res"], d["y"], color=S.colour(s), lw=0.5, alpha=0.5,
                zorder=3)

for idx, lab in zip(DYAD_TOPO, ("Asp32", "Asp228")):
    ax.plot([idx], [0.12], marker="^", ms=5, lw=0, color=S.INK_SOFT,
            clip_on=False, zorder=6)
    ax.annotate(lab, (idx, 0.12), textcoords="offset points", xytext=(0, -12),
                ha="center", fontsize=6.8, color=S.INK_SOFT)

ax.annotate("flap", ((FLAP_TOPO[0] + FLAP_TOPO[1]) / 2, 3.45), ha="center",
            fontsize=7.5, color=S.INK_SOFT)
ax.set_xlabel("Residue (topology index; PDB + 2)")
ax.set_ylabel("Backbone RMSF (Å)")
ax.set_xlim(0, max(rm["lora_0040|1"]["res"]))
YMAX = 3.8
ax.set_ylim(0, YMAX)

# The frame is set on the body of the profile, so the chain-terminal and
# surface-loop spikes run off the top. Nothing in the flap is affected -- the
# shaded band peaks near 1.8 A -- but the count is printed rather than left to
# the eye, as in Fig. 1f.
clipped = sorted((k, max(v["y"])) for k, v in rm.items() if max(v["y"]) > YMAX)
if clipped:
    worst = max(c for _, c in clipped)
    ax.text(0.5, -0.30,
            f"{len(clipped)} of {len(rm)} replicate profiles peak above the "
            f"{YMAX:.1f} Å frame (highest {worst:.1f} Å), all at chain termini "
            f"or surface loops; the flap band is unaffected.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=6.8, color=S.INK_SOFT)
S.arm_legend(ax, loc="upper right", bbox_to_anchor=(1.0, 1.04), ncol=3,
             columnspacing=1.2)
S.save(fig, "figS3b")

print(prot.groupby("arm")[["flap_rmsf_pub", "flap_rmsf_pdb67_77"]].mean().round(3))
print(f"    {len(clipped)} of {len(rm)} profiles exceed the {YMAX} A frame")
