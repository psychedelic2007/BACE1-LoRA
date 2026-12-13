#!/usr/bin/env python3
"""Fig. 5a - interaction energies, which are directionally right and do not separate the arms.

MM-GBSA and MM-PBSA interaction energies by ligand, with all three replicates
drawn. Arm means are -34.50, -25.22 and -28.71 kcal mol-1 by MM-GBSA
(Cliff's delta = -0.778, P = 0.200) and -23.17, -16.99 and -18.66 by MM-PBSA.

The panel is drawn to show the overlap rather than hide it. pre_0385, an
unadapted ligand, outscores the adapted lora_0040, so the failure to separate
is a genuine overlap and not the n = 3 permutation floor. The replicate spread
for pre_0385 (-24.96, -43.95, -28.43) is the widest in the set and bounds the
precision this protocol attains.

These are interaction energies, not binding free energies: no entropy term, a
single-trajectory protocol, and ligands carrying formal charges of +1 or +2
against a buried titratable dyad. The axis label says so.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
pr = pd.read_csv(os.path.join(S.DATA, "energy_per_replicate.csv"))
lg = pd.read_csv(os.path.join(S.DATA, "energy_per_ligand.csv")).set_index("system")

order = sorted(S.LIGANDS, key=lambda s: lg.loc[s, "gb"])
x = np.arange(len(order))

fig, ax = plt.subplots(figsize=(4.6, 2.9))
w = 0.34
for k, (col, lab, hatch) in enumerate([("gb", "MM-GBSA", None),
                                       ("pb", "MM-PBSA", "////")]):
    pos = x + (k - 0.5) * w
    vals = [lg.loc[s, col] for s in order]
    ax.bar(pos, vals, w, color=[S.colour(s) for s in order],
           alpha=1.0 if k == 0 else 0.42, hatch=hatch,
           edgecolor=S.SURFACE, linewidth=0.5, zorder=3)
    for p, s in zip(pos, order):
        v = pr[pr.system == s][col].to_numpy(float)
        off = np.linspace(-0.07, 0.07, len(v))
        ax.scatter(p + off, v, s=11, facecolor=S.SURFACE, edgecolor=S.INK,
                   linewidth=0.8, zorder=6)

ax.axhline(0, color=S.INK_MUTED, lw=0.8)
ax.set_xticks(x, order, rotation=38, ha="right")
for t, s in zip(ax.get_xticklabels(), order):
    t.set_color(S.colour(s))
ax.set_ylabel("ΔE (kcal mol⁻¹)\ninteraction energy, not ΔG")
ax.set_ylim(-48, 2)
ax.grid(axis="x", visible=False)
ax.set_axisbelow(True)

from matplotlib.patches import Patch
ax.legend([Patch(facecolor=S.INK_MUTED),
           Patch(facecolor=S.INK_MUTED, alpha=0.42, hatch="////")],
          ["MM-GBSA", "MM-PBSA"], loc="lower left",
          bbox_to_anchor=(0.0, 0.0), ncol=2, handlelength=1.5)
S.save(fig, "fig5a")
