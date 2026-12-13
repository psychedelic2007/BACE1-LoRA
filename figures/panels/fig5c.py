#!/usr/bin/env python3
"""Fig. 5c - why proximity to the dyad is not engagement of it.

Electrostatic and polar solvation components at Asp228 for the two molecules
that make the point: pre_0080, which holds 83.6% distance-based dyad occupancy
and forms no dyad hydrogen bond at all, and lora_0040, which holds both.

Both molecules are genuinely close to the charged carboxylate - pre_0080's
electrostatic term is -38.47 kcal mol-1, which cannot happen at a distance.
The difference is what the approach costs. pre_0080 pays +40.49 in polar
desolvation and nets +1.03, marginally unfavourable; lora_0040 pays +57.03
against -65.82 and nets -8.65. Approaching a buried charged dyad incurs a
desolvation penalty that is only repaid by forming an actual hydrogen bond.

That is the argument for reporting hydrogen-bond occupancy and not distance
occupancy alone, and it is drawn as a waterfall so the cancellation is visible
rather than asserted.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
cm = pd.read_csv(os.path.join(S.DATA, "energy_components.csv"))
asp = cm[cm.residue == "Asp228"].set_index("system")

PAIR = ["pre_0080", "lora_0040"]
SUB = [("eel", "Electrostatic"), ("polar", "Polar solvation"),
       ("total", "Net")]

fig, ax = plt.subplots(figsize=(3.8, 2.9))
w = 0.26
x = np.arange(len(SUB))

for k, s in enumerate(PAIR):
    pos = x + (k - 0.5) * w * 1.15
    vals = [asp.loc[s, c] for c, _ in SUB]
    c = S.colour(s)
    for p, v, al in zip(pos, vals, (0.5, 0.5, 1.0)):
        ax.bar(p, v, w, color=c, alpha=al, zorder=3,
               edgecolor=S.SURFACE, linewidth=0.6)
    for p, v in zip(pos, vals):
        ax.annotate(f"{v:+.2f}", (p, v), textcoords="offset points",
                    xytext=(0, 4 if v > 0 else -11), ha="center",
                    fontsize=7.2, color=S.INK)
    ax.annotate(s, (pos[0], asp.loc[s, "eel"]), textcoords="offset points",
                xytext=(0, -13), ha="center", fontsize=7.4,
                color=c, fontweight="bold")

ax.axhline(0, color=S.INK, lw=0.9, zorder=4)
ax.set_xticks(x, [lab for _, lab in SUB])
ax.set_ylabel("ΔE at Asp228 (kcal mol⁻¹)")
ax.set_ylim(-78, 70)
ax.grid(axis="x", visible=False)
ax.set_axisbelow(True)
ax.text(0.015, 0.985,
        "pre_0080: 83.6% dyad proximity, zero dyad H-bonds\n"
        "lora_0040: 99.9% proximity, 0.832 H-bond occupancy",
        transform=ax.transAxes, va="top", ha="left", fontsize=7,
        color=S.INK_SOFT, linespacing=1.45)
S.save(fig, "fig5c")

print(asp.loc[PAIR, ["vdw", "eel", "polar", "nonpolar", "total"]].round(2))
