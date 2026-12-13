#!/usr/bin/env python3
"""Extended Data Fig. 4 - the two solvation models agree on the ranking.

MM-PBSA against MM-GBSA interaction energy for the ten simulated ligands.
The rank correlation is rho = +0.952 and MM-PBSA is uniformly weaker by
9.52 kcal mol-1, so the ordering reported in Fig. 5a is not an artefact of the
generalised Born approximation.

A uniform offset with a preserved ranking is what agreement between these two
models looks like; it is not evidence that either absolute value is a binding
free energy, and neither is used as one.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import panelstyle as S

S.apply_style()
lg = pd.read_csv(os.path.join(S.DATA, "energy_per_ligand.csv"))

rho, _ = stats.spearmanr(lg.gb, lg.pb)
offset = float((lg.gb - lg.pb).mean())

fig, ax = plt.subplots(figsize=(3.3, 3.0))
lo, hi = -46, -10
ax.plot([lo, hi], [lo, hi], color=S.INK_MUTED, lw=0.9, ls=(0, (3, 2)),
        zorder=2)
ax.plot([lo, hi], [lo - offset, hi - offset], color=S.INK_MUTED, lw=0.9,
        zorder=2, alpha=0.5)
for _, r in lg.iterrows():
    c = S.colour(r.system)
    ax.scatter(r.gb, r.pb, s=44, color=c, zorder=5, edgecolor=S.SURFACE,
               linewidth=0.8)
    ax.annotate(r.system, (r.gb, r.pb), textcoords="offset points",
                xytext=(6, -8), fontsize=6.8, color=c)

ax.text(0.035, 0.965,
        f"ρ = +{rho:.3f}\nMM-PBSA weaker by {offset:.2f} kcal mol⁻¹",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.4,
        color=S.INK, linespacing=1.45)
ax.set_xlabel("ΔE MM-GBSA (kcal mol⁻¹)")
ax.set_ylabel("ΔE MM-PBSA (kcal mol⁻¹)")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
S.save(fig, "figS4")

print(f"    rho = {rho:.3f}   mean offset = {offset:.2f} kcal/mol")
