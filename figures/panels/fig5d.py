#!/usr/bin/env python3
"""Fig. 5d - what the interaction energies are made of.

fig5a reports the MM-GBSA and MM-PBSA end-point numbers. This panel opens them
up, because the totals are small differences between two large opposing terms
and that fact changes how much weight the totals can carry.

Per ligand: the gas-phase interaction (van der Waals + electrostatics, strongly
favourable) and the solvation penalty (polar + non-polar, strongly opposing)
are drawn as bars on a common axis, with the net as a diamond. Across the 24
replicates the gas term averages about -91 kcal/mol and solvation about +61
(GB), so a net near -30 is roughly a 20% residual of terms three times its
size. Drawn this way the reader sees why these are reported as interaction
energies and not as binding free energies: no entropy term is included, and the
residual is small enough that the cancellation, not the net, sets the error.

The net is repeated at its own scale on the right, where the three replicates
are shown individually, because at the scale needed for the component bars the
between-ligand differences in the net are invisible.

Top row MM-GBSA, bottom row MM-PBSA. Tick labels are coloured by arm; the bars
are not, because the terms are the categories here and the arm palette is
reserved for arms.

Reads data/energy_terms.csv, frozen by prep_energy.py, whose every TOTAL is
checked against data/energy_per_replicate.csv.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import panelstyle as S

S.apply_style()

df = pd.read_csv(os.path.join(S.DATA, "energy_terms.csv"))
ORDER = S.LIGANDS                     # manuscript table order
GAS, SOLV = "#33475B", "#B4BECB"      # two neutral tones; arm hues are reserved

fig, axes = plt.subplots(
    2, 2, figsize=(7.2, 5.4),
    gridspec_kw=dict(width_ratios=[2.45, 1.0], wspace=0.26, hspace=0.52))

for (method, title), (axL, axR) in zip(
        (("gb", "MM-GBSA"), ("pb", "MM-PBSA")), axes):
    m = df[df.method == method]
    per_lig = m.groupby("system")[["gas", "solv", "total"]].mean()
    x = np.arange(len(ORDER))
    w = 0.38

    gas = per_lig.loc[ORDER, "gas"].to_numpy()
    solv = per_lig.loc[ORDER, "solv"].to_numpy()
    net = per_lig.loc[ORDER, "total"].to_numpy()

    axL.bar(x - w / 2, gas, w, color=GAS, zorder=3)
    axL.bar(x + w / 2, solv, w, color=SOLV, zorder=3)
    axL.plot(x, net, marker="D", ms=6, lw=0, color="black",
             markeredgecolor="white", markeredgewidth=1.0, zorder=6)
    axL.axhline(0, color=S.INK, lw=1.0, zorder=4)

    axL.set_xticks(x, [S.NICE[s] for s in ORDER], rotation=38,
                   ha="right", fontsize=7.2)
    for tick, s in zip(axL.get_xticklabels(), ORDER):
        tick.set_color(S.ARM[S.arm_of(s)])
    axL.set_ylabel("Energy (kcal mol⁻¹)")
    axL.set_title(f"{title}: components", fontsize=8.5)
    axL.margins(y=0.14)

    # ---- the net, at a scale where it can be read ------------------------
    for i, s in enumerate(ORDER):
        reps = m.loc[m.system == s, "total"].to_numpy()
        axR.bar([i], [reps.mean()], 0.62, color=S.ARM[S.arm_of(s)],
                alpha=0.80, zorder=3)
        axR.plot(np.full(len(reps), i), reps, marker="o", ms=3.4, lw=0,
                 color=S.INK, alpha=0.85, zorder=6)

    axR.axhline(0, color=S.INK, lw=1.0, zorder=4)
    axR.set_xticks(np.arange(len(ORDER)),
                   [S.NICE[s] for s in ORDER], rotation=90, ha="center",
                   fontsize=6.5)
    for tick, s in zip(axR.get_xticklabels(), ORDER):
        tick.set_color(S.ARM[S.arm_of(s)])
    axR.set_ylabel("Net (kcal mol⁻¹)")
    axR.set_title(f"{title}: net, own scale", fontsize=8.5)
    axR.margins(y=0.16)

    g, sv, nt = m.gas.mean(), m.solv.mean(), m.total.mean()
    axL.text(0.99, 0.97,
             f"24 replicates:  gas {g:+.1f}  /  solvation {sv:+.1f}  /  "
             f"net {nt:+.1f} kcal mol⁻¹".replace("-", "−"),
             transform=axL.transAxes, fontsize=6.4, color=S.INK_SOFT,
             ha="right", va="top")

axes[0][0].legend(
    handles=[Patch(facecolor=GAS, label="Gas-phase interaction (vdW + elec.)"),
             Patch(facecolor=SOLV, label="Solvation (polar + non-polar)"),
             Line2D([], [], marker="D", ms=6, lw=0, color="black",
                    markeredgecolor="white", label="Net")],
    loc="lower right", fontsize=6.9, handlelength=1.5, ncol=1)

fig.text(0.0, -0.02,
         "Interaction energies, not binding free energies: no configurational "
         "entropy term is included. Points on the right are the three "
         "replicates.\nTick labels are coloured by arm (blue unadapted, orange "
         "adapted, green clinical).",
         ha="left", va="top", fontsize=6.9, color=S.INK_SOFT, linespacing=1.5)

S.save(fig, "fig5d")

for method in ("gb", "pb"):
    m = df[df.method == method]
    print(f"    {method.upper()}  gas {m.gas.mean():+8.2f}  "
          f"solv {m.solv.mean():+8.2f}  net {m.total.mean():+8.2f}")
