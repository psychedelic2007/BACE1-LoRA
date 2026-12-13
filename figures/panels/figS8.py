#!/usr/bin/env python3
"""Extended Data Fig. 8 - dyad engagement, and why its median is uninformative.

Table 4 reports the fraction of stereoisomers engaging both catalytic
aspartates as 1.00 against 1.00, P = 0.837. That is a true statement about the
parent MEDIAN and a misleading one about the cohorts, for the same reason the
3.5 A cutoff was rejected for the MD occupancy: the statistic saturates.

(left)  The comparison swept across contact cutoffs from 3.0 to 6.0 A, at
        candidate level. The arms track each other at every cutoff, so the
        null does not depend on the 4.0 A convention. This is the part of the
        claim that holds.

(right) The same data at parent level, split three ways. More than half of
        parents in both arms have every enumerated stereoisomer engaging both
        aspartates, which is why the median is 1.00 in both arms and why it
        cannot separate them. Underneath it, 29.0% of unadapted parents have
        NO isomer that engages both, against 19.0% of adapted parents -- a
        10-point difference that the median discards.

This is reported as a descriptive gap, not a win for the adapted arm. It is
one endpoint among several in a cohort that was not pre-registered for it,
amendment A2 withdrew the primary docking endpoint, and a contact distance in
a static docked pose is not evidence of binding.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()
sweep = pd.read_csv(os.path.join(S.DATA, "dyad_cutoff.csv"))
par = pd.read_csv(os.path.join(S.DATA, "dock_parents.csv"))
st = json.load(open(os.path.join(S.DATA, "sec32_stats.json")))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                               gridspec_kw=dict(width_ratios=[1.3, 1.0]))

# ---- left: the cutoff sweep
for src, arm in (("pretrained", "unadapted"), ("lora", "adapted")):
    d = sweep[sweep.arm == src].sort_values("cutoff_A")
    axL.plot(d.cutoff_A, 100 * d.frac_both, color=S.ARM[arm], lw=2.0, zorder=4)
axL.axvline(4.0, color=S.INK_MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
axL.text(4.08, 14, "4.0 Å, the reported\nconvention", fontsize=6.8,
         color=S.INK_SOFT, va="bottom", ha="left", linespacing=1.4)
axL.set_xlabel("Contact cutoff (Å)")
axL.set_ylabel("Stereoisomers engaging\nboth aspartates (%)")
axL.set_xlim(3.0, 6.0)
axL.set_ylim(0, 102)
axL.set_axisbelow(True)
axL.legend(handles=[Line2D([], [], color=S.ARM[a], lw=2.0, label=S.LABEL[a])
                    for a in ("unadapted", "adapted")],
           loc="upper left", handlelength=1.5)
axL.set_title("The null holds at every cutoff", fontsize=8.5, pad=6)

# ---- right: what the parent median hides
CATS = [("all", "Every isomer\nengages", 0.85),
        ("some", "Some isomers\nengage", 0.5),
        ("none", "No isomer\nengages", 0.18)]
bottoms = {}
for i, (src, arm) in enumerate((("pretrained", "unadapted"), ("lora", "adapted"))):
    d = par.loc[par.arm == src, "dyad_both_frac"]
    vals = {"all": 100 * (d == 1).mean(),
            "some": 100 * ((d > 0) & (d < 1)).mean(),
            "none": 100 * (d == 0).mean()}
    base = 0.0
    for key, _, alpha in CATS:
        axR.bar(i, vals[key], 0.56, bottom=base, color=S.ARM[arm],
                alpha=alpha, zorder=3,
                edgecolor=S.SURFACE, linewidth=0.8)
        if vals[key] > 6:
            axR.text(i, base + vals[key] / 2, f"{vals[key]:.1f}%", ha="center",
                     va="center", fontsize=7.4, color=S.SURFACE
                     if alpha > 0.6 else S.INK, fontweight="bold")
        base += vals[key]
    bottoms[src] = vals

axR.set_xticks([0, 1], ["Unadapted", "Adapted"])
axR.set_ylabel("Docked parents (%)")
axR.set_ylim(0, 100)
axR.grid(axis="x", visible=False)
axR.set_axisbelow(True)
axR.set_title("What the median 1.00 hides", fontsize=8.5, pad=6)
axR.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=S.INK_SOFT,
                                  alpha=a, label=lab.replace("\n", " "))
                    for _, lab, a in CATS],
           loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.1,
           handleheight=0.9, labelspacing=0.5, fontsize=7)
axR.text(0.5, -0.30,
         f"Parent median is 1.00 in both arms (Table 4). "
         f"The {bottoms['pretrained']['none']:.1f}% against "
         f"{bottoms['lora']['none']:.1f}%\nnon-engaging parents is descriptive "
         f"and is not a pre-registered endpoint.",
         transform=axR.transAxes, ha="center", va="top", fontsize=6.5,
         color=S.INK_SOFT, linespacing=1.5)

fig.subplots_adjust(left=0.095, right=0.80, top=0.87, bottom=0.27, wspace=0.42)
S.save(fig, "figS8")

for arm in ("pretrained", "lora"):
    s = st["dyad"][arm]
    print(f"    {arm:10s} median {s['median']:.2f}  mean {s['mean']:.3f}"
          f"  all {100*s['pct_all_isomers']:.1f}%  none {100*s['pct_no_isomer']:.1f}%")
