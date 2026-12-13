#!/usr/bin/env python3
"""Extended Data Fig. 9c - predicted BBB penetration, read against its control.

BACE1 is an intracranial target, so a molecule that engages the dyad and does
not cross the barrier is not a lead. ADMETlab's BBB classifier was therefore
run over the same complete output, and the probability it returns is plotted
for both arms, with 0.5 as the decision boundary.

THE CONTROL IS WHAT MAKES THIS PANEL READABLE, AND IT INVERTS THE OBVIOUS
READING. Taken alone, the pools look poor: three quarters of the adapted output
and six sevenths of the unadapted output fall below 0.5. But the same
classifier puts three of the four clinical comparators below 0.5 as well -
atabecestat 0.036, lanabecestat 0.128, verubecestat 0.147, only elenbecestat
above at 0.643 - and these are compounds that reached late-stage trials on the
strength of central target engagement in humans. A predictor that calls
brain-penetrant drugs non-penetrant is not calibrated for this chemotype, so
its absolute call cannot be used to say a generated molecule fails. What the
axis still supports is a comparison: all three adapted ligands (0.092, 0.187,
0.403) sit inside the clinical range, above two or three of the four
comparators, while the three unadapted ligands (0.0003, 0.001, 0.017) sit below
every one of them.

The pool-level shift is real and runs the right way - the permeant fraction
rises from 14.3% to 25.1% (Mann-Whitney P = 1.4e-75, AUC 0.633), consistent
with median TPSA falling from 102.5 to 91.4 A^2 - but it is reported as a
difference between arms, not as a count of molecules that would reach the brain.

Reads data/admet_pool.csv and data/admet_ligands.csv (prep_admet.py).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import panelstyle as S

S.apply_style()
pool = pd.read_csv(os.path.join(S.DATA, "admet_pool.csv"))
lig = pd.read_csv(os.path.join(S.DATA, "admet_ligands.csv"))

fig, ax = plt.subplots(figsize=(4.3, 2.9))

# An empirical cumulative distribution, not a histogram: more than half of each
# arm falls in the first histogram bin, which flattens everything else. The
# ECDF shows the whole shape and reads the decision boundary directly off the
# curve - the height where it crosses 0.5 is the non-permeant fraction.
ecdf = {}
for arm in ("unadapted", "adapted"):
    v = np.sort(pool.loc[pool.arm == arm, "BBB"].to_numpy(float))
    y = 100 * np.arange(1, len(v) + 1) / len(v)
    ecdf[arm] = (v, y)
    ax.step(v, y, where="post", color=S.ARM[arm], lw=2.0, zorder=4)

ax.set_ylim(0, 118)                      # headroom for the ligand row
YMARK = 108.0

ax.vlines(0.5, 0, 100, color=S.INK, lw=1.0, zorder=6)
for arm in ("adapted", "unadapted"):
    v, y = ecdf[arm]
    cross = 100 * (v <= 0.5).mean()
    ax.plot([0.5], [cross], marker="o", ms=5.0, lw=0, color=S.ARM[arm],
            mec="white", mew=1.0, zorder=8)
    dy = 9 if arm == "unadapted" else -9
    ax.annotate(f"{100 - cross:.1f}% permeant", (0.5, cross),
                textcoords="offset points", xytext=(9, dy), fontsize=7.0,
                color=S.ARM[arm], ha="left", va="center")
ax.annotate("decision boundary", (0.49, 30), fontsize=6.9, color=S.INK_SOFT,
            ha="right", va="center")

# The clinical comparators are the calibration: three of the four are below the
# boundary, so the boundary is not a verdict for molecules of this kind.
clin = lig[lig.arm == "clinical"]
if len(clin):
    ax.axvspan(clin.BBB.min(), clin.BBB.max(), color=S.ARM["clinical"],
               alpha=0.13, lw=0, zorder=1)
    n_below = int((clin.BBB < 0.5).sum())
    ax.annotate(f"{n_below} of {len(clin)} clinical comparators\n"
                "fall below the boundary",
                (clin.BBB.max(), 52), textcoords="offset points",
                xytext=(10, 0), fontsize=6.9, color=S.ARM["clinical"],
                ha="left", va="center", linespacing=1.3)

for _, r in lig.iterrows():
    ax.plot([r.BBB], [YMARK], marker="v", ms=5.2, lw=0, color=S.ARM[r.arm],
            mec="white", mew=0.8, zorder=9)
    ax.vlines(r.BBB, 0, YMARK - 4, color=S.ARM[r.arm], lw=0.7, alpha=0.45,
              zorder=2)
ax.annotate("ten simulated ligands", (0.985, YMARK), fontsize=6.8,
            color=S.INK_SOFT, ha="right", va="center")

ax.set_xlabel("Predicted probability of BBB penetration")
ax.set_ylabel("Cumulative % of arm")
ax.set_xlim(0, 1)
ax.set_yticks([0, 25, 50, 75, 100])
S.arm_legend(ax, loc="lower center", bbox_to_anchor=(0.46, 0.02), ncol=3,
             handlelength=1.3, columnspacing=1.3)
fig.text(0.0, -0.02,
         "Curves are cumulative percentages of each arm, so the two are "
         "comparable despite the unequal pool sizes; the green band spans the "
         "four clinical comparators. \u25be marks a simulated ligand at its "
         "predicted probability.",
         ha="left", va="top", fontsize=6.8, color=S.INK_SOFT, wrap=True)
S.save(fig, "figS9c")

a = pool.loc[pool.arm == "adapted", "BBB"]
b = pool.loc[pool.arm == "unadapted", "BBB"]
u = stats.mannwhitneyu(a, b, alternative="two-sided")
print(f"    adapted   > 0.5 in {100 * (a > 0.5).mean():.1f}%  "
      f"({int((a > 0.5).sum())} of {len(a)})")
print(f"    unadapted > 0.5 in {100 * (b > 0.5).mean():.1f}%  "
      f"({int((b > 0.5).sum())} of {len(b)})")
print(f"    MWU P = {u.pvalue:.3g}   AUC = {u.statistic / (len(a) * len(b)):.3f}")
print(f"    median TPSA  adapted {pool.loc[pool.arm=='adapted','TPSA'].median():.1f}"
      f"   unadapted {pool.loc[pool.arm=='unadapted','TPSA'].median():.1f}")
print("    " + ", ".join(f"{r['name']}={r.BBB:.3f}" for _, r in lig.iterrows()))
c = lig[lig.arm == "clinical"]
if len(c):
    print(f"    clinical span {c.BBB.min():.3f}-{c.BBB.max():.3f}; "
          f"{int((c.BBB < 0.5).sum())} of {len(c)} below 0.5")
    for arm in ("adapted", "unadapted"):
        g = lig[lig.arm == arm]
        print(f"    {arm:10s} {int((g.BBB >= c.BBB.min()).sum())} of {len(g)} "
              f"at or above the lowest comparator")
