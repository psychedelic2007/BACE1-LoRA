#!/usr/bin/env python3
"""Extended Data Fig. 9a - synthetic accessibility of the whole generated output.

The classical fragment-contribution score (ADMETlab 3.0 `Synth`, the
Ertl-Schuffenhauer SAscore) for every unique valid molecule either model
produced: 3,471 unadapted and 2,973 adapted. The conventional cut is 6, above
which a molecule is usually called hard to make. Every unadapted molecule and
all but three adapted molecules fall below it, so on this measure the output is
not exotic - the distributions sit where a screening library sits, near 4.

Adaptation moved the score up slightly (medians 4.04 to 4.14, Mann-Whitney
P = 5.5e-11, AUC 0.547). That is the expected cost of the chemistry it moved
towards: spiro centres and saturated rings are what the fragment score charges
for. The shift is small, and the whole adapted distribution is still inside the
accessible range.

All ten simulated ligands are marked, and the four clinical comparators give
the scale its meaning: they span 3.25 to 4.53, and four of the six generated
ligands fall inside or below that band. The two that do not, lora_0040 at 4.91
and lora_0117 at 5.98, are still below the cut. On this score the generated
molecules are no harder to make than inhibitors that were manufactured and
dosed in humans.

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

CUT = 6.0
BINS = np.arange(1.4, 7.21, 0.15)

fig, ax = plt.subplots(figsize=(4.3, 2.9))

for arm in ("unadapted", "adapted"):
    v = pool.loc[pool.arm == arm, "Synth"].to_numpy(float)
    ax.hist(v, bins=BINS, density=True, histtype="stepfilled",
            color=S.ARM[arm], alpha=0.22, lw=0, zorder=3)
    ax.hist(v, bins=BINS, density=True, histtype="step",
            color=S.ARM[arm], lw=1.6, zorder=4)
    ax.vlines(np.median(v), 0, 1.22, color=S.ARM[arm], lw=1.4,
              ls=(0, (4, 2)), zorder=5)

ax.set_ylim(0, 1.70)                 # headroom reserved for the ligand row
YMARK, YLABEL = 1.28, 1.42

ax.vlines(CUT, 0, 1.22, color=S.INK, lw=1.0, zorder=6)
ax.annotate("conventional\neasy / hard cut", (CUT + 0.08, 0.62), fontsize=6.8,
            color=S.INK_SOFT, ha="left", va="center", linespacing=1.3)

# The clinical comparators set the band a generated molecule has to fall in.
clin = lig[lig.arm == "clinical"]
if len(clin):
    ax.axvspan(clin.Synth.min(), clin.Synth.max(), color=S.ARM["clinical"],
               alpha=0.13, lw=0, zorder=1)

# The simulated ligands, as a marker row above the data with drop lines.
for _, r in lig.iterrows():
    ax.plot([r.Synth], [YMARK], marker="v", ms=5.2, lw=0,
            color=S.ARM[r.arm], mec="white", mew=0.8, zorder=8)
    ax.vlines(r.Synth, 0, YMARK - 0.05, color=S.ARM[r.arm], lw=0.7, alpha=0.5,
              zorder=2)
for name in ("pre_0080", "lora_0117"):
    r = lig[lig.name == name].iloc[0]
    ax.annotate(f"{name}  {r.Synth:.2f}", (r.Synth, YLABEL), fontsize=6.4,
                color=S.ARM[r.arm], ha="center", va="center")
ax.annotate("simulated ligands", (1.5, YLABEL), fontsize=6.6,
            color=S.INK_SOFT, ha="left", va="center")

med = {a: pool.loc[pool.arm == a, "Synth"].median() for a in ("adapted", "unadapted")}
below = {a: 100 * (pool.loc[pool.arm == a, "Synth"] < CUT).mean()
         for a in ("adapted", "unadapted")}
ax.text(0.015, 0.99,
        f"median {med['adapted']:.2f} adapted, {med['unadapted']:.2f} unadapted\n"
        f"{below['adapted']:.1f}% and {below['unadapted']:.1f}% below the cut",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
        color=S.INK_SOFT, linespacing=1.35)

ax.set_xlabel("Synthetic accessibility score (SAscore)")
ax.set_ylabel("Density")
ax.set_xlim(1.4, 7.2)
S.arm_legend(ax, loc="upper right", bbox_to_anchor=(1.0, 0.74), ncol=1,
             handlelength=1.4)
fig.text(0.0, -0.02,
         "Every unique valid molecule from both models. Dashed rules are arm "
         "medians; the green band spans the four clinical comparators; "
         "▾ marks a simulated ligand, with a drop line to the axis.",
         ha="left", va="top", fontsize=6.8, color=S.INK_SOFT, wrap=True)
S.save(fig, "figS9a")

a = pool.loc[pool.arm == "adapted", "Synth"]
b = pool.loc[pool.arm == "unadapted", "Synth"]
u = stats.mannwhitneyu(a, b, alternative="two-sided")
print(f"    adapted  n={len(a)} median {a.median():.3f} max {a.max():.3f} "
      f"below6 {100 * (a < 6).mean():.2f}%")
print(f"    unadapt  n={len(b)} median {b.median():.3f} max {b.max():.3f} "
      f"below6 {100 * (b < 6).mean():.2f}%")
print(f"    MWU P = {u.pvalue:.3g}   AUC = {u.statistic / (len(a) * len(b)):.3f}")
c = lig[lig.arm == "clinical"]
if len(c):
    print(f"    clinical SAscore {c.Synth.min():.2f}-{c.Synth.max():.2f}; "
          f"{int((lig[lig.arm != 'clinical'].Synth <= c.Synth.max()).sum())} of "
          f"{int((lig.arm != 'clinical').sum())} generated ligands at or below "
          f"the clinical maximum")
