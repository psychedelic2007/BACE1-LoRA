#!/usr/bin/env python3
"""Fig. 1e - the distributions behind Table 2, not just their means.

Table 2 reports eight continuous properties as arm means. A mean can move
because the whole distribution moves or because a tail grows, and those are
different claims about what adaptation did. This panel shows the full
distribution of every one of them on raw pre-screen output, with the ChEMBL
corpus drawn as the third distribution rather than as a single tick, so the
reader can see that the adapted arm's distribution is displaced bodily toward
the corpus rather than acquiring a corpus-like tail.

Seeds are pooled here for display only. Every test quoted in Section 3.1 was
run within seed and is in Supplementary Table 1; nothing inferential is read
off this panel.

Triangles above each axis mark the three means, in the same colours.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()
desc = pd.read_csv(os.path.join(S.DATA, "sec31_descriptors.csv"))

# (column, label, integer-valued)
PROPS = [("spiro", "Spiro atoms", True),
         ("n_unassigned", "Unassigned centres", True),
         ("rings", "Rings", True),
         ("arom_rings", "Aromatic rings", True),
         ("heavy_atoms", "Heavy atoms", True),
         ("tpsa", "TPSA (Å²)", False),
         ("fsp3", "Fraction sp³ C", False),
         ("logp", "cLogP", False)]
GROUPS = [("unadapted", "unadapted"), ("adapted", "adapted"), ("corpus", "corpus")]

fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
for ax, (col, lab, is_int) in zip(axes.ravel(), PROPS):
    v_all = desc[col].to_numpy(float)
    lo, hi = np.percentile(v_all, [0.3, 99.0])
    if is_int:
        lo, hi = np.floor(lo), np.ceil(hi)
        if hi - lo > 40:                       # heavy atoms: bin in fives
            step = 5.0
        else:
            step = 1.0
        bins = np.arange(lo - step / 2, hi + step, step)
    else:
        bins = np.linspace(lo, hi, 34)

    for key, arm in GROUPS:
        v = desc.loc[desc.group == key, col].to_numpy(float)
        ax.hist(v, bins=bins, density=True, histtype="step",
                color=S.ARM[arm], lw=1.5, zorder=4 if key != "corpus" else 3)
        if key == "corpus":                    # the reference gets a soft fill
            ax.hist(v, bins=bins, density=True, histtype="stepfilled",
                    color=S.ARM[arm], alpha=0.13, lw=0, zorder=2)
        ax.plot(v.mean(), 1.02, marker="v", ms=4.2, color=S.ARM[arm],
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=7)

    ax.set_title(lab, fontsize=8, pad=9)
    ax.set_yticks([])
    ax.set_xlim(bins[0], bins[-1])
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.margins(y=0.14)                     # headroom for the mean markers
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.spines["left"].set_visible(False)

axes[0, 0].set_ylabel("Density", fontsize=8)
axes[1, 0].set_ylabel("Density", fontsize=8)

fig.legend(handles=[Line2D([], [], color=S.ARM[a], lw=1.8,
                           label=S.LABEL[a] if a != "corpus"
                           else "ChEMBL BACE1 actives")
                    for _, a in GROUPS],
           loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=3,
           columnspacing=2.0)

fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.09,
                    wspace=0.18, hspace=0.52)
S.save(fig, "fig1e")

for col, lab, _ in PROPS:
    g = desc.groupby("group")[col].mean()
    print(f"    {lab:20s} unadapted {g['unadapted']:8.3f}"
          f"   adapted {g['adapted']:8.3f}   corpus {g['corpus']:8.3f}")
