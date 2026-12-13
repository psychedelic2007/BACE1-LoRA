#!/usr/bin/env python3
"""Extended Data Fig. 1c - continuous property means, per seed, against the corpus.

The six continuous properties that shifted reproducibly, in their own units
rather than as a distance: mean of three seeds as the bar, the seeds as points,
the ChEMBL corpus value as a tick. These are the absolute values behind
Fig. 1c, provided because a relative-distance panel cannot show how large the
underlying quantities are.

Axes do not start at zero here. Each property is drawn on a range that makes
the between-arm difference and the corpus position legible, which is the right
choice for a mean-of-a-distribution panel and the wrong one for a count; the
counts are in Extended Data Fig. 1b, which does start at zero.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
ROOT = os.path.abspath(os.path.join(S.HERE, "..", ".."))
rep = json.load(open(os.path.join(ROOT, "figures", "data",
                                  "seed_replication.json")))
corpus = pd.read_csv(os.path.join(ROOT, "figures", "data",
                                  "cohort_chemistry.csv")).query("arm=='chembl_train'")
runs = pd.DataFrame(rep["per_run"])

PROPS = [("mean_spiro", "spiro", "Spiro atoms"),
         ("mean_rings", "rings", "Rings"),
         ("mean_arom_rings", "arom_rings", "Aromatic rings"),
         ("mean_fsp3", "fsp3", "Fraction sp³ C"),
         ("mean_heavy_atoms", "heavy_atoms", "Heavy atoms"),
         ("mean_tpsa", "tpsa", "TPSA (Å²)")]
SRC = [("pretrained", "unadapted"), ("lora", "adapted")]

fig, axes = plt.subplots(1, 6, figsize=(7.2, 2.3))
for ax, (col, ccol, lab) in zip(axes, PROPS):
    vals = []
    for i, (src, arm) in enumerate(SRC):
        v = runs.loc[runs.arm == src, col].to_numpy(float)
        vals.extend(v)
        ax.bar(i, v.mean(), 0.58, color=S.ARM[arm], zorder=3)
        off = np.linspace(-0.13, 0.13, len(v))
        ax.scatter(i + off, v, s=13, facecolor=S.SURFACE, edgecolor=S.INK,
                   linewidth=0.9, zorder=6)
    cv = float(corpus[ccol].mean())
    ax.axhline(cv, color=S.ARM["corpus"], lw=2.0, zorder=7)
    vals.append(cv)
    lo, hi = min(vals), max(vals)
    pad = 0.28 * (hi - lo) if hi > lo else 0.1
    ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.set_xticks([0, 1], ["Unadapted", "Adapted"], rotation=30, ha="right")
    ax.set_title(lab, fontsize=7.8, pad=5)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)

from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=S.ARM["corpus"], lw=2.0)],
           ["ChEMBL BACE1 actives (n = 2,421)"],
           loc="lower center", bbox_to_anchor=(0.5, -0.04), frameon=False)
fig.subplots_adjust(wspace=0.62, bottom=0.30, top=0.86)
S.save(fig, "figS1c")
