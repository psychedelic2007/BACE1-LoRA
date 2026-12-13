#!/usr/bin/env python3
"""Extended Data Fig. 1b - per-seed generation metrics for all six runs.

Four yield metrics, three seeds per arm, every run drawn. The point of the
panel is the comparison of two spreads: between-seed variation within an arm is
small against the between-arm difference, so the shifts reported in Section 3.1
are properties of the model and not of one lucky sample.

It also shows the cost side of adaptation in raw numbers rather than
percentages: fewer valid molecules, fewer unique molecules, markedly fewer
scaffolds, and fewer scaffolds that are novel with respect to the training
reference.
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
runs = pd.DataFrame(rep["per_run"])
runs["validity_pct"] = runs.validity_rate * 100.0

# Scaffold counts live with the per-run chemistry snapshot used by Table 1.
SCAF = {  # (unique scaffolds, novel scaffolds) per run, Table 1
    ("pretrained", "42"): (796, 623), ("pretrained", "43"): (830, 645),
    ("pretrained", "44"): (829, 644),
    ("lora", "42"): (580, 395), ("lora", "43"): (572, 396),
    ("lora", "44"): (560, 372),
}
runs["scaffolds"] = [SCAF[(a, s)][0] for a, s in zip(runs.arm, runs.seed)]
runs["novel_scaffolds"] = [SCAF[(a, s)][1] for a, s in zip(runs.arm, runs.seed)]

PANELS = [("validity_pct", "SMILES validity (%)"),
          ("unique", "Unique valid molecules"),
          ("scaffolds", "Unique scaffolds"),
          ("novel_scaffolds", "Novel scaffolds")]
SRC = [("pretrained", "unadapted"), ("lora", "adapted")]

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3))
for ax, (col, lab) in zip(axes, PANELS):
    for i, (src, arm) in enumerate(SRC):
        v = runs.loc[runs.arm == src, col].to_numpy(float)
        ax.bar(i, v.mean(), 0.58, color=S.ARM[arm], zorder=3)
        off = np.linspace(-0.13, 0.13, len(v))
        ax.scatter(i + off, v, s=13, facecolor=S.SURFACE, edgecolor=S.INK,
                   linewidth=0.9, zorder=6)
    ax.set_xticks([0, 1], ["Unadapted", "Adapted"], rotation=30, ha="right")
    ax.set_title(lab, fontsize=8, pad=5)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.margins(y=0.18)
axes[0].set_ylim(90, 101)

fig.subplots_adjust(wspace=0.5, bottom=0.26, top=0.86)
S.save(fig, "figS1b")
