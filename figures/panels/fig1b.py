#!/usr/bin/env python3
"""Fig. 1b - pharmacophore and stereochemistry rates in raw generation output.

Raw pre-screen output, deduplicated within run, so the comparison is of the two
models and not of our own drug-likeness filter. Bars are the mean of three
generation seeds; the three seeds are drawn as open points so between-seed
spread is visible rather than asserted; the ChEMBL corpus value is a tick on
each group.

Cyclic amidine is included deliberately. It is the one motif that does not
shift reproducibly (0 of 3 seeds), and the apparent difference seen later in
the docked cohorts is manufactured by the screen (Fig. 2b) - so the null
belongs in the same panel as the shifts.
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
PROPS = [
    ("pct_amidine_any", "amidine_any", "Any\namidine"),
    ("pct_guanidine", "guanidine", "Guanidine"),
    ("pct_cyclic_amidine", "cyclic_amidine", "Cyclic\namidine"),
    ("pct_has_unassigned", "has_unassigned", "Unassigned\nstereocentre"),
]
ARMS = [("pretrained", "unadapted"), ("lora", "adapted")]

fig, ax = plt.subplots(figsize=(3.5, 2.75))
x = np.arange(len(PROPS))
w = 0.34

for i, (src, arm) in enumerate(ARMS):
    pos = x + (i - 0.5) * w
    means, seeds = [], []
    for col, _, _ in PROPS:
        v = runs.loc[runs.arm == src, col].to_numpy(float)
        means.append(v.mean())
        seeds.append(v)
    ax.bar(pos, means, w, color=S.ARM[arm], label=S.LABEL[arm], zorder=3)
    for p, v in zip(pos, seeds):
        off = np.linspace(-0.075, 0.075, len(v))
        ax.scatter(p + off, v, s=12, facecolor=S.SURFACE,
                   edgecolor=S.INK, linewidth=0.9, zorder=6)

# corpus value: a wide tick spanning the group, in the corpus hue
for xi, (_, ccol, _) in zip(x, PROPS):
    cv = 100.0 * corpus[ccol].mean()
    ax.plot([xi - 0.52, xi + 0.52], [cv, cv], color=S.ARM["corpus"],
            lw=2.2, solid_capstyle="butt", zorder=7)

ax.set_xticks(x, [p[2] for p in PROPS])
ax.set_ylabel("Molecules carrying the motif (%)")
ax.set_ylim(0, 100)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)

from matplotlib.lines import Line2D
h = [plt.Rectangle((0, 0), 1, 1, color=S.ARM["unadapted"]),
     plt.Rectangle((0, 0), 1, 1, color=S.ARM["adapted"]),
     Line2D([], [], color=S.ARM["corpus"], lw=2.2),
     Line2D([], [], marker="o", lw=0, markerfacecolor=S.SURFACE,
            markeredgecolor=S.INK, markeredgewidth=0.9, markersize=4)]
ax.legend(h, ["Unadapted", "Adapted (LoRA)", "ChEMBL actives", "seed"],
          ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.21),
          columnspacing=1.1, handlelength=1.4, handletextpad=0.5)

S.save(fig, "fig1b")
