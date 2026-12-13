#!/usr/bin/env python3
"""Fig. 1d - what adaptation costs, down the diversity cascade.

Table 1 as a figure. Four counts per 2,000 generation attempts, both arms,
all three seeds drawn. The panel exists to show one thing that the table makes
the reader compute: the cost is not flat. Validity is barely touched, unique
molecules fall 15%, unique scaffolds 30% and novel scaffolds 39%, so the
attrition deepens at every step further into structural diversity. That is the
evidence for Section 3.1's claim that the loss is concentrated in scaffold
diversity rather than spread evenly over the output.

Novelty is a rate rather than a count, so it is reported in the footer instead
of as a fifth bar: it stays high in both arms (84.2% against 81.7%), which is
what separates "explores a narrower region" from "reproduces the training set".
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import panelstyle as S

S.apply_style()
yld = pd.read_csv(os.path.join(S.DATA, "gen_yield.csv"))

ROWS = [("valid", "Valid SMILES"),
        ("unique", "Unique valid\nmolecules"),
        ("scaffolds", "Unique\nscaffolds"),
        ("novel_scaffolds", "Novel\nscaffolds")]
SRC = [("pretrained", "unadapted"), ("lora", "adapted")]

fig, ax = plt.subplots(figsize=(4.6, 2.7))
h = 0.34
for i, (col, lab) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    means = {}
    for j, (src, arm) in enumerate(SRC):
        v = yld.loc[yld.arm == src, col].to_numpy(float)
        means[arm] = v.mean()
        yy = y + (h / 2 if j == 0 else -h / 2)
        ax.barh(yy, v.mean(), h, color=S.ARM[arm], zorder=3)
        ax.scatter(v, np.full_like(v, yy), s=12, facecolor=S.SURFACE,
                   edgecolor=S.INK, linewidth=0.8, zorder=6)
    drop = 100.0 * (1 - means["adapted"] / means["unadapted"])
    ax.text(max(means.values()) + 55, y, f"−{drop:.1f}%", va="center",
            ha="left", fontsize=8.5, color=S.INK,
            fontweight="bold" if col != "valid" else "normal")

ax.set_yticks(range(len(ROWS)), [lab for _, lab in ROWS][::-1])
ax.set_xlabel("Count per 2,000 generation attempts")
ax.set_xlim(0, 2450)
ax.set_ylim(-0.55, len(ROWS) - 0.45)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)

nv = yld.groupby("arm").novelty_pct.mean()
ax.text(0.0, -0.30, "Novelty among unique valid molecules stays high in both "
        f"arms: {nv['pretrained']:.1f}% unadapted, {nv['lora']:.1f}% adapted",
        transform=ax.transAxes, ha="left", va="top", fontsize=7,
        color=S.INK_SOFT)

from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=S.ARM[a], label=S.LABEL[a])
                   for _, a in SRC],
          loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
          handlelength=1.3, handleheight=0.9, columnspacing=1.2)

fig.subplots_adjust(left=0.24, right=0.97, top=0.88, bottom=0.26)
S.save(fig, "fig1d")

for col, lab in ROWS:
    u = yld.loc[yld.arm == "pretrained", col].mean()
    a = yld.loc[yld.arm == "lora", col].mean()
    print(f"    {lab.replace(chr(10),' '):26s} {u:7.1f} -> {a:7.1f}"
          f"   {100*(1-a/u):+5.1f}%")
