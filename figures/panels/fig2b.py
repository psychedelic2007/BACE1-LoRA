#!/usr/bin/env python3
"""Fig. 2b - the screen, not the model, creates the cyclic amidine difference.

Survival through the pre-docking drug-likeness and structural-alert screen,
overall and split by whether the molecule carries a cyclic amidine, for all six
generation runs.

Two things are read off the same panel. The unadapted model's output survives
at 35.1% against 52.6% for the adapted model, and within the unadapted arm the
pharmacophore-bearing molecules are penalised far more severely than the rest
(17.8% against 42.8%) while in the adapted arm the two are close (48.1% against
54.5%). That is the evidence that the pretrained model places the warhead in
molecular contexts that fail medicinal-chemistry criteria, and it is also the
reason the docked cohorts show a cyclic amidine difference that the raw output
does not.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import panelstyle as S

S.apply_style()
ROOT = os.path.abspath(os.path.join(S.HERE, "..", ".."))
surv = json.load(open(os.path.join(ROOT, "figures", "data",
                                   "screen_survival.json")))

SEEDS = ("42", "43", "44")
SRC = [("pretrained", "unadapted"), ("lora", "adapted")]

overall = {a: [r["pass_rate_pct"] for r in surv["screen_pass_rates"]
               if r["arm"] == a] for a, _ in SRC}
rows = [r for r in surv["tests"] if r["motif"] == "cyclic_amidine"]
with_m = {a: [r["survival_with_motif_pct"] for r in rows if r["arm"] == a]
          for a, _ in SRC}
without_m = {a: [r["survival_without_motif_pct"] for r in rows if r["arm"] == a]
             for a, _ in SRC}

GROUPS = [("All molecules", overall),
          ("Carrying a\ncyclic amidine", with_m),
          ("Without one", without_m)]

fig, ax = plt.subplots(figsize=(3.5, 2.75))
x = np.arange(len(GROUPS))
w = 0.34
for i, (src, arm) in enumerate(SRC):
    pos = x + (i - 0.5) * w
    means = [float(np.mean(g[1][src])) for g in GROUPS]
    ax.bar(pos, means, w, color=S.ARM[arm], label=S.LABEL[arm], zorder=3)
    for p, g in zip(pos, GROUPS):
        v = g[1][src]
        off = np.linspace(-0.075, 0.075, len(v))
        ax.scatter(p + off, v, s=12, facecolor=S.SURFACE,
                   edgecolor=S.INK, linewidth=0.9, zorder=6)
    for p, m in zip(pos, means):
        ax.annotate(f"{m:.1f}", (p, m), textcoords="offset points",
                    xytext=(0, 3.5), ha="center", fontsize=7, color=S.INK)

ax.set_xticks(x, [g[0] for g in GROUPS])
ax.set_ylabel("Passing the pre-docking screen (%)")
ax.set_ylim(0, 66)
ax.grid(axis="x", visible=False)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2,
          columnspacing=1.4, handlelength=1.4)
S.save(fig, "fig2b")

for name, g in GROUPS:
    print(f"    {name.replace(chr(10),' '):28s} "
          f"unadapted {np.mean(g['pretrained']):5.1f}%   "
          f"adapted {np.mean(g['lora']):5.1f}%")
