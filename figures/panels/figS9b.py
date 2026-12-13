#!/usr/bin/env python3
"""Extended Data Fig. 9b - the second synthesisability predictor, and its control.

ADMETlab's GASA classifier (graph attention, trained to separate molecules that
appear in synthesis databases from decoys) is a binary call rather than a score.
It disagrees with the fragment score in panel (a): where SAscore puts essentially
the whole output below the easy/hard cut, GASA calls about half of each pool
hard - 50.1% of the adapted molecules and 53.8% of the unadapted ones.

WHY THE CLINICAL ROW IS THE POINT. Taken alone, "half the generated molecules
are hard to make" reads as a verdict on the generator. It is not. The same
classifier is applied here to four BACE1 inhibitors that were synthesised,
scaled and dosed in humans, and it splits them the same way: elenbecestat and
lanabecestat hard, atabecestat and verubecestat easy. Two of four clinical
compounds carry the label, against five of six generated ligands and about half
of each pool. A classifier that cannot separate our molecules from compounds
that demonstrably were made is reporting the chemotype - spiro centres,
quaternary carbons, dense stereochemistry - and not feasibility. That is the
honest answer to whether these molecules can be made, and it is why the
comparators are drawn in the panel rather than quoted in the text.

Each bar is the fraction of a set called easy; a single molecule is therefore
a full bar one way or the other. Fill is not the only cue: every bar is also
labelled.

Reads data/admet_pool.csv and data/admet_ligands.csv (prep_admet.py).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import panelstyle as S

S.apply_style()
pool = pd.read_csv(os.path.join(S.DATA, "admet_pool.csv"))
lig = pd.read_csv(os.path.join(S.DATA, "admet_ligands.csv"))

HARD_FACE, HARD_EDGE = "#F2F2F4", S.INK_MUTED

rows = []                      # (label, arm, easy_pct, n, is_pool)
for arm in ("adapted", "unadapted"):
    d = pool[pool.arm == arm]
    rows.append((f"{S.LABEL[arm]} output", arm, 100 * (d.gasa == 0).mean(),
                 len(d), True))
rows.append((None, None, None, None, None))             # separator
for arm in ("adapted", "unadapted", "clinical"):
    for _, r in lig[lig.arm == arm].iterrows():
        rows.append((r["name"], arm, 100.0 * (r.gasa == 0), 1, False))

fig, ax = plt.subplots(figsize=(4.6, 0.30 * len(rows) + 1.25))
y = np.arange(len(rows))[::-1]

for yi, (label, arm, easy, n, is_pool) in zip(y, rows):
    if label is None:
        continue
    h = 0.70 if is_pool else 0.58
    if easy > 0:
        ax.barh(yi, easy, height=h, color=S.ARM[arm],
                alpha=0.95 if is_pool else 0.80, zorder=3)
    if easy < 100:
        ax.barh(yi, 100 - easy, left=easy, height=h, color=HARD_FACE,
                edgecolor=HARD_EDGE, linewidth=0.7, hatch="////", zorder=3)
    if is_pool:
        ax.text(easy - 1.5, yi, f"easy {easy:.1f}%", ha="right", va="center",
                fontsize=7.0, color="white", fontweight="bold", zorder=6)
        ax.text(easy + 1.5, yi, f"hard {100 - easy:.1f}%  (n = {n:,})",
                ha="left", va="center", fontsize=7.0, color=S.INK_SOFT, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.4,
                          alpha=0.85))
    else:
        ax.text(2.0 if easy > 0 else 98.0, yi, "easy" if easy > 0 else "hard",
                ha="left" if easy > 0 else "right", va="center", fontsize=6.8,
                color="white" if easy > 0 else S.INK_SOFT, zorder=6)

labels = ["" if r[0] is None else r[0] for r in rows]
ax.set_yticks(y, labels)
for t, r in zip(ax.get_yticklabels(), rows):
    if r[0] is None:
        continue
    t.set_color(S.ARM[r[1]])
    t.set_fontsize(7.4 if r[4] else 7.0)
    if r[4]:
        t.set_fontweight("bold")

ax.set_xlim(0, 100)
ax.set_xlabel("Called easy to synthesise by GASA (% of set)")
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)

n_clin = int((lig.arm == "clinical").sum())
note = ("Single molecules are a full bar either way. "
        + (f"The {n_clin} clinical comparators are the control: the same "
           "classifier is applied to inhibitors that reached human trials."
           if n_clin else
           "Clinical comparators are not drawn: "
           "bace1_docking/clinical_admetlab.csv was not found."))
fig.text(0.0, -0.01, note, ha="left", va="top", fontsize=6.8,
         color=S.INK_SOFT, wrap=True)
ax.legend(handles=[Patch(facecolor=S.INK_MUTED, label="easy"),
                   Patch(facecolor=HARD_FACE, edgecolor=HARD_EDGE,
                         linewidth=0.7, hatch="////", label="hard")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
          handlelength=1.6, columnspacing=1.6, fontsize=7.5)
S.save(fig, "figS9b")

for arm in ("adapted", "unadapted"):
    d = pool[pool.arm == arm]
    print(f"    {arm:10s} n = {len(d):5d}   easy {100 * (d.gasa == 0).mean():.1f}%"
          f"   hard {100 * (d.gasa == 1).mean():.1f}%")
print("    " + ", ".join(f"{r['name']}={'easy' if r.gasa == 0 else 'hard'}"
                         for _, r in lig.iterrows()))
