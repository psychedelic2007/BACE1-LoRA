#!/usr/bin/env python3
"""Fig. 1c - signed distance from the ChEMBL corpus value, before and after.

Each property is plotted as its relative distance from the corpus value,
(arm - corpus) / corpus, so eight properties on incompatible units share one
axis and zero means 'at the corpus value'. The arrow runs unadapted ->
adapted, so the figure shows three things at once: the direction of every
shift, how much of the gap it closes, and where it crosses zero.

Crossing zero is the honest part of this panel. Adaptation is biased toward
corpus-like chemistry, not calibrated to it: three of these properties end on
the far side of the corpus value, and amidine content overshoots far enough to
finish marginally farther away than it started.

SCOPE. The five properties here are the ones for which Section 3.1 quotes a
corpus value, so the panel's counts are the counts in the text: four of five end
closer, three of five cross. The remaining continuous properties that shifted
reproducibly (rings, aromatic rings, fraction sp3 C, heavy atoms, TPSA) are in
Extended Data Fig. 1d on the same axis; adding them does not change the
direction of any conclusion (nine of ten end closer, four of ten cross).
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

# (per-run column, corpus column, label, corpus value is a percentage)
PROPS = [
    ("pct_has_unassigned", "has_unassigned", "Unassigned stereocentre (%)", True),
    ("mean_spiro", "spiro", "Spiro atoms", False),
    ("pct_guanidine", "guanidine", "Guanidine (%)", True),
    ("pct_cyclic_amidine", "cyclic_amidine", "Cyclic amidine (%)", True),
    ("pct_amidine_any", "amidine_any", "Any amidine (%)", True),
]

rows = []
for col, ccol, lab, pct in PROPS:
    cv = corpus[ccol].mean() * (100.0 if pct else 1.0)
    u = runs.loc[runs.arm == "pretrained", col].mean()
    a = runs.loc[runs.arm == "lora", col].mean()
    rows.append(dict(label=lab, corpus=cv,
                     u=100.0 * (u - cv) / cv, a=100.0 * (a - cv) / cv,
                     u_raw=u, a_raw=a))
df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)   # first property on top

fig, ax = plt.subplots(figsize=(3.9, 2.4))
y = np.arange(len(df))

ax.axvline(0, color=S.ARM["corpus"], lw=2.0, zorder=2)
for yi, r in zip(y, df.itertuples()):
    ax.annotate("", xy=(r.a, yi), xytext=(r.u, yi),
                arrowprops=dict(arrowstyle="-|>", color=S.INK_MUTED,
                                lw=1.1, shrinkA=3.2, shrinkB=4.0,
                                mutation_scale=9), zorder=3)
ax.scatter(df.u, y, s=34, color=S.ARM["unadapted"], zorder=5, label="Unadapted")
ax.scatter(df.a, y, s=34, color=S.ARM["adapted"], zorder=5, label="Adapted (LoRA)")

ax.set_yticks(y, df.label)
ax.set_xlabel("Distance from ChEMBL corpus value (%)")
ax.set_xlim(-72, 30)
ax.set_ylim(-0.6, len(df) - 0.4)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.text(0.0, 1.015, "ChEMBL corpus", transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", fontsize=7.5, color=S.ARM["corpus"],
        clip_on=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
          markerscale=0.9, columnspacing=1.4)

S.save(fig, "fig1c")

for r in df.iloc[::-1].itertuples():
    print(f"    {r.label:28s} corpus {r.corpus:8.2f}   "
          f"unadapted {r.u:+6.1f}%   adapted {r.a:+6.1f}%"
          f"{'   CROSSES' if r.u * r.a < 0 else ''}")
