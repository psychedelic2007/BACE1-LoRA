#!/usr/bin/env python3
"""Extended Data Fig. 1d - distance from the corpus, all ten properties.

Fig. 1c restricted to the five properties for which Section 3.1 quotes a
corpus value. This is the same axis with every reproducibly shifted property
added, so that the main-text counts can be checked against the full set rather
than taken on trust.

Adding them does not change any conclusion and makes the bias clearer: nine of
ten properties end closer to the corpus value, four of ten cross past it, and
amidine content is the single property that finishes farther away than it
started.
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
    ("pct_has_unassigned", "has_unassigned", "Unassigned stereocentre (%)", True),
    ("mean_spiro", "spiro", "Spiro atoms", False),
    ("mean_tpsa", "tpsa", "TPSA (Å²)", False),
    ("pct_guanidine", "guanidine", "Guanidine (%)", True),
    ("mean_arom_rings", "arom_rings", "Aromatic rings", False),
    ("mean_fsp3", "fsp3", "Fraction sp³ C", False),
    ("mean_rings", "rings", "Rings", False),
    ("pct_cyclic_amidine", "cyclic_amidine", "Cyclic amidine (%)", True),
    ("mean_heavy_atoms", "heavy_atoms", "Heavy atoms", False),
    ("pct_amidine_any", "amidine_any", "Any amidine (%)", True),
]

rows = []
for col, ccol, lab, pct in PROPS:
    cv = corpus[ccol].mean() * (100.0 if pct else 1.0)
    u = runs.loc[runs.arm == "pretrained", col].mean()
    a = runs.loc[runs.arm == "lora", col].mean()
    rows.append(dict(label=lab, u=100 * (u - cv) / cv, a=100 * (a - cv) / cv))
df = pd.DataFrame(rows)
df = df.reindex(df.u.abs().sort_values().index).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(4.1, 3.3))
y = np.arange(len(df))
ax.axvline(0, color=S.ARM["corpus"], lw=2.0, zorder=2)
for yi, r in zip(y, df.itertuples()):
    ax.annotate("", xy=(r.a, yi), xytext=(r.u, yi),
                arrowprops=dict(arrowstyle="-|>", color=S.INK_MUTED, lw=1.1,
                                shrinkA=3.2, shrinkB=4.0, mutation_scale=9),
                zorder=3)
ax.scatter(df.u, y, s=34, color=S.ARM["unadapted"], zorder=5, label="Unadapted")
ax.scatter(df.a, y, s=34, color=S.ARM["adapted"], zorder=5, label="Adapted (LoRA)")
ax.set_yticks(y, df.label)
ax.set_xlabel("Distance from ChEMBL corpus value (%)")
ax.set_xlim(-72, 30)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.text(0.0, 1.01, "ChEMBL corpus", transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", fontsize=7.5, color=S.ARM["corpus"])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
S.save(fig, "figS1d")

n_closer = int((df.a.abs() < df.u.abs()).sum())
n_cross = int((df.u * df.a < 0).sum())
print(f"    {n_closer} of {len(df)} end closer; {n_cross} of {len(df)} cross")
