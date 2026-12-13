#!/usr/bin/env python3
"""Figure 6 - why the LoRA ligands stay: they hold their docked pose.

Panel (a) is the finding, and it is deliberately NOT an arm comparison: all
eight ligands are pooled, so it is not blocked by the pre-registration's
exploratory status and it does not inherit the n = 3 problem. Panel (b) ranks
the candidate explanations honestly, including the ones that fail. Panel (c)
shows the chemical correlate and labels it as a hypothesis, because fsp3 alone
does not predict occupancy.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")

S.apply_style()
lig = pd.read_csv(os.path.join(DATA, "md_per_ligand.csv"))
mech = json.load(open(os.path.join(DATA, "mechanism_stats.json")))

PRETTY = {"lanabecestat": "Lanabecestat", "atabecestat": "Atabecestat"}

fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.52, wspace=0.34)

# ------------------------------- (a) ligand RMSD vs occupancy, all arms pooled
ax = fig.add_subplot(gs[0, :])
x, y = lig.lig_rmsd.values, lig.occ_primary.values
m, b = np.polyfit(x, y, 1)
xs = np.linspace(x.min() - 0.25, x.max() + 0.25, 50)
ax.plot(xs, m * xs + b, color=S.INK_MUTED, lw=1.3, ls=(0, (4, 2)), zorder=2)

for _, r in lig.iterrows():
    ax.scatter(r.lig_rmsd, r.occ_primary, s=130, facecolor=S.ARM[r.arm],
               edgecolor=S.SURFACE, linewidth=1.8, zorder=4)
# label placement chosen per point to avoid collisions
OFF = {"lora_0117": (0.0, 7.0, "center"), "lora_0342": (0.0, -5.5, "center"),
       "lora_0040": (0.12, 2.5, "left"), "atabecestat": (0.13, 0.0, "left"),
       "pre_0080": (0.0, -6.0, "center"), "pre_0385": (0.12, 3.0, "left"),
       "lanabecestat": (-0.12, 0.0, "right"), "pre_0452": (-0.12, 0.0, "right")}
for _, r in lig.iterrows():
    dx, dy, ha = OFF[r.system]
    ax.text(r.lig_rmsd + dx, r.occ_primary + dy, PRETTY.get(r.system, r.system),
            fontsize=7, color=S.ARM[r.arm], fontweight="bold",
            ha=ha, va="center", zorder=5)

pr = mech["predictors"]["ligand RMSD"]
ax.text(0.022, 0.055, f"Pearson $r$ = {pr['pearson_r']:.2f},  "
        f"$p$ = {pr['pearson_p']:.3f}\nSpearman $\\rho$ = {pr['spearman_r']:.2f},  "
        f"$p$ = {pr['spearman_p']:.3f}\nn = 8 ligands, arms pooled",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
        color=S.INK, linespacing=1.6)
ax.set_xlabel("Mean ligand RMSD from the docked pose, 10–50 ns (Å)")
ax.set_ylabel("Dyad occupancy ≤ 3.0 Å (%)")
ax.set_title("Ligands that hold their pose stay at the dyad")
ax.set_xlim(1.4, 5.7)
ax.set_ylim(22, 112)
S.panel_tag(ax, "a", dx=-0.088, dy=1.10)

from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=S.ARM[a],
                          mec=S.SURFACE, mew=1.4, ms=8,
                          label=S.LABEL[a].replace(" DrugGPT", ""))
                   for a in ("pretrained", "lora", "reference")],
          loc="upper right", fontsize=7, handletextpad=0.3, ncol=1,
          bbox_to_anchor=(1.0, 1.0))

# --------------------------------------------- (b) which predictors hold up
ax = fig.add_subplot(gs[1, 0])
keys = ["ligand RMSD", "ligand RMSD s.d.", "flap RMSF", "spiro atoms",
        "fsp3", "rotatable bonds", "Vina score"]
rs = [mech["predictors"][k]["pearson_r"] for k in keys]
ps = [mech["predictors"][k]["pearson_p"] for k in keys]
idx = np.argsort([abs(v) for v in rs])
cols = [S.OK if ps[i] < 0.05 else S.INK_MUTED for i in idx]
ax.barh(np.arange(len(keys)), [rs[i] for i in idx], 0.70, color=cols, zorder=3)
ax.set_yticks(np.arange(len(keys)))
ax.set_yticklabels([keys[i] for i in idx], fontsize=7)
ax.axvline(0, color=S.INK_SOFT, lw=0.9, zorder=4)
ax.set_xlabel("Pearson $r$ with dyad occupancy")
ax.set_title("What explains it")
ax.set_xlim(-1.26, 0.78)
ax.yaxis.grid(False)
for n, i in enumerate(idx):
    v = rs[i]
    ax.text(v + (-0.04 if v < 0 else 0.04), n, f"{v:.2f}", va="center",
            ha="right" if v < 0 else "left", fontsize=6.6,
            color=S.INK_SOFT, zorder=5)
ax.text(0.015, 0.045, "green = $p$ < 0.05", transform=ax.transAxes,
        fontsize=6.4, color=S.OK, fontweight="bold")
S.panel_tag(ax, "b", dx=-0.42, dy=1.14)

# ------------------------------------- (c) the chemical correlate, as hypothesis
# Argued on spiro atoms, not fsp3. Across three generation seeds spiro moves
# 2.4x and clears multiplicity in all three, while fsp3 shifts by ~0.01 and
# clears it in one - so spiro is the only 3D descriptor that is both separated
# here and reproducible at cohort level. It is still labelled a hypothesis:
# across these eight ligands it does not reach significance on its own, and
# lanabecestat carries two spiro atoms with poor occupancy.
ax = fig.add_subplot(gs[1, 1])
for arm, xx in (("pretrained", 0), ("lora", 1)):
    sub = lig[lig.arm == arm]
    jitter = np.linspace(-0.11, 0.11, len(sub))
    ax.scatter(xx + jitter, sub.spiro, s=92, facecolor=S.ARM[arm],
               edgecolor=S.SURFACE, linewidth=1.6, zorder=4)
    ax.plot([xx - 0.22, xx + 0.22], [sub.spiro.mean()] * 2, color=S.ARM[arm],
            lw=2.4, zorder=3, solid_capstyle="round")
sub = lig[lig.arm == "reference"]
ax.scatter([0.5, 0.5], sub.spiro, s=92, facecolor=S.ARM["reference"],
           edgecolor=S.SURFACE, linewidth=1.6, zorder=4)
# the counter-example, named rather than left for a reader to find
lana = sub[sub.system == "lanabecestat"]
if len(lana):
    ax.annotate("Lanabecestat:\n2 spiro, 75% occupancy",
                xy=(0.46, float(lana.spiro.iloc[0])), xytext=(0.06, 3.15),
                fontsize=6.0, color=S.ARM["reference"], ha="left",
                va="center", linespacing=1.4,
                arrowprops=dict(arrowstyle="-", color=S.ARM["reference"],
                                lw=0.8, connectionstyle="arc3,rad=-0.3",
                                shrinkA=2, shrinkB=4))
ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(["Pretrained", "Clinical", "LoRA"], fontsize=7.4)
ax.set_xlim(-0.38, 1.38)
ax.set_ylabel("Spiro atoms in the MD ligand")
ax.set_title("Chemical correlate (hypothesis)")
ax.xaxis.grid(False)
ax.set_ylim(-1.55, 4.5)
ax.set_yticks([0, 1, 2, 3])
ax.text(0.5, 4.08, "complete separation: 0 vs 2–3",
        ha="center", fontsize=6.8, color=S.INK, fontweight="bold")
ax.text(0.5, -1.02, "spiro replicates 3/3 seeds (fsp$^3$ 1/3), but across\n"
        "these 8 ligands it is not yet a predictor ($r$ = 0.49, $p$ = 0.22)",
        ha="center", fontsize=6.0, color=S.BAD, style="italic", linespacing=1.5)
S.panel_tag(ax, "c", dx=-0.21, dy=1.14)

fig.suptitle("Mechanism: pose rigidity, not the warhead, explains dyad persistence",
             y=0.985, fontsize=10.5, fontweight="bold", x=0.015, ha="left")
S.save(fig, "fig6_mechanism", OUT)
