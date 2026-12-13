#!/usr/bin/env python3
"""Figure 3 - the docking null, and why it is not a failure of the fine-tune.

The point of this figure is that the null is tight rather than merely
non-significant, and that there is a mechanical reason for it: Vina's scoring
terms are dominated by size and generic complementarity, and the two cohorts are
size-matched, so a pharmacophore shift is invisible to it.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

import figstyle as S

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
WORK = _os.environ.get("BACE1_ROOT") or ROOT
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "out")

S.apply_style()
par = pd.read_csv(os.path.join(WORK, "bace1_docking", "all_parents.csv"))
dock = json.load(open(os.path.join(DATA, "docking_report.json")))
par = par[par.arm.isin(["pretrained", "lora"])]

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(1, 3, wspace=0.62, width_ratios=[1.18, 0.92, 1.0])

# ------------------------------------------------------- (a) score ECDF
ax = fig.add_subplot(gs[0, 0])
for arm in ("pretrained", "lora"):
    v = np.sort(par[par.arm == arm].vina_median.values)
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
            color=S.ARM[arm], lw=2.0,
            label=f"{S.LABEL[arm].replace(' DrugGPT','')} (n = {len(v)})")
ax.set_xlabel("Parent-median Vina score\n(kcal mol$^{-1}$, lower = better rank)")
ax.set_ylabel("Cumulative fraction")
ax.set_title("Arms superimposed")
ax.legend(loc="upper left", fontsize=6.8, handlelength=1.1)
ax.set_ylim(0, 1.03)
ax.text(0.97, 0.055, "Δ median = 0.02\n95% CI [−0.13, +0.14]\n"
        "Cliff's δ = 0.01",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
        color=S.INK, linespacing=1.6)
S.panel_tag(ax, "a", dx=-0.26, dy=1.14)

# ------------------------------------------- (b) the size confound, checked
ax = fig.add_subplot(gs[0, 1])
for i, arm in enumerate(("pretrained", "lora")):
    v = par[par.arm == arm].heavy_atoms.values
    p = ax.violinplot([v], positions=[i], showextrema=False, widths=0.72)
    p["bodies"][0].set_facecolor(S.ARM[arm])
    p["bodies"][0].set_alpha(0.30)
    p["bodies"][0].set_edgecolor(S.ARM[arm])
    p["bodies"][0].set_linewidth(1.2)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.vlines(i, q1, q3, color=S.ARM[arm], lw=3.4, zorder=3)
    ax.plot(i, med, "o", color=S.SURFACE, mec=S.ARM[arm], mew=1.6, ms=5.5,
            zorder=4)
    ax.text(i, 47, f"{v.mean():.1f}", ha="center", fontsize=7.4,
            fontweight="bold", color=S.INK)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Pretrained", "LoRA"], fontsize=7.6)
ax.set_ylabel("Heavy atoms per parent")
ax.set_title("Size-matched", fontsize=9.5)
ax.set_ylim(10, 50)
ax.set_xlim(-0.6, 1.6)
ax.xaxis.grid(False)
ax.text(0.5, 0.025, "checked, not assumed",
        transform=ax.transAxes, ha="center", fontsize=6.4, color=S.INK_MUTED)
S.panel_tag(ax, "b", dx=-0.34, dy=1.14)

# --------------------------------------- (c) what docking could and couldn't see
ax = fig.add_subplot(gs[0, 2])
# Warhead rates are measured on the docked parents themselves, not carried
# over from the pre-screen cohort, so this panel describes the set that was
# actually docked.
_cyc = Chem.MolFromSmarts("[R][NX3;!$(N=*)][CX3]=[NX2,NX3+]")


def _cyc_pct(arm):
    s = par[par.arm == arm].representative_smiles
    hits = sum(1 for x in s
               if (m := Chem.MolFromSmiles(str(x))) and m.HasSubstructMatch(_cyc))
    return 100.0 * hits / len(s)


rows = [
    ("Heavy atoms", par[par.arm == "pretrained"].heavy_atoms.mean(),
     par[par.arm == "lora"].heavy_atoms.mean(), "matched"),
    ("TPSA", 95.0, 95.1, "matched"),
    ("logP", 3.38, 3.31, "matched"),
    ("Vina score", -8.15, -8.16, "matched"),
    ("Cyclic amidine", _cyc_pct("pretrained"), _cyc_pct("lora"), "SHIFTED"),
]
y = np.arange(len(rows))[::-1]
for (lab, a, b, tag), yy in zip(rows, y):
    rel = abs(b - a) / max(abs(a), 1e-9) * 100
    col = S.ARM["lora"] if tag == "SHIFTED" else S.INK_MUTED
    ax.barh(yy, rel, 0.56, color=col, zorder=3)
    ax.text(rel + 4.5, yy, f"{rel:.0f}%", va="center", fontsize=7,
            color=S.INK if tag == "SHIFTED" else S.INK_SOFT,
            fontweight="bold" if tag == "SHIFTED" else "normal")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
ax.set_xlabel("Relative difference,\npretrained vs LoRA (%)")
ax.set_title("What Vina reads", fontsize=9.5)
ax.set_xlim(0, 165)
ax.set_xticks([0, 50, 100, 150])
ax.yaxis.grid(False)
ax.text(0.97, 0.70, "The one property that\nmoved is the one Vina's\nterms do not represent.\n"
        "The screen matched the\nrest — see note below.",
        transform=ax.transAxes, ha="right", va="center", fontsize=6.4,
        color=S.INK, linespacing=1.6)
S.panel_tag(ax, "c", dx=-0.44, dy=1.14)

fig.suptitle("Docking cannot see the change: a tight null, with a mechanical reason",
             y=0.99, fontsize=10.5, fontweight="bold", x=0.015, ha="left")
fig.text(0.5, 0.022,
         "Panel (c) describes the docked cohorts, which are post-screen. On raw generation output the cyclic-amidine rate is ~30% in both arms\n"
         "(seeds 42/43/44) — the gap here is created by the drug-likeness screen, which LoRA's amidines survive 2.5–2.8× more often. "
         "See screen_survival.json.",
         ha="center", fontsize=6.0, color=S.INK_MUTED, linespacing=1.7,
         style="italic")
fig.subplots_adjust(left=0.105, right=0.975, top=0.795, bottom=0.215)
S.save(fig, "fig3_docking_null", OUT)
