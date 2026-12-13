#!/usr/bin/env python3
"""Figure 2 - LoRA matches the target distribution, reproducibly.

The paper's headline result, rebuilt on RAW pre-screen generation output across
three independent seeds per arm.

Two reasons it is not built on the selected_500 cohorts any more:

  stage        selected_500 is post-screen, and the screen imposes identical
               MW / logP / TPSA / HBD-HBA / flexibility windows on both arms.
               Comparing descriptors there measures our own filter as much as
               the two models.
  replication  one seed is one draw. Three exist per arm at no extra cost, so
               every bar here carries its three seeds as visible points.

The argument the panels make, left to right: on every motif and property that
moves, LoRA moves DrugGPT's output onto the ChEMBL BACE1 actives it was adapted
to - and on the one motif where the pretrained model was already at corpus
level, it correctly does not move. That is distribution matching, not
enrichment, and it is a better claim because the null is part of it.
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

raw = pd.read_csv(os.path.join(DATA, "cohort_chemistry_raw_perseed.csv"))
ref = pd.read_csv(os.path.join(DATA, "cohort_chemistry.csv"))
rep = json.load(open(os.path.join(DATA, "seed_replication.json")))
surv = json.load(open(os.path.join(DATA, "screen_survival.json")))

SEEDS = (42, 43, 44)
ORDER = ["pretrained", "lora", "chembl_train", "reference"]
GEN = ("pretrained", "lora")          # the two arms that have seeds


def per_seed(arm, fn):
    """fn applied within each seed -> three values."""
    return [fn(raw[(raw.arm == arm) & (raw.seed == s)]) for s in SEEDS]


def cohort_vals(fn_gen, fn_ref):
    """Mean over seeds for the two arms; single value for the two references."""
    out = {}
    for a in GEN:
        v = per_seed(a, fn_gen)
        out[a] = (float(np.mean(v)), v)
    for a in ("chembl_train", "reference"):
        out[a] = (float(fn_ref(ref[ref.arm == a])), None)
    return out


def seed_dots(ax, xpos, vals, colour, dx=0.055):
    """The three seeds, spread so they never overprint, in the bar's own hue."""
    offs = np.linspace(-dx, dx, len(vals))
    ax.scatter(xpos + offs, vals, s=11, facecolor=S.SURFACE,
               edgecolor=colour, linewidth=1.0, zorder=6)


fig = plt.figure(figsize=(7.2, 7.5))
gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.40,
                      bottom=0.155, top=0.945, left=0.095, right=0.975)

# ------------------------------------------------------------- (a) warheads
ax = fig.add_subplot(gs[0, 0])
motifs = [("amidine_any", "Any\namidine"), ("guanidine", "Guanidine"),
          ("cyclic_amidine", "Cyclic\namidine")]
x = np.arange(len(motifs))
w = 0.20
for i, a in enumerate(ORDER):
    means, spreads = [], []
    for m, _ in motifs:
        d = cohort_vals(lambda g, m=m: 100 * g[m].mean(),
                        lambda g, m=m: 100 * g[m].mean())[a]
        means.append(d[0])
        spreads.append(d[1])
    ax.bar(x + (i - 1.5) * w, means, w * 0.88, color=S.ARM[a],
           label=S.LABEL[a], zorder=3)
    for j, sp in enumerate(spreads):
        if sp is not None:
            seed_dots(ax, x[j] + (i - 1.5) * w, sp, S.ARM[a])

ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in motifs])
ax.set_ylabel("Molecules containing (%)")
ax.set_title("Dyad-engaging warhead motifs")
ax.set_ylim(0, 126)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.xaxis.grid(False)

# the ChEMBL level, drawn as the target each motif is being matched to
for j, (m, _) in enumerate(motifs):
    tgt = 100 * ref[ref.arm == "chembl_train"][m].mean()
    ax.plot([x[j] - 2.1 * w, x[j] + 2.1 * w], [tgt, tgt],
            color=S.ARM["chembl_train"], lw=1.0, ls=(0, (3, 2)), zorder=5)

ax.text(0.5, 0.985, "dashed line = ChEMBL level, the target", transform=ax.transAxes,
        ha="center", va="top", fontsize=6.3, color=S.ARM["chembl_train"],
        fontweight="bold")
ax.annotate("already at corpus level —\nLoRA correctly does not move it",
            xy=(x[2] + 0.5 * w, 34), xytext=(0.72, 60),
            fontsize=6.4, color=S.INK, va="center", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=S.INK_SOFT, lw=0.9,
                            connectionstyle="arc3,rad=-0.28",
                            shrinkA=2, shrinkB=3))
S.panel_tag(ax, "a")

# ------------------------------------- (b) specification of stereochemistry
ax = fig.add_subplot(gs[0, 1])
vals = cohort_vals(lambda g: 100 * g.has_unassigned.mean(),
                   lambda g: 100 * g.has_unassigned.mean())
y = np.arange(4)
ax.barh(y, [vals[a][0] for a in ORDER], 0.62,
        color=[S.ARM[a] for a in ORDER], zorder=3)
for i, a in enumerate(ORDER):
    if vals[a][1] is not None:
        offs = np.linspace(-0.11, 0.11, 3)
        ax.scatter(vals[a][1], i + offs, s=11, facecolor=S.SURFACE,
                   edgecolor=S.ARM[a], linewidth=1.0, zorder=6)
ax.set_yticks(y)
ax.set_yticklabels([S.LABEL[a].replace(" DrugGPT", "").replace(" BACE1 actives", "")
                    for a in ORDER])
ax.invert_yaxis()
ax.set_xlabel("Molecules with ≥1 unassigned centre (%)")
ax.set_title("Specification of stereochemistry")
ax.set_xlim(0, 78)
ax.set_xticks([0, 20, 40, 60])
ax.yaxis.grid(False)
for i, a in enumerate(ORDER):
    ax.text(vals[a][0] + 1.6, i, f"{vals[a][0]:.1f}%", va="center",
            fontsize=7.2, color=S.INK_SOFT)
ax.set_ylim(3.8, -0.65)
ax.plot([62, 66, 66, 62], [1, 1, 2, 2], color=S.INK_MUTED, lw=0.9, zorder=4)
ax.text(67.5, 1.5, "2.3 pt", va="center", ha="left", fontsize=6.6,
        color=S.INK_SOFT, rotation=90)
ax.text(17, 3.42, "LoRA lands on the training corpus,\n"
        "not beyond it — distribution matching", va="center", ha="left",
        fontsize=6.6, color=S.INK, linespacing=1.5)
S.panel_tag(ax, "b")

# ------------------------------------------------- (c) three-dimensionality
ax = fig.add_subplot(gs[1, 0])
vals = cohort_vals(lambda g: g.spiro.mean(), lambda g: g.spiro.mean())
for i, a in enumerate(ORDER):
    ax.bar(i, vals[a][0], 0.60, color=S.ARM[a], zorder=3)
    if vals[a][1] is not None:
        seed_dots(ax, i, vals[a][1], S.ARM[a], dx=0.12)
    ax.text(i, vals[a][0] + 0.022, f"{vals[a][0]:.2f}", ha="center",
            va="bottom", fontsize=7.2, color=S.INK_SOFT)
ax.set_xticks(range(4))
ax.set_xticklabels(["Pre-\ntrained", "LoRA", "ChEMBL", "Clinical"])
ax.set_ylabel("Spiro atoms per molecule")
ax.set_title("Three-dimensional character")
ax.set_ylim(0, 1.40)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.xaxis.grid(False)
ax.text(0.5, 0.985, "2.4× increase, every seed",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
        color=S.INK, fontweight="bold")
ax.text(0.5, 0.905, "fsp$^3$ moves too, but only ~0.01 and clears\n"
        "multiplicity in 1 of 3 seeds — spiro is the robust signal",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.2,
        color=S.INK_MUTED, linespacing=1.5, style="italic")
S.panel_tag(ax, "c")

# ------------------------------------------------------- (d) screen survival
ax = fig.add_subplot(gs[1, 1])
sv = {(t["arm"], t["seed"]): t for t in surv["tests"]
      if t["motif"] == "cyclic_amidine"}
cats = [("Overall", lambda a, s: next(
            r["pass_rate_pct"] for r in surv["screen_pass_rates"]
            if r["arm"] == a and r["seed"] == s)),
        ("With cyclic\namidine", lambda a, s: sv[(a, s)]["survival_with_motif_pct"]),
        ("Without", lambda a, s: sv[(a, s)]["survival_without_motif_pct"])]
x = np.arange(len(cats))
w = 0.34
for i, a in enumerate(GEN):
    means, spreads = [], []
    for _, fn in cats:
        vv = [fn(a, s) for s in ("42", "43", "44")]
        means.append(float(np.mean(vv)))
        spreads.append(vv)
    ax.bar(x + (i - 0.5) * w, means, w * 0.86, color=S.ARM[a], zorder=3)
    for j, sp in enumerate(spreads):
        seed_dots(ax, x[j] + (i - 0.5) * w, sp, S.ARM[a], dx=0.075)
    for j, v in enumerate(means):
        ax.text(x[j] + (i - 0.5) * w, v + 1.3, f"{v:.0f}", ha="center",
                va="bottom", fontsize=6.8, color=S.INK_SOFT, zorder=5)

ax.set_xticks(x)
ax.set_xticklabels([c for c, _ in cats])
ax.set_ylabel("Molecules passing the screen (%)")
ax.set_title("Survival of the drug-likeness screen")
ax.set_ylim(0, 98)
ax.set_yticks([0, 20, 40, 60, 80])
ax.xaxis.grid(False)
ax.text(0.54, 0.985, "the warhead costs the pretrained model\n"
        "its molecule; for LoRA it costs almost nothing",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
        color=S.INK, linespacing=1.5, fontweight="bold")
S.panel_tag(ax, "d")

handles, labels = fig.axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, 0.005), handlelength=1.1, columnspacing=1.6)

fig.text(0.5, 0.090,
         "Bars are the mean over three independent generation seeds (42/43/44); open points are the individual seeds. "
         "n = 1,252–1,501 unique valid molecules per run,\nraw pre-screen output; ChEMBL n = 2,421, clinical n = 4. "
         "Every difference shown clears Benjamini-Hochberg in all three seeds except cyclic amidine, a null in all three.",
         ha="center", va="top", fontsize=6.2, color=S.INK_MUTED, linespacing=1.7)

fig.suptitle("LoRA matches the ChEMBL BACE1 distribution, in every seed",
             y=0.995, fontsize=10.5, fontweight="bold", x=0.02, ha="left")
S.save(fig, "fig2_chemistry_realism", OUT)
