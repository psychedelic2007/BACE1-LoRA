#!/usr/bin/env python3
"""Fig. 4d - aromatic ring count against internal RMSD, and why it is the
weakest of the three descriptors despite the narrowest leave-one-out range.

The third descriptor with a sign-stable leave-one-out range (rho = +0.719,
exact permutation P = 0.0278, leave-one-out +0.62 to +0.81). On those two
numbers alone it looks like the sturdiest of the three: its leave-one-out
window is the narrowest of the set and never comes within 0.6 of zero, where
spiro count falls to -0.64 and fraction sp3 C to -0.57.

The panel exists to show why that reading is wrong. Aromatic ring count takes
three values across ten ligands - 2 for seven of them, 3 for two, 4 for one -
and the three ligands carrying more than two are exactly the three unadapted
ligands. The descriptor therefore reproduces arm membership perfectly, and
rho is measuring the arm split under another name. This is the test fig4b
asks every descriptor to pass and this one fails: spiro count places
lanabecestat, a clinical comparator that neither model generated, with the
rigid molecules, so it cannot be arm membership relabelled. Aromatic ring
count never crosses the arm boundary at all.

Atabecestat is the counterexample inside the tie. It carries two aromatic
rings, the same as every adapted ligand, yet it is the third most flexible
molecule in the set (1.792 A) - so within the seven-ligand tie the descriptor
orders nothing.

The seven tied points are drawn in one column with leader lines to their
labels rather than offset labels, for the reason given in fig4b: an offset
label pairs visually with the next point along and mislabels the panel.

Ligands are pooled across arms and no between-arm test is implied. Across the
full grid of 30 descriptor-behaviour tests nothing survives Benjamini-Hochberg
correction (best q = 0.347), so this is a mechanistic hypothesis supported at
n = 10, not an established quantitative relationship.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
d = pd.read_csv(os.path.join(S.DATA, "ligand_descriptors.csv"))
link = json.load(open(os.path.join(S.DATA, "chemistry_behaviour_link.json")))

# Pull rho / P from the frozen stats rather than retyping them.
_rmsd = next(b for b in link["results"] if b["behaviour"] == "internal_rmsd")
_ar = next(c for c in _rmsd["correlations"] if c["descriptor"] == "aromatic_rings")
RHO, PERM_P = _ar["rho"], _ar["perm_p"]
LOO = (_ar["loo_min"], _ar["loo_max"])

# The claim the panel makes, asserted against the data it plots.
assert _ar["sign_stable"], "aromatic rings is not sign-stable"
assert set(d.loc[d.aromatic_rings > 2, "arm"]) == {"unadapted"}, \
    "a non-unadapted ligand carries more than two aromatic rings"
assert (d.loc[d.arm == "unadapted", "aromatic_rings"] > 2).all(), \
    "an unadapted ligand carries only two aromatic rings"

YLIM = (0.5, 2.35)
XLIM = (1.05, 5.25)
LABEL_DX = 0.30          # label column offset from the tied point stack
MIN_DY = 0.105           # smallest gap two 6.9 pt labels can sit at, in data


def spread(ys, min_dy=MIN_DY, lo=YLIM[0] + 0.07, hi=YLIM[1] - 0.07):
    """1-D label de-overlap: keep order, open gaps to at least min_dy."""
    out = list(ys)
    for i in range(1, len(out)):                      # push up
        out[i] = max(out[i], out[i - 1] + min_dy)
    shift = max(0.0, out[-1] - hi)
    out = [y - shift for y in out]
    for i in range(len(out) - 2, -1, -1):             # push back down
        out[i] = min(out[i], out[i + 1] - min_dy)
    return [max(lo, y) for y in out]


fig, ax = plt.subplots(figsize=(4.3, 3.1))

# Every ligand above two aromatic rings is unadapted: say so as a region,
# not as a sentence the reader has to take on trust.
ax.axvspan(2.5, XLIM[1], color=S.ARM["unadapted"], alpha=0.055, zorder=0)
ax.text(3.12, 1.00,
        "every ligand above two aromatic\nrings is unadapted: the descriptor\n"
        "does not cross the arm boundary",
        fontsize=6.6, color=S.ARM["unadapted"], ha="left", va="top",
        linespacing=1.4, zorder=6)

for n_ar, grp in d.groupby("aromatic_rings"):
    grp = grp.sort_values("internal_rmsd")
    ax.scatter(np.full(len(grp), n_ar), grp.internal_rmsd, s=46,
               color=[S.colour(n) for n in grp.name], zorder=5,
               edgecolor=S.SURFACE, linewidth=0.8)
    if len(grp) > 2:
        # Seven-way tie: one label column, leader lines, true y kept.
        for (_, r), y_lab in zip(grp.iterrows(), spread(grp.internal_rmsd)):
            c = S.colour(r["name"])
            ax.plot([n_ar + 0.035, n_ar + LABEL_DX - 0.025],
                    [r.internal_rmsd, y_lab], color=c, lw=0.6, alpha=0.55,
                    zorder=3, solid_capstyle="round")
            ax.text(n_ar + LABEL_DX, y_lab, r["name"], fontsize=6.9, color=c,
                    ha="left", va="center", zorder=6)
    else:
        for _, r in grp.iterrows():
            ax.annotate(r["name"], (n_ar, r.internal_rmsd),
                        textcoords="offset points", xytext=(8, 0),
                        fontsize=6.9, color=S.colour(r["name"]),
                        ha="left", va="center", zorder=6)

# The counterexample inside the tie, named for the same reason verubecestat is
# named in fig4b: at n = 10 the exceptions belong on the panel.
ata = d[d.name == "atabecestat"].iloc[0]
ax.annotate("same aromatic\ncount as every\nadapted ligand,\nyet third most\nflexible",
            xy=(2.0, ata.internal_rmsd), xytext=(1.93, ata.internal_rmsd),
            fontsize=6.8, color=S.INK_SOFT, ha="right", va="center",
            linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8,
                            shrinkA=3, shrinkB=3))

ax.text(0.025, 0.955,
        f"ρ = +{RHO:.3f}\nP = {PERM_P:.4f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8,
        color=S.INK, linespacing=1.4)

ax.set_xlabel("Aromatic rings")
ax.set_ylabel("Ligand internal RMSD (Å)")
ax.set_xticks([2, 3, 4])
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
S.arm_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17),
             ncol=3, frameon=False, columnspacing=1.4,
             handlelength=1.4, handletextpad=0.5)
fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.26)
S.save(fig, "fig4d")

print(f"    rho = {RHO:+.3f}  exact P = {PERM_P:.4f}  "
      f"leave-one-out {LOO[0]:+.3f} to {LOO[1]:+.3f}")
print(f"    aromatic ring counts: "
      f"{dict(d.aromatic_rings.value_counts().sort_index())}")
for arm in ("adapted", "unadapted", "reference"):
    g = d[d.arm == arm]
    print(f"    {arm:10s} aromatic rings {sorted(g.aromatic_rings)}")
