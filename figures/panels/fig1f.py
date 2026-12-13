#!/usr/bin/env python3
"""Fig. 1f - where the two arms sit in chemical space, against the corpus.

The space is the one Section 3.1 measures its shifts in: the nine numeric
descriptors of Table 2, standardised on the pooled set so no group defines the
scale, projected onto the first two principal components. Points are raw
pre-screen output, all three seeds pooled, against all 2,421 corpus molecules.
Contours enclose 50% and 90% of each group.

WHAT THE PANEL SUPPORTS, AND WHAT IT DOES NOT. The displacement is large and
unambiguous: the adapted cloud sits on top of the corpus cloud, and its
centroid is 71% closer to the corpus centroid than the unadapted centroid is.
The narrowing is NOT a narrowing of descriptor range -- the adapted arm's
spread about its own centroid is 2.58 against 2.53 unadapted, i.e. unchanged.
Adaptation moved the distribution; it did not shrink it in this space. The
narrowing Section 3.1 refers to is structural, and is quantified on the panel
by the two measures that do show it: mean pairwise ECFP4 similarity rises from
0.17 to 0.22 (a more self-similar, less wide-ranging set) and unique scaffolds
per 1,000 molecules fall from 549 to 450. Both are printed rather than left to
the eye, because a scatter cannot be read for density.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

import panelstyle as S

S.apply_style()
pca = pd.read_csv(os.path.join(S.DATA, "chemspace_pca.csv"))
st = json.load(open(os.path.join(S.DATA, "chemspace_stats.json")))
rng = np.random.default_rng(0)

GROUPS = [("unadapted", "unadapted"), ("adapted", "adapted"), ("corpus", "corpus")]
LAB = {"unadapted": "Unadapted", "adapted": "Adapted (LoRA)",
       "corpus": "ChEMBL BACE1 actives"}

fig, ax = plt.subplots(figsize=(4.8, 4.3))

# Frame on the bulk; a handful of very large molecules sit far out on PC1/PC2
# and would otherwise compress everything into a corner. The count left outside
# is printed, so nothing is hidden.
XL = np.percentile(pca.PC1, [0.2, 98.8])
YL = np.percentile(pca.PC2, [0.4, 99.0])
XL = (XL[0] - 0.4, XL[1] + 0.4)
YL = (YL[0] - 0.4, YL[1] + 0.4)
outside = int(((pca.PC1 < XL[0]) | (pca.PC1 > XL[1]) |
               (pca.PC2 < YL[0]) | (pca.PC2 > YL[1])).sum())

for key, arm in GROUPS:
    d = pca[pca.group == key]
    xy = d[["PC1", "PC2"]].to_numpy().T
    ax.scatter(xy[0], xy[1], s=2.6, color=S.ARM[arm], alpha=0.085,
               linewidths=0, zorder=2, rasterized=True)

# Contours from a fixed subsample, so the panel rebuilds identically.
for key, arm in GROUPS:
    d = pca[pca.group == key]
    take = rng.choice(len(d), size=min(2500, len(d)), replace=False)
    xy = d[["PC1", "PC2"]].to_numpy()[take].T
    kde = gaussian_kde(xy)
    dens = kde(xy)
    levels = [np.percentile(dens, 10), np.percentile(dens, 50)]   # 90%, 50%
    gx, gy = np.mgrid[XL[0]:XL[1]:200j, YL[0]:YL[1]:200j]
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contour(gx, gy, zz, levels=sorted(levels), colors=S.ARM[arm],
               linewidths=(1.0, 1.9), zorder=5)

# Centroids, and the move the adapter produced.
cents = {k: pca[pca.group == k][["PC1", "PC2"]].mean().to_numpy()
         for k, _ in GROUPS}
ax.annotate("", xy=cents["adapted"], xytext=cents["unadapted"],
            arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.6,
                            shrinkA=8, shrinkB=10, mutation_scale=13), zorder=7)
# The corpus centroid is drawn as a ring so that the adapted centroid, which
# lands almost on top of it, stays visible inside.
ax.scatter(*cents["corpus"], s=200, marker="o", facecolor="none",
           edgecolor=S.ARM["corpus"], linewidth=2.2, zorder=8)
for key in ("unadapted", "adapted"):
    ax.scatter(*cents[key], s=85, marker="X", color=S.ARM[key],
               edgecolor=S.SURFACE, linewidth=1.3, zorder=9)

ax.set_xlim(*XL)
ax.set_ylim(*YL)
ax.set_xlabel(f"PC1 ({100*st['evr'][0]:.0f}% of variance)")
ax.set_ylabel(f"PC2 ({100*st['evr'][1]:.0f}% of variance)")
ax.set_title("Nine standardised descriptors of Table 2", fontsize=8.5,
             color=S.INK_SOFT, fontweight="normal", pad=6)

g = st["groups"]
foot = (f"Centroid to corpus: {g['unadapted']['to_corpus']:.2f} → "
        f"{g['adapted']['to_corpus']:.2f}  (−{st['approach_pct']:.0f}%)\n"
        f"Mean pairwise ECFP4 T: {g['unadapted']['internal_diversity']:.2f} → "
        f"{g['adapted']['internal_diversity']:.2f}  "
        f"(corpus {g['corpus']['internal_diversity']:.2f})\n"
        f"Unique scaffolds per 1,000: "
        f"{1000*g['unadapted']['scaffolds_per_molecule']:.0f} → "
        f"{1000*g['adapted']['scaffolds_per_molecule']:.0f}\n"
        f"Spread about own centroid: {g['unadapted']['spread']:.2f} → "
        f"{g['adapted']['spread']:.2f}  (unchanged)")
foot += (f"\nContours enclose 50% and 90%; {outside} of {len(pca):,} molecules "
         f"lie outside the frame")
print(f"    {outside} of {len(pca)} points fall outside the drawn frame")
ax.text(0.015, -0.175, foot, transform=ax.transAxes, ha="left", va="top",
        fontsize=6.8, color=S.INK, linespacing=1.55)

ax.legend(handles=[Line2D([], [], color=S.ARM[a], lw=2.0, label=LAB[k])
                   for k, a in GROUPS],
          loc="upper left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.5,
          labelspacing=0.3)
ax.grid(visible=True)
ax.set_axisbelow(True)

fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.30)
S.save(fig, "fig1f")

print(f"    PC1 {st['evr'][0]:.1%}  PC2 {st['evr'][1]:.1%}")
for k in ("unadapted", "adapted", "corpus"):
    q = st["groups"][k]
    print(f"    {k:10s} n={q['n']:5d}  spread {q['spread']:.3f}"
          f"  to_corpus {q['to_corpus']:.3f}"
          f"  pairwiseT {q['internal_diversity']:.4f}")
print("    top PC1 loadings:",
      sorted(st["loadings"].items(), key=lambda kv: -abs(kv[1][0]))[:3])
print("    top PC2 loadings:",
      sorted(st["loadings"].items(), key=lambda kv: -abs(kv[1][1]))[:3])
