#!/usr/bin/env python3
"""Extended Data Fig. 6 - the chemical-space claim without a projection.

Fig. 1f shows where the arms sit using a principal-component projection of the
descriptor space. A projection can always be accused of making the point it was
chosen to make, so this panel tests the same two claims on raw ECFP4
fingerprints, where no projection is involved.

(left)  How close each generated molecule gets to the corpus: the distribution
        of nearest-neighbour Tanimoto similarity against all 2,421 ChEMBL
        BACE1 actives, one value per molecule. The adapted distribution is
        displaced bodily upward (median 0.65 -> 0.79), which is the
        "substantially the region occupied by experimentally tested ligands"
        half of the claim.

        The bar at T = 1.0 is taller than the axis and is labelled rather than
        drawn to scale. It is NOT the duplicate rate. ECFP4 as computed here
        ignores stereochemistry, so a generated molecule that differs from a
        corpus molecule only in its stereocentres scores 1.0 while being a
        different molecule and counting as novel. That is why the adapted arm,
        which carries twice as many unassigned centres, has a larger spike
        (21.8%) than its non-novel fraction (18.3%, Table 1) while the
        unadapted arm has a smaller one (15.2% against 15.8%). Novelty is
        reported on exact structures in Table 1 and Fig. 1d; this axis is a
        similarity measure only.

(right) How wide each set is: mean pairwise Tanimoto within the set, and unique
        Bemis-Murcko scaffolds per 1,000 molecules. Both say the adapted set
        covers less ground, and this is the sense in which the adapted model
        explores a narrower region. It is worth being explicit that the
        descriptor-space spread does NOT narrow (Fig. 1f, 2.54 -> 2.58): the
        narrowing is structural, not a contraction of property ranges.

Neither measure can be read as evidence of activity. A molecule close to a
known active in fingerprint space is not thereby an inhibitor.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()
nn = pd.read_csv(os.path.join(S.DATA, "nn_tanimoto.csv"))
st = json.load(open(os.path.join(S.DATA, "chemspace_stats.json")))
g = st["groups"]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                               gridspec_kw=dict(width_ratios=[1.45, 1.0]))

# ---- left: nearest-neighbour similarity to the corpus
bins = np.linspace(0.25, 1.0, 46)
for key, arm in (("unadapted", "unadapted"), ("adapted", "adapted")):
    v = nn.loc[nn.group == key, "nn_tanimoto"].to_numpy()
    axL.hist(v, bins=bins, density=True, histtype="stepfilled",
             color=S.ARM[arm], alpha=0.16, lw=0, zorder=2)
    axL.hist(v, bins=bins, density=True, histtype="step",
             color=S.ARM[arm], lw=1.7, zorder=4)
    axL.axvline(np.median(v), color=S.ARM[arm], lw=1.2, ls=(0, (3, 2)), zorder=5)
    axL.text(np.median(v), 1.015, f"{np.median(v):.2f}", ha="center", va="bottom",
             fontsize=7.5, color=S.ARM[arm], fontweight="bold",
             transform=axL.get_xaxis_transform())
# The T = 1.0 bar is ~3x the rest of the distribution and would flatten it.
# Scale the axis to the body and label the spike instead of drawing it.
body = []
spike = {}
for key in ("unadapted", "adapted"):
    v = nn.loc[nn.group == key, "nn_tanimoto"].to_numpy()
    h, _ = np.histogram(v, bins=bins, density=True)
    body.append(h[:-1].max())
    spike[key] = 100.0 * float((v >= 0.99999).mean())
axL.set_xlabel("Nearest-neighbour Tanimoto to the ChEMBL corpus (ECFP4)")
axL.set_ylabel("Density")
axL.set_xlim(0.25, 1.02)
axL.set_ylim(0, max(body) * 1.38)
axL.annotate(f"T = 1.0 (ECFP4 ignores\nstereochemistry):\n"
             f"{spike['unadapted']:.1f}% / {spike['adapted']:.1f}%",
             xy=(0.995, max(body) * 1.05), xytext=(0.90, max(body) * 1.33),
             ha="right", va="top", fontsize=6.4, color=S.INK_SOFT,
             linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=S.SURFACE,
                       edgecolor="none", alpha=0.9),
             arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.8))
axL.grid(axis="x", visible=False)
axL.set_axisbelow(True)
axL.legend(handles=[Line2D([], [], color=S.ARM[a], lw=1.8, label=S.LABEL[a])
                    for a in ("unadapted", "adapted")],
           loc="upper left", handlelength=1.4)
axL.set_title("Closer to the corpus", fontsize=8.5, pad=12)

# ---- right: how much ground each set covers
METRICS = [("internal_diversity", "Mean pairwise\nTanimoto", 1.0, "{:.3f}"),
           ("scaffolds_per_molecule", "Unique scaffolds\nper 1,000", 1000.0, "{:.0f}")]
KEYS = [("unadapted", "unadapted"), ("adapted", "adapted"), ("corpus", "corpus")]
w = 0.26
for i, (col, lab, scale, fmt) in enumerate(METRICS):
    vals = {}
    for j, (key, arm) in enumerate(KEYS):
        if col not in g[key]:
            continue                      # corpus has no scaffold-per-1000 entry
        v = g[key][col] * scale
        vals[key] = v
        x = i + (j - 1) * w
        # Normalise each metric to its unadapted value so both fit one axis.
        axR.bar(x, v / (g["unadapted"][col] * scale), w * 0.92,
                color=S.ARM[arm], zorder=3)
        axR.text(x, v / (g["unadapted"][col] * scale) + 0.02, fmt.format(v),
                 ha="center", va="bottom", fontsize=7, color=S.INK)
axR.axhline(1.0, color=S.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=4)
axR.set_xticks(range(len(METRICS)), [lab for _, lab, _, _ in METRICS], fontsize=8)
axR.set_ylabel("Relative to unadapted")
axR.set_ylim(0, 1.45)
axR.grid(axis="x", visible=False)
axR.set_axisbelow(True)
axR.set_title("Covering less ground", fontsize=8.5, pad=12)
axR.text(0.5, -0.46, "Higher pairwise similarity and fewer scaffolds both mean\n"
         "a narrower set. Descriptor-range spread is unchanged (Fig. 1f).",
         transform=axR.transAxes, ha="center", va="top", fontsize=6.6,
         color=S.INK_SOFT, linespacing=1.5)

fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.30, wspace=0.33)
S.save(fig, "figS6")

for key in ("unadapted", "adapted", "corpus"):
    q = g[key]
    print(f"    {key:10s} pairwiseT {q['internal_diversity']:.4f}"
          f"   NN-T median {q.get('nn_to_corpus_median', float('nan')):.3f}"
          f"   scaffolds/1000 "
          f"{1000*q['scaffolds_per_molecule']:.0f}" if "scaffolds_per_molecule"
          in q else f"    {key:10s} pairwiseT {q['internal_diversity']:.4f}")
