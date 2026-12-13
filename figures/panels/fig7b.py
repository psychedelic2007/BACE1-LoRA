#!/usr/bin/env python3
"""Fig. 7b - the PCA spectrum, which is the reason fig7a must be read carefully.

A free energy landscape on PC1/PC2 is only a reduced description of the
dynamics when the first two components carry most of the variance. Here they
do not. The spectrum is close to flat: PC1 takes 4.2%, PC1-2 together 8.3%, and
50 components are needed to reach 64%.

That is itself the finding, and it agrees with Extended Data Fig. 3. A protein
with a hinge, a domain closure or a flap that swings between resolved states
has a steep first eigenvalue. BACE1 here has none: across all 30 trajectories
the receptor fluctuates without a dominant concerted mode, which is what
'the effect is in the ligands, not the receptor' looks like in the covariance.

The right panel places each of the 30 replicates at its mean position on
PC1/PC2. The arm means coincide and the replicate scatter within an arm exceeds
the separation between arms, so the flatness is not hiding an arm split in the
leading components.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import panelstyle as S

S.apply_style()

var = pd.read_csv(os.path.join(S.DATA, "pca_variance.csv"))
proj = pd.read_csv(os.path.join(S.DATA, "pca_projection.csv"))
NSHOW = 20

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                              gridspec_kw=dict(wspace=0.46))

pcs = np.arange(1, NSHOW + 1)
ax.bar(pcs, 100 * var.variance_fraction[:NSHOW], 0.72,
       color=S.INK_MUTED, zorder=3)
ax.set_xlabel("Principal component")
ax.set_ylabel("Variance explained (%)")
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_ylim(0, 6.0)

axc = ax.twinx()
axc.plot(pcs, 100 * var.cumulative[:NSHOW], color=S.INK, lw=1.8, zorder=5)
axc.set_ylabel("Cumulative (%)", fontsize=8)
axc.set_ylim(0, 100)
axc.grid(False)

ax.text(0.97, 0.95,
        f"PC1 {100*var.variance_fraction[0]:.1f}%\n"
        f"PC1–2 {100*var.cumulative[1]:.1f}%\n"
        f"PC1–10 {100*var.cumulative[9]:.1f}%\n"
        f"PC1–50 {100*var.cumulative[49]:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
        color=S.INK, linespacing=1.5)
ax.set_title("No dominant collective mode", fontsize=8.6)

# ---- per-replicate spread on PC1/PC2, to show the arms are not displaced --
for arm in ("unadapted", "adapted", "clinical"):
    d = proj[proj.arm == arm]
    cen = d.groupby(["system", "replicate"])[["pc1", "pc2"]].mean()
    ax2.scatter(cen.pc1, cen.pc2, s=34, color=S.ARM[arm], alpha=0.85,
                linewidths=0, zorder=4, label=S.LABEL[arm])
    ax2.scatter([d.pc1.mean()], [d.pc2.mean()], s=150, marker="X",
                color=S.ARM[arm], edgecolor="white", linewidths=1.3, zorder=6)

ax2.axhline(0, color=S.GRID, lw=0.9, zorder=1)
ax2.axvline(0, color=S.GRID, lw=0.9, zorder=1)
ax2.set_xlabel("PC1 (Å)")
ax2.set_ylabel("PC2 (Å)")
ax2.set_title("Replicate centroids (X = arm mean)", fontsize=8.6)
ax2.legend(fontsize=7.0, loc="best", handletextpad=0.3)

fig.text(0.0, -0.08,
         "Left: the eigenvalue spectrum of the joint PCA. Right: each of the "
         "30 replicates placed by its mean position on PC1/PC2.\n"
         "The arm means sit on top of one another and the replicate scatter "
         "within an arm is larger than the separation between arms, so the "
         "receptor\nis not displaced by arm — the same conclusion Extended "
         "Data Fig. 3 reaches from RMSD and RMSF.",
         ha="left", va="top", fontsize=6.9, color=S.INK_SOFT, linespacing=1.5)

S.save(fig, "fig7b")
d = proj.groupby("arm")[["pc1", "pc2"]].mean()
print("    arm means on PC1/PC2:")
print(d.round(2).to_string())
