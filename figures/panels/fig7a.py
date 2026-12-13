#!/usr/bin/env python3
"""Fig. 7a - receptor free energy landscape on the joint PC1/PC2, by arm.

Built on the joint PCA of all 30 trajectories (prep_pca.py), so the three
panels share one set of axes and are directly comparable; a PCA fitted per
system would give each its own axes and the comparison would be meaningless.

The surface is the usual construction, G = -RT ln(P / Pmax) at 300 K, from the
2D histogram of frames on PC1/PC2 within each arm. Pmax is taken over the
POOLED set, not per arm, so the three panels share a zero and the colour scale
means the same thing in each.

Read this as a control, not a result. Extended Data Fig. 3 already reports the
receptor as indistinguishable across arms (backbone RMSD 1.38/1.38/1.49 A,
P = 1.000; flap RMSF P = 0.400). Overlapping basins here agree with that and
place the effect in the ligands. The panel is also underpowered as a test of
difference: three ligands per arm is three independent samples, so apparent
basin differences are as likely to be ligand identity as arm.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

import panelstyle as S

S.apply_style()

RT = 0.0019872041 * 300.0          # kcal/mol at 300 K
NBINS = 36          # ~6 frames/bin per arm; finer bins are noise
GMAX = 4.0                          # kcal/mol, ceiling for display

df = pd.read_csv(os.path.join(S.DATA, "pca_projection.csv"))
var = pd.read_csv(os.path.join(S.DATA, "pca_variance.csv"))
v1, v2 = 100 * var.variance_fraction[0], 100 * var.variance_fraction[1]

ARMS = ["unadapted", "adapted", "clinical"]
x, y = df.pc1.to_numpy(), df.pc2.to_numpy()
pad = 0.04 * (x.max() - x.min())
xe = np.linspace(x.min() - pad, x.max() + pad, NBINS + 1)
ye = np.linspace(y.min() - pad, y.max() + pad, NBINS + 1)

# One normalisation for all three panels: the densest bin anywhere.
dens = {}
for arm in ARMS:
    d = df[df.arm == arm]
    H, _, _ = np.histogram2d(d.pc1, d.pc2, bins=[xe, ye])
    # Light smoothing before the log: a sparsely occupied bin otherwise reads
    # as an isolated high-energy island rather than as absent sampling.
    H = gaussian_filter(H, sigma=1.1, mode="constant")
    dens[arm] = H / H.sum()
pmax = max(H.max() for H in dens.values())

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharex=True, sharey=True,
                         gridspec_kw=dict(wspace=0.10))
levels = np.linspace(0, GMAX, 17)
for ax, arm in zip(axes, ARMS):
    P = dens[arm]
    with np.errstate(divide="ignore"):
        G = -RT * np.log(P / pmax)
    G = np.clip(G, 0, GMAX)
    G[P < P.max() * 1e-4] = np.nan

    cf = ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]),
                     G.T, levels=levels, cmap="viridis_r", extend="max")
    ax.contour(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), G.T,
               levels=levels[::4], colors="white", linewidths=0.45)
    ax.set_title(S.LABEL[arm], fontsize=8.6, color=S.ARM[arm], loc="center")
    ax.set_xlabel(f"PC1 (Å, {v1:.1f}% of variance)", fontsize=8)
    ax.grid(False)
    ax.set_facecolor("#F4F4F6")

axes[0].set_ylabel(f"PC2 (Å, {v2:.1f}%)", fontsize=8)
cb = fig.colorbar(cf, ax=axes, fraction=0.030, pad=0.016)
cb.set_label("Free energy (kcal mol⁻¹)", fontsize=7.6)
cb.ax.tick_params(labelsize=7)

n = df.groupby("arm").size()
fig.text(0.0, -0.10,
         f"G = −RT ln(P/P_max) at 300 K, from the joint PCA of all 30 "
         f"trajectories (C-alpha, 10–100 ns, every 5th frame).\n"
         f"Frames per arm: {n['unadapted']}, {n['adapted']}, {n['clinical']}. "
         f"A control, not a result — three ligands per arm, so this cannot "
         f"separate arm from ligand identity.\n"
         f"PC1 and PC2 together carry only "
         f"{100*var.cumulative[1]:.1f}% of the variance (fig7b): there is no "
         f"dominant collective mode, so this projection is a slice of the "
         f"motion, not a reduced description of it.",
         ha="left", va="top", fontsize=6.9, color=S.INK_SOFT, linespacing=1.5)

S.save(fig, "fig7a")
print(f"    PC1 {v1:.1f}%  PC2 {v2:.1f}%   frames {len(df)}")
