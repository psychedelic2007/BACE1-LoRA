#!/usr/bin/env python3
"""Fig. 2d - the three Table 4 nulls of Section 3.2, drawn rather than quoted.

Section 3.2 reports ligand efficiency, heavy-atom count and the fraction of
stereoisomers engaging both catalytic aspartates as bare pairs of numbers -
"0.274 versus 0.277, P = 0.219" and so on - and no panel in the set rendered
them. fig2c prints its coefficients under the axes, which is a table in a
figure's position: the reader sees a scatter and has to read the caption to
learn the result.

This panel puts the claim in the geometry. Each row is one endpoint. On the
left are the two arm distributions, so the reader sees the data the test was
run on. On the right is the between-arm difference with its bootstrap 95%
confidence interval against a zero line, so "indistinguishable" is a bracket
that covers zero rather than a word. Cliff's delta is printed because it is the
unit-free statement of the same thing, and because two of these endpoints are
discrete enough that a median difference of exactly zero needs the effect size
beside it to be informative.

Honest limits, both visible on the panel. Heavy-atom count and dyad fraction
are coarse: their bootstrap intervals run to a whole atom and a quarter of the
isomer set because the median of a discrete variable moves in steps, not
because the estimate is tightly zero. And an interval covering zero is not
evidence of equivalence - no equivalence margin was pre-registered - so the
rows are labelled as failures to separate, not as demonstrated sameness.

Reads data/sec32_effects.csv and data/dock_parents.csv, both frozen by
prep_sec32.py, which self-checks every number here against Table 4.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()

eff = pd.read_csv(os.path.join(S.DATA, "sec32_effects.csv")).set_index("metric")
par = pd.read_csv(os.path.join(S.DATA, "dock_parents.csv"))
ARMS = (("pretrained", "unadapted"), ("lora", "adapted"))

# Endpoint, axis label, histogram bins, and the tick format for the raw axis.
ROWS = [
    ("le_median", "Ligand efficiency (kcal mol⁻¹ per heavy atom)",
     np.arange(0.16, 0.425, 0.012), "{:.3f}"),
    ("heavy_atoms", "Heavy atoms",
     np.arange(13.5, 44.5, 1.0), "{:.1f}"),
    ("dyad_both_frac", "Fraction of stereoisomers engaging both aspartates",
     np.arange(-0.05, 1.101, 0.1), "{:.2f}"),
]

fig, axes = plt.subplots(
    3, 2, figsize=(7, 5.0),
    gridspec_kw=dict(width_ratios=[1.62, 1.0], wspace=0.28, hspace=0.95))

for (metric, xlabel, bins, fmt), (axL, axR) in zip(ROWS, axes):
    r = eff.loc[metric]

    # ---- left: the distributions the test was actually run on ------------
    for src, arm in ARMS:
        v = par.loc[par.arm == src, metric].to_numpy(float)
        h, _ = np.histogram(v, bins=bins)
        h = 100.0 * h / h.sum()
        axL.stairs(h, bins, color=S.ARM[arm], lw=1.9, zorder=4)
        axL.stairs(h, bins, color=S.ARM[arm], alpha=0.16, fill=True, zorder=3)
        med = float(np.median(v))
        axL.plot([med], [-0.055 if arm == "unadapted" else -0.125],
                 marker="^", ms=6, lw=0, clip_on=False, color=S.ARM[arm],
                 transform=axL.get_xaxis_transform(), zorder=6)

    axL.set_xlabel(xlabel, fontsize=8.2)
    axL.set_ylabel("Parents (%)")
    axL.set_xlim(bins[0], bins[-1])
    axL.margins(y=0.18)
    axL.text(0.0, 1.03,
             f"medians {fmt.format(r.median_pretrained)} vs "
             f"{fmt.format(r.median_lora)}  ·  n = "
             f"{int(r.n_pretrained)} + {int(r.n_lora)} parents",
             transform=axL.transAxes, ha="left", va="bottom",
             fontsize=7.2, color=S.INK_SOFT)

    # ---- right: the difference and its interval, against zero ------------
    lo, hi, d = float(r.ci_lo), float(r.ci_hi), float(r["diff"])
    span = max(abs(lo), abs(hi), abs(d))
    lim = span * 1.65 if span > 0 else 1.0

    axR.fill_between([lo, hi], -0.46, 0.46, color=S.INK_MUTED,
                     alpha=0.12, lw=0, zorder=2)
    axR.vlines(0.0, -0.46, 0.46, color=S.INK, lw=1.3, zorder=5)
    axR.hlines(0.0, lo, hi, color=S.INK_SOFT, lw=2.6, zorder=6)
    for b in (lo, hi):                       # interval caps
        axR.vlines(b, -0.19, 0.19, color=S.INK_SOFT, lw=1.6, zorder=6)
    axR.plot([d], [0.0], marker="o", ms=8.5, lw=0, color=S.INK,
             markeredgecolor="white", markeredgewidth=1.1, zorder=8)

    axR.set_ylim(-1.0, 1.0)
    axR.set_xlim(-lim, lim)
    axR.set_yticks([])
    axR.grid(False)
    axR.spines["left"].set_visible(False)
    axR.set_xlabel("Adapted − unadapted" if metric != "le_median"
                   else "Adapted − unadapted (difference in medians)")
    axR.text(0.0, 1.03,
             f"Δ {r['diff']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
             .replace("-", "−"),
             transform=axR.transAxes, ha="left", va="bottom",
             fontsize=7.2, color=S.INK_SOFT)
    axR.text(0.5, 0.02,
             f"Cliff's δ = {r.cliffs_delta:+.3f}    P = {r.mw_p:.3f}"
             .replace("-", "−"),
             transform=axR.transAxes, ha="center", va="bottom",
             fontsize=7.6, color=S.INK)

# The interval for a discrete median moves in steps; say so where it bites.
axes[1][1].text(0.5, 0.97, "interval steps by whole atoms",
                transform=axes[1][1].transAxes, ha="center", va="top",
                fontsize=6.6, color=S.INK_MUTED)
axes[2][1].text(0.5, 0.97, "interval steps by whole isomers",
                transform=axes[2][1].transAxes, ha="center", va="top",
                fontsize=6.6, color=S.INK_MUTED)

axes[0][0].legend(
    handles=[Line2D([], [], color=S.ARM[a], lw=2.2, label=S.LABEL[a])
             for a in ("unadapted", "adapted")],
    loc="upper left", handlelength=1.5, fontsize=7.6)

fig.text(0.0, -0.025,
         "Each interval covers zero, so no endpoint separates the arms. "
         "These are failures to separate, not demonstrated equivalence: "
         "no equivalence margin was pre-registered.",
         ha="left", va="top", fontsize=7.0, color=S.INK_SOFT)

S.save(fig, "fig2d")
for m, r in eff.iterrows():
    print(f"    {m:16s} {r['diff']:+.4f}  [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
          f"  δ = {r.cliffs_delta:+.4f}  P = {r.mw_p:.4f}")
