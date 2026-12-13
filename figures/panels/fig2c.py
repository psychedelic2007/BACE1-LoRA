#!/usr/bin/env python3
"""Fig. 2c - the docking null survives a size match, with the caveat shown.

Vina score is extensive in heavy-atom count, so an arm difference of zero in
raw score could in principle be a cancellation between a real binding
difference and a size difference. Section 3.2 answers that with a linear model,
parent-median score on heavy atoms and arm. This panel is that model.

The earlier version of this panel printed the fitted coefficients as four lines
of text under the axes, which made it a table in a figure's position: the
scatter showed that score tracks size, and the reader had to read the caption
to learn the actual result, that the arm term is null. The coefficients are now
drawn as estimates with 95% intervals against a zero line, so "the size term
separates and the arm term does not" is something the reader sees.

The terms do not share units - the arm term is an offset in kcal mol-1 and the
size terms are slopes in kcal mol-1 per heavy atom - so they are drawn on two
axes rather than forced onto one. Each carries its own zero.

The arm x size interaction is nominally significant (-0.029 +- 0.015,
P = 0.047), so the two arms do NOT share a slope and the single arm coefficient
is an average over a size-dependent effect. The within-arm fits are therefore
drawn separately rather than as one pooled fit with an offset, and the
interaction is given its own row. Section 3.2 quotes the arm and size terms
only.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()
par = pd.read_csv(os.path.join(S.DATA, "dock_parents.csv"))
st = json.load(open(os.path.join(S.DATA, "sec32_stats.json")))
t = st["model"]
HA0 = st["mean_heavy_atoms"]

fig = plt.figure(figsize=(4.9, 4.9))
gs = fig.add_gridspec(2, 2, height_ratios=[2.45, 1.0], width_ratios=[1.0, 1.0],
                      hspace=0.70, wspace=0.42)
ax = fig.add_subplot(gs[0, :])

gen = par.query("arm in ['pretrained','lora']")
xs = np.linspace(gen.heavy_atoms.min(), gen.heavy_atoms.max(), 60)

for src, arm in (("pretrained", "unadapted"), ("lora", "adapted")):
    d = par[par.arm == src]
    ax.scatter(d.heavy_atoms, d.vina_median, s=11, color=S.ARM[arm],
               alpha=0.34, linewidths=0, zorder=3)
    # Within-arm least squares, the same fit the interaction term describes.
    b, a = np.polyfit(d.heavy_atoms, d.vina_median, 1)
    ax.plot(xs, a + b * xs, color=S.ARM[arm], lw=2.0, zorder=5)
    ax.text(0.015, 0.035 if src == "lora" else 0.105,
            f"{S.LABEL[arm]}: {b:+.3f} kcal mol⁻¹ per heavy atom"
            .replace("-", "−"),
            transform=ax.transAxes, fontsize=6.9, color=S.ARM[arm],
            ha="left", va="bottom")

ax.axvline(HA0, color=S.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=2)
ax.text(HA0, 1.01, f"pooled mean, {HA0:.0f} heavy atoms",
        transform=ax.get_xaxis_transform(), ha="center", va="bottom",
        fontsize=6.8, color=S.INK_SOFT)

ax.set_xlabel("Heavy atoms")
ax.set_ylabel("Parent-median Vina score (kcal mol⁻¹)")
ax.invert_yaxis()                    # more negative is a better Vina score
ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], color=S.ARM[a], lw=2.0, label=S.LABEL[a])
                   for a in ("unadapted", "adapted")],
          loc="upper right", handlelength=1.5)


# ------------------------------------------------- the model, drawn not typed
def coef_axis(gcell, terms, xlabel, title):
    """Estimates with 95% intervals against zero, one row per model term."""
    cax = fig.add_subplot(gcell)
    ys = np.arange(len(terms))[::-1]
    reach = 0.0
    for y, (key, label) in zip(ys, terms):
        e, se = t[key]["estimate"], t[key]["std_error"]
        lo, hi = e - 1.96 * se, e + 1.96 * se
        reach = max(reach, abs(lo), abs(hi))
        covers = lo <= 0.0 <= hi
        cax.hlines(y, lo, hi, color=S.INK_SOFT, lw=2.4, zorder=5)
        for b in (lo, hi):
            cax.vlines(b, y - 0.17, y + 0.17, color=S.INK_SOFT, lw=1.5,
                       zorder=5)
        cax.plot([e], [y], marker="o", ms=7.5, lw=0,
                 color="white" if covers else S.INK,
                 markeredgecolor=S.INK, markeredgewidth=1.6, zorder=7)
        est = f"{e:+.3f} ± {se:.3f}".replace("-", "\u2212")
        pv = (f"P = {t[key]['p']:.3f}" if t[key]["p"] >= 1e-3
              else f"P = {t[key]['p']:.1e}")
        cax.text(0.02, y + 0.33, f"{est}   {pv}",
                 transform=cax.get_yaxis_transform(), ha="left", va="bottom",
                 fontsize=6.4, color=S.INK_SOFT)

    cax.axvline(0.0, color=S.INK, lw=1.2, zorder=4)
    cax.set_yticks(ys, [lbl for _, lbl in terms], fontsize=7.4)
    cax.set_ylim(-0.80, len(terms) - 0.18)
    cax.set_xlim(-reach * 1.55, reach * 1.55)
    cax.set_xlabel(xlabel, fontsize=7.4)
    cax.set_title(title, fontsize=7.6, pad=4)
    cax.tick_params(axis="x", labelsize=7)
    cax.grid(False)
    cax.spines["left"].set_visible(False)
    return cax


coef_axis(gs[1, 0],
          [("heavy_atoms_centred", "Heavy atoms"),
           ("heavy_x_arm_interaction", "Arm × heavy atoms")],
          "kcal mol⁻¹ per heavy atom".replace("-", "−"),
          "Slope terms")

coef_axis(gs[1, 1],
          [("arm_lora", f"Arm, at {HA0:.0f}\nheavy atoms")],
          "kcal mol⁻¹".replace("-", "−"),
          "Size-matched arm effect")

fig.text(0.0, 0.015,
         f"n = {st['model_n']} parents, R² = {st['model_r2']:.3f}.  Open "
         f"marker: 95% interval covers zero.  The arm × size interaction "
         f"excludes zero,\nso the arms do not share a slope and the single "
         f"arm term is an average over a size-dependent effect.",
         ha="left", va="top", fontsize=6.6, color=S.INK_SOFT,
         linespacing=1.5)

S.save(fig, "fig2c")

for k, v in t.items():
    print(f"    {k:26s} {v['estimate']:+.4f} ± {v['std_error']:.4f}"
          f"   t = {v['t']:+.3f}   P = {v['p']:.4g}")
