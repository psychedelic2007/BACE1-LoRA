#!/usr/bin/env python3
"""Fig. 1a - the study pipeline, as a hand-inked isometric flow.

Drawn in the Colorfigures visual language: every solid is a real box with three
flat tone bands (light top, mid right face, dark left face) from one light
direction, a heavy ink silhouette with finer inner lines, warm paper, and a
soft blue cast shadow offset consistently. It is emitted as vector SVG (and
rasterised to PNG) rather than built as the skill's interactive isometric page,
because a journal panel has to carry exact counts as selectable vector text at
column width, which a draggable 3D object cannot do.

LAYOUT. The boxes are isometric solids but their positions are set in screen
space on a two-row grid, not by marching along the isometric axes. On a true
isometric lattice both axes travel rightward, so a second lane drifts diagonally
into the first; placing the solids on a screen grid keeps two parallel lanes
parallel while each solid still reads as three-dimensional.

NUMBERS. Every count is the one reported in the text, with its source:
  UniProt P56817, 2OHM chain A, redock 1.149 A          Methods 2.2, 2.7
  2,421 ChEMBL actives, val 303 / test 303              Methods 2.1
  811,008 / 127,421,184 params (0.64%), 1.205 -> 0.438  Methods 2.3, Results 3.1
  3 seeds x 2,000 attempts; 1,491 vs 1,268 unique valid Table 1
  screen 35.1% vs 52.6%; cohorts 496 and 500            Table 3, Methods 2.5
  200 parents per arm, Vina 1.2.7, exhaustiveness 32    Table 4, Methods 2.7
  8 systems x 3 replicates x 100 ns = 2.4 us            Methods 2.8
"""
from __future__ import annotations

import os

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

import panelstyle as S

S.apply_style()

PAPER = "#FBF7F0"
INK = "#15181C"
SHADOW = "#1B4C7A"
MUTED = "#6B7280"

# isometric unit vectors, in screen space
UX = np.array([0.866, -0.5])     # width  -> right and down
UY = np.array([0.866, 0.5])      # depth  -> right and up
UZ = np.array([0.0, 1.0])        # height -> up


def shade(col: str, k: float):
    c = np.array(mc.to_rgb(col))
    if k <= 1:
        return tuple(c * k)
    return tuple(c + (np.array(mc.to_rgb(PAPER)) - c) * min(1.0, k - 1.0))


def _hull(pts):
    """Indices of the convex hull, counter-clockwise (monotone chain).

    The silhouette of an isometric box is the hull of its eight projected
    vertices; computing it is safer than writing the hexagon out by hand,
    which is easy to get wrong and shows up as a notch in the outline.
    """
    idx = sorted(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))

    def half(seq):
        out = []
        for i in seq:
            while len(out) >= 2:
                (ax1, ay1), (ax2, ay2) = pts[out[-2]], pts[out[-1]]
                bx, by = pts[i]
                if (ax2 - ax1) * (by - ay1) - (ay2 - ay1) * (bx - ax1) <= 0:
                    out.pop()
                else:
                    break
            out.append(i)
        return out

    lower, upper = half(idx), half(reversed(idx))
    return lower[:-1] + upper[:-1]


def poly(ax, pts, face, lw=0.0, edge=None, z=3, alpha=1.0):
    ax.add_patch(Polygon(np.asarray(pts), closed=True, facecolor=face,
                         edgecolor=edge or "none", linewidth=lw, alpha=alpha,
                         joinstyle="round", zorder=z))


def isobox(ax, centre, w, d, h, col, z=4):
    """An isometric slab whose top face is centred on `centre` in screen space."""
    o = np.asarray(centre, float) - 0.5 * (w * UX + d * UY)
    top = [o, o + w * UX, o + w * UX + d * UY, o + d * UY]
    left = [o + d * UY, o + w * UX + d * UY,
            o + w * UX + d * UY - h * UZ, o + d * UY - h * UZ]
    right = [o + w * UX, o + w * UX + d * UY,
             o + w * UX + d * UY - h * UZ, o + w * UX - h * UZ]

    off = np.array([0.30, -0.34])
    poly(ax, [p + off - h * UZ for p in top], SHADOW, z=z - 1, alpha=0.13)

    poly(ax, left, shade(col, 0.66), z=z)          # dark band
    poly(ax, right, shade(col, 0.84), z=z)         # mid band
    poly(ax, top, shade(col, 1.16), z=z)           # light band
    for f in (left, right, top):
        poly(ax, f, "none", lw=0.7, edge=INK, z=z + 1)
    verts = np.array([o + a * w * UX + b * d * UY - c * h * UZ
                      for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    poly(ax, verts[_hull(verts)], "none", lw=1.9, edge=INK, z=z + 2)
    return np.asarray(centre, float)


def stage(ax, centre, col, title, sub, z=4, w=2.9, d=2.3, h=0.8):
    """Box with its name on the lit top face and its numbers below the solid."""
    c = isobox(ax, centre, w, d, h, col, z=z)
    ax.text(c[0], c[1], title, ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK, zorder=z + 4)
    if sub:
        bottom = c[1] - 0.5 * d * UY[1] - 0.5 * w * abs(UX[1]) - h - 0.22
        ax.text(c[0], bottom, sub, ha="center", va="top",
                fontsize=5.9, color=INK, zorder=z + 4, linespacing=1.45)
    return c


def arrow(ax, p0, p1, col=INK, rad=0.0, lw=1.6, z=30, shrink=(16, 16)):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10,
                                 lw=lw, color=col, zorder=z,
                                 shrinkA=shrink[0], shrinkB=shrink[1],
                                 connectionstyle=f"arc3,rad={rad}"))


fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.set_facecolor(PAPER)
fig.patch.set_facecolor(PAPER)

C_U, C_A = S.ARM["unadapted"], S.ARM["adapted"]
C_SHARED, C_CORPUS, C_MD = "#4B5563", S.ARM["corpus"], S.ARM["clinical"]

DX = 6.15                      # column pitch, screen x
ROW_U, ROW_A = 0.0, 5.0        # the two lanes, screen y
X0 = 0.0

target = stage(ax, (X0 - 6.3, (ROW_U + ROW_A) / 2), C_SHARED, "BACE1 target",
               "UniProt P56817\n2OHM chain A\nredock 1.149 Å", z=4)
corpus = stage(ax, (X0 - 0.4, ROW_A + 4.9), C_CORPUS, "ChEMBL BACE1 actives",
               "n = 2,421  (pAct ≥ 7)",
               z=4, w=4.2)

LANES = [(ROW_U, C_U, "unadapted"), (ROW_A, C_A, "adapted")]
mids: dict[tuple[int, int], np.ndarray] = {}
for li, (row, col, arm) in enumerate(LANES):
    cells = [
        ("DrugGPT", "GPT-2, 127.4 M\nno adapter" if arm == "unadapted"
         else "+ LoRA adapter\n0.64% of params"),
        ("Generate", "3 × 2,000 attempts\n"
         + ("1,491 unique" if arm == "unadapted" else "1,268 unique")),
        ("Screen", ("35.1% pass\n→ 496 molecules" if arm == "unadapted"
                    else "52.6% pass\n→ 500 molecules")),
        ("Dock", "200 parents\nVina, exh. 32"),
    ]
    for i, (t, s) in enumerate(cells):
        mids[(li, i)] = stage(ax, (X0 + i * DX, row), col, t, s,
                              z=4 + 2 * i, w=3.3, d=2.2)

md = stage(ax, (X0 + 4 * DX + 0.55, (ROW_U + ROW_A) / 2), C_MD,
           "Molecular dynamics",
           "top 3 per arm + 2 clinical\n8 × 3 × 100 ns = 2.4 µs",
           z=16, w=3.5, d=2.3)

arrow(ax, target, mids[(0, 0)], MUTED, rad=0.12, shrink=(18, 20))
arrow(ax, target, mids[(1, 0)], MUTED, rad=-0.12, shrink=(18, 20))
arrow(ax, corpus, mids[(1, 0)], C_CORPUS, rad=-0.14, lw=1.9, shrink=(18, 18))
ax.text(corpus[0] - 1.7, (corpus[1] + mids[(1, 0)][1]) / 2 + 0.2,
        "LoRA fine-tune",
        fontsize=7.1, color=C_CORPUS, ha="right", va="center",
        fontweight="bold", zorder=32)

for li, col in ((0, C_U), (1, C_A)):
    for i in range(3):
        arrow(ax, mids[(li, i)], mids[(li, i + 1)], col, shrink=(22, 22))
    arrow(ax, mids[(li, 3)], md, col, rad=0.13 if li == 0 else -0.13,
          shrink=(22, 20))

ax.annotate("the only difference\nbetween the two arms",
            xy=(mids[(1, 0)][0] + 1.0, mids[(1, 0)][1] + 1.25),
            xytext=(mids[(1, 0)][0] + 5.4, mids[(1, 0)][1] + 3.35),
            fontsize=6.9, color=C_A, ha="center", va="center", linespacing=1.35,
            zorder=34,
            arrowprops=dict(arrowstyle="-|>", color=C_A, lw=1.1,
                            mutation_scale=8,
                            connectionstyle="arc3,rad=-0.25"))

for row, col, name in ((ROW_U, C_U, "UNADAPTED"), (ROW_A, C_A, "ADAPTED")):
    ax.text(X0 - 11.0, row, name, fontsize=8.0, fontweight="bold",
            color=col, ha="left", va="center", rotation=90, zorder=34)

ax.text(X0 + 2.3 * DX, ROW_U - 4.15,
        "Planned primary docking endpoint withdrawn: the achiral subset held 8 and 10 molecules\n"
        "against a pre-specified minimum of 40 (Methods 2.5), so the docking analysis is descriptive.",
        fontsize=6.3, color=MUTED, ha="center", va="top", linespacing=1.5,
        zorder=34)

ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(X0 - 11.6, X0 + 4 * DX + 3.6)
ax.set_ylim(ROW_U - 5.5, ROW_A + 7.4)
S.save(fig, "fig1a")
