#!/usr/bin/env python3
"""Draw residue labels onto a rendered pose tile.

The printed list under a tile says which residues a pose contacts but not
which stick is which. This puts the name on the structure, at the pixel the
contacting atom actually projects to (poseproj calibrates that mapping against
VMD's own camera, to 0.05 px), with a leader line back to the atom.

Labels are nudged apart rather than drawn where they fall: a short outward
offset from the tile centre, then a few relaxation passes that push
overlapping boxes apart while a spring holds each one near its anchor. The
leader line keeps the association honest once a label has moved.
"""
from __future__ import annotations

import numpy as np
import matplotlib.patheffects as pe

DYAD_RED = "#A31F1F"


def _relax(xy, anchors, w, h, img_px, n_iter=900, pad=5.0, margin=6.0):
    """Push overlapping label boxes apart, held near their anchors.

    The spring to the anchor runs only in the first third of the passes: left
    on, it keeps dragging labels back into the pile it just resolved. After
    that the boxes separate freely and the leader lines carry the association.
    """
    xy = xy.astype(float).copy()
    for it in range(n_iter):
        moved = False
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                dx = xy[j, 0] - xy[i, 0]
                dy = xy[j, 1] - xy[i, 1]
                ox = (w[i] + w[j]) / 2 + pad - abs(dx)
                oy = (h[i] + h[j]) / 2 + pad - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy < ox:                      # separate vertically
                        s_ = np.sign(dy) if dy else 1.0
                        xy[i, 1] -= s_ * oy * 0.52
                        xy[j, 1] += s_ * oy * 0.52
                    else:
                        s_ = np.sign(dx) if dx else 1.0
                        xy[i, 0] -= s_ * ox * 0.52
                        xy[j, 0] += s_ * ox * 0.52
        if it < n_iter // 3:
            xy += (anchors - xy) * 0.010
        xy[:, 0] = np.clip(xy[:, 0], margin + w / 2, img_px - margin - w / 2)
        xy[:, 1] = np.clip(xy[:, 1], margin + h / 2, img_px - margin - h / 2)
        if not moved and it > n_iter // 3:
            break
    return xy


def draw(ax, rows, cal, centre, rot, scale, img_px,
         fontsize=5.2, offset=62.0, colour="#3C4044"):
    """rows: DataFrame with label, ax, ay, az, resid. Returns n drawn.

    Label boxes are MEASURED, not estimated: the texts are created, the figure
    is drawn once so matplotlib can report each one's extent, and only then are
    they relaxed apart. Estimating the width from the character count was not
    good enough - bold dyad labels overflowed it and kept overlapping.
    """
    from poseproj import project

    if len(rows) == 0:
        return 0
    xyz = rows[["ax", "ay", "az"]].to_numpy(float)
    pix = project(xyz, cal, centre, rot, scale)

    k = img_px / float(cal["res"][0])      # calibration px -> tile px
    pix = pix * k
    mid = np.array([cal["cx"], cal["cy"]]) * k

    v = pix - mid
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    norm[norm < 1e-6] = 1.0
    lab = pix + (v / norm) * offset * k

    texts = []
    for (lx, ly), t, rid in zip(lab, rows["label"], rows["resid"]):
        is_dyad = int(rid) in (32, 228)
        texts.append(ax.text(
            lx, ly, t, fontsize=fontsize, ha="center", va="center",
            color=DYAD_RED if is_dyad else colour, zorder=4,
            fontweight="bold" if is_dyad else "normal",
            path_effects=[pe.withStroke(linewidth=1.5, foreground="white")]))

    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    w, h = [], []
    for t in texts:
        bb = t.get_window_extent(renderer=rend)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        w.append(abs(x1 - x0)); h.append(abs(y1 - y0))
    w, h = np.asarray(w, float), np.asarray(h, float)

    lab = _relax(lab, pix.copy(), w, h, img_px)

    for t, (lx, ly), (px, py) in zip(texts, lab, pix):
        t.set_position((lx, ly))
        ax.plot([px, lx], [py, ly], lw=0.32 * k, color="#B6BBC1",
                zorder=3, solid_capstyle="round")
    return len(texts)
