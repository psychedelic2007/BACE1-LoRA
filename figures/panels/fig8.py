#!/usr/bin/env python3
"""Fig. 8 - the docked pose and contact residues of every ligand docked.

The same construction as fig6b (one camera, one cartoon crop, one contact
selection, so the tiles are comparable), extended in two ways:

  * all TEN docked ligands, so verubecestat and elenbecestat appear beside the
    eight originally carried into MD. All ten are now simulated, which is
    marked on their tiles - nothing in this panel implies otherwise.
  * every contact residue is named with its distance, not just the dyad.

Distances are the minimum heavy-atom separation between the pose and the
residue, at the 4.0 A convention used throughout, computed in
prep_poses_ext.py from the coordinates rather than read from a viewer.

Read the selection rule before the picture: each tile is the TOP-RANKED Vina
pose, not a pose chosen for dyad contact. Four of the ten place one aspartate
beyond 4.0 A, and those distances are printed rather than hidden; verubecestat
is the clearest case, its rank-1 pose reaching Asp228 at 3.29 A but Asp32 only
at 4.22 A. That is a statement about Vina's ranking, not about the protocol,
which reproduced the 8AP crystallographic pose to 1.149 A with all 20 poses
under 2.0 A (Extended Data Fig. 5). These are docked geometries: what survives
100 ns is Figure 3 and Figure 6b.
"""
import os
import textwrap

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import numpy as np

import panelstyle as S
import poselabels
import poseproj
import render_poses as RP

S.apply_style()

DYAD_RED = "#A31F1F"
ORDER = ["lora_0040", "lora_0117", "lora_0342",
         "pre_0080", "pre_0385", "pre_0452",
         "atabecestat", "lanabecestat", "verubecestat", "elenbecestat"]

meta = pd.read_csv(os.path.join(S.DATA, "pose_meta_ext.csv")).set_index("ligand")
cont = pd.read_csv(os.path.join(S.DATA, "pose_contacts_ext.csv"))

missing = [n for n in ORDER
           if not os.path.exists(os.path.join(S.FINAL, f"fig8_{n}.png"))]
if missing:
    raise SystemExit(
        "fig8 needs raytraced tiles, which make_all.py does NOT build because "
        "they need VMD. Run:\n"
        "    python prep_poses_ext.py\n"
        "    python render_poses.py --set ext --rot-x -20 --rot-y 35 "
        "--scale 0.085\n"
        f"missing: {', '.join(missing)}")

# the camera fig8/fig9 tiles were rendered with, and where 3D lands in pixels
CENTRE = 0.5 * (np.array([RP.centroid(RP.POSES / f"{n}.pdb")
                          for n in RP.LIGANDS_EXT]).mean(0) + RP.dyad_centroid())
ROT = RP.rot_matrix(-20.0, 35.0, 0.0)
SCALE = 0.085
CAL = poseproj.calibrate(CENTRE, ROT, SCALE)

fig, axes = plt.subplots(2, 5, figsize=(15.0, 10.0))
NB = "\u00a0"          # keeps "Phe108 3.1" from being split across lines

for ax, name in zip(axes.ravel(), ORDER):
    img = plt.imread(os.path.join(S.FINAL, f"fig8_{name}.png"))
    ax.imshow(img)
    poselabels.draw(ax, cont[cont.ligand == name], CAL, CENTRE,
                    ROT, SCALE, img.shape[1])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(S.GRID); sp.set_linewidth(0.8); sp.set_visible(True)
    ax.grid(False)

    r = meta.loc[name]
    arm = S.arm_of(name) if name in S.NICE else "clinical"
    ax.set_title(name, fontsize=10.5, color=S.ARM[arm], loc="center", pad=4)

    # Fixed offsets, so the same line sits at the same height on every tile
    # whether or not the ligand carries the "docked only" note.
    ax.text(0.5, -0.030,
            "" if bool(r.simulated) else "docked only \u2014 not simulated",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.8,
            style="italic", color=S.INK_MUTED)
    ax.text(0.5, -0.072,
            f"Vina {r.vina:+.2f} kcal mol\u207b\u00b9".replace("-", "\u2212"),
            transform=ax.transAxes, ha="center", va="top", fontsize=8.2,
            color=S.INK)

    bits, over = [], False
    for lab, d in (("Asp32", float(r.asp32)), ("Asp228", float(r.asp228))):
        mark = "*" if d > 4.0 else ""
        over = over or bool(mark)
        bits.append(f"{lab}{NB}{d:.2f}{NB}\u00c5{mark}")
    ax.text(0.5, -0.122, "    ".join(bits), transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8,
            color=DYAD_RED if over else S.INK,
            fontweight="bold" if over else "normal")

    others = (cont[(cont.ligand == name) & (~cont.resid.isin([32, 228]))]
              .sort_values("min_dist_A"))
    items = [f"{t.label}{NB}{t.min_dist_A:.1f}" for t in others.itertuples()]
    ax.text(0.5, -0.196,
            f"other contacts \u2264 4\u2009\u00c5  (n = {len(items)})",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.9,
            color=S.INK_SOFT)
    ax.text(0.5, -0.240,
            textwrap.fill("  \u00b7  ".join(items), 40,
                          break_long_words=False, break_on_hyphens=False),
            transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
            color=S.INK_SOFT, linespacing=1.55)

fig.legend(handles=[
    Line2D([], [], color=DYAD_RED, lw=2.6, label="Catalytic dyad (Asp32, Asp228)"),
    Line2D([], [], color="#94999F", lw=1.6, label="Other contact residues (≤ 4 Å)"),
    Line2D([], [], color=S.ARM["adapted"], lw=2.6, label="Adapted ligand"),
    Line2D([], [], color=S.ARM["unadapted"], lw=2.6, label="Unadapted ligand"),
    Line2D([], [], color=S.ARM["clinical"], lw=2.6, label="Clinical comparator")],
    loc="lower center", ncol=5, fontsize=8.4, frameon=False,
    bbox_to_anchor=(0.5, 0.082))

n_over = int((meta.asp32 > 4.0).sum() + (meta.asp228 > 4.0).sum())
fig.text(0.5, 0.058,
         "Each tile is the top-ranked Vina pose, not a pose selected for dyad "
         "contact; distances are minimum heavy-atom separations. "
         f"*{n_over} of 20 aspartate distances exceed 4 Å and are marked. "
         "The protocol reproduced the 8AP crystallographic pose to 1.149 Å "
         "(Extended Data Fig. 5). Docked geometry only — persistence over "
         "100 ns is Figure 6b.",
         ha="center", va="top", fontsize=7.4, color=S.INK_SOFT,
         wrap=True)

fig.subplots_adjust(hspace=0.56, wspace=0.06, bottom=0.245, top=0.962)
S.save(fig, "fig8")
print(f"    composed {len(ORDER)} tiles; "
      f"{int(meta.simulated.sum())} simulated, "
      f"{int((~meta.simulated).sum())} docked only; "
      f"{int((~meta.dyad_both).sum())} poses miss one aspartate")
