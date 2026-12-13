#!/usr/bin/env python3
"""Fig. 6b - the docked pose of every ligand carried into MD, one camera.

Ten tiles rendered by render_poses.py (VMD + Tachyon, headless) and composed
here with their labels. The camera, the cartoon crop, the dyad colouring and
the contact-residue selection are identical across tiles, so differences
between them are differences in the pose and not in the view.

These are the ten ligands the manuscript simulates, not the best-scoring
molecules in the cohort: amendment A2 withdrew the primary docking endpoint and
a ranked hit list would read as the superiority claim POLICY.md forbids.

Printed on each tile: the Vina score of the pose shown and the pose's distances
to the two catalytic aspartates, from bace1_md/md_manifest.json. Those
distances are a property of the DOCKED pose only. What happens to them over
100 ns is Figure 3, and for several of these ligands the answer is that the
contact does not hold - pre_0452 falls to 5.3% and 2.7% dyad occupancy in two
of its three replicates - so this panel should not be read as evidence of
binding.
"""
import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import panelstyle as S

S.apply_style()

meta = pd.read_csv(os.path.join(S.DATA, "pose_meta.csv")).set_index("ligand")
ORDER = S.LIGANDS
FINAL = S.FINAL

missing = [n for n in ORDER
           if not os.path.exists(os.path.join(FINAL, f"fig6b_{n}.png"))]
if missing:
    raise SystemExit(
        "fig6b needs the raytraced tiles, which make_all.py does NOT build "
        "because they need VMD. Run:\n"
        "    python render_poses.py --rot-x -20 --rot-y 35 --scale 0.085\n"
        f"missing: {', '.join(missing)}")

fig, axes = plt.subplots(2, 5, figsize=(9.0, 4.15))
for ax, name in zip(axes.ravel(), ORDER):
    img = plt.imread(os.path.join(FINAL, f"fig6b_{name}.png"))
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(S.GRID); sp.set_linewidth(0.8); sp.set_visible(True)
    ax.grid(False)

    r = meta.loc[name]
    arm = S.arm_of(name)
    ax.set_title(S.NICE[name], fontsize=8.2, color=S.ARM[arm], loc="center",
                 pad=3)
    ax.text(0.5, -0.045,
            f"Vina {r.vina:+.2f} kcal mol⁻¹".replace("-", "−"),
            transform=ax.transAxes, ha="center", va="top", fontsize=6.8,
            color=S.INK)
    ax.text(0.5, -0.145,
            f"Asp32 {r.asp32:.2f} Å\nAsp228 {r.asp228:.2f} Å",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.3,
            color=S.INK_SOFT, linespacing=1.45)

fig.legend(handles=[
    Line2D([], [], color="#A31F1F", lw=2.6, label="Catalytic dyad (Asp32, Asp228)"),
    Line2D([], [], color="#94999F", lw=1.6, label="Other contact residues (≤ 4 Å)"),
    Line2D([], [], color=S.ARM["adapted"], lw=2.6, label="Adapted ligand"),
    Line2D([], [], color=S.ARM["unadapted"], lw=2.6, label="Unadapted ligand"),
    Line2D([], [], color=S.ARM["clinical"], lw=2.6, label="Clinical comparator")],
    loc="lower center", ncol=3, fontsize=7.0, frameon=False,
    bbox_to_anchor=(0.5, -0.085))

fig.subplots_adjust(hspace=0.60, wspace=0.06, bottom=0.12)
S.save(fig, "fig6b")
print(f"    composed {len(ORDER)} tiles")
