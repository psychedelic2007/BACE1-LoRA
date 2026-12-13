#!/usr/bin/env python3
"""Fig. 3d - occupancy by quarter of the retained window.

The retained 10-100 ns window split into four 22.5 ns quarters, one line per
ligand, coloured by arm. The adapted arm is essentially flat across the full
window (mean drift -2.8 percentage points) while the unadapted (-13.5) and
clinical (-11.7) arms decay, which is why extending the trajectories from 50 to
100 ns widened the arm gap rather than narrowing it.

Shown descriptively, and the panel is drawn so that the reader can see why: as
a per-ligand test the drift does not separate the arms (P = 1.000, Cliff's
delta = +0.111), because lora_0342 drifts -8.9 points and pre_0080 gains +5.3.
Those two lines are the reason the claim is about the arm means and not about a
test.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
q = pd.read_csv(os.path.join(S.DATA, "md_quartiles.csv"))

# ligand mean per quarter, over the three replicates
m = (q.groupby(["system", "arm", "from_ns", "to_ns"], as_index=False)
       .occ.mean().sort_values(["system", "from_ns"]))
mid = sorted(m.from_ns.unique())
xs = np.arange(1, 5)

fig, ax = plt.subplots(figsize=(3.9, 2.9))
ends = []
for s in S.LIGANDS:
    d = m[m.system == s].sort_values("from_ns")
    ax.plot(xs, d.occ, color=S.colour(s), lw=1.6, marker="o", ms=4,
            alpha=0.95, zorder=4)
    ends.append((float(d.occ.iloc[-1]),
                 f"{s}  {float(d.occ.iloc[-1] - d.occ.iloc[0]):+.1f}",
                 S.colour(s)))

# Right-hand labels, pushed apart so two ligands that finish at the same
# occupancy (lora_0040 and lora_0117 both end at ~100%) do not overprint.
MIN_GAP = 5.5
ends.sort(key=lambda e: e[0])
ys = [e[0] for e in ends]
for i in range(1, len(ys)):
    ys[i] = max(ys[i], ys[i - 1] + MIN_GAP)
shift = max(0.0, ys[-1] - 101.0)
for i, (y_true, text, col) in enumerate(ends):
    y = ys[i] - shift
    ax.annotate(text, (xs[-1], y), textcoords="offset points",
                xytext=(6, 0), va="center", fontsize=6.8, color=col)
    if abs(y - y_true) > 0.8:          # leader only when the label moved
        ax.plot([xs[-1], xs[-1] + 0.055], [y_true, y], color=col, lw=0.6,
                alpha=0.8, zorder=3, clip_on=False)

for arm in S.ARM_ORDER:
    d = (m[m.arm == arm].groupby("from_ns").occ.mean().sort_index())
    ax.plot(xs, d.to_numpy(), color=S.ARM[arm], lw=3.0, alpha=0.30, zorder=2)

ax.set_xticks(xs, [f"{a:.0f}–{b:.0f}"
                   for a, b in zip([10, 32.5, 55, 77.5], [32.5, 55, 77.5, 100])])
ax.set_xlabel("Window (ns)")
ax.set_ylabel("Dyad occupancy (%)")
ax.set_xlim(0.8, 4.95)
ax.set_ylim(0, 104)
ax.grid(axis="x", visible=False)
S.arm_legend(ax, loc="lower left", bbox_to_anchor=(-0.02, -0.02), ncol=1,
             handlelength=1.3, labelspacing=0.3)
S.save(fig, "fig3d")

for arm in S.ARM_ORDER:
    d = m[m.arm == arm].groupby("from_ns").occ.mean().sort_index()
    print(f"    {arm:10s} drift {d.iloc[-1] - d.iloc[0]:+6.1f} points")
