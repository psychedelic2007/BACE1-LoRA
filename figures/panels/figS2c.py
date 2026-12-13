#!/usr/bin/env python3
"""Extended Data Fig. 2c - the result is not depth of binding.

Section 3.3 rules out the obvious alternative reading of the occupancy result -
that the adapted ligands simply sit deeper in the cleft - with one parenthetical
pair: buried fraction "(p = 0.400, delta = +0.556)" on arm means of 0.798, 0.743
and 0.815. Panels (a) and (b) show that the occupancy separation survives the
distance criterion and the equilibration discard; this panel shows that it is
not a restatement of how enclosed the ligand is.

The quantity is the fraction of the ligand's isolated solvent-accessible surface
that is buried on complexation, averaged over the retained 10-100 ns window. It
is a property of the whole molecule in the whole pocket, so if the adapted arm
were winning on depth rather than on dyad contact it would show here. It does
not: the three arms overlap almost completely, and the widest spread in the set
belongs to an unadapted ligand.

HOW TO READ THE RIGHT-HAND COLUMN, AND WHY IT IS NOT A CONFIDENCE INTERVAL.
With three ligands per arm an interval would be a line through three points and
would imply precision that does not exist. The exact permutation null is the
honest picture: the test compares three adapted ligand means against three
unadapted ones, there are only C(6,3) = 20 ways to relabel them, so the smallest
two-sided P the test can return is 2/20 = 0.100. P = 0.400 is a failure to
separate, not evidence that the arms are the same. The control's force comes
from the overlap in the left column, not from the P value, and that limit is
printed on the panel rather than left to the caption.

The clinical arm is drawn but not tested: the published comparison is adapted
against unadapted, and the four comparators are shown for context.

Reads data/md_per_replicate.csv (30 rows, frozen by prep_panels.py) and
self-checks every statistic against the values published in Section 3.3.
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
rep = pd.read_csv(os.path.join(S.DATA, "md_per_replicate.csv"))

ADAPT = ["lora_0040", "lora_0117", "lora_0342"]
UNAD = ["pre_0080", "pre_0385", "pre_0452"]
CLIN = ["atabecestat", "elenbecestat", "lanabecestat", "verubecestat"]

COL, XLABEL, XLIM = "bur", "Buried fraction of ligand SASA", (0.52, 0.94)
PUB_MEANS = (0.798, 0.743, 0.815)          # adapted, unadapted, clinical
PUB_TEST = (0.556, 0.400)                  # Cliff's delta, exact two-sided P


def cliffs(a, b) -> float:
    n = sum((x > y) - (x < y) for x in a for y in b)
    return n / (len(a) * len(b))


def exact_null(a, b):
    """All C(6,3) relabellings: returns (observed delta, every null delta, P)."""
    pool = list(a) + list(b)
    na = len(a)
    obs = cliffs(a, b)
    null = []
    for idx in itertools.combinations(range(len(pool)), na):
        g1 = [pool[i] for i in idx]
        g2 = [pool[i] for i in range(len(pool)) if i not in idx]
        null.append(cliffs(g1, g2))
    null = np.asarray(null)
    p = float((np.abs(null) >= abs(obs) - 1e-12).sum() / len(null))
    return obs, null, p


fig, (axL, axR) = plt.subplots(
    1, 2, figsize=(7.0, 3.2),
    gridspec_kw=dict(width_ratios=[1.55, 1.0], wspace=0.26))

# ---- left: the ten ligand means, with their replicates ---------------------
y, ylabels, bands = 0.0, [], {}
for arm, members in (("adapted", ADAPT), ("unadapted", UNAD), ("clinical", CLIN)):
    top = y
    for lig in members:
        v = rep.loc[rep.system == lig, COL].to_numpy(float)
        axL.plot(v, [y] * len(v), marker="o", ms=4.2, lw=0, mfc="none",
                 mec=S.ARM[arm], mew=1.1, alpha=0.95, zorder=4)
        axL.plot([v.mean()], [y], marker="D", ms=6.4, lw=0, color=S.ARM[arm],
                 mec="white", mew=1.0, zorder=6)
        ylabels.append(S.NICE[lig])
        y += 1.0
    bands[arm] = (top - 0.45, y - 0.55)

armmeans = {}
for arm, members in (("adapted", ADAPT), ("unadapted", UNAD), ("clinical", CLIN)):
    m = float(np.mean([rep.loc[rep.system == lig, COL].mean() for lig in members]))
    lo, hi = bands[arm]
    axL.vlines(m, lo, hi, color=S.ARM[arm], lw=1.7, ls=(0, (4, 2)), zorder=7)
    armmeans[arm] = m

axL.set_yticks(range(len(ylabels)))
axL.set_yticklabels(ylabels, fontsize=7.0)
axL.invert_yaxis()
axL.set_ylim(len(ylabels) - 0.3, -0.7)
axL.set_xlim(*XLIM)
axL.set_xlabel(XLABEL, fontsize=8.2)
axL.grid(axis="y", visible=False)
axL.text(0.0, 1.03,
         f"arm means (dashed)  {armmeans['adapted']:.3f} / "
         f"{armmeans['unadapted']:.3f} / {armmeans['clinical']:.3f}",
         transform=axL.transAxes, ha="left", va="bottom", fontsize=7.2,
         color=S.INK_SOFT)

# ---- right: the exact permutation null for Cliff's delta -------------------
a = [float(rep.loc[rep.system == lig, COL].mean()) for lig in ADAPT]
b = [float(rep.loc[rep.system == lig, COL].mean()) for lig in UNAD]
obs, null, p = exact_null(a, b)

pub_d, pub_p = PUB_TEST
assert abs(obs - pub_d) < 5e-3, f"delta {obs:.3f} vs published {pub_d}"
assert abs(p - pub_p) < 5e-3, f"P {p:.3f} vs published {pub_p}"
got = tuple(round(float(np.mean([rep.loc[rep.system == l, COL].mean()
                                 for l in m])), 3)
            for m in (ADAPT, UNAD, CLIN))
assert got == PUB_MEANS, f"arm means {got} vs {PUB_MEANS}"

axR.axvspan(-1.08, -abs(obs) + 1e-9, color=S.INK_MUTED, alpha=0.11, lw=0, zorder=1)
axR.axvspan(abs(obs) - 1e-9, 1.08, color=S.INK_MUTED, alpha=0.11, lw=0, zorder=1)
axR.axvline(0.0, color=S.INK_MUTED, lw=0.9, zorder=2)

seen: dict[float, int] = {}
for d in np.sort(null):
    k = round(float(d), 6)
    seen[k] = seen.get(k, 0) + 1
    axR.plot([k], [seen[k]], marker="o", ms=4.6, lw=0, color=S.INK_MUTED,
             alpha=0.75, zorder=4)

axR.plot([obs], [0.0], marker="o", ms=9.5, lw=0, color=S.INK, mec="white",
         mew=1.2, zorder=8, clip_on=False)
axR.annotate("observed", (obs, 0.0), textcoords="offset points",
             xytext=(0, -13), ha="center", fontsize=6.9, color=S.INK)

axR.set_xlim(-1.12, 1.12)
axR.set_ylim(-0.9, max(seen.values()) + 1.4)
axR.set_yticks([])
axR.grid(False)
axR.spines["left"].set_visible(False)
axR.set_xlabel("Cliff's δ, adapted − unadapted", fontsize=8.2)
axR.text(0.0, 1.03,
         f"δ = {obs:+.3f}   P = {p:.3f}   (exact, all 20 relabellings)"
         .replace("-", "−"),
         transform=axR.transAxes, ha="left", va="bottom", fontsize=7.2,
         color=S.INK_SOFT)
axR.text(0.985, 0.955, "shaded = counted into P", transform=axR.transAxes,
         ha="right", va="top", fontsize=6.6, color=S.INK_MUTED)

from matplotlib.lines import Line2D                              # noqa: E402
fig.legend(handles=[Line2D([], [], color=S.ARM[a_], lw=2.4, label=S.LABEL[a_])
                    for a_ in S.ARM_ORDER],
           loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3,
           handlelength=1.5, columnspacing=1.8, fontsize=8)

fig.text(0.0, -0.06,
         "Buried fraction is the share of the ligand's isolated solvent-"
         "accessible surface lost on complexation, over the retained "
         "10–100 ns window. The three adapted ligands are tested against the "
         "three unadapted ones; the four clinical comparators are shown for "
         "context and are not part of the test. With 3 against 3 the "
         "permutation null holds only 20 values, so the smallest two-sided P "
         "the test can return is 0.100. This P is a failure to separate, not "
         "evidence of equivalence: the control rests on the overlap above. "
         "◆ is a ligand mean over its three replicates, ○ an individual "
         "replicate.",
         ha="left", va="top", fontsize=7.0, color=S.INK_SOFT, wrap=True)

S.save(fig, "figS2c")

print(f"    arm means {got}   δ = {obs:+.3f}   P = {p:.3f}")
for arm, members in (("adapted", ADAPT), ("unadapted", UNAD), ("clinical", CLIN)):
    v = rep[rep.system.isin(members)][COL]
    print(f"    {arm:10s} replicate range {v.min():.3f}–{v.max():.3f}")
