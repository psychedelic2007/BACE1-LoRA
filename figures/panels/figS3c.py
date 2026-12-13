#!/usr/bin/env python3
"""Extended Data Fig. 3c - the protein-control statistics, drawn rather than quoted.

Section 3.3 states this control as two parenthetical pairs: backbone RMSD
"(p = 1.000, delta = -0.111)" and flap RMSF "(p = 0.400, delta = -0.556)".
figS3a and figS3b show the 30 time series those numbers come from, but neither
shows the test, so the reader has to take the p values on trust and has no way
to see what they rest on. This panel puts the test in the geometry.

Each row is one protein metric. On the LEFT are the per-ligand means with all
three replicates drawn, grouped by arm, so the reader sees the ten numbers the
test was actually run on rather than three arm means. On the RIGHT is the exact
permutation null: the test compares the three adapted ligand means against the
three unadapted ones, there are only C(6,3) = 20 ways to relabel them, and the
panel draws all 20 values of Cliff's delta with the observed value marked and
the region counted into the two-sided p shaded.

WHY THE NULL IS DRAWN RATHER THAN A CONFIDENCE INTERVAL. With three ligands per
arm a bootstrap interval would be a line drawn through three points and would
read as more precision than exists. The permutation null is the honest picture:
it has 20 points in it, so the smallest two-sided p the test can return is
2/20 = 0.100. P = 1.000 and P = 0.400 are therefore not evidence that the arms
are the same - they are what this test returns when it cannot separate anything.
The control's force comes from the overlap in the left column and from the
30 traces of figS3a/b, not from the p values. That limit is printed on the
panel rather than left to the caption.

The clinical arm is drawn but not tested: the published comparison is adapted
against unadapted, and the four comparators are shown for context.

Reads data/protein_per_replicate.csv (30 rows, frozen by prep_panels.py) and
self-checks every statistic against the values published in Section 3.3.
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
prot = pd.read_csv(os.path.join(S.DATA, "protein_per_replicate.csv"))

ADAPT = ["lora_0040", "lora_0117", "lora_0342"]
UNAD = ["pre_0080", "pre_0385", "pre_0452"]
CLIN = ["atabecestat", "lanabecestat", "verubecestat", "elenbecestat"]

# metric column, axis label, x limits, the arm means published in Section 3.3,
# and the published (delta, P) for adapted vs unadapted.
ROWS = [
    ("backbone_rmsd_A_mean", "Backbone RMSD (Å)", (1.15, 1.80),
     (1.38, 1.38, 1.44), (-0.111, 1.000)),
    ("flap_rmsf_pub", "Flap RMSF (Å)", (0.70, 2.05),
     (1.06, 1.26, 1.00), (-0.556, 0.400)),
]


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


fig, axes = plt.subplots(
    2, 2, figsize=(7.2, 4.6),
    gridspec_kw=dict(width_ratios=[1.55, 1.0], wspace=0.26, hspace=0.62))

for (col, xlabel, xlim, pub_means, pub_test), (axL, axR) in zip(ROWS, axes):

    # ---- left: the ten ligand means, with their replicates ---------------
    y, ylabels, bands = 0.0, [], {}
    for arm, members in (("adapted", ADAPT), ("unadapted", UNAD),
                         ("clinical", CLIN)):
        top = y
        for lig in members:
            v = prot.loc[prot.system == lig, col].to_numpy(float)
            axL.plot(v, [y] * len(v), marker="o", ms=4.2, lw=0,
                     mfc="none", mec=S.ARM[arm], mew=1.1, alpha=0.95, zorder=4)
            axL.plot([v.mean()], [y], marker="D", ms=6.4, lw=0,
                     color=S.ARM[arm], mec="white", mew=1.0, zorder=6)
            ylabels.append(S.NICE[lig])
            y += 1.0
        bands[arm] = (top - 0.45, y - 0.55)

    # Arm means as a vertical rule spanning only that arm's own band.
    armmeans = {}
    for arm, members in (("adapted", ADAPT), ("unadapted", UNAD),
                         ("clinical", CLIN)):
        m = float(np.mean([prot.loc[prot.system == lig, col].mean()
                           for lig in members]))
        lo, hi = bands[arm]
        axL.vlines(m, lo, hi, color=S.ARM[arm], lw=1.7, ls=(0, (4, 2)),
                   zorder=7)
        armmeans[arm] = m

    axL.set_yticks(range(len(ylabels)))
    axL.set_yticklabels(ylabels, fontsize=7.0)
    axL.invert_yaxis()
    axL.set_ylim(len(ylabels) - 0.3, -0.7)
    axL.set_xlim(*xlim)
    axL.set_xlabel(xlabel, fontsize=8.2)
    axL.grid(axis="y", visible=False)
    axL.text(0.0, 1.03,
             f"arm means (dashed)  {armmeans['adapted']:.2f} / "
             f"{armmeans['unadapted']:.2f} / {armmeans['clinical']:.2f} Å",
             transform=axL.transAxes, ha="left", va="bottom",
             fontsize=7.2, color=S.INK_SOFT)

    # ---- right: the exact permutation null for Cliff's delta -------------
    a = [float(prot.loc[prot.system == lig, col].mean()) for lig in ADAPT]
    b = [float(prot.loc[prot.system == lig, col].mean()) for lig in UNAD]
    obs, null, p = exact_null(a, b)

    # Self-check against the published numbers before anything is drawn.
    pub_d, pub_p = pub_test
    assert abs(obs - pub_d) < 5e-3, f"{col}: delta {obs:.3f} vs published {pub_d}"
    assert abs(p - pub_p) < 5e-3, f"{col}: P {p:.3f} vs published {pub_p}"
    got_means = tuple(round(float(np.mean([prot.loc[prot.system == l, col].mean()
                                           for l in m])), 2)
                      for m in (ADAPT, UNAD, CLIN))
    assert got_means == pub_means, f"{col}: arm means {got_means} vs {pub_means}"

    # Shade the tail region that the two-sided p counts.
    axR.axvspan(-1.08, -abs(obs) + 1e-9, color=S.INK_MUTED, alpha=0.11, lw=0,
                zorder=1)
    axR.axvspan(abs(obs) - 1e-9, 1.08, color=S.INK_MUTED, alpha=0.11, lw=0,
                zorder=1)
    axR.axvline(0.0, color=S.INK_MUTED, lw=0.9, zorder=2)

    # The 20 null values, stacked where they repeat.
    seen: dict[float, int] = {}
    for d in np.sort(null):
        k = round(float(d), 6)
        seen[k] = seen.get(k, 0) + 1
        axR.plot([k], [seen[k]], marker="o", ms=4.6, lw=0, color=S.INK_MUTED,
                 alpha=0.75, zorder=4)

    axR.plot([obs], [0.0], marker="o", ms=9.5, lw=0, color=S.INK,
             mec="white", mew=1.2, zorder=8, clip_on=False)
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
             transform=axR.transAxes, ha="left", va="bottom",
             fontsize=7.2, color=S.INK_SOFT)
    axR.text(0.985, 0.955,
             "shaded = counted into P",
             transform=axR.transAxes, ha="right", va="top",
             fontsize=6.6, color=S.INK_MUTED)

    print(f"    {col:22s} arm means {got_means}  δ = {obs:+.3f}  P = {p:.3f}")

from matplotlib.lines import Line2D                              # noqa: E402
fig.legend(handles=[Line2D([], [], color=S.ARM[a], lw=2.4, label=S.LABEL[a])
                    for a in S.ARM_ORDER],
           loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3,
           handlelength=1.5, columnspacing=1.8, fontsize=8)

fig.text(0.0, -0.045,
         "The three adapted ligands are tested against the three unadapted "
         "ones; the four clinical comparators are shown for context and are "
         "not part of the test. With 3 against 3 the permutation null holds "
         "only 20 values, so the smallest two-sided P the test can return is "
         "0.100. These P values are failures to separate, not evidence of "
         "equivalence: the control rests on the overlap above and on the 30 "
         "traces of panels (a) and (b). ◆ is a ligand mean over its three "
         "replicates, ○ an individual replicate.",
         ha="left", va="top", fontsize=7.0, color=S.INK_SOFT, wrap=True)

S.save(fig, "figS3c")
