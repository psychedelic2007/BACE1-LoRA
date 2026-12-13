#!/usr/bin/env python3
"""Fig. S10b - the corpus is scaffold-diverse, so no chemotype dominates it.

This is the check that refutes the word "dominate". Cumulative share of the
2,421 actives covered by the N most common Bemis-Murcko scaffolds, N on a log
axis because the structure worth seeing is all in the first decade. The largest
single scaffold is 5.7% of compounds and the five largest together are 15.0%;
it takes about 100 scaffolds to pass half the corpus, out of 804 distinct ones,
499 of which are singletons.

The scaffold-deduplicated amidine prevalence (77.7% of the 804 scaffolds) is
deliberately kept in the subtitle rather than drawn as a line on this axis.
Both quantities are percentages, but of different denominators - share of
compounds here, share of scaffolds there - and putting the second on this axis
would be a two-measure plot pretending to be one.
"""
import json
import os

import matplotlib.pyplot as plt

import panelstyle as S

S.apply_style()

HUE = S.ARM["corpus"]

d = json.load(open(os.path.join(S.DATA, "amidine_audit.json")))
cur = d["cumulative_curve"]
sc = d["scaffolds"]
rank = [r["rank"] for r in cur]
cum = [r["cum_pct"] for r in cur]

fig, ax = plt.subplots(figsize=(4.4, 2.9))

ax.plot(rank, cum, color=HUE, lw=2.0, zorder=4)
ax.fill_between(rank, cum, color=HUE, alpha=0.10, lw=0, zorder=2)

# the top-N values quoted in the text, as points on the curve
marks = [m for m in d["top_n_marks"] if m <= len(rank)]
my = [cum[m - 1] for m in marks]
ax.scatter(marks, my, s=26, facecolor=S.SURFACE, edgecolor=HUE,
           linewidth=1.5, zorder=6)

# label a few, each offset away from the curve so none sits on it
# top 1 is not labelled here: "largest 5.7%" is already in the subtitle,
# and at the baseline the label would sit on the axis.
PLACE = {5: (8, -12), 20: (9, -12), 100: (9, -13)}
for m, v in zip(marks, my):
    if m in PLACE:
        dx, dy = PLACE[m]
        ax.annotate(f"top {m}: {v:.1f}%", (m, v), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7.2, color=S.INK_SOFT,
                    ha="right" if dx < 0 else "left", zorder=7)

ax.set_xscale("log")
ax.set_xlim(1, len(rank))
ax.set_ylim(0, 103)
ax.set_xlabel("Most common Bemis–Murcko scaffolds (N, log scale)")
ax.set_ylabel("Cumulative share of actives (%)")
ax.set_axisbelow(True)

ax.text(0.0, 1.16,
        f"{sc['n_distinct']} distinct scaffolds · largest {sc['largest_pct']:.1f}% "
        f"· {sc['n_singletons']} singletons",
        transform=ax.transAxes, fontsize=7.4, color=S.INK_MUTED)
ax.text(0.0, 1.05,
        f"amidine-type motif present in {sc['dedup_amidine_pct']:.1f}% of those "
        "scaffolds (scaffold-deduplicated)",
        transform=ax.transAxes, fontsize=7.4, color=S.INK_MUTED)

S.save(fig, "figS10b")
