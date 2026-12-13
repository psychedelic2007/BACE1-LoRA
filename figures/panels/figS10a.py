#!/usr/bin/env python3
"""Fig. S10a - what the corpus's 85% "amidine" content actually is.

The project's amidine pattern, [NX3;!$(N=*)][CX3]=[NX2,NX3+], matches 85.0% of
the 2,421 curated ChEMBL actives, which is the corpus value quoted in Table 2.
It is a family pattern, though, not a strict amidine: it also matches the
guanidine, cyclic isourea (aminooxazine) and isothiourea (aminothiazine)
analogues that the clinical BACE1 chemotypes are built on.

The top bar partitions that 85% exactly - the two segments are mutually
exclusive - and shows that a C-substituted amidine with no heteroatom analogue
present accounts for only 15.6 points of it. The four bars below say which
analogues make up the rest; they are independent substructure counts, not a
partition, because a molecule can carry two warheads, so they are drawn
separately and deliberately do not sum to 85%.

Nothing here contradicts the manuscript's numbers. It documents the breadth of
the word "amidine" instead of leaving it asserted.
"""
import json
import os

import matplotlib.pyplot as plt

import panelstyle as S

S.apply_style()

HUE = S.ARM["corpus"]          # the corpus's own hue; this panel is corpus-only
TINT = "#C793DB"               # one lighter step of the same hue (validated)

d = json.load(open(os.path.join(S.DATA, "amidine_audit.json")))
tot = d["amidine_any"]["pct_corpus"]
strict = d["strict_vs_loose"]["c_amidine_no_analogue_pct"]
analog = d["strict_vs_loose"]["any_heteroatom_analogue_pct"]

fig, ax = plt.subplots(figsize=(4.4, 2.9))

GAP = 0.9          # blank row between the partition bar and the family bars
H = 0.62
rows = []          # (y, label, bold)

# --- top: the exact two-way partition of the 85% -----------------------------
y_top = 0.0
ax.barh(y_top, strict, H, color=HUE, zorder=3)
ax.barh(y_top, analog, H, left=strict + 0.5, color=TINT, zorder=3)  # 0.5pp ~ 2px gap
ax.text(strict / 2, y_top, f"{strict:.1f}", ha="center", va="center",
        color=S.SURFACE, fontsize=7.5, fontweight="bold", zorder=6)
ax.text(strict + 0.5 + analog / 2, y_top, f"{analog:.1f}", ha="center",
        va="center", color=S.INK, fontsize=7.5, fontweight="bold", zorder=6)
ax.text(tot + 1.4, y_top, f"{tot:.1f}% total", ha="left", va="center",
        color=S.INK, fontsize=8, fontweight="bold")
rows.append((y_top, "Any amidine-type\n(project SMARTS)", True))

# --- below: which analogues, as independent counts ---------------------------
for i, fam in enumerate(d["families"]):
    y = -(GAP + i * 1.0)
    ax.barh(y, fam["pct_corpus"], H,
            color=HUE if fam["strict"] else TINT, zorder=3)
    ax.text(fam["pct_corpus"] + 1.4, y, f"{fam['pct_corpus']:.1f}",
            ha="left", va="center", color=S.INK_SOFT, fontsize=8)
    rows.append((y, fam["label"], False))

ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
for lab, (_, _, bold) in zip(ax.get_yticklabels(), rows):
    lab.set_fontsize(7.6)
    if bold:
        lab.set_fontweight("bold")
        lab.set_color(S.INK)

ax.axhline(-GAP / 2 + 0.06, color=S.GRID, lw=0.8, zorder=1)
ax.set_xlabel("Corpus compounds carrying the motif (%)")
ax.set_xlim(0, 100)
ax.set_ylim(-(GAP + len(d["families"]) - 0.4), 0.85)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)

h = [plt.Rectangle((0, 0), 1, 1, color=HUE),
     plt.Rectangle((0, 0), 1, 1, color=TINT)]
ax.legend(h, ["Amidine, N–C(=N)–C", "Heteroatom analogue"],
          ncol=2, loc="upper left", bbox_to_anchor=(0.0, -0.20),
          columnspacing=1.4, handlelength=1.1, handletextpad=0.45,
          fontsize=7.4)

ax.text(0.0, 1.10, f"n = {d['n_parsed']:,} curated ChEMBL BACE1 actives",
        transform=ax.transAxes, fontsize=7.4, color=S.INK_MUTED)
ax.text(0.0, -0.34, "Lower four bars are independent substructure counts, not a "
        "partition:\na molecule may carry two warheads, so they do not sum to "
        f"{tot:.0f}%.",
        transform=ax.transAxes, fontsize=6.9, color=S.INK_MUTED, va="top")

S.save(fig, "figS10a")
