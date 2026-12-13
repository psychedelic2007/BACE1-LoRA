#!/usr/bin/env python3
"""Figure 1 - the study pipeline, with the attrition that matters.

Two arms run the identical protocol from the same frozen protein and the same
seed; the only difference is the adapter. Every stage carries its n, so a reader
can see where molecules were lost and check that neither arm was handled
differently. The withdrawn primary endpoint is shown, not hidden.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figstyle as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")

S.apply_style()

SHARED = "#F4F4F5"
EDGE = "#D4D4D8"
FILL = {"pretrained": "#E8F0F7", "lora": "#FBEDE4"}

fig, ax = plt.subplots(figsize=(7.4, 9.0))
ax.set_xlim(0, 100)
ax.set_ylim(-5, 130)
ax.axis("off")

LX, RX = 27.0, 73.0
GAP = 2.75          # line pitch, data units
PAD = 2.6


def box(x, y, w, lines, fc, ec=None, fs=7.0, head_fs=7.8):
    """Draw a box auto-sized to its text. Returns (top, bottom)."""
    n = len(lines)
    h = n * GAP + PAD
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        linewidth=1.1 if ec else 0, edgecolor=ec or "none",
        facecolor=fc, zorder=2))
    for i, ln in enumerate(lines):
        yy = y + (n - 1) * GAP / 2 - i * GAP
        ax.text(x, yy, ln, ha="center", va="center",
                fontsize=head_fs if i == 0 else fs,
                fontweight="bold" if i == 0 else "normal",
                color=S.INK, zorder=3)
    return y + h / 2, y - h / 2


def arrow(x0, y0, x1, y1, color=None, lw=1.4):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
        linewidth=lw, color=color or S.INK_MUTED,
        shrinkA=0, shrinkB=0, zorder=1))


def stage(x, y, text):
    """Stage name above-left of a box, so it can never collide with the text."""
    ax.text(x, y, text, ha="left", va="bottom", fontsize=6.8,
            color=S.INK_MUTED, fontweight="bold", style="italic")


def italic(y, text, fs=7.0):
    ax.text(50, y, text, ha="center", va="center", fontsize=fs,
            color=S.INK_SOFT, style="italic")


# ---------------------------------------------------------------- shared head
t, b1 = box(50, 121, 78, [
    "BACE1 target definition",
    "UniProt P56817 isoform 1, 501 aa  ·  sha256 4bc37e8…",
    "Receptor 2OHM chain A  ·  redock of 8AP = 1.149 Å RMSD"], SHARED, EDGE)

t2, b2 = box(50, 108, 78, [
    "ChEMBL BACE1 actives, curated to pAct ≥ 7",
    "2,421 train / 303 val / 303 test  ·  scaffold-split",
    "0 molecule overlap  ·  0 scaffold overlap"], SHARED, EDGE)
arrow(50, b1, 50, t2)

italic(100.5, "identical generation protocol — seed 42, 2,000 attempts, "
               "top-k 9, top-p 0.9, T = 1.0")
arrow(50, b2, 50, 102.3)

# ------------------------------------------------------------------- two arms
arrow(50, 98.7, LX, 96.0)
arrow(50, 98.7, RX, 96.0)

stage(LX - 19, 95.4, "GENERATE")
_, bL = box(LX, 91.0, 42, ["Pretrained DrugGPT",
                           "no adapter  ·  127.4 M params"], FILL["pretrained"],
            S.ARM["pretrained"])
_, bR = box(RX, 91.0, 42, ["LoRA-adapted DrugGPT",
                           "adapter trained on ChEMBL BACE1"], FILL["lora"],
            S.ARM["lora"])

stage(LX - 19, 82.0, "SCREEN")
tL, bL2 = box(LX, 76.5, 42, ["2,000 attempts → 496 selected",
                             "novelty · BRENK/PAINS · property window"],
              FILL["pretrained"], S.ARM["pretrained"], fs=6.6)
tR, bR2 = box(RX, 76.5, 42, ["2,000 attempts → 500 selected",
                             "novelty · BRENK/PAINS · property window"],
              FILL["lora"], S.ARM["lora"], fs=6.6)
arrow(LX, bL, LX, tL, S.ARM["pretrained"])
arrow(RX, bR, RX, tR, S.ARM["lora"])

stage(LX - 19, 67.5, "DOCK")
tL, bL3 = box(LX, 61.0, 42, ["200 parents docked",
                             "Vina 1.2.7 · exhaustiveness 32",
                             "≤ 16 isomers · parent-median"],
              FILL["pretrained"], S.ARM["pretrained"], fs=6.6)
tR, bR3 = box(RX, 61.0, 42, ["200 parents docked",
                             "Vina 1.2.7 · exhaustiveness 32",
                             "≤ 16 isomers · parent-median"],
              FILL["lora"], S.ARM["lora"], fs=6.6)
arrow(LX, bL2, LX, tL, S.ARM["pretrained"])
arrow(RX, bR2, RX, tR, S.ARM["lora"])

# ----------------------------------------------------------------- result 1
arrow(LX, bL3, 40, 52.4, S.ARM["pretrained"])
arrow(RX, bR3, 60, 52.4, S.ARM["lora"])

stage(4, 55.2, "RESULT 1")
t4, b4 = box(42, 47.0, 68, [
    "No arm difference in docking score",
    "parent-median Δ = 0.02 kcal mol$^{-1}$",
    "95% CI [−0.13, +0.14]  ·  Cliff's δ = 0.01",
    "size-matched: 30.2 vs 29.8 heavy atoms"],
    "#F0F0F1", S.INK_MUTED, fs=6.8)

# pre-registration note, clear of the result box
ax.add_patch(FancyBboxPatch((78.5, 42.0), 20.0, 10.5,
                            boxstyle="round,pad=0.3,rounding_size=1.2",
                            linewidth=1.1, edgecolor="#E0CFA8",
                            facecolor="#FDF7E8", zorder=2))
ax.text(88.5, 47.3, "POLICY.md A2\nprimary endpoint\nwithdrawn before\nany score was seen\n"
        "(achiral n = 8, 10 < 40)",
        ha="center", va="center", fontsize=6.2, color="#7A5B14",
        linespacing=1.6, zorder=3)
ax.plot([76, 78.5], [47.0, 47.3], color="#C9A94E", lw=1.0, ls=(0, (3, 2)), zorder=1)

# ------------------------------------------------------------------- MD stage
arrow(42, b4, 42, 38.6)
italic(37.0, "3 ligands per arm, selected by docking rank  +  2 clinical comparators",
       fs=6.9)

stage(4, 35.0, "SIMULATE")
t5, b5 = box(50, 27.0, 86, [
    "All-atom MD  ·  8 systems × 3 replicates = 24 × 50 ns = 1.2 μs",
    "AMBER ff14SB / GAFF2-AM1-BCC / TIP3P  ·  HMR 4 fs  ·  HDD dyad protonation",
    "EM → NVT 200 ps → NPT ladder 2092 → 837 → 418 → 0 kJ mol$^{-1}$ nm$^{-2}$",
    "first 10 ns discarded  ·  stationarity by 10 ns block SE"],
    SHARED, EDGE, fs=6.8)
arrow(42, 35.4, 42, t5)

# ----------------------------------------------------------------- result 2
arrow(50, b5, 50, 17.3)

stage(4, 18.6, "RESULT 2")
t6, b6 = box(50, 10.5, 86, [
    "Dynamics separates the arms where docking could not",
    "Dyad occupancy ≤ 3.0 Å:   LoRA 97.9%   vs   pretrained 68.6%   (complete separation)",
    "Pose-loss events:   LoRA 0/9 replicates   vs   pretrained 2/9   vs   clinical 1/6",
    "Mechanism: ligand RMSD predicts occupancy, $r$ = −0.91, $p$ = 0.002 (n = 8, pooled)"],
    FILL["lora"], S.ARM["lora"], fs=6.8)

ax.text(50, -1.2, "MD is exploratory under the pre-registration: with 3 ligands per arm the exact two-sided\n"
        "rank-sum floor is $p$ = 0.100, so separation is reported descriptively and not as a test.",
        ha="center", va="center", fontsize=6.5, color=S.INK_MUTED,
        linespacing=1.7, style="italic")

fig.suptitle("Study design: one protocol, two arms, three measurement layers",
             y=0.962, fontsize=10.5, fontweight="bold", x=0.015, ha="left")
S.save(fig, "fig1_pipeline", OUT)
