"""Shared style for the single-panel figure set.

One panel per file, saved as both PNG (400 dpi, for review and for pasting) and
SVG (vector, for assembling the composite figures by hand). Panel letters are
NOT drawn: each file is one panel, so the letter belongs to the layout step.

The palette is the one validated for the earlier figure set (see
../scripts/figstyle.py): lightness band, chroma floor, CVD adjacent-pair
separation, normal-vision floor and contrast against white all pass. Hues are
assigned to entities in fixed order and never cycled. Do not substitute them
without re-running that check.

Arm names here are the manuscript's: adapted, unadapted, clinical. The ChEMBL
training corpus gets its own hue because it is a fourth entity, not a baseline.
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

ARM = {
    "unadapted": "#1B6CA8",    # pretrained DrugGPT, no adapter
    "adapted":   "#D55E00",    # LoRA-adapted DrugGPT
    "clinical":  "#009E73",    # clinical BACE1 inhibitors
    "corpus":    "#A24BC4",    # curated ChEMBL BACE1 actives
}
LABEL = {
    "unadapted": "Unadapted",
    "adapted":   "Adapted (LoRA)",
    "clinical":  "Clinical",
    "corpus":    "ChEMBL actives",
}
ARM_ORDER = ["adapted", "unadapted", "clinical"]

# Ligands in the manuscript's table order (by occupancy within arm).
LIGANDS = ["lora_0040", "lora_0117", "lora_0342", "atabecestat",
           "elenbecestat", "pre_0080", "pre_0385", "lanabecestat",
           "verubecestat", "pre_0452"]
NICE = {"lora_0040": "lora_0040", "lora_0117": "lora_0117",
        "lora_0342": "lora_0342", "pre_0080": "pre_0080",
        "pre_0385": "pre_0385", "pre_0452": "pre_0452",
        "atabecestat": "atabecestat", "lanabecestat": "lanabecestat",
        "verubecestat": "verubecestat", "elenbecestat": "elenbecestat"}

INK, INK_SOFT, INK_MUTED = "#1A1A1A", "#52525B", "#8A8A93"
GRID, SURFACE = "#E4E4E7", "#FFFFFF"
BAD, OK = "#C1121F", "#2A6F3B"          # reserved status hues, never a series

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.abspath(os.path.join(HERE, "..", "final"))
DATA = os.path.join(HERE, "data")


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.edgecolor": INK_MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0, "text.color": INK,
        "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight",
        "svg.fonttype": "none",      # keep text as text in the SVG
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def arm_of(system: str) -> str:
    if system.startswith("lora"):
        return "adapted"
    if system.startswith("pre"):
        return "unadapted"
    return "clinical"


def colour(system: str) -> str:
    return ARM[arm_of(system)]


def arm_legend(ax, arms=ARM_ORDER, **kw):
    """Legend built from proxy handles, so identity is never colour-alone."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ARM[a], lw=2.4, label=LABEL[a]) for a in arms]
    return ax.legend(handles=h, **kw)


def save(fig, stem: str) -> None:
    os.makedirs(FINAL, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(FINAL, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"  {stem}.png / {stem}.svg")
