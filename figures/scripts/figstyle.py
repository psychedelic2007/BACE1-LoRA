"""Shared figure style for the BACE1 LoRA manuscript.

One place for the palette, the fonts and the axis conventions, so every panel in
every figure reads as the same system.

The categorical palette was validated with the dataviz six-check validator
(lightness band / chroma floor / CVD adjacent-pair separation / normal-vision
floor / contrast vs surface). Worst adjacent pair is 11.0 dE deutan, 20.9 tritan,
25.8 normal; all four slots clear 3:1 contrast on white. Do not substitute hues
without re-running that check -- the obvious "grey for the reference corpus"
choice FAILS the chroma floor and collides with the green under deuteranopia.

Hues are assigned to entities, in fixed order, and never cycled or reused for a
different entity in another panel.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# --- the categorical palette: hue follows the entity, never its rank ---------
ARM = {
    "pretrained":     "#1B6CA8",   # DrugGPT, no adapter
    "lora":           "#D55E00",   # LoRA-adapted DrugGPT
    "reference":      "#009E73",   # clinical BACE1 inhibitors
    "chembl_train":   "#A24BC4",   # curated ChEMBL BACE1 actives (training corpus)
}
LABEL = {
    "pretrained":   "Pretrained DrugGPT",
    "lora":         "LoRA-adapted DrugGPT",
    "reference":    "Clinical inhibitors",
    "chembl_train": "ChEMBL BACE1 actives",
}
ORDER = ["pretrained", "lora", "chembl_train", "reference"]

# Ink tokens. Text never wears the series colour; the mark beside it carries
# identity. Grid and spines stay recessive.
INK        = "#1A1A1A"
INK_SOFT   = "#52525B"
INK_MUTED  = "#8A8A93"
GRID       = "#E4E4E7"
SURFACE    = "#FFFFFF"

# Status colours are reserved and never reused as a series hue.
BAD        = "#C1121F"   # pose loss / non-stationary
OK         = "#2A6F3B"


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor":  SURFACE,
        "axes.facecolor":    SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family":       "sans-serif",
        "font.sans-serif":   ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size":         8.5,
        "axes.labelsize":    9,
        "axes.titlesize":    9.5,
        "axes.titleweight":  "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor":   INK,
        "axes.edgecolor":    INK_MUTED,
        "axes.linewidth":    0.8,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.color":        GRID,
        "grid.linewidth":    0.6,
        "xtick.color":       INK_SOFT,
        "ytick.color":       INK_SOFT,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "legend.frameon":    False,
        "legend.fontsize":   8,
        "lines.linewidth":   2.0,          # 2px lines
        "lines.markersize":  5,
        "lines.solid_capstyle": "round",
        "patch.linewidth":   0,
        "text.color":        INK,
        "figure.dpi":        150,
        "savefig.dpi":       400,
        "savefig.bbox":      "tight",
        "pdf.fonttype":      42,           # editable text in the PDF
        "ps.fonttype":       42,
    })


def panel_tag(ax, letter, dx=-0.085, dy=1.06):
    """Journal-style bold panel letter, placed outside the axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left", color=INK)


def despine_all(ax):
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, stem, outdir):
    """Write both a print PDF and a review PNG."""
    import os
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")
