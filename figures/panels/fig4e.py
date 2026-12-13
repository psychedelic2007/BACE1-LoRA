#!/usr/bin/env python3
"""Fig. 4e - the ten simulated ligands as 2D structures, spiro centres circled.

The rigidity argument in Fig. 4a-d is made with numbers; this panel is the
chemistry those numbers stand for.  All ten simulated ligands are drawn at one
scale and grouped by arm, and every spiro atom is circled, so the distribution
that drives rho = -0.749 (Fig. 4b) can be read off the structures directly:

  adapted    lora_0040 (2), lora_0117 (3), lora_0342 (2)   - all three
  unadapted  pre_0080 (0), pre_0385 (0), pre_0452 (0)      - none
  clinical   lanabecestat (2); atabecestat, elenbecestat,
             verubecestat (0)                              - one of four

Lanabecestat is the reason the panel is worth drawing.  It is a clinical
molecule the adapter never saw and neither model generated, it carries the same
spiro-cyclohexane motif as the adapted set, and it behaves like that set rather
than like its arm.  Spiro content is therefore a chemical feature that crosses
the arm boundary, which is what separates it from aromatic ring count (Fig. 4d),
where every high value belongs to one arm.

DRAWING.  Structures are drawn NEUTRAL, as PubChem, ChEMBL and the clinical
literature register them, so a reader who looks a comparator up finds the same
molecule.  That is a drawing convention and not what was computed: docking and
MD used the dominant microstate from dimorphite-dl at pH 4.5, the pH of the
biochemical assay class behind the curated corpus, in which the amidine and
guanidine recognition groups are cationic, against a receptor prepared to match
with the dyad monoprotonated (ASH32 / ASP228).  Nothing on the panel says this,
by design - the panel carries no prose - so THE FIGURE LEGEND MUST, or the
gallery is read as the simulated state.
The neutralisation only removes protons: it keeps the stereochemistry of the
simulated isomer, and the four clinical structures are checked by InChIKey
against their registered forms before they are drawn.  Standard heteroatom
colouring is used, and the spiro mark is a grey ring on the vertex -
deliberately not an arm colour, because it labels a descriptor and not a group.
Every structure is drawn at the same bond length, so ring counts and molecular
size can be compared across the grid; the empty space around the wider
molecules is the cost of that.

THE FOURTH CELL.  Both generated arms hold three ligands and the clinical arm
four, so the grid leaves one cell free at the end of each generated row.  They
carry a schematic of the model that produced that row: four stacked decoder
blocks with a spine through them, and on the adapted row an adapter tab on
every block.  The one difference between the two cards is the one difference
between the two arms, which is the comparison the whole study rests on.  The
cards are schematic - the block count is not the layer count - and the only
words on the panel besides the ligand names, the two descriptor values and the
key to the circled vertices are their two labels.

OUTPUT.  Unlike every other panel this one is not a matplotlib figure.  The
molecules come from RDKit as vector SVG and are stitched into one SVG by
translation, which keeps the bonds and atom labels as vector at any column
width; the PNG is rasterised from that SVG by Inkscape at 400 dpi, matching the
rest of the set.  Panel letters are not drawn here either.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

import panelstyle as S

RDLogger.DisableLog("rdApp.*")
# CoordGen, not the default depictor: the default draws a spiro ring
# folded onto the ring it shares an atom with, which is the one feature
# this panel has to show clearly.
rdDepictor.SetPreferCoordGen(True)

STEM = "fig4e"
ROWS = [("adapted", ["lora_0040", "lora_0117", "lora_0342"]),
        ("unadapted", ["pre_0080", "pre_0385", "pre_0452"]),
        ("clinical", ["atabecestat", "elenbecestat", "lanabecestat",
                      "verubecestat"])]

# Geometry, in SVG user units.  The whole sheet is scaled to WIDTH_IN on output,
# so these are relative sizes and the font sizes below are in the same units.
TILE_W, TILE_H = 420, 318      # the molecule box
CAP_H = 52                     # caption strip under each molecule
ROW_GAP = 16
LEFT = 104                     # arm-label gutter
TOP = 10
FOOT = 46
NCOL = 4
WIDTH_IN = 7.2                 # double-column width
DPI = 400

SPIRO_MARK = S.INK_SOFT        # a descriptor mark, never an arm colour
MARK_R, MARK_W = 13.5, 3.4     # the ring drawn on a spiro vertex
FIXED_BOND = 29                # one bond length for all ten structures
BOND_TOL = 0.02                # how far from it any molecule may fall

d = pd.read_csv(os.path.join(S.DATA, "ligand_descriptors.csv")).set_index("name")
assert sorted(d.index) == sorted(n for _, ns in ROWS for n in ns)

# The registered neutral structures of the four clinical drugs, with the
# InChIKeys verified against PubChem and ChEMBL when the comparator set was
# chosen.  Used here only to check that neutralising the simulated SMILES
# lands back on the drug as the databases hold it.
REF = (pd.read_csv(os.path.join(S.DATA, "reference.csv"))
       .set_index("candidate_id")["canonical_smiles"].to_dict())

# A +1 nitrogen that still carries a hydrogen and sits next to nothing anionic:
# the amidinium and guanidinium protons dimorphite-dl added at pH 4.5, and
# nothing else in these ten molecules.
CATION = Chem.MolFromSmarts("[+1!H0!$([*]~[-1,-2,-3,-4])]")


def neutralise(mol):
    """Strip the pH 4.5 protons, keeping the stereochemistry simulated."""
    rw = Chem.RWMol(mol)
    for (i,) in rw.GetSubstructMatches(CATION):
        a = rw.GetAtomWithIdx(i)
        a.SetNumExplicitHs(a.GetTotalNumHs() - 1)
        a.SetFormalCharge(0)
        a.UpdatePropertyCache()
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def spiro_atoms(mol) -> list[int]:
    """Indices of the spiro atoms: in two rings that share only this atom."""
    rings = mol.GetRingInfo().AtomRings()
    out = []
    for a in mol.GetAtoms():
        i = a.GetIdx()
        here = [set(r) for r in rings if i in r]
        if any(len(here[x] & here[y]) == 1
               for x in range(len(here)) for y in range(x + 1, len(here))):
            out.append(i)
    return out


def molecule_svg(name: str) -> str:
    row = d.loc[name]
    mol = Chem.MolFromSmiles(row["smiles"])
    assert mol is not None, f"{name}: SMILES did not parse"

    mol = neutralise(mol)
    assert Chem.GetFormalCharge(mol) == 0, (
        f"{name}: net charge {Chem.GetFormalCharge(mol):+d} after "
        f"neutralisation, so a charge here is not an added proton")
    if name in REF:
        drawn = inchi.MolToInchiKey(mol)
        registered = inchi.MolToInchiKey(Chem.MolFromSmiles(REF[name]))
        assert drawn == registered, (
            f"{name}: neutralised to {drawn}, but the registered structure is "
            f"{registered}; the drawn molecule is not the drug")

    idx = spiro_atoms(mol)
    # Two independent counts have to agree with the frozen descriptor table
    # before anything is circled, or the panel would mark the wrong atoms.
    assert len(idx) == rdMolDescriptors.CalcNumSpiroAtoms(mol) == row["spiro_atoms"], (
        f"{name}: {len(idx)} spiro atoms found, "
        f"{rdMolDescriptors.CalcNumSpiroAtoms(mol)} from RDKit, "
        f"{row['spiro_atoms']} in ligand_descriptors.csv")

    # The caption's two numbers are read from the frozen table, which was
    # computed on the charged form; neither changes when the protons come off,
    # and this says so rather than assuming it.
    assert abs(rdMolDescriptors.CalcFractionCSP3(mol)
               - row["fraction_csp3"]) < 1e-3, (
        f"{name}: fraction sp³ C differs between the charged and neutral "
        f"forms, so the caption value no longer describes the structure drawn")

    rdDepictor.Compute2DCoords(mol)
    rdDepictor.StraightenDepiction(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol)
    drw = rdMolDraw2D.MolDraw2DSVG(TILE_W, TILE_H)
    o = drw.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 3
    o.minFontSize = 21
    o.maxFontSize = 25
    o.additionalAtomLabelPadding = 0.04
    o.padding = 0.07
    # One bond length everywhere.  Left to itself RDKit fits each molecule to
    # its own box, which draws the smallest ligand largest - in a gallery read
    # for size and ring content that is a misleading picture.
    o.fixedBondLength = FIXED_BOND
    drw.DrawMolecule(mol)
    # The spiro marks are drawn here rather than through highlightAtoms, whose
    # disc is filled and hides the vertex it is meant to point at.  Atom
    # positions come back from the drawer in its own coordinates, so the rings
    # land on the vertices whatever scale RDKit chose for this molecule.
    rings = "".join(
        f"<circle cx='{(pt := drw.GetDrawCoords(i)).x:.1f}' cy='{pt.y:.1f}' "
        f"r='{MARK_R}' fill='none' stroke='{SPIRO_MARK}' "
        f"stroke-width='{MARK_W}'/>" for i in idx)
    # fixedBondLength is a ceiling, not a promise: RDKit still shrinks a
    # molecule that will not fit.  Check that none of them did.
    lengths = [math.dist((drw.GetDrawCoords(b.GetBeginAtomIdx()).x,
                          drw.GetDrawCoords(b.GetBeginAtomIdx()).y),
                         (drw.GetDrawCoords(b.GetEndAtomIdx()).x,
                          drw.GetDrawCoords(b.GetEndAtomIdx()).y))
               for b in mol.GetBonds()]
    mean = sum(lengths) / len(lengths)
    assert abs(mean - FIXED_BOND) / FIXED_BOND < BOND_TOL, (
        f"{name}: mean bond length {mean:.1f} rather than {FIXED_BOND}, so it "
        f"is drawn at a different scale from the rest; give it more room")

    drw.FinishDrawing()
    svg = drw.GetDrawingText().split("<!-- END OF HEADER -->", 1)[1]
    return svg.rsplit("</svg>", 1)[0].strip() + rings


def _rgb(hex_colour: str):
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def text(x, y, s, size, colour=S.INK, weight="normal", anchor="start",
         rotate=None, style=""):
    tr = f" transform='rotate({rotate} {x} {y})'" if rotate is not None else ""
    return (f"<text x='{x:.1f}' y='{y:.1f}'{tr} text-anchor='{anchor}'"
            f" font-family='DejaVu Sans, Arial, Helvetica' font-size='{size:.1f}'"
            f" font-weight='{weight}' font-style='{style or 'normal'}'"
            f" fill='{colour}'>{s}</text>")


CARD = {
    "adapted":   ("DrugGPT + LoRA", "811,008 weights · 0.64%"),
    "unadapted": ("DrugGPT, unadapted", "0 trainable · 127.4 M frozen"),
}


def model_card(x0, y0, arm):
    """The model that produced the row, where its fourth molecule would be.

    Four stacked blocks for the decoder, a spine through them for the forward
    pass, and on the adapted row an adapter tab on every block - the one
    difference between the two arms, drawn as the one difference between the
    two cards.  It is a schematic, not an architecture diagram: the block count
    is not the layer count, and nothing here is to scale.
    """
    cx = x0 + TILE_W / 2
    n, bw, bh, gap = 4, 162, 34, 13
    total = n * bh + (n - 1) * gap
    top = y0 + (TILE_H - total) / 2
    g = [f"<line x1='{cx}' y1='{top - 26:.1f}' x2='{cx}' y2='{top + total + 20:.1f}' "
         f"stroke='{S.INK_MUTED}' stroke-width='2.2'/>",
         f"<path d='M {cx - 7:.1f} {top + total + 14:.1f} L {cx:.1f} "
         f"{top + total + 26:.1f} L {cx + 7:.1f} {top + total + 14:.1f} Z' "
         f"fill='{S.INK_MUTED}'/>"]
    for k in range(n):
        by = top + k * (bh + gap)
        g.append(f"<rect x='{cx - bw / 2:.1f}' y='{by:.1f}' width='{bw}' "
                 f"height='{bh}' rx='6' fill='#F4F4F5' stroke='{S.INK_MUTED}' "
                 f"stroke-width='2.0'/>")
        if arm == "adapted":
            g.append(f"<rect x='{cx + bw / 2 - 3:.1f}' y='{by + 6:.1f}' "
                     f"width='17' height='{bh - 12}' rx='4' "
                     f"fill='{S.ARM[arm]}'/>")
    return "".join(g)


row_pitch = TILE_H + CAP_H + ROW_GAP
W = LEFT + NCOL * TILE_W
H = TOP + len(ROWS) * row_pitch + FOOT

parts = [f"<svg xmlns='http://www.w3.org/2000/svg' "
         f"xmlns:xlink='http://www.w3.org/1999/xlink' version='1.1' "
         f"width='{WIDTH_IN}in' height='{WIDTH_IN * H / W:.4f}in' "
         f"viewBox='0 0 {W} {H}'>",
         f"<rect width='{W}' height='{H}' fill='{S.SURFACE}'/>"]

for ri, (arm, names) in enumerate(ROWS):
    y0 = TOP + ri * row_pitch
    col = S.ARM[arm]
    # arm rule and label in the gutter
    parts.append(f"<rect x='{LEFT - 30}' y='{y0 + 8}' width='4' "
                 f"height='{TILE_H + CAP_H - 16}' fill='{col}' rx='2'/>")
    parts.append(text(LEFT - 44, y0 + (TILE_H + CAP_H) / 2, S.LABEL[arm], 25.5,
                      colour=col, weight="bold", anchor="middle",
                      rotate=-90))
    for ci, name in enumerate(names):
        x0 = LEFT + ci * TILE_W
        parts.append(f"<g transform='translate({x0},{y0})'>{molecule_svg(name)}</g>")
        r = d.loc[name]
        cy = y0 + TILE_H + 22
        parts.append(text(x0 + TILE_W / 2, cy, S.NICE[name], 26.5, colour=col,
                          weight="bold", anchor="middle"))
        parts.append(text(x0 + TILE_W / 2, cy + 25,
                          f"{int(r['spiro_atoms'])} spiro · "
                          f"fsp³ {r['fraction_csp3']:.2f}",
                          23.0, colour=S.INK_SOFT, anchor="middle"))
    if len(names) < NCOL:
        x0 = LEFT + (NCOL - 1) * TILE_W
        parts.append(model_card(x0, y0, arm))
        title, sub = CARD[arm]
        cy = y0 + TILE_H + 22
        parts.append(text(x0 + TILE_W / 2, cy, title, 26.5, colour=col,
                          weight="bold", anchor="middle"))
        parts.append(text(x0 + TILE_W / 2, cy + 25, sub, 23.0,
                          colour=S.INK_SOFT, anchor="middle"))

# The only words that are not a label: the key to the circled vertices.
parts.append(f"<circle cx='{LEFT - 16:.1f}' cy='{H - 22:.1f}' r='{MARK_R}' "
             f"fill='none' stroke='{SPIRO_MARK}' stroke-width='{MARK_W}'/>")
parts.append(text(LEFT + 6, H - 15, "spiro centre", 22.0, colour=S.INK_SOFT))

parts.append("</svg>")

svg = "\n".join(parts)
# RDKit writes no font-family on its atom labels, so the viewer's default would
# be used for them and DejaVu for ours; pin both to the panel-set family.
svg = re.sub(r"(<text[^>]*?)(/?>)",
             lambda m: (m.group(1) + (
                 "" if "font-family" in m.group(1)
                 else " font-family='DejaVu Sans, Arial, Helvetica'")
                 + m.group(2)), svg)

os.makedirs(S.FINAL, exist_ok=True)
svg_path = os.path.join(S.FINAL, f"{STEM}.svg")
png_path = os.path.join(S.FINAL, f"{STEM}.png")
with open(svg_path, "w", encoding="utf-8") as fh:
    fh.write(svg)

ink = shutil.which("inkscape")
if ink is None:
    raise SystemExit(f"wrote {svg_path} but Inkscape is not on PATH, so "
                     f"{STEM}.png was not rasterised")
subprocess.run([ink, svg_path, "--export-type=png",
                f"--export-filename={png_path}", f"--export-dpi={DPI}"],
               check=True, capture_output=True)
print(f"  {STEM}.png / {STEM}.svg")
