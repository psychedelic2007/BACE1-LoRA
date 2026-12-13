#!/usr/bin/env python3
"""Render the docked poses with VMD + Tachyon, headless.

No PyMOL or ChimeraX is installed here, which is why FIGURE_DESCRIPTIONS has
carried a standing note that no structural rendering of the binding site
exists. VMD 1.9.3 and its bundled Tachyon raytracer are installed, and both run
without a display, so the note can be retired.

Produces, into figures/final:
  fig6a  the 8AP redocking control, crystal pose against redocked pose
  fig6b_<ligand>  one tile per simulated ligand, rendered on a COMMON camera
  fig8_<ligand>  --set ext: the same, for all TEN docked ligands, so the
                 clinical comparators that were never simulated (verubecestat,
                 elenbecestat) are shown beside the eight

The camera is set explicitly from the pose centroid rather than by
`display resetview`, because resetview frames whatever is loaded and would give
each ligand a different view, making the tiles incomparable.

Usage:  python render_poses.py [--set md|ext] [--rot-x D] [--rot-y D]
                               [--rot-z D] [--scale S]
"""
from __future__ import annotations

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")


import argparse
import subprocess
import tempfile
import sys
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
POSES = HERE.parent / "poses"
FINAL = HERE.parent / "final"
SCRATCH = Path(os.environ.get(
    "VMD_SCRATCH", os.path.join(tempfile.gettempdir(), "bace1_vmd")))
RECEPTOR = WORK / "bace1_receptor" / "2ohm_protein.pdb"
TACHYON = "/usr/local/lib/vmd/tachyon_LINUXAMD64"

LIGANDS = ["lora_0040", "lora_0117", "lora_0342",
           "pre_0080", "pre_0385", "pre_0452",
           "atabecestat", "lanabecestat",
           "verubecestat", "elenbecestat"]
# --set ext: every ligand that was docked. All ten are now carried to 100 ns,
# so this set is the same as the MD set; it is kept so the ext figure keeps
# its own filenames.
LIGANDS_EXT = LIGANDS
# --set cpx: the same ten, but the pose taken from the user's own docking
# complexes (bace1_docking/<lig>_dock.pdb, the PyMOL sessions' source).
LIGANDS_CPX = LIGANDS_EXT
# panelstyle's arm palette, as RGB for VMD's custom colour slots.
ARM_RGB = {"adapted": (0.835, 0.369, 0.000),      # #D55E00
           "unadapted": (0.106, 0.424, 0.659),    # #1B6CA8
           "clinical": (0.000, 0.620, 0.451),     # #009E73
           "crystal": (0.42, 0.42, 0.46),         # 8AP crystal reference
           "dyad": (0.639, 0.071, 0.122),         # Asp32 / Asp228
           "site": (0.58, 0.60, 0.64)}            # other contact residues


def arm_of(name: str) -> str:
    if name.startswith("lora"):
        return "adapted"
    if name.startswith("pre_"):
        return "unadapted"
    return "clinical"


def dyad_centroid() -> np.ndarray:
    """Centroid of the Asp32/Asp228 carboxyl groups."""
    xs = []
    for ln in RECEPTOR.read_text().splitlines():
        if (ln.startswith("ATOM") and ln[17:20].strip() == "ASP"
                and int(ln[22:26]) in (32, 228)
                and ln[12:16].strip() in ("CG", "OD1", "OD2")):
            xs.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return np.asarray(xs, float).mean(0)


def centroid(pdb: Path) -> np.ndarray:
    xs = [(float(l[30:38]), float(l[38:46]), float(l[46:54]))
          for l in pdb.read_text().splitlines()
          if l.startswith(("ATOM", "HETATM"))]
    return np.asarray(xs, float).mean(0)


def rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    def R(a, axis):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        if axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R(rz, "z") @ R(ry, "y") @ R(rx, "x")


def tcl_matrix(name: str, m: np.ndarray) -> str:
    rows = " ".join("{" + " ".join(f"{v:.6f}" for v in r) + "}" for r in m)
    return f"molinfo top set {name} {{{{{rows}}}}}"


def camera(centre, rot, scale) -> list[str]:
    cen = np.eye(4); cen[:3, 3] = -np.asarray(centre)
    rot4 = np.eye(4); rot4[:3, :3] = rot
    sca = np.eye(4) * scale; sca[3, 3] = 1.0
    return ["foreach m [molinfo list] {", "  mol top $m",
            "  " + tcl_matrix("center_matrix", cen),
            "  " + tcl_matrix("rotate_matrix", rot4),
            "  " + tcl_matrix("scale_matrix", sca),
            "  " + tcl_matrix("global_matrix", np.eye(4)), "}"]


def render(tcl: list[str], stem: str, res=(1400, 1400)) -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    dat = SCRATCH / f"{stem}.dat"
    script = SCRATCH / f"{stem}.tcl"
    script.write_text("\n".join(tcl + [f'render Tachyon {dat}', "quit"]) + "\n")
    subprocess.run(["vmd", "-dispdev", "text", "-e", str(script)],
                   capture_output=True, text=True, timeout=600)
    if not dat.exists():
        raise RuntimeError(f"VMD produced no scene for {stem}")
    tga = SCRATCH / f"{stem}.tga"
    subprocess.run([TACHYON, str(dat), "-format", "TARGA",
                    "-res", str(res[0]), str(res[1]),
                    "-aasamples", "8", "-o", str(tga)],
                   capture_output=True, text=True, timeout=900)
    from PIL import Image
    out = FINAL / f"{stem}.png"
    FINAL.mkdir(parents=True, exist_ok=True)
    Image.open(tga).convert("RGB").save(out)
    return out


HEADER = [
    "display projection Orthographic",
    "display depthcue off",
    "display rendermode GLSL",
    "axes location off",
    "color Display Background white",
    "display shadows off",
    "display ambientocclusion off",
]


def colour_defs() -> list[str]:
    out, ids = [], {}
    for i, (k, (r, g, b)) in enumerate(ARM_RGB.items(), start=20):
        out.append(f"color change rgb {i} {r:.3f} {g:.3f} {b:.3f}")
        ids[k] = i
    return out, ids


def load_protein(contact_resids: list[int], dyad_id: int,
                 site_id: int) -> list[str]:
    """Cartoon limited to the cleft, plus only the residues this pose touches.

    The contact list is passed in from data/pose_contacts.csv rather than
    chosen with a `within` selection, because VMD cannot select across
    molecules and because the figure should show the same residues the
    interaction panel counts.
    """
    others = " ".join(str(r) for r in sorted(set(contact_resids) - {32, 228}))
    reps = [
        f"mol new {RECEPTOR} type pdb waitfor all",
        "mol delrep 0 top",
        # cartoon, cropped to the cleft so the fold does not swamp the site
        "mol representation NewCartoon 0.28 12.0 4.1 0",
        "mol color ColorID 6",
        "mol selection {protein and same residue as (within 14 of resid 32 228)}",
        "mol material Transparent",
        "mol addrep top",
    ]
    if others:
        reps += [
            "mol representation Licorice 0.09 24.0 24.0",
            f"mol color ColorID {site_id}",
            f"mol selection {{sidechain and noh and resid {others}}}",
            "mol material AOChalky",
            "mol addrep top",
        ]
    reps += [
        # the catalytic dyad, deliberately heavier and its own colour
        "mol representation Licorice 0.20 24.0 24.0",
        f"mol color ColorID {dyad_id}",
        "mol selection {resid 32 228 and noh and (sidechain or name CA)}",
        "mol material AOChalky",
        "mol addrep top",
    ]
    return reps


def load_ligand(pdb: Path, colour_id: int, radius=0.20) -> list[str]:
    return [
        f"mol new {pdb} type pdb waitfor all",
        "mol delrep 0 top",
        f"mol representation Licorice {radius} 24.0 24.0",
        f"mol color ColorID {colour_id}",
        "mol selection {all}",
        "mol material AOChalky",
        "mol addrep top",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rot-x", type=float, default=0.0)
    ap.add_argument("--rot-y", type=float, default=0.0)
    ap.add_argument("--rot-z", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.055)
    ap.add_argument("--only", default=None)
    ap.add_argument("--set", dest="which", choices=("md", "ext", "cpx"),
                    default="md",
                    help="md: the 8 simulated ligands (fig6b tiles). "
                         "ext: all 10, pose from the manifest pdbqt (fig8). "
                         "cpx: all 10, pose from the user's docking "
                         "complexes (fig9).")
    a = ap.parse_args()

    ligands = {"md": LIGANDS, "ext": LIGANDS_EXT, "cpx": LIGANDS_CPX}[a.which]
    prefix = {"md": "fig6b", "ext": "fig8", "cpx": "fig9"}[a.which]
    contacts_csv = {"md": "pose_contacts.csv", "ext": "pose_contacts_ext.csv",
                    "cpx": "pose_contacts_cpx.csv"}[a.which]
    suffix = "_cpx" if a.which == "cpx" else ""

    cents = np.array([centroid(POSES / f"{n}{suffix}.pdb") for n in ligands])
    dyad = dyad_centroid()
    centre = 0.5 * (cents.mean(0) + dyad)
    rot = rot_matrix(a.rot_x, a.rot_y, a.rot_z)
    print(f"camera centre {np.round(centre, 2)}  "
          f"rot=({a.rot_x},{a.rot_y},{a.rot_z})  scale={a.scale}")

    cdefs, cid = colour_defs()
    import pandas as pd
    contacts = pd.read_csv(HERE / "data" / contacts_csv)

    def resids_for(lig: str) -> list[int]:
        return contacts.loc[contacts.ligand == lig, "resid"].astype(int).tolist()

    made = []
    # ---- fig6a: the redocking control --------------------------------------
    if a.which == "md" and a.only in (None, "fig6a"):
        tcl = HEADER + cdefs + load_protein(
            resids_for("8AP_redocked") + resids_for("8AP_crystal"),
            cid["dyad"], cid["site"])
        tcl += load_ligand(POSES / "8AP_crystal.pdb", cid["crystal"], 0.16)
        tcl += load_ligand(POSES / "8AP_redocked.pdb", cid["clinical"], 0.20)
        tcl += camera(0.5 * (centroid(POSES / "8AP_crystal.pdb") + dyad),
                      rot, a.scale * 1.55)
        made.append(render(tcl, "fig6a"))

    # ---- tiles: one per ligand, common camera ------------------------------
    for name in ligands:
        stem = f"{prefix}_{name}"
        if a.only not in (None, prefix, stem):
            continue
        tcl = HEADER + cdefs + load_protein(resids_for(name), cid["dyad"],
                                            cid["site"])
        tcl += load_ligand(POSES / f"{name}{suffix}.pdb", cid[arm_of(name)])
        tcl += camera(centre, rot, a.scale)
        made.append(render(tcl, stem))

    for p in made:
        print(f"  {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
