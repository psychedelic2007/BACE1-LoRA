#!/usr/bin/env python3
"""Freeze docked-pose geometry for the Figure 6 panels.

Section 3.2 reports docking entirely as numbers; no panel in the set shows a
pose, and FIGURE_DESCRIPTIONS has carried a standing note that nothing in these
scripts can render one. This prepares the two things a structural figure needs:

  1. PDB copies of the top-ranked (MODEL 1) pose of every ligand carried into
     MD, plus the 8AP redocking control, converted from AutoDock pdbqt so a
     viewer can read them.
  2. The receptor residues each pose contacts, computed here rather than taken
     from any viewer, so the interaction-residue panel is reproducible without
     one.

Which ligands. The ten the manuscript simulates, NOT the best-scoring
molecules in the cohort. POLICY.md withdrew the primary docking endpoint under
amendment A2, and FIGURE_DESCRIPTIONS already records that a ranked hit list
reads as the superiority claim the policy forbids. The ten MD ligands are a
pre-existing selection, so showing them adds no new ranking.

Contacts are the minimum heavy-atom distance from the pose to each receptor
residue, at the same 4.0 A convention the MD contact analysis uses, so the
docked contacts and the MD persistences in
analysis_tier1_100ns/tier1_all_replicates.json can be read side by side.

Writes data/pose_contacts.csv, data/pose_meta.csv and figures/poses/*.pdb.
"""
from __future__ import annotations

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")


import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
DATA = HERE / "data"
POSES = HERE.parent / "poses"
RECEPTOR = WORK / "bace1_receptor" / "2ohm_protein.pdb"
CRYSTAL = WORK / "bace1_receptor" / "8AP_crystal.pdb"
REDOCK = WORK / "bace1_receptor" / "redock_validation" / "8AP_2OHM_redocked.pdbqt"
TIER1 = WORK / "bace1_md" / "analysis_tier1_100ns" / "tier1_all_replicates.json"

CUTOFF_A = 4.0
MD_LIGANDS = ["lora_0040", "lora_0117", "lora_0342",
              "pre_0080", "pre_0385", "pre_0452",
              "atabecestat", "lanabecestat",
              "verubecestat", "elenbecestat"]
THREE_TO_ONE = {
    "ALA": "Ala", "ARG": "Arg", "ASN": "Asn", "ASP": "Asp", "CYS": "Cys",
    "GLN": "Gln", "GLU": "Glu", "GLY": "Gly", "HIS": "His", "ILE": "Ile",
    "LEU": "Leu", "LYS": "Lys", "MET": "Met", "PHE": "Phe", "PRO": "Pro",
    "SER": "Ser", "THR": "Thr", "TRP": "Trp", "TYR": "Tyr", "VAL": "Val",
}


def atom_lines(text: str, first_model_only: bool = True):
    """ATOM/HETATM records, stopping at ENDMDL when asked."""
    out = []
    for line in text.splitlines():
        if line.startswith("ENDMDL") and first_model_only and out:
            break
        if line.startswith(("ATOM", "HETATM")):
            out.append(line)
    return out


def element_of(line: str) -> str:
    """Element from columns 77-78 when present, else from the atom name."""
    e = line[76:78].strip()
    if not e:
        e = line[12:16].strip().lstrip("0123456789")[:1]
    return e.capitalize()


def coords(lines, heavy_only: bool = True) -> np.ndarray:
    xs = []
    for ln in lines:
        if heavy_only and element_of(ln).upper().startswith("H"):
            continue
        xs.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return np.asarray(xs, float)


def to_pdb(lines, resname: str = "LIG") -> str:
    """Rewrite pdbqt/pdb atom records as plain PDB a viewer will accept."""
    out = []
    for i, ln in enumerate(lines, start=1):
        el = element_of(ln)
        if el.upper().startswith("H"):
            continue
        name = ln[12:16].strip()[:4] or el
        out.append(
            f"HETATM{i:5d} {name:<4s}{resname:>3s} X   1    "
            f"{float(ln[30:38]):8.3f}{float(ln[38:46]):8.3f}"
            f"{float(ln[46:54]):8.3f}  1.00  0.00          {el:>2s}")
    out.append("END")
    return "\n".join(out) + "\n"


def main() -> int:
    POSES.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------- receptor, by residue
    rec = atom_lines(RECEPTOR.read_text(), first_model_only=False)
    residues: dict[tuple[str, int, str], list[str]] = {}
    for ln in rec:
        key = (ln[21], int(ln[22:26]), ln[17:20].strip())
        residues.setdefault(key, []).append(ln)
    res_xyz = {k: coords(v) for k, v in residues.items()}
    print(f"receptor: {len(rec)} atoms, {len(residues)} residues")

    manifest = {e["name"]: e for e in
                json.load(open(WORK / "bace1_md" / "md_manifest.json"))}

    jobs = [(name, ROOT / manifest[name]["pdbqt"], "pose") for name in MD_LIGANDS]
    jobs.append(("8AP_crystal", CRYSTAL, "control"))
    jobs.append(("8AP_redocked", REDOCK, "control"))

    contact_rows, meta_rows = [], []
    for name, path, kind in jobs:
        if not path.exists():
            print(f"  MISSING {name}: {path}")
            return 1
        lines = atom_lines(path.read_text(), first_model_only=True)
        if name == "8AP_crystal":            # crystal file holds only the ligand
            lines = [l for l in lines if l.startswith("HETATM")] or lines
        lig = coords(lines)
        if len(lig) == 0:
            print(f"  EMPTY {name}")
            return 1

        (POSES / f"{name}.pdb").write_text(to_pdb(lines))

        n_contacts = 0
        for (chain, resid, resname), xyz in res_xyz.items():
            if len(xyz) == 0:
                continue
            d = float(np.sqrt(((xyz[:, None, :] - lig[None, :, :]) ** 2)
                              .sum(-1)).min())
            if d <= CUTOFF_A:
                n_contacts += 1
                contact_rows.append(dict(
                    ligand=name, kind=kind, chain=chain, resid=resid,
                    resname=resname,
                    label=f"{THREE_TO_ONE.get(resname, resname.title())}{resid}",
                    min_dist_A=round(d, 3)))

        meta = manifest.get(name, {})
        meta_rows.append(dict(
            ligand=name, kind=kind, n_heavy_atoms=len(lig),
            n_contact_residues=n_contacts,
            vina=meta.get("vina"), asp32=meta.get("asp32"),
            asp228=meta.get("asp228"), arm=meta.get("arm"),
            source=str(path.relative_to(ROOT))))
        print(f"  {name:14s} {len(lig):3d} heavy atoms, "
              f"{n_contacts:2d} residues within {CUTOFF_A} A")

    cont = pd.DataFrame(contact_rows)
    cont.to_csv(DATA / "pose_contacts.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(DATA / "pose_meta.csv", index=False)

    # ---- the dyad must be contacted by the control, or the geometry is wrong
    ctrl = cont[cont.ligand == "8AP_redocked"].label.tolist()
    for need in ("Asp32", "Asp228"):
        if need not in ctrl:
            print(f"FAILED: redocked 8AP does not contact {need} "
                  f"within {CUTOFF_A} A -- geometry or frame mismatch")
            return 1

    print(f"\nwrote {DATA/'pose_contacts.csv'} ({len(cont)} contacts), "
          f"{DATA/'pose_meta.csv'}, and {len(jobs)} PDBs to {POSES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
