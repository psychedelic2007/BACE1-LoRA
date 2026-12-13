#!/usr/bin/env python3
"""Pose geometry taken from the user's own docking complexes.

bace1_docking/<ligand>_dock.pdb are the protein+ligand complexes the PyMOL
sessions (*_DOCK_PROTEIN_UNL_A_1.pse) were built from: protein in chain A,
the docked ligand as resname UNL. This reads the ligand straight out of them,
so the panel shows exactly the pose in those sessions and nothing else.

Why this is not the same as prep_poses_ext.py. Seven of the ten complexes hold
the identical pose that file uses. The three lora ligands do not: the
complexes use stereoisomer s1, while md_manifest.json - and therefore the
molecule actually simulated - uses the best-scoring stereoisomer (s2, s2, s4).
Both are genuine Vina output for the same parent; they are different
stereoisomers of it. This script records which pdbqt file and MODEL each
complex corresponds to, and its Vina score, by matching coordinates, so the
difference is visible rather than assumed.

The protein in every complex is bit-identical to bace1_receptor/2ohm_protein.pdb
(377 CA, max deviation 0.0000 A), so contacts and the render camera are
computed against that receptor exactly as for the other panels.

Writes data/pose_contacts_cpx.csv, data/pose_meta_cpx.csv and
figures/poses/<ligand>_cpx.pdb.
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

from prep_poses import CUTOFF_A, RECEPTOR, THREE_TO_ONE, atom_lines, coords

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
DATA = HERE / "data"
POSES = HERE.parent / "poses"
DOCKDIR = WORK / "bace1_docking"
TIER1 = WORK / "bace1_md" / "analysis_tier1_100ns" / "tier1_all_replicates.json"

ORDER = ["lora_0040", "lora_0117", "lora_0342",
         "pre_0080", "pre_0385", "pre_0452",
         "atabecestat", "lanabecestat", "verubecestat", "elenbecestat"]


def heavy(lines):
    out = []
    for l in lines:
        e = (l[76:78].strip() or l[12:16].strip().lstrip("0123456789")[:1])
        if not e.upper().startswith("H"):
            out.append(l)
    return out


def ligand_lines(path: Path):
    return heavy([l for l in path.read_text().splitlines()
                  if l[:6].strip() in ("ATOM", "HETATM")
                  and l[17:20].strip() == "UNL"])


def to_pdb(lines) -> str:
    out = []
    for i, l in enumerate(lines, 1):
        e = (l[76:78].strip() or l[12:16].strip().lstrip("0123456789")[:1]).capitalize()
        out.append(f"HETATM{i:5d} {l[12:16].strip()[:4]:<4s}LIG X   1    "
                   f"{float(l[30:38]):8.3f}{float(l[38:46]):8.3f}"
                   f"{float(l[46:54]):8.3f}  1.00  0.00          {e:>2s}")
    return "\n".join(out + ["END"]) + "\n"


def pdbqt_models(p: Path):
    cur, out, sc = [], [], None
    for l in p.read_text().splitlines():
        if l.startswith("MODEL"):
            cur, sc = [], None
        elif l.startswith("REMARK VINA RESULT"):
            sc = float(l.split()[3])
        elif l[:6].strip() in ("ATOM", "HETATM"):
            e = (l[76:78].strip() or l[12:16].strip()[:1]).upper()
            if not e.startswith("H"):
                cur.append((float(l[30:38]), float(l[38:46]), float(l[46:54])))
        elif l.startswith("ENDMDL"):
            out.append((sc, np.asarray(cur, float)))
    return out


def main() -> int:
    POSES.mkdir(parents=True, exist_ok=True)

    rec = atom_lines(RECEPTOR.read_text(), first_model_only=False)
    residues: dict[tuple[str, int, str], list[str]] = {}
    for l in rec:
        residues.setdefault((l[21], int(l[22:26]), l[17:20].strip()), []).append(l)
    res_xyz = {k: coords(v) for k, v in residues.items()}
    dy = {r: np.asarray([(float(l[30:38]), float(l[38:46]), float(l[46:54]))
                         for l in rec if l[17:20].strip() == "ASP"
                         and int(l[22:26]) == r and l[12:16].strip() in ("OD1", "OD2")],
                        float) for r in (32, 228)}

    man = {e["name"]: e for e in json.load(open(WORK / "bace1_md" / "md_manifest.json"))}
    t1 = json.load(open(TIER1))
    simulated = set(t1) if isinstance(t1, dict) else {r["system"] for r in t1}

    contact_rows, meta_rows = [], []
    for name in ORDER:
        cpx = DOCKDIR / f"{name}_dock.pdb"
        if not cpx.exists():
            print(f"  MISSING {cpx}")
            return 1
        lines = ligand_lines(cpx)
        lig = np.asarray([(float(l[30:38]), float(l[38:46]), float(l[46:54]))
                          for l in lines], float)
        if len(lig) == 0:
            print(f"  no UNL atoms in {cpx}")
            return 1
        (POSES / f"{name}_cpx.pdb").write_text(to_pdb(lines))

        # which Vina pdbqt and MODEL is this, and what did it score?
        src = Path(man[name]["pdbqt"])
        cands = sorted((ROOT / src.parent).glob("*.pdbqt"))
        tag = name.split("_")[-1]
        cands = [c for c in cands if tag.lower() in c.name.lower()] or cands
        hit = None
        for c in cands:
            for i, (sc, xyz) in enumerate(pdbqt_models(c), 1):
                if len(xyz) == len(lig) and np.linalg.norm(
                        xyz.mean(0) - lig.mean(0)) < 0.01:
                    hit = (c, i, sc)
                    break
            if hit:
                break
        if hit is None:
            print(f"  {name}: no pdbqt MODEL matches the complex")
            return 1
        pdbqt, model, vina = hit

        n = 0
        for (chain, resid, resname), xyz in res_xyz.items():
            if len(xyz) == 0:
                continue
            dm = np.linalg.norm(xyz[:, None] - lig[None], axis=-1)
            d = float(dm.min())
            if d <= CUTOFF_A:
                n += 1
                # anchor the label on the residue atom that makes the contact
                ax_, ay_, az_ = xyz[int(np.unravel_index(dm.argmin(), dm.shape)[0])]
                contact_rows.append(dict(
                    ligand=name, chain=chain, resid=resid, resname=resname,
                    label=f"{THREE_TO_ONE.get(resname, resname.title())}{resid}",
                    min_dist_A=round(d, 3),
                    ax=round(float(ax_), 3), ay=round(float(ay_), 3),
                    az=round(float(az_), 3)))

        d32 = float(np.linalg.norm(dy[32][:, None] - lig[None], axis=-1).min())
        d228 = float(np.linalg.norm(dy[228][:, None] - lig[None], axis=-1).min())
        same = (abs(d32 - man[name]["asp32"]) < 0.02
                and abs(d228 - man[name]["asp228"]) < 0.02)
        meta_rows.append(dict(
            ligand=name, arm=man[name].get("arm"), simulated=name in simulated,
            n_heavy_atoms=len(lig), n_contact_residues=n, vina=vina,
            asp32=round(d32, 3), asp228=round(d228, 3),
            dyad_both=bool(max(d32, d228) <= CUTOFF_A),
            pdbqt=pdbqt.name, model=model,
            same_as_simulated=bool(same),
            source=str(cpx.relative_to(ROOT))))
        flag = "" if same else "   <-- different stereoisomer from the simulated one"
        print(f"  {name:14s} {len(lig):3d} heavy, {n:2d} contacts, "
              f"Asp32 {d32:5.2f} Asp228 {d228:5.2f}, "
              f"{pdbqt.name} MODEL {model} vina {vina}{flag}")

    cont = pd.DataFrame(contact_rows)
    cont.to_csv(DATA / "pose_contacts_cpx.csv", index=False)
    mt = pd.DataFrame(meta_rows)
    mt.to_csv(DATA / "pose_meta_cpx.csv", index=False)
    diff = mt.loc[~mt.same_as_simulated, "ligand"].tolist()
    print(f"\nwrote pose_contacts_cpx.csv ({len(cont)} contacts), pose_meta_cpx.csv")
    print(f"poses differing from the simulated stereoisomer: "
          f"{', '.join(diff) if diff else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
