#!/usr/bin/env python3
"""Pose geometry for the extended docking panel (fig8): all ten ligands.

prep_poses.py freezes the EIGHT ligands carried into MD, because Figure 6 sets
docked contacts against MD persistence and only those eight have both halves.
This panel is a different question - what the docking actually produced for
every molecule docked, clinical comparators included - so it adds verubecestat
and elenbecestat, which were docked but never simulated.

Writes its own data/pose_contacts_ext.csv and data/pose_meta_ext.csv so that
Figure 6, fig6b and fig6c keep reading the eight-ligand files unchanged.

Vina score and the dyad distances for the two extra ligands are computed here
from the pdbqt itself (REMARK VINA RESULT of MODEL 1 and the heavy-atom
minimum to the Asp32/Asp228 carboxyl oxygens), because md_manifest.json only
describes the simulated systems.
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

from prep_poses import (CUTOFF_A, MD_LIGANDS, RECEPTOR, THREE_TO_ONE,
                        atom_lines, coords, to_pdb)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
DATA = HERE / "data"
POSES = HERE.parent / "poses"
REFDIR = WORK / "bace1_docking" / "reference" / "poses"
TIER1 = WORK / "bace1_md" / "analysis_tier1_100ns" / "tier1_all_replicates.json"

EXTRA = ["verubecestat", "elenbecestat"]
ALL_LIGANDS = MD_LIGANDS[:6] + ["atabecestat", "lanabecestat"] + EXTRA


def vina_of(path: Path) -> float | None:
    for ln in path.read_text().splitlines():
        if ln.startswith("REMARK VINA RESULT"):
            return float(ln.split()[3])
        if ln.startswith("ENDMDL"):
            break
    return None


def dyad_oxygens() -> dict[int, np.ndarray]:
    out: dict[int, list] = {32: [], 228: []}
    for ln in RECEPTOR.read_text().splitlines():
        if (ln.startswith("ATOM") and ln[17:20] == "ASP" and ln[21] == "A"
                and int(ln[22:26]) in out
                and ln[12:16].strip() in ("OD1", "OD2")):
            out[int(ln[22:26])].append(
                (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return {k: np.asarray(v, float) for k, v in out.items()}


def main() -> int:
    POSES.mkdir(parents=True, exist_ok=True)
    rec = atom_lines(RECEPTOR.read_text(), first_model_only=False)
    residues: dict[tuple[str, int, str], list[str]] = {}
    for ln in rec:
        residues.setdefault((ln[21], int(ln[22:26]), ln[17:20].strip()),
                            []).append(ln)
    res_xyz = {k: coords(v) for k, v in residues.items()}
    dyad = dyad_oxygens()

    manifest = {e["name"]: e for e in
                json.load(open(WORK / "bace1_md" / "md_manifest.json"))}
    # md_manifest.json lists every docking candidate, verubecestat and
    # elenbecestat included; only these eight were carried to 100 ns.
    t1 = json.load(open(TIER1))
    simulated = set(t1) if isinstance(t1, dict) else {r["system"] for r in t1}
    print(f"  100 ns systems: {len(simulated)}")

    contact_rows, meta_rows = [], []
    for name in ALL_LIGANDS:
        if name in manifest:
            path = ROOT / manifest[name]["pdbqt"]
            arm = manifest[name].get("arm")
        else:
            path = REFDIR / f"{name}.pdbqt"
            arm = "clinical"
        if not path.exists():
            print(f"  MISSING {name}: {path}")
            return 1

        lines = atom_lines(path.read_text(), first_model_only=True)
        lig = coords(lines)
        if len(lig) == 0:
            print(f"  EMPTY {name}")
            return 1
        (POSES / f"{name}.pdb").write_text(to_pdb(lines))

        n = 0
        for (chain, resid, resname), xyz in res_xyz.items():
            if len(xyz) == 0:
                continue
            dm = np.sqrt(((xyz[:, None, :] - lig[None, :, :]) ** 2).sum(-1))
            d = float(dm.min())
            if d <= CUTOFF_A:
                n += 1
                ax_, ay_, az_ = xyz[int(np.unravel_index(dm.argmin(), dm.shape)[0])]
                contact_rows.append(dict(
                    ligand=name, chain=chain, resid=resid, resname=resname,
                    label=f"{THREE_TO_ONE.get(resname, resname.title())}{resid}",
                    min_dist_A=round(d, 3),
                    ax=round(float(ax_), 3), ay=round(float(ay_), 3),
                    az=round(float(az_), 3)))

        d32 = float(np.sqrt(((dyad[32][:, None, :] - lig[None, :, :]) ** 2)
                            .sum(-1)).min())
        d228 = float(np.sqrt(((dyad[228][:, None, :] - lig[None, :, :]) ** 2)
                             .sum(-1)).min())
        meta_rows.append(dict(
            ligand=name, arm=arm, simulated=name in simulated,
            n_heavy_atoms=len(lig), n_contact_residues=n,
            vina=manifest[name]["vina"] if name in manifest else vina_of(path),
            asp32=round(d32, 3), asp228=round(d228, 3),
            dyad_both=bool(max(d32, d228) <= CUTOFF_A),
            source=str(path.relative_to(ROOT))))
        flag = "" if max(d32, d228) <= CUTOFF_A else "   <- not both within 4 A"
        print(f"  {name:14s} {len(lig):3d} heavy, {n:2d} contacts, "
              f"Asp32 {d32:5.2f}  Asp228 {d228:5.2f}{flag}")

    # Cross-check the eight shared ligands against the frozen manifest values.
    mt = pd.DataFrame(meta_rows).set_index("ligand")
    for name in MD_LIGANDS:
        for key in ("asp32", "asp228"):
            a, b = float(mt.loc[name, key]), float(manifest[name][key])
            if abs(a - b) > 0.011:
                print(f"FAILED: {name} {key} {a:.3f} vs manifest {b:.3f}")
                return 1
    print("  dyad distances reproduce md_manifest.json for all 8 shared ligands")

    cont = pd.DataFrame(contact_rows)
    cont.to_csv(DATA / "pose_contacts_ext.csv", index=False)
    mt.reset_index().to_csv(DATA / "pose_meta_ext.csv", index=False)
    print(f"\nwrote pose_contacts_ext.csv ({len(cont)} contacts) and "
          f"pose_meta_ext.csv ({len(mt)} ligands)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
