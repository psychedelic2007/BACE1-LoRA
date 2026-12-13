#!/usr/bin/env python
"""Extract a docked pose from a Vina PDBQT back to a chemically correct SDF.

A PDBQT has no bond orders and no explicit hydrogens, so reading one naively
gives a molecule that is not the molecule that was docked. Meeko embeds the
input SMILES in the PDBQT remarks, so RDKitMolCreate can restore bond orders,
formal charges and hydrogens from it. This matters here because every ligand in
this study is an amidinium (+1): lose that and the ligand is parameterised as a
neutral amidine, which changes the dyad interaction we are measuring.

Writes an SDF with explicit hydrogens plus a JSON record, and verifies the
recovered molecule against the SMILES the docking manifest says was docked.

Usage:
  python extract_pose.py --pdbqt bace1_docking/reference/poses/lanabecestat.pdbqt \
      --pose 1 --expect-smiles "<canonical smiles>" --out bace1_md/ligands/lanabecestat.sdf
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from meeko import PDBQTMolecule, RDKitMolCreate


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inchikey(mol):
    try:
        return Chem.MolToInchiKey(Chem.RemoveHs(mol))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdbqt', required=True)
    ap.add_argument('--pose', type=int, default=1, help='1-based pose index')
    ap.add_argument('--expect-smiles', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    pmol = PDBQTMolecule.from_file(args.pdbqt, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(pmol)
    mols = [m for m in mols if m is not None]
    if not mols:
        raise SystemExit('could not rebuild an RDKit molecule from the PDBQT')
    mol = mols[0]

    n_poses = mol.GetNumConformers()
    if not 1 <= args.pose <= n_poses:
        raise SystemExit(f'pose {args.pose} out of range (1..{n_poses})')

    # keep only the requested conformer
    keep = mol.GetConformer(args.pose - 1)
    single = Chem.Mol(mol)
    single.RemoveAllConformers()
    single.AddConformer(Chem.Conformer(keep), assignId=True)

    # explicit hydrogens, placed on the docked heavy-atom frame
    single = Chem.AddHs(single, addCoords=True)
    Chem.AssignStereochemistryFrom3D(single)

    charge = Chem.GetFormalCharge(single)
    smi = Chem.MolToSmiles(Chem.RemoveHs(single))

    match = None
    if args.expect_smiles:
        ref = Chem.MolFromSmiles(args.expect_smiles)
        match = (ref is not None
                 and Chem.MolToSmiles(ref) == smi)

    # pose score from the PDBQT remarks
    score = None
    for line in Path(args.pdbqt).read_text().splitlines():
        if line.startswith('REMARK VINA RESULT'):
            score = float(line.split()[3])
            break

    w = Chem.SDWriter(str(out))
    single.SetProp('_Name', out.stem)
    w.write(single)
    w.close()

    rec = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(__file__),
        'source_pdbqt': {'path': args.pdbqt, 'sha256': file_hash(args.pdbqt)},
        'pose_index': args.pose,
        'n_poses_in_file': n_poses,
        'vina_score_kcal_per_mol': score,
        'formal_charge': charge,
        'smiles_recovered': smi,
        'smiles_expected': args.expect_smiles,
        'smiles_match': match,
        'inchikey': inchikey(single),
        'n_atoms_with_H': single.GetNumAtoms(),
        'n_heavy_atoms': Chem.RemoveHs(single).GetNumAtoms(),
        'mol_weight': round(Descriptors.MolWt(single), 3),
        'note': ('Bond orders, formal charges and stereochemistry restored from '
                 'the Meeko SMILES remark, not inferred from PDBQT geometry.'),
    }
    rp = out.with_suffix('.json')
    rp.write_text(json.dumps(rec, indent=2))

    print(f'pose {args.pose}/{n_poses}   score {score} kcal/mol')
    print(f'formal charge      : {charge:+d}')
    print(f'heavy atoms        : {rec["n_heavy_atoms"]}   total atoms {rec["n_atoms_with_H"]}')
    print(f'InChIKey           : {rec["inchikey"]}')
    print(f'SMILES match       : {match}')
    print(f'wrote {out} and {rp}')
    if args.expect_smiles and not match:
        print(f'  recovered: {smi}')
        print(f'  expected : {Chem.MolToSmiles(Chem.MolFromSmiles(args.expect_smiles))}')
        raise SystemExit('SMILES mismatch - refusing to proceed')


if __name__ == '__main__':
    main()
