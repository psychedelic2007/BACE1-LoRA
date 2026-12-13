#!/usr/bin/env python3
"""Prepare and quality-check 3D coordinates for BACE1 screening ligands.

Inputs: selected_500.csv from select_bace1_novel_500.py.
Output: one H-explicit 3D SDF per accepted ligand, combined geometry-pass SDF,
        all-candidate QC CSV, and reproducibility JSON.

IMPORTANT: The supplied SMILES protonation/tautomer state is retained, NOT
predicted at BACE1 assay pH. These coordinates are not docked poses, do not
establish aqueous stability, binding affinity or synthetic accessibility.

Dependencies: rdkit, pandas, numpy. No network calls.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.error')


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable_seed(smiles, seed):
    part = int(hashlib.sha256(smiles.encode()).hexdigest()[:8], 16)
    return (part + seed) % 2147483646 + 1


def assigned_chiral(mol):
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False))


def undefined_stereo(mol):
    chiral = [(i, t) for i, t in Chem.FindMolChiralCenters(mol, includeUnassigned=True)
              if t == '?']
    dbonds = []
    for info in Chem.FindPotentialStereo(mol):
        if info.type == Chem.StereoType.Bond_Double and info.specified != Chem.StereoSpecified.Specified:
            dbonds.append(int(info.centeredOn))
    return chiral, dbonds


def from_3d_chirality(mol_with_h, cid):
    # Infer stereocenters independently from 3D coordinates instead of simply
    # trusting retained 2D chiral tags.
    copy = Chem.Mol(mol_with_h)
    conf = Chem.Conformer(mol_with_h.GetConformer(cid))
    copy.RemoveAllConformers()
    copy.AddConformer(conf, assignId=True)
    heavy = Chem.RemoveHs(copy)
    for atom in heavy.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in heavy.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(heavy)
    return dict(Chem.FindMolChiralCenters(heavy, includeUnassigned=False))


def geometry_metrics(mol, cid):
    xyz = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=float)
    if not np.all(np.isfinite(xyz)):
        return float('inf'), 0.0
    planarity = 0.0
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) < 5 or not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        points = xyz[list(ring)]
        centered = points - points.mean(axis=0)
        _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
        residuals = centered @ vh[-1]
        planarity = max(planarity, float(np.sqrt(np.mean(residuals ** 2))))
    heavy_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    dist_graph = Chem.GetDistanceMatrix(mol)
    shortest = float('inf')
    for i, a in enumerate(heavy_indices):
        for b in heavy_indices[i+1:]:
            # Ignore 1-4 bonded topology and closer; detect only severe nonlocal overlap.
            if dist_graph[a, b] <= 3:
                continue
            shortest = min(shortest, float(np.linalg.norm(xyz[a]-xyz[b])))
    return planarity, shortest


def prepare_one(smiles, candidate_id, args):
    data = {'candidate_id': candidate_id, 'canonical_smiles': smiles,
            'status': 'fail', 'reason': '', 'rdkit_conformers': 0,
            'converged_conformers': 0, 'mmff94s_energy_kcal_mol': None,
            'aromatic_planarity_rms_max_A': None,
            'min_nonlocal_heavy_distance_A': None,
            'formal_charge': None, 'undefined_stereocenters': None,
            'undefined_double_bond_stereo': None,
            'protonation_state_verified': False,
            'stereo_3d_checked': False,
            '3d_stereo_agrees_with_smiles': None}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        data['reason'] = 'cannot_parse_smiles'
        return data, None
    Chem.SanitizeMol(mol)
    expected_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    data['canonical_smiles'] = expected_smi
    data['formal_charge'] = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    chiral_unknown, bond_unknown = undefined_stereo(mol)
    data['undefined_stereocenters'] = len(chiral_unknown)
    data['undefined_double_bond_stereo'] = len(bond_unknown)
    if chiral_unknown or bond_unknown:
        data['reason'] = 'undefined_stereochemistry'
        return data, None
    expected_chiral = assigned_chiral(Chem.Mol(mol))
    with_h = Chem.AddHs(mol)
    if not AllChem.MMFFHasAllMoleculeParams(with_h):
        data['reason'] = 'mmff94s_parameters_missing'
        return data, None
    params = AllChem.ETKDGv3()
    params.randomSeed = stable_seed(expected_smi, args.seed)
    params.numThreads = 1
    params.maxIterations = 250
    params.enforceChirality = True
    params.pruneRmsThresh = 0.35
    if hasattr(params, 'useSmallRingTorsions'):
        params.useSmallRingTorsions = True
    ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=args.conformers, params=params))
    data['rdkit_conformers'] = len(ids)
    if not ids:
        data['reason'] = 'embedding_failed'
        return data, None
    opt = AllChem.MMFFOptimizeMoleculeConfs(with_h, numThreads=1, maxIters=500,
                                            mmffVariant='MMFF94s')
    acceptable = []
    failures = set()
    for cid, (status, energy) in zip(ids, opt):
        if status != 0 or not math.isfinite(float(energy)):
            failures.add('mmff_not_converged')
            continue
        data['converged_conformers'] += 1
        planarity, clash = geometry_metrics(with_h, cid)
        if planarity > args.max_planarity_A:
            failures.add('aromatic_nonplanar')
            continue
        if clash < args.min_nonlocal_distance_A:
            failures.add('severe_nonlocal_overlap')
            continue
        inferred = from_3d_chirality(with_h, cid)
        if any(inferred.get(i) != tag for i, tag in expected_chiral.items()):
            failures.add('3d_chirality_mismatch')
            continue
        acceptable.append((float(energy), cid, planarity, clash))
    data['stereo_3d_checked'] = True
    if not acceptable:
        data['reason'] = ';'.join(sorted(failures)) or 'no_acceptable_conformer'
        return data, None
    energy, cid, planarity, clash = min(acceptable, key=lambda t: t[0])
    data['status'] = 'geometry_pass'
    data['reason'] = 'requires_pH_specific_protonation_review_before_docking'
    data['3d_stereo_agrees_with_smiles'] = True
    data['mmff94s_energy_kcal_mol'] = round(energy, 4)
    data['aromatic_planarity_rms_max_A'] = round(planarity, 4)
    data['min_nonlocal_heavy_distance_A'] = None if math.isinf(clash) else round(clash, 4)
    written = Chem.Mol(with_h)
    selected = Chem.Conformer(with_h.GetConformer(cid))
    written.RemoveAllConformers()
    written.AddConformer(selected, assignId=True)
    written.SetProp('_Name', candidate_id)
    written.SetProp('candidate_id', candidate_id)
    written.SetProp('input_isomeric_smiles', expected_smi)
    written.SetProp('selected_MMFF94s_energy_kcal_mol', str(round(energy, 4)))
    written.SetProp('protonation_state_verified', 'false')
    written.SetProp('provenance', 'RDKit ETKDGv3 then MMFF94s; unbound ligand conformer')
    return data, written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--conformers', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-planarity-A', type=float, default=0.15)
    parser.add_argument('--min-nonlocal-distance-A', type=float, default=1.6)
    parser.add_argument('--limit', type=int, default=0, help='For quick tests only (0 = all)')
    args = parser.parse_args()
    if args.conformers < 1:
        parser.error('--conformers must be at least 1')
    if not args.input.exists():
        parser.error(f'File not found: {args.input}')
    df = pd.read_csv(args.input, keep_default_na=False)
    if 'candidate_id' not in df or 'canonical_smiles' not in df:
        parser.error('Input must contain candidate_id and canonical_smiles columns')
    if df['candidate_id'].duplicated().any():
        parser.error('Duplicate candidate_id values; identifiers must be unique')
    if args.limit:
        df = df.iloc[:args.limit].copy()
    args.outdir.mkdir(parents=True, exist_ok=True)
    indiv = args.outdir / 'sdf_individual'
    indiv.mkdir(parents=True, exist_ok=True)
    qc_rows = []
    whole_sdf = args.outdir / 'geometry_pass_unbound_ligands.sdf'
    sdwriter = Chem.SDWriter(str(whole_sdf))
    try:
        for rownum, row in enumerate(df.itertuples(index=False), 1):
            rec = row._asdict()
            mol_id = str(rec['candidate_id'])
            smiles = str(rec['canonical_smiles'])
            try:
                data, mol = prepare_one(smiles, mol_id, args)
            except Exception as exc:
                data = {'candidate_id': mol_id, 'canonical_smiles': smiles, 'status': 'fail',
                        'reason': 'exception_' + type(exc).__name__, 'detail': str(exc)[:180]}
                mol = None
            qc_rows.append(data)
            if mol is not None:
                sdwriter.write(mol)
                safe_id = ''.join(c for c in mol_id if c.isalnum() or c in '-_')
                if not safe_id:
                    raise ValueError('Empty safe identifier')
                fp = indiv / f'{safe_id}.sdf'
                writer = Chem.SDWriter(str(fp))
                writer.write(mol)
                writer.close()
            if rownum % 50 == 0 or rownum == len(df):
                print(f'Processed {rownum}/{len(df)}; geometry_pass = {sum(x["status"] == "geometry_pass" for x in qc_rows)}', flush=True)
    finally:
        sdwriter.close()
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(args.outdir / 'geometry_qc_all.csv', index=False)
    failures = qc.loc[qc['status'] != 'geometry_pass'].copy()
    failures.to_csv(args.outdir / 'geometry_failures.csv', index=False)
    passed = qc.loc[qc['status'] == 'geometry_pass'].copy()
    passed.to_csv(args.outdir / 'geometry_pass_manifest.csv', index=False)
    report = {
        'input_sha256': file_hash(args.input),
        'rdkit_version': rdkit.__version__,
        'input_count': len(df),
        'geometry_pass_count': len(passed),
        'geometry_failure_count': len(failures),
        'reason_counts': qc['reason'].value_counts(dropna=False).to_dict(),
        'conformers_attempted_per_ligand': args.conformers,
        'random_seed': args.seed,
        'max_aromatic_planarity_rms_A': args.max_planarity_A,
        'min_nonlocal_heavy_separation_A': args.min_nonlocal_distance_A,
        'energy_method': 'RDKit MMFF94s in vacuo; not comparable binding energy',
        '3d_method': 'RDKit ETKDGv3, lowest MMFF94s energy among converged geometry-valid conformers',
        'explicit_hydrogens_in_sdf': True,
        'stereo_policy': 'Withhold unresolved chiral/double-bond stereo; verify specified center tags from 3D',
        'protonation_policy': 'SMILES state kept unchanged; protonation at BACE1 assay pH NOT validated',
        'docking_ready': False,
        'next_gate': 'Protonation/tautomer preparation at chosen assay pH, receptor and co-crystal redocking validation',
    }
    (args.outdir / 'geometry_qc_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('input_count', 'geometry_pass_count', 'geometry_failure_count')}, indent=2))
    print('3D prepared but not yet docking ready. Outputs:', args.outdir)


if __name__ == '__main__':
    main()
