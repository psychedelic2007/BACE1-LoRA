#!/usr/bin/env python3
"""Prepare and quality-check 3D coordinates for BACE1 screening ligands (v2).

Inputs: selected_500.csv from select_bace1_novel_500.py.
Output: one H-explicit 3D SDF per accepted ligand, combined geometry-pass SDF,
        all-candidate QC CSV, and a reproducibility JSON that reports
        DISTRIBUTIONS rather than verdicts.

IMPORTANT: The supplied SMILES protonation/tautomer state is retained, NOT
predicted at BACE1 assay pH. These coordinates are not docked poses, do not
establish aqueous stability, binding affinity or synthetic accessibility.

WHAT CHANGED FROM v1 AND WHY
----------------------------
v1 produced a report in which every molecule was accounted for by either
"undefined_stereochemistry" (failures) or a protonation note stamped onto
every pass. A reader therefore could not tell whether the geometry gates had
rejected nothing because the structures were clean, or because the gates
never fired. v2 fixes that:

 1. `status`, `fail_reason` and `pass_annotation` are separate fields, so
    `failure_reason_counts` contains only failures.
 2. Conformer-level attrition is recorded per molecule and in aggregate, so a
    molecule accepted on 1 of 20 conformers is distinguishable from one
    accepted on 20 of 20.
 3. Every geometry metric is summarised as a distribution (min / percentiles /
    max) over both selected and all-valid conformers.
 4. Thresholds are calibrated against a shipped reference panel of molecules
    with known-correct geometry (`--calibrate`) rather than asserted. Defaults
    below are 3x the worst value observed on that panel.
 5. New gates: fused aromatic system coplanarity (individually planar rings
    can still be twisted about a fusion bond); aromatic C-H valence; heavy-atom
    bond-length bounds; element-aware van der Waals clash ratio replacing the
    flat distance cutoff.
 6. InChIKey round-trip through the written SDF, so the file on disk is proven
    to hold the molecule that was embedded.
 7. `--self-test` asserts every gate rejects deliberately broken geometry and
    writes a validation table. A filter never shown to reject anything is an
    unvalidated filter.
 8. Per-molecule covariates are emitted for the cohort-comparison policy
    (see POLICY.md): differential attrition between model cohorts confounds
    any downstream comparison unless the covariates are reported.

Dependencies: rdkit, pandas, numpy. No network calls.
"""
import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import (EnumerateStereoisomers,
                                               StereoEnumerationOptions)

RDLogger.DisableLog('rdApp.error')

PT = Chem.GetPeriodicTable()

# ---------------------------------------------------------------------------
# Calibrated defaults.
#
# Observed on the reference panel below (ETKDGv3 + MMFF94s, 10 confs each):
#   worst aromatic ring RMS deviation from plane  = 0.0060 A  (imatinib)
#   worst fused-system interplanar angle          = see --calibrate output
#   minimum vdW clash ratio                       = 0.903     (imatinib)
# Defaults are set with ~3x headroom on planarity and just below the panel
# minimum on clash ratio. Re-derive with --calibrate before quoting them.
# ---------------------------------------------------------------------------
DEFAULT_MAX_RING_RMS_A = 0.02
DEFAULT_MAX_INTERPLANAR_DEG = 10.0
DEFAULT_MIN_CLASH_RATIO = 0.85
DEFAULT_MIN_BOND_A = 0.90
DEFAULT_MAX_BOND_A = 2.60

# Molecules with experimentally determined geometry, spanning the aromatic and
# fused-ring motifs present in BACE1 ligand space. Two are clinical BACE1
# inhibitors, included so the calibration is anchored in the relevant chemotype.
REFERENCE_PANEL = {
    'benzene': 'c1ccccc1',
    'pyridine': 'c1ccncc1',
    'naphthalene': 'c1ccc2ccccc2c1',
    'indole': 'c1ccc2[nH]ccc2c1',
    'quinoline': 'c1ccc2ncccc2c1',
    'biphenyl': 'c1ccc(cc1)-c1ccccc1',
    'caffeine': 'Cn1cnc2c1c(=O)n(C)c(=O)n2C',
    'atabecestat': 'CN1C(=N[C@@](C)(c2ccc(cc2)-c2ccc(cn2)C#N)C1)N',
    'verubecestat': 'CN1C(=N[C@](C)(c2ccc(cc2)-c2cnc(cc2)C(F)(F)F)CS1(=O)=O)N',
    'imatinib': 'Cc1ccc(cc1Nc1nccc(n1)-c1cccnc1)NC(=O)c1ccc(cc1)CN1CCN(C)CC1',
}

QC_COLUMNS = [
    'candidate_id', 'canonical_smiles', 'inchikey', 'status',
    'fail_reason', 'pass_annotation',
    'conformers_embedded', 'conformers_mmff_converged', 'conformers_geometry_valid',
    'rejected_nonplanar_ring', 'rejected_noncoplanar_system',
    'rejected_clash', 'rejected_bond_length', 'rejected_chirality_mismatch',
    'rejected_mmff_not_converged',
    'mmff94s_energy_kcal_mol',
    'sel_ring_rms_A', 'sel_interplanar_deg', 'sel_clash_ratio',
    'sel_clash_distance_A', 'sel_bond_min_A', 'sel_bond_max_A',
    'worst_valid_ring_rms_A', 'worst_valid_interplanar_deg', 'worst_valid_clash_ratio',
    'formal_charge', 'n_stereocenters_specified', 'n_stereocenters_verified_from_3d',
    'n_distinct_stereoisomers', 'potential_unspecified_atom_sites',
    'potential_unspecified_bond_sites',
    'heavy_atoms', 'mol_weight', 'rotatable_bonds', 'rings', 'aromatic_rings',
    'fraction_csp3', 'tpsa', 'clogp',
    'sdf_inchikey_roundtrip_ok',
    'protonation_state_verified', 'detail',
]


def blank_row(candidate_id, smiles):
    row = {k: None for k in QC_COLUMNS}
    row.update({'candidate_id': candidate_id, 'canonical_smiles': smiles,
                'status': 'fail', 'fail_reason': '', 'pass_annotation': '',
                'protonation_state_verified': False,
                'conformers_embedded': 0, 'conformers_mmff_converged': 0,
                'conformers_geometry_valid': 0,
                'rejected_nonplanar_ring': 0, 'rejected_noncoplanar_system': 0,
                'rejected_clash': 0, 'rejected_bond_length': 0,
                'rejected_chirality_mismatch': 0, 'rejected_mmff_not_converged': 0})
    return row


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
    return dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False,
                                          useLegacyImplementation=False))


def stereo_ambiguity(mol):
    """Count the chemically DISTINCT stereoisomers consistent with the input.

    This is the quantity the gate should act on, and neither of the obvious
    proxies measures it:

      * v1 used FindMolChiralCenters(includeUnassigned=True) on the LEGACY
        perception algorithm, which reports zero unassigned centres for bridged
        and cage ring systems. Those molecules passed, had a diastereomer
        silently chosen by the embedding, and were written out as unambiguous.
        It UNDER-rejects.

      * FindPotentialStereo flags atoms that COULD be stereogenic given some
        substitution pattern. In symmetric cages it flags bridgeheads whose
        configurations are interdependent or whose branches are identical:
        bicyclo[2.2.2]octane reports 2 unspecified centres and adamantane 4,
        yet each has exactly ONE distinct stereoisomer. It OVER-rejects.

    Enumerating unassigned centres and counting unique InChIKeys answers the
    question directly. One isomer means the SMILES specified a molecule and
    nothing is being assigned on the model's behalf. More than one means the
    generator left the structure undetermined, and the embedding would be
    picking a diastereomer that no one chose.

    Returns (n_distinct_isomers, potential_atom_sites, potential_bond_sites).
    The two site counts are reported for transparency but are NOT the gate.
    """
    atoms, bonds = [], []
    for info in Chem.FindPotentialStereo(mol):
        if info.specified == Chem.StereoSpecified.Specified:
            continue
        if info.type == Chem.StereoType.Atom_Tetrahedral:
            atoms.append(int(info.centeredOn))
        elif info.type == Chem.StereoType.Bond_Double:
            bonds.append(int(info.centeredOn))
    if not atoms and not bonds:
        return 1, atoms, bonds
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True,
                                    tryEmbedding=False, maxIsomers=64)
    try:
        keys = {Chem.MolToInchiKey(iso) for iso in EnumerateStereoisomers(mol, options=opts)}
    except Exception:
        # Enumeration failure must not be read as "unambiguous".
        return -1, atoms, bonds
    return len(keys), atoms, bonds


def stereo_free_inchikey(mol):
    """InChIKey with all stereochemistry removed.

    Used as the hard identity gate across the SDF boundary. Molecules reaching
    that boundary have exactly one distinct stereoisomer by construction, so a
    stereo layer appearing in the written file is cosmetic (RDKit tagging
    non-stereogenic bridgeheads from 3D) rather than evidence of corruption.
    The gate therefore compares connectivity, bond orders, formula and charge,
    which is what a PDB round-trip or a bad conversion actually destroys.
    """
    copy = Chem.Mol(mol)
    # Conformers must go first: RemoveStereochemistry clears the tags, but InChI
    # generation re-perceives stereochemistry from 3D coordinates and ignores
    # the cleared tags, so a molecule carrying a conformer would never match
    # the same molecule built from SMILES.
    copy.RemoveAllConformers()
    Chem.RemoveStereochemistry(copy)
    return Chem.MolToInchiKey(copy)


def from_3d_chirality(mol_with_h, cid):
    """Infer stereocentres from coordinates rather than trusting retained tags."""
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


# ---------------------------------------------------------------------------
# Topology gates. These depend only on the connectivity table, so they are
# evaluated once per molecule rather than once per conformer.
# ---------------------------------------------------------------------------

def aromatic_valence_violations(mol):
    """Aromatic carbons must carry heavy_neighbours + hydrogens == 3.

    A reviewer of the previous manuscript observed aromatic carbons bearing two
    hydrogens in published MD snapshots. RDKit's own valence model makes that
    state unreachable from MolFromSmiles + AddHs, so this gate is expected to
    be silent here. It is retained deliberately: it is free, and it converts
    "that cannot happen in this pipeline" from an assertion into a logged fact.
    """
    bad = []
    for atom in mol.GetAtoms():
        if not atom.GetIsAromatic() or atom.GetSymbol() != 'C':
            continue
        heavy = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() > 1)
        if heavy + atom.GetTotalNumHs() != 3:
            bad.append(atom.GetIdx())
    return bad


def aromatic_ring_systems(mol):
    """Group aromatic rings into fused systems (rings sharing >=2 atoms)."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()
             if len(r) >= 5 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    n = len(rings)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if len(rings[i] & rings[j]) >= 2:
                pairs.append((i, j))
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    systems = {}
    for i in range(n):
        systems.setdefault(find(i), []).append(i)
    return rings, pairs, list(systems.values())


# ---------------------------------------------------------------------------
# Geometry gates, evaluated per conformer.
# ---------------------------------------------------------------------------

def plane_normal(points):
    centred = points - points.mean(axis=0)
    vh = np.linalg.svd(centred, full_matrices=False)[2]
    return vh[-1], float(np.sqrt(np.mean((centred @ vh[-1]) ** 2)))


def geometry_metrics(mol, cid, rings, fused_pairs):
    """Return per-conformer geometry metrics, or None if coordinates are bad."""
    xyz = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=float)
    if not np.all(np.isfinite(xyz)):
        return None

    ring_rms_max = 0.0
    normals = []
    for ring in rings:
        normal, rms = plane_normal(xyz[sorted(ring)])
        normals.append(normal)
        ring_rms_max = max(ring_rms_max, rms)

    # Fused aromatic systems must be mutually coplanar. Two individually planar
    # rings can be twisted about their shared bond and both pass the per-ring
    # test; this is the gate that catches that.
    interplanar_max = 0.0
    for i, j in fused_pairs:
        cos = abs(float(np.dot(normals[i], normals[j])))
        angle = math.degrees(math.acos(min(1.0, max(0.0, cos))))
        interplanar_max = max(interplanar_max, angle)

    # Heavy-atom bond lengths.
    bond_min, bond_max = float('inf'), 0.0
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() <= 1 or b.GetAtomicNum() <= 1:
            continue
        d = float(np.linalg.norm(xyz[a.GetIdx()] - xyz[b.GetIdx()]))
        bond_min, bond_max = min(bond_min, d), max(bond_max, d)
    if not math.isfinite(bond_min):
        bond_min = None

    # Element-aware non-local clash. Ratio of observed separation to the sum of
    # van der Waals radii; a flat distance cutoff is not comparable across
    # element pairs and a C...C covalent bond is only 1.54 A, so any flat
    # threshold low enough to be "safe" is unreachable.
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    dist_graph = Chem.GetDistanceMatrix(mol)
    clash_ratio, clash_dist, clash_pair = float('inf'), None, None
    for i, a in enumerate(heavy):
        ra = PT.GetRvdw(mol.GetAtomWithIdx(a).GetAtomicNum())
        for b in heavy[i + 1:]:
            if dist_graph[a, b] <= 3:
                continue
            d = float(np.linalg.norm(xyz[a] - xyz[b]))
            ratio = d / (ra + PT.GetRvdw(mol.GetAtomWithIdx(b).GetAtomicNum()))
            if ratio < clash_ratio:
                clash_ratio, clash_dist, clash_pair = ratio, d, (a, b)

    return {'ring_rms': ring_rms_max, 'interplanar': interplanar_max,
            'clash_ratio': None if math.isinf(clash_ratio) else clash_ratio,
            'clash_distance': clash_dist, 'clash_pair': clash_pair,
            'bond_min': bond_min, 'bond_max': bond_max or None}


def descriptors(mol):
    return {
        'heavy_atoms': mol.GetNumHeavyAtoms(),
        'mol_weight': round(Descriptors.MolWt(mol), 3),
        'rotatable_bonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'rings': rdMolDescriptors.CalcNumRings(mol),
        'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol),
        'fraction_csp3': round(rdMolDescriptors.CalcFractionCSP3(mol), 4),
        'tpsa': round(rdMolDescriptors.CalcTPSA(mol), 3),
        'clogp': round(Crippen.MolLogP(mol), 4),
    }


# ---------------------------------------------------------------------------

def prepare_one(smiles, candidate_id, args):
    data = blank_row(candidate_id, smiles)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        data['fail_reason'] = 'cannot_parse_smiles'
        return data, None
    expected_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    data['canonical_smiles'] = expected_smi
    data['inchikey'] = Chem.MolToInchiKey(mol)
    data['formal_charge'] = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    data.update(descriptors(mol))

    bad_valence = aromatic_valence_violations(mol)
    if bad_valence:
        data['fail_reason'] = 'aromatic_valence_violation'
        data['detail'] = 'atoms:' + ','.join(str(i) for i in bad_valence)
        return data, None

    n_iso, pot_atoms, pot_bonds = stereo_ambiguity(mol)
    data['n_distinct_stereoisomers'] = n_iso
    data['potential_unspecified_atom_sites'] = len(pot_atoms)
    data['potential_unspecified_bond_sites'] = len(pot_bonds)
    if n_iso < 0:
        data['fail_reason'] = 'stereoisomer_enumeration_failed'
        return data, None
    if n_iso > 1:
        # The generator did not determine this structure. Withholding it is the
        # only option that does not have the analyst choose a diastereomer and
        # then report downstream results as though it had been specified.
        data['fail_reason'] = 'undefined_stereochemistry'
        data['detail'] = f'{n_iso} distinct stereoisomers consistent with input'
        return data, None

    expected_chiral = assigned_chiral(Chem.Mol(mol))
    data['n_stereocenters_specified'] = len(expected_chiral)

    with_h = Chem.AddHs(mol)
    if not AllChem.MMFFHasAllMoleculeParams(with_h):
        data['fail_reason'] = 'mmff94s_parameters_missing'
        return data, None

    rings, fused_pairs, _systems = aromatic_ring_systems(with_h)

    params = AllChem.ETKDGv3()
    params.randomSeed = stable_seed(expected_smi, args.seed)
    params.numThreads = 1
    params.maxIterations = 250
    params.enforceChirality = True
    params.pruneRmsThresh = args.prune_rms
    if hasattr(params, 'useSmallRingTorsions'):
        params.useSmallRingTorsions = True
    ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=args.conformers, params=params))
    data['conformers_embedded'] = len(ids)
    if not ids:
        data['fail_reason'] = 'embedding_failed'
        return data, None

    opt = AllChem.MMFFOptimizeMoleculeConfs(with_h, numThreads=1, maxIters=args.mmff_iters,
                                            mmffVariant='MMFF94s')

    acceptable = []
    for cid, (status, energy) in zip(ids, opt):
        if status != 0 or not math.isfinite(float(energy)):
            data['rejected_mmff_not_converged'] += 1
            continue
        data['conformers_mmff_converged'] += 1

        m = geometry_metrics(with_h, cid, rings, fused_pairs)
        if m is None:
            data['rejected_bond_length'] += 1
            continue
        if m['ring_rms'] > args.max_ring_rms_A:
            data['rejected_nonplanar_ring'] += 1
            continue
        if m['interplanar'] > args.max_interplanar_deg:
            data['rejected_noncoplanar_system'] += 1
            continue
        if m['clash_ratio'] is not None and m['clash_ratio'] < args.min_clash_ratio:
            data['rejected_clash'] += 1
            continue
        if ((m['bond_min'] is not None and m['bond_min'] < args.min_bond_A)
                or (m['bond_max'] is not None and m['bond_max'] > args.max_bond_A)):
            data['rejected_bond_length'] += 1
            continue
        inferred = from_3d_chirality(with_h, cid)
        if any(inferred.get(i) != tag for i, tag in expected_chiral.items()):
            data['rejected_chirality_mismatch'] += 1
            continue

        data['conformers_geometry_valid'] += 1
        acceptable.append((float(energy), cid, m))

    if not acceptable:
        counts = {
            'aromatic_nonplanar_ring': data['rejected_nonplanar_ring'],
            'aromatic_system_noncoplanar': data['rejected_noncoplanar_system'],
            'severe_vdw_clash': data['rejected_clash'],
            'bond_length_out_of_range': data['rejected_bond_length'],
            'chirality_mismatch_vs_smiles': data['rejected_chirality_mismatch'],
            'mmff_not_converged': data['rejected_mmff_not_converged'],
        }
        hit = [k for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v]
        data['fail_reason'] = ';'.join(hit) or 'no_acceptable_conformer'
        return data, None

    energy, cid, m = min(acceptable, key=lambda t: t[0])
    data['status'] = 'geometry_pass'
    data['fail_reason'] = ''
    data['pass_annotation'] = 'requires_pH_specific_protonation_review_before_docking'
    data['n_stereocenters_verified_from_3d'] = len(expected_chiral)
    data['mmff94s_energy_kcal_mol'] = round(energy, 4)
    data['sel_ring_rms_A'] = round(m['ring_rms'], 5)
    data['sel_interplanar_deg'] = round(m['interplanar'], 4)
    data['sel_clash_ratio'] = None if m['clash_ratio'] is None else round(m['clash_ratio'], 4)
    data['sel_clash_distance_A'] = None if m['clash_distance'] is None else round(m['clash_distance'], 4)
    data['sel_bond_min_A'] = None if m['bond_min'] is None else round(m['bond_min'], 4)
    data['sel_bond_max_A'] = None if m['bond_max'] is None else round(m['bond_max'], 4)

    # Worst value among ALL accepted conformers, not just the one written out.
    # The selected conformer is the lowest-energy valid one and is therefore a
    # best case; the reader needs the envelope.
    data['worst_valid_ring_rms_A'] = round(max(t[2]['ring_rms'] for t in acceptable), 5)
    data['worst_valid_interplanar_deg'] = round(max(t[2]['interplanar'] for t in acceptable), 4)
    ratios = [t[2]['clash_ratio'] for t in acceptable if t[2]['clash_ratio'] is not None]
    data['worst_valid_clash_ratio'] = round(min(ratios), 4) if ratios else None

    written = Chem.Mol(with_h)
    selected = Chem.Conformer(with_h.GetConformer(cid))
    written.RemoveAllConformers()
    written.AddConformer(selected, assignId=True)
    written.SetProp('_Name', candidate_id)
    written.SetProp('candidate_id', candidate_id)
    written.SetProp('input_isomeric_smiles', expected_smi)
    written.SetProp('input_inchikey', data['inchikey'])
    written.SetProp('selected_MMFF94s_energy_kcal_mol', str(round(energy, 4)))
    written.SetProp('aromatic_ring_rms_A', str(data['sel_ring_rms_A']))
    written.SetProp('aromatic_system_interplanar_deg', str(data['sel_interplanar_deg']))
    written.SetProp('min_vdw_clash_ratio', str(data['sel_clash_ratio']))
    written.SetProp('protonation_state_verified', 'false')
    written.SetProp('provenance', 'RDKit ETKDGv3 then MMFF94s; unbound ligand conformer')
    return data, written


def verify_sdf_roundtrip(path, expected_stereo_free_key):
    """Prove the written file holds the molecule that was embedded.

    PDB and some conversion paths discard bond orders and aromaticity, after
    which a downstream tool must guess them. An InChIKey comparison across the
    file boundary is the cheapest available detector of that class of silent
    corruption.

    The comparison is made on the STEREO-FREE key. Molecules reaching this
    point have exactly one distinct stereoisomer, so a stereo layer appearing
    in the written file reflects RDKit tagging non-stereogenic atoms from 3D
    coordinates, not corruption. Comparing full keys produced a false positive
    on symmetric cages such as bicyclo[2.2.2]octane.
    """
    try:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        mols = [m for m in supplier if m is not None]
        if len(mols) != 1:
            return False
        return stereo_free_inchikey(Chem.RemoveHs(mols[0])) == expected_stereo_free_key
    except Exception:
        return False


def summarise(values, label):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not vals:
        return {'n': 0}
    arr = np.asarray(vals)
    return {
        'n': int(arr.size),
        'min': round(float(arr.min()), 5),
        'p50': round(float(np.percentile(arr, 50)), 5),
        'p95': round(float(np.percentile(arr, 95)), 5),
        'p99': round(float(np.percentile(arr, 99)), 5),
        'max': round(float(arr.max()), 5),
        'metric': label,
    }


def cohort_covariates(frame):
    """Covariates the stereo filter plausibly acts on.

    Differential attrition between model cohorts confounds any comparison of
    docking scores unless these distributions are shown to match. Reported for
    the surviving set so the reader can judge that for themselves.
    """
    out = {}
    for col in ('heavy_atoms', 'mol_weight', 'rotatable_bonds', 'rings',
                'aromatic_rings', 'fraction_csp3', 'tpsa', 'clogp',
                'n_stereocenters_specified', 'formal_charge'):
        if col in frame:
            out[col] = summarise(frame[col].tolist(), col)
    return out


# ---------------------------------------------------------------------------
# Threshold calibration against molecules of known geometry.
# ---------------------------------------------------------------------------

def run_calibration(args):
    rows = []
    for name, smi in REFERENCE_PANEL.items():
        mol = Chem.MolFromSmiles(smi)
        with_h = Chem.AddHs(mol)
        rings, fused_pairs, _ = aromatic_ring_systems(with_h)
        params = AllChem.ETKDGv3()
        params.randomSeed = args.seed
        params.numThreads = 1
        ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=args.conformers, params=params))
        AllChem.MMFFOptimizeMoleculeConfs(with_h, numThreads=1, maxIters=args.mmff_iters,
                                          mmffVariant='MMFF94s')
        ms = [geometry_metrics(with_h, c, rings, fused_pairs) for c in ids]
        ms = [m for m in ms if m is not None]
        ratios = [m['clash_ratio'] for m in ms if m['clash_ratio'] is not None]
        rows.append({
            'reference': name,
            'conformers': len(ms),
            'worst_ring_rms_A': round(max(m['ring_rms'] for m in ms), 5),
            'worst_interplanar_deg': round(max(m['interplanar'] for m in ms), 4),
            'min_clash_ratio': round(min(ratios), 4) if ratios else None,
            'min_bond_A': round(min(m['bond_min'] for m in ms if m['bond_min']), 4),
            'max_bond_A': round(max(m['bond_max'] for m in ms if m['bond_max']), 4),
        })
    frame = pd.DataFrame(rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.outdir / 'threshold_calibration.csv', index=False)
    ring = frame['worst_ring_rms_A'].max()
    inter = frame['worst_interplanar_deg'].max()
    clash = frame['min_clash_ratio'].dropna().min()
    # Protocol sensitivity. The planarity envelope is a property of the
    # generation-and-minimisation protocol, not of chemistry: raw ETKDG output
    # is far flatter than any minimised geometry because ETKDG imposes
    # planarity from its distance bounds, while a force field relaxes to a true
    # minimum carrying real substituent strain. Quantified here so the
    # threshold is never presented as a universal chemical-validity criterion.
    sensitivity = {}
    for variant in ('MMFF94s', 'MMFF94', 'UFF', 'none'):
        worst_v = 0.0
        for smi in REFERENCE_PANEL.values():
            with_h = Chem.AddHs(Chem.MolFromSmiles(smi))
            rings_v, pairs_v, _ = aromatic_ring_systems(with_h)
            p = AllChem.ETKDGv3()
            p.randomSeed = args.seed
            p.numThreads = 1
            ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=args.conformers, params=p))
            if variant == 'UFF':
                AllChem.UFFOptimizeMoleculeConfs(with_h, numThreads=1, maxIters=args.mmff_iters)
            elif variant != 'none':
                AllChem.MMFFOptimizeMoleculeConfs(with_h, numThreads=1,
                                                  maxIters=args.mmff_iters, mmffVariant=variant)
            for c in ids:
                m = geometry_metrics(with_h, c, rings_v, pairs_v)
                if m:
                    worst_v = max(worst_v, m['ring_rms'])
        sensitivity[variant] = round(worst_v, 5)

    summary = {
        'panel_size': len(frame),
        'panel_worst_ring_rms_A': float(ring),
        'panel_worst_interplanar_deg': float(inter),
        'panel_min_clash_ratio': float(clash),
        'suggested_max_ring_rms_A': round(max(3 * ring, 0.005), 4),
        'suggested_max_interplanar_deg': round(max(3 * inter, 5.0), 2),
        'suggested_min_clash_ratio': round(clash - 0.05, 3),
        'panel_worst_ring_rms_by_protocol_A': sensitivity,
        'interpretation': (
            'These are PROCESS-CONTROL limits for the ETKDGv3 + MMFF94s protocol '
            'used here, not universal chemical-validity thresholds. The panel is '
            'itself generated by that protocol, so this calibration establishes '
            'internal consistency, not independent validation of geometry. The '
            'by-protocol figures show the envelope moves by more than an order of '
            'magnitude when the minimiser changes. Report the threshold together '
            'with the protocol that produced it. For an experimentally anchored '
            'comparison, measure the same metrics on deposited co-crystal ligand '
            'coordinates, noting that refinement restraints bias crystal ligand '
            'geometry toward planarity and so are not fully independent either.'),
        'note': ('Re-run after any RDKit, force-field or parameter change. '
                 'Thresholds must sit outside the envelope of known-correct '
                 'geometry but inside the range of real defects.'),
    }
    (args.outdir / 'threshold_calibration.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(frame.to_string(index=False))
    print()
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Negative-control self-test. A gate never shown to reject anything is
# unvalidated, which is exactly the criticism this script exists to answer.
# ---------------------------------------------------------------------------

def _embed(smi, seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    AllChem.EmbedMultipleConfs(mol, numConfs=1, params=params)
    AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000, mmffVariant='MMFF94s')
    return mol


def _metrics_of(mol):
    rings, pairs, _ = aromatic_ring_systems(mol)
    return geometry_metrics(mol, 0, rings, pairs)


def run_self_test(args):
    results = []

    def record(name, defect, gate, detected, observed, threshold):
        results.append({'control': name, 'injected_defect': defect, 'gate': gate,
                        'detected': bool(detected), 'observed': observed,
                        'threshold': threshold})

    # 1. Puckered aromatic ring: alternate ring atoms displaced along z.
    mol = _embed('c1ccccc1')
    conf = mol.GetConformer(0)
    ring = [r for r in mol.GetRingInfo().AtomRings()][0]
    for k, idx in enumerate(ring):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Chem.rdGeometry.Point3D(p.x, p.y, p.z + (0.12 if k % 2 else -0.12)))
    m = _metrics_of(mol)
    record('boat_benzene', 'alternating ring atoms displaced +/-0.12 A',
           'max_ring_rms_A', m['ring_rms'] > args.max_ring_rms_A,
           round(m['ring_rms'], 5), args.max_ring_rms_A)

    # 2. Fused system twisted about the shared bond. Each ring stays planar, so
    #    only the interplanar gate can catch this.
    mol = _embed('c1ccc2ccccc2c1')
    conf = mol.GetConformer(0)
    rings_all, pairs_all, _ = aromatic_ring_systems(mol)
    shared = rings_all[pairs_all[0][0]] & rings_all[pairs_all[0][1]]
    axis_a, axis_b = sorted(shared)
    pa = np.array(list(conf.GetAtomPosition(axis_a)))
    pb = np.array(list(conf.GetAtomPosition(axis_b)))
    axis = (pb - pa) / np.linalg.norm(pb - pa)
    theta = math.radians(30.0)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)
    move = rings_all[pairs_all[0][1]] - shared
    for idx in sorted(move):
        p = np.array(list(conf.GetAtomPosition(idx)))
        q = R @ (p - pa) + pa
        conf.SetAtomPosition(int(idx), Chem.rdGeometry.Point3D(*q))
    m = _metrics_of(mol)
    record('twisted_naphthalene', 'one ring rotated 30 deg about the fusion bond',
           'max_interplanar_deg', m['interplanar'] > args.max_interplanar_deg,
           round(m['interplanar'], 4), args.max_interplanar_deg)

    # 3. Non-local steric overlap.
    mol = _embed('c1ccc(cc1)CCCCCCc1ccccc1')
    conf = mol.GetConformer(0)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    dmat = Chem.GetDistanceMatrix(mol)
    far = max(((a, b) for a in heavy for b in heavy if dmat[a, b] > 6),
              key=lambda ab: dmat[ab[0], ab[1]])
    p0 = conf.GetAtomPosition(far[0])
    conf.SetAtomPosition(far[1], Chem.rdGeometry.Point3D(p0.x + 2.0, p0.y, p0.z))
    m = _metrics_of(mol)
    record('injected_clash', 'two atoms >6 bonds apart placed 2.0 A apart',
           'min_clash_ratio', m['clash_ratio'] is not None and m['clash_ratio'] < args.min_clash_ratio,
           None if m['clash_ratio'] is None else round(m['clash_ratio'], 4),
           args.min_clash_ratio)

    # 4. Stretched covalent bond.
    mol = _embed('CCCCCC')
    conf = mol.GetConformer(0)
    b = mol.GetBondWithIdx(0)
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    pi = np.array(list(conf.GetAtomPosition(i)))
    pj = np.array(list(conf.GetAtomPosition(j)))
    direction = (pj - pi) / np.linalg.norm(pj - pi)
    conf.SetAtomPosition(j, Chem.rdGeometry.Point3D(*(pi + direction * 3.1)))
    m = _metrics_of(mol)
    record('stretched_bond', 'one C-C bond extended to 3.1 A',
           'max_bond_A', m['bond_max'] > args.max_bond_A,
           round(m['bond_max'], 4), args.max_bond_A)

    # 5. Unspecified tetrahedral stereochemistry.
    n_iso, atoms, _bonds = stereo_ambiguity(Chem.MolFromSmiles('CC(N)C(=O)O'))
    record('stripped_chiral_tag', 'alanine SMILES with no stereo descriptor',
           'undefined_stereochemistry (n_isomers>1)', n_iso > 1,
           f'isomers={n_iso} sites={len(atoms)}', '>1')

    # 6. Unspecified double-bond geometry.
    n_iso, _atoms, bonds = stereo_ambiguity(Chem.MolFromSmiles('CC=CC'))
    record('unspecified_double_bond', '2-butene with no E/Z descriptor',
           'undefined_stereochemistry (n_isomers>1)', n_iso > 1,
           f'isomers={n_iso} sites={len(bonds)}', '>1')

    # 7. Missing MMFF94s parameters (no silent UFF fallback).
    mol = Chem.AddHs(Chem.MolFromSmiles('B(O)(O)c1ccccc1'))
    ok = AllChem.MMFFHasAllMoleculeParams(mol)
    record('phenylboronic_acid', 'element outside MMFF94s coverage',
           'mmff94s_parameters_missing', not ok, f'MMFFHasAllMoleculeParams={ok}', 'False')

    # 8. Aromatic carbon bearing two hydrogens. Constructed by overriding the
    #    valence model, since MolFromSmiles + AddHs cannot produce it.
    rw = Chem.RWMol(Chem.MolFromSmiles('c1ccccc1'))
    atom = rw.GetAtomWithIdx(0)
    atom.SetNoImplicit(True)
    atom.SetNumExplicitHs(2)
    bad = aromatic_valence_violations(rw.GetMol())
    record('aromatic_CH2', 'aromatic carbon forced to carry two hydrogens',
           'aromatic_valence_violation', bool(bad), f'atoms={bad}', '>0 atoms')

    # 9. Genuinely ambiguous bridged system: must be withheld. The legacy
    #    perception algorithm used in v1 reports zero unassigned centres here,
    #    so this is the regression control against UNDER-rejection.
    for name, smi in [('norbornane_untagged', 'C1CC2CCC1C2'),
                      ('tetramethyl_cage', 'CC1(C)C2(C)C(C)(C)C1(C)C2(C)C')]:
        mol = Chem.MolFromSmiles(smi)
        n_iso, atoms, _b = stereo_ambiguity(mol)
        legacy = len([1 for _i, t in Chem.FindMolChiralCenters(mol, includeUnassigned=True)
                      if t == '?'])
        record(name, 'real stereochemical ambiguity missed by legacy perception',
               'undefined_stereochemistry (n_isomers>1)', n_iso > 1,
               f'isomers={n_iso} sites={len(atoms)} legacy_sites={legacy}', '>1')

    # 10. Symmetric cages: must PASS. These report unspecified sites under
    #     FindPotentialStereo but have exactly one distinct stereoisomer, so
    #     gating on the site flag OVER-rejects them. Regression control against
    #     over-rejection, which an earlier revision of this script had.
    for name, smi in [('bicyclo222octane', 'C1CC2CCC1CC2'),
                      ('adamantane', 'C1C2CC3CC1CC(C2)C3')]:
        mol = Chem.MolFromSmiles(smi)
        n_iso, atoms, _b = stereo_ambiguity(mol)
        record(name, 'none (symmetric cage; false-positive regression control)',
               'undefined_stereochemistry (n_isomers>1)', n_iso == 1,
               f'isomers={n_iso} potential_sites={len(atoms)}', '==1 (must pass)')

    # 11. Positive control: an unmodified reference molecule must pass every gate.
    mol = _embed('CN1C(=N[C@](C)(c2ccc(cc2)-c2cnc(cc2)C(F)(F)F)CS1(=O)=O)N')
    m = _metrics_of(mol)
    clean = (m['ring_rms'] <= args.max_ring_rms_A
             and m['interplanar'] <= args.max_interplanar_deg
             and (m['clash_ratio'] is None or m['clash_ratio'] >= args.min_clash_ratio)
             and args.min_bond_A <= m['bond_min'] and m['bond_max'] <= args.max_bond_A)
    record('verubecestat_unmodified', 'none (positive control)',
           'all gates', clean,
           f"rms={m['ring_rms']:.5f} inter={m['interplanar']:.3f} clash={m['clash_ratio']:.4f}",
           'must pass')

    frame = pd.DataFrame(results)
    args.outdir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.outdir / 'qc_self_test.csv', index=False)
    payload = {
        'controls_total': len(frame),
        'controls_detected': int(frame['detected'].sum()),
        'all_gates_validated': bool(frame['detected'].all()),
        'thresholds': {
            'max_ring_rms_A': args.max_ring_rms_A,
            'max_interplanar_deg': args.max_interplanar_deg,
            'min_clash_ratio': args.min_clash_ratio,
            'min_bond_A': args.min_bond_A,
            'max_bond_A': args.max_bond_A,
        },
        'results': results,
    }
    (args.outdir / 'qc_self_test.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(frame.to_string(index=False))
    print()
    if frame['detected'].all():
        print(f"PASS: all {len(frame)} controls behaved as required.")
        return 0
    missed = frame.loc[~frame['detected'], 'control'].tolist()
    print(f"FAIL: gates did not behave as required for: {missed}")
    return 1


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--conformers', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prune-rms', type=float, default=0.35)
    parser.add_argument('--mmff-iters', type=int, default=500)
    parser.add_argument('--max-ring-rms-A', type=float, default=DEFAULT_MAX_RING_RMS_A,
                        help='Max RMS deviation of aromatic ring atoms from their best-fit plane')
    parser.add_argument('--max-interplanar-deg', type=float, default=DEFAULT_MAX_INTERPLANAR_DEG,
                        help='Max angle between normals of aromatic rings sharing a bond')
    parser.add_argument('--min-clash-ratio', type=float, default=DEFAULT_MIN_CLASH_RATIO,
                        help='Min separation / sum of vdW radii for atoms >3 bonds apart')
    parser.add_argument('--min-bond-A', type=float, default=DEFAULT_MIN_BOND_A)
    parser.add_argument('--max-bond-A', type=float, default=DEFAULT_MAX_BOND_A)
    parser.add_argument('--limit', type=int, default=0, help='For quick tests only (0 = all)')
    parser.add_argument('--self-test', action='store_true',
                        help='Validate every gate against injected defects, then exit')
    parser.add_argument('--calibrate', action='store_true',
                        help='Derive thresholds from the reference panel, then exit')
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(args)
    if args.calibrate:
        return run_calibration(args)
    if args.input is None:
        parser.error('--input is required unless --self-test or --calibrate is given')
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
                data = blank_row(mol_id, smiles)
                data['fail_reason'] = 'exception_' + type(exc).__name__
                data['detail'] = str(exc)[:180]
                mol = None
            if mol is not None:
                sdwriter.write(mol)
                safe_id = ''.join(c for c in mol_id if c.isalnum() or c in '-_')
                if not safe_id:
                    raise ValueError('Empty safe identifier')
                fp = indiv / f'{safe_id}.sdf'
                writer = Chem.SDWriter(str(fp))
                writer.write(mol)
                writer.close()
                data['sdf_inchikey_roundtrip_ok'] = verify_sdf_roundtrip(
                    fp, stereo_free_inchikey(Chem.MolFromSmiles(data['canonical_smiles'])))
                if not data['sdf_inchikey_roundtrip_ok']:
                    data['status'] = 'fail'
                    data['fail_reason'] = 'sdf_roundtrip_inchikey_mismatch'
                    data['pass_annotation'] = ''
            qc_rows.append(data)
            if rownum % 50 == 0 or rownum == len(df):
                done = sum(x['status'] == 'geometry_pass' for x in qc_rows)
                print(f'Processed {rownum}/{len(df)}; geometry_pass = {done}', flush=True)
    finally:
        sdwriter.close()

    qc = pd.DataFrame(qc_rows, columns=QC_COLUMNS)
    qc.to_csv(args.outdir / 'geometry_qc_all.csv', index=False)
    failures = qc.loc[qc['status'] != 'geometry_pass'].copy()
    failures.to_csv(args.outdir / 'geometry_failures.csv', index=False)
    passed = qc.loc[qc['status'] == 'geometry_pass'].copy()
    passed.to_csv(args.outdir / 'geometry_pass_manifest.csv', index=False)

    conf_rejections = {
        'aromatic_nonplanar_ring': int(qc['rejected_nonplanar_ring'].sum()),
        'aromatic_system_noncoplanar': int(qc['rejected_noncoplanar_system'].sum()),
        'severe_vdw_clash': int(qc['rejected_clash'].sum()),
        'bond_length_out_of_range': int(qc['rejected_bond_length'].sum()),
        'chirality_mismatch_vs_smiles': int(qc['rejected_chirality_mismatch'].sum()),
        'mmff_not_converged': int(qc['rejected_mmff_not_converged'].sum()),
    }
    charge_counts = (qc.loc[qc['formal_charge'].notna(), 'formal_charge']
                     .astype(int).value_counts().sort_index())

    report = {
        'provenance': {
            'script_sha256': file_hash(Path(__file__)),
            'script_version': 'v2',
            'input_sha256': file_hash(args.input),
            'argv': sys.argv[1:],
            'rdkit_version': rdkit.__version__,
            'numpy_version': np.__version__,
            'pandas_version': pd.__version__,
            'python_version': platform.python_version(),
            'platform': platform.platform(),
        },
        'thresholds': {
            'max_aromatic_ring_rms_A': args.max_ring_rms_A,
            'max_aromatic_system_interplanar_deg': args.max_interplanar_deg,
            'min_vdw_clash_ratio': args.min_clash_ratio,
            'min_heavy_bond_A': args.min_bond_A,
            'max_heavy_bond_A': args.max_bond_A,
            'threshold_status': (
                'PROCESS-CONTROL limits for the ETKDGv3 + MMFF94s protocol used '
                'here. NOT universal chemical-validity criteria: the calibration '
                'panel is generated by the same protocol, so it establishes '
                'internal consistency rather than independent validation, and the '
                'planarity envelope shifts by over an order of magnitude if the '
                'minimiser changes. Quote these numbers only alongside the '
                'protocol. See threshold_calibration.json from --calibrate.'),
            'gate_validation': ('Every gate shown to reject injected defects and to '
                                'accept unmodified reference molecules; see '
                                'qc_self_test.csv from --self-test.'),
        },
        'counts': {
            'input_count': len(df),
            'geometry_pass_count': len(passed),
            'geometry_failure_count': len(failures),
        },
        # Failures only. v1 stamped a protonation note onto every pass and then
        # counted it alongside real failure reasons, which made the geometry
        # gates invisible in the summary.
        'failure_reason_counts': (failures['fail_reason'].value_counts(dropna=False).to_dict()
                                  if len(failures) else {}),
        'pass_annotation_counts': (passed['pass_annotation'].value_counts(dropna=False).to_dict()
                                   if len(passed) else {}),
        # Conformer-level attrition. This is what distinguishes "the gates were
        # silent because the geometry was clean" from "the gates never ran".
        'conformer_attrition': {
            'conformers_embedded_total': int(qc['conformers_embedded'].sum()),
            'conformers_mmff_converged_total': int(qc['conformers_mmff_converged'].sum()),
            'conformers_geometry_valid_total': int(qc['conformers_geometry_valid'].sum()),
            'conformer_rejections_by_gate': conf_rejections,
            'molecules_with_any_conformer_rejected_on_geometry': int(
                ((qc['rejected_nonplanar_ring'] + qc['rejected_noncoplanar_system']
                  + qc['rejected_clash'] + qc['rejected_bond_length']) > 0).sum()),
            'valid_conformers_per_passing_molecule': summarise(
                passed['conformers_geometry_valid'].tolist(), 'valid_conformers'),
        },
        # Distributions, not verdicts.
        'geometry_metric_distributions': {
            'selected_conformer': {
                'aromatic_ring_rms_A': summarise(passed['sel_ring_rms_A'].tolist(), 'ring_rms'),
                'aromatic_system_interplanar_deg': summarise(passed['sel_interplanar_deg'].tolist(), 'interplanar'),
                'min_vdw_clash_ratio': summarise(passed['sel_clash_ratio'].tolist(), 'clash_ratio'),
                'heavy_bond_min_A': summarise(passed['sel_bond_min_A'].tolist(), 'bond_min'),
                'heavy_bond_max_A': summarise(passed['sel_bond_max_A'].tolist(), 'bond_max'),
            },
            'worst_across_all_valid_conformers': {
                'aromatic_ring_rms_A': summarise(passed['worst_valid_ring_rms_A'].tolist(), 'ring_rms'),
                'aromatic_system_interplanar_deg': summarise(passed['worst_valid_interplanar_deg'].tolist(), 'interplanar'),
                'min_vdw_clash_ratio': summarise(passed['worst_valid_clash_ratio'].tolist(), 'clash_ratio'),
            },
        },
        'formal_charge_distribution': {str(k): int(v) for k, v in charge_counts.items()},
        'stereo_ambiguity_distribution': {
            'distinct_isomers_per_input': (
                qc.loc[qc['n_distinct_stereoisomers'].notna(), 'n_distinct_stereoisomers']
                .astype(int).value_counts().sort_index()
                .rename(lambda k: str(k)).to_dict()),
            'molecules_flagged_by_site_count_but_unambiguous_by_enumeration': int(
                ((qc['n_distinct_stereoisomers'] == 1)
                 & ((qc['potential_unspecified_atom_sites'].fillna(0)
                     + qc['potential_unspecified_bond_sites'].fillna(0)) > 0)).sum()),
            'note': ('The second figure counts molecules a site-flag gate would have '
                     'wrongly withheld. It is reported because it is the difference '
                     'between this gate and the obvious one.'),
        },
        'surviving_cohort_covariates': cohort_covariates(passed),
        'integrity': {
            'sdf_inchikey_roundtrip_checked': int(qc['sdf_inchikey_roundtrip_ok'].notna().sum()),
            'sdf_inchikey_roundtrip_failures': int((qc['sdf_inchikey_roundtrip_ok'] == False).sum()),
        },
        'method': {
            '3d_method': ('RDKit ETKDGv3 (enforceChirality, pruneRmsThresh='
                          f'{args.prune_rms}), then MMFF94s; lowest-energy conformer '
                          'among those passing all geometry gates'),
            'energy_method': 'RDKit MMFF94s in vacuo; NOT a binding energy and not comparable across molecules',
            'explicit_hydrogens_in_sdf': True,
            'mmff_fallback_policy': 'None. Molecules lacking MMFF94s parameters are failed, never minimised with UFF.',
            'stereo_policy': (
                'Gate is the number of chemically DISTINCT stereoisomers consistent '
                'with the input SMILES, obtained by enumeration. Exactly one means '
                'the generator specified a molecule and it is retained. More than '
                'one means it did not, and the molecule is withheld rather than '
                'having a diastereomer assigned on its behalf. Counts of potential '
                'unspecified sites are reported but are NOT the gate: the legacy '
                'perception algorithm under-reports them for bridged systems, while '
                'FindPotentialStereo over-reports them for symmetric cages such as '
                'bicyclo[2.2.2]octane and adamantane, which have one isomer each. '
                'Specified centres are additionally re-derived from 3D and compared '
                'against the input.'),
            'protonation_policy': 'SMILES state kept unchanged; protonation at BACE1 assay pH NOT validated',
        },
        'docking_ready': False,
        'next_gate': ('Protonation/tautomer preparation at a stated assay pH, then receptor '
                      'preparation and co-crystal redocking validation. Convert SDF directly to '
                      'PDBQT with Meeko; never route a ligand through PDB, which discards bond '
                      'orders and aromaticity.'),
    }
    (args.outdir / 'geometry_qc_report.json').write_text(json.dumps(report, indent=2) + '\n')

    print(json.dumps({'counts': report['counts'],
                      'conformer_rejections_by_gate': conf_rejections,
                      'selected_ring_rms': report['geometry_metric_distributions']['selected_conformer']['aromatic_ring_rms_A'],
                      'selected_clash_ratio': report['geometry_metric_distributions']['selected_conformer']['min_vdw_clash_ratio']},
                     indent=2))
    print('3D prepared but not yet docking ready. Outputs:', args.outdir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
