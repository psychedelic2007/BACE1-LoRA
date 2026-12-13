#!/usr/bin/env python3
"""Produce a docking-ready ligand set from generated SMILES.

Pipeline, in order (the order matters and is not interchangeable):

  SMILES
    -> stereochemical expansion          (one candidate per distinct isomer)
    -> protonation at a STATED pH        (2D, before embedding; per-molecule
                                          manual override available)
    -> ETKDGv3 conformers + MMFF94s
    -> PoseBusters mol-mode validation   (published gate; Buttenschoen 2024)
    -> lowest-energy PoseBusters-passing conformer
    -> SA score + fine-grained geometry metrics (REPORTED, not gated)
    -> docking-ready SDF + manifest + report

Design notes a reviewer may ask about:

* PoseBusters is the gate because it is published, peer-reviewed, and derives
  its bond-length / bond-angle / internal-clash limits per molecule from
  RDKit distance-geometry bounds rather than from thresholds we chose. There
  is nothing for us to calibrate or defend.
    Buttenschoen M, Morris GM, Deane CM. PoseBusters: AI-based docking methods
    fail to generate physically valid poses or generalise to novel sequences.
    Chem Sci. 2024;15:3130-3139. doi:10.1039/D3SC04185A

* PoseBusters' aromatic-ring flatness tolerance is 0.25 A. That is deliberately
  permissive: it is built to catch gross failures from deep-learning docking
  methods, not subtle strain. On a reference panel of marketed drugs prepared by
  this exact protocol, the worst aromatic ring RMS deviation from plane is
  ~0.006 A. We therefore ALSO measure and report ring RMS, fused-system
  interplanar angle, and a van der Waals clash ratio. These are reported as
  characterisation, NOT used as gates, so no hand-chosen threshold determines
  cohort membership. Use --strict-ring-rms only for a sensitivity analysis.

* Underspecified stereocentres are ENUMERATED, not discarded. A SMILES with an
  unassigned centre is a statement that the generator did not pick a
  diastereomer, so every consistent isomer becomes its own docking candidate and
  the parent's score is taken over the set (group on parent_candidate_id).
  Discarding them instead silently biases a generator-vs-generator comparison,
  because generators underspecify at different rates: on the BACE1 selected_500
  sets, 137/496 (27.6%) for pretrained DrugGPT vs 228/500 (45.6%) for the LoRA
  adapter, Fisher exact p = 4.3e-9. The lost molecules are not a random sample
  either -- the stereochemically dense BACE1 series are exactly the ones cut.

* A per-molecule `protonation_assigned_manually` column in the input CSV exempts
  individual molecules from the pKa predictor. Needed because a predictor can
  relocate a proton while CONSERVING net formal charge, which no charge-based
  check can detect: dimorphite-dl moved the 8AP (2OHM co-crystal ligand) proton
  off the aminopyridine ring nitrogen that engages the Asp32/Asp228 dyad onto
  the benzylamino nitrogen, +1 both before and after. Only a SMILES-string
  comparison catches it. `protonation_source` records the provenance per row,
  in the manifest and in the SDF.

* Protonation is applied to the 2D SMILES BEFORE conformer generation. Applying
  it afterwards would require re-embedding. --ph is mandatory: for BACE1 the
  biochemical assay pH and the physiological pH differ substantially, the
  Asp32/Asp228 dyad protonation depends on it, and the clinical comparators
  (verubecestat, atabecestat) carry a cationic amidine at acidic assay pH while
  raw generator output is typically neutral. Docking a neutral ligand against
  that dyad discards the dominant interaction.

* --reference prepares comparator inhibitors through the identical pipeline in
  the same run, so generated molecules and reference drugs are never prepared
  under different protonation or geometry rules.

Dependencies: rdkit, posebusters, pandas, numpy. dimorphite-dl for protonation
(required unless --skip-protonation). No network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, RDConfig, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import (EnumerateStereoisomers,
                                               StereoEnumerationOptions)

RDLogger.DisableLog('rdApp.*')
PT = Chem.GetPeriodicTable()

try:
    from posebusters import PoseBusters
except ImportError:
    sys.exit('posebusters is required:  pip install posebusters')

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
try:
    import sascorer
    HAVE_SASCORE = True
except ImportError:
    HAVE_SASCORE = False

try:
    import dimorphite_dl
    HAVE_DIMORPHITE = True
except ImportError:
    HAVE_DIMORPHITE = False

PB_CHECKS = ['mol_pred_loaded', 'sanitization', 'inchi_convertible',
             'all_atoms_connected', 'no_radicals', 'bond_lengths', 'bond_angles',
             'internal_steric_clash', 'aromatic_ring_flatness',
             'non-aromatic_ring_non-flatness', 'double_bond_flatness',
             'internal_energy']

COLUMNS = [
    'candidate_id', 'parent_candidate_id', 'input_smiles', 'prepared_smiles',
    'inchikey',
    'status', 'fail_reason', 'detail',
    'n_distinct_stereoisomers', 'stereoisomer_index', 'stereoisomer_smiles',
    'stereochemistry_source',
    'formal_charge_input', 'formal_charge_prepared',
    'protonation_changed_charge', 'protonation_source',
    'conformers_embedded', 'conformers_mmff_converged',
    'posebusters_attempts', 'posebusters_all_pass',
    'mmff94s_energy_kcal_mol',
    'ring_rms_A', 'interplanar_deg', 'vdw_clash_ratio',
    'sa_score',
    'heavy_atoms', 'mol_weight', 'rotatable_bonds', 'rings', 'aromatic_rings',
    'fraction_csp3', 'tpsa', 'clogp', 'n_stereocenters',
    'sdf_roundtrip_ok', 'stereo_preserved_in_3d', 'source',
] + ['pb_' + c for c in PB_CHECKS]


def blank(cid, smi, source, parent=None):
    row = {k: None for k in COLUMNS}
    row.update(candidate_id=cid, parent_candidate_id=parent if parent is not None else cid,
               input_smiles=smi, source=source, status='fail',
               fail_reason='', conformers_embedded=0, conformers_mmff_converged=0,
               posebusters_attempts=0, posebusters_all_pass=False)
    return row


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def stable_seed(smiles, seed):
    return (int(hashlib.sha256(smiles.encode()).hexdigest()[:8], 16) + seed) % 2147483646 + 1


# --------------------------------------------------------------------------
# Stage 1: stereochemical expansion
# --------------------------------------------------------------------------

def distinct_stereoisomers(mol, cap):
    """Enumerate the distinct stereoisomers consistent with the input.

    Returns (n_distinct, [canonical isomeric SMILES, ...]). n_distinct is -1 on
    enumeration failure, and the SMILES list is empty when n_distinct exceeds
    `cap`.

    Enumerating and counting unique InChIKeys is the criterion, not a count of
    flagged sites: RDKit's legacy perception under-reports unassigned centres in
    bridged systems, while FindPotentialStereo over-reports them in symmetric
    cages (bicyclo[2.2.2]octane reports 2 sites, adamantane 4, and each has
    exactly one isomer).

    An underspecified SMILES is a statement that the generator did not choose a
    diastereomer, so every consistent isomer is carried forward as its own
    docking candidate and the parent molecule's score is taken over the set.
    Discarding underspecified molecules instead biases the cohort comparison,
    because the rate of underspecification differs between generators: here
    27.6% (pretrained) vs 45.6% (LoRA), Fisher exact p = 4.3e-9. That attrition
    is not random with respect to chemotype, since the stereochemically dense
    BACE1 series (hydroxyethylamines, aminothiazines) are exactly the ones lost.
    """
    sites = [i for i in Chem.FindPotentialStereo(mol)
             if i.specified != Chem.StereoSpecified.Specified
             and i.type in (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double)]
    if not sites:
        return 1, [Chem.MolToSmiles(mol, isomericSmiles=True)]
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True,
                                    tryEmbedding=False, maxIsomers=max(cap, 1) + 1)
    try:
        by_key = {}
        for m in EnumerateStereoisomers(mol, options=opts):
            by_key.setdefault(Chem.MolToInchiKey(m),
                              Chem.MolToSmiles(m, isomericSmiles=True))
    except Exception:
        return -1, []
    n = len(by_key)
    if n > cap:
        return n, []
    # Sort for run-to-run determinacy; enumeration order is not guaranteed.
    return n, sorted(by_key.values())


# --------------------------------------------------------------------------
# Stage 2: protonation
# --------------------------------------------------------------------------

def protonate(smiles, ph):
    """Dominant microstate at the given pH. Returns (smiles, note)."""
    try:
        out = dimorphite_dl.protonate_smiles(smiles, ph_min=ph, ph_max=ph,
                                             max_variants=1, validate_output=True)
    except Exception as exc:
        return None, f'dimorphite_error:{type(exc).__name__}'
    if not out:
        return None, 'dimorphite_returned_nothing'
    mol = Chem.MolFromSmiles(out[0])
    if mol is None:
        return None, 'protonated_smiles_unparseable'
    return Chem.MolToSmiles(mol, isomericSmiles=True), ''


# --------------------------------------------------------------------------
# Stage 4: reported geometry metrics (not gates)
# --------------------------------------------------------------------------

def aromatic_systems(mol):
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()
             if len(r) >= 5 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    pairs = [(i, j) for i in range(len(rings)) for j in range(i + 1, len(rings))
             if len(rings[i] & rings[j]) >= 2]
    return rings, pairs


def fine_metrics(mol, cid, rings, pairs):
    xyz = np.asarray(mol.GetConformer(cid).GetPositions(), float)
    if not np.all(np.isfinite(xyz)):
        return None
    rms_max, normals = 0.0, []
    for ring in rings:
        P = xyz[sorted(ring)]
        P = P - P.mean(axis=0)
        vh = np.linalg.svd(P, full_matrices=False)[2]
        normals.append(vh[-1])
        rms_max = max(rms_max, float(np.sqrt(np.mean((P @ vh[-1]) ** 2))))
    inter = 0.0
    for i, j in pairs:
        cos = abs(float(np.dot(normals[i], normals[j])))
        inter = max(inter, math.degrees(math.acos(min(1.0, max(0.0, cos)))))
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    dmat = Chem.GetDistanceMatrix(mol)
    ratio = float('inf')
    for n, a in enumerate(heavy):
        ra = PT.GetRvdw(mol.GetAtomWithIdx(a).GetAtomicNum())
        for b in heavy[n + 1:]:
            if dmat[a, b] <= 3:
                continue
            d = float(np.linalg.norm(xyz[a] - xyz[b]))
            ratio = min(ratio, d / (ra + PT.GetRvdw(mol.GetAtomWithIdx(b).GetAtomicNum())))
    return {'ring_rms': rms_max, 'interplanar': inter,
            'clash_ratio': None if math.isinf(ratio) else ratio}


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
        'n_stereocenters': len(Chem.FindMolChiralCenters(
            mol, includeUnassigned=False, useLegacyImplementation=False)),
    }


def stereo_free_key(mol):
    c = Chem.Mol(mol)
    c.RemoveAllConformers()          # InChI re-perceives stereo from coordinates
    Chem.RemoveStereochemistry(c)
    return Chem.MolToInchiKey(c)


# --------------------------------------------------------------------------
# Stages 1-3 per molecule: gate, protonate, embed. PoseBusters runs batched.
# --------------------------------------------------------------------------

def build_candidates(job, args):
    """Returns (row, [(energy, single-conformer Mol), ...] sorted by energy).

    `job` carries one stereoisomer of one input molecule, already expanded by
    run(): cid, parent, input_smiles, iso_smiles, iso_index, n_iso, manual.
    """
    row = blank(job['cid'], job['input_smiles'], job['source'], parent=job['parent'])
    row['n_distinct_stereoisomers'] = job['n_iso']
    row['stereoisomer_index'] = job['iso_index']
    row['stereoisomer_smiles'] = job['iso_smiles']
    row['stereochemistry_source'] = ('as_generated' if job['n_iso'] == 1
                                     else 'enumerated_from_underspecified_input')

    mol = Chem.MolFromSmiles(job['iso_smiles'])
    if mol is None:
        row['fail_reason'] = 'cannot_parse_smiles'
        return row, []
    row['formal_charge_input'] = sum(a.GetFormalCharge() for a in mol.GetAtoms())

    prepared = Chem.MolToSmiles(mol, isomericSmiles=True)
    if job['manual']:
        # Per-molecule exemption: the microstate is a stated decision, not a
        # prediction. Needed because a pKa predictor can silently relocate a
        # proton while conserving net formal charge, which no charge-based check
        # can see (observed for the 2OHM co-crystal ligand 8AP, where dimorphite
        # moved the proton off the aminopyridine ring nitrogen -- the nitrogen
        # that engages the Asp32/Asp228 dyad -- onto the benzylamino nitrogen).
        row['protonation_source'] = 'manual_assignment'
    elif not args.skip_protonation:
        prepared, note = protonate(prepared, args.ph)
        if prepared is None:
            row['fail_reason'] = 'protonation_failed'
            row['detail'] = note
            return row, []
        row['protonation_source'] = f'dimorphite_dl_pH{args.ph}'
    else:
        row['protonation_source'] = 'not_applied'
    row['prepared_smiles'] = prepared

    mol = Chem.MolFromSmiles(prepared)
    if mol is None:
        row['fail_reason'] = 'prepared_smiles_unparseable'
        return row, []
    row['formal_charge_prepared'] = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    row['protonation_changed_charge'] = (
        row['formal_charge_prepared'] != row['formal_charge_input'])
    row['inchikey'] = Chem.MolToInchiKey(mol)
    row.update(descriptors(mol))
    if HAVE_SASCORE:
        row['sa_score'] = round(sascorer.calculateScore(mol), 3)

    with_h = Chem.AddHs(mol)
    if not AllChem.MMFFHasAllMoleculeParams(with_h):
        row['fail_reason'] = 'mmff94s_parameters_missing'
        return row, []

    params = AllChem.ETKDGv3()
    params.randomSeed = stable_seed(prepared, args.seed)
    params.numThreads = 1
    params.enforceChirality = True
    params.pruneRmsThresh = args.prune_rms
    if hasattr(params, 'useSmallRingTorsions'):
        params.useSmallRingTorsions = True
    ids = list(AllChem.EmbedMultipleConfs(with_h, numConfs=args.conformers, params=params))
    row['conformers_embedded'] = len(ids)
    if not ids:
        row['fail_reason'] = 'embedding_failed'
        return row, []

    opt = AllChem.MMFFOptimizeMoleculeConfs(with_h, numThreads=1,
                                            maxIters=args.mmff_iters,
                                            mmffVariant='MMFF94s')
    rings, pairs = aromatic_systems(with_h)
    cands = []
    for cid_conf, (status, energy) in zip(ids, opt):
        if status != 0 or not math.isfinite(float(energy)):
            continue
        row['conformers_mmff_converged'] += 1
        m = fine_metrics(with_h, cid_conf, rings, pairs)
        if m is None:
            continue
        if args.strict_ring_rms is not None and m['ring_rms'] > args.strict_ring_rms:
            continue
        single = Chem.Mol(with_h)
        single.RemoveAllConformers()
        single.AddConformer(Chem.Conformer(with_h.GetConformer(cid_conf)), assignId=True)
        cands.append((float(energy), single, m))
    if not row['conformers_mmff_converged']:
        row['fail_reason'] = 'mmff_not_converged'
        return row, []
    if not cands:
        row['fail_reason'] = 'no_conformer_passed_strict_ring_rms'
        return row, []
    cands.sort(key=lambda t: t[0])
    return row, cands


# --------------------------------------------------------------------------

def run(args):
    MANUAL_COL = 'protonation_assigned_manually'
    TRUTHY = {'1', 'true', 't', 'yes', 'y'}

    def load(path, flag, label):
        d = pd.read_csv(path, keep_default_na=False)
        if 'candidate_id' not in d or 'canonical_smiles' not in d:
            sys.exit(f'{flag} needs candidate_id and canonical_smiles columns')
        if MANUAL_COL in d.columns:
            d = d.copy()
            d[MANUAL_COL] = [str(v).strip().lower() in TRUTHY for v in d[MANUAL_COL]]
        else:
            d = d.copy()
            d[MANUAL_COL] = False
        if args.skip_protonation and d[MANUAL_COL].any():
            sys.exit(f'{flag}: {MANUAL_COL} is meaningless with --skip-protonation, '
                     'which already leaves every input untouched.')
        return label, d[['candidate_id', 'canonical_smiles', MANUAL_COL]]

    frames = []
    if args.input:
        label, d = load(args.input, '--input', 'generated')
        if args.limit:
            d = d.iloc[:args.limit].copy()
        frames.append((label, d))
    if args.reference:
        frames.append(load(args.reference, '--reference', 'reference'))
    if not frames:
        sys.exit('give --input and/or --reference')

    args.outdir.mkdir(parents=True, exist_ok=True)
    sdf_dir = args.outdir / 'sdf_individual'
    sdf_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: expand every parent molecule into one job per distinct
    # stereoisomer. A parent with an underspecified centre becomes several
    # docking candidates rather than being discarded; see distinct_stereoisomers.
    jobs = []
    stereo_stats = {}
    for source, frame in frames:
        st = stereo_stats.setdefault(source, {
            'parents': 0, 'parents_fully_specified': 0,
            'parents_expanded': 0, 'parents_above_cap': 0,
            'parents_enumeration_failed': 0, 'parents_unparseable': 0,
            'jobs_emitted': 0, 'isomer_count_histogram': {},
        })
        for rec in frame.itertuples(index=False):
            cid = str(rec.candidate_id)
            smi = str(rec.canonical_smiles)
            manual = bool(getattr(rec, MANUAL_COL))
            st['parents'] += 1
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                st['parents_unparseable'] += 1
                row = blank(cid, smi, source)
                row['fail_reason'] = 'cannot_parse_smiles'
                jobs.append(('dead', (source, cid), row))
                continue
            n_iso, isomers = distinct_stereoisomers(mol, args.max_stereoisomers)
            st['isomer_count_histogram'][str(n_iso)] = \
                st['isomer_count_histogram'].get(str(n_iso), 0) + 1
            if n_iso < 0:
                st['parents_enumeration_failed'] += 1
                row = blank(cid, smi, source)
                row['fail_reason'] = 'stereoisomer_enumeration_failed'
                jobs.append(('dead', (source, cid), row))
                continue
            if not isomers:
                st['parents_above_cap'] += 1
                row = blank(cid, smi, source)
                row['n_distinct_stereoisomers'] = n_iso
                row['fail_reason'] = 'stereoisomers_above_cap'
                row['detail'] = (f'{n_iso} distinct stereoisomers > '
                                 f'--max-stereoisomers {args.max_stereoisomers}')
                jobs.append(('dead', (source, cid), row))
                continue
            if n_iso == 1:
                st['parents_fully_specified'] += 1
            else:
                st['parents_expanded'] += 1
            width = len(str(len(isomers)))
            for i, iso in enumerate(isomers, start=1):
                sub = cid if n_iso == 1 else f'{cid}__s{i:0{width}d}'
                st['jobs_emitted'] += 1
                jobs.append(('live', (source, sub), {
                    'cid': sub, 'parent': cid, 'input_smiles': smi,
                    'iso_smiles': iso, 'iso_index': i, 'n_iso': n_iso,
                    'manual': manual, 'source': source,
                }))

    rows, pending = {}, {}
    total = len(jobs)
    done = 0
    for kind, key, payload in jobs:
        if kind == 'dead':
            rows[key] = payload
        else:
            try:
                row, cands = build_candidates(payload, args)
            except Exception as exc:
                row = blank(payload['cid'], payload['input_smiles'], payload['source'],
                            parent=payload['parent'])
                row['fail_reason'] = 'exception_' + type(exc).__name__
                row['detail'] = str(exc)[:180]
                cands = []
            rows[key] = row
            if cands:
                pending[key] = {'cands': cands, 'idx': 0}
        done += 1
        if done % 50 == 0 or done == total:
            print(f'  embedded {done}/{total}', flush=True)

    # PoseBusters, batched. One bust() call carries ~3 s of fixed startup, so
    # per-molecule calls are untenable. Each round sends the next-best remaining
    # conformer for every unresolved molecule in a single call.
    print(f'PoseBusters validation ({len(pending)} molecules, batched rounds)...', flush=True)
    buster = PoseBusters(config='mol', max_workers=args.workers)
    resolved = {}
    for rnd in range(args.pb_rounds):
        batch_keys, batch_mols = [], []
        for key, st in pending.items():
            if key in resolved or st['idx'] >= len(st['cands']):
                continue
            batch_keys.append(key)
            batch_mols.append(st['cands'][st['idx']][1])
        if not batch_mols:
            break
        res = buster.bust(batch_mols, None, None).reset_index(drop=True)
        if len(res) != len(batch_mols):
            sys.exit(f'PoseBusters returned {len(res)} rows for {len(batch_mols)} inputs')
        checks = [c for c in PB_CHECKS if c in res.columns]
        npass = 0
        for i, key in enumerate(batch_keys):
            r = res.iloc[i]
            rows[key]['posebusters_attempts'] += 1
            for c in checks:
                rows[key]['pb_' + c] = bool(r[c])
            if all(bool(r[c]) for c in checks):
                resolved[key] = pending[key]['idx']
                npass += 1
            else:
                pending[key]['idx'] += 1
        print(f'  round {rnd + 1}: {len(batch_mols)} tested, {npass} passed, '
              f'{len(pending) - len(resolved)} still unresolved', flush=True)
        if len(resolved) == len(pending):
            break

    # Write accepted structures.
    sdf_path = args.outdir / 'docking_ready_ligands.sdf'
    writer = Chem.SDWriter(str(sdf_path))
    try:
        for key, idx in resolved.items():
            source, cid = key
            row = rows[key]
            energy, single, m = pending[key]['cands'][idx]
            row['status'] = 'docking_ready'
            row['posebusters_all_pass'] = True
            row['mmff94s_energy_kcal_mol'] = round(energy, 4)
            row['ring_rms_A'] = round(m['ring_rms'], 5)
            row['interplanar_deg'] = round(m['interplanar'], 4)
            row['vdw_clash_ratio'] = (None if m['clash_ratio'] is None
                                      else round(m['clash_ratio'], 4))
            out = Chem.Mol(single)
            out.SetProp('_Name', cid)
            out.SetProp('candidate_id', cid)
            out.SetProp('parent_candidate_id', str(row['parent_candidate_id']))
            out.SetProp('source', source)
            out.SetProp('input_smiles', row['input_smiles'])
            out.SetProp('prepared_smiles', row['prepared_smiles'] or '')
            out.SetProp('n_distinct_stereoisomers', str(row['n_distinct_stereoisomers']))
            out.SetProp('stereoisomer_index', str(row['stereoisomer_index']))
            out.SetProp('stereochemistry_source', str(row['stereochemistry_source']))
            out.SetProp('protonation_source', str(row['protonation_source']))
            out.SetProp('preparation_pH',
                        'not_applied' if row['protonation_source'] in
                        ('not_applied', 'manual_assignment') else str(args.ph))
            out.SetProp('formal_charge', str(row['formal_charge_prepared']))
            out.SetProp('MMFF94s_energy_kcal_mol', str(row['mmff94s_energy_kcal_mol']))
            out.SetProp('sa_score', str(row['sa_score']))
            out.SetProp('aromatic_ring_rms_A', str(row['ring_rms_A']))
            out.SetProp('min_vdw_clash_ratio', str(row['vdw_clash_ratio']))
            out.SetProp('posebusters_mol_mode', 'all_checks_pass')
            out.SetProp('provenance',
                        'ETKDGv3 + MMFF94s; lowest-energy conformer passing all '
                        'PoseBusters mol-mode checks; NOT a docked pose')
            writer.write(out)
            safe = ''.join(ch for ch in f'{source}_{cid}' if ch.isalnum() or ch in '-_')
            one = sdf_dir / f'{safe}.sdf'
            w2 = Chem.SDWriter(str(one))
            w2.write(out)
            w2.close()
            try:
                back = [x for x in Chem.SDMolSupplier(str(one), removeHs=False, sanitize=True) if x]
                ok = (len(back) == 1 and stereo_free_key(Chem.RemoveHs(back[0]))
                      == stereo_free_key(Chem.MolFromSmiles(row['prepared_smiles'])))
            except Exception:
                ok = False
            row['sdf_roundtrip_ok'] = ok
            # Connectivity round-trip above deliberately ignores stereo. Now that
            # underspecified parents are expanded into several stereoisomers,
            # check separately that the 3D structure still encodes the isomer we
            # asked for: if embedding collapsed two enumerated isomers onto one
            # geometry we would silently dock the same molecule twice. Reported,
            # not gated.
            try:
                m3 = Chem.RemoveHs(Chem.Mol(back[0]))
                Chem.AssignStereochemistryFrom3D(m3)
                row['stereo_preserved_in_3d'] = (
                    Chem.MolToInchiKey(m3)
                    == Chem.MolToInchiKey(Chem.MolFromSmiles(row['prepared_smiles'])))
            except Exception:
                row['stereo_preserved_in_3d'] = False
            if not ok:
                row['status'] = 'fail'
                row['fail_reason'] = 'sdf_roundtrip_mismatch'
    finally:
        writer.close()

    for key, st in pending.items():
        if key not in resolved and not rows[key]['fail_reason']:
            rows[key]['fail_reason'] = 'no_conformer_passed_posebusters'

    qc = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    qc.to_csv(args.outdir / 'preparation_qc_all.csv', index=False)
    ready = qc[qc.status == 'docking_ready'].copy()
    ready.to_csv(args.outdir / 'docking_ready_manifest.csv', index=False)
    qc[qc.status != 'docking_ready'].to_csv(args.outdir / 'preparation_failures.csv', index=False)

    def summarise(vals, label):
        v = [float(x) for x in vals if x is not None and pd.notna(x) and np.isfinite(float(x))]
        if not v:
            return {'n': 0, 'metric': label}
        a = np.asarray(v)
        return {'n': int(a.size), 'min': round(float(a.min()), 5),
                'p50': round(float(np.percentile(a, 50)), 5),
                'p95': round(float(np.percentile(a, 95)), 5),
                'max': round(float(a.max()), 5), 'metric': label}

    pb_cols = ['pb_' + c for c in PB_CHECKS if 'pb_' + c in qc.columns]
    tested = qc[qc.posebusters_attempts > 0]
    pb_rates = {}
    for c in pb_cols:
        seen = tested[tested[c].notna()]
        if len(seen):
            pb_rates[c[3:]] = {'tested': int(len(seen)),
                               'passed': int(seen[c].sum()),
                               'pass_rate': round(float(seen[c].mean()), 4)}

    by_source = {}
    for source in ready.source.unique():
        sub = ready[ready.source == source]
        by_source[source] = {
            'docking_ready': int(len(sub)),
            'docking_ready_parent_molecules': int(sub.parent_candidate_id.nunique()),
            'formal_charge_distribution': {str(k): int(v) for k, v in
                                           sub.formal_charge_prepared.astype(int)
                                           .value_counts().sort_index().items()},
            'charge_changed_by_protonation': int(sub.protonation_changed_charge.sum()),
            'sa_score': summarise(sub.sa_score.tolist(), 'sa_score'),
            'ring_rms_A': summarise(sub.ring_rms_A.tolist(), 'ring_rms'),
            'interplanar_deg': summarise(sub.interplanar_deg.tolist(), 'interplanar'),
            'vdw_clash_ratio': summarise(sub.vdw_clash_ratio.tolist(), 'clash_ratio'),
            'heavy_atoms': summarise(sub.heavy_atoms.tolist(), 'heavy_atoms'),
            'rotatable_bonds': summarise(sub.rotatable_bonds.tolist(), 'rotatable_bonds'),
            'mol_weight': summarise(sub.mol_weight.tolist(), 'mol_weight'),
        }

    # Writer self-audit. The defect this guards against: prepared_smiles and
    # formal_charge_prepared being derived from different molecule objects, so a
    # manifest row pairs a SMILES string with a charge the string does not have.
    # Recompute both charges from the strings actually written and compare.
    charge_disagreements = []
    for _i, r in qc.iterrows():
        for col, smi_col in (('formal_charge_input', 'stereoisomer_smiles'),
                             ('formal_charge_prepared', 'prepared_smiles')):
            smi, stored = r[smi_col], r[col]
            if not isinstance(smi, str) or not smi or pd.isna(stored):
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            true_q = Chem.GetFormalCharge(m)
            if int(true_q) != int(stored):
                charge_disagreements.append({
                    'candidate_id': str(r['candidate_id']), 'column': col,
                    'stored': int(stored), 'recomputed_from_smiles': int(true_q),
                    'smiles': smi})
    charges_consistent = not charge_disagreements
    if not charges_consistent:
        print(f'WARNING: {len(charge_disagreements)} charge/SMILES disagreements '
              f'in the manifest; see preparation_report.json integrity block.',
              file=sys.stderr)

    report = {
        'provenance': {
            'script_sha256': file_hash(Path(__file__)),
            'input_sha256': file_hash(args.input) if args.input else None,
            'reference_sha256': file_hash(args.reference) if args.reference else None,
            'argv': sys.argv[1:],
            'rdkit_version': rdkit.__version__,
            'posebusters_version': getattr(sys.modules['posebusters'], '__version__', 'unknown'),
            'dimorphite_dl_available': HAVE_DIMORPHITE,
            'sa_score_available': HAVE_SASCORE,
            'numpy_version': np.__version__, 'pandas_version': pd.__version__,
            'python_version': platform.python_version(), 'platform': platform.platform(),
        },
        'counts': {
            'parent_molecules_in': int(sum(s['parents'] for s in stereo_stats.values())),
            'candidates_after_stereo_expansion': int(len(qc)),
            'input_total': int(len(qc)),
            'docking_ready': int(len(ready)),
            'docking_ready_parent_molecules': int(ready.parent_candidate_id.nunique()),
            'failed': int(len(qc) - len(ready)),
        },
        'stereochemistry': {
            'policy': ('Underspecified stereocentres are ENUMERATED, not discarded. '
                       'Each distinct stereoisomer is its own docking candidate; '
                       'aggregate by parent_candidate_id when scoring.'),
            'max_stereoisomers_per_parent': args.max_stereoisomers,
            'by_source': stereo_stats,
            'stereo_preserved_in_3d_failures': int(
                (qc.stereo_preserved_in_3d == False).sum()),
            'why': ('Discarding underspecified molecules biases a generator-vs-'
                    'generator comparison whenever the two generators '
                    'underspecify at different rates, which they do here. '
                    'Measured on the selected_500 sets: pretrained 137/496 '
                    '(27.6%) vs LoRA 228/500 (45.6%) underspecified, Fisher '
                    'exact p = 4.3e-9. Enumeration retains 100% of both cohorts '
                    'at a cap of 16.'),
        },
        'failure_reason_counts': (qc[qc.status != 'docking_ready']
                                  .fail_reason.value_counts().to_dict()),
        'posebusters': {
            'config': 'mol',
            'per_check_pass_rates': pb_rates,
            'molecules_needing_more_than_one_conformer': int(
                (qc.posebusters_attempts > 1).sum()),
            'max_rounds': args.pb_rounds,
            'citation': ('Buttenschoen M, Morris GM, Deane CM. Chem Sci. '
                         '2024;15:3130-3139. doi:10.1039/D3SC04185A'),
            'note': ('PoseBusters is the gate. Its limits come from RDKit '
                     'distance-geometry bounds per molecule, not from thresholds '
                     'chosen here. Aromatic flatness tolerance is 0.25 A, which is '
                     'permissive by design; the ring_rms_A distribution below is '
                     'reported as additional characterisation and gates nothing.'),
        },
        'protonation': {
            'applied': not args.skip_protonation,
            'pH': None if args.skip_protonation else args.ph,
            'tool': 'dimorphite-dl, dominant microstate (max_variants=1)',
            'stage': 'applied to 2D SMILES before conformer generation',
            'source_counts': {str(k): int(v) for k, v in
                              qc.protonation_source.value_counts().items()},
            'manually_assigned_candidates': sorted(
                qc.loc[qc.protonation_source == 'manual_assignment',
                       'candidate_id'].astype(str).tolist()),
            'manual_assignment_note': (
                'Molecules flagged protonation_assigned_manually in the input CSV '
                'bypass the pKa predictor and keep the microstate given in their '
                'SMILES. This exists because a predictor can relocate a proton '
                'while conserving net formal charge, which is invisible to every '
                'charge-based check: dimorphite-dl moved the 8AP (2OHM co-crystal '
                'ligand) proton off the aminopyridine ring nitrogen that engages '
                'the Asp32/Asp228 dyad and onto the benzylamino nitrogen, net '
                'charge +1 in both cases. Manually assigned microstates are '
                'pH-invariant by construction and so do not participate in a pH '
                'sensitivity analysis.'),
            'note': ('pH must match the assay whose activity data is cited, and the '
                     'same pH must be used for the receptor Asp32/Asp228 dyad. '
                     'Reference inhibitors passed via --reference are prepared in '
                     'this same run under identical rules.'),
        },
        'by_source': by_source,
        'reported_not_gated': {
            'metrics': ['ring_rms_A', 'interplanar_deg', 'vdw_clash_ratio', 'sa_score'],
            'rationale': ('Cohort membership is decided by PoseBusters and by '
                          'stereochemical determinacy only. These metrics are '
                          'measured and reported so no hand-chosen threshold '
                          'determines which molecules are studied.'),
            'strict_ring_rms_applied': args.strict_ring_rms,
        },
        'integrity': {
            'sdf_roundtrip_checked': int(qc.sdf_roundtrip_ok.notna().sum()),
            'sdf_roundtrip_failures': int((qc.sdf_roundtrip_ok == False).sum()),
            'stereo_preserved_in_3d_checked': int(qc.stereo_preserved_in_3d.notna().sum()),
            'stereo_preserved_in_3d_failures': int((qc.stereo_preserved_in_3d == False).sum()),
            'formal_charge_columns_agree_with_smiles': bool(charges_consistent),
            'formal_charge_disagreements': charge_disagreements,
        },
        'docking_ready': True,
        'next_steps': [
            'Score by PARENT molecule, not by row: group the docking results on '
            'parent_candidate_id. Take the MEDIAN across a parent\'s enumerated '
            'isomers, never the best. A maximum over n draws scales with n, so '
            'best-of-isomers would systematically favour whichever cohort '
            'underspecifies stereochemistry more -- here LoRA, at 45.6% vs '
            '27.6%. A median does not scale with the number of draws. '
            'Best-of-isomers is permitted only as a labelled post-hoc '
            'sensitivity analysis, never as a cohort statistic. See POLICY.md '
            'amendment A3.',
            'n is the number of PARENTS, not the number of rows. Enumerated '
            'isomers are not independent molecules.',
            'Do not make a cohort-level claim that one arm docks better: '
            'POLICY.md amendment A2 withdrew the pre-registered primary '
            'comparison (the achiral subset is 8 and 10 molecules against a '
            'required 40), and no substitute primary is permitted. Docking '
            'serves protocol validation and explicitly post-hoc description.',
            'Convert SDF -> PDBQT with Meeko (mk_prepare_ligand.py). Never route a '
            'ligand through PDB: it discards bond orders and aromaticity.',
            'Prepare the receptor at the SAME pH used here, including the '
            'Asp32/Asp228 dyad protonation state.',
            'Validate the docking protocol by redocking the co-crystal ligand and '
            'reporting RMSD before screening.',
            'After docking, re-run PoseBusters in dock mode for protein-ligand '
            'clash and volume overlap, plus PoseCheck strain energy.',
            'Run retrosynthesis (AiZynthFinder/ASKCOS) on the final shortlist only.',
        ],
    }
    (args.outdir / 'preparation_report.json').write_text(json.dumps(report, indent=2) + '\n')

    print()
    print(json.dumps({'counts': report['counts'],
                      'failure_reasons': report['failure_reason_counts'],
                      'posebusters_per_check': pb_rates}, indent=2))
    print(f"\nDocking-ready ligands: {len(ready)}  ->  {sdf_path}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, help='generated SMILES CSV')
    p.add_argument('--reference', type=Path,
                   help='comparator inhibitor CSV, prepared identically in the same run')
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--ph', type=float,
                   help='REQUIRED unless --skip-protonation. Must match the cited assay.')
    p.add_argument('--skip-protonation', action='store_true',
                   help='Leave input protonation untouched. Not docking-valid for BACE1; '
                        'use only to reproduce an earlier un-protonated run.')
    p.add_argument('--max-stereoisomers', type=int, default=16,
                   help='Enumerate up to this many distinct stereoisomers per '
                        'underspecified parent molecule; parents above the cap are '
                        'withheld and counted. 16 retains 100%% of both BACE1 '
                        'cohorts. Set to 1 to reproduce the old discard behaviour.')
    p.add_argument('--conformers', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prune-rms', type=float, default=0.35)
    p.add_argument('--mmff-iters', type=int, default=2000)
    p.add_argument('--pb-rounds', type=int, default=5,
                   help='Max conformers per molecule to try against PoseBusters')
    p.add_argument('--workers', type=int, default=0, help='PoseBusters max_workers')
    p.add_argument('--strict-ring-rms', type=float, default=None,
                   help='Sensitivity analysis only: additionally require ring RMS '
                        'below this (A). Leave unset so PoseBusters alone gates.')
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()

    if not args.skip_protonation:
        if args.ph is None:
            p.error('--ph is required. BACE1 biochemical assays and physiological '
                    'conditions differ substantially and the choice changes ligand '
                    'charge states; state it explicitly or pass --skip-protonation.')
        if not HAVE_DIMORPHITE:
            p.error('dimorphite-dl not installed:  pip install dimorphite-dl')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
