#!/usr/bin/env python3
"""
Redocking validation of the 2OHM co-crystal ligand 8AP.

WHY THIS EXISTS
    POLICY.md section 4 requires, before docking begins, that the docking
    protocol be shown to reproduce a known pose. This is that test, and it
    is a GO / NO-GO gate: if it fails, no generated ligand is docked until
    the protocol is fixed. Nothing downstream is meaningful otherwise -- a
    binding-energy distribution from a protocol that cannot place a ligand
    whose answer is known is a distribution of noise.

WHAT IS BEING TESTED
    The whole production pipeline, not just the scoring function. The 8AP
    used here is the molecule that came out of
    `prepare_docking_ready_ligands.py`: built from SMILES by ETKDGv3,
    minimised with MMFF94s, PoseBusters-gated, and carrying the MANUALLY
    ASSIGNED +1 microstate required by POLICY.md amendment A4 (dimorphite-dl
    relocates this proton off the aminopyridine ring nitrogen that engages
    the Asp32/Asp228 dyad, while conserving net charge, so the predictor is
    wrong here in a way no charge-based check can see).

    Docking therefore starts from a computed conformer, NOT from the crystal
    conformer. That is the strict version of the test: it asks whether the
    pipeline can find the crystal pose from scratch, rather than whether the
    scoring function can recognise a pose it was handed.

PASS CRITERION
    Symmetry-corrected heavy-atom RMSD of the top-ranked pose to the crystal
    pose, with 2.0 A as the conventional threshold. Reported alongside:
      - best RMSD over all returned poses, which says whether the correct
        pose was FOUND but mis-ranked. That is a different and milder
        failure than not finding it at all, and the two must not be
        conflated.
      - the rank of the first pose under 2.0 A.
      - whether the top pose contacts both catalytic aspartates, which is
        the interaction the whole BACE1 pharmacophore is built on. A pose
        can be under 2 A and still miss the dyad; it should not pass
        silently.

    RMSD is computed with RDKit GetBestRMS, which enumerates automorphisms,
    so the symmetry-equivalent atoms of the two rings cannot inflate it.
    Hydrogens are excluded because the crystal structure has none, and
    formal charges are neutralised before matching because the docked
    molecule is the +1 microstate while the crystal deposition is drawn
    neutral -- the heavy-atom graph is identical either way.

HONEST LIMITS OF THIS TEST
    One ligand, 15 heavy atoms, 200 Da, at 2.70 A resolution. Passing says
    the protocol can reproduce one known pose in this pocket. It does not
    establish accuracy for the 400-450 Da drug-like ligands that the study
    actually docks, and it is not a validation of the scoring function's
    ability to RANK different molecules, which is the thing the main
    analysis depends on and which no single-ligand redock can establish.
    Say so in the paper.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog('rdApp.*')

CRYSTAL_TEMPLATE_SMILES = 'Nc1ncccc1NCc1ccccc1'  # 8AP heavy-atom graph, neutral
DYAD = (32, 228)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def skeleton(mol):
    """Heavy-atom connectivity skeleton, for symmetry-aware RMSD.

    Formal charges, aromatic flags and bond orders are all stripped. RMSD is
    a function of coordinates and of the atom correspondence only, so bond
    orders are irrelevant to it -- but they break the graph match, because
    the docked molecule is the +1 microstate carrying a protonated
    aminopyridine ring nitrogen while the crystal entry is deposited
    neutral. Reducing both to element-and-connectivity makes the two graphs
    identical by construction, so GetBestRMS can enumerate automorphisms
    instead of failing to find a substructure match.
    """
    m = Chem.RWMol(Chem.RemoveHs(Chem.Mol(mol)))
    for a in m.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    for b in m.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    out = m.GetMol()
    Chem.SanitizeMol(out, Chem.SANITIZE_SYMMRINGS | Chem.SANITIZE_ADJUSTHS)
    return out


def pose_scores_from_pdbqt(path, n_expected):
    """Vina affinities, read from the REMARK lines of the written poses.

    Read from the file rather than from Vina's in-memory energies() because
    the file is the artifact that is kept, so scores and coordinates cannot
    drift apart.
    """
    scores = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('REMARK VINA RESULT'):
            try:
                scores.append(float(line.split()[3]))
            except (IndexError, ValueError):
                scores.append(None)
    while len(scores) < n_expected:
        scores.append(None)
    return scores


def load_crystal(pdb_path):
    raw = Chem.MolFromPDBFile(str(pdb_path), removeHs=True, sanitize=False)
    if raw is None:
        sys.exit(f'could not read crystal ligand from {pdb_path}')
    tmpl = Chem.MolFromSmiles(CRYSTAL_TEMPLATE_SMILES)
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw)
    except Exception as e:
        sys.exit(f'bond-order assignment against the 8AP template failed: {e}')
    return mol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--receptor', default='bace1_receptor/2ohm_receptor.pdbqt')
    ap.add_argument('--receptor-pdb', default='bace1_receptor/2ohm_receptor_prepared.pdb')
    ap.add_argument('--crystal-ligand', default='bace1_receptor/8AP_crystal.pdb')
    ap.add_argument('--prepped-sdf', default='bace1_ready/pretrained/docking_ready_ligands.sdf')
    ap.add_argument('--ligand-name', default='8AP_2OHM')
    ap.add_argument('--center', type=float, nargs=3,
                    default=[70.231, 47.618, 11.205])
    ap.add_argument('--box-size', type=float, nargs=3, default=[24.0, 24.0, 24.0])
    ap.add_argument('--exhaustiveness', type=int, default=32)
    ap.add_argument('--n-poses', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cpu', type=int, default=0)
    ap.add_argument('--rmsd-threshold', type=float, default=2.0)
    ap.add_argument('--outdir', default='bace1_receptor/redock_validation')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
    from vina import Vina

    # ---------------------------------------------------- inputs
    crystal = load_crystal(args.crystal_ligand)
    crystal_cmp = skeleton(crystal)
    print(f'crystal ligand: {crystal.GetNumAtoms()} heavy atoms', file=sys.stderr)

    supplier = Chem.SDMolSupplier(args.prepped_sdf, removeHs=False)
    lig = None
    for m in supplier:
        if m is None:
            continue
        if m.HasProp('_Name') and args.ligand_name in m.GetProp('_Name'):
            lig = m
            break
    if lig is None:
        sys.exit(f'{args.ligand_name} not found in {args.prepped_sdf}')
    print(f'docking input: {args.ligand_name} from the production pipeline, '
          f'{lig.GetNumAtoms()} atoms, formal charge '
          f'{Chem.GetFormalCharge(lig)}', file=sys.stderr)

    # ---------------------------------------------------- ligand pdbqt
    prep = MoleculePreparation()
    setups = prep.prepare(lig)
    pdbqt_string = None
    for setup in setups:
        s, ok, err = PDBQTWriterLegacy.write_string(setup)
        if ok:
            pdbqt_string = s
            break
        print(f'  meeko writer: {err}', file=sys.stderr)
    if pdbqt_string is None:
        sys.exit('could not write ligand PDBQT')
    lig_pdbqt = outdir / f'{args.ligand_name}_input.pdbqt'
    lig_pdbqt.write_text(pdbqt_string)

    # ---------------------------------------------------- dock
    v = Vina(sf_name='vina', cpu=args.cpu, seed=args.seed, verbosity=1)
    v.set_receptor(args.receptor)
    v.set_ligand_from_file(str(lig_pdbqt))
    v.compute_vina_maps(center=list(args.center), box_size=list(args.box_size))
    v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)
    out_pdbqt = outdir / f'{args.ligand_name}_redocked.pdbqt'
    v.write_poses(str(out_pdbqt), n_poses=args.n_poses, overwrite=True)

    # ---------------------------------------------------- score the poses
    pm = PDBQTMolecule.from_file(str(out_pdbqt), skip_typing=True)
    poses = RDKitMolCreate.from_pdbqt_mol(pm)
    poses = [p for p in poses if p is not None]
    if not poses:
        sys.exit('no poses could be rebuilt from the docked PDBQT')
    pose_mol = poses[0]
    n_conf = pose_mol.GetNumConformers()
    print(f'rebuilt {n_conf} poses', file=sys.stderr)

    pose_cmp = skeleton(pose_mol)
    scores = pose_scores_from_pdbqt(out_pdbqt, pose_cmp.GetNumConformers())

    results = []
    dyad_contacts = {}
    rec = Chem.MolFromPDBFile(args.receptor_pdb, removeHs=True, sanitize=False)
    dyad_pos = {}
    if rec is not None:
        conf = rec.GetConformer()
        for atom in rec.GetAtoms():
            ri = atom.GetPDBResidueInfo()
            if ri is None:
                continue
            if ri.GetResidueNumber() in DYAD and ri.GetName().strip() in ('OD1', 'OD2'):
                p = conf.GetAtomPosition(atom.GetIdx())
                dyad_pos.setdefault(ri.GetResidueNumber(), []).append(
                    np.array([p.x, p.y, p.z]))

    for i in range(pose_cmp.GetNumConformers()):
        single = Chem.Mol(pose_cmp)
        single.RemoveAllConformers()
        single.AddConformer(pose_cmp.GetConformer(i), assignId=True)
        try:
            rmsd = rdMolAlign.GetBestRMS(single, crystal_cmp)
        except Exception as e:
            print(f'  pose {i}: RMSD failed ({e})', file=sys.stderr)
            rmsd = float('nan')
        # dyad contact of this pose
        pos = single.GetConformer().GetPositions()
        contacts = {}
        for resnum, oxys in dyad_pos.items():
            d = min(float(np.min(np.linalg.norm(pos - o, axis=1))) for o in oxys)
            contacts[f'Asp{resnum}_min_dist_A'] = round(d, 2)
        results.append({
            'pose_rank': i + 1,
            'vina_score_kcal_per_mol': (round(scores[i], 3)
                                        if scores[i] is not None else None),
            'rmsd_to_crystal_A': (None if np.isnan(rmsd) else round(float(rmsd), 3)),
            **contacts,
        })
        dyad_contacts[i + 1] = contacts

    valid = [r for r in results if r['rmsd_to_crystal_A'] is not None]
    top = results[0]
    best = min(valid, key=lambda r: r['rmsd_to_crystal_A']) if valid else None
    first_under = next((r for r in valid
                        if r['rmsd_to_crystal_A'] <= args.rmsd_threshold), None)

    top_rmsd = top['rmsd_to_crystal_A']
    passed = top_rmsd is not None and top_rmsd <= args.rmsd_threshold
    dyad_ok = all(v <= 4.0 for k, v in top.items()
                  if k.startswith('Asp') and isinstance(v, (int, float)))

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(Path(__file__)),
        'purpose': ('POLICY.md section 4 redocking validation: the docking '
                    'protocol must reproduce the 2OHM co-crystal pose before '
                    'any generated ligand is docked. GO / NO-GO gate.'),
        'gate': {
            'criterion': (f'symmetry-corrected heavy-atom RMSD of the '
                          f'TOP-RANKED pose <= {args.rmsd_threshold} A'),
            'top_pose_rmsd_A': top_rmsd,
            'PASSED': bool(passed),
            'top_pose_contacts_both_aspartates_within_4A': bool(dyad_ok),
            'best_rmsd_over_all_poses_A': best['rmsd_to_crystal_A'] if best else None,
            'rank_of_best_rmsd_pose': best['pose_rank'] if best else None,
            'rank_of_first_pose_under_threshold': (first_under['pose_rank']
                                                   if first_under else None),
            'interpretation': (
                'Top pose within threshold: protocol reproduces the known '
                'pose and ranks it first.' if passed else
                'Top pose OUTSIDE threshold. If best_rmsd_over_all_poses is '
                'within threshold at a worse rank, the protocol FINDS the '
                'pose but MIS-RANKS it, which is a scoring-function failure '
                'and not a search failure; the two must be reported '
                'differently. If no pose is within threshold, the search '
                'itself failed. Either way this is a NO-GO: do not dock '
                'generated ligands.'),
        },
        'protocol': {
            'engine': 'AutoDock Vina 1.2.7 (python bindings)',
            'scoring_function': 'vina',
            'exhaustiveness': args.exhaustiveness,
            'n_poses': args.n_poses,
            'seed': args.seed,
            'box_center': list(args.center),
            'box_size': list(args.box_size),
            'box_rationale': (
                'Centre is the bounding-box centre of the 18 pocket-lining '
                'residues (30, 32, 34, 35, 71-76, 108, 115, 118, 120, 228, '
                '230-232, 235), not the 8AP centroid: 8AP is a 200 Da '
                'fragment occupying a small part of the cleft, and a box '
                'drawn around it would not enclose the subsites that 400-450 '
                'Da drug-like ligands must reach. 24 A cube encloses 100% of '
                'pocket-lining atoms and 100% of 8AP atoms.'),
            'ligand_source': (
                f'{args.ligand_name} taken from {args.prepped_sdf}, i.e. the '
                'molecule produced by the production ligand pipeline '
                '(ETKDGv3 / MMFF94s / PoseBusters-gated) with the manually '
                'assigned microstate of POLICY.md A4. Docking starts from a '
                'COMPUTED conformer, not the crystal conformer.'),
        },
        'receptor': {
            'source_pdb': '2OHM',
            'resolution_A': 2.70,
            'chain': 'A',
            'protein_atoms_kept': 2966,
            'receptor_pdbqt_atoms': 3597,
            'removed': ['HOH (75)', 'DMS (4, cryoprotectant)',
                        'IOD (2, phasing)', '8AP (docked ligand)'],
            'observed_residues': 377,
            'numbering_range': [-1, 385],
            'internal_chain_break': {
                'gap': '158-167 (GLY158-LEU167, 10 residues)',
                'min_distance_to_8AP_A': 12.95,
                'decision': ('NOT modelled. The gap flanks sit 13-19 A from '
                             'the ligand, so the loop lines no part of the '
                             'binding site. Blunt ends declared at A:157 and '
                             'A:168. Modelling it would add an unvalidated '
                             'predicted loop for no benefit to the pocket.'),
            },
            'n_terminal_missing': ('residues -16 to -2 (propeptide tail), '
                                   'unmodelled, remote from the site'),
            'catalytic_dyad': ('Asp32 and Asp228 both present and hydrogen '
                               'bonded to 8AP in the crystal at 2.64 and '
                               '2.91 A'),
            'dyad_protonation_note': (
                'Vina is an empirical scoring function and does not use '
                'explicit protein electrostatics, so dyad protonation state '
                'has little effect on the docking score. It is decisive for '
                'MD and for any MM-GBSA rescoring, and must be fixed and '
                'pre-registered before that stage rather than tuned.'),
            'files': {
                k: file_hash(k) for k in [
                    'bace1_receptor/raw/2ohm.pdb',
                    'bace1_receptor/2ohm_protein.pdb',
                    'bace1_receptor/2ohm_receptor.pdbqt',
                    'bace1_receptor/8AP_crystal.pdb',
                ] if Path(k).exists()
            },
        },
        'rmsd_method': (
            'RDKit rdMolAlign.GetBestRMS on heavy atoms with formal charges '
            'neutralised. GetBestRMS enumerates molecular automorphisms, so '
            'the symmetry-equivalent ring atoms cannot inflate the value. '
            'Charges are cleared because the docked molecule is the +1 '
            'microstate while the crystal entry is drawn neutral; the '
            'heavy-atom graph is identical.'),
        'poses': results,
        'limitations': [
            'One ligand, 15 heavy atoms, 200 Da, 2.70 A resolution. Passing '
            'shows the protocol reproduces one known pose in this pocket.',
            'It does NOT establish pose accuracy for the 400-450 Da '
            'drug-like ligands this study docks.',
            'It does NOT validate the scoring function\'s ability to RANK '
            'different molecules against each other, which is what the main '
            'analysis depends on. No single-ligand redock can.',
            '2OHM is a fragment-bound structure. The pocket, and the flap in '
            'particular, is induced-fit in BACE1, so a conformation captured '
            'with a 200 Da fragment may not be the one drug-like inhibitors '
            'select. This is a limitation of the pre-registered receptor '
            'choice and should be stated rather than discovered by a '
            'reviewer.',
        ],
        'artifacts': {
            str(lig_pdbqt): 'ligand input used for docking',
            str(out_pdbqt): 'all returned poses',
        },
    }

    rp = outdir / 'redock_validation_report.json'
    rp.write_text(json.dumps(report, indent=1, default=str))

    # ---------------------------------------------------- console
    print('\n=== pose table ===', file=sys.stderr)
    print(f'{"rank":>5s}{"vina":>9s}{"RMSD":>8s}   dyad contacts', file=sys.stderr)
    for r in results[:10]:
        dy = ' '.join(f'{k.replace("_min_dist_A","")}={v}'
                      for k, v in r.items() if k.startswith('Asp'))
        sc = r['vina_score_kcal_per_mol']
        rm = r['rmsd_to_crystal_A']
        print(f'{r["pose_rank"]:5d}'
              f'{"      n/a" if sc is None else f"{sc:9.3f}"}'
              f'{"     n/a" if rm is None else f"{rm:8.3f}"}   {dy}',
              file=sys.stderr)

    g = report['gate']
    print('\n=== GATE ===', file=sys.stderr)
    print(f'  top-pose RMSD        : {g["top_pose_rmsd_A"]} A '
          f'(threshold {args.rmsd_threshold})', file=sys.stderr)
    print(f'  best RMSD any pose   : {g["best_rmsd_over_all_poses_A"]} A '
          f'at rank {g["rank_of_best_rmsd_pose"]}', file=sys.stderr)
    print(f'  dyad contact (top)   : {g["top_pose_contacts_both_aspartates_within_4A"]}',
          file=sys.stderr)
    print(f'  RESULT               : {"PASS" if passed else "FAIL -- NO-GO"}',
          file=sys.stderr)
    print(f'\nwrote {rp}', file=sys.stderr)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
