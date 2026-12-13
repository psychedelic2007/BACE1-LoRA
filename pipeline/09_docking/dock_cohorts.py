#!/usr/bin/env python3
"""
AutoDock Vina docking of the pretrained and LoRA cohorts against BACE1 (2OHM).

STUDY QUESTION
    Does LoRA fine-tuning make DrugGPT produce ligands more likely to bind
    BACE1? Docking is the test. Four clinical BACE1 inhibitors
    (verubecestat, atabecestat, lanabecestat, elenbecestat) plus the 2OHM
    co-crystal ligand 8AP are the comparators.

PRE-CONDITION, ALREADY SATISFIED
    The protocol reproduces the 2OHM co-crystal pose: top-ranked redocked
    8AP pose is 1.149 A heavy-atom RMSD from the crystal, all 20 poses are
    under 2.0 A, and both catalytic aspartates are engaged. See
    bace1_receptor/redock_validation/redock_validation_report.json. Had that
    failed, nothing here would mean anything.

AGGREGATION: THE RULE THAT MATTERS MOST
    A parent molecule with unspecified stereocentres was expanded into
    multiple stereoisomers, and the arms differ sharply in how often that
    happens: LoRA leaves roughly twice the fraction of centres unspecified,
    so it has 959 candidates from 500 parents against 688 from 499.

    Score is therefore aggregated to the PARENT by MEDIAN across its
    isomers, never by best. A maximum over n draws grows with n, so
    best-of-isomers would hand LoRA an advantage created purely by its
    higher isomer multiplicity -- a pure artefact that would look exactly
    like a binding result. The median does not scale with the number of
    draws. n throughout is the number of PARENTS, not the number of docked
    candidates. POLICY.md amendment A3.

    Best-of-isomers is also recorded, solely so the size of the artefact
    that was avoided can be reported.

THE SIZE CONFOUND, AND WHY LIGAND EFFICIENCY IS REPORTED ALONGSIDE
    The Vina score is an extensive quantity: it grows, roughly linearly,
    with the number of heavy atoms, because more atoms make more contacts.
    The two cohorts differ in size -- LoRA's molecules are SMALLER (median
    MW 428 against 451, measured pre-screen). Raw Vina score is therefore
    biased AGAINST LoRA in this comparison.

    Consequences, which must be stated in the paper rather than left for a
    reviewer to notice:
      - If LoRA wins on raw score despite being smaller, the result is
        strengthened, not confounded.
      - If pretrained wins on raw score, that may be nothing but size.
    So every comparison is reported twice: raw Vina score, and ligand
    efficiency LE = -score / heavy_atoms. Heavy-atom count is also carried
    per molecule so the relationship can be modelled directly.

DYAD ENGAGEMENT: A BIOPHYSICAL CHECK, NOT JUST A NUMBER
    Every BACE1 inhibitor pharmacophore is built on hydrogen bonding to the
    Asp32/Asp228 catalytic dyad. A ligand can score well in this pocket
    without touching the dyad, which would be a pose worth nothing
    medicinally. The minimum distance from each ligand to each aspartate
    carboxylate oxygen is therefore recorded for the top pose, and the
    fraction of a cohort engaging both aspartates is reported as a quality
    metric independent of score. "More likely to bind" is a claim about
    this as much as about affinity.

WHAT DOCKING SCORES ARE NOT
    Vina scores are not binding free energies and they do not reliably
    predict activity. They are treated as RANKS. No potency claim, no
    IC50-equivalent, no "this molecule is a BACE1 inhibitor". Three BACE1
    drugs with excellent scores failed in phase 3 for reasons docking
    cannot see.

OUTPUT LAYOUT
    bace1_docking/pretrained/   per-candidate and per-parent scores, poses,
    bace1_docking/lora/         report, all self-contained per arm
    bace1_docking/reference/    the five comparator ligands
    Comparison and figures are produced separately by analyze_docking.py so
    the slow docking step never has to be repeated to change a plot.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

DYAD = (32, 228)
DYAD_CONTACT_CUTOFF = 4.0   # A, heavy-atom to carboxylate oxygen

ARMS = {
    'pretrained': 'bace1_ready/pretrained',
    'lora': 'bace1_ready/lora',
    'reference': 'bace1_ready/reference_v2',
}

_WORKER = {}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ receptor

def load_dyad_oxygens(receptor_pdb):
    """Carboxylate oxygen coordinates of Asp32 and Asp228."""
    rec = Chem.MolFromPDBFile(str(receptor_pdb), removeHs=True, sanitize=False)
    if rec is None:
        raise SystemExit(f'could not read {receptor_pdb}')
    conf = rec.GetConformer()
    out = {}
    for atom in rec.GetAtoms():
        ri = atom.GetPDBResidueInfo()
        if ri is None:
            continue
        if ri.GetResidueNumber() in DYAD and ri.GetName().strip() in ('OD1', 'OD2'):
            p = conf.GetAtomPosition(atom.GetIdx())
            out.setdefault(ri.GetResidueNumber(), []).append([p.x, p.y, p.z])
    missing = [n for n in DYAD if n not in out]
    if missing:
        raise SystemExit(f'dyad residues not found in receptor: {missing}')
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ worker

def init_worker(receptor, center, box_size, seed, cpu_per_worker, receptor_pdb):
    """One Vina object and one set of affinity maps per process.

    Map computation is the expensive setup step, so it is done once per
    worker rather than once per ligand.
    """
    from vina import Vina
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    v = Vina(sf_name='vina', cpu=cpu_per_worker, seed=seed, verbosity=0)
    v.set_receptor(receptor)
    v.compute_vina_maps(center=list(center), box_size=list(box_size))
    _WORKER['vina'] = v
    _WORKER['prep'] = MoleculePreparation()
    _WORKER['writer'] = PDBQTWriterLegacy
    _WORKER['dyad'] = load_dyad_oxygens(receptor_pdb)


def dock_one(task):
    """Dock a single candidate. Returns a result dict; never raises."""
    cid, molblock, exhaustiveness, n_poses, posedir = task
    t0 = time.time()
    base = {'candidate_id': cid, 'docked': False, 'error': None,
            'vina_score_kcal_per_mol': None, 'vina_score_pose2': None,
            'n_poses_returned': None, 'dock_seconds': None}
    for n in DYAD:
        base[f'Asp{n}_min_dist_A'] = None
    try:
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        if mol is None:
            base['error'] = 'molblock_unreadable'
            return base

        setups = _WORKER['prep'].prepare(mol)
        pdbqt = None
        for s in setups:
            txt, ok, err = _WORKER['writer'].write_string(s)
            if ok:
                pdbqt = txt
                break
        if pdbqt is None:
            base['error'] = 'meeko_pdbqt_failed'
            return base

        v = _WORKER['vina']
        v.set_ligand_from_string(pdbqt)
        v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)

        out = Path(posedir) / f'{cid}.pdbqt'
        v.write_poses(str(out), n_poses=n_poses, overwrite=True)

        scores = []
        for line in out.read_text().splitlines():
            if line.startswith('REMARK VINA RESULT'):
                try:
                    scores.append(float(line.split()[3]))
                except (IndexError, ValueError):
                    pass
        if not scores:
            base['error'] = 'no_scores_in_output'
            return base

        base['vina_score_kcal_per_mol'] = scores[0]
        base['vina_score_pose2'] = scores[1] if len(scores) > 1 else None
        base['n_poses_returned'] = len(scores)

        # dyad geometry of the TOP pose only
        from meeko import PDBQTMolecule, RDKitMolCreate
        pm = PDBQTMolecule.from_file(str(out), skip_typing=True)
        rebuilt = [m for m in RDKitMolCreate.from_pdbqt_mol(pm) if m is not None]
        if rebuilt and rebuilt[0].GetNumConformers() > 0:
            heavy = Chem.RemoveHs(Chem.Mol(rebuilt[0]))
            pos = heavy.GetConformer(0).GetPositions()
            for n, oxys in _WORKER['dyad'].items():
                d = min(float(np.min(np.linalg.norm(pos - o, axis=1)))
                        for o in oxys)
                base[f'Asp{n}_min_dist_A'] = round(d, 3)

        base['docked'] = True
        base['dock_seconds'] = round(time.time() - t0, 2)
        return base
    except Exception as e:  # a single bad ligand must not kill the run
        base['error'] = f'{type(e).__name__}: {e}'[:300]
        base['dock_seconds'] = round(time.time() - t0, 2)
        return base


# ------------------------------------------------------------------ cohort

def select_candidates(arm, readydir, n_parents, seed):
    """Seeded sample of parents; every isomer of a chosen parent is carried."""
    man = pd.read_csv(Path(readydir) / 'docking_ready_manifest.csv',
                      keep_default_na=False)
    man = man[man['status'] == 'docking_ready'].copy()
    parents = sorted(man['parent_candidate_id'].unique())
    if n_parents and n_parents < len(parents):
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(parents, size=n_parents, replace=False).tolist())
        sampling = {'mode': 'seeded_random_sample', 'seed': seed,
                    'parents_available': len(parents),
                    'parents_selected': n_parents}
    else:
        chosen = set(parents)
        sampling = {'mode': 'all_available', 'seed': seed,
                    'parents_available': len(parents),
                    'parents_selected': len(parents)}
    sub = man[man['parent_candidate_id'].isin(chosen)].copy()
    sampling['candidates_selected'] = int(len(sub))
    return sub, sampling


def load_molblocks(readydir, wanted):
    """Molblocks for the wanted candidate ids, keyed by id."""
    sdf = Path(readydir) / 'docking_ready_ligands.sdf'
    out = {}
    supp = Chem.SDMolSupplier(str(sdf), removeHs=False)
    for m in supp:
        if m is None or not m.HasProp('_Name'):
            continue
        name = m.GetProp('_Name')
        if name in wanted:
            out[name] = Chem.MolToMolBlock(m)
    return out


def run_arm(arm, readydir, args, provenance):
    outdir = Path(args.outdir) / arm
    posedir = outdir / 'poses'
    posedir.mkdir(parents=True, exist_ok=True)

    n_parents = 0 if arm == 'reference' else args.n_parents
    man, sampling = select_candidates(arm, readydir, n_parents, args.seed)
    wanted = set(man['candidate_id'])
    blocks = load_molblocks(readydir, wanted)
    missing = sorted(wanted - set(blocks))
    if missing:
        print(f'  WARNING {len(missing)} candidates not found in SDF',
              file=sys.stderr)

    tasks = [(cid, blocks[cid], args.exhaustiveness, args.n_poses, str(posedir))
             for cid in man['candidate_id'] if cid in blocks]
    print(f'[{arm}] docking {len(tasks)} candidates from '
          f'{sampling["parents_selected"]} parents '
          f'with {args.workers} workers', file=sys.stderr)

    t0 = time.time()
    results = []
    with Pool(processes=args.workers, initializer=init_worker,
              initargs=(args.receptor, args.center, args.box_size, args.seed,
                        args.cpu_per_worker, args.receptor_pdb)) as pool:
        for i, r in enumerate(pool.imap_unordered(dock_one, tasks, chunksize=1), 1):
            results.append(r)
            if i % 25 == 0 or i == len(tasks):
                el = time.time() - t0
                rate = i / el if el else 0
                eta = (len(tasks) - i) / rate if rate else 0
                print(f'  [{arm}] {i}/{len(tasks)}  '
                      f'{el/60:.1f} min elapsed, ETA {eta/60:.1f} min',
                      file=sys.stderr)
    wall = time.time() - t0

    res = pd.DataFrame(results)
    # carry the per-molecule descriptors the analysis needs
    keep = ['candidate_id', 'parent_candidate_id', 'prepared_smiles', 'inchikey',
            'n_distinct_stereoisomers', 'stereoisomer_index',
            'formal_charge_prepared', 'heavy_atoms', 'mol_weight',
            'rotatable_bonds', 'rings', 'aromatic_rings', 'sa_score']
    keep = [c for c in keep if c in man.columns]
    cand = man[keep].merge(res, on='candidate_id', how='left')
    cand['arm'] = arm
    cand['ligand_efficiency'] = np.where(
        cand['vina_score_kcal_per_mol'].notna() & (cand['heavy_atoms'] > 0),
        -cand['vina_score_kcal_per_mol'] / cand['heavy_atoms'], np.nan)
    for n in DYAD:
        cand[f'contacts_Asp{n}'] = cand[f'Asp{n}_min_dist_A'] <= DYAD_CONTACT_CUTOFF
    cand['contacts_both_dyad'] = (cand[f'contacts_Asp{DYAD[0]}']
                                  & cand[f'contacts_Asp{DYAD[1]}'])
    cand.to_csv(outdir / 'per_candidate_scores.csv', index=False)

    # -------- aggregate to parent: MEDIAN across isomers (A3)
    ok = cand[cand['docked'] == True].copy()  # noqa: E712
    gb = ok.groupby('parent_candidate_id')
    parent = gb.agg(
        n_isomers_docked=('candidate_id', 'count'),
        n_isomers_expanded=('n_distinct_stereoisomers', 'max'),
        vina_median=('vina_score_kcal_per_mol', 'median'),
        vina_best=('vina_score_kcal_per_mol', 'min'),
        vina_worst=('vina_score_kcal_per_mol', 'max'),
        le_median=('ligand_efficiency', 'median'),
        le_best=('ligand_efficiency', 'max'),
        heavy_atoms=('heavy_atoms', 'median'),
        mol_weight=('mol_weight', 'median'),
        sa_score=('sa_score', 'median'),
        rotatable_bonds=('rotatable_bonds', 'median'),
        rings=('rings', 'median'),
        aromatic_rings=('aromatic_rings', 'median'),
        formal_charge=('formal_charge_prepared', 'median'),
        dyad_both_frac=('contacts_both_dyad', 'mean'),
        Asp32_min=(f'Asp{DYAD[0]}_min_dist_A', 'median'),
        Asp228_min=(f'Asp{DYAD[1]}_min_dist_A', 'median'),
    ).reset_index()
    parent['vina_isomer_spread'] = parent['vina_worst'] - parent['vina_best']
    parent['best_minus_median'] = parent['vina_best'] - parent['vina_median']
    parent['arm'] = arm
    # representative SMILES = the isomer closest to the parent median
    rep = []
    for pid, g in ok.groupby('parent_candidate_id'):
        med = g['vina_score_kcal_per_mol'].median()
        row = g.iloc[(g['vina_score_kcal_per_mol'] - med).abs().argsort().iloc[0]]
        rep.append({'parent_candidate_id': pid,
                    'representative_candidate_id': row['candidate_id'],
                    'representative_smiles': row.get('prepared_smiles'),
                    'best_candidate_id': g.loc[
                        g['vina_score_kcal_per_mol'].idxmin(), 'candidate_id']})
    parent = parent.merge(pd.DataFrame(rep), on='parent_candidate_id', how='left')
    parent.to_csv(outdir / 'per_parent_scores.csv', index=False)

    failed = cand[cand['docked'] != True]  # noqa: E712
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'arm': arm,
        'sampling': sampling,
        'counts': {
            'candidates_attempted': int(len(tasks)),
            'candidates_docked': int(len(ok)),
            'candidates_failed': int(len(failed)),
            'parents_with_at_least_one_pose': int(parent.shape[0]),
        },
        'failure_reasons': (failed['error'].value_counts().to_dict()
                            if len(failed) else {}),
        'score_summary_parent_median': {
            'n_parents': int(parent.shape[0]),
            'mean': round(float(parent['vina_median'].mean()), 4),
            'sd': round(float(parent['vina_median'].std(ddof=1)), 4),
            'min': round(float(parent['vina_median'].min()), 4),
            'q25': round(float(parent['vina_median'].quantile(.25)), 4),
            'median': round(float(parent['vina_median'].median()), 4),
            'q75': round(float(parent['vina_median'].quantile(.75)), 4),
            'max': round(float(parent['vina_median'].max()), 4),
        },
        'ligand_efficiency_summary': {
            'median': round(float(parent['le_median'].median()), 4),
            'q25': round(float(parent['le_median'].quantile(.25)), 4),
            'q75': round(float(parent['le_median'].quantile(.75)), 4),
        },
        'dyad_engagement': {
            'definition': (f'heavy atom within {DYAD_CONTACT_CUTOFF} A of a '
                           'carboxylate oxygen of BOTH Asp32 and Asp228, '
                           'top pose'),
            'fraction_of_docked_candidates': round(
                float(ok['contacts_both_dyad'].mean()), 4),
            'parents_with_all_isomers_engaging': int(
                (parent['dyad_both_frac'] == 1.0).sum()),
            'parents_with_no_isomer_engaging': int(
                (parent['dyad_both_frac'] == 0.0).sum()),
        },
        'aggregation': {
            'rule': ('parent median across enumerated stereoisomers; n is '
                     'the number of parents. POLICY.md A3.'),
            'median_isomers_per_parent': float(
                parent['n_isomers_docked'].median()),
            'max_isomers_per_parent': int(parent['n_isomers_docked'].max()),
            'best_minus_median_mean_kcal': round(
                float(parent['best_minus_median'].mean()), 4),
            'best_minus_median_note': (
                'How much better best-of-isomers looks than the median. This '
                'is the size of the artefact that taking the best would have '
                'introduced, and it scales with isomer count, so it is '
                'larger in whichever arm underspecifies stereochemistry '
                'more. Reported, never used.'),
        },
        'timing': {'wall_seconds': round(wall, 1),
                   'workers': args.workers,
                   'cpu_per_worker': args.cpu_per_worker,
                   'mean_seconds_per_candidate': round(
                       float(ok['dock_seconds'].mean()), 2) if len(ok) else None},
        'provenance': provenance,
        'artifacts': {
            'per_candidate_scores.csv': 'one row per docked stereoisomer',
            'per_parent_scores.csv': ('one row per parent molecule, '
                                      'median-aggregated. THIS is the unit of '
                                      'analysis'),
            'poses/': 'all returned poses per candidate, Vina PDBQT',
        },
    }
    (outdir / 'docking_report.json').write_text(json.dumps(report, indent=1,
                                                           default=str))
    print(f'[{arm}] done: {len(ok)}/{len(tasks)} docked, '
          f'{parent.shape[0]} parents, {wall/60:.1f} min', file=sys.stderr)
    return parent, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--receptor', default='bace1_receptor/2ohm_receptor.pdbqt')
    ap.add_argument('--receptor-pdb',
                    default='bace1_receptor/2ohm_receptor_prepared.pdb')
    ap.add_argument('--center', type=float, nargs=3,
                    default=[70.231, 47.618, 11.205])
    ap.add_argument('--box-size', type=float, nargs=3, default=[24.0, 24.0, 24.0])
    ap.add_argument('--n-parents', type=int, default=200,
                    help='parents sampled per generated arm (0 = all)')
    ap.add_argument('--exhaustiveness', type=int, default=32)
    ap.add_argument('--n-poses', type=int, default=9)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--cpu-per-worker', type=int, default=2)
    ap.add_argument('--outdir', default='bace1_docking')
    ap.add_argument('--arms', nargs='*', default=list(ARMS))
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    provenance = {
        'engine': 'AutoDock Vina 1.2.7 (python bindings)',
        'scoring_function': 'vina',
        'exhaustiveness': args.exhaustiveness,
        'n_poses': args.n_poses,
        'seed': args.seed,
        'box_center': list(args.center),
        'box_size': list(args.box_size),
        'script_sha256': file_hash(Path(__file__)),
        'receptor_pdbqt_sha256': file_hash(args.receptor),
        'redock_validation': {
            'ligand': '8AP (2OHM co-crystal)',
            'top_pose_rmsd_A': 1.149,
            'all_20_poses_under_2A': True,
            'report': ('bace1_receptor/redock_validation/'
                       'redock_validation_report.json'),
        },
        'scores_are_ranks': (
            'Vina scores are not binding free energies and do not reliably '
            'predict activity. Treated as ranks throughout. No potency claim '
            'is made from them.'),
    }
    for arm in args.arms:
        rd = ARMS[arm]
        provenance[f'{arm}_manifest_sha256'] = file_hash(
            Path(rd) / 'docking_ready_manifest.csv')
        provenance[f'{arm}_sdf_sha256'] = file_hash(
            Path(rd) / 'docking_ready_ligands.sdf')

    all_parent, all_cand = [], []
    for arm in args.arms:
        p, c = run_arm(arm, ARMS[arm], args, provenance)
        all_parent.append(p)
        all_cand.append(c)

    pd.concat(all_parent, ignore_index=True).to_csv(
        Path(args.outdir) / 'all_parents.csv', index=False)
    pd.concat(all_cand, ignore_index=True).to_csv(
        Path(args.outdir) / 'all_candidates.csv', index=False)
    (Path(args.outdir) / 'docking_provenance.json').write_text(
        json.dumps(provenance, indent=1, default=str))
    print('\nwrote combined tables and provenance to '
          f'{args.outdir}/', file=sys.stderr)


if __name__ == '__main__':
    main()
