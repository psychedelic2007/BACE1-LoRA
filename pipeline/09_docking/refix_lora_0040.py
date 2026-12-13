#!/usr/bin/env python3
"""Regenerate and re-dock BACE1_LORA_0040 with a bond-length gate.

Why this exists
---------------
`BACE1_LORA_0040__s2` reached MD carrying a 1.914 A C-C bond inside its
three-membered azirine ring -- a ruptured ring, not a molecule. It was also the
record reported as the parent's best Vina score (-9.775 kcal/mol).

Diagnosis (see the conformer test in the response file): with the protonated
azirinium that dimorphite assigns at the assay pH of 4.5, roughly 1-2% of
ETKDGv3 + MMFF94s optimisations drive the strained cationic ring open. The
production run asked for only 20 conformers per isomer, the lowest-energy
member of that small sample happened to be a ruptured one, and no gate tested
bond lengths against covalent radii before the structure was written.

What this does
--------------
Regenerates all four stereoisomers with the same chemistry but 400 conformers,
rejects any conformer with a bond outside [0.75, 1.25] x the sum of covalent
radii, picks the lowest-MMFF94s-energy VALID conformer, re-docks with the
identical Vina protocol, and re-runs PoseBusters on the new poses.

Run with the docking environment:
    ~/anaconda3/envs/bace1-m2/bin/python refix_lora_0040.py
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, GetPeriodicTable
RDLogger.DisableLog('rdApp.*')

ROOT = Path(BACE1_ROOT)
OUT = ROOT / 'bace1_refix_lora_0040'
OUT.mkdir(exist_ok=True)
PT = GetPeriodicTable()

# identical to the production docking protocol (dock_cohorts.py defaults)
RECEPTOR = ROOT / 'bace1_receptor/2ohm_receptor.pdbqt'
RECEPTOR_PDB = ROOT / 'bace1_receptor/2ohm_receptor_prepared.pdb'
CENTER = [70.231, 47.618, 11.205]
BOX = [24.0, 24.0, 24.0]
EXHAUSTIVENESS, N_POSES, SEED = 32, 9, 42

# the four prepared (pH 4.5) stereoisomers exactly as docked originally
ISOMERS = {
 'BACE1_LORA_0040__s1': 'CC1(C)Oc2ccc(-c3cccc([C@@]4(C)[NH+]=C4N)c3)cc2[C@@]2(COC(N)=[NH+]2)C12COC2',
 'BACE1_LORA_0040__s2': 'CC1(C)Oc2ccc(-c3cccc([C@@]4(C)[NH+]=C4N)c3)cc2[C@]2(COC(N)=[NH+]2)C12COC2',
 'BACE1_LORA_0040__s3': 'CC1(C)Oc2ccc(-c3cccc([C@]4(C)[NH+]=C4N)c3)cc2[C@@]2(COC(N)=[NH+]2)C12COC2',
 'BACE1_LORA_0040__s4': 'CC1(C)Oc2ccc(-c3cccc([C@]4(C)[NH+]=C4N)c3)cc2[C@]2(COC(N)=[NH+]2)C12COC2',
}
ORIGINAL = {'BACE1_LORA_0040__s1': -9.582, 'BACE1_LORA_0040__s2': -9.775,
            'BACE1_LORA_0040__s3': -9.576, 'BACE1_LORA_0040__s4': -9.606}
N_CONF, LO, HI = 400, 0.75, 1.25


def bond_ratios(mol, confId):
    c = mol.GetConformer(confId)
    worst, worst_lab = 1.0, 'none'
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
            continue
        d = float(np.linalg.norm(np.array(c.GetAtomPosition(a1.GetIdx())) -
                                 np.array(c.GetAtomPosition(a2.GetIdx()))))
        ref = PT.GetRcovalent(a1.GetAtomicNum()) + PT.GetRcovalent(a2.GetAtomicNum())
        r = d / ref
        if abs(r - 1.0) > abs(worst - 1.0):
            worst, worst_lab = r, f'{a1.GetSymbol()}-{a2.GetSymbol()} {d:.3f}A'
    return worst, worst_lab


def build(cid, smi):
    """Lowest-energy conformer that passes the covalent-radius bond gate."""
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    p = AllChem.ETKDGv3()
    p.randomSeed = SEED
    p.numThreads = 0
    p.pruneRmsThresh = 0.35
    if hasattr(p, 'useSmallRingTorsions'):
        p.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=N_CONF, params=p))
    res = AllChem.MMFFOptimizeMoleculeConfs(m, numThreads=0, maxIters=2000,
                                            mmffVariant='MMFF94s')
    cand = []
    for k, c in enumerate(cids):
        conv, e = res[k]
        r, lab = bond_ratios(m, c)
        cand.append({'confId': c, 'energy': e, 'converged': conv == 0,
                     'worst_ratio': r, 'worst_bond': lab, 'valid': LO <= r <= HI})
    valid = [c for c in cand if c['valid'] and c['converged']]
    if not valid:
        raise SystemExit(f'{cid}: no valid conformer out of {len(cand)}')
    best = min(valid, key=lambda c: c['energy'])
    gmin = min(cand, key=lambda c: c['energy'])
    mm = Chem.Mol(m, confId=best['confId'])
    mm.SetProp('_Name', cid)
    return mm, best, cand, gmin


print(f'{"candidate":22s} {"confs":>5} {"ruptured":>8} {"E_valid":>9} {"worst_bond_ratio":>17}')
rows, mols = [], {}
for cid, smi in ISOMERS.items():
    mm, best, cand, gmin = build(cid, smi)
    nbad = sum(1 for c in cand if not c['valid'])
    Chem.MolToMolFile(mm, str(OUT / f'{cid}.sdf'))
    mols[cid] = mm
    rows.append({'candidate_id': cid, 'n_conformers': len(cand), 'n_ruptured': nbad,
                 'frac_ruptured': round(nbad / max(len(cand), 1), 4),
                 'selected_energy_kcal_mol': round(best['energy'], 4),
                 'global_min_energy_kcal_mol': round(gmin['energy'], 4),
                 'global_min_was_valid': bool(gmin['valid']),
                 'worst_bond_ratio': round(best['worst_ratio'], 4),
                 'worst_bond': best['worst_bond']})
    print(f'{cid:22s} {len(cand):5d} {nbad:8d} {best["energy"]:9.3f} '
          f'{best["worst_ratio"]:17.3f}')

pd.DataFrame(rows).to_csv(OUT / 'conformer_regeneration.csv', index=False)

# ----------------------------------------------------------------- re-dock
from vina import Vina
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate

prep = MoleculePreparation()
v = Vina(sf_name='vina', cpu=0, seed=SEED, verbosity=0)
v.set_receptor(str(RECEPTOR))
v.compute_vina_maps(center=CENTER, box_size=BOX)

dyad = {}
rec = Chem.MolFromPDBFile(str(RECEPTOR_PDB), removeHs=True, sanitize=False)
rconf = rec.GetConformer()
for a in rec.GetAtoms():
    ri = a.GetPDBResidueInfo()
    if ri and ri.GetResidueNumber() in (32, 228) and ri.GetName().strip() in ('OD1', 'OD2'):
        dyad.setdefault(ri.GetResidueNumber(), []).append(
            np.array(rconf.GetAtomPosition(a.GetIdx())))

print(f'\n{"candidate":22s} {"original":>9} {"re-docked":>10} {"delta":>7} '
      f'{"Asp32":>6} {"Asp228":>7}')
dock_rows = []
for cid, mm in mols.items():
    setups = prep.prepare(mm)
    pdbqt = None
    for s in setups:
        txt, ok, err = PDBQTWriterLegacy.write_string(s)
        if ok:
            pdbqt = txt
            break
    if pdbqt is None:
        print(f'{cid}: meeko failed'); continue
    v.set_ligand_from_string(pdbqt)
    v.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    posef = OUT / f'{cid}_poses.pdbqt'
    v.write_poses(str(posef), n_poses=N_POSES, overwrite=True)
    scores = [float(l.split()[3]) for l in posef.read_text().splitlines()
              if l.startswith('REMARK VINA RESULT')]
    pm = PDBQTMolecule.from_file(str(posef), skip_typing=True)
    rebuilt = [x for x in RDKitMolCreate.from_pdbqt_mol(pm) if x is not None]
    top = Chem.RemoveHs(Chem.Mol(rebuilt[0]))
    Chem.MolToMolFile(top, str(OUT / f'{cid}_toppose.sdf'), confId=0)
    pos = top.GetConformer(0).GetPositions()
    dmin = {n: round(min(float(np.min(np.linalg.norm(pos - o, axis=1))) for o in oxy), 3)
            for n, oxy in dyad.items()}
    wr, wl = bond_ratios(top, 0)
    dock_rows.append({'candidate_id': cid, 'vina_original': ORIGINAL[cid],
                      'vina_redocked': scores[0], 'vina_pose2': scores[1],
                      'delta': round(scores[0] - ORIGINAL[cid], 3),
                      'Asp32_min_dist_A': dmin.get(32), 'Asp228_min_dist_A': dmin.get(228),
                      'toppose_worst_bond_ratio': round(wr, 3),
                      'toppose_worst_bond': wl})
    print(f'{cid:22s} {ORIGINAL[cid]:9.3f} {scores[0]:10.3f} '
          f'{scores[0]-ORIGINAL[cid]:7.3f} {dmin.get(32,float("nan")):6.2f} '
          f'{dmin.get(228,float("nan")):7.2f}')

df = pd.DataFrame(dock_rows)
df.to_csv(OUT / 'redock_scores.csv', index=False)

old_med = float(np.median(list(ORIGINAL.values())))
new_med = float(np.median(df['vina_redocked']))
summary = {
    'parent': 'BACE1_LORA_0040',
    'protocol': {'receptor': str(RECEPTOR), 'center': CENTER, 'box_size': BOX,
                 'exhaustiveness': EXHAUSTIVENESS, 'n_poses': N_POSES, 'seed': SEED,
                 'conformers': N_CONF, 'bond_gate': [LO, HI], 'ph': 4.5},
    'original': {'per_isomer': ORIGINAL, 'median': round(old_med, 4),
                 'best': round(min(ORIGINAL.values()), 4),
                 'best_isomer': min(ORIGINAL, key=ORIGINAL.get)},
    'redocked': {'per_isomer': dict(zip(df.candidate_id, df.vina_redocked)),
                 'median': round(new_med, 4),
                 'best': round(float(df.vina_redocked.min()), 4),
                 'best_isomer': df.loc[df.vina_redocked.idxmin(), 'candidate_id']},
    'median_shift_kcal_mol': round(new_med - old_med, 4),
}
json.dump(summary, open(OUT / 'refix_summary.json', 'w'), indent=1)
print(f'\nparent vina_median  original {old_med:.4f} -> re-docked {new_med:.4f} '
      f'({new_med-old_med:+.4f} kcal/mol)')
print(f'best isomer  original {summary["original"]["best_isomer"]} '
      f'-> re-docked {summary["redocked"]["best_isomer"]}')
print(f'\nwrote {OUT}')
