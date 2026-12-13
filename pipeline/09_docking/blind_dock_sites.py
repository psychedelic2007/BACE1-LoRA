#!/usr/bin/env python3
"""Whole-protein (blind) docking: does each ligand prefer the catalytic site?

The reviewer asks whether the ligands bind the active site more strongly than
anywhere else on BACE1, and whether blind docking was performed. The production
docking used a 24 A box centred on the catalytic dyad, i.e. site-directed. This
script repeats the docking with a box enclosing the ENTIRE receptor, then
classifies every returned pose as catalytic-site or elsewhere and reports the
score margin between the best pose of each class.

8AP, the 2OHM co-crystal ligand, is included as a positive control: if blind
docking cannot place 8AP in its own crystallographic site, the blind result
carries no weight for anything else.

Run with the docking environment:
    ~/anaconda3/envs/bace1-m2/bin/python blind_dock_sites.py
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = Path(BACE1_ROOT)
OUT = ROOT / 'bace1_blind_docking'
OUT.mkdir(exist_ok=True)

RECEPTOR = ROOT / 'bace1_receptor/2ohm_receptor.pdbqt'
RECEPTOR_PDB = ROOT / 'bace1_receptor/2ohm_receptor_prepared.pdb'
SITE_CENTER = np.array([70.231, 47.618, 11.205])   # production, site-directed
MARGIN = 8.0          # A of padding around the receptor
EXHAUSTIVENESS = 64   # raised from 32: the search volume is ~30x larger
N_POSES = 20
SEED = 42
CATALYTIC_CUTOFF = 5.0   # A, ligand heavy atom to a dyad carboxylate oxygen

LIGANDS = {
    '8AP (2OHM co-crystal, CONTROL)': ROOT / 'bace1_ready/reference_v2/sdf_individual/reference_8AP_2OHM.sdf',
    'atabecestat':  ROOT / 'bace1_ready/reference_v2/sdf_individual/reference_atabecestat.sdf',
    'elenbecestat': ROOT / 'bace1_ready/reference_v2/sdf_individual/reference_elenbecestat.sdf',
    'lanabecestat': ROOT / 'bace1_ready/reference_v2/sdf_individual/reference_lanabecestat.sdf',
    'verubecestat': ROOT / 'bace1_ready/reference_v2/sdf_individual/reference_verubecestat.sdf',
    'lora_0040':    ROOT / 'bace1_refix_lora_0040/BACE1_LORA_0040__s2.sdf',   # corrected structure
    'lora_0117':    ROOT / 'bace1_md/build/lora_0117/lora_0117.sdf',
    'lora_0342':    ROOT / 'bace1_md/build/lora_0342/lora_0342.sdf',
    'pre_0080':     ROOT / 'bace1_md/build/pre_0080/pre_0080.sdf',
    'pre_0385':     ROOT / 'bace1_md/build/pre_0385/pre_0385.sdf',
    'pre_0452':     ROOT / 'bace1_md/build/pre_0452/pre_0452.sdf',
}

# ------------------------------------------------------------------ receptor
rec = Chem.MolFromPDBFile(str(RECEPTOR_PDB), removeHs=True, sanitize=False)
rpos = rec.GetConformer().GetPositions()
lo, hi = rpos.min(0) - MARGIN, rpos.max(0) + MARGIN
CENTER = ((lo + hi) / 2).tolist()
BOX = (hi - lo).tolist()

dyad = {}
rconf = rec.GetConformer()
for a in rec.GetAtoms():
    ri = a.GetPDBResidueInfo()
    if ri and ri.GetResidueNumber() in (32, 228) and ri.GetName().strip() in ('OD1', 'OD2'):
        dyad.setdefault(ri.GetResidueNumber(), []).append(
            np.array(rconf.GetAtomPosition(a.GetIdx())))
DYAD_O = np.array([o for v in dyad.values() for o in v])
DYAD_MID = DYAD_O.mean(0)

print(f'receptor box  centre {np.round(CENTER,2)}  size {np.round(BOX,1)} A '
      f'({np.prod(BOX)/1000:.0f} nm^3, vs 13.8 nm^3 site-directed)')
print(f'dyad carboxylate oxygens: {len(DYAD_O)}  midpoint {np.round(DYAD_MID,2)}')

# ------------------------------------------------------------------ dock
from vina import Vina
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate

prep = MoleculePreparation()
v = Vina(sf_name='vina', cpu=0, seed=SEED, verbosity=0)
v.set_receptor(str(RECEPTOR))
print('computing maps over the whole receptor ...', flush=True)
v.compute_vina_maps(center=CENTER, box_size=BOX)
print('maps done', flush=True)

rows = []
for name, path in LIGANDS.items():
    mol = Chem.MolFromMolFile(str(path), removeHs=False)
    if mol is None:
        print(f'{name}: unreadable {path}', file=sys.stderr)
        continue
    setups = prep.prepare(mol)
    pdbqt = None
    for s in setups:
        txt, ok, err = PDBQTWriterLegacy.write_string(s)
        if ok:
            pdbqt = txt
            break
    if pdbqt is None:
        print(f'{name}: meeko failed', file=sys.stderr)
        continue
    v.set_ligand_from_string(pdbqt)
    v.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    safe = name.split(' ')[0].replace('(', '').replace(')', '')
    posef = OUT / f'{safe}_blind.pdbqt'
    v.write_poses(str(posef), n_poses=N_POSES, overwrite=True)

    scores = [float(l.split()[3]) for l in posef.read_text().splitlines()
              if l.startswith('REMARK VINA RESULT')]
    pm = PDBQTMolecule.from_file(str(posef), skip_typing=True)
    rebuilt = [x for x in RDKitMolCreate.from_pdbqt_mol(pm) if x is not None][0]
    heavy = Chem.RemoveHs(Chem.Mol(rebuilt))
    for k in range(heavy.GetNumConformers()):
        pos = heavy.GetConformer(k).GetPositions()
        dmin = float(np.min(np.linalg.norm(pos[:, None, :] - DYAD_O[None, :, :], axis=2)))
        cdist = float(np.linalg.norm(pos.mean(0) - DYAD_MID))
        rows.append({'ligand': name, 'pose_rank': k + 1,
                     'vina_kcal_per_mol': scores[k] if k < len(scores) else np.nan,
                     'min_dist_to_dyad_O_A': round(dmin, 3),
                     'centroid_dist_to_dyad_A': round(cdist, 3),
                     'site': 'catalytic' if dmin <= CATALYTIC_CUTOFF else 'other',
                     'centroid_xyz': np.round(pos.mean(0), 2).tolist()})
    print(f'  {name:32s} best {scores[0]:7.3f}  top-pose dyad dist '
          f'{rows[-N_POSES]["min_dist_to_dyad_O_A"]:6.2f} A', flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'blind_docking_poses.csv', index=False)

# ------------------------------------------------------------------ summarise
summ = []
for name, g in df.groupby('ligand', sort=False):
    cat, oth = g[g.site == 'catalytic'], g[g.site == 'other']
    best_cat = cat.vina_kcal_per_mol.min() if len(cat) else np.nan
    best_oth = oth.vina_kcal_per_mol.min() if len(oth) else np.nan
    top = g.sort_values('pose_rank').iloc[0]
    summ.append({'ligand': name,
                 'top_pose_site': top.site,
                 'top_pose_score': top.vina_kcal_per_mol,
                 'top_pose_dyad_dist_A': top.min_dist_to_dyad_O_A,
                 'n_poses_catalytic': int(len(cat)), 'n_poses_total': int(len(g)),
                 'best_catalytic': best_cat, 'best_other_site': best_oth,
                 'margin_kcal_per_mol': (round(best_oth - best_cat, 3)
                                         if not (np.isnan(best_cat) or np.isnan(best_oth))
                                         else np.nan),
                 'best_catalytic_rank': (int(cat.sort_values('vina_kcal_per_mol').iloc[0].pose_rank)
                                         if len(cat) else None)})
s = pd.DataFrame(summ)
s.to_csv(OUT / 'blind_docking_summary.csv', index=False)
json.dump({'protocol': {'receptor': str(RECEPTOR), 'center': CENTER, 'box_size': BOX,
                        'box_volume_nm3': round(float(np.prod(BOX)) / 1000, 1),
                        'exhaustiveness': EXHAUSTIVENESS, 'n_poses': N_POSES, 'seed': SEED,
                        'catalytic_cutoff_A': CATALYTIC_CUTOFF},
           'summary': s.to_dict('records')},
          open(OUT / 'blind_docking_report.json', 'w'), indent=1, default=float)

pd.set_option('display.width', 200)
print('\n' + s.to_string(index=False))
print(f'\nwrote {OUT}')
