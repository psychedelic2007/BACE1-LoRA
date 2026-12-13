#!/usr/bin/env python3
"""Scan every docking-ready 3D structure for bond-length outliers.

A bond is flagged when its length falls outside [0.75, 1.25] x the sum of the
two atoms' covalent radii -- the same style of test PoseBusters applies. This
exists because BACE1_LORA_0040__s2 reached MD with a 1.914 A C-C bond inside a
three-membered ring, and the question is whether that was isolated.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import csv, glob, os, sys
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import GetPeriodicTable
RDLogger.DisableLog('rdApp.*')
PT = GetPeriodicTable()
ROOT = BACE1_ROOT
LO, HI = 0.75, 1.25


def scan(path):
    m = Chem.MolFromMolFile(path, removeHs=True)
    if m is None:
        return None
    c = m.GetConformer()
    worst_hi = (0.0, None, 0.0)
    worst_lo = (9.9, None, 0.0)
    bad = []
    for b in m.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        p1 = np.array(c.GetAtomPosition(a1.GetIdx()))
        p2 = np.array(c.GetAtomPosition(a2.GetIdx()))
        d = float(np.linalg.norm(p1 - p2))
        ref = PT.GetRcovalent(a1.GetAtomicNum()) + PT.GetRcovalent(a2.GetAtomicNum())
        r = d / ref
        lab = f'{a1.GetSymbol()}-{a2.GetSymbol()}'
        ring = min((len(x) for x in m.GetRingInfo().AtomRings()
                    if a1.GetIdx() in x and a2.GetIdx() in x), default=0)
        if r > worst_hi[0]:
            worst_hi = (r, lab, d, ring)
        if r < worst_lo[0]:
            worst_lo = (r, lab, d, ring)
        if r > HI or r < LO:
            bad.append((lab, round(d, 3), round(r, 3), ring))
    return {'n_bonds': m.GetNumBonds(), 'max_ratio': worst_hi, 'min_ratio': worst_lo, 'bad': bad}


rows, flagged = [], []
for arm, pat in (('adapted', f'{ROOT}/bace1_ready/lora/sdf_individual/*.sdf'),
                 ('unadapted', f'{ROOT}/bace1_ready/pretrained/sdf_individual/*.sdf')):
    files = sorted(glob.glob(pat))
    print(f'{arm}: {len(files)} structures', file=sys.stderr)
    for f in files:
        cid = os.path.basename(f).replace('generated_', '').replace('.sdf', '')
        r = scan(f)
        if r is None:
            flagged.append((arm, cid, 'UNREADABLE', '', '', ''))
            continue
        rows.append((arm, cid, r['max_ratio'][0], r['min_ratio'][0], len(r['bad'])))
        for lab, d, ratio, ring in r['bad']:
            flagged.append((arm, cid, lab, d, ratio, ring))

out = f'{ROOT}/bace1_chemistry_analysis/bond_geometry_outliers.csv'
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['arm', 'candidate_id', 'bond', 'length_A', 'ratio_to_covalent_sum', 'ring_size'])
    w.writerows(flagged)

for arm in ('adapted', 'unadapted'):
    sub = [r for r in rows if r[0] == arm]
    mx = sorted(sub, key=lambda r: -r[2])[:5]
    nbad = sum(1 for r in sub if r[4])
    print(f'\n{arm}: {len(sub)} structures, {nbad} with at least one out-of-range bond')
    print('  highest bond-length ratios:')
    for a, cid, hi, lo, nb in mx:
        print(f'    {cid:34s} max {hi:.3f} x covalent sum')
print(f'\nwrote {out} ({len(flagged)} flagged bonds)')
