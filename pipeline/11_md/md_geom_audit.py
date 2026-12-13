#!/usr/bin/env python3
"""Does the MD input geometry respect aromaticity?

For every MD system: (1) aromatic-ring planarity and H counts in the ligand that
was actually parameterised, (2) the GAFF atom types antechamber assigned.
A carbon in an aromatic ring must be type `ca` (sp2) and carry at most one H;
`c3` or two hydrogens means the ring was treated as saturated.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import glob, os, re, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ROOT = _os.path.join(BACE1_ROOT, "bace1_md/build")

def ring_planarity(mol, conf):
    out = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        P = np.array([list(conf.GetAtomPosition(i)) for i in ring])
        C = P - P.mean(0)
        n = np.linalg.svd(C)[2][2]           # normal of best-fit plane
        d = np.abs(C @ n)
        out.append((len(ring), d.max(), float(np.sqrt((d**2).mean()))))
    return out

print(f"{'system':12s} {'arom':>4} {'maxOOP(A)':>10} {'rmsOOP(A)':>10} {'aromC_2H':>9} "
      f"{'c3_in_arom':>11} {'ca':>4} {'biaryl_tors(deg)':>17}")
for d in sorted(glob.glob(f'{ROOT}/*')):
    sysname = os.path.basename(d)
    sdfs = glob.glob(f'{d}/{sysname}.sdf') or glob.glob(f'{d}/*.sdf')
    if not sdfs:
        continue
    mol = Chem.MolFromMolFile(sdfs[0], removeHs=False)
    if mol is None:
        print(f'{sysname:12s} UNREADABLE {sdfs[0]}')
        continue
    conf = mol.GetConformer()
    pl = ring_planarity(mol, conf)
    nar = len(pl)
    maxoop = max((p[1] for p in pl), default=0.0)
    rmsoop = max((p[2] for p in pl), default=0.0)
    bad_h = sum(1 for a in mol.GetAtoms()
                if a.GetIsAromatic() and a.GetSymbol() == 'C' and a.GetTotalNumHs(includeNeighbors=True) > 1)
    # GAFF atom types from antechamber
    ca = c3bad = 0
    ac = f'{d}/LIG.acpype/ANTECHAMBER_AC.AC'
    if os.path.exists(ac):
        types = {}
        for line in open(ac):
            if line.startswith('ATOM'):
                p = line.split()
                types[int(p[1])] = p[-1]
        ca = sum(1 for t in types.values() if t == 'ca')
        c3bad = sum(1 for t in types.values() if t == 'c3')
    # worst biaryl torsion between two directly bonded aromatic rings
    tors = []
    patt = Chem.MolFromSmarts('[a;R]!@[a;R]')
    from rdkit.Chem import rdMolTransforms as T
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.IsInRing() or not (a1.GetIsAromatic() and a2.GetIsAromatic()):
            continue
        n1 = [x.GetIdx() for x in a1.GetNeighbors() if x.GetIdx() != a2.GetIdx() and x.GetIsAromatic()]
        n2 = [x.GetIdx() for x in a2.GetNeighbors() if x.GetIdx() != a1.GetIdx() and x.GetIsAromatic()]
        if n1 and n2:
            t = T.GetDihedralDeg(conf, n1[0], a1.GetIdx(), a2.GetIdx(), n2[0])
            tors.append(abs(((abs(t) + 90) % 180) - 90))
    tstr = ','.join(f'{t:.0f}' for t in tors) if tors else '-'
    print(f'{sysname:12s} {nar:4d} {maxoop:10.4f} {rmsoop:10.4f} {bad_h:9d} {c3bad:11d} {ca:4d} {tstr:>17s}')
