#!/usr/bin/env python3
"""Aromatic-ring planarity and biaryl torsion of the ligand across the MD.

If the docked 3D structure had sp3-ified aromatic rings, those rings would be
puckered in every frame. Reports, per frame, the largest distance of any
aromatic-ring atom from that ring's best-fit plane, plus each biaryl torsion.
Ring indices come from lig_topology.json (built with RDKit from the same SDF
that was parameterised), because this interpreter has MDAnalysis but no RDKit.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json, sys
import numpy as np
import MDAnalysis as mda
from MDAnalysis import transformations as mdatrans

ROOT = _os.path.join(BACE1_ROOT, "bace1_md")
sysname, run, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
top = json.load(open('/tmp/claude-1000/s/446207886488/scratchpad/lig_topology.json'))[sysname]

u = mda.Universe(f'{ROOT}/systems/{sysname}/{run}/prod_100ns.tpr',
                 f'{ROOT}/systems/{sysname}/{run}/prod_full.xtc')
lig = u.select_atoms('resname MOL or resname LIG')
assert len(lig) == top['natoms'], f'{sysname}: {len(lig)} vs {top["natoms"]} atoms'
# masses are repartitioned (HMR), so verify the order by element, not mass
for i, (a, e) in enumerate(zip(lig.atoms, top['elements'])):
    assert a.element.upper() == e.upper(), (
        f'{sysname}: atom {i} is {a.element} in the topology but {e} in the SDF')

# the force-field types the simulation actually used for the aromatic atoms
arom_idx = sorted({i for r in top['aromatic_rings'] for i in r})
arom_types = sorted({str(lig.atoms[i].type) for i in arom_idx})
SP3 = {'c3', 'n3', 'o3', 's3', 'cx', 'cy'}
n_sp3_in_arom = sum(1 for i in arom_idx if str(lig.atoms[i].type) in SP3)


# the ligand can sit across a periodic boundary; make it whole before any
# geometry is measured, otherwise a split ring looks wildly non-planar
u.trajectory.add_transformations(mdatrans.unwrap(lig))


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


rings = [np.array(r) for r in top['aromatic_rings']]
bi = top['biaryl']
oop, tors, n = [], [[] for _ in bi], 0
for ts in u.trajectory[::stride]:
    P = lig.positions
    worst = 0.0
    for r in rings:
        C = P[r] - P[r].mean(0)
        nrm = np.linalg.svd(C)[2][2]
        worst = max(worst, float(np.abs(C @ nrm).max()))
    oop.append(worst)
    for k, (i, j, l, m) in enumerate(bi):
        t = dihedral(P[i], P[j], P[l], P[m])
        tors[k].append(abs(((abs(t) + 90) % 180) - 90))
    n += 1

print(json.dumps({
    'system': sysname, 'run': run, 'frames': n, 'stride': stride,
    'n_aromatic_rings': len(rings), 'n_biaryl': len(bi),
    'aromatic_atom_ff_types': arom_types, 'sp3_types_in_aromatic_rings': n_sp3_in_arom,
    'oop_mean': float(np.mean(oop)), 'oop_p99': float(np.percentile(oop, 99)),
    'oop_max': float(np.max(oop)),
    'biaryl_median': [float(np.median(t)) for t in tors],
    'biaryl_iqr': [[float(np.percentile(t, 25)), float(np.percentile(t, 75))] for t in tors],
}))
