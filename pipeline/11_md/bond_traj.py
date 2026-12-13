#!/usr/bin/env python3
"""Track specific ligand bond lengths across the MD, to see whether a distorted
starting geometry was corrected by the force field or persisted."""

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
ROOT=_os.path.join(BACE1_ROOT, "bace1_md")
sysname, run, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
pairs=[tuple(map(int,p.split('-'))) for p in sys.argv[4].split(',')]
u=mda.Universe(f'{ROOT}/systems/{sysname}/{run}/prod_100ns.tpr',
               f'{ROOT}/systems/{sysname}/{run}/prod_full.xtc')
lig=u.select_atoms('resname MOL or resname LIG')
u.trajectory.add_transformations(mdatrans.unwrap(lig))
out={f'{i}-{j}':[] for i,j in pairs}
for ts in u.trajectory[::stride]:
    P=lig.positions
    for i,j in pairs:
        out[f'{i}-{j}'].append(float(np.linalg.norm(P[i]-P[j])))
res={'system':sysname,'run':run,'frames':len(next(iter(out.values())))}
for k,v in out.items():
    a=np.array(v)
    res[k]={'first':round(a[0],3),'mean':round(float(a.mean()),3),
            'min':round(float(a.min()),3),'max':round(float(a.max()),3)}
print(json.dumps(res))
