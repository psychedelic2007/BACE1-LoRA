#!/usr/bin/env python
"""Graft the unmodelled 158-167 loop into the 2OHM receptor from 2G94 chain A.

2OHM (the structure every ligand in this study was docked into) does not model
residues 158-167: a ten-residue surface loop 20.7 A from the Asp32/Asp228 dyad.
That is harmless for rigid docking but not for MD, where an unmodelled gap
leaves two artificial chain termini and a solvent-filled hole for the whole
trajectory.

Sabbah & Zhong (J Mol Graph Model 2016; 68:206-215) hit the same loop in 2FDP
and repaired it by structural alignment to 2G94, which models BACE1 1-385
continuously in chain A. This script follows that precedent.

Method: superpose 2G94 chain A onto the 2OHM receptor using CA atoms of the
residues FLANKING the gap only (local superposition beats global here - we care
about junction geometry, not overall RMSD), then splice the donor's 158-167
backbone+sidechains in and verify both junctions close to a real peptide bond.

Outputs a single PDB plus a JSON provenance record. Nothing downstream should
read the raw download directly.

Usage:
  python -I graft_loop.py --target bace1_receptor/2ohm_protein.pdb \
      --donor bace1_md/raw_2g94/2g94.pdb --out bace1_md/prep/2ohm_loopfixed.pdb
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import prody

prody.confProDy(verbosity='none')

GAP_START, GAP_END = 158, 167          # inclusive, the residues to graft
FLANK = 12                             # residues either side used for alignment
CA_CA_IDEAL = 3.8                      # A, consecutive CA in a peptide
CA_CA_TOL = 0.6                        # A, acceptable deviation at a junction

THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V',
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seq_of(atoms, lo, hi):
    """One-letter sequence over a residue-number range, with numbers."""
    out = []
    for r in range(lo, hi + 1):
        sel = atoms.select(f'name CA and resnum {r}')
        out.append((r, THREE_TO_ONE.get(sel.getResnames()[0], 'X') if sel else '-'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, help='receptor with the gap')
    ap.add_argument('--donor', required=True, help='structure that models the loop')
    ap.add_argument('--donor-chain', default='A')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target = prody.parsePDB(args.target)
    donor_all = prody.parsePDB(args.donor)
    donor = donor_all.select(f'protein and chain {args.donor_chain}').copy()

    # --- confirm the donor really models the gap -------------------------
    donor_res = set(donor.select('name CA').getResnums())
    missing = [r for r in range(GAP_START, GAP_END + 1) if r not in donor_res]
    if missing:
        raise SystemExit(f'donor does not model {missing}')

    # --- confirm the flanks are the SAME sequence in both structures -----
    # A graft between non-identical sequences would silently mutate the protein.
    lo_a, hi_a = GAP_START - FLANK, GAP_START - 1
    lo_b, hi_b = GAP_END + 1, GAP_END + FLANK
    mismatches = []
    for lo, hi in ((lo_a, hi_a), (lo_b, hi_b)):
        for (r, t), (_, d) in zip(seq_of(target, lo, hi), seq_of(donor, lo, hi)):
            if t != d and '-' not in (t, d):
                mismatches.append((r, t, d))
    if mismatches:
        raise SystemExit(f'flank sequence mismatch target/donor: {mismatches}')

    # --- local superposition on the flanking CA atoms --------------------
    flank_sel = (f'name CA and (resnum {lo_a} to {hi_a} or '
                 f'resnum {lo_b} to {hi_b})')
    t_ca = target.select(flank_sel)
    d_ca = donor.select(flank_sel)
    common = sorted(set(t_ca.getResnums()) & set(d_ca.getResnums()))
    t_xyz = np.vstack([target.select(f'name CA and resnum {r}').getCoords()[0]
                       for r in common])
    d_xyz = np.vstack([donor.select(f'name CA and resnum {r}').getCoords()[0]
                       for r in common])

    transform = prody.calcTransformation(d_xyz, t_xyz)
    donor_moved = transform.apply(donor.copy())
    moved_xyz = np.vstack([
        donor_moved.select(f'name CA and resnum {r}').getCoords()[0]
        for r in common])
    flank_rmsd = float(np.sqrt(((moved_xyz - t_xyz) ** 2).sum(axis=1).mean()))

    # --- splice ----------------------------------------------------------
    loop = donor_moved.select(f'resnum {GAP_START} to {GAP_END}').copy()
    loop.setChids([target.select('name CA').getChids()[0]] * loop.numAtoms())
    merged = target + loop

    # ProDy concatenates; reorder so residues ascend and the PDB is sane.
    order = np.argsort(merged.getResnums(), kind='stable')
    merged = merged[order]
    merged.setOccupancies(np.ones(merged.numAtoms()))  # drop partial occupancies
    merged.setBetas(np.zeros(merged.numAtoms()))

    prody.writePDB(str(out_path), merged)

    # --- verify both junctions closed ------------------------------------
    check = prody.parsePDB(str(out_path))
    ca = check.select('name CA')
    rn = ca.getResnums()
    xyz = ca.getCoords()
    junctions = {}
    ok = True
    for a, b in ((GAP_START - 1, GAP_START), (GAP_END, GAP_END + 1)):
        ia = int(np.where(rn == a)[0][0])
        ib = int(np.where(rn == b)[0][0])
        dist = float(np.linalg.norm(xyz[ia] - xyz[ib]))
        good = abs(dist - CA_CA_IDEAL) <= CA_CA_TOL
        ok &= good
        junctions[f'{a}-{b}'] = {'ca_ca_A': round(dist, 3), 'closed': good}

    gaps = [(int(rn[i]), int(rn[i + 1]))
            for i in np.where(np.diff(rn) != 1)[0]]

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(__file__),
        'target': {'path': args.target, 'sha256': file_hash(args.target)},
        'donor': {'path': args.donor, 'sha256': file_hash(args.donor),
                  'chain': args.donor_chain},
        'precedent': ('Sabbah & Zhong, J Mol Graph Model 2016;68:206-215 '
                      'repaired the same 158-167 loop by structural alignment '
                      'to 2G94.'),
        'grafted_residues': [GAP_START, GAP_END],
        'alignment': {'mode': 'local, flanking CA only',
                      'flank_residues_each_side': FLANK,
                      'n_ca_used': len(common),
                      'flank_rmsd_A': round(flank_rmsd, 3)},
        'junctions': junctions,
        'all_junctions_closed': bool(ok),
        'remaining_resnum_gaps': gaps,
        'atoms_out': int(check.numAtoms()),
        'residues_out': int(len(rn)),
        'note': ('Grafted loop is 20.7 A from the Asp32/Asp228 dyad and is not '
                 'part of any measured observable. It is modelled so that MD '
                 'does not run with two artificial chain termini and a hole.'),
    }
    rp = out_path.with_suffix('.graft.json')
    rp.write_text(json.dumps(report, indent=2))

    print(f'flank CA RMSD      : {flank_rmsd:.3f} A  (n={len(common)})')
    for k, v in junctions.items():
        print(f'junction {k:>9} : {v["ca_ca_A"]:.2f} A  '
              f'{"OK" if v["closed"] else "FAILED"}')
    print(f'remaining gaps     : {gaps if gaps else "none"}')
    print(f'residues / atoms   : {len(rn)} / {check.numAtoms()}')
    print(f'wrote {out_path} and {rp}')
    if not ok:
        raise SystemExit('junction check FAILED - do not use this structure')


if __name__ == '__main__':
    main()
