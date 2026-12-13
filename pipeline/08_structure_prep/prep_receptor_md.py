#!/usr/bin/env python
"""Prepare the 2OHM receptor for MD: protonation states, disulfides, caps.

Every assignment made here is explicit and recorded, because for this study the
protonation of Asp32/Asp228 IS the measurement, not a setup detail.

Decisions implemented
---------------------
Dyad      : selected by --dyad.
              hdd = ASH32 (protonated) + ASP228 (deprotonated)   [primary]
              2d  = ASP32 + ASP228, both deprotonated            [control]
            PROPKA on this receptor gives Asp32 7.26 / Asp228 4.52, which at
            pH 4.5 implies HDD; Sabbah & Zhong (JMGM 2016;68:206-215) and
            Ellis & Shen's constant-pH work agree. But those pKa values are
            for the APO receptor, and a bound amidinium cation lowers Asp32's
            pKa (Ellis & Shen: 4.1 apo -> 2.5/3.7 with ligands), which would
            favour 2D. The two variants are run head to head on lanabecestat
            to settle it empirically rather than by citation.

Histidine : all seven -> HIP (doubly protonated, +1). PROPKA predicts pKa
            5.24-6.64, every one above pH 4.5. Leaving them neutral, as the
            HIE/HID defaults would, silently removes +7 from the system.

Carboxyl  : Asp/Glu other than the dyad are left deprotonated. PROPKA puts a
            dozen Glu in the 4.5-5.0 range, but that is inside its own error
            band and protonating them all would introduce more error than it
            removes. Glu339 (7.48) is the one unambiguous outlier and is
            flagged in the report as a documented exception NOT taken, so the
            choice is visible rather than silent.

Cysteine  : the three disulfide pairs are renamed CYX so tleap bonds them.

Chain gap : residues 158-167 are unmodelled in 2OHM and cannot be grafted from
            2G94 - 2OHM spans CA157->CA168 in 7.46 A while the 2G94 donor loop
            spans 12.68 A, so no rigid placement closes both junctions. The
            break is capped instead: NME after 157, ACE before 168. This is
            safe here because Cys155-Cys359 covalently ties the two segments
            together, residue 168 opens a structured beta-strand, the region is
            disordered in the crystal (B ~ 70 A2), and it sits 20.7 A from the
            dyad, outside every observable.

Cap atoms are placed approximately from local peptide geometry; tleap rebuilds
the missing cap atoms and minimisation settles them.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import prody

prody.confProDy(verbosity='none')

GAP_LAST, GAP_NEXT = 157, 168
HIS_RESNUMS = [45, 49, 89, 145, 181, 360, 362]
SS_PAIRS = [(155, 359), (217, 382), (269, 319)]
PEPTIDE_CN = 1.335


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit(v):
    return v / np.linalg.norm(v)


def pdb_line(serial, name, resname, chain, resnum, xyz, element):
    return (f'ATOM  {serial:>5} {name:<4}{resname:>4} {chain}{resnum:>4}    '
            f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00'
            f'          {element:>2}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--dyad', choices=['hdd', '2d'], required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    st = prody.parsePDB(args.inp)
    st = st.select('protein').copy()
    st.setOccupancies(np.ones(st.numAtoms()))
    st.setBetas(np.zeros(st.numAtoms()))

    assignments = {}

    # --- histidines -> HIP ----------------------------------------------
    resnames = st.getResnames()
    resnums = st.getResnums()
    for r in HIS_RESNUMS:
        m = resnums == r
        if not m.any():
            raise SystemExit(f'HIS {r} not found')
        resnames[m] = 'HIP'
        assignments[f'HIS{r}'] = 'HIP (doubly protonated, +1)'

    # --- disulfides -> CYX ----------------------------------------------
    for a, b in SS_PAIRS:
        for r in (a, b):
            m = resnums == r
            if not m.any():
                raise SystemExit(f'CYS {r} not found')
            resnames[m] = 'CYX'
        assignments[f'CYS{a}-CYS{b}'] = 'CYX disulfide'

    # --- dyad ------------------------------------------------------------
    if args.dyad == 'hdd':
        resnames[resnums == 32] = 'ASH'
        assignments['ASP32'] = 'ASH (protonated, neutral)'
        assignments['ASP228'] = 'ASP (deprotonated, -1)'
    else:
        assignments['ASP32'] = 'ASP (deprotonated, -1)'
        assignments['ASP228'] = 'ASP (deprotonated, -1)'
    st.setResnames(resnames)

    # --- split at the gap and build caps ---------------------------------
    chain = st.getChids()[0]
    seg1 = st.select(f'resnum < {GAP_NEXT}').copy()
    seg2 = st.select(f'resnum > {GAP_LAST}').copy()

    def atom_xyz(seg, resnum, name):
        s = seg.select(f'resnum {resnum} and name {name}')
        if s is None:
            raise SystemExit(f'missing atom {name} in residue {resnum}')
        return s.getCoords()[0]

    # NME after 157: its N sits where residue 158's backbone N would be,
    # opposite the bisector of the CA and O substituents on the sp2 carbonyl C.
    c157 = atom_xyz(seg1, GAP_LAST, 'C')
    o157 = atom_xyz(seg1, GAP_LAST, 'O')
    ca157 = atom_xyz(seg1, GAP_LAST, 'CA')
    n_nme = c157 + PEPTIDE_CN * unit(-(unit(ca157 - c157) + unit(o157 - c157)))

    # ACE before 168: its carbonyl C sits where residue 167's C would be,
    # placed anti to the CA of residue 168 across the amide N.
    n168 = atom_xyz(seg2, GAP_NEXT, 'N')
    ca168 = atom_xyz(seg2, GAP_NEXT, 'CA')
    c_ace = n168 - PEPTIDE_CN * unit(ca168 - n168)
    o_ace = c_ace + 1.23 * unit(np.cross(unit(ca168 - n168),
                                         np.array([0.0, 0.0, 1.0])))

    # --- write -----------------------------------------------------------
    tmp1 = out.with_suffix('.seg1.pdb')
    tmp2 = out.with_suffix('.seg2.pdb')
    prody.writePDB(str(tmp1), seg1)
    prody.writePDB(str(tmp2), seg2)

    lines = []
    serial = 1
    for line in tmp1.read_text().splitlines():
        if line.startswith(('ATOM', 'HETATM')):
            lines.append(line[:6] + f'{serial:>5}' + line[11:] + '\n')
            serial += 1
    lines.append(pdb_line(serial, 'N', 'NME', chain, GAP_LAST + 1,
                          n_nme, 'N'))
    serial += 1
    lines.append('TER\n')
    lines.append(pdb_line(serial, 'C', 'ACE', chain, GAP_NEXT - 1,
                          c_ace, 'C'))
    serial += 1
    lines.append(pdb_line(serial, 'O', 'ACE', chain, GAP_NEXT - 1,
                          o_ace, 'O'))
    serial += 1
    for line in tmp2.read_text().splitlines():
        if line.startswith(('ATOM', 'HETATM')):
            lines.append(line[:6] + f'{serial:>5}' + line[11:] + '\n')
            serial += 1
    lines.append('TER\nEND\n')
    out.write_text(''.join(lines))
    tmp1.unlink()
    tmp2.unlink()

    assignments['chain_break'] = (f'NME cap after {GAP_LAST}, '
                                  f'ACE cap before {GAP_NEXT}')

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(__file__),
        'source': {'path': args.inp, 'sha256': file_hash(args.inp)},
        'dyad_model': args.dyad.upper(),
        'assignments': assignments,
        'propka_pH': 4.5,
        'propka_dyad': {'ASP32': 7.26, 'ASP228': 4.52,
                        'note': 'apo receptor; a bound amidinium lowers Asp32'},
        'documented_exception_not_taken': {
            'GLU339': ('PROPKA pKa 7.48 implies protonation at pH 4.5 but it '
                       'is left deprotonated with all other non-dyad '
                       'carboxylates, for consistency across the seven '
                       'systems. Recorded so the choice is visible.')},
        'segments': {'seg1': [int(seg1.getResnums().min()), GAP_LAST],
                     'seg2': [GAP_NEXT, int(seg2.getResnums().max())]},
        'atoms_out': serial - 1,
    }
    rp = out.with_suffix('.prep.json')
    rp.write_text(json.dumps(report, indent=2))

    print(f'dyad model   : {args.dyad.upper()}')
    for k, v in assignments.items():
        print(f'  {k:<16} {v}')
    print(f'atoms written: {serial - 1}')
    print(f'wrote {out} and {rp}')


if __name__ == '__main__':
    main()
