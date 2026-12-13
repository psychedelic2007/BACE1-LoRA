#!/usr/bin/env python
"""Repair periodic boundaries, then measure one 50 ns replicate.

Why the PBC repair is not optional
----------------------------------
`gmx rms` is not PBC-aware. When a ligand diffuses across a periodic boundary
it is written at the far side of the box, and the RMSD jumps by about one box
vector - ~78 A for these systems. In run 1 of lanabecestat that produced an
apparent ligand RMSD of 80 A while the PBC-aware minimum distance to the dyad
sat at 2 A. Read uncritically it looks exactly like dissociation. So the
trajectory is made whole and un-jumped BEFORE any geometry is measured, and the
two observables are cross-checked against each other at the end: a ligand
within hydrogen-bonding distance of the dyad cannot have a large RMSD, and if
this script ever sees both it fails loudly instead of reporting it.

Observables written
-------------------
backbone RMSD         fold stability
ligand RMSD           pose drift, after fitting on the protein backbone
dyad min distance     Asp32/Asp228 carboxyl O to any ligand atom
per-residue RMSF      flexibility, flap included
dyad occupancy        fraction of frames within 3.0 / 3.5 / 4.0 A

Everything lands in <run dir>/analysis/ as .xvg plus one summary JSON, so the
queue can keep running and results accumulate instead of waiting for all 23
replicates to finish.

Usage:
  python analyse_trajectory.py --system lora_0117 --run 2
  python analyse_trajectory.py --system lanabecestat --run 1 --force
"""
import argparse
import json
import re
import shutil
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MD_ROOT = Path(__file__).resolve().parent
GMX = Path('/usr/local/gromacs/bin/gmx')

# tleap sequence numbers of the catalytic dyad in the built systems. Asp32 and
# Asp228 of the PDB numbering map here; the offsets (+2 and -6) come from the
# N-terminal numbering, the unmodelled 158-167 loop and the two caps.
DYAD_RESIDUES = (34, 222)
OCC_CUTOFFS = (3.0, 3.5, 4.0)

# A ligand hydrogen-bonded to the dyad cannot be far from its docked pose. If
# both are seen, the trajectory was not properly unwrapped.
RMSD_SANITY_A = 15.0


def run(cmd, cwd=None, stdin=None, label=''):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, input=stdin,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write((p.stdout or '')[-3000:] + '\n')
        sys.stderr.write((p.stderr or '')[-3000:] + '\n')
        raise SystemExit(f'{label or cmd[1]} failed (exit {p.returncode})')
    return (p.stdout or '') + (p.stderr or '')


def read_xvg(path, col=1, scale=10.0):
    """Read an xvg column, nm -> A by default."""
    xs, ys = [], []
    for line in Path(path).read_text().splitlines():
        if not line or line[0] in '#@':
            continue
        f = line.split()
        try:
            xs.append(float(f[0]))
            ys.append(float(f[col]) * scale)
        except (IndexError, ValueError):
            continue
    if not ys:
        raise SystemExit(f'{path} contained no data')
    return xs, ys


def blocks(xs, ys, width_ns):
    """Mean/sd/max per time block, for seeing drift rather than averaging it away."""
    out = []
    if not xs:
        return out
    lo = xs[0]
    while lo < xs[-1]:
        hi = lo + width_ns
        seg = [ys[i] for i in range(len(xs)) if lo <= xs[i] < hi]
        if seg:
            out.append({'from_ns': round(lo, 2), 'to_ns': round(hi, 2),
                        'n': len(seg), 'mean': round(sum(seg) / len(seg), 3),
                        'sd': round(st.pstdev(seg), 3) if len(seg) > 1 else 0.0,
                        'max': round(max(seg), 3)})
        lo = hi
    return out


def slope(xs, ys, since_ns):
    """Least-squares slope over the tail, to say whether a drift has settled."""
    pts = [(x, y) for x, y in zip(xs, ys) if x >= since_ns]
    if len(pts) < 10:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return None
    return round(sum((p[0] - mx) * (p[1] - my) for p in pts) / den, 4)


def describe(xs, ys, label, block_ns=10.0):
    n = len(ys)
    half = n // 2
    return {
        'label': label,
        'n_frames': n,
        'span_ns': round(xs[-1], 3),
        'mean': round(sum(ys) / n, 3),
        'sd': round(st.pstdev(ys), 3),
        'min': round(min(ys), 3),
        'max': round(max(ys), 3),
        'first_half_mean': round(sum(ys[:half]) / max(half, 1), 3),
        'second_half_mean': round(sum(ys[half:]) / max(n - half, 1), 3),
        'blocks': blocks(xs, ys, block_ns),
        'tail_slope_A_per_ns': slope(xs, ys, max(0.0, xs[-1] - 10.0)),
        'final_5ns_slope_A_per_ns': slope(xs, ys, max(0.0, xs[-1] - 5.0)),
    }


def make_index(rdir, tpr, out_ndx):
    """Index with the dyad carboxyl oxygens and the ligand.

    make_ndx group numbers shift with the system, so the new groups are located
    by NAME in the output rather than by an assumed index - getting that wrong
    silently selected the wrong atoms once already.
    """
    a, b = DYAD_RESIDUES
    script = f'r {a} {b} & a OD1 OD2 OD\nr MOL\nq\n'
    run([GMX, 'make_ndx', '-f', tpr, '-o', out_ndx], cwd=rdir,
        stdin=script, label='make_ndx')

    # Parse the written index file, not make_ndx's stdout: it prints a
    # "N name : M atoms" line only for groups that already existed, and says
    # merely "Merged two groups with AND" for ones it creates. In the file,
    # a group's number is simply its position, counting from zero.
    groups, order = {}, []
    name = None
    for line in Path(rdir / out_ndx if not Path(out_ndx).is_absolute()
                     else out_ndx).read_text().splitlines():
        m = re.match(r'^\s*\[\s*(.+?)\s*\]\s*$', line)
        if m:
            name = m.group(1)
            order.append(name)
            groups[name] = 0
        elif name is not None:
            groups[name] += len(line.split())

    def find(pred, what):
        hits = [n for n in order if pred(n)]
        if not hits:
            raise SystemExit(f'{what} was not created by make_ndx; '
                             f'groups present: {order[-6:]}')
        n = hits[-1]
        return order.index(n), n

    i_dyad, n_dyad = find(lambda n: n.startswith(f'r_{a}_{b}'),
                          f'dyad group for residues {a},{b}')
    i_lig, n_lig = find(lambda n: n == 'MOL', 'ligand group MOL')

    if groups[n_dyad] != 4:
        raise SystemExit(f'dyad oxygen group has {groups[n_dyad]} atoms, '
                         'expected 4 (two per aspartate); the residue '
                         'numbering for the dyad is wrong')
    if groups[n_lig] < 10:
        raise SystemExit(f'ligand group has only {groups[n_lig]} atoms')
    return i_dyad, i_lig, groups[n_dyad], groups[n_lig]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--dyad', default='hdd')
    ap.add_argument('--force', action='store_true',
                    help='re-analyse even if a summary already exists')
    ap.add_argument('--keep-fixed-traj', action='store_true',
                    help='keep the PBC-repaired xtc (about 60 MB per replicate)')
    args = ap.parse_args()

    rdir = MD_ROOT / 'systems' / args.system / f'run{args.run}'
    if not rdir.is_dir():
        raise SystemExit(f'no such replicate directory: {rdir}')
    xtc = rdir / 'prod.xtc'
    tpr = rdir / 'prod.tpr'
    for f in (xtc, tpr):
        if not f.exists():
            raise SystemExit(f'missing {f}')

    adir = rdir / 'analysis'
    summary_path = adir / 'summary.json'
    if summary_path.exists() and not args.force:
        print(f'{args.system} run{args.run}: already analysed '
              f'({summary_path}); use --force to redo')
        return
    adir.mkdir(exist_ok=True)

    print(f'=== {args.system} run{args.run} ===')

    # ---- reduce to non-water, repair PBC --------------------------------
    print('  [1/4] PBC repair')
    ndx0 = adir / 'base.ndx'
    run([GMX, 'make_ndx', '-f', tpr, '-o', ndx0], cwd=rdir,
        stdin='q\n', label='make_ndx base')

    # whole molecules, protein centred, compact representation
    mol_xtc = adir / 'mol.xtc'
    run([GMX, 'trjconv', '-s', tpr, '-f', xtc, '-n', ndx0, '-o', mol_xtc,
         '-pbc', 'mol', '-center', '-ur', 'compact'], cwd=rdir,
        stdin='Protein\nnon-Water\n', label='trjconv pbc mol')

    # then remove residual image jumps frame to frame
    fix_xtc = adir / 'fixed.xtc'
    run([GMX, 'trjconv', '-s', tpr, '-f', mol_xtc, '-n', ndx0, '-o', fix_xtc,
         '-pbc', 'nojump'], cwd=rdir,
        stdin='non-Water\n', label='trjconv nojump')
    mol_xtc.unlink(missing_ok=True)

    # matching reduced tpr, so group numbering lines up with the reduced xtc
    nw_tpr = adir / 'nonwater.tpr'
    run([GMX, 'convert-tpr', '-s', tpr, '-n', ndx0, '-o', nw_tpr], cwd=rdir,
        stdin='non-Water\n', label='convert-tpr')

    ndx = adir / 'analysis.ndx'
    g_dyad, g_lig, n_dyad_at, n_lig_at = make_index(rdir, nw_tpr, ndx)
    print(f'    dyad group {g_dyad} ({n_dyad_at} O), ligand group {g_lig} '
          f'({n_lig_at} atoms)')

    # ---- observables ----------------------------------------------------
    print('  [2/4] RMSD / RMSF / distance')
    bb = adir / 'rmsd_backbone.xvg'
    run([GMX, 'rms', '-s', nw_tpr, '-f', fix_xtc, '-n', ndx, '-o', bb,
         '-tu', 'ns'], cwd=rdir, stdin='Backbone\nBackbone\n', label='rms bb')

    lig = adir / 'rmsd_ligand.xvg'
    run([GMX, 'rms', '-s', nw_tpr, '-f', fix_xtc, '-n', ndx, '-o', lig,
         '-tu', 'ns'], cwd=rdir, stdin=f'Backbone\n{g_lig}\n', label='rms lig')

    mind = adir / 'mindist_dyad.xvg'
    run([GMX, 'mindist', '-s', nw_tpr, '-f', fix_xtc, '-n', ndx, '-od', mind,
         '-tu', 'ns'], cwd=rdir, stdin=f'{g_dyad}\n{g_lig}\n', label='mindist')

    rmsf = adir / 'rmsf_residue.xvg'
    run([GMX, 'rmsf', '-s', nw_tpr, '-f', fix_xtc, '-n', ndx, '-o', rmsf,
         '-res'], cwd=rdir, stdin='Backbone\n', label='rmsf')

    # ---- thermodynamics -------------------------------------------------
    print('  [3/4] thermodynamics')
    thermo = {}
    edr = rdir / 'prod.edr'
    if edr.exists():
        ener = adir / 'energy.xvg'
        out = run([GMX, 'energy', '-f', edr, '-o', ener], cwd=rdir,
                  stdin='Temperature\nPressure\nDensity\nPotential\n',
                  label='energy')
        for line in out.splitlines():
            m = re.match(r'^(Temperature|Pressure|Density|Potential)\s+'
                         r'(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s+'
                         r'(-?[\d.eE+]+)\s+(-?[\d.eE+]+)', line.strip())
            if m:
                thermo[m.group(1).lower()] = {
                    'average': float(m.group(2)), 'err_est': float(m.group(3)),
                    'rmsd': float(m.group(4)), 'drift': float(m.group(5))}

    # ---- summarise + cross-check ----------------------------------------
    print('  [4/4] summary')
    xb, yb = read_xvg(bb)
    xl, yl = read_xvg(lig)
    xm, ym = read_xvg(mind)

    occ = {f'<= {c} A': round(sum(1 for v in ym if v <= c) / len(ym) * 100, 2)
           for c in OCC_CUTOFFS}

    # the cross-check that caught the unwrapping bug
    bad = [(xm[i], ym[i], yl[i]) for i in range(min(len(ym), len(yl)))
           if ym[i] <= 4.0 and yl[i] > RMSD_SANITY_A]
    if bad:
        raise SystemExit(
            f'inconsistent observables in {len(bad)} frames: ligand within '
            f'4 A of the dyad while its RMSD exceeds {RMSD_SANITY_A} A '
            f'(first at {bad[0][0]:.2f} ns: dist {bad[0][1]:.2f} A, '
            f'RMSD {bad[0][2]:.2f} A). The PBC repair did not work.')

    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'system': args.system,
        'replicate': int(args.run),
        'dyad_model': args.dyad.upper(),
        'dyad_residues_tleap': list(DYAD_RESIDUES),
        'pbc_repair': 'trjconv -pbc mol -center -ur compact, then -pbc nojump',
        'backbone_rmsd_A': describe(xb, yb, 'backbone RMSD'),
        'ligand_rmsd_A': describe(xl, yl, 'ligand RMSD (protein-fit)'),
        'dyad_min_distance_A': describe(xm, ym, 'dyad O to ligand min distance'),
        'dyad_occupancy_percent': occ,
        'thermodynamics': thermo,
        'consistency_check': {
            'rule': ('no frame may have the ligand within 4 A of the dyad while '
                     f'its RMSD exceeds {RMSD_SANITY_A} A'),
            'violations': 0, 'passed': True},
        'seed': (rdir / 'gen_seed.txt').read_text().strip()
                if (rdir / 'gen_seed.txt').exists() else 'continued from npt3.cpt',
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    if not args.keep_fixed_traj:
        fix_xtc.unlink(missing_ok=True)

    d = summary
    print(f"    backbone RMSD  {d['backbone_rmsd_A']['mean']:.2f} +/- "
          f"{d['backbone_rmsd_A']['sd']:.2f} A")
    print(f"    ligand RMSD    {d['ligand_rmsd_A']['mean']:.2f} +/- "
          f"{d['ligand_rmsd_A']['sd']:.2f} A   "
          f"tail slope {d['ligand_rmsd_A']['tail_slope_A_per_ns']} A/ns")
    print(f"    dyad distance  {d['dyad_min_distance_A']['mean']:.2f} +/- "
          f"{d['dyad_min_distance_A']['sd']:.2f} A")
    print(f"    dyad occupancy {occ}")
    print(f'    wrote {summary_path}')


if __name__ == '__main__':
    main()
