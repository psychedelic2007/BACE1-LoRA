#!/usr/bin/env python
"""Build a solvated, parameterised GROMACS MD system for one BACE1 ligand.

Run this with the `acpype` conda environment active (it needs tleap, acpype and
parmed). Pose extraction needs rdkit + meeko, which live in the base env, so
that one step is shelled out to the base interpreter explicitly.

Pipeline, one ligand per invocation
----------------------------------
1. PDBQT -> SDF via extract_pose.py. A PDBQT carries no bond orders, so the
   molecule is rebuilt from the SMILES Meeko embedded in the remarks and
   verified against the SMILES the docking manifest recorded. Every ligand here
   is an amidinium cation; read naively it would be parameterised as a neutral
   amidine and the dyad interaction under measurement would be wrong.
2. acpype -> GAFF2 atom types, AM1-BCC charges.
3. Integerise the ligand net charge. AM1-BCC mol2 charges sum to the formal
   charge only to ~3 decimals; PME needs an exact integer or the neutralising
   ion count is wrong and the system carries a net charge for the whole run.
4. tleap pass 1: solvate, then read back the actual water count and system
   charge. Water count varies with ligand size, so the salt is computed from
   the real number rather than copied from another system.
5. tleap pass 2: neutralise, add 0.15 M NaCl, write prmtop/inpcrd.
6. parmed -> GROMACS .top/.gro, plus a hydrogen-mass-repartitioned copy for
   4 fs integration, plus position-restraint includes.

Every stage verifies its own output and raises rather than returning something
plausible-looking. The three errors that surfaced building the first system -
a fractional ligand charge, wrong tleap residue indices for the disulfides, and
PDBQT bond orders - were all silent at runtime.

Usage:
  python build_md_system.py --name lora_0117 \
      --pdbqt ../bace1_docking/lora/poses/BACE1_LORA_0117__s2.pdbqt \
      --smiles "CC1(C)Oc2ccc(...)..." --dyad hdd
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MD_ROOT = Path(__file__).resolve().parent
PROJ_ROOT = MD_ROOT.parent
EXTRACT = PROJ_ROOT / 'extract_pose.py'
# The interpreter that holds a working rdkit + meeko pair. This is the same env
# the docking ran under, so the SMILES round-trip is checked by the same rdkit
# build that wrote the PDBQT remarks. The anaconda base env is NOT usable here:
# its rdkit is compiled against numpy 1.x while the env resolves numpy 2.x, and
# it has no meeko at all.
POSE_PY = Path.home() / 'anaconda3' / 'envs' / 'bace1-m2' / 'bin' / 'python'

# tleap *sequence* numbers (not PDB numbers) for the three disulfides. These
# differ from the PDB numbering by a residue-dependent offset; they were found
# with `desc prot.N` and are identical for every system because the receptor
# file is identical.
SS_BONDS = [(155, 351), (209, 374), (261, 311)]

TIP3P_PAD = 10.0        # A, truncated-octahedron padding
SALT_M = 0.15           # mol/L
WATER_MOLARITY = 55.5   # mol/L, for converting a water count to a salt count
HMR_H_MASS = 3.024      # amu


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd, cwd=None, label=''):
    """Run a command, echo it, and fail loudly with its output."""
    print(f'  $ {" ".join(str(c) for c in cmd)}')
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True,
                       text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + '\n' + p.stderr[-4000:] + '\n')
        raise SystemExit(f'{label or cmd[0]} failed (exit {p.returncode})')
    return p.stdout


# --------------------------------------------------------------------------
# step 1: pose -> SDF
# --------------------------------------------------------------------------
def extract_pose(pdbqt, smiles, out_sdf):
    if not POSE_PY.exists():
        raise SystemExit(f'pose interpreter not found at {POSE_PY}; '
                         'it supplies rdkit and meeko for pose extraction')
    cmd = [POSE_PY, '-I', EXTRACT, '--pdbqt', pdbqt, '--pose', '1',
           '--out', out_sdf]
    if smiles:
        cmd += ['--expect-smiles', smiles]
    out = run(cmd, label='extract_pose.py')
    print('    ' + out.strip().replace('\n', '\n    '))
    rec = json.loads(Path(out_sdf).with_suffix('.json').read_text())
    if smiles and rec.get('smiles_match') is not True:
        raise SystemExit('pose SMILES does not match the docking manifest')
    return rec


# --------------------------------------------------------------------------
# step 2: acpype
# --------------------------------------------------------------------------
def parameterise(sdf, charge, workdir):
    workdir.mkdir(parents=True, exist_ok=True)
    local = workdir / Path(sdf).name
    if Path(sdf).resolve() != local.resolve():
        shutil.copy(sdf, local)
    run(['acpype', '-i', local.name, '-b', 'LIG', '-c', 'bcc', '-a', 'gaff2',
         '-n', str(charge)], cwd=workdir, label='acpype')
    acdir = workdir / 'LIG.acpype'
    mol2 = acdir / 'LIG_bcc_gaff2.mol2'
    frcmod = acdir / 'LIG_AC.frcmod'
    for f in (mol2, frcmod):
        if not f.exists():
            raise SystemExit(f'acpype did not produce {f}')
    return mol2, frcmod


# --------------------------------------------------------------------------
# step 3: integerise the ligand charge
# --------------------------------------------------------------------------
def fix_charges(mol2_in, mol2_out, target):
    """Force the mol2 partial charges to sum to exactly `target`.

    The residual is spread evenly over all atoms, then the rounding leftover is
    absorbed by the largest-magnitude charge so the written 6-decimal file sums
    exactly. Per-atom perturbation is ~1e-4 e, far below AM1-BCC's own error.
    """
    lines = Path(mol2_in).read_text().splitlines(keepends=True)
    try:
        start = next(i for i, l in enumerate(lines)
                     if l.startswith('@<TRIPOS>ATOM')) + 1
        end = next(i for i in range(start, len(lines))
                   if lines[i].startswith('@<TRIPOS>'))
    except StopIteration:
        raise SystemExit('could not locate the ATOM block in the mol2')

    idx = list(range(start, end))
    q = [float(lines[i].split()[8]) for i in idx]
    n = len(q)
    total = sum(q)
    shift = (target - total) / n
    q = [v + shift for v in q]

    # absorb the 6-decimal rounding leftover in the largest |q|
    q = [round(v, 6) for v in q]
    big = max(range(n), key=lambda i: abs(q[i]))
    q[big] = round(q[big] + (target - sum(q)), 6)

    new_sum = sum(q)
    if abs(new_sum - target) > 1e-6:
        raise SystemExit(f'charge integerisation failed: sum {new_sum} != {target}')

    for k, i in enumerate(idx):
        f = lines[i].split()
        f[8] = f'{q[k]:.6f}'
        lines[i] = ('{:>7} {:<8} {:>9} {:>9} {:>9} {:<8} {:>4} {:<8} {:>9}\n'
                    .format(*f[:9]))
    Path(mol2_out).write_text(''.join(lines))

    rec = {'source': str(mol2_in), 'target_charge': target,
           'original_sum': total, 'residual_corrected': target - total,
           'per_atom_shift': shift, 'leftover_absorbed_by_atom_index': big,
           'n_atoms': n, 'new_sum': new_sum,
           'max_abs_per_atom_delta': max(abs(shift), abs(q[big] - (q[big]))),
           'rationale': ('AM1-BCC mol2 charges sum to the formal charge only to '
                         '~1e-3 through rounding; PME needs an exact integer or '
                         'neutralisation is wrong. Residual spread evenly, '
                         'rounding leftover absorbed by the largest charge.')}
    Path(str(mol2_out).replace('.mol2', '_chargefix.json')).write_text(
        json.dumps(rec, indent=2))
    print(f'    charge: {total:+.6f} -> {new_sum:+.6f} (target {target:+d}), '
          f'per-atom shift {shift:+.2e} e')
    return rec


# --------------------------------------------------------------------------
# steps 4-5: tleap
# --------------------------------------------------------------------------
def leap_header(frcmod, mol2, receptor):
    return [
        'source leaprc.protein.ff14SB',
        'source leaprc.gaff2',
        'source leaprc.water.tip3p',
        f'loadamberparams {frcmod}',
        f'LIG = loadmol2 {mol2}',
        f'prot = loadpdb {receptor}',
    ] + [f'bond prot.{a}.SG prot.{b}.SG' for a, b in SS_BONDS] + [
        'complex = combine {prot LIG}',
    ]


def check_leap_log(log_text, stage):
    bad = [l for l in log_text.splitlines()
           if re.search(r'\bFATAL\b|\bERROR\b|Could not open|failed', l, re.I)]
    # tleap warns about unknown elements in caps; that is expected and benign
    bad = [l for l in bad if 'Argument #1 of type String' not in l]
    if bad:
        raise SystemExit(f'tleap {stage} reported problems:\n  ' +
                         '\n  '.join(bad[:10]))


def solvate_probe(workdir, frcmod, mol2, receptor):
    """Pass 1: solvate only, to learn the real water count and net charge."""
    script = workdir / 'probe.leap'
    script.write_text('\n'.join(leap_header(frcmod, mol2, receptor) + [
        f'solvateOct complex TIP3PBOX {TIP3P_PAD}',
        'charge complex',
        'savepdb complex probe.pdb',
        'quit', '']))
    out = run(['tleap', '-f', script.name], cwd=workdir, label='tleap probe')
    check_leap_log(out, 'probe')

    m = re.search(r'unperturbed charge:\s*(-?[\d.]+)', out)
    if not m:
        raise SystemExit('tleap probe did not report a system charge')
    charge = float(m.group(1))
    if abs(charge - round(charge)) > 1e-3:
        raise SystemExit(f'non-integer system charge {charge} before ions; '
                         'the ligand charge fix did not take')
    charge = int(round(charge))

    pdb = (workdir / 'probe.pdb').read_text()
    n_wat = len(re.findall(r'^ATOM.{9}O\s+WAT', pdb, re.M))
    if n_wat == 0:
        n_wat = sum(1 for l in pdb.splitlines()
                    if l.startswith('ATOM') and l[17:20].strip() in ('WAT', 'HOH')
                    and l[12:16].strip() == 'O')
    if n_wat < 1000:
        raise SystemExit(f'implausible water count {n_wat} from the probe build')
    print(f'    probe: net charge {charge:+d}, {n_wat} waters')
    return charge, n_wat


def build_final(workdir, frcmod, mol2, receptor, charge, n_wat, tag):
    n_pairs = int(round(SALT_M * n_wat / WATER_MOLARITY))
    # neutralise with the counter-ion the sign actually calls for
    neutral = []
    if charge > 0:
        neutral.append(f'addIonsRand complex Cl- {charge}')
    elif charge < 0:
        neutral.append(f'addIonsRand complex Na+ {-charge}')

    script = workdir / f'solv_{tag}.leap'
    script.write_text('\n'.join(leap_header(frcmod, mol2, receptor) + [
        f'solvateOct complex TIP3PBOX {TIP3P_PAD}',
    ] + neutral + [
        f'addIonsRand complex Na+ {n_pairs} Cl- {n_pairs}',
        'charge complex',
        f'saveamberparm complex sys_{tag}.prmtop sys_{tag}.inpcrd',
        f'savepdb complex sys_{tag}.pdb',
        'quit', '']))
    out = run(['tleap', '-f', script.name], cwd=workdir, label='tleap build')
    check_leap_log(out, 'build')

    charges = re.findall(r'unperturbed charge:\s*(-?[\d.]+)', out)
    final_q = float(charges[-1])
    if abs(final_q) > 1e-4:
        raise SystemExit(f'final system charge is {final_q}, not neutral')
    print(f'    final: {n_pairs} NaCl pairs + {abs(charge)} counter-ion(s), '
          f'net charge {final_q:+.6f}')
    return n_pairs, final_q


# --------------------------------------------------------------------------
# step 6: GROMACS topology, HMR, restraints
# --------------------------------------------------------------------------
def to_gromacs(workdir, tag):
    import parmed as pmd

    prm = workdir / f'sys_{tag}.prmtop'
    crd = workdir / f'sys_{tag}.inpcrd'
    st = pmd.load_file(str(prm), str(crd))

    st.save(str(workdir / f'sys_{tag}.top'), format='gromacs', overwrite=True)
    st.save(str(workdir / f'sys_{tag}.gro'), overwrite=True)

    # hydrogen mass repartitioning for a 4 fs timestep; water is left alone
    from parmed.tools import HMassRepartition
    hmr = pmd.load_file(str(prm), str(crd))
    HMassRepartition(hmr, HMR_H_MASS).execute()
    hmr.save(str(workdir / f'sys_{tag}_hmr.top'), format='gromacs',
             overwrite=True)
    hmr.save(str(workdir / f'sys_{tag}_hmr.gro'), overwrite=True)

    m0 = sum(a.mass for a in st.atoms)
    m1 = sum(a.mass for a in hmr.atoms)
    if abs(m0 - m1) > 1e-3:
        raise SystemExit(f'HMR changed the total mass: {m0:.4f} -> {m1:.4f}')

    solute_h = [a for a in hmr.atoms
                if a.atomic_number == 1 and a.residue.name not in ('WAT', 'HOH')]
    if solute_h and abs(solute_h[0].mass - HMR_H_MASS) > 1e-3:
        raise SystemExit('HMR did not set solute hydrogen masses')
    water_h = [a for a in hmr.atoms
               if a.atomic_number == 1 and a.residue.name in ('WAT', 'HOH')]
    if water_h and abs(water_h[0].mass - 1.008) > 0.2:
        raise SystemExit('HMR altered water hydrogens; it should not')

    print(f'    gromacs: {len(st.atoms)} atoms, total mass conserved '
          f'{m0:.3f} amu; solute H -> {HMR_H_MASS} amu')
    return st


def write_posres(workdir, st):
    """Heavy-atom restraints for protein and ligand, force constant via macro."""
    prot_res = {'WAT', 'HOH', 'Na+', 'Cl-', 'MOL'}
    prot_idx, lig_idx = [], []
    pi = li = 0
    for a in st.atoms:
        rn = a.residue.name
        if rn in ('WAT', 'HOH', 'Na+', 'Cl-'):
            continue
        if rn == 'MOL':
            li += 1
            if a.atomic_number > 1:
                lig_idx.append(li)
        else:
            pi += 1
            if a.atomic_number > 1:
                prot_idx.append(pi)

    head = ('; position restraints on heavy atoms; force constant via -DPOSRES_FC\n'
            '[ position_restraints ]\n'
            '; atom type      fx          fy          fz\n')
    for name, idx in (('posre_prot.itp', prot_idx), ('posre_lig.itp', lig_idx)):
        body = ''.join(f'{i:>6}     1  POSRES_FC  POSRES_FC  POSRES_FC\n'
                       for i in idx)
        (workdir / name).write_text(head + body)
    if not prot_idx or not lig_idx:
        raise SystemExit('restraint generation produced an empty group')
    print(f'    posres: {len(prot_idx)} protein + {len(lig_idx)} ligand heavy atoms')
    return len(prot_idx), len(lig_idx)


def wire_includes(workdir, tag):
    """Insert the #ifdef POSRES includes into both topologies."""
    for suffix in ('', '_hmr'):
        top = workdir / f'sys_{tag}{suffix}.top'
        text = top.read_text()
        if 'posre_prot.itp' in text:
            continue
        blocks = list(re.finditer(r'^\[ moleculetype \]', text, re.M))
        if len(blocks) < 2:
            raise SystemExit(f'{top.name}: expected at least two moleculetypes')
        # the protein is the first moleculetype, the ligand the second
        ins = []
        for n, inc in ((1, 'posre_prot.itp'), (2, 'posre_lig.itp')):
            if n < len(blocks):
                ins.append((blocks[n].start(), inc))
            else:
                raise SystemExit(f'{top.name}: cannot place {inc}')
        for pos, inc in sorted(ins, reverse=True):
            text = (text[:pos] + f'#ifdef POSRES\n#include "{inc}"\n#endif\n\n'
                    + text[pos:])
        top.write_text(text)
    print('    posres includes wired into both topologies')


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, help='short system name, e.g. lora_0117')
    ap.add_argument('--pdbqt', required=True)
    ap.add_argument('--smiles', default=None, help='expected SMILES, verified')
    ap.add_argument('--dyad', default='hdd', choices=['hdd', '2d'])
    ap.add_argument('--outdir', default=None)
    args = ap.parse_args()

    tag = args.dyad
    work = Path(args.outdir) if args.outdir else MD_ROOT / 'build' / args.name
    work.mkdir(parents=True, exist_ok=True)
    receptor = MD_ROOT / 'prep' / f'receptor_{tag}.pdb'
    if not receptor.exists():
        raise SystemExit(f'receptor not found: {receptor}')

    print(f'=== {args.name}  (dyad {tag.upper()}) ===')

    print('[1/6] pose -> SDF')
    sdf = work / f'{args.name}.sdf'
    pose = extract_pose(args.pdbqt, args.smiles, sdf)
    charge = pose['formal_charge']

    print('[2/6] acpype (GAFF2 / AM1-BCC)')
    mol2, frcmod = parameterise(sdf, charge, work)

    print('[3/6] integerise ligand charge')
    mol2_fixed = work / 'LIG_charge_fixed.mol2'
    cfix = fix_charges(mol2, mol2_fixed, charge)

    print('[4/6] tleap probe (water count + net charge)')
    rel_frc = os.path.relpath(frcmod, work)
    rel_mol = os.path.relpath(mol2_fixed, work)
    rel_rec = os.path.relpath(receptor, work)
    sys_q, n_wat = solvate_probe(work, rel_frc, rel_mol, rel_rec)

    print('[5/6] tleap build (ions + parameters)')
    n_pairs, final_q = build_final(work, rel_frc, rel_mol, rel_rec,
                                   sys_q, n_wat, tag)

    print('[6/6] GROMACS topology + HMR + restraints')
    st = to_gromacs(work, tag)
    n_prot, n_lig = write_posres(work, st)
    wire_includes(work, tag)

    rec = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha256(__file__),
        'system_name': args.name,
        'dyad_model': tag.upper(),
        'receptor': {'path': str(receptor), 'sha256': sha256(receptor)},
        'pose': {'pdbqt': args.pdbqt, 'sha256': sha256(args.pdbqt),
                 'vina_score': pose.get('vina_score_kcal_per_mol'),
                 'inchikey': pose.get('inchikey'),
                 'smiles_recovered': pose.get('smiles_recovered'),
                 'smiles_expected': args.smiles,
                 'smiles_match': pose.get('smiles_match'),
                 'heavy_atoms': pose.get('n_heavy_atoms')},
        'ligand_formal_charge': charge,
        'charge_fix': cfix,
        'solvation': {'box': 'truncated octahedron',
                      'padding_A': TIP3P_PAD, 'water_model': 'TIP3P',
                      'n_water': n_wat,
                      'system_charge_before_ions': sys_q,
                      'nacl_pairs': n_pairs, 'target_molarity': SALT_M,
                      'final_net_charge': final_q},
        'forcefield': {'protein': 'ff14SB', 'ligand': 'GAFF2 / AM1-BCC',
                       'water': 'TIP3P', 'ions': 'Joung-Cheatham'},
        'disulfides_tleap_indices': SS_BONDS,
        'hmr': {'solute_H_mass_amu': HMR_H_MASS, 'water_unchanged': True},
        'restraints': {'protein_heavy_atoms': n_prot, 'ligand_heavy_atoms': n_lig},
        'total_atoms': len(st.atoms),
    }
    (work / f'build_{tag}.json').write_text(json.dumps(rec, indent=2))
    print(f'  wrote {work}/sys_{tag}{{,_hmr}}.top/.gro and build_{tag}.json')
    print(f'  DONE {args.name}: {len(st.atoms)} atoms, net charge {final_q:+.6f}\n')


if __name__ == '__main__':
    main()
