#!/usr/bin/env python3
"""Audit generated BACE1 cohorts against a reviewer's chemical-plausibility critique.

The critique (on the earlier manuscript, molecules MLC10/MLC11) was:
  1. a protonated nitrogen "cannot exist without counterion" and would deprotonate;
  2. the molecule is sterically very crowded;
  3. a condensed ring carrying too many substituents "may not be aromatic";
  4. the condensed ring system is unknown in PubChem/ZINC;
  5. the compounds may not be stable or synthetically accessible.

This script tests each charge against the cohorts behind manuscript_v3, so the
response letter can be written from measurements rather than assertions.

Reference set for ring-system novelty: the curated ChEMBL BACE1 set used for
training/filtering (bace1_clean_all.csv). "Novel" here means "absent from the
BACE1 reference set", which is weaker than "absent from PubChem"; that stronger
claim needs an external query and is deliberately not made here.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import csv
import json
import os
import sys
from collections import Counter, defaultdict

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, RDConfig, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer  # noqa: E402

RDLogger.DisableLog('rdApp.*')
ROOT = BACE1_ROOT

# ---------------------------------------------------------------- charge classes
# The distinction that decides reviewer charge 1: an amidinium/guanidinium
# (pKa ~9-13) is >99% protonated at pH 7.4 and is the pharmacophore every
# clinical BACE1 inhibitor uses to engage the Asp32/Asp228 dyad. A protonated
# aliphatic amine with no adjacent C=N is a different and weaker case.
SMA = {
    'amidinium':     '[NX3;+1]=[CX3]([NX3])[!N]',
    'guanidinium':   '[NX3;+1]=[CX3]([NX3])[NX3]',
    'aromatic_N+':   '[n;+1]',
    'aliph_ammonium':'[NX4;+1;H1,H2,H3]',
    'quaternary_N+': '[NX4;+1;H0]',
    'anion':         '[O,S,N;-1]',
}
# Strained / implausible ring motifs
STRAIN = {
    'azirine_or_azirinium': '[#6,#7;R1]1=[#6,#7;R1][#6,#7;R1]1',
    'cyclopropene':         '[CR1]1=[CR1][CR1]1',
    'oxirene':              '[OR1]1[CR1]=[CR1]1',
    'aziridine':            '[NX3,NX4;R1]1[CR1][CR1]1',
    'epoxide':              '[OR1]1[CR1][CR1]1',
    'unsat_4ring':          '[*;r4]1=[*;r4][*;r4][*;r4]1',
    'anti_bredt_hint':      '[C;R2;X3]=[C;R2]',
}
# Motifs that bear directly on "may not be stable"
INSTABILITY = {
    'monofluoromethyl_sp3':  '[CX4;H2][F]',
    'monochloromethyl_sp3':  '[CX4;H2][Cl]',
    'hemiaminal':            '[OX2H1][CX4]([NX3])',
    'aminal':                '[NX3][CX4;H1,H2]([NX3])',
    'orthoester':            '[CX4]([OX2])([OX2])[OX2]',
    'gem_diol':              '[OX2H1][CX4][OX2H1]',
    'N_N_single':            '[NX3][NX3]',
    'O_O_single':            '[OX2][OX2]',
    'enamine':               '[NX3;!$(N[CX3]=[OX1])][CX3]=[CX3]',
    'enol_ether_terminal':   '[OX2;H0][CX3]=[CX3;H2]',
    'acyl_halide':           '[CX3](=[OX1])[F,Cl,Br,I]',
    'anhydride':             '[CX3](=[OX1])[OX2][CX3]=[OX1]',
    'azide':                 '[NX2]=[NX2+]=[NX1-]',
    'nitroso':               '[NX2]=[OX1]',
    'aldehyde':              '[CX3;H1](=[OX1])[#6]',
    'isocyanate':            '[NX2]=[CX2]=[OX1]',
    'thiol':                 '[SX2;H1]',
}
COMPILED = {k: {n: Chem.MolFromSmarts(s) for n, s in d.items()}
            for k, d in (('charge', SMA), ('strain', STRAIN), ('instab', INSTABILITY))}
for k, d in COMPILED.items():
    for n, p in d.items():
        if p is None:
            raise SystemExit(f'bad SMARTS: {k}/{n}')


def catalogs():
    out = {}
    for name in ('BRENK', 'PAINS', 'NIH', 'ZINC'):
        p = FilterCatalogParams()
        p.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, name))
        out[name] = FilterCatalog(p)
    return out


CATS = catalogs()


def neutralize(mol):
    """Strip formal charges where valence allows, so protonated candidates and
    neutral ChEMBL deposits compare on the same footing."""
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        c = a.GetFormalCharge()
        if c > 0 and a.GetTotalNumHs() > 0:
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(max(0, a.GetTotalNumHs() - c))
            a.SetNoImplicit(False)
        elif c < 0:
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def ring_systems(mol, fused_only=True):
    """Return canonical SMILES of each ring system skeleton (substituents removed).

    fused_only=True merges rings sharing a BOND (a condensed/fused system, the
    reviewer's "condensed ring"); False also merges spiro-linked rings.
    """
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    if not rings:
        return []
    merged = True
    groups = [set(r) for r in rings]
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                share = len(groups[i] & groups[j])
                if share >= (2 if fused_only else 1):
                    groups[i] |= groups[j]
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    out = []
    for g in groups:
        em = Chem.RWMol(mol)
        drop = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in g]
        for idx in sorted(drop, reverse=True):
            em.RemoveAtom(idx)
        sk = em.GetMol()
        try:
            Chem.SanitizeMol(sk)
        except Exception:
            try:
                sk.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(sk, Chem.SanitizeFlags.SANITIZE_ALL ^
                                 Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            except Exception:
                continue
        Chem.RemoveStereochemistry(sk)
        out.append(Chem.MolToSmiles(sk))
    return out


def congestion(mol):
    """Steric crowding descriptors (reviewer charge 2)."""
    quats = 0
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'C' and a.GetTotalNumHs() == 0 and a.GetDegree() == 4:
            quats += 1
    adj_quat = 0
    for b in mol.GetBonds():
        x, y = b.GetBeginAtom(), b.GetEndAtom()
        if all(at.GetSymbol() == 'C' and at.GetTotalNumHs() == 0 and at.GetDegree() == 4
               for at in (x, y)):
            adj_quat += 1
    congested_bonds = 0
    for b in mol.GetBonds():
        x, y = b.GetBeginAtom(), b.GetEndAtom()
        if x.GetDegree() >= 3 and y.GetDegree() >= 3 and not b.GetIsAromatic():
            congested_bonds += 1
    worst = 0
    for a in mol.GetAtoms():
        s = a.GetDegree() + sum(n.GetDegree() for n in a.GetNeighbors())
        worst = max(worst, s)
    return {
        'quaternary_C': quats,
        'adjacent_quaternary_bonds': adj_quat,
        'congested_bonds': congested_bonds,
        'max_local_degree_sum': worst,
        'spiro_atoms': rdMolDescriptors.CalcNumSpiroAtoms(mol),
        'bridgehead_atoms': rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
    }


def aromatic_substitution(mol):
    """Reviewer charge 3. Aromaticity is electronic and is NOT abolished by
    substitution (hexamethylbenzene is aromatic); what heavy substitution causes
    is steric distortion. So we measure substitution density, and separately
    record whether RDKit's aromaticity model accepts the ring at all."""
    worst_frac, worst_n, n_full = 0.0, 0, 0
    for ring in mol.GetRingInfo().AtomRings():
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if not all(a.GetIsAromatic() for a in atoms):
            continue
        subst = 0
        for a in atoms:
            exo = [n for n in a.GetNeighbors() if n.GetIdx() not in ring]
            if any(n.GetAtomicNum() > 1 for n in exo):
                subst += 1
        frac = subst / len(ring)
        if frac > worst_frac:
            worst_frac, worst_n = frac, subst
        if frac == 1.0:
            n_full += 1
    return {'max_arom_subst_fraction': round(worst_frac, 3),
            'max_arom_substituents': worst_n,
            'fully_substituted_arom_rings': n_full}


def audit(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    r = {'smiles': smiles,
         'formal_charge': Chem.GetFormalCharge(mol),
         'mw': round(Descriptors.MolWt(mol), 1),
         'heavy_atoms': mol.GetNumHeavyAtoms(),
         'sa_score': round(sascorer.calculateScore(mol), 3)}
    for n, p in COMPILED['charge'].items():
        r['chg_' + n] = len(mol.GetSubstructMatches(p))
    r['charge_is_amidine_type'] = int(
        (r['chg_amidinium'] + r['chg_guanidinium']) > 0)
    r['charge_unexplained'] = int(
        r['formal_charge'] > 0 and
        (r['chg_amidinium'] + r['chg_guanidinium'] + r['chg_aromatic_N+']) == 0)
    hits = [n for n, p in COMPILED['strain'].items() if mol.HasSubstructMatch(p)]
    r['strain_alerts'] = ';'.join(hits)
    r['n_strain'] = len(hits)
    hits = [n for n, p in COMPILED['instab'].items() if mol.HasSubstructMatch(p)]
    r['instability_alerts'] = ';'.join(hits)
    r['n_instability'] = len(hits)
    for name, cat in CATS.items():
        m = cat.GetMatches(mol)
        r['cat_' + name] = len(m)
        r['cat_' + name + '_names'] = ';'.join(sorted({x.GetDescription() for x in m}))[:200]
    r.update(congestion(mol))
    r.update(aromatic_substitution(mol))
    neu = neutralize(mol)
    r['ring_systems'] = ';'.join(ring_systems(neu if neu else mol, True))
    r['n_ring_systems'] = len(r['ring_systems'].split(';')) if r['ring_systems'] else 0
    return r


def load_reference():
    """Ring systems present in the curated ChEMBL BACE1 set."""
    seen = Counter()
    with open(os.path.join(ROOT, 'bace1_clean_all.csv')) as fh:
        for row in csv.DictReader(fh):
            mol = Chem.MolFromSmiles(row['smiles'])
            if mol is None:
                continue
            neu = neutralize(mol) or mol
            for rs in ring_systems(neu, True):
                seen[rs] += 1
    return seen


def main():
    ref = load_reference()
    print(f'reference ring systems from ChEMBL BACE1 set: {len(ref)} distinct',
          file=sys.stderr)

    cohorts = {}
    for arm, path in (('unadapted', 'bace1_docking_selection/pretrained/selected_500.csv'),
                      ('adapted', 'bace1_docking_selection/lora/selected_500.csv')):
        with open(os.path.join(ROOT, path)) as fh:
            cohorts[arm] = list(csv.DictReader(fh))

    rows = []
    for arm, recs in cohorts.items():
        for rec in recs:
            a = audit(rec['canonical_smiles'])
            if a is None:
                continue
            a['arm'] = arm
            a['candidate_id'] = rec['candidate_id']
            rsl = [x for x in a['ring_systems'].split(';') if x]
            a['n_ring_systems_novel'] = sum(1 for x in rsl if ref[x] == 0)
            a['novel_ring_systems'] = ';'.join(x for x in rsl if ref[x] == 0)
            a['min_ref_support'] = min((ref[x] for x in rsl), default=-1)
            rows.append(a)

    out = os.path.join(ROOT, 'bace1_chemistry_analysis', 'reviewer_chemistry_audit.csv')
    cols = sorted({k for r in rows for k in r})
    cols = ['candidate_id', 'arm'] + [c for c in cols if c not in ('candidate_id', 'arm')]
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out} ({len(rows)} molecules)', file=sys.stderr)

    # ------------------------------------------------------------- aggregate
    summary = {}
    for arm in ('unadapted', 'adapted'):
        sub = [r for r in rows if r['arm'] == arm]
        n = len(sub)
        def pct(f):
            return round(100.0 * sum(1 for r in sub if f(r)) / n, 1)
        summary[arm] = {
            'n': n,
            'pct_charged': pct(lambda r: r['formal_charge'] != 0),
            'pct_charge_amidine_type': pct(lambda r: r['charge_is_amidine_type']),
            'pct_charge_unexplained': pct(lambda r: r['charge_unexplained']),
            'pct_dication_or_more': pct(lambda r: r['formal_charge'] >= 2),
            'pct_any_strain_alert': pct(lambda r: r['n_strain'] > 0),
            'pct_any_instability_alert': pct(lambda r: r['n_instability'] > 0),
            'pct_BRENK': pct(lambda r: r['cat_BRENK'] > 0),
            'pct_PAINS': pct(lambda r: r['cat_PAINS'] > 0),
            'pct_fully_subst_arom_ring': pct(lambda r: r['fully_substituted_arom_rings'] > 0),
            'pct_adjacent_quaternary': pct(lambda r: r['adjacent_quaternary_bonds'] > 0),
            'pct_any_novel_ring_system': pct(lambda r: r['n_ring_systems_novel'] > 0),
            'pct_sa_over_4_5': pct(lambda r: r['sa_score'] > 4.5),
            'pct_sa_over_6': pct(lambda r: r['sa_score'] > 6.0),
            'median_sa': round(sorted(r['sa_score'] for r in sub)[n // 2], 3),
            'median_quaternary_C': sorted(r['quaternary_C'] for r in sub)[n // 2],
            'median_spiro': sorted(r['spiro_atoms'] for r in sub)[n // 2],
        }
    print(json.dumps(summary, indent=2))

    # most common alerts per arm
    for arm in ('unadapted', 'adapted'):
        sub = [r for r in rows if r['arm'] == arm]
        c = Counter()
        for r in sub:
            for k in ('strain_alerts', 'instability_alerts'):
                for h in r[k].split(';'):
                    if h:
                        c[h] += 1
        print(f'\n--- {arm}: motif alert counts (n={len(sub)}) ---')
        for k, v in c.most_common(14):
            print(f'  {k:28s} {v:4d}  ({100.0*v/len(sub):.1f}%)')
        cb = Counter()
        for r in sub:
            for h in r['cat_BRENK_names'].split(';'):
                if h:
                    cb[h] += 1
        print(f'--- {arm}: BRENK descriptions ---')
        for k, v in cb.most_common(8):
            print(f'  {k:40s} {v:4d}')

    json.dump(summary, open(os.path.join(
        ROOT, 'bace1_chemistry_analysis', 'reviewer_chemistry_summary.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
