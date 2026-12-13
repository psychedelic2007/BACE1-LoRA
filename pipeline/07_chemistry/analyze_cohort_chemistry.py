#!/usr/bin/env python3
"""What did LoRA fine-tuning actually do to the generated chemistry?

Run on the RAW PRE-SCREEN generation output, across all available seeds.

Why pre-screen and not selected_500: the selection step filters both cohorts
into the same MW / logP / TPSA / HBD-HBA / flexibility windows. Those windows
are exactly the descriptors any physicochemical or ADMET comparison leans on, so
comparing the selected sets on them is largely measuring our own filter. The raw
output is the only place the model's own distribution is visible.

Why all seeds: a single-seed difference in a sampled distribution is not a
finding. Every rate here is reported per seed so the reader can see whether it
replicates, then pooled for a test.

Reports, per (arm, seed):
  * validity and uniqueness of raw generation
  * STEREOCHEMICAL SPECIFICATION: fraction of molecules whose SMILES leaves a
    stereocentre unassigned, and the stereocentre-count distribution
  * ring topology: spiro / bridgehead / fused-aromatic counts, which is where
    the 3D-generator literature reports strained and unsynthesisable systems
  * physicochemical descriptors incl. CNS-relevant ones (MW, cLogP, TPSA, HBD),
    computed on the NEUTRAL molecule as generated
  * synthetic accessibility (SA score)

NOT an ADMET claim. SA score and these descriptors are calculated properties,
not predictions of absorption, metabolism or toxicity. See the `scope` block in
the JSON report.

No network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, RDConfig, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import (EnumerateStereoisomers,
                                               StereoEnumerationOptions)

RDLogger.DisableLog('rdApp.*')

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
try:
    import sascorer
    HAVE_SA = True
except ImportError:
    HAVE_SA = False

ARMS = {
    'pretrained': [
        ('42', 'bace1_milestone3/baseline_generated.csv'),
        ('43', 'bace1_milestone3_seed43/baseline_generated.csv'),
        ('44', 'bace1_milestone3_seed44/baseline_generated.csv'),
    ],
    'lora': [
        ('42', 'bace1_milestone4_generation_e10/adapted_generated.csv'),
        ('43', 'bace1_milestone4_e10_seed43/adapted_generated.csv'),
        ('44', 'bace1_milestone4_e10_seed44/adapted_generated.csv'),
    ],
}

CONTINUOUS = ['heavy_atoms', 'mol_weight', 'clogp', 'tpsa', 'hbd', 'hba',
              'rotatable_bonds', 'rings', 'aromatic_rings', 'fraction_csp3',
              'spiro_atoms', 'bridgehead_atoms', 'sa_score', 'n_stereocenters']


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def fisher_two_sided(a, na, b, nb):
    """Exact two-sided Fisher on [[a, na-a], [b, nb-b]]."""
    c, tot, row1 = math.comb, na + nb, a + b
    def pmf(x):
        return c(na, x) * c(nb, row1 - x) / c(tot, row1)
    p0 = pmf(a)
    return float(sum(pmf(x) for x in range(max(0, row1 - nb), min(na, row1) + 1)
                     if pmf(x) <= p0 * (1 + 1e-9)))


def mann_whitney(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return None
    allv = np.concatenate([x, y])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(allv.size, float)
    sv = allv[order]
    i, ties = 0, []
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        ties.append(j - i + 1)
        i = j + 1
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    sd = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - sum(t ** 3 - t for t in ties)
                                     / (n * (n - 1))))
    if sd == 0:
        return {'p_value': 1.0, 'effect_size_auc': 0.5}
    z = (abs(u1 - n1 * n2 / 2.0) - 0.5) / sd
    return {'p_value': float(f'{math.erfc(z / math.sqrt(2.0)):.6g}'),
            'effect_size_auc': round(float(u1 / (n1 * n2)), 4)}


def benjamini_hochberg(pvals):
    """Returns q-values in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        k = m - rank + 1
        prev = min(prev, pvals[i] * m / k)
        q[i] = prev
    return q


def profile(smiles, cap):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    sites = [i for i in Chem.FindPotentialStereo(mol)
             if i.type in (Chem.StereoType.Atom_Tetrahedral,
                           Chem.StereoType.Bond_Double)]
    unassigned = [i for i in sites
                  if i.specified != Chem.StereoSpecified.Specified]
    if unassigned:
        opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True,
                                        tryEmbedding=False, maxIsomers=cap + 1)
        try:
            n_iso = len({Chem.MolToInchiKey(m)
                         for m in EnumerateStereoisomers(mol, options=opts)})
        except Exception:
            n_iso = -1
    else:
        n_iso = 1
    row = {
        'canonical_smiles': Chem.MolToSmiles(mol),
        'n_distinct_stereoisomers': n_iso,
        'underspecified': bool(n_iso != 1),
        'n_tetrahedral_sites': sum(
            1 for i in sites if i.type == Chem.StereoType.Atom_Tetrahedral),
        'heavy_atoms': mol.GetNumHeavyAtoms(),
        'mol_weight': round(Descriptors.MolWt(mol), 3),
        'clogp': round(Crippen.MolLogP(mol), 4),
        'tpsa': round(rdMolDescriptors.CalcTPSA(mol), 3),
        'hbd': rdMolDescriptors.CalcNumHBD(mol),
        'hba': rdMolDescriptors.CalcNumHBA(mol),
        'rotatable_bonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'rings': rdMolDescriptors.CalcNumRings(mol),
        'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol),
        'fraction_csp3': round(rdMolDescriptors.CalcFractionCSP3(mol), 4),
        'spiro_atoms': rdMolDescriptors.CalcNumSpiroAtoms(mol),
        'bridgehead_atoms': rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        'n_stereocenters': len(Chem.FindMolChiralCenters(
            mol, includeUnassigned=False, useLegacyImplementation=False)),
    }
    row['sa_score'] = round(sascorer.calculateScore(mol), 3) if HAVE_SA else None
    # CNS-relevant heuristic, on the neutral molecule as generated.
    row['cns_desirable'] = bool(row['mol_weight'] <= 450 and row['tpsa'] <= 90
                                and row['hbd'] <= 3
                                and 1.0 <= row['clogp'] <= 4.0)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--max-stereoisomers', type=int, default=16)
    args = p.parse_args()

    per_mol, per_run, sources = [], [], {}
    for arm, runs in ARMS.items():
        for seed, path in runs:
            if not Path(path).exists():
                print(f'  SKIP missing {path}', file=sys.stderr)
                continue
            sources[f'{arm}_seed{seed}'] = {'path': path, 'sha256': file_hash(path)}
            df = pd.read_csv(path, keep_default_na=False)
            attempts = len(df)
            col = 'canonical_smiles' if 'canonical_smiles' in df else 'extracted_smiles'
            rows, seen = [], set()
            for rec in df.itertuples(index=False):
                smi = str(getattr(rec, col, '') or '')
                if not smi:
                    continue
                pr = profile(smi, args.max_stereoisomers)
                if pr is None:
                    continue
                pr.update(arm=arm, seed=seed)
                nov = getattr(rec, 'novel_to_all_m2', None)
                pr['novel_to_all_m2'] = (str(nov).strip().lower() in ('true', '1')
                                         if nov is not None else None)
                rows.append(pr)
            uniq = []
            for r in rows:
                if r['canonical_smiles'] in seen:
                    continue
                seen.add(r['canonical_smiles'])
                uniq.append(r)
            per_mol.extend(uniq)
            u = pd.DataFrame(uniq)
            under = int(u.underspecified.sum())
            per_run.append({
                'arm': arm, 'seed': seed, 'attempts': attempts,
                'parsed': len(rows), 'unique': len(uniq),
                'validity_rate': round(len(rows) / attempts, 4),
                'uniqueness_rate_of_parsed': round(len(uniq) / max(len(rows), 1), 4),
                'underspecified': under,
                'underspecification_rate': round(under / max(len(uniq), 1), 4),
                'cns_desirable_rate': round(float(u.cns_desirable.mean()), 4),
                'median_sa_score': (None if not HAVE_SA
                                    else round(float(u.sa_score.median()), 3)),
                'median_mol_weight': round(float(u.mol_weight.median()), 2),
                'median_clogp': round(float(u.clogp.median()), 3),
                'median_tpsa': round(float(u.tpsa.median()), 2),
                'median_n_tetrahedral_sites': float(u.n_tetrahedral_sites.median()),
                'mean_spiro_atoms': round(float(u.spiro_atoms.mean()), 3),
                'mean_bridgehead_atoms': round(float(u.bridgehead_atoms.mean()), 3),
            })
            print(f'  {arm} seed{seed}: {len(uniq)} unique, '
                  f'{100 * under / max(len(uniq), 1):.1f}% underspecified', flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    mol = pd.DataFrame(per_mol)
    mol.to_csv(args.outdir / 'cohort_chemistry_per_molecule.csv', index=False)
    runs_df = pd.DataFrame(per_run)
    runs_df.to_csv(args.outdir / 'cohort_chemistry_per_run.csv', index=False)

    A = mol[mol.arm == 'pretrained']
    B = mol[mol.arm == 'lora']

    rate_tests, names, raw_p = {}, [], []
    for label, flag in (('underspecification', 'underspecified'),
                        ('cns_desirable', 'cns_desirable')):
        a, b = int(A[flag].sum()), int(B[flag].sum())
        pv = fisher_two_sided(a, len(A), b, len(B))
        rate_tests[label] = {
            'pretrained': f'{a}/{len(A)} = {a / len(A):.1%}',
            'lora': f'{b}/{len(B)} = {b / len(B):.1%}',
            'fisher_p': float(f'{pv:.6g}'),
            'per_seed_pretrained': [r['underspecification_rate'] if flag == 'underspecified'
                                    else r['cns_desirable_rate']
                                    for r in per_run if r['arm'] == 'pretrained'],
            'per_seed_lora': [r['underspecification_rate'] if flag == 'underspecified'
                              else r['cns_desirable_rate']
                              for r in per_run if r['arm'] == 'lora'],
        }
        names.append(('rate', label))
        raw_p.append(pv)

    cont_tests = {}
    for c in CONTINUOUS:
        if c not in mol.columns or mol[c].isna().all():
            continue
        t = mann_whitney(A[c].dropna(), B[c].dropna())
        if t is None:
            continue
        t['median_pretrained'] = round(float(A[c].median()), 4)
        t['median_lora'] = round(float(B[c].median()), 4)
        sd = math.sqrt((A[c].var(ddof=1) + B[c].var(ddof=1)) / 2) or float('nan')
        t['standardised_mean_difference'] = round(
            float((B[c].mean() - A[c].mean()) / sd), 4) if sd == sd else None
        cont_tests[c] = t
        names.append(('continuous', c))
        raw_p.append(t['p_value'])

    qs = benjamini_hochberg(raw_p)
    for (kind, key), q in zip(names, qs):
        tgt = rate_tests if kind == 'rate' else cont_tests
        tgt[key]['bh_q_value'] = float(f'{q:.6g}')
        if kind == 'continuous':
            smd = tgt[key]['standardised_mean_difference']
            tgt[key]['flagged_confounder_smd_gt_0.25'] = bool(
                smd is not None and abs(smd) > 0.25)

    report = {
        'provenance': {
            'script_sha256': file_hash(Path(__file__)),
            'sources': sources,
            'argv': sys.argv[1:],
            'rdkit_version': rdkit.__version__,
            'sa_score_available': HAVE_SA,
            'numpy_version': np.__version__, 'pandas_version': pd.__version__,
            'python_version': platform.python_version(),
            'platform': platform.platform(),
        },
        'design': {
            'stage': 'RAW pre-screen generation output, deduplicated within run',
            'why_pre_screen': (
                'The selection step filters both cohorts into identical MW / '
                'logP / TPSA / HBD-HBA / flexibility windows. Those are the '
                'same descriptors a physicochemical or ADMET comparison relies '
                'on, so comparing the selected_500 sets on them largely '
                'measures our own filter rather than the models. The raw '
                'output is where the model distribution is visible.'),
            'seeds': 'All runs reported per seed; a rate that does not '
                     'replicate across seeds is not a finding.',
            'multiplicity': 'Benjamini-Hochberg across every test in this '
                            'report (bh_q_value).',
        },
        'per_run': per_run,
        'rate_comparisons': rate_tests,
        'continuous_comparisons': cont_tests,
        'scope': [
            'NOT an ADMET study. Every quantity here is a calculated property '
            'or an RDKit count, not a prediction of absorption, distribution, '
            'metabolism, excretion or toxicity. cns_desirable is a crude '
            'published-heuristic box (MW<=450, TPSA<=90, HBD<=3, cLogP 1-4) '
            'applied to the neutral molecule, not a BBB permeability '
            'prediction.',
            'SA score is a heuristic fragment-frequency score, not a '
            'retrosynthetic result. Any synthesisability claim needs a '
            'retrosynthesis tool on a shortlist.',
            'These are 2D properties of generated SMILES. They say nothing '
            'about binding, pose quality or 3D physical realism. DrugGPT emits '
            'no 3D coordinates, so the strain / clash / bond-geometry failure '
            'modes reported for 3D diffusion generators are not directly '
            'measurable on this model class; the comparable signal here is '
            'stereochemical specification and 3D embeddability.',
            'Charge states are NOT applied here. These are the neutral '
            'molecules as generated, which is correct for CNS-style '
            'descriptor heuristics and differs from the pH 4.5 docking '
            'preparation.',
        ],
    }
    (args.outdir / 'cohort_chemistry_report.json').write_text(
        json.dumps(report, indent=2) + '\n')

    print('\n== rates (pooled over seeds) ==')
    for k, v in rate_tests.items():
        print(f'{k:22s} pretrained {v["pretrained"]:>22s}   lora {v["lora"]:>22s}   '
              f'p={v["fisher_p"]:.3g} q={v["bh_q_value"]:.3g}')
        print(f'{"":22s} per-seed pretrained {v["per_seed_pretrained"]}  '
              f'lora {v["per_seed_lora"]}')
    print('\n== descriptors (median, pooled) ==')
    print(f'{"descriptor":22s} {"pretrained":>11s} {"lora":>11s} {"SMD":>7s} '
          f'{"AUC":>6s} {"q":>10s}')
    for k, v in sorted(cont_tests.items(),
                       key=lambda kv: -abs(kv[1]['standardised_mean_difference'] or 0)):
        flag = '  <-- confounder' if v.get('flagged_confounder_smd_gt_0.25') else ''
        print(f'{k:22s} {v["median_pretrained"]:11.3f} {v["median_lora"]:11.3f} '
              f'{(v["standardised_mean_difference"] or 0):7.3f} '
              f'{v["effect_size_auc"]:6.3f} {v["bh_q_value"]:10.3g}{flag}')
    print(f'\n-> {args.outdir}/cohort_chemistry_report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
