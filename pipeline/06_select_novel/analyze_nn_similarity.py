#!/usr/bin/env python3
"""Nearest-neighbour similarity of generated molecules to the LoRA training set.

The control that decides whether LoRA fine-tuning taught the model BACE1
chemistry or taught it the training set. For every generated molecule we report
the maximum Tanimoto similarity (Morgan/ECFP4, 2048 bits) to ANY molecule in the
frozen training split, as a full distribution -- not a mean, and not the
"fraction not an exact match" that passes as novelty in this literature and
accepts a molecule differing by one methyl.

Four cohorts are compared on the same metric against the same reference:

  pretrained   DrugGPT with no adapter, selected_500
  lora         DrugGPT + BACE1 LoRA adapter, selected_500
  test_actives HELD-OUT real BACE1 actives (the frozen test split). POSITIVE
               CONTROL: these are genuine actives the model never saw, so their
               NN-to-train distribution is what "a real novel BACE1 active"
               looks like on this metric. A generated cohort that sits far above
               this is retrieving; one that sits at or below it is proposing
               chemistry as distant from the training data as a real unseen
               active is.
  train_loo    The training split against itself, leave-one-out. Sets the
               internal scale: it answers "is 0.5 similar?" for THIS series
               rather than by convention.

Selection already excluded exact/stereo/tautomer matches to the frozen splits
(see bace1_docking_selection/*/selection_report.json), so anything found here is
near-duplication that the dedup step by construction cannot catch.

No network calls. Writes a per-molecule CSV and a JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def smiles_column(df):
    for c in ('canonical_smiles', 'smiles', 'SMILES'):
        if c in df.columns:
            return c
    cands = [c for c in df.columns if 'smile' in c.lower()]
    if not cands:
        sys.exit(f'no SMILES column among {list(df.columns)}')
    return cands[0]


def load_smiles(path):
    path = Path(path)
    if path.suffix in ('.smi', '.txt'):
        vals = [ln.split()[0] for ln in path.read_text().splitlines() if ln.strip()]
        ids = [f'{path.stem}_{i}' for i in range(len(vals))]
    else:
        df = pd.read_csv(path, keep_default_na=False)
        col = smiles_column(df)
        vals = [str(v) for v in df[col]]
        ids = ([str(v) for v in df['candidate_id']] if 'candidate_id' in df
               else [f'{path.stem}_{i}' for i in range(len(vals))])
    out = []
    for cid, s in zip(ids, vals):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.append((cid, Chem.MolToSmiles(m), m))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', type=Path, default=Path('bace1_milestone2/bace1_train.csv'),
                   help='frozen LoRA fine-tuning split (the reference set)')
    p.add_argument('--test', type=Path, default=Path('bace1_milestone2/bace1_test.csv'),
                   help='frozen held-out actives, used as the positive control')
    p.add_argument('--cohort', action='append', default=[], metavar='NAME=PATH',
                   help='generated cohort, repeatable')
    p.add_argument('--radius', type=int, default=2, help='Morgan radius (2 = ECFP4)')
    p.add_argument('--bits', type=int, default=2048)
    p.add_argument('--outdir', type=Path, required=True)
    args = p.parse_args()

    if not args.cohort:
        args.cohort = [
            'pretrained=bace1_docking_selection/pretrained/selected_500.csv',
            'lora=bace1_docking_selection/lora/selected_500.csv',
        ]

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=args.radius, fpSize=args.bits)
    fp = gen.GetFingerprint

    train = load_smiles(args.train)
    train_fps = [fp(m) for _c, _s, m in train]
    print(f'reference (training split): {len(train)} molecules', flush=True)

    cohorts = {}
    for spec in args.cohort:
        if '=' not in spec:
            sys.exit(f'--cohort needs NAME=PATH, got {spec!r}')
        name, path = spec.split('=', 1)
        cohorts[name] = (Path(path), load_smiles(path))

    rows = []

    def nn_against_train(name, items, leave_one_out=False):
        for i, (cid, smi, m) in enumerate(items):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp(m), train_fps))
            if leave_one_out:
                sims[i] = -1.0
            j = int(np.argmax(sims))
            rows.append({'cohort': name, 'candidate_id': cid, 'smiles': smi,
                         'nn_tanimoto': round(float(sims[j]), 6),
                         'nn_train_smiles': train[j][1],
                         'nn_train_id': train[j][0]})

    for name, (_path, items) in cohorts.items():
        print(f'{name}: {len(items)} molecules vs training split...', flush=True)
        nn_against_train(name, items)

    test = load_smiles(args.test)
    print(f'test_actives (positive control): {len(test)} molecules...', flush=True)
    nn_against_train('test_actives', test)

    print(f'train_loo (internal scale): {len(train)} molecules...', flush=True)
    nn_against_train('train_loo', train, leave_one_out=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    per_mol = pd.DataFrame(rows)
    per_mol.sort_values(['cohort', 'nn_tanimoto'], ascending=[True, False], inplace=True)
    per_mol.to_csv(args.outdir / 'nn_similarity_per_molecule.csv', index=False)

    def describe(v):
        a = np.sort(np.asarray(v, float))
        d = {'n': int(a.size),
             'min': round(float(a.min()), 4),
             'max': round(float(a.max()), 4),
             'mean': round(float(a.mean()), 4)}
        d['deciles'] = {f'p{q}': round(float(np.percentile(a, q)), 4)
                        for q in range(10, 100, 10)}
        d['median'] = d['deciles']['p50']
        d['fraction_at_or_above'] = {
            str(t): round(float((a >= t).mean()), 4) for t in THRESHOLDS}
        d['count_at_or_above'] = {
            str(t): int((a >= t).sum()) for t in THRESHOLDS}
        return d

    groups = {k: per_mol.loc[per_mol.cohort == k, 'nn_tanimoto'].to_numpy()
              for k in per_mol.cohort.unique()}
    summary = {k: describe(v) for k, v in groups.items()}

    def mann_whitney(x, y):
        """Two-sided Mann-Whitney U, normal approximation with tie correction."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        n1, n2 = x.size, y.size
        allv = np.concatenate([x, y])
        order = np.argsort(allv, kind='mergesort')
        ranks = np.empty(allv.size, float)
        sv = allv[order]
        i = 0
        ties = []
        while i < sv.size:
            j = i
            while j + 1 < sv.size and sv[j + 1] == sv[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
            ties.append(j - i + 1)
            i = j + 1
        r1 = ranks[:n1].sum()
        u1 = r1 - n1 * (n1 + 1) / 2.0
        mu = n1 * n2 / 2.0
        n = n1 + n2
        tie_term = sum(t ** 3 - t for t in ties)
        sd = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))))
        if sd == 0:
            return {'U': float(u1), 'p_value': 1.0, 'effect_size_auc': 0.5}
        z = (abs(u1 - mu) - 0.5) / sd
        pv = math.erfc(z / math.sqrt(2.0))
        return {'U': float(u1), 'z': round(z, 4),
                'p_value': float(f'{pv:.6g}'),
                'effect_size_auc': round(float(u1 / (n1 * n2)), 4)}

    def ks(x, y):
        x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
        allv = np.concatenate([x, y])
        cx = np.searchsorted(x, allv, 'right') / x.size
        cy = np.searchsorted(y, allv, 'right') / y.size
        return round(float(np.abs(cx - cy).max()), 4)

    pairs = [('pretrained', 'lora'), ('lora', 'test_actives'),
             ('pretrained', 'test_actives'), ('lora', 'train_loo')]
    comparisons = {}
    for a, b in pairs:
        if a in groups and b in groups:
            c = mann_whitney(groups[a], groups[b])
            c['ks_statistic'] = ks(groups[a], groups[b])
            c['median_a'] = summary[a]['median']
            c['median_b'] = summary[b]['median']
            c['interpretation_note'] = (
                'effect_size_auc is P(a > b) + 0.5*P(tie): 0.5 means the two '
                'distributions are interchangeable on this metric.')
            comparisons[f'{a}_vs_{b}'] = c

    report = {
        'provenance': {
            'script_sha256': file_hash(Path(__file__)),
            'train_sha256': file_hash(args.train),
            'test_sha256': file_hash(args.test),
            'cohort_sha256': {k: file_hash(v[0]) for k, v in cohorts.items()},
            'argv': sys.argv[1:],
            'fingerprint': f'Morgan radius={args.radius} ({args.bits} bits), '
                           f'ECFP{2 * args.radius} equivalent',
            'similarity': 'Tanimoto',
            'rdkit_version': rdkit.__version__,
            'numpy_version': np.__version__,
            'pandas_version': pd.__version__,
            'python_version': platform.python_version(),
            'platform': platform.platform(),
        },
        'question': ('Did LoRA fine-tuning teach BACE1 chemistry, or the '
                     'training set? Reported as the full nearest-neighbour '
                     'Tanimoto distribution, because the usual "fraction not an '
                     'exact training-set match" novelty metric accepts a '
                     'molecule that differs by one methyl.'),
        'reference_set': {'path': str(args.train), 'n': len(train),
                          'role': 'LoRA fine-tuning split (frozen)'},
        'cohort_roles': {
            'pretrained': 'DrugGPT, no adapter',
            'lora': 'DrugGPT + BACE1 LoRA adapter',
            'test_actives': 'POSITIVE CONTROL: held-out real BACE1 actives, '
                            'never seen in training',
            'train_loo': 'INTERNAL SCALE: training split vs itself, '
                         'leave-one-out',
        },
        'summary': summary,
        'comparisons': comparisons,
        'how_to_read': [
            'Compare each generated cohort against test_actives, not against '
            'zero. test_actives are real BACE1 actives the model never saw; '
            'their NN-to-train similarity is the similarity a genuine novel '
            'active has to this training set.',
            'A generated cohort whose distribution sits ABOVE test_actives is '
            'closer to the training data than a real unseen active is, i.e. it '
            'is interpolating within the training series rather than proposing '
            'new chemistry.',
            'A cohort sitting AT or BELOW test_actives is producing molecules as '
            'distant from the training data as real novel actives are, which is '
            'the outcome that supports a design claim.',
            'train_loo gives the series-internal scale, so "high similarity" is '
            'calibrated against this chemistry rather than a convention.',
        ],
        'caveats': [
            'FILTER CONFOUND, applies only to comparisons against '
            'test_actives: the generated cohorts were put through the '
            'selected_500 screen (BRENK, PAINS, MW / logP / TPSA / HBD-HBA / '
            'flexibility windows, heavy-atom cap) and test_actives were not. '
            'Property filtering can push a cohort away from the training '
            'series on its own, so part of any generated-vs-test_actives gap '
            'may be filter-induced rather than model behaviour. To remove it, '
            'rerun with test_actives passed through the identical screen.',
            'pretrained vs lora is NOT subject to that confound: both cohorts '
            'went through the identical screen, so that contrast is the clean '
            'one and is the right basis for a claim about what fine-tuning did.',
            'Tanimoto on a 2048-bit ECFP4 is a connectivity metric and is '
            'blind to stereochemistry. A generated molecule that reproduces a '
            'training skeleton but drops its stereo annotations scores as a '
            'near neighbour, which is correct here but means this metric '
            'cannot be used to argue stereochemical novelty.',
            'The near-neighbour tail is dominated by single-atom ring-size '
            'homologues of training compounds (e.g. cyclopentyl -> '
            'cyclobutyl). Exact / stereo / tautomer deduplication at selection '
            'cannot catch these by construction, so screen the final shortlist '
            'on this distribution rather than on dedup alone.',
        ],
    }
    (args.outdir / 'nn_similarity_report.json').write_text(
        json.dumps(report, indent=2) + '\n')

    print()
    hdr = f'{"cohort":14s} {"n":>5s} {"median":>8s} {"p90":>7s} {"max":>7s} ' \
          f'{">=0.4":>7s} {">=0.6":>7s} {">=0.8":>7s}'
    print(hdr)
    print('-' * len(hdr))
    for k in ['pretrained', 'lora', 'test_actives', 'train_loo']:
        if k not in summary:
            continue
        s = summary[k]
        print(f'{k:14s} {s["n"]:5d} {s["median"]:8.3f} {s["deciles"]["p90"]:7.3f} '
              f'{s["max"]:7.3f} {s["fraction_at_or_above"]["0.4"]:7.1%} '
              f'{s["fraction_at_or_above"]["0.6"]:7.1%} '
              f'{s["fraction_at_or_above"]["0.8"]:7.1%}')
    print()
    for k, c in comparisons.items():
        print(f'{k:32s} median {c["median_a"]:.3f} vs {c["median_b"]:.3f}  '
              f'AUC={c["effect_size_auc"]:.3f}  KS={c["ks_statistic"]:.3f}  '
              f'p={c["p_value"]:.3g}')
    print(f'\n-> {args.outdir}/nn_similarity_report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
