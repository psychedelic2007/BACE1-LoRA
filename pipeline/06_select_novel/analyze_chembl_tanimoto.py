#!/usr/bin/env python3
"""
Tanimoto similarity of generated cohorts to ChEMBL BACE1 chemical space,
pretrained DrugGPT vs LoRA-adapted DrugGPT.

WHAT THIS ANSWERS
    Did LoRA move the generated molecules closer to real ChEMBL BACE1
    chemistry, and is that move specific to BACE1 actives rather than a
    generic drift toward any BACE1-tested compound?

WHY THREE REFERENCE PANELS AND NOT JUST ONE
    A single "similarity to ChEMBL" number cannot distinguish three very
    different things, so we measure against three disjoint pools:

      chembl_train    2421 ChEMBL BACE1 actives (pIC50 >= 6) that the LoRA
                      adapter was fine-tuned on. A rise here is ambiguous:
                      it is consistent with learning the chemotype AND with
                      memorising the training set.
      chembl_heldout  606 ChEMBL BACE1 actives (test + val splits) never
                      shown to the adapter. A rise here CANNOT be
                      memorisation. This is the panel that carries the claim.
      chembl_weak     1956 ChEMBL BACE1 compounds measured at pActivity < 6
                      and absent from every split. Same assay, same
                      literature, same medicinal-chemistry programmes --
                      but not potent. A rise here is a generic drift toward
                      "compounds people tested against BACE1", not toward
                      the active chemotype.

    The informative quantity is therefore not max-Tanimoto to any one panel
    but the per-molecule difference

        specificity = maxT(heldout actives) - maxT(weak compounds)

    which is positive only for molecules that resemble potent BACE1 chemistry
    MORE than they resemble the weak chemistry drawn from the same programmes.

QUERY COHORTS
    Pre-screen generation output, pooled over the three generation seeds
    (42/43/44), deduplicated by canonical SMILES. Pre-screen and not
    selected_500, because the selection filters impose identical
    physicochemical windows on both arms and would partly erase the
    difference being measured (POLICY.md section 3.3).

    n = 200 per arm by seeded random sample, as requested, with the
    full-cohort result reported alongside so the reader can see the 200 is
    not a lucky draw.

    heldout_actives is additionally run as a QUERY against chembl_train.
    It fixes the scale: it is what genuine, human-discovered BACE1 actives
    score against this training set, so it says whether a cohort's
    similarity is high or low in absolute terms.

FINGERPRINT
    Morgan radius 2, 2048 bits (ECFP4), binary, no feature invariants --
    identical to analyze_nn_similarity.py so the two reports are comparable.
    ECFP4 is stereochemistry-blind. That is a limitation elsewhere in this
    project but is the correct choice here: the stereochemical
    underspecification difference between the arms is large, and a
    stereo-aware fingerprint would let that single known difference leak
    into every similarity number.

STATISTICS
    scipy is not installed in this environment, so Mann-Whitney U (with tie
    correction), the two-sample Kolmogorov-Smirnov statistic and
    Benjamini-Hochberg are implemented here. Effect size is the
    standardised mean difference. Every p value in the report is corrected
    across the whole family of tests the script runs.

NOT MEASURED HERE
    This says nothing about binding, potency or pose. It is a
    chemical-space description of the two generators' output.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')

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

ACTIVE_PACT = 6.0   # matches the minimum pIC50 actually present in bace1_train.csv
WEAK_PACT = 6.0     # strictly below this, and absent from every split
TOPK = 5


# ---------------------------------------------------------------- utilities

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


# ---------------------------------------------------------------- statistics

def mann_whitney(a, b):
    """Two-sided Mann-Whitney U with tie-corrected normal approximation.

    Returns (U, p, auc) where auc = U / (n1*n2) is the probability that a
    random draw from `a` exceeds a random draw from `b` (0.5 = no effect).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float('nan'), float('nan'), float('nan')
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind='mergesort')
    sorted_v = allv[order]
    ranks = np.empty(len(allv), float)
    i = 0
    tie_term = 0.0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        t = j - i + 1
        if t > 1:
            tie_term += t ** 3 - t
        i = j + 1
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return u1, 1.0, u1 / (n1 * n2)
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return u1, min(1.0, p), u1 / (n1 * n2)


def ks_two_sample(a, b):
    """Two-sample KS statistic and asymptotic two-sided p value."""
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float('nan'), float('nan')
    allv = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, allv, side='right') / n1
    cdf2 = np.searchsorted(b, allv, side='right') / n2
    d = float(np.max(np.abs(cdf1 - cdf2)))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2.0 * sum((-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
                  for k in range(1, 101))
    return d, float(min(1.0, max(0.0, p)))


def smd(a, b):
    """Standardised mean difference, b minus a, pooled SD."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb)
                       / (len(a) + len(b) - 2))
    return float('nan') if pooled == 0 else float((b.mean() - a.mean()) / pooled)


def benjamini_hochberg(pvals):
    idx = [i for i, p in enumerate(pvals) if p is not None and not math.isnan(p)]
    m = len(idx)
    q = [float('nan')] * len(pvals)
    if m == 0:
        return q
    order = sorted(idx, key=lambda i: pvals[i])
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        k = m - rank + 1
        val = min(prev, pvals[i] * m / k)
        q[i] = val
        prev = val
    return q


def describe(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {}
    return {
        'n': int(len(x)),
        'mean': round(float(x.mean()), 4),
        'sd': round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
        'min': round(float(x.min()), 4),
        'q25': round(float(np.percentile(x, 25)), 4),
        'median': round(float(np.median(x)), 4),
        'q75': round(float(np.percentile(x, 75)), 4),
        'max': round(float(x.max()), 4),
        'frac_ge_0.4': round(float((x >= 0.4).mean()), 4),
        'frac_ge_0.5': round(float((x >= 0.5).mean()), 4),
        'frac_ge_0.7': round(float((x >= 0.7).mean()), 4),
        'frac_ge_0.85': round(float((x >= 0.85).mean()), 4),
    }


def histogram(x, lo=0.0, hi=1.0, bins=20):
    counts, edges = np.histogram(np.asarray(x, float), bins=bins, range=(lo, hi))
    return {'bin_edges': [round(float(e), 3) for e in edges],
            'counts': [int(c) for c in counts]}


# ---------------------------------------------------------------- fingerprints

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps_from_smiles(smiles):
    """Return (fps, kept_smiles, n_unparseable)."""
    fps, kept, bad = [], [], 0
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad += 1
            continue
        fps.append(GEN.GetFingerprint(m))
        kept.append(smi)
    return fps, kept, bad


def max_and_topk(query_fps, ref_fps, topk=TOPK, exclude_identical=False):
    """Per-query max Tanimoto and mean of top-k Tanimoto against ref_fps.

    exclude_identical drops similarity 1.0 ties, used for the leave-one-out
    internal scale of a reference pool against itself.
    """
    maxs, means, argmax = [], [], []
    for qf in query_fps:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qf, ref_fps), float)
        if exclude_identical:
            sims = sims[sims < 1.0 - 1e-9]
            if len(sims) == 0:
                maxs.append(float('nan')); means.append(float('nan'))
                argmax.append(-1)
                continue
            ai = -1
        else:
            ai = int(np.argmax(sims))
        maxs.append(float(sims.max()))
        k = min(topk, len(sims))
        means.append(float(np.sort(sims)[-k:].mean()))
        argmax.append(ai)
    return np.array(maxs), np.array(means), argmax


def mean_pairwise(fps, cap=2000, seed=0):
    """Mean pairwise Tanimoto within a set: internal diversity.

    Subsampled above `cap` molecules because the pair count is quadratic.
    """
    if len(fps) > cap:
        rng = random.Random(seed)
        fps = [fps[i] for i in rng.sample(range(len(fps)), cap)]
    if len(fps) < 2:
        return float('nan'), 0
    tot, cnt = 0.0, 0
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        tot += float(np.sum(sims))
        cnt += len(sims)
    return tot / cnt, len(fps)


# ---------------------------------------------------------------- loading

def load_references(args, sources):
    tr = pd.read_csv(args.train)
    te = pd.read_csv(args.test)
    va = pd.read_csv(args.val)
    ca = pd.read_csv(args.clean_all)
    for lbl, p in [('train', args.train), ('test', args.test),
                   ('val', args.val), ('clean_all', args.clean_all)]:
        sources[f'reference_{lbl}'] = {'path': str(p), 'sha256': file_hash(p)}

    train_s = sorted(set(tr['canonical_smiles'].astype(str)))
    heldout_s = sorted(set(te['canonical_smiles'].astype(str))
                       | set(va['canonical_smiles'].astype(str)))
    # the adapter saw only train; guard anyway
    heldout_s = [s for s in heldout_s if s not in set(train_s)]

    split_all = set(train_s) | set(heldout_s)
    weak = ca[ca['pActivity'] < WEAK_PACT]
    weak_s = sorted({c for c in (canon(s) for s in weak['smiles'].astype(str))
                     if c and c not in split_all})

    return {
        'chembl_train': {
            'smiles': train_s,
            'note': (f'ChEMBL BACE1 actives (pIC50 >= {ACTIVE_PACT}) used to '
                     'fine-tune the LoRA adapter. Similarity here is '
                     'ambiguous between chemotype learning and memorisation.'),
        },
        'chembl_heldout': {
            'smiles': heldout_s,
            'note': ('ChEMBL BACE1 actives from the held-out test and '
                     'validation splits. Never shown to the adapter, so a '
                     'similarity increase here cannot be memorisation. '
                     'This panel carries the claim.'),
        },
        'chembl_weak': {
            'smiles': weak_s,
            'note': (f'ChEMBL BACE1 compounds measured at pActivity < '
                     f'{WEAK_PACT} and absent from every split. Same assays '
                     'and same programmes as the actives but not potent, so '
                     'this panel separates "moved toward BACE1 actives" from '
                     '"moved toward anything anyone tested on BACE1".'),
        },
    }


def load_cohorts(sources):
    out = {}
    for arm, runs in ARMS.items():
        pooled, seen, per_seed = [], set(), {}
        for seed, path in runs:
            p = Path(path)
            if not p.exists():
                print(f'  SKIP missing {path}', file=sys.stderr)
                continue
            sources[f'{arm}_seed{seed}'] = {'path': path, 'sha256': file_hash(p)}
            df = pd.read_csv(p, keep_default_na=False)
            col = ('canonical_smiles' if 'canonical_smiles' in df.columns
                   else 'extracted_smiles')
            n_new = 0
            for smi in df[col].astype(str):
                if not smi or smi == 'nan':
                    continue
                c = canon(smi)
                if c is None or c in seen:
                    continue
                seen.add(c)
                pooled.append({'smiles': c, 'seed': seed})
                n_new += 1
            per_seed[seed] = {'attempts': int(len(df)), 'new_unique': n_new}
        out[arm] = {'molecules': pooled, 'per_seed': per_seed}
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='bace1_milestone2/bace1_train.csv')
    ap.add_argument('--test', default='bace1_milestone2/bace1_test.csv')
    ap.add_argument('--val', default='bace1_milestone2/bace1_val.csv')
    ap.add_argument('--clean-all', default='bace1_clean_all.csv')
    ap.add_argument('--outdir', default='bace1_tanimoto_chembl')
    ap.add_argument('--sample-n', type=int, default=200,
                    help='molecules sampled per arm for the primary report')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sources = {}

    print('loading ChEMBL reference panels ...', file=sys.stderr)
    refs = load_references(args, sources)
    for name, d in refs.items():
        d['fps'], d['kept'], d['bad'] = fps_from_smiles(d['smiles'])
        print(f'  {name}: {len(d["kept"])} molecules '
              f'({d["bad"]} unparseable)', file=sys.stderr)

    print('loading generated cohorts ...', file=sys.stderr)
    cohorts = load_cohorts(sources)

    rng = random.Random(args.seed)
    queries = {}

    for arm, d in cohorts.items():
        mols = d['molecules']
        full = [m['smiles'] for m in mols]
        if len(full) > args.sample_n:
            pick = sorted(rng.sample(range(len(full)), args.sample_n))
        else:
            pick = list(range(len(full)))
        queries[f'{arm}_sample'] = {
            'smiles': [full[i] for i in pick],
            'seeds': [mols[i]['seed'] for i in pick],
            'role': (f'{arm} DrugGPT, {len(pick)} molecules sampled at random '
                     f'(seed {args.seed}) from the pooled unique pre-screen '
                     'output of generation seeds 42/43/44. Primary cohort, '
                     'n as requested.'),
        }
        queries[f'{arm}_full'] = {
            'smiles': full,
            'seeds': [m['seed'] for m in mols],
            'role': (f'{arm} DrugGPT, all {len(full)} pooled unique '
                     'pre-screen molecules. Confirmation that the sampled '
                     'result is not a draw artefact.'),
        }

    queries['chembl_heldout_actives'] = {
        'smiles': refs['chembl_heldout']['kept'],
        'seeds': [None] * len(refs['chembl_heldout']['kept']),
        'role': ('Held-out real ChEMBL BACE1 actives used as a QUERY. '
                 'Positive control that fixes the scale: this is what '
                 'genuine human-discovered BACE1 chemistry scores against '
                 'these panels.'),
    }

    # ------------------------------------------------- per-molecule matrix
    print('computing Tanimoto ...', file=sys.stderr)
    rows = []
    for qname, q in queries.items():
        qfps, qkept, qbad = fps_from_smiles(q['smiles'])
        q['n_scored'] = len(qkept)
        q['n_unparseable'] = qbad
        keep_seeds = [s for s, smi in zip(q['seeds'], q['smiles'])
                      if Chem.MolFromSmiles(smi) is not None]
        per = {'query': qname, 'smiles': qkept, 'seed': keep_seeds}
        for rname, r in refs.items():
            # a query that IS the reference pool must be scored leave-one-out
            loo = (qname == 'chembl_heldout_actives' and rname == 'chembl_heldout')
            mx, mk, _ = max_and_topk(qfps, r['fps'], exclude_identical=loo)
            per[f'maxT_{rname}'] = mx
            per[f'top{TOPK}T_{rname}'] = mk
            q.setdefault('loo', {})[rname] = loo
        per['specificity_heldout_minus_weak'] = (
            per['maxT_chembl_heldout'] - per['maxT_chembl_weak'])
        # Pre-screen output has NOT passed the novelty filter, so some rows are
        # verbatim training molecules. They are legitimate raw-generator output
        # and the pipeline removes them downstream, but they pin maxT_train at
        # 1.0 and would flatter whichever arm regurgitates more. Flagged here so
        # the sensitivity analysis below can drop them.
        train_set = set(refs['chembl_train']['kept'])
        per['in_chembl_train'] = [s in train_set for s in qkept]
        q['_per'] = per
        rows.append(pd.DataFrame(per))

    permol = pd.concat(rows, ignore_index=True)
    permol_path = outdir / 'per_molecule_tanimoto.csv'
    permol.round(5).to_csv(permol_path, index=False)

    METRICS = ([f'maxT_{r}' for r in refs] + [f'top{TOPK}T_{r}' for r in refs]
               + ['specificity_heldout_minus_weak'])

    # ------------------------------------------------- distributions
    distributions = {}
    for qname, q in queries.items():
        per = q['_per']
        distributions[qname] = {
            'role': q['role'],
            'n_scored': q['n_scored'],
            'n_unparseable': q['n_unparseable'],
            'leave_one_out_against': [k for k, v in q.get('loo', {}).items() if v],
            'metrics': {m: describe(per[m]) for m in METRICS},
            'histograms': {m: histogram(per[m],
                                        lo=-1.0 if m.startswith('specificity') else 0.0)
                           for m in METRICS},
        }

    # ------------------------------------------------- contrasts
    CONTRASTS = [
        ('pretrained_sample', 'lora_sample',
         'PRIMARY. n=200 per arm, as requested. Pretrained vs LoRA is the '
         'only single-variable contrast in this study: same base model, same '
         'prompt, same decoding, same seeds, adapter present or absent.'),
        ('pretrained_full', 'lora_full',
         'Same contrast on every pooled unique molecule. Confirms the n=200 '
         'result; the p values are not comparable to the n=200 ones because '
         'n differs by more than an order of magnitude.'),
        ('lora_sample', 'chembl_heldout_actives',
         'LoRA output vs real held-out BACE1 actives. Not a hypothesis test '
         'of the study question. It reports the remaining gap between the '
         'adapted generator and genuine medicinal chemistry.'),
        ('pretrained_sample', 'chembl_heldout_actives',
         'Pretrained output vs real held-out BACE1 actives, for the same '
         'gap measured before adaptation.'),
    ]

    tests = []
    for a, b in [(c[0], c[1]) for c in CONTRASTS]:
        for m in METRICS:
            xa = queries[a]['_per'][m]
            xb = queries[b]['_per'][m]
            u, p, auc = mann_whitney(xa, xb)
            d, pks = ks_two_sample(xa, xb)
            tests.append({
                'contrast': f'{a}_vs_{b}', 'metric': m,
                'median_a': round(float(np.median(xa)), 4),
                'median_b': round(float(np.median(xb)), 4),
                'median_shift': round(float(np.median(xb) - np.median(xa)), 4),
                'mann_whitney_p': p,
                'auc_b_over_a': round(float(1.0 - auc), 4),
                'ks_D': round(float(d), 4), 'ks_p': pks,
                'smd_b_minus_a': round(smd(xa, xb), 4),
            })

    qs_mw = benjamini_hochberg([t['mann_whitney_p'] for t in tests])
    qs_ks = benjamini_hochberg([t['ks_p'] for t in tests])
    for t, qm, qk in zip(tests, qs_mw, qs_ks):
        t['mann_whitney_p'] = float(f'{t["mann_whitney_p"]:.3e}')
        t['mann_whitney_q'] = float(f'{qm:.3e}')
        t['ks_p'] = float(f'{t["ks_p"]:.3e}')
        t['ks_q'] = float(f'{qk:.3e}')

    pd.DataFrame(tests).to_csv(outdir / 'contrast_tests.csv', index=False)

    # ------------------------------------------------- sensitivity analysis
    # Re-run the primary contrast on novel molecules only. Pre-screen output
    # contains verbatim training molecules in both arms; if the LoRA shift were
    # really regurgitation, removing them would collapse it.
    sens = {'_why': (
        'Pre-screen output has not passed the novelty filter, so both arms '
        'contain verbatim training molecules (these are removed downstream by '
        'select_bace1_novel_500.py). Those rows pin maxT_chembl_train at 1.0. '
        'This block repeats the full-cohort contrast after dropping every '
        'molecule present in the training set. If the LoRA similarity shift '
        'were regurgitation of training data, it would collapse here.')}
    a_per = pd.DataFrame({k: v for k, v in queries['pretrained_full']['_per'].items()
                          if k != 'query'})
    b_per = pd.DataFrame({k: v for k, v in queries['lora_full']['_per'].items()
                          if k != 'query'})
    for arm, dfp in [('pretrained', a_per), ('lora', b_per)]:
        sens[f'{arm}_train_duplicates'] = {
            'n_total': int(len(dfp)),
            'n_verbatim_training_molecules': int(dfp['in_chembl_train'].sum()),
            'fraction': round(float(dfp['in_chembl_train'].mean()), 4),
        }
    an = a_per[~a_per['in_chembl_train']]
    bn = b_per[~b_per['in_chembl_train']]
    sens['novel_only_contrast'] = {'n_pretrained': int(len(an)), 'n_lora': int(len(bn))}
    sens_tests = []
    for m in METRICS:
        _, p, auc = mann_whitney(an[m], bn[m])
        sens_tests.append({
            'metric': m,
            'median_pretrained': round(float(an[m].median()), 4),
            'median_lora': round(float(bn[m].median()), 4),
            'smd_lora_minus_pretrained': round(smd(an[m], bn[m]), 4),
            'auc_lora_over_pretrained': round(float(1.0 - auc), 4),
            'mann_whitney_p': p,
        })
    for t, qv in zip(sens_tests, benjamini_hochberg([t['mann_whitney_p'] for t in sens_tests])):
        t['mann_whitney_p'] = float(f'{t["mann_whitney_p"]:.3e}')
        t['mann_whitney_q'] = float(f'{qv:.3e}')
    sens['novel_only_contrast']['tests'] = sens_tests
    sens['_note_on_multiplicity'] = (
        'These q values are corrected within this sensitivity family only, '
        'separately from the main `tests` block, because the two families '
        'answer different questions on overlapping data.')

    # ------------------------------------------------- internal diversity
    diversity = {}
    for qname in ['pretrained_sample', 'lora_sample',
                  'pretrained_full', 'lora_full', 'chembl_heldout_actives']:
        fps, _, _ = fps_from_smiles(queries[qname]['smiles'])
        mp, n_used = mean_pairwise(fps, seed=args.seed)
        diversity[qname] = {
            'mean_pairwise_tanimoto': round(float(mp), 4),
            'n_used': n_used,
            'subsampled': n_used < len(fps),
        }
    diversity['_how_to_read'] = (
        'Mean pairwise Tanimoto inside a cohort. HIGHER means the cohort is '
        'more self-similar, i.e. less diverse. Read it together with the '
        'similarity-to-ChEMBL numbers: a cohort can move toward the target '
        'chemotype by genuinely learning it, or by collapsing onto a few '
        'scaffolds, and only this number tells the two apart.')

    # ------------------------------------------------- per-seed replication
    replication = {}
    for arm in ARMS:
        per = queries[f'{arm}_full']['_per']
        df = pd.DataFrame({'seed': per['seed'],
                           'maxT_heldout': per['maxT_chembl_heldout'],
                           'maxT_train': per['maxT_chembl_train'],
                           'spec': per['specificity_heldout_minus_weak']})
        replication[arm] = {
            s: {'n': int(len(g)),
                'median_maxT_chembl_heldout': round(float(g.maxT_heldout.median()), 4),
                'median_maxT_chembl_train': round(float(g.maxT_train.median()), 4),
                'median_specificity': round(float(g.spec.median()), 4)}
            for s, g in df.groupby('seed')
        }
    replication['_how_to_read'] = (
        'Each generation seed scored separately on the pooled-unique '
        'molecules it contributed. The arms must separate in every seed; a '
        'result visible only in the pool would be a pooling artefact.')

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(Path(__file__)),
        'design': {
            'question': ('Did LoRA fine-tuning move DrugGPT output closer to '
                         'ChEMBL BACE1 chemical space, and is the move '
                         'specific to potent BACE1 chemistry?'),
            'fingerprint': 'Morgan radius 2, 2048 bits (ECFP4), binary',
            'fingerprint_caveat': (
                'ECFP4 ignores stereochemistry. Deliberate: the arms differ '
                'strongly in stereochemical specification (22.4% vs 47.2% '
                'underspecified), and a stereo-aware fingerprint would let '
                'that one known difference contaminate every similarity '
                'number reported here.'),
            'cohort_stage': (
                'Pre-screen generation output, not selected_500. The '
                'selection step imposes identical MW/logP/TPSA/HBD windows '
                'on both arms, which would partly erase the difference being '
                'measured. See POLICY.md section 3.3.'),
            'primary_n': args.sample_n,
            'sampling_seed': args.seed,
            'why_three_panels': {k: v['note'] for k, v in refs.items()},
            'specificity_metric': (
                'maxT(chembl_heldout) - maxT(chembl_weak), per molecule. '
                'Positive means the molecule resembles potent BACE1 chemistry '
                'more than it resembles weak compounds from the same '
                'programmes. This is the only metric here that distinguishes '
                'learning the active chemotype from drifting toward BACE1 '
                'literature space in general.'),
            'topk': TOPK,
        },
        'reference_panels': {
            k: {'n_molecules': len(v['kept']),
                'n_unparseable': v['bad'],
                'note': v['note']}
            for k, v in refs.items()
        },
        'cohort_provenance': {
            arm: {'pooled_unique_molecules': len(d['molecules']),
                  'per_seed': d['per_seed']}
            for arm, d in cohorts.items()
        },
        'distributions': distributions,
        'contrasts': {c[0] + '_vs_' + c[1]: c[2] for c in CONTRASTS},
        'tests': tests,
        'internal_diversity': diversity,
        'sensitivity_excluding_train_duplicates': sens,
        'per_seed_replication': replication,
        'multiplicity': (
            f'{len(tests)} Mann-Whitney and {len(tests)} KS tests, '
            'Benjamini-Hochberg corrected within each family across every '
            'contrast and metric in this report. Quote q, not p.'),
        'limitations': [
            'Descriptive. Says nothing about binding, potency or pose.',
            'The chembl_weak panel is BACE1-tested-and-weak, not a decoy set '
            'matched on physicochemical properties. Actives and weak '
            'compounds from the same medicinal-chemistry series are often '
            'close analogues, so the specificity metric is conservative: it '
            'understates chemotype learning rather than overstating it.',
            'Max-Tanimoto to a pool grows with pool size. The three panels '
            'differ in size (2421 / 606 / 1956), so compare arms WITHIN a '
            'panel and never one panel against another.',
            'ECFP4 Tanimoto is a 2D substructure measure. Two molecules with '
            'the same scaffold and different stereochemistry are identical '
            'to it, and a scaffold hop that preserves pharmacophore is '
            'invisible to it.',
            'Novelty was established separately in nn_similarity_report.json; '
            'this report measures proximity to the chemotype, which is a '
            'different question and is expected to rise.',
        ],
        'artifacts': {
            'per_molecule_tanimoto.csv': (
                'One row per scored molecule per query cohort, with max and '
                f'top-{TOPK} Tanimoto to each panel plus the specificity '
                'difference. This is the file to plot.'),
            'contrast_tests.csv': 'Flat table of every test in this report.',
        },
        'sources': sources,
    }

    rp = outdir / 'chembl_tanimoto_report.json'
    rp.write_text(json.dumps(report, indent=1, default=str))

    # ------------------------------------------------- console summary
    print('\n=== median maxT by cohort and panel ===', file=sys.stderr)
    hdr = f'{"cohort":26s}' + ''.join(f'{r:>18s}' for r in refs) + f'{"specificity":>14s}'
    print(hdr, file=sys.stderr)
    for qname in ['pretrained_sample', 'lora_sample', 'pretrained_full',
                  'lora_full', 'chembl_heldout_actives']:
        per = queries[qname]['_per']
        line = f'{qname:26s}'
        for r in refs:
            line += f'{np.median(per[f"maxT_{r}"]):18.4f}'
        line += f'{np.median(per["specificity_heldout_minus_weak"]):14.4f}'
        print(line, file=sys.stderr)

    print('\n=== primary contrast (n=200/arm), BH q ===', file=sys.stderr)
    for t in tests:
        if t['contrast'] == 'pretrained_sample_vs_lora_sample':
            print(f'  {t["metric"]:36s} {t["median_a"]:7.4f} -> '
                  f'{t["median_b"]:7.4f}  SMD {t["smd_b_minus_a"]:+6.3f}  '
                  f'q={t["mann_whitney_q"]:.2e}', file=sys.stderr)

    print('\n=== internal diversity (higher = less diverse) ===', file=sys.stderr)
    for k, v in diversity.items():
        if not k.startswith('_'):
            print(f'  {k:26s} {v["mean_pairwise_tanimoto"]:.4f} '
                  f'(n={v["n_used"]})', file=sys.stderr)

    print(f'\nwrote {rp}', file=sys.stderr)
    print(f'wrote {permol_path}', file=sys.stderr)


if __name__ == '__main__':
    main()
