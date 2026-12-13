#!/usr/bin/env python3
"""Milestone 5: controlled, post-hoc comparison of baseline and LoRA DrugGPT.

Inputs are Milestone 3/4 generation CSVs and the frozen Milestone 2 split files.
No training, docking, potency prediction or experimental-activity claims.

Usage:
  python compare_bace1_milestone5.py \
    --baseline bace1_milestone3/baseline_generated.csv \
    --lora bace1_milestone4_generation/adapted_generated.csv \
    --data-dir bace1_milestone2 \
    --outdir bace1_milestone5

Dependencies: pandas, numpy, rdkit
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.error')

CRITICAL_SETTINGS = (
    'model','protein_sha256','prompt_template','n_attempts','seed',
    'max_new_tokens','max_heavy_atoms','temperature','top_k','top_p'
)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype={'canonical_smiles': 'string', 'scaffold': 'string'}, low_memory=False)


def verify_protocols(baseline, lora):
    files = (baseline.parent / 'generation_protocol.json', lora.parent / 'generation_protocol.json')
    if not all(p.exists() for p in files):
        return {'status':'not_verified','reason':'generation_protocol.json missing from one or both output folders'}
    params = [json.loads(p.read_text()) for p in files]
    differences = {k: [v.get(k) for v in params] for k in CRITICAL_SETTINGS if params[0].get(k) != params[1].get(k)}
    if differences:
        raise ValueError('Generation settings differ, so a direct comparison is not controlled:\n' + json.dumps(differences, indent=2))
    return {'status':'verified','compared_settings': {k:params[0].get(k) for k in CRITICAL_SETTINGS}}


def load_reference(data_dir):
    smi, scaffold, frames = {}, {}, {}
    for part in ('train', 'val', 'test'):
        df = load_csv(data_dir / f'bace1_{part}.csv')
        for col in ('canonical_smiles', 'scaffold'):
            if col not in df:
                raise ValueError(f'Missing {col} from {part} split')
        df = df.dropna(subset=['canonical_smiles', 'scaffold']).copy()
        df['canonical_smiles'] = df['canonical_smiles'].str.strip()
        df['scaffold'] = df['scaffold'].str.strip()
        frames[part] = df
        smi[part] = set(df['canonical_smiles'])
        scaffold[part] = set(df['scaffold'])
    for a,b in (('train','val'),('train','test'),('val','test')):
        if smi[a] & smi[b] or scaffold[a] & scaffold[b]:
            raise ValueError(f'Split leakage: {a} and {b}')
    return smi, scaffold, frames


def mol_and_desc(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return mol, {
        'molecular_weight': float(Descriptors.MolWt(mol)),
        'logp': float(Crippen.MolLogP(mol)),
        'tpsa': float(rdMolDescriptors.CalcTPSA(mol)),
        'hbd': int(Lipinski.NumHDonors(mol)),
        'hba': int(Lipinski.NumHAcceptors(mol)),
        'rotatable_bonds': int(Lipinski.NumRotatableBonds(mol)),
        'heavy_atoms': int(mol.GetNumHeavyAtoms()),
    }


def sample_internal_diversity(fps, cap=300, seed=42):
    if len(fps) < 2:
        return None
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(fps), size=min(cap, len(fps)), replace=False)
    points = [fps[int(x)] for x in chosen]
    distances = []
    for i in range(1, len(points)):
        distances.extend(1.0 - s for s in DataStructs.BulkTanimotoSimilarity(points[i], points[:i]))
    return float(np.mean(distances))


def percent(x, n):
    return round(100.0 * float(x)/int(n), 4) if n else None


def describe_rows(label, file_path, all_known, all_scaffolds, train_fps, generator):
    df = load_csv(file_path)
    required = {'generation_id','status','canonical_smiles','scaffold'}
    if not required.issubset(df):
        raise ValueError(f'{file_path} lacks {required-set(df)}')
    if df.generation_id.duplicated().any():
        raise ValueError(f'Duplicate generation_id in {file_path}')
    n = len(df)
    valid = df[(df['status'] == 'ok') & df['canonical_smiles'].notna()].copy()
    valid['canonical_smiles'] = valid['canonical_smiles'].astype(str).str.strip()
    valid = valid[valid.canonical_smiles.ne('')]
    unique = valid.drop_duplicates('canonical_smiles').copy()
    unique['novel_to_all_m2_recomputed'] = ~unique.canonical_smiles.isin(set.union(*all_known.values()))
    unique['scaffold_new_to_m2'] = ~unique.scaffold.isin(all_scaffolds)
    novel = unique[unique['novel_to_all_m2_recomputed']].copy()
    novel['model'] = label

    rows, fps = [], []
    for r in novel.itertuples(index=False):
        mol, props = mol_and_desc(r.canonical_smiles)
        if mol is None:
            raise ValueError(f'Unexpected unparsable canonical_smiles in {file_path}: {r.canonical_smiles}')
        fp = generator.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        props['nearest_train_tanimoto'] = max(sims) if sims else None
        props.update({
            'model': label, 'generation_id': int(r.generation_id),
            'canonical_smiles': r.canonical_smiles,
            'scaffold': str(r.scaffold),
            'scaffold_new_to_m2': bool(r.scaffold_new_to_m2),
        })
        rows.append(props)
        fps.append(fp)
    novel_features = pd.DataFrame(rows)
    generated_scaffolds = set(unique.scaffold.dropna().astype(str))
    novel_scaffolds = set(novel.scaffold.dropna().astype(str))
    attempts_with_endmarker = None
    invalid_with_endmarker = None
    if 'raw_continuation' in df:
        eos = df['raw_continuation'].fillna('').astype(str).str.contains('<|endoftext|>', regex=False)
        attempts_with_endmarker = int(eos.sum())
        invalid_with_endmarker = int((eos & df['status'].ne('ok')).sum())

    metrics = {
        'attempts':n, 'valid_count':len(valid), 'valid_fraction': round(len(valid)/n,6),
        'unique_valid_count':len(unique), 'unique_valid_per_attempt_pct':percent(len(unique),n),
        'uniqueness_among_valid_pct':percent(len(unique),len(valid)),
        'unique_novel_count':len(novel), 'novel_valid_per_attempt_pct':percent(len(novel),n),
        'novelty_among_unique_valid_pct':percent(len(novel),len(unique)),
        'unique_valid_scaffolds':len(generated_scaffolds),
        'novel_molecule_scaffolds':len(novel_scaffolds),
        'new_scaffolds_relative_to_m2': len(novel_scaffolds - all_scaffolds),
        'novel_with_new_scaffold_count':int(novel['scaffold_new_to_m2'].sum()),
        'invalid_count':int(n-len(valid)),
        'seen_in_train_unique':int(unique.canonical_smiles.isin(all_known['train']).sum()),
        'seen_in_val_unique':int(unique.canonical_smiles.isin(all_known['val']).sum()),
        'seen_in_test_unique':int(unique.canonical_smiles.isin(all_known['test']).sum()),
        'generation_with_eos_count':attempts_with_endmarker,
        'invalid_with_eos_count':invalid_with_endmarker,
        'internal_diversity_novel_sampled':sample_internal_diversity(fps),
    }
    if 'passes_heavy_atom_limit' in unique:
        metrics['unique_valid_within_heavy_atom_limit'] = int(unique['passes_heavy_atom_limit'].astype(str).str.lower().isin(['true','1']).sum())
    for prop in ('molecular_weight','logp','tpsa','hbd','hba','rotatable_bonds','nearest_train_tanimoto'):
        if not novel_features.empty:
            series = novel_features[prop].dropna()
            metrics[f'novel_{prop}_median'] = round(float(series.median()),4) if len(series) else None
            metrics[f'novel_{prop}_q10'] = round(float(series.quantile(.1)),4) if len(series) else None
            metrics[f'novel_{prop}_q90'] = round(float(series.quantile(.9)),4) if len(series) else None
        else:
            metrics[f'novel_{prop}_median'] = None
            metrics[f'novel_{prop}_q10'] = None
            metrics[f'novel_{prop}_q90'] = None
    if 'status' in df:
        metrics['invalid_status_counts'] = df[df.status.ne('ok')]['status'].value_counts().to_dict()
    return metrics, novel_features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, default=Path('bace1_milestone3/baseline_generated.csv'))
    p.add_argument('--lora', type=Path, default=Path('bace1_milestone4_generation/adapted_generated.csv'))
    p.add_argument('--data-dir', type=Path, default=Path('bace1_milestone2'))
    p.add_argument('--outdir', type=Path, default=Path('bace1_milestone5'))
    p.add_argument('--skip-protocol-check', action='store_true', help='Only for debugging; do not report controlled comparisons without protocol matching')
    args = p.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    protocols = ({'status':'skipped_by_user'} if args.skip_protocol_check else verify_protocols(args.baseline,args.lora))
    smi, scaff, frames = load_reference(args.data_dir)
    all_smi = set.union(*smi.values())
    all_scaff = set.union(*scaff.values())
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train_fps = []
    for s in sorted(smi['train']):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError('Invalid training canonical_smiles: '+s)
        train_fps.append(generator.GetFingerprint(mol))

    report = {'protocol_check':protocols, 'rdkit_version':rdBase.rdkitVersion,
              'reference_split_counts':{k:len(v) for k,v in smi.items()},'models':{}}
    model_features = []
    for name,p in [('pretrained',args.baseline),('bace1_lora',args.lora)]:
        stats, features = describe_rows(name,p,smi,all_scaff,train_fps,generator)
        report['models'][name]=stats
        model_features.append(features)
        print(f"{name}: validity={stats['valid_fraction']*100:.2f}% unique={stats['unique_valid_count']} "
              f"novel={stats['unique_novel_count']} new scaffolds={stats['new_scaffolds_relative_to_m2']} "
              f"median train similarity={stats['novel_nearest_train_tanimoto_median']}")

    metric_keys = ['valid_fraction','unique_valid_per_attempt_pct','uniqueness_among_valid_pct',
                   'unique_novel_count','novel_valid_per_attempt_pct','novelty_among_unique_valid_pct',
                   'unique_valid_scaffolds','new_scaffolds_relative_to_m2',
                   'novel_with_new_scaffold_count','internal_diversity_novel_sampled',
                   'novel_molecular_weight_median','novel_logp_median','novel_tpsa_median',
                   'novel_nearest_train_tanimoto_median', 'seen_in_train_unique',
                   'seen_in_val_unique','seen_in_test_unique', 'invalid_count']
    comparison = []
    a,b = report['models']['pretrained'],report['models']['bace1_lora']
    for k in metric_keys:
        x,y = a.get(k), b.get(k)
        delta = round(y-x,6) if isinstance(x,(float,int)) and isinstance(y,(float,int)) else None
        comparison.append({'metric':k,'pretrained':x,'bace1_lora':y,'delta_lora_minus_pretrained':delta})
    pd.DataFrame(comparison).to_csv(args.outdir/'milestone5_comparison.csv', index=False)
    all_features = pd.concat(model_features, ignore_index=True)
    all_features.to_csv(args.outdir/'novel_molecule_descriptors.csv', index=False)
    # This is a characterization list, not a predicted potency ranking.
    lora_features = model_features[1]
    if not lora_features.empty:
        lora_features.sort_values(['scaffold_new_to_m2','nearest_train_tanimoto'],ascending=[False,False]).to_csv(
            args.outdir/'lora_novel_molecules_for_review.csv', index=False)
    else:
        pd.DataFrame(columns=all_features.columns).to_csv(args.outdir/'lora_novel_molecules_for_review.csv',index=False)
    report['interpretation_notes'] = [
        'Novelty is relative only to the frozen Milestone 2 reference split compounds.',
        'Tanimoto similarity to active training molecules is NOT a predicted BACE1 IC50.',
        'Novelty and scaffold metrics are not independent because sampled molecules can repeat.',
        'No empirical inhibitory activity, BBB penetration or selectivity has been established.',
        'Candidate output is for chemical inspection only, not an activity-validated shortlist.',
    ]
    (args.outdir/'milestone5_comparison.json').write_text(json.dumps(report,indent=2))
    print('Saved:',args.outdir/'milestone5_comparison.json')
    print('Saved:',args.outdir/'milestone5_comparison.csv')
    print('Saved:',args.outdir/'novel_molecule_descriptors.csv')
    print('Saved:',args.outdir/'lora_novel_molecules_for_review.csv')

if __name__ == '__main__':
    main()
