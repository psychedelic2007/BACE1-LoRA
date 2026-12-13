#!/usr/bin/env python3
"""BACE1 Milestone 3: reproducible pretrained DrugGPT baseline.

Implements the prompt from LIYUESEN/druggpt/drug_generator.py:
    <|startoftext|><P>{protein_sequence}<L>
No Ligand prompt, docking, SDF energy minimization, or test-set training.

Usage:
  python run_bace1_druggpt_baseline.py --data-dir bace1_milestone2 --outdir bace1_milestone3 --check-only
  python run_bace1_druggpt_baseline.py --data-dir bace1_milestone2 --outdir bace1_milestone3 --n 100 --batch-size 4
  python run_bace1_druggpt_baseline.py --data-dir bace1_milestone2 --outdir bace1_milestone3 --n 2000 --batch-size 8

Dependencies: pandas rdkit torch transformers>=4.44,<5. Optional: peft if --adapter specified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

VERSION = '1.0.0'
MODEL = 'liyuesen/druggpt'
UNIPROT = 'P56817'
BACE1_CANONICAL = (
    'MAQALPWLLLWMGAGVLPAHGTQHGIRLPLRSGLGGAPLGLRLPRETDEEPEEPGRRGSF'
    'VEMVDNLRGKSGQGYYVEMTVGSPPQTLNILVDTGSSNFAVGAAPHPFLHRYYQRQLSST'
    'YRDLRKGVYVPYTQGKWEGELGTDLVSIPHGPNVTVRANIAAITESDKFFINGSNWEGIL'
    'GLAYAEIARPDDSLEPFFDSLVKQTHVPNLFSLQLCGAGFPLNQSEVLASVGGSMIIGGI'
    'DHSLYTGSLWYTPIRREWYYEVIIVRVEINGQDLKMDCKEYNYDKSIVDSGTTNLRLPKK'
    'VFEAAVKSIKAASSTEKFPDGFWLGEQLVCWQAGTTPWNIFPVISLYLMGEVTNQSFRIT'
    'ILPQQYLRPVEDVATSQDDCYKFAISQSSTGTVMGAVIMEGFYVVFDRARKRIGFAVSAC'
    'HVHDEFRTAAVEGPFVTLDMEDCGYNIPQTDESTLMTIAYVMAAICALFMLPLCLMVCQW'
    'RCLRCLRQQHDDFADDISLLK'
)


def sha256_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def get_protein(fasta):
    if fasta is None:
        if len(BACE1_CANONICAL) != 501:
            raise RuntimeError('Embedded BACE1 sequence is not 501 residues.')
        return BACE1_CANONICAL, 'UniProt:P56817 canonical isoform 1'
    seq = ''.join(x.strip() for x in Path(fasta).read_text().splitlines()
                  if x.strip() and not x.startswith('>')).upper()
    if not re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWY]+', seq):
        raise ValueError('FASTA includes empty sequence or non-canonical residue symbols.')
    return seq, f'file:{Path(fasta).resolve()}'


def strict_standardize(s):
    try:
        if not isinstance(s, str) or not s.strip():
            return '', 'empty', 0, ''
        if any(c.isspace() for c in s):
            return '', 'whitespace_in_smiles', 0, ''
        m = Chem.MolFromSmiles(s)
        if m is None:
            return '', 'invalid_smiles', 0, ''
        if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
            return '', 'no_carbon', 0, ''
        organic = sum(any(a.GetAtomicNum() == 6 for a in frag.GetAtoms())
                      and frag.GetNumHeavyAtoms() >= 5
                      for frag in Chem.GetMolFrags(m, asMols=True))
        if organic > 1:
            return '', 'multiple_large_organic_fragments', 0, ''
        m = rdMolStandardize.Cleanup(m)
        m = rdMolStandardize.FragmentParent(m)
        m = rdMolStandardize.Uncharger().uncharge(m)
        Chem.SanitizeMol(m)
        s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        sc = MurckoScaffold.GetScaffoldForMol(m)
        scaff = (Chem.MolToSmiles(sc, canonical=True, isomericSmiles=True)
                 if sc.GetNumHeavyAtoms() else 'ACYCLIC:' + s)
        return s, 'ok', m.GetNumHeavyAtoms(), scaff
    except Exception:
        return '', 'rdkit_standardization_error', 0, ''


def read_splits(data_dir):
    frames = {}
    for name in ('train', 'val', 'test'):
        p = data_dir / f'bace1_{name}.csv'
        if not p.is_file():
            raise FileNotFoundError(f'Expected Milestone 2 split: {p}')
        df = pd.read_csv(p, dtype={'canonical_smiles': 'string'}, low_memory=False)
        required = {'canonical_smiles', 'scaffold'}
        if not required.issubset(df.columns):
            raise ValueError(f'{p} missing {required - set(df.columns)}')
        if df['canonical_smiles'].isna().any() or df['scaffold'].isna().any():
            raise ValueError(f'{p} has missing canonical_smiles or scaffold')
        frames[name] = df
    smi = {k: set(v['canonical_smiles'].astype(str)) for k, v in frames.items()}
    scaff = {k: set(v['scaffold'].astype(str)) for k, v in frames.items()}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if smi[a] & smi[b]:
            raise ValueError(f'Molecule leakage between {a} and {b}: {len(smi[a] & smi[b])}')
        if scaff[a] & scaff[b]:
            raise ValueError(f'Scaffold leakage between {a} and {b}: {len(scaff[a] & scaff[b])}')
    info = {'rows': {k: int(len(v)) for k, v in frames.items()},
            'unique_smiles': {k: len(v) for k, v in smi.items()},
            'scaffolds': {k: len(v) for k, v in scaff.items()},
            'molecule_overlap': 0, 'scaffold_overlap': 0}
    return smi, info


def extract_raw(smiles_continuation):
    # Unlike the original pipeline's SDF filter, retain every raw generation
    # so validity and novelty denominators are measurable and reproducible.
    s = smiles_continuation
    for end in ['<|endoftext|>', '<|startoftext|>', '<P>', '<L>', '</s>']:
        s = s.split(end, 1)[0]
    return s.strip()


def select_device(torch, requested):
    if requested != 'auto':
        if requested == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=Path('bace1_milestone2'))
    ap.add_argument('--outdir', type=Path, default=Path('bace1_milestone3'))
    ap.add_argument('--fasta', type=Path, default=None,
                    help='Optional exact sequence (default: canonical human BACE1 P56817)')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--adapter', default=None, help='Optional PEFT LoRA adapter for later same-protocol comparison')
    ap.add_argument('--n', type=int, default=2000, help='Raw generation attempts (not count of valid unique structures)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=160)
    ap.add_argument('--max-heavy-atoms', type=int, default=55)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=9)
    ap.add_argument('--top-p', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')
    ap.add_argument('--check-only', action='store_true', help='Validate dataset and FASTA, no model download')
    args = ap.parse_args()
    if args.n < 1 or args.batch_size < 1 or args.max_new_tokens < 1:
        ap.error('--n, --batch-size and --max-new-tokens must be positive')
    if not 0 < args.top_p <= 1 or args.temperature <= 0 or args.top_k < 0:
        ap.error('Invalid sampling parameters')
    args.outdir.mkdir(parents=True, exist_ok=True)
    Chem.rdBase.DisableLog('rdApp.error')
    known, split_info = read_splits(args.data_dir)
    sequence, sequence_source = get_protein(args.fasta)
    (args.outdir / 'bace1_sequence.fasta').write_text(
        f'>BACE1_HUMAN|{UNIPROT}|{sequence_source}\n' +
        '\n'.join(sequence[i:i+60] for i in range(0, len(sequence), 60)) + '\n')
    context = {'script_version': VERSION,
               'created_utc': datetime.now(timezone.utc).isoformat(),
               'data_dir': str(args.data_dir.resolve()), 'split_integrity': split_info,
               'bace1_protein_source': sequence_source, 'protein_length_aa': len(sequence),
               'protein_sha256': sha256_text(sequence),
               'prompt_template': '<|startoftext|><P>{protein_sequence}<L>',
               'model': args.model, 'adapter': args.adapter,
               'n_attempts': args.n, 'seed': args.seed,
               'batch_size': args.batch_size, 'max_new_tokens': args.max_new_tokens,
               'temperature': args.temperature, 'top_k': args.top_k, 'top_p': args.top_p,
               'max_heavy_atoms': args.max_heavy_atoms,
               'rdkit_version': rdBase.rdkitVersion,
               'python_version': platform.python_version()}
    if args.check_only:
        (args.outdir / 'milestone3_dataset_check.json').write_text(json.dumps(context, indent=2))
        print('Dataset split integrity: PASS')
        print('BACE1 sequence:', sequence_source, len(sequence), 'aa')
        print('Train / val / test:', split_info['rows'])
        print('Saved:', args.outdir / 'milestone3_dataset_check.json')
        return
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        raise SystemExit('Missing torch/transformers. Run: pip install "transformers>=4.44,<5" torch') from e
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = select_device(torch, args.device)
    print('Loading pretrained DrugGPT checkpoint:', args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=False)
    if args.adapter:
        try:
            from peft import PeftModel
        except ImportError as e:
            raise SystemExit('To load --adapter, run pip install peft') from e
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device)
    model.eval()
    prompt = '<|startoftext|><P>' + sequence + '<L>'
    input_ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    n_ctx = getattr(model.config, 'n_positions', None) or getattr(model.config, 'max_position_embeddings', 1024)
    if input_ids.shape[1] + args.max_new_tokens > n_ctx:
        raise ValueError(f'Prompt uses {input_ids.shape[1]} tokens; max_new_tokens={args.max_new_tokens}; '
                         f'model context={n_ctx}. Reduce --max-new-tokens or use --fasta with same sequence '
                         f'for both baseline and adapted models.')
    if tokenizer.eos_token_id is None:
        raise RuntimeError('Tokenizer has no eos_token_id; inspect model configuration first')
    context.update({'torch_version': torch.__version__,
                    'transformers_version': transformers.__version__,
                    'device': device, 'prompt_token_count': int(input_ids.shape[1]),
                    'model_context_length': int(n_ctx),
                    'model_commit_hash': getattr(model.config, '_commit_hash', None)})
    (args.outdir / 'generation_protocol.json').write_text(json.dumps(context, indent=2))
    print('Device:', device, '| prompt length:', input_ids.shape[1], '| attempts:', args.n)
    output_csv = args.outdir / ('adapted_generated.csv' if args.adapter else 'baseline_generated.csv')
    columns = ['generation_id', 'raw_continuation', 'extracted_smiles', 'canonical_smiles',
               'status', 'heavy_atoms', 'scaffold', 'passes_heavy_atom_limit',
               'seen_in_train', 'seen_in_validation', 'seen_in_test', 'novel_to_all_m2']
    accepted = []
    with output_csv.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for start in range(0, args.n, args.batch_size):
            batch_n = min(args.batch_size, args.n - start)
            with torch.inference_mode():
                outputs = model.generate(
                    input_ids, do_sample=True, num_return_sequences=batch_n,
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                    top_k=args.top_k, top_p=args.top_p,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    attention_mask=torch.ones_like(input_ids),
                )
            for i, ids in enumerate(outputs):
                cont = tokenizer.decode(ids[input_ids.shape[1]:],
                                        skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
                extracted = extract_raw(cont)
                canon, status, nheavy, scaff = strict_standardize(extracted)
                row = {'generation_id': start + i + 1,
                       'raw_continuation': cont, 'extracted_smiles': extracted,
                       'canonical_smiles': canon, 'status': status,
                       'heavy_atoms': nheavy, 'scaffold': scaff,
                       'passes_heavy_atom_limit': bool(status == 'ok' and nheavy <= args.max_heavy_atoms),
                       'seen_in_train': bool(canon and canon in known['train']),
                       'seen_in_validation': bool(canon and canon in known['val']),
                       'seen_in_test': bool(canon and canon in known['test']),
                       'novel_to_all_m2': bool(canon and not any(canon in known[s] for s in known))}
                writer.writerow(row)
                accepted.append(row)
            fh.flush()
            print(f'Generated {min(start+batch_n,args.n)}/{args.n} raw samples', flush=True)
    n_valid = sum(r['status'] == 'ok' for r in accepted)
    chem = [r for r in accepted if r['status'] == 'ok']
    unique = {r['canonical_smiles'] for r in chem}
    novel = {r['canonical_smiles'] for r in chem if r['novel_to_all_m2']}
    unique_in_limit = {r['canonical_smiles'] for r in chem if r['passes_heavy_atom_limit']}
    summary = {
        'checkpoint': args.model, 'adapter': args.adapter, 'n_attempts': args.n,
        'valid_count': n_valid, 'valid_fraction': n_valid / args.n,
        'unique_valid_count': len(unique),
        'unique_fraction_among_valid': len(unique)/n_valid if n_valid else None,
        'unique_novel_to_all_m2_count': len(novel),
        'novel_fraction_among_unique_valid': len(novel)/len(unique) if unique else None,
        'unique_valid_within_heavy_atom_limit': len(unique_in_limit),
        'seen_in_train_unique': len(unique & known['train']),
        'seen_in_val_unique': len(unique & known['val']),
        'seen_in_test_unique': len(unique & known['test']),
        'invalid_reason_counts': dict(Counter(r['status'] for r in accepted if r['status'] != 'ok')),
        'note': 'Generation validity/novelty are computational proxies, not proof of BACE1 inhibition. '
                'Novelty is relative to the curated Milestone 2 compounds only. '
                'The same protocol must be reused for LoRA comparison.'}
    name = 'adapted_metrics.json' if args.adapter else 'baseline_metrics.json'
    (args.outdir / name).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print('Saved:', output_csv)
    print('Saved:', args.outdir / name)


if __name__ == '__main__':
    main()
