#!/usr/bin/env python3
"""Conservative, bounded completion workflow for BACE1 Milestone 1.

Run `prepare` to build a manageable review worklist plus an included-assay
spot-check template. Manually record decisions; then run `close` to merge
with existing overrides and apply an explicit, documented exclusion policy
for unresolved assays outside the selected review scope.

This is NOT an automated review of original assay publications.
No unresolved assay is automatically INCLUDED.

Requires: Python >=3.9, pandas.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

VALID = {
    'include_biochemical',
    'exclude_cellular',
    'exclude_dual_or_bace2',
    'exclude_binding',
    'exclude_in_vivo',
    'exclude_other',
    'exclude_ambiguous',
}
SOURCES = {'purified_enzyme', 'conditioned_medium', 'recombinant_unspecified', 'unspecified'}
SPOTCHECK = {'confirm_biochemical', 'withhold'}
OVERRIDE_COLS = ['Assay ChEMBL ID', 'manual_decision', 'manual_enzyme_source',
                 'manual_reason', 'reviewer', 'review_basis', 'evidence_reference']
BATCH_EXTRA = ['manual_decision', 'manual_enzyme_source', 'manual_reason',
               'reviewer', 'evidence_reference', 'endpoint_confirmed', 'verification_level']
SPOT_EXTRA = ['spotcheck_result', 'spotcheck_reason', 'spotcheck_reviewer',
              'evidence_reference', 'verification_level']


def read(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing file: {path}')
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig', sep=None, engine='python')


def tidy(s):
    return str(s).strip()


def assay_ids(df, name):
    col = 'Assay ChEMBL ID'
    if col not in df.columns:
        raise ValueError(f'{name} lacks column {col!r}')
    df[col] = df[col].map(lambda x: tidy(x).upper())
    if df[col].eq('').any() or df[col].duplicated().any():
        raise ValueError(f'{name}: IDs must be nonempty and unique')
    return df


def require_columns(df, cols, name):
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise ValueError(f'{name}: missing columns {absent}')


def assay_url(aid):
    return f'https://www.ebi.ac.uk/chembl/explore/assay/{aid}'


def is_mixed(row):
    desc = tidy(row.get('Assay Description', '')).lower()
    return row.get('m1_category', '') == 'bace2_context_review' or 'bace2' in desc or 'bace-2' in desc


def is_conflict(row):
    return 'conflict' in tidy(row.get('m1_category', '')).lower()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(args):
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    queue = assay_ids(read(args.queue), 'review queue')
    check = assay_ids(read(args.spotcheck), 'spotcheck')
    require_columns(queue, ['record_count', 'm1_review_priority', 'm1_category', 'Assay Description'], 'review queue')
    queue['record_count'] = pd.to_numeric(queue['record_count'], errors='raise').astype(int)
    high = queue.loc[queue['m1_review_priority'].str.upper() == 'HIGH'].copy()
    high = high.sort_values(['record_count', 'Assay ChEMBL ID'], ascending=[False, True])
    top = set(high.head(args.top).loc[:, 'Assay ChEMBL ID'])
    critical = set(high.loc[high.apply(lambda r: is_mixed(r) or is_conflict(r), axis=1), 'Assay ChEMBL ID'])
    select = top | critical
    batch = high.loc[high['Assay ChEMBL ID'].isin(select)].copy()
    batch['why_selected'] = batch.apply(
        lambda r: 'BACE1/BACE2 attribution' if is_mixed(r) else
        ('conflicting evidence' if is_conflict(r) else 'top by number of records'), axis=1)
    batch['ChEMBL_assay_url'] = batch['Assay ChEMBL ID'].map(assay_url)
    for col in BATCH_EXTRA:
        batch[col] = ''
    preferred = ['Assay ChEMBL ID', 'record_count', 'why_selected', 'm1_category',
                 'Assay Description', 'Assay Parameters', 'BAO Label', 'target_ids',
                 'endpoint_types', 'ChEMBL_assay_url'] + BATCH_EXTRA
    batch = batch[[x for x in preferred if x in batch.columns] +
                  [x for x in batch.columns if x not in preferred]]
    batch.to_csv(out / 'final_review_batch.csv', index=False)

    check['ChEMBL_assay_url'] = check['Assay ChEMBL ID'].map(assay_url)
    for col in SPOT_EXTRA:
        check[col] = ''
    cols = ['Assay ChEMBL ID', 'record_count', 'm1_method', 'Assay Description',
            'BAO Label', 'm1_reason', 'ChEMBL_assay_url'] + SPOT_EXTRA
    check = check[[x for x in cols if x in check.columns] +
                  [x for x in check.columns if x not in cols]]
    check.to_csv(out / 'spotcheck_batch.csv', index=False)

    summary = {
        'all_unresolved_assays': len(queue),
        'all_unresolved_records': int(queue.record_count.sum()),
        'high_priority_assays': len(high),
        'high_priority_records': int(high.record_count.sum()),
        'highest_volume_assays_requested': args.top,
        'selected_assays_for_review': len(batch),
        'selected_records_for_review': int(batch.record_count.sum()),
        'critical_assays_included_in_review': len(critical),
        'spotcheck_assays_to_review': len(check),
        'assays_remaining_outside_manual_batch': len(queue) - len(batch),
        'policy': 'Remaining unverified assays may be withheld with exclude_ambiguous; no automated inclusions.',
    }
    write_json(out / 'bounded_review_plan.json', summary)
    print('\nReview plan saved to:', out)
    for key, val in summary.items():
        print(f'  {key}: {val}')
    print('\nEdit final_review_batch.csv AND spotcheck_batch.csv before running close.')


def validate_manual_decision(row, kind):
    aid = row['Assay ChEMBL ID']
    decision = tidy(row.get('manual_decision', '')).lower()
    if decision not in VALID:
        raise ValueError(f'{kind}: {aid}: invalid/missing manual_decision {decision!r}')
    reason = tidy(row.get('manual_reason', ''))
    if len(reason) < 10:
        raise ValueError(f'{kind}: {aid}: manual_reason must be at least 10 characters')
    reviewer = tidy(row.get('reviewer', ''))
    if not reviewer:
        raise ValueError(f'{kind}: {aid}: reviewer must identify who assessed the evidence')
    source = tidy(row.get('manual_enzyme_source', '')).lower()
    evidence = tidy(row.get('evidence_reference', ''))
    endpoint = tidy(row.get('endpoint_confirmed', '')).lower()
    level = tidy(row.get('verification_level', '')).lower()
    if decision == 'include_biochemical':
        if source not in SOURCES:
            raise ValueError(f'{kind}: {aid}: included biochemical assay requires a valid enzyme source')
        if not evidence:
            raise ValueError(f'{kind}: {aid}: biochemical inclusion requires a protocol/ChEMBL/document reference')
        if level not in {'primary_protocol', 'assay_metadata'}:
            raise ValueError(f'{kind}: {aid}: use verification_level primary_protocol or assay_metadata')
        if level == 'assay_metadata' and is_mixed(row):
            raise ValueError(f'{kind}: {aid}: BACE2-containing protocols require primary_protocol for inclusion')
        if is_mixed(row) and endpoint != 'bace1_specific':
            raise ValueError(f'{kind}: {aid}: require endpoint_confirmed=bace1_specific for BACE2 context')
    return {
        'Assay ChEMBL ID': aid,
        'manual_decision': decision,
        'manual_enzyme_source': source if decision == 'include_biochemical' else '',
        'manual_reason': reason,
        'reviewer': reviewer,
        'review_basis': f'focused_review_{level or "unspecified"}',
        'evidence_reference': evidence,
    }


def close(args):
    if not args.exclude_unverified:
        raise ValueError('Closing remaining ambiguous assays requires explicit --exclude-unverified. '
                         'This is a scope policy, not a determination that assays are cellular.')
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    queue = assay_ids(read(args.queue), 'review queue')
    baseline = assay_ids(read(args.overrides), 'existing overrides')
    batch = assay_ids(read(args.worklist), 'review worklist')
    spots = assay_ids(read(args.spotcheck_batch), 'spotcheck batch')
    require_columns(baseline, OVERRIDE_COLS[:5], 'existing overrides')
    require_columns(batch, ['manual_decision', 'manual_reason', 'reviewer', 'verification_level'], 'review batch')
    require_columns(spots, SPOT_EXTRA, 'spotcheck batch')

    qs = set(queue['Assay ChEMBL ID'])
    if not set(batch['Assay ChEMBL ID']).issubset(qs):
        raise ValueError('A reviewed assay was not found in the current review queue. Did you use updated files?')
    high = queue.loc[queue['m1_review_priority'].str.upper() == 'HIGH'].copy()
    high['record_count'] = pd.to_numeric(high['record_count'], errors='raise')
    high = high.sort_values(['record_count', 'Assay ChEMBL ID'], ascending=[False, True])
    expected_batch = (set(high.head(args.top)['Assay ChEMBL ID']) |
                      set(high.loc[high.apply(lambda r: is_mixed(r) or is_conflict(r), axis=1), 'Assay ChEMBL ID']))
    if set(batch['Assay ChEMBL ID']) != expected_batch:
        raise ValueError('The worklist must contain all top-volume and critical assays selected by prepare; do not delete rows.')
    if len(spots) != args.expected_spotchecks:
        raise ValueError(f'Expected {args.expected_spotchecks} spot-check entries, got {len(spots)}. Do not delete rows.')
    # Retain ONLY previously populated decisions. Empty template rows are not decisions.
    base = baseline.loc[baseline['manual_decision'].str.strip().ne('')].copy()
    if set(base['Assay ChEMBL ID']) & qs:
        conflict_ids = sorted(set(base['Assay ChEMBL ID']) & qs)
        raise ValueError(f'Existing nonempty override is still in review queue: {conflict_ids[:5]}')
    merged = {}
    for _, r in base.iterrows():
        record = {k: tidy(r.get(k, '')) for k in OVERRIDE_COLS}
        if not record['review_basis']:
            record['review_basis'] = 'previous_review'
        merged[record['Assay ChEMBL ID']] = record

    new_inclusions = []
    new_exclusions = []
    for _, r in batch.iterrows():
        rec = validate_manual_decision(r, 'review batch')
        aid = rec['Assay ChEMBL ID']
        merged[aid] = rec
        if rec['manual_decision'] == 'include_biochemical':
            new_inclusions.append(aid)
        else:
            new_exclusions.append(aid)

    # Conservative policy exclusion for all remaining assays outside the bounded batch.
    remaining = queue.loc[~queue['Assay ChEMBL ID'].isin(batch['Assay ChEMBL ID'])]
    for _, r in remaining.iterrows():
        aid = r['Assay ChEMBL ID']
        merged[aid] = {
            'Assay ChEMBL ID': aid,
            'manual_decision': 'exclude_ambiguous',
            'manual_enzyme_source': '',
            'manual_reason': ('No independently confirmed BACE1 cell-free enzyme protocol in the bounded v1 '
                              'review scope; withheld from the primary biochemical dataset. '
                              'This is NOT evidence the assay is cellular.'),
            'reviewer': 'v1_scope_policy_not_protocol_verified',
            'review_basis': 'scope_exclusion_no_protocol_verification',
            'evidence_reference': assay_url(aid),
        }

    # Spot-checks inspect *included* assays; 'withhold' generates an exclusion override.
    n_confirm, n_withhold, primary_confirm = 0, 0, 0
    for _, r in spots.iterrows():
        aid = r['Assay ChEMBL ID']
        decision = tidy(r.get('spotcheck_result', '')).lower()
        reason = tidy(r.get('spotcheck_reason', ''))
        reviewer = tidy(r.get('spotcheck_reviewer', ''))
        evidence = tidy(r.get('evidence_reference', ''))
        level = tidy(r.get('verification_level', '')).lower()
        if decision not in SPOTCHECK or len(reason) < 10 or not reviewer:
            raise ValueError(f'Spot-check {aid}: fill spotcheck_result (confirm_biochemical/withhold), '
                             'spotcheck_reason (>=10 characters), spotcheck_reviewer')
        if decision == 'confirm_biochemical':
            if level not in {'assay_metadata', 'primary_protocol'} or not evidence:
                raise ValueError(f'Spot-check {aid}: confirmation requires verification_level '
                                 'and evidence_reference; use assay_metadata if no paper was read')
            n_confirm += 1
            if level == 'primary_protocol':
                primary_confirm += 1
        else:
            n_withhold += 1
            merged[aid] = {
                'Assay ChEMBL ID': aid,
                'manual_decision': 'exclude_ambiguous',
                'manual_enzyme_source': '',
                'manual_reason': f'Spot-check failed or remained uncertain: {reason}',
                'reviewer': reviewer,
                'review_basis': f'spotcheck_withheld_{level or "unspecified"}',
                'evidence_reference': evidence or assay_url(aid),
            }

    output = pd.DataFrame(list(merged.values()), columns=OVERRIDE_COLS)
    if output['Assay ChEMBL ID'].duplicated().any():
        raise AssertionError('Internal duplicate assay IDs')
    expected = qs | set(base['Assay ChEMBL ID']) | set(spots.loc[spots['spotcheck_result'].str.lower() == 'withhold', 'Assay ChEMBL ID'])
    if set(output['Assay ChEMBL ID']) != expected:
        raise AssertionError('Missing or unexpected assays in merged overrides')
    output.sort_values('Assay ChEMBL ID').to_csv(out / 'bace1_final_overrides.csv', index=False)

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'existing_previous_overrides_preserved': int(len(base)),
        'review_batch_assays_assessed': len(batch),
        'review_batch_assays_included': len(new_inclusions),
        'review_batch_assays_excluded': len(new_exclusions),
        'review_batch_assays_records': int(pd.to_numeric(batch.get('record_count', pd.Series(dtype=int))).sum()),
        'unverified_assays_excluded_by_policy': len(remaining),
        'unverified_records_excluded_by_policy': int(pd.to_numeric(remaining.get('record_count', pd.Series(dtype=int))).sum()),
        'spotchecks_confirmed': n_confirm,
        'spotchecks_withheld': n_withhold,
        'spotchecks_independently_verified_against_primary_protocol': primary_confirm,
        'final_override_assays': len(output),
        'important': 'Scope-excluded assays are NOT established as non-biochemical. '
                     'Spot-check confirmations based on assay metadata are not independent protocol verification.',
    }
    write_json(out / 'bounded_review_closure_report.json', result)
    print('\nOutput:', out / 'bace1_final_overrides.csv')
    for k, v in result.items():
        print(f'{k}: {v}')
    print('\nNow rerun validate_bace1_assays.py with --overrides bace1_final_overrides.csv --finalize')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Make prioritized manual review/spot-check templates')
    p.add_argument('--queue', type=Path, required=True)
    p.add_argument('--spotcheck', type=Path, required=True)
    p.add_argument('--outdir', type=Path, default=Path('bace1_final_review'))
    p.add_argument('--top', type=int, default=30,
                   help='High-priority assays by record count; mixed BACE2 and conflicts are included additionally')
    c = sub.add_parser('close', help='Validate filled templates and merge a conservative exclusion policy')
    c.add_argument('--queue', type=Path, required=True)
    c.add_argument('--overrides', type=Path, required=True)
    c.add_argument('--worklist', type=Path, required=True)
    c.add_argument('--spotcheck-batch', type=Path, required=True)
    c.add_argument('--outdir', type=Path, default=Path('bace1_final_review'))
    c.add_argument('--top', type=int, default=30, help='Must match the prepare --top value')
    c.add_argument('--expected-spotchecks', type=int, default=30, help='Do not silently omit inclusion spot-checks')
    c.add_argument('--exclude-unverified', action='store_true',
                   help='Explicitly withhold remaining unverified assays using exclude_ambiguous')
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.top < 1:
            parser.error('--top must be >= 1')
        prepare(args)
    else:
        close(args)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(2)
