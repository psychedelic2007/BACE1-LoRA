#!/usr/bin/env python3
"""
ADMETlab-style pharmacophore / physicochemical panel, in the naming used in
the previously published Bacopa paper, applied to this study's three groups.

WHAT THIS IS
    Panels (a) and (b) of the previous paper -- "pharmacophore statistical
    analysis between control drugs and test compounds", plus the statistics
    table -- recomputed for:

        control_drugs  BACE1 clinical / reference ligands (verubecestat,
                       atabecestat, the 2OHM co-crystal ligand 8AP). The
                       direct analogue of the previous paper's salmon group.
        pretrained     pre-screen output of unmodified DrugGPT
        lora           pre-screen output of the LoRA-adapted model

    Descriptors use ADMETlab's names and ADMETlab's definitions so the
    numbers are comparable to the previous paper:

        nHA    hydrogen-bond acceptors (Lipinski)
        nHD    hydrogen-bond donors (Lipinski)
        nRot   rotatable bonds
        nRing  rings (SSSR count)
        Flex   flexibility, defined by ADMETlab as nRot / nRing
        nAR    aromatic rings
        Fsp3   fraction of sp3-hybridised carbons

WHAT IS DIFFERENT FROM THE PREVIOUS PAPER, AND WHY IT HAS TO BE
    The previous paper compared a handful of control drugs against a few
    dozen phytochemicals, so a per-molecule symbol table was readable and a
    simple group comparison was the right statistic.

    Here the two test groups hold thousands of molecules each. Three
    consequences:

      1. A per-molecule symbol table does not transfer. It transfers only to
         the control_drugs group and to a small curated set of selected
         hits. The generated cohorts need distributions (violin or ridgeline)
         plus an effect size.
      2. With n in the thousands, essentially any difference reaches
         significance. A p value alone is uninformative, so the standardised
         mean difference is reported alongside and should be the quantity
         discussed. |SMD| < 0.2 is negligible regardless of q.
      3. control_drugs has n = 3. No inferential test against it is
         meaningful; its values are printed as individual reference points,
         never as a group mean with a p value.

    The previous paper's question was "are these compounds drug-like" -- a
    screening question answered against a drug reference. The question here
    is "what did LoRA change" -- a mechanism question answered by the
    pretrained-vs-lora contrast. The control drugs serve as an orientation
    scale for that contrast, not as a comparator to be tested against.

STAGE
    Pre-screen generation output, pooled unique over seeds 42/43/44, NOT
    selected_500: the selection filters impose identical MW/logP/TPSA/HBD
    windows on both arms and would partly erase the difference being
    measured (POLICY.md section 3.3). Three of the seven descriptors here
    (nHA, nHD, nRot) are directly or indirectly constrained by those
    filters.

    Descriptors are computed on the neutral parent molecule, before
    protonation, so they are independent of the pH-microstate decisions in
    POLICY.md section 3.5.

NOT AN ADMET STUDY
    This panel is calculated physicochemistry only. Panels (c) through (g)
    of the previous paper -- absorption, distribution, metabolism,
    excretion, toxicity -- are MODEL PREDICTIONS and are not produced here.
    See the `panels_c_to_g` block of the report for what each would require
    and what would make it defensible.
"""

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

PERMOL = 'bace1_chemistry_analysis/cohort_chemistry_per_molecule.csv'
REFCSV = 'reference.csv'
OUTDIR = Path('bace1_admetlab_panel')

# ADMETlab name -> (how it is obtained, human description)
DESCRIPTORS = ['nHA', 'nHD', 'nRot', 'nRing', 'Flex', 'nAR', 'Fsp3']

DEFINITIONS = {
    'nHA': 'Hydrogen-bond acceptors, RDKit Lipinski NumHAcceptors.',
    'nHD': 'Hydrogen-bond donors, RDKit Lipinski NumHDonors.',
    'nRot': 'Rotatable bonds, RDKit NumRotatableBonds.',
    'nRing': 'Ring count, size of the smallest set of smallest rings.',
    'Flex': ('Flexibility. ADMETlab defines this as nRot / nRing. Undefined '
             'for acyclic molecules; those are excluded from Flex only and '
             'the exclusion count is reported.'),
    'nAR': 'Aromatic rings, RDKit NumAromaticRings.',
    'Fsp3': 'Fraction of carbons that are sp3-hybridised.',
}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mann_whitney(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float('nan'), float('nan')
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind='mergesort'); sv = allv[order]
    ranks = np.empty(len(allv)); i = 0; tie = 0.0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        if t > 1:
            tie += t ** 3 - t
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return u / (n1 * n2), 1.0
    z = (abs(u - n1 * n2 / 2.0) - 0.5) / math.sqrt(var)
    return u / (n1 * n2), min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0)))


def smd(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    p = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                  / (len(a) + len(b) - 2))
    return float('nan') if p == 0 else float((b.mean() - a.mean()) / p)


def benjamini_hochberg(pvals):
    idx = [i for i, p in enumerate(pvals) if p is not None and not math.isnan(p)]
    m = len(idx); q = [float('nan')] * len(pvals)
    if m == 0:
        return q
    order = sorted(idx, key=lambda i: pvals[i]); prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        val = min(prev, pvals[i] * m / (m - rank + 1))
        q[i] = val; prev = val
    return q


def admetlab_descriptors(smi):
    """Compute the seven ADMETlab pharmacophore descriptors from SMILES."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    nrot = Lipinski.NumRotatableBonds(m)
    nring = rdMolDescriptors.CalcNumRings(m)
    return {
        'nHA': Lipinski.NumHAcceptors(m),
        'nHD': Lipinski.NumHDonors(m),
        'nRot': nrot,
        'nRing': nring,
        'Flex': (nrot / nring) if nring > 0 else float('nan'),
        'nAR': Lipinski.NumAromaticRings(m),
        'Fsp3': Descriptors.FractionCSP3(m),
    }


def describe(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {'n': 0}
    return {
        'n': int(len(x)),
        'mean': round(float(x.mean()), 4),
        'sd': round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
        'median': round(float(np.median(x)), 4),
        'q25': round(float(np.percentile(x, 25)), 4),
        'q75': round(float(np.percentile(x, 75)), 4),
        'min': round(float(x.min()), 4),
        'max': round(float(x.max()), 4),
    }


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sources = {}
    for p in (PERMOL, REFCSV):
        if not Path(p).exists():
            sys.exit(f'missing required input: {p}')
        sources[p] = file_hash(p)

    # ---- generated cohorts: reuse the frozen per-molecule set so this panel
    # ---- describes exactly the molecules analyse_cohort_chemistry.py scored.
    pm = pd.read_csv(PERMOL, keep_default_na=False)
    rows = []
    for rec in pm.itertuples(index=False):
        d = admetlab_descriptors(str(rec.canonical_smiles))
        if d is None:
            continue
        d.update(group=str(rec.arm), seed=str(rec.seed),
                 smiles=str(rec.canonical_smiles))
        rows.append(d)

    # ---- control drugs
    ref = pd.read_csv(REFCSV, keep_default_na=False)
    control_rows = []
    for rec in ref.itertuples(index=False):
        d = admetlab_descriptors(str(rec.canonical_smiles))
        if d is None:
            continue
        d.update(group='control_drugs', seed=None,
                 smiles=str(rec.canonical_smiles),
                 candidate_id=str(rec.candidate_id))
        control_rows.append(d)
        rows.append(dict(d, candidate_id=None) if False else d)

    df = pd.DataFrame(rows)
    df.to_csv(OUTDIR / 'admetlab_panel_per_molecule.csv', index=False)

    groups = {g: df[df.group == g] for g in ['pretrained', 'lora', 'control_drugs']}

    # ---- per-group distributions
    distributions = {
        g: {d: describe(sub[d]) for d in DESCRIPTORS}
        for g, sub in groups.items()
    }
    distributions['control_drugs']['_note'] = (
        f'n = {len(groups["control_drugs"])}. Reported as individual '
        'reference points, not as a tested group. No p value is computed '
        'against this group because n = 3 cannot support one.')

    # ---- individual control-drug values, the transferable part of the
    # ---- previous paper's per-molecule table format
    control_table = [
        {'candidate_id': r['candidate_id'],
         **{d: (round(float(r[d]), 4) if not (isinstance(r[d], float) and math.isnan(r[d])) else None)
            for d in DESCRIPTORS}}
        for r in control_rows
    ]

    # ---- primary contrast
    tests = []
    for d in DESCRIPTORS:
        a = groups['pretrained'][d].dropna()
        b = groups['lora'][d].dropna()
        auc, p = mann_whitney(a, b)
        tests.append({
            'descriptor': d,
            'definition': DEFINITIONS[d],
            'n_pretrained': int(len(a)), 'n_lora': int(len(b)),
            'median_pretrained': round(float(a.median()), 4),
            'median_lora': round(float(b.median()), 4),
            'mean_pretrained': round(float(a.mean()), 4),
            'mean_lora': round(float(b.mean()), 4),
            'smd_lora_minus_pretrained': round(smd(a, b), 4),
            'auc_lora_over_pretrained': round(float(1.0 - auc), 4),
            'mann_whitney_p': p,
        })
    for t, qv in zip(tests, benjamini_hochberg([t['mann_whitney_p'] for t in tests])):
        t['mann_whitney_p'] = float(f'{t["mann_whitney_p"]:.3e}')
        t['mann_whitney_q'] = float(f'{qv:.3e}')
        s = abs(t['smd_lora_minus_pretrained'])
        t['effect_magnitude'] = ('negligible' if s < 0.2 else
                                 'small' if s < 0.5 else
                                 'medium' if s < 0.8 else 'large')
    pd.DataFrame(tests).to_csv(OUTDIR / 'admetlab_panel_tests.csv', index=False)

    # ---- distance to the control-drug profile in descriptor space
    # Eyeballing "moved toward the drugs" across seven descriptors is not a
    # result. This reduces it to one number per molecule: Euclidean distance
    # to the control-drug centroid in the 7-dimensional descriptor space,
    # after z-scoring each descriptor on the POOLED GENERATED molecules only.
    # Scaling on the generated pool and not on all three groups keeps the
    # n = 3 control group from setting the scale it is then measured against.
    scaler_pool = df[df.group.isin(['pretrained', 'lora'])]
    mu = {d: float(scaler_pool[d].dropna().mean()) for d in DESCRIPTORS}
    sd = {d: float(scaler_pool[d].dropna().std(ddof=1)) or 1.0 for d in DESCRIPTORS}
    ctrl = groups['control_drugs']
    centroid = {d: float(((ctrl[d] - mu[d]) / sd[d]).dropna().mean())
                for d in DESCRIPTORS}

    def drug_distance(sub):
        z = np.column_stack([((sub[d] - mu[d]) / sd[d]) - centroid[d]
                             for d in DESCRIPTORS])
        ok = ~np.isnan(z).any(axis=1)
        return np.sqrt((z[ok] ** 2).sum(axis=1))

    dd_pre = drug_distance(groups['pretrained'])
    dd_lora = drug_distance(groups['lora'])
    auc_dd, p_dd = mann_whitney(dd_pre, dd_lora)
    drug_distance_block = {
        '_what_it_is': (
            'Euclidean distance from each generated molecule to the '
            'control-drug centroid in the 7-descriptor space, after '
            'z-scoring each descriptor on the pooled generated molecules. '
            'LOWER means the molecule sits closer to the clinical BACE1 '
            'drug profile. This collapses the seven-descriptor comparison '
            'into one testable quantity.'),
        '_why_scaled_on_generated_only': (
            'Standardising on the generated pool rather than on all three '
            'groups prevents the n = 3 control group from defining the '
            'scale on which it is then used as the target.'),
        'control_drug_centroid_z': {k: round(v, 4) for k, v in centroid.items()},
        'pretrained': describe(dd_pre),
        'lora': describe(dd_lora),
        'median_change': round(float(np.median(dd_lora) - np.median(dd_pre)), 4),
        'smd_lora_minus_pretrained': round(smd(dd_pre, dd_lora), 4),
        'auc_lora_closer': round(float(auc_dd), 4),
        'mann_whitney_p': float(f'{p_dd:.3e}'),
        '_caveat': (
            'Equal weight per descriptor and Euclidean geometry are both '
            'arbitrary choices. The direction of the result is meaningful; '
            'its absolute magnitude is not interpretable. Three control '
            'drugs also make the centroid itself imprecise.'),
    }

    # ---- per-seed replication
    replication = {}
    for g in ['pretrained', 'lora']:
        replication[g] = {
            s: {d: round(float(sub[d].dropna().median()), 4) for d in DESCRIPTORS}
            | {'n': int(len(sub))}
            for s, sub in groups[g].groupby('seed')
        }
    replication['_how_to_read'] = (
        'Medians per generation seed. A descriptor difference that does not '
        'hold in all three seeds is not a model property.')

    # ---- Flex exclusions
    flex_note = {
        g: {'acyclic_molecules_excluded_from_Flex':
            int(groups[g]['nRing'].eq(0).sum()), 'n_total': int(len(groups[g]))}
        for g in groups
    }

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(Path(__file__)),
        'design': {
            'what_this_reproduces': (
                'Panels (a) and (b) of the previous Bacopa paper: '
                'pharmacophore/physicochemical property comparison between a '
                'control-drug group and test compounds, plus the statistics '
                'table. Descriptor names and the Flex definition follow '
                'ADMETlab so the numbers are comparable to that paper.'),
            'groups': {
                'control_drugs': ('BACE1 clinical and reference ligands from '
                                  'reference.csv. Analogue of the previous '
                                  "paper's control-drug group."),
                'pretrained': 'Unmodified DrugGPT, pre-screen output.',
                'lora': 'LoRA-adapted DrugGPT, pre-screen output.',
            },
            'primary_contrast': 'pretrained vs lora',
            'why_control_drugs_are_not_tested': (
                'n = 3. The control drugs orient the scale for the '
                'pretrained-vs-lora contrast; they are not a comparator '
                'group with enough n to test against.'),
            'read_effect_size_not_p': (
                'n is in the thousands per arm, so almost any difference '
                'reaches significance. Discuss the standardised mean '
                'difference. |SMD| < 0.2 is negligible whatever q says.'),
            'stage': ('Pre-screen, not selected_500: the selection filters '
                      'constrain nHA, nHD and nRot directly and would partly '
                      'erase the difference being measured. POLICY.md 3.3.'),
            'protonation': ('Descriptors computed on the neutral parent, so '
                            'independent of POLICY.md 3.5 microstate choices.'),
            'descriptor_definitions': DEFINITIONS,
        },
        'control_drug_values': control_table,
        'distributions': distributions,
        'tests': tests,
        'distance_to_control_drug_profile': drug_distance_block,
        'flex_exclusions': flex_note,
        'per_seed_replication': replication,
        'panels_c_to_g': {
            '_what_they_are': (
                'Absorption, distribution, metabolism, excretion and '
                'toxicity panels in the previous paper are ADMETlab MODEL '
                'PREDICTIONS, not measurements. They are not computed in '
                'this report. What each would require:'),
            'endpoints_reachable_with_a_local_predictor': (
                'ADMET-AI (pip, Chemprop models trained on TDC) runs fully '
                'offline and covers: Caco-2, PAMPA, Pgp inhibitor/substrate, '
                'HIA, bioavailability, BBB, VDss, fraction unbound, CYP '
                'inhibition and substrate for the major isoforms, half-life, '
                'clearance, hERG, DILI, AMES, LD50, carcinogenicity, skin '
                'sensitisation and ClinTox.'),
            'endpoints_NOT_reachable_offline': (
                'MDCK permeability, OATP1B1 inhibitor/substrate, BCRP, MRP1, '
                'BSEP, HLM stability, rat oral acute toxicity as ADMETlab '
                'defines it, eye corrosion and irritation, respiratory '
                'toxicity, nephro-/neuro-/oto-/haemato-toxicity, '
                'genotoxicity, and the RPMI-8226 / A549 / HEK293 cytotoxicity '
                'endpoints are ADMETlab-specific models with no public '
                'offline equivalent. Reproducing the full previous-paper '
                'panel set therefore requires the ADMETlab web service.'),
            'disclosure_constraint': (
                'ADMETlab, SwissADME, pkCSM and admetSAR are web services. '
                'Submitting unpublished generated molecules to them '
                'discloses the molecules to a third party before '
                'publication. That is a decision for the authors, not a '
                'default.'),
            'applicability_domain_confound': (
                'The decisive methodological issue. ADMET models are trained '
                'largely on approved and clinical compounds. The two arms '
                'differ in how far their molecules sit from that chemical '
                'space -- this study measured exactly that '
                '(chembl_tanimoto_report.json). A difference in predicted '
                'ADMET between the arms can therefore reflect differential '
                'distance from the predictor training domain rather than '
                'differential ADMET. Any ADMET comparison must report '
                'per-molecule applicability-domain distance alongside the '
                'predictions, and must not claim one arm has better ADMET '
                'without it.'),
            'figure_format_does_not_transfer': (
                'The previous paper\'s symbol heatmap works at tens of '
                'molecules. At thousands it must become distributions plus '
                'effect sizes. The symbol-table format remains correct for '
                'the control drugs and for a small curated set of selected '
                'hits, which is likely the figure a reviewer wants.'),
            'defensible_claim_shape': (
                'Supportable: "the LoRA cohort\'s predicted-property '
                'distribution shifts toward X, with applicability-domain '
                'distance reported". Not supportable: "LoRA molecules have '
                'better ADMET".'),
        },
        'limitations': [
            'Calculated physicochemistry only. No prediction, no measurement.',
            'control_drugs has n = 3 and supports no inferential test.',
            'Flex is undefined for acyclic molecules; see flex_exclusions.',
            'nHA and nHD use Lipinski definitions, which differ slightly from '
            'some other HBA/HBD conventions. Comparisons to literature values '
            'computed under a different convention are not exact.',
        ],
        'artifacts': {
            'admetlab_panel_per_molecule.csv':
                'One row per molecule with the seven descriptors. Plot this.',
            'admetlab_panel_tests.csv': 'Flat statistics table, panel (b).',
        },
        'sources': sources,
    }
    rp = OUTDIR / 'admetlab_panel_report.json'
    rp.write_text(json.dumps(report, indent=1, default=str))

    # ---- console
    print('\n=== panel (b): pretrained vs lora ===', file=sys.stderr)
    print(f'{"desc":6s}{"pre":>9s}{"lora":>9s}{"SMD":>9s}{"AUC":>8s}{"q":>12s}  magnitude',
          file=sys.stderr)
    for t in tests:
        print(f'{t["descriptor"]:6s}{t["median_pretrained"]:9.3f}'
              f'{t["median_lora"]:9.3f}{t["smd_lora_minus_pretrained"]:+9.3f}'
              f'{t["auc_lora_over_pretrained"]:8.3f}{t["mann_whitney_q"]:12.2e}'
              f'  {t["effect_magnitude"]}', file=sys.stderr)

    print('\n=== control drugs (individual reference points) ===', file=sys.stderr)
    print(f'{"candidate_id":16s}' + ''.join(f'{d:>8s}' for d in DESCRIPTORS),
          file=sys.stderr)
    for r in control_table:
        line = f'{r["candidate_id"]:16s}'
        for d in DESCRIPTORS:
            v = r[d]
            line += '     n/a' if v is None else f'{v:8.2f}'
        print(line, file=sys.stderr)

    print(f'\nwrote {rp}', file=sys.stderr)


if __name__ == '__main__':
    main()
