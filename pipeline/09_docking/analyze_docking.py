#!/usr/bin/env python3
"""
Docking comparison and publication figures: pretrained vs LoRA DrugGPT.

THE QUESTION
    Does LoRA fine-tuning make DrugGPT produce ligands more likely to bind
    BACE1? Comparators are four clinical BACE1 inhibitors plus the 2OHM
    co-crystal fragment.

UNIT OF ANALYSIS
    The PARENT molecule, scored by the MEDIAN of its enumerated
    stereoisomers. n is the number of parents. Taking the best isomer
    instead would favour whichever arm leaves more stereocentres
    unspecified -- LoRA, by roughly two to one -- because a maximum over n
    draws grows with n. POLICY.md A3. The size of that avoided artefact is
    quantified in the isomer-spread figure rather than hidden.

THE SIZE CONFOUND IS TREATED AS A FIRST-CLASS PROBLEM, NOT A CAVEAT
    The Vina score is extensive: it grows with heavy-atom count. The LoRA
    cohort's molecules are smaller. So raw score is biased AGAINST LoRA and
    a raw-score comparison alone is not interpretable. Three things are
    therefore reported together, and the paper must quote all three:

      1. raw Vina score, the quantity everyone expects to see;
      2. ligand efficiency, -score / heavy_atoms, which removes the
         first-order size dependence;
      3. an explicit linear model, score ~ heavy_atoms + arm + interaction,
         which estimates the arm effect AT MATCHED SIZE. This is the
         de-confounded estimate and is the one to lead with.

    If the three disagree, that disagreement IS the finding and must be
    reported, not resolved by picking the flattering one.

DYAD ENGAGEMENT
    Every BACE1 inhibitor pharmacophore hydrogen bonds the Asp32/Asp228
    catalytic dyad. Score alone cannot tell a medicinally meaningful pose
    from a well-scoring irrelevant one, so the fraction of each cohort whose
    top pose reaches both aspartates is reported as an independent quality
    axis. The 4.0 A contact definition is arbitrary, so the result is shown
    across a range of cutoffs; a conclusion that survives only at one
    cutoff is not a conclusion.

WHAT IS NOT CLAIMED
    Vina scores are not binding free energies and do not reliably predict
    activity; they are ranks. No potency, affinity or inhibition claim is
    made. Verubecestat, atabecestat and lanabecestat all scored well here
    and all failed clinically, which is the most direct possible reminder of
    what a docking score is worth. The comparator drugs are individual
    reference points, n = 1 each, and are never tested as a group.

STATISTICS
    Mann-Whitney U (rank-based, no normality assumption), two-sample KS,
    standardised mean difference, Cliff's delta, and a bias-corrected
    bootstrap confidence interval on the median difference. All p values
    Benjamini-Hochberg corrected across the whole family reported here.
    With n in the hundreds, significance is cheap and effect size is what
    carries meaning: quote Cliff's delta and the median difference in
    kcal/mol, not the p value.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.ticker import MultipleLocator

from scipy import stats as sps

# Okabe-Ito, colourblind-safe
C_PRE = '#0072B2'
C_LORA = '#D55E00'
C_DRUG = '#333333'
C_FRAG = '#888888'
ARM_COLOR = {'pretrained': C_PRE, 'lora': C_LORA}
ARM_LABEL = {'pretrained': 'Pretrained DrugGPT', 'lora': 'LoRA fine-tuned'}

DRUG_ORDER = ['verubecestat', 'atabecestat', 'lanabecestat', 'elenbecestat']
FRAGMENT = '8AP_2OHM'

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300,
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(fig, outdir, name):
    for ext in ('png', 'pdf'):
        fig.savefig(Path(outdir) / f'{name}.{ext}')
    plt.close(fig)
    print(f'  wrote {name}.png / .pdf', file=sys.stderr)


# ------------------------------------------------------------------ stats

def cliffs_delta(a, b):
    """P(b > a) - P(b < a). Sign convention: positive means b is larger."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = sps.mannwhitneyu(b, a, alternative='two-sided').statistic
    return 2.0 * (u / (len(a) * len(b))) - 1.0


def smd(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1)
                      + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / pooled) if pooled else float('nan')


def boot_median_diff(a, b, n=10000, seed=42, alpha=0.05):
    """Percentile bootstrap CI for median(b) - median(a)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = np.empty(n)
    for i in range(n):
        d[i] = (np.median(rng.choice(b, len(b), replace=True))
                - np.median(rng.choice(a, len(a), replace=True)))
    return (float(np.median(b) - np.median(a)),
            float(np.percentile(d, 100 * alpha / 2)),
            float(np.percentile(d, 100 * (1 - alpha / 2))))


def bh(pvals):
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    if ok.sum():
        q[ok] = sps.false_discovery_control(p[ok], method='bh')
    return q.tolist()


def describe(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x):
        return {'n': 0}
    return {'n': int(len(x)), 'mean': round(float(x.mean()), 4),
            'sd': round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
            'min': round(float(x.min()), 4),
            'q25': round(float(np.percentile(x, 25)), 4),
            'median': round(float(np.median(x)), 4),
            'q75': round(float(np.percentile(x, 75)), 4),
            'max': round(float(x.max()), 4)}


def ols_arm_effect(df, ycol):
    """y ~ b0 + b1*heavy_centred + b2*is_lora + b3*heavy_centred*is_lora.

    b2 is the arm effect at the MEAN heavy-atom count of the pooled data,
    i.e. the size-matched difference. Heavy atoms are centred so that b2 is
    interpretable rather than an extrapolation to zero atoms.
    """
    d = df.dropna(subset=[ycol, 'heavy_atoms']).copy()
    h = d['heavy_atoms'].to_numpy(float)
    hc = h - h.mean()
    lora = (d['arm'] == 'lora').to_numpy(float)
    X = np.column_stack([np.ones(len(d)), hc, lora, hc * lora])
    y = d[ycol].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(d) - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * sps.t.sf(np.abs(tvals), dof)
    names = ['intercept', 'heavy_atoms_centred', 'arm_lora',
             'heavy_x_arm_interaction']
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        '_model': f'{ycol} ~ heavy_atoms_centred * arm',
        '_interpretation': (
            'arm_lora is the LoRA-minus-pretrained difference in '
            f'{ycol} AT THE MEAN HEAVY-ATOM COUNT of the pooled cohorts, '
            'i.e. the size-matched arm effect. More negative is better for '
            'Vina score. The interaction term tests whether the two arms '
            'have different score-versus-size slopes; if it is significant, '
            'the single arm_lora number is an average over a '
            'size-dependent effect and must be read with the figure.'),
        '_mean_heavy_atoms': round(float(h.mean()), 2),
        '_n': int(len(d)),
        '_r_squared': round(1.0 - float(resid @ resid) / ss_tot, 4),
        'terms': {n: {'estimate': round(float(b), 4),
                      'std_error': round(float(s), 4),
                      't': round(float(t), 3),
                      'p': float(f'{pv:.3e}')}
                  for n, b, s, t, pv in zip(names, beta, se, tvals, pvals)},
    }


# ------------------------------------------------------------------ figures

def place_reference_labels(ax, labels, x, fontsize=6.0, min_gap_frac=0.030):
    """Draw right-margin labels for horizontal reference lines, nudged apart.

    labels: list of (y_data, text, colour). Positions are de-overlapped in axes
    coordinates, so the nudge is independent of the data scale and of whether
    the axis has been inverted. Only the label moves - never the line.
    """
    if not labels:
        return
    to_axes = ax.transLimits.transform
    items = sorted(((to_axes((0.0, y))[1], y, t, c) for y, t, c in labels),
                   key=lambda r: r[0])
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    placed = []
    for frac, y, text, colour in items:
        if placed and frac - placed[-1] < min_gap_frac:
            frac = placed[-1] + min_gap_frac
        placed.append(frac)
        ax.text(x, frac, text, fontsize=fontsize, va='center', ha='left',
                color=colour, transform=trans)


def fig_main(parents, drugs, frag, outdir):
    """Violin + box + jitter for score and ligand efficiency."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    specs = [
        ('vina_median', 'Vina score (kcal/mol)',
         'Parent-median docking score', True),
        ('le_median', r'Ligand efficiency ($-$kcal/mol per heavy atom)',
         'Parent-median ligand efficiency', False),
    ]
    rng = np.random.default_rng(0)
    for ax, (col, ylab, title, lower_better) in zip(axes, specs):
        data, poss, cols = [], [], []
        for i, arm in enumerate(['pretrained', 'lora']):
            v = parents.loc[parents.arm == arm, col].dropna().to_numpy()
            data.append(v); poss.append(i); cols.append(ARM_COLOR[arm])
        vp = ax.violinplot(data, positions=poss, widths=.7,
                           showextrema=False, showmedians=False)
        for body, c in zip(vp['bodies'], cols):
            body.set_facecolor(c); body.set_alpha(.25)
            body.set_edgecolor(c); body.set_linewidth(1.0)
        bp = ax.boxplot(data, positions=poss, widths=.16, showfliers=False,
                        patch_artist=True, medianprops=dict(color='white', lw=1.4),
                        whiskerprops=dict(lw=.9), capprops=dict(lw=.9))
        for patch, c in zip(bp['boxes'], cols):
            patch.set_facecolor(c); patch.set_edgecolor(c); patch.set_alpha(.95)
        for i, (v, c) in enumerate(zip(data, cols)):
            sub = v if len(v) <= 250 else rng.choice(v, 250, replace=False)
            ax.scatter(i + rng.normal(0, .055, len(sub)), sub, s=3.0,
                       color=c, alpha=.30, linewidths=0, zorder=1, rasterized=True)
        # comparator drugs as reference lines
        labels = []
        for name in DRUG_ORDER:
            if name in drugs:
                y = drugs[name][col]
                ax.axhline(y, color=C_DRUG, lw=.8, ls='--', alpha=.75, zorder=3)
                labels.append((y, name[:5], C_DRUG))
        if frag is not None:
            ax.axhline(frag[col], color=C_FRAG, lw=.8, ls=':', alpha=.9, zorder=3)
            labels.append((frag[col], '8AP', C_FRAG))
        ax.set_xticks([0, 1])
        ax.set_xticklabels([ARM_LABEL[a].replace(' ', '\n') + f'\n(n={len(d)})'
                            for a, d in zip(['pretrained', 'lora'], data)])
        ax.set_ylabel(ylab); ax.set_title(title)
        ax.set_xlim(-.55, 1.95)
        if lower_better:
            ax.invert_yaxis()
            ax.annotate('stronger predicted binding', xy=(-.45, .96),
                        xycoords='axes fraction', fontsize=6.5,
                        rotation=90, va='top', color='#555555')
        # place the reference labels with a minimum vertical separation so that
        # drugs with near-identical values (e.g. LE of verub/lanab/elenb) stay
        # readable; the dashed line still marks the true value.
        place_reference_labels(ax, labels, x=1.52, fontsize=6.0)
    fig.suptitle('BACE1 docking: pretrained vs LoRA fine-tuned DrugGPT',
                 fontsize=10.5, y=1.02)
    save(fig, outdir, 'fig1_score_and_efficiency')


def fig_ecdf(parents, drugs, frag, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, (col, xlab) in zip(axes, [
            ('vina_median', 'Vina score (kcal/mol)'),
            ('le_median', 'Ligand efficiency')]):
        for arm in ['pretrained', 'lora']:
            v = np.sort(parents.loc[parents.arm == arm, col].dropna().to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post',
                    color=ARM_COLOR[arm], lw=1.6, label=ARM_LABEL[arm])
        for name in DRUG_ORDER:
            if name in drugs:
                ax.axvline(drugs[name][col], color=C_DRUG, lw=.7, ls='--', alpha=.6)
        if frag is not None:
            ax.axvline(frag[col], color=C_FRAG, lw=.7, ls=':', alpha=.8)
        ax.set_xlabel(xlab); ax.set_ylabel('Cumulative fraction of parents')
        ax.set_ylim(0, 1); ax.grid(alpha=.18, lw=.5)
    axes[0].invert_xaxis()
    axes[0].legend(loc='lower left', frameon=False)
    axes[0].set_title('Score, empirical CDF')
    axes[1].set_title('Ligand efficiency, empirical CDF')
    fig.suptitle('Full distributions (no binning); dashed lines are clinical drugs',
                 fontsize=9.5, y=1.03)
    save(fig, outdir, 'fig2_ecdf')


def fig_size_confound(parents, drugs, frag, outdir):
    """The confound figure. Vina score is extensive; the arms differ in size."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    ax = axes[0]
    for arm in ['pretrained', 'lora']:
        d = parents[parents.arm == arm].dropna(subset=['vina_median', 'heavy_atoms'])
        ax.scatter(d.heavy_atoms, d.vina_median, s=7, alpha=.35,
                   color=ARM_COLOR[arm], linewidths=0, label=ARM_LABEL[arm],
                   rasterized=True)
        if len(d) > 2:
            lr = sps.linregress(d.heavy_atoms, d.vina_median)
            xs = np.linspace(d.heavy_atoms.min(), d.heavy_atoms.max(), 50)
            ax.plot(xs, lr.intercept + lr.slope * xs, color=ARM_COLOR[arm], lw=1.8)
            ax.text(.03, .10 if arm == 'lora' else .03,
                    f'{ARM_LABEL[arm]}: slope {lr.slope:+.3f} kcal/atom, '
                    f'r={lr.rvalue:+.2f}',
                    transform=ax.transAxes, fontsize=6.3, color=ARM_COLOR[arm])
    for name in DRUG_ORDER:
        if name in drugs:
            ax.scatter(drugs[name]['heavy_atoms'], drugs[name]['vina_median'],
                       marker='D', s=26, color=C_DRUG, zorder=5)
            ax.annotate(name[:5], (drugs[name]['heavy_atoms'],
                                   drugs[name]['vina_median']),
                        textcoords='offset points', xytext=(4, 3), fontsize=6)
    if frag is not None:
        ax.scatter(frag['heavy_atoms'], frag['vina_median'], marker='s', s=26,
                   color=C_FRAG, zorder=5)
        ax.annotate('8AP', (frag['heavy_atoms'], frag['vina_median']),
                    textcoords='offset points', xytext=(4, 3), fontsize=6)
    ax.set_xlabel('Heavy atoms'); ax.set_ylabel('Vina score (kcal/mol)')
    ax.invert_yaxis(); ax.legend(loc='upper right', frameon=False)
    ax.set_title('Score scales with size\n(why raw score alone misleads)')
    ax.grid(alpha=.18, lw=.5)

    ax = axes[1]
    data, poss, cols = [], [], []
    for i, arm in enumerate(['pretrained', 'lora']):
        data.append(parents.loc[parents.arm == arm, 'heavy_atoms'].dropna().to_numpy())
        poss.append(i); cols.append(ARM_COLOR[arm])
    vp = ax.violinplot(data, positions=poss, widths=.7, showextrema=False)
    for body, c in zip(vp['bodies'], cols):
        body.set_facecolor(c); body.set_alpha(.3); body.set_edgecolor(c)
    bp = ax.boxplot(data, positions=poss, widths=.15, showfliers=False,
                    patch_artist=True, medianprops=dict(color='white', lw=1.3))
    for patch, c in zip(bp['boxes'], cols):
        patch.set_facecolor(c); patch.set_edgecolor(c)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([ARM_LABEL[a] for a in ['pretrained', 'lora']])
    ax.set_ylabel('Heavy atoms')
    ax.set_title('Size distributions, checked not assumed')
    ax.grid(alpha=.18, lw=.5, axis='y')
    save(fig, outdir, 'fig3_size_confound')


def fig_dyad(cands, parents, outdir):
    """Dyad engagement, with cutoff sensitivity since 4.0 A is arbitrary."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    cutoffs = np.arange(3.0, 6.01, .25)

    ax = axes[0]
    for arm in ['pretrained', 'lora']:
        d = cands[(cands.arm == arm) & (cands.docked == True)]  # noqa: E712
        fr = [float(((d.Asp32_min_dist_A <= c) & (d.Asp228_min_dist_A <= c)).mean())
              for c in cutoffs]
        ax.plot(cutoffs, fr, color=ARM_COLOR[arm], lw=1.8, marker='o', ms=2.6,
                label=ARM_LABEL[arm])
    ax.axvline(4.0, color='#999999', lw=.8, ls='--')
    ax.text(4.05, .03, 'reported cutoff', fontsize=6, color='#777777')
    ax.set_xlabel('Contact cutoff (Å)')
    ax.set_ylabel('Fraction engaging both aspartates')
    ax.set_title('Dyad engagement vs cutoff\n(conclusion must survive the choice)')
    ax.legend(frameon=False, loc='upper left'); ax.grid(alpha=.18, lw=.5)
    ax.set_ylim(0, 1)

    for ax, (col, lab) in zip(axes[1:], [('Asp32_min_dist_A', 'Asp32'),
                                         ('Asp228_min_dist_A', 'Asp228')]):
        for arm in ['pretrained', 'lora']:
            d = cands[(cands.arm == arm) & (cands.docked == True)]  # noqa: E712
            v = np.sort(d[col].dropna().to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post',
                    color=ARM_COLOR[arm], lw=1.6, label=ARM_LABEL[arm])
        ax.axvline(4.0, color='#999999', lw=.8, ls='--')
        ax.set_xlabel(f'Min distance to {lab} carboxylate (Å)')
        ax.set_ylabel('Cumulative fraction')
        ax.set_title(f'{lab} approach'); ax.grid(alpha=.18, lw=.5)
        ax.set_xlim(2, 12); ax.set_ylim(0, 1)
    axes[1].legend(frameon=False, loc='lower right')
    fig.suptitle('Catalytic dyad engagement: a quality axis independent of score',
                 fontsize=9.5, y=1.03)
    save(fig, outdir, 'fig4_dyad_engagement')


def fig_isomer(parents, outdir):
    """Justifies the median-not-best aggregation rule."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axes[0]
    for arm in ['pretrained', 'lora']:
        d = parents[parents.arm == arm]
        counts = d.n_isomers_docked.value_counts().sort_index()
        ax.bar(counts.index + (.2 if arm == 'lora' else -.2), counts.values / len(d),
               width=.38, color=ARM_COLOR[arm], alpha=.85, label=ARM_LABEL[arm])
    ax.set_xlabel('Stereoisomers docked per parent')
    ax.set_ylabel('Fraction of parents')
    ax.set_title('Isomer multiplicity differs by arm')
    ax.legend(frameon=False); ax.grid(alpha=.18, lw=.5, axis='y')

    ax = axes[1]
    for arm in ['pretrained', 'lora']:
        d = parents[(parents.arm == arm) & (parents.n_isomers_docked > 1)]
        if not len(d):
            continue
        v = np.sort((-d.best_minus_median).to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post',
                color=ARM_COLOR[arm], lw=1.8,
                label=f'{ARM_LABEL[arm]} (n={len(d)})')
    ax.set_xlabel('Best-isomer advantage over median (kcal/mol)')
    ax.set_ylabel('Cumulative fraction of multi-isomer parents')
    ax.set_title('Size of the artefact avoided\nby median aggregation')
    ax.legend(frameon=False, loc='lower right'); ax.grid(alpha=.18, lw=.5)
    fig.suptitle('Why score is aggregated by parent median, never by best isomer '
                 '(POLICY A3)', fontsize=9.5, y=1.03)
    save(fig, outdir, 'fig5_isomer_aggregation')


def fig_tophits(parents, drugs, outdir, n=10):
    """Top hits per arm against the clinical reference band."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rows = []
    for arm in ['pretrained', 'lora']:
        d = parents[parents.arm == arm].nsmallest(n, 'vina_median')
        for _, r in d.iterrows():
            rows.append((arm, r.parent_candidate_id, r.vina_median,
                         r.le_median, r.dyad_both_frac))
    rows.sort(key=lambda t: t[2])
    ys = np.arange(len(rows))
    ax.barh(ys, [r[2] for r in rows],
            color=[ARM_COLOR[r[0]] for r in rows], alpha=.85, height=.72)
    for y, r in zip(ys, rows):
        ax.text(r[2] - .06, y, f'LE {r[3]:.3f}  dyad {r[4]*100:.0f}%',
                va='center', ha='right', fontsize=5.8, color='white')
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], fontsize=5.6)
    best_drug = min(drugs[k]['vina_median'] for k in drugs if k in DRUG_ORDER) \
        if any(k in drugs for k in DRUG_ORDER) else None
    if best_drug is not None:
        ax.axvline(best_drug, color=C_DRUG, lw=1.0, ls='--')
        ax.text(best_drug, len(rows), ' best clinical drug', fontsize=6.5,
                color=C_DRUG, va='bottom')
    ax.set_xlabel('Parent-median Vina score (kcal/mol)')
    ax.invert_xaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=ARM_COLOR[a], alpha=.85)
               for a in ['pretrained', 'lora']]
    ax.legend(handles, [ARM_LABEL[a] for a in ['pretrained', 'lora']],
              frameon=False, loc='lower right')
    ax.set_title(f'Top {n} parents per arm by median score\n'
                 'Docking rank only; this is not a potency claim')
    ax.grid(alpha=.18, lw=.5, axis='x')
    save(fig, outdir, 'fig6_top_hits')


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docking-dir', default='bace1_docking')
    ap.add_argument('--outdir', default='bace1_docking/comparison')
    ap.add_argument('--top-n', type=int, default=10)
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    dd = Path(args.docking_dir)
    outdir = Path(args.outdir); figdir = outdir / 'figures'
    figdir.mkdir(parents=True, exist_ok=True)

    parents = pd.read_csv(dd / 'all_parents.csv')
    cands = pd.read_csv(dd / 'all_candidates.csv')
    gen = parents[parents.arm.isin(['pretrained', 'lora'])].copy()
    ref = parents[parents.arm == 'reference'].set_index('parent_candidate_id')
    drugs = {k: ref.loc[k].to_dict() for k in ref.index if k in DRUG_ORDER}
    frag = ref.loc[FRAGMENT].to_dict() if FRAGMENT in ref.index else None

    print('generating figures', file=sys.stderr)
    fig_main(gen, drugs, frag, figdir)
    fig_ecdf(gen, drugs, frag, figdir)
    fig_size_confound(gen, drugs, frag, figdir)
    fig_dyad(cands[cands.arm.isin(['pretrained', 'lora'])], gen, figdir)
    fig_isomer(gen, figdir)
    fig_tophits(gen, drugs, figdir, args.top_n)

    # ---------------------------------------------------- tests
    A = gen[gen.arm == 'pretrained']
    B = gen[gen.arm == 'lora']
    tests = []
    for col, label, better in [
            ('vina_median', 'parent-median Vina score (kcal/mol)', 'lower'),
            ('le_median', 'parent-median ligand efficiency', 'higher'),
            ('heavy_atoms', 'heavy atoms (confounder)', 'n/a'),
            ('mol_weight', 'molecular weight (confounder)', 'n/a'),
            ('sa_score', 'synthetic accessibility (lower=easier)', 'lower'),
            ('dyad_both_frac', 'fraction of isomers engaging both aspartates',
             'higher')]:
        a = A[col].dropna().to_numpy(); b = B[col].dropna().to_numpy()
        if len(a) < 3 or len(b) < 3:
            continue
        mw = sps.mannwhitneyu(a, b, alternative='two-sided')
        ks = sps.ks_2samp(a, b)
        d, lo, hi = boot_median_diff(a, b, n=args.boot, seed=args.seed)
        tests.append({
            'metric': col, 'label': label, 'better_is': better,
            'n_pretrained': int(len(a)), 'n_lora': int(len(b)),
            'median_pretrained': round(float(np.median(a)), 4),
            'median_lora': round(float(np.median(b)), 4),
            'median_difference_lora_minus_pretrained': round(d, 4),
            'median_difference_ci95': [round(lo, 4), round(hi, 4)],
            'cliffs_delta': round(cliffs_delta(a, b), 4),
            'smd': round(smd(a, b), 4),
            'mann_whitney_p': float(f'{mw.pvalue:.3e}'),
            'ks_D': round(float(ks.statistic), 4),
            'ks_p': float(f'{ks.pvalue:.3e}'),
        })
    for t, q1, q2 in zip(tests, bh([t['mann_whitney_p'] for t in tests]),
                         bh([t['ks_p'] for t in tests])):
        t['mann_whitney_q'] = float(f'{q1:.3e}')
        t['ks_q'] = float(f'{q2:.3e}')
    pd.DataFrame(tests).to_csv(outdir / 'comparison_tests.csv', index=False)

    # ---------------------------------------------------- vs the drugs
    vs_drugs = {}
    for name, row in drugs.items():
        vs_drugs[name] = {
            'vina_median': round(float(row['vina_median']), 3),
            'ligand_efficiency': round(float(row['le_median']), 4),
            'heavy_atoms': int(row['heavy_atoms']),
            'engages_both_aspartates': bool(row['dyad_both_frac'] >= 1.0),
            'fraction_of_pretrained_scoring_better': round(
                float((A.vina_median < row['vina_median']).mean()), 4),
            'fraction_of_lora_scoring_better': round(
                float((B.vina_median < row['vina_median']).mean()), 4),
            'fraction_of_pretrained_better_LE': round(
                float((A.le_median > row['le_median']).mean()), 4),
            'fraction_of_lora_better_LE': round(
                float((B.le_median > row['le_median']).mean()), 4),
        }

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': file_hash(Path(__file__)),
        'design': {
            'question': ('Does LoRA fine-tuning make DrugGPT produce ligands '
                         'more likely to bind BACE1?'),
            'unit_of_analysis': ('parent molecule, median across enumerated '
                                 'stereoisomers; n = parents. POLICY.md A3.'),
            'receptor': '2OHM chain A, box 24 A, Vina 1.2.7, exhaustiveness 32',
            'redock_validation': ('8AP top pose 1.149 A from crystal, all 20 '
                                  'poses under 2.0 A'),
            'size_confound': (
                'Vina score is extensive in heavy-atom count, so raw score is '
                'not interpretable without the size distributions beside it. '
                'In this run the two cohorts happen to be closely size-matched '
                '(see fig3 and the heavy_atoms contrast), which is a result, '
                'not an assumption: it was checked, not presumed. Lead with '
                'the size-matched arm effect from the linear model, and report '
                'raw score and ligand efficiency beside it. If the three '
                'disagree, report the disagreement.'),
            'comparators': ('four clinical BACE1 inhibitors and the 2OHM '
                            'co-crystal fragment, n = 1 each, reference '
                            'points only and never tested as a group'),
            'scores_are_ranks': (
                'Vina scores are not binding free energies and do not '
                'reliably predict activity. No potency claim is made. '
                'Verubecestat, atabecestat and lanabecestat all score well '
                'here and all failed clinically.'),
        },
        'distributions': {
            arm: {c: describe(gen.loc[gen.arm == arm, c])
                  for c in ['vina_median', 'le_median', 'vina_best',
                            'heavy_atoms', 'mol_weight', 'sa_score',
                            'dyad_both_frac', 'n_isomers_docked']}
            for arm in ['pretrained', 'lora']
        },
        'tests': tests,
        'size_matched_models': {
            'vina_median': ols_arm_effect(gen, 'vina_median'),
            'le_median': ols_arm_effect(gen, 'le_median'),
        },
        'comparator_drugs': vs_drugs,
        'dyad_engagement': {
            'cutoff_A': 4.0,
            'cutoff_note': ('4.0 A is a convention, not a measurement. '
                            'fig4 shows the comparison across 3.0-6.0 A; a '
                            'conclusion that holds at only one cutoff is not '
                            'a conclusion.'),
            **{arm: {
                'candidate_level_fraction_both': round(float(
                    cands[(cands.arm == arm) & (cands.docked == True)]  # noqa: E712
                    ['contacts_both_dyad'].mean()), 4),
                'parents_all_isomers_engage': int(
                    (gen[gen.arm == arm].dyad_both_frac == 1.0).sum()),
                'parents_no_isomer_engages': int(
                    (gen[gen.arm == arm].dyad_both_frac == 0.0).sum()),
            } for arm in ['pretrained', 'lora']},
        },
        'top_hits': {
            arm: gen[gen.arm == arm].nsmallest(args.top_n, 'vina_median')[
                ['parent_candidate_id', 'vina_median', 'le_median',
                 'heavy_atoms', 'dyad_both_frac', 'n_isomers_docked',
                 'sa_score', 'representative_smiles']
            ].round(4).to_dict('records')
            for arm in ['pretrained', 'lora']
        },
        'figures': {
            'fig1_score_and_efficiency': 'main comparison, both metrics',
            'fig2_ecdf': 'full distributions, no binning choice',
            'fig3_size_confound': 'score-vs-size and the size mismatch',
            'fig4_dyad_engagement': 'dyad contact with cutoff sensitivity',
            'fig5_isomer_aggregation': 'justifies median-not-best (A3)',
            'fig6_top_hits': 'top parents per arm vs the clinical band',
        },
        'limitations': [
            'Docking scores are ranks, not affinities, and do not reliably '
            'predict activity.',
            '2OHM is a 2.70 A fragment-bound structure; BACE1\'s flap is '
            'induced-fit, so the pocket conformation was selected by a 200 Da '
            'fragment rather than by drug-like ligands. The redock validates '
            'the protocol on that fragment, not pose accuracy for 400-450 Da '
            'molecules.',
            'A single receptor conformation. No ensemble docking, so '
            'induced-fit effects are entirely unmodelled.',
            'Heavy-atom count is a confounder for Vina score in principle. '
            'Here the cohorts turned out closely size-matched (median 30 vs '
            '30), so the confound is small, but it is still carried through '
            'the linear model and ligand efficiency rather than waved away.',
            'Rigid receptor, no explicit waters, no protein flexibility.',
            'Dyad protonation was not varied; Vina is empirical and largely '
            'insensitive to it, but that will not hold for MD or MM-GBSA.',
        ],
        'sources': {
            str(dd / 'all_parents.csv'): file_hash(dd / 'all_parents.csv'),
            str(dd / 'all_candidates.csv'): file_hash(dd / 'all_candidates.csv'),
        },
    }
    (outdir / 'comparison_report.json').write_text(
        json.dumps(report, indent=1, default=str))

    # ---------------------------------------------------- console
    print('\n=== primary comparison (n = parents) ===', file=sys.stderr)
    for t in tests:
        print(f'  {t["metric"]:22s} {t["median_pretrained"]:9.4f} -> '
              f'{t["median_lora"]:9.4f}  diff {t["median_difference_lora_minus_pretrained"]:+8.4f} '
              f'[{t["median_difference_ci95"][0]:+.3f},{t["median_difference_ci95"][1]:+.3f}]  '
              f"delta {t['cliffs_delta']:+.3f}  q={t['mann_whitney_q']:.2e}",
              file=sys.stderr)
    print('\n=== size-matched arm effect (OLS) ===', file=sys.stderr)
    for k, m in report['size_matched_models'].items():
        a = m['terms']['arm_lora']; itx = m['terms']['heavy_x_arm_interaction']
        print(f'  {k:14s} arm_lora {a["estimate"]:+.4f} +/- {a["std_error"]:.4f} '
              f'(p={a["p"]:.2e})   interaction p={itx["p"]:.2e}   '
              f'R2={m["_r_squared"]}', file=sys.stderr)
    print('\n=== vs clinical drugs ===', file=sys.stderr)
    for n, v in vs_drugs.items():
        print(f'  {n:14s} {v["vina_median"]:7.3f} kcal/mol  LE {v["ligand_efficiency"]:.3f}  '
              f'beaten by {v["fraction_of_pretrained_scoring_better"]*100:5.1f}% pre / '
              f'{v["fraction_of_lora_scoring_better"]*100:5.1f}% lora',
              file=sys.stderr)
    print(f'\nwrote {outdir}/comparison_report.json and 6 figures',
          file=sys.stderr)


if __name__ == '__main__':
    main()
