#!/usr/bin/env python
"""Aggregate the per-replicate MD analyses into tables and publication figures.

Takes whatever replicates are finished and summarises them across systems, so
it can be run at any point in the campaign rather than only at the end.

What it reports, and why each
-----------------------------
dyad occupancy      The study's observable: does the ligand hold the
                    Asp32/Asp228 salt bridge. Reported per replicate, never
                    pooled into a single mean, because the replicate spread is
                    the main finding so far and a mean would hide it.
ligand RMSD         Pose drift. Reported with the tail slope, since a drift
                    that is still climbing at 50 ns is not a converged pose.
backbone RMSD       Fold stability - a control, not a result.
per-residue RMSF    Flexibility, to confirm the flap is the mobile element and
                    the dyad is rigid, as BACE1 should be.

Statistics
----------
No p-values are computed for a between-arm difference. With three ligands per
arm the unit of replication is the ligand, n=3 per arm, and the within-ligand
spread measured here (one reference drug ranges 59-100% occupancy) is wider
than any effect three ligands could resolve. Counting the nine trajectories
per arm as n=9 would be pseudo-replication: three replicates of one ligand say
nothing about a different ligand. The reference drugs instead define an
empirical noise floor, and generated ligands are read against it.

Usage:
  python aggregate_md_analysis.py                          # everything finished
  python aggregate_md_analysis.py --systems lanabecestat atabecestat
"""
import argparse
import csv
import json
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MD_ROOT = Path(__file__).resolve().parent
OUT = MD_ROOT / 'analysis_out'

# tleap numbering in the built systems
DYAD = (34, 222)
FLAP_TYR = 73          # Tyr71 in PDB numbering
FLAP_RANGE = (69, 77)  # the flap tip either side of it
CAP_RESIDUE = 160      # NME/ACE caps where 158-167 are unmodelled in 2OHM

# ---------------------------------------------------------------- conventions
# These four choices are applied identically here and in figures/scripts/
# prep_data.py. They are the reason this script recomputes occupancy from
# mindist_dyad.xvg instead of reading dyad_occupancy_percent out of
# summary.json: those stored values are over the full 50 ns with no discard and
# a 3.5 A headline, which saturates.
EQUIL_NS = 10.0                        # discard: pose relaxation
PRIMARY = 3.0                          # reported cutoff; 3.5 saturates
CUTOFFS = [round(c, 2) for c in np.arange(3.0, 6.01, 0.25)]
POSE_LOSS_AT = 3.5                     # dissociation judged here, not at 3.0
POSE_LOSS_BELOW = 90.0
BLOCK_SE_MAX = 5.0                     # stationarity: SE over four 10 ns blocks

OCC_KEY = f'<= {PRIMARY} A'
OCC_THRESHOLD = PRIMARY

ARM_OF = {
    'lanabecestat': 'reference', 'atabecestat': 'reference',
    'verubecestat': 'reference', 'elenbecestat': 'reference',
    'pre_0080': 'pretrained', 'pre_0385': 'pretrained', 'pre_0452': 'pretrained',
    'lora_0117': 'lora', 'lora_0342': 'lora', 'lora_0040': 'lora',
}
ORDER = ['lanabecestat', 'atabecestat', 'verubecestat', 'elenbecestat',
         'pre_0080', 'pre_0385', 'pre_0452',
         'lora_0117', 'lora_0342', 'lora_0040']
ARM_COLOUR = {'reference': '#444444', 'pretrained': '#C2724F', 'lora': '#3E7CB1'}
# Distinct shade per system so systems in the same arm stay tellable apart;
# the arm is still readable from the hue.
SYS_COLOUR = {
    'lanabecestat': '#1A1A1A', 'atabecestat': '#8A8A8A',
    'verubecestat': '#5C5C5C', 'elenbecestat': '#B4B4B4',
    'pre_0080': '#A8512B', 'pre_0385': '#C2724F', 'pre_0452': '#E0A080',
    'lora_0117': '#1F4E79', 'lora_0342': '#3E7CB1', 'lora_0040': '#7FB3D9',
}
REP_STYLE = {1: '-', 2: '--', 3: ':'}


def colour_of(name):
    return SYS_COLOUR.get(name, ARM_COLOUR.get(ARM_OF.get(name, 'reference'),
                                               '#444444'))

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 200, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def read_xvg(path, col=1, scale=10.0):
    xs, ys = [], []
    for line in Path(path).read_text().splitlines():
        if not line or line[0] in '#@':
            continue
        f = line.split()
        try:
            xs.append(float(f[0]))
            ys.append(float(f[col]) * scale)
        except (IndexError, ValueError):
            continue
    return np.array(xs), np.array(ys)


def recompute(rdir):
    """Occupancy and stationarity on the retained 10-50 ns window.

    summary.json stores occupancy over the whole 50 ns, which lets the docked
    starting pose inflate every number by the same few percent and lets a
    ligand that relaxes out of the site in the first nanoseconds still look
    engaged. Recomputing from the raw distance trace is what makes this file
    agree with the figures.
    """
    A = rdir / 'analysis'
    t, v = read_xvg(A / 'mindist_dyad.xvg')      # read_xvg already scales nm->A
    keep = t >= EQUIL_NS
    if keep.sum() == 0:
        return None

    occ = {f'<= {c} A': round(100.0 * float((v[keep] <= c).mean()), 2)
           for c in CUTOFFS}
    # kept for provenance: what the undiscarded 3.5 A number would have been
    occ_full_35 = round(100.0 * float((v <= 3.5).mean()), 2)

    blocks = [100.0 * float((v[(t >= b) & (t < b + 10)] <= PRIMARY).mean())
              for b in (10, 20, 30, 40)]
    block_se = float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))

    out = {'dyad_occupancy_percent': occ,
           'occupancy_window_ns': [EQUIL_NS, float(t.max())],
           'occupancy_primary': occ[f'<= {PRIMARY} A'],
           'occupancy_pose_loss_cutoff': occ[f'<= {POSE_LOSS_AT} A'],
           'occupancy_full_trajectory_3.5A': occ_full_35,
           'block_occupancy_primary': [round(b, 2) for b in blocks],
           'block_se': round(block_se, 3),
           'stationary': bool(block_se <= BLOCK_SE_MAX),
           'pose_loss': bool(occ[f'<= {POSE_LOSS_AT} A'] < POSE_LOSS_BELOW)}

    # trajectory metrics on the same retained window
    for key, fn in (('ligand_rmsd', 'rmsd_ligand.xvg'),
                    ('backbone_rmsd', 'rmsd_backbone.xvg')):
        f = A / fn
        if not f.exists():
            continue
        tt, yy = read_xvg(f)
        m = tt >= EQUIL_NS
        out[key] = {'mean': round(float(yy[m].mean()), 3),
                    'sd': round(float(yy[m].std()), 3)}
    f = A / 'rmsf_residue.xvg'
    if f.exists():
        res, rmsf = read_xvg(f, scale=10.0)
        sel = (res >= FLAP_RANGE[0] - 2) & (res <= FLAP_RANGE[1])
        out['flap_rmsf'] = round(float(rmsf[sel].mean()), 3)
    return out


def collect(systems=None):
    """Gather every finished replicate, newest analysis on disk."""
    found = {}
    for name in (systems or ORDER):
        sdir = MD_ROOT / 'systems' / name
        if not sdir.is_dir():
            continue
        reps = {}
        for rdir in sorted(sdir.glob('run*')):
            summ = rdir / 'analysis' / 'summary.json'
            if not (rdir / 'prod.gro').exists() or not summ.exists():
                continue
            d = json.loads(summ.read_text())
            d['_dir'] = rdir
            rc = recompute(rdir)
            if rc is None:
                continue
            # the stored full-trajectory occupancy is replaced, not merged, so
            # nothing downstream can pick up the undiscarded number by accident
            d['_stored_occupancy_full_traj'] = d.pop('dyad_occupancy_percent')
            d.update(rc)
            reps[int(d['replicate'])] = d
        if reps:
            found[name] = reps
    return found


# --------------------------------------------------------------------------
def fig_dyad_timeseries(data, path):
    """Dyad distance against time, every replicate drawn separately."""
    names = [n for n in ORDER if n in data]
    ncol = min(2, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.1 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    for k, name in enumerate(names):
        ax = axes[k // ncol][k % ncol]
        colour = colour_of(name)
        for rep in sorted(data[name]):
            f = data[name][rep]['_dir'] / 'analysis' / 'mindist_dyad.xvg'
            if not f.exists():
                continue
            x, y = read_xvg(f)
            occ = data[name][rep]['dyad_occupancy_percent'][OCC_KEY]
            ax.plot(x, y, REP_STYLE.get(rep, '-'), lw=0.7, color=colour,
                    alpha=0.9, label=f'rep {rep} ({occ:.1f}%)')
        ax.axhline(OCC_THRESHOLD, color='#B03A2E', lw=0.7, ls='-', alpha=0.6)
        ax.text(0.99, OCC_THRESHOLD, f' {OCC_THRESHOLD} A contact cutoff',
                transform=ax.get_yaxis_transform(), ha='right', va='bottom',
                fontsize=5.5, color='#B03A2E')
        ax.set_title(f'{name}  ({ARM_OF.get(name, "?")})', loc='left')
        ax.set_ylim(1, 12)
        ax.legend(frameon=False, loc='upper left', handlelength=1.6)
        if k // ncol == nrow - 1:
            ax.set_xlabel('time (ns)')
        if k % ncol == 0:
            ax.set_ylabel('dyad O to ligand\nmin distance (A)')
    for k in range(len(names), nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    fig.suptitle('Dyad engagement over 50 ns, per replicate', x=0.01, ha='left',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_ligand_rmsd(data, path):
    names = [n for n in ORDER if n in data]
    ncol = min(2, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.1 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    for k, name in enumerate(names):
        ax = axes[k // ncol][k % ncol]
        colour = colour_of(name)
        for rep in sorted(data[name]):
            f = data[name][rep]['_dir'] / 'analysis' / 'rmsd_ligand.xvg'
            if not f.exists():
                continue
            x, y = read_xvg(f)
            sl = data[name][rep]['ligand_rmsd_A'].get('tail_slope_A_per_ns')
            ax.plot(x, y, REP_STYLE.get(rep, '-'), lw=0.7, color=colour,
                    alpha=0.9,
                    label=f'rep {rep} (slope {sl:+.2f} A/ns)'
                          if sl is not None else f'rep {rep}')
        ax.set_title(f'{name}  ({ARM_OF.get(name, "?")})', loc='left')
        ax.legend(frameon=False, loc='upper left', handlelength=1.6)
        if k // ncol == nrow - 1:
            ax.set_xlabel('time (ns)')
        if k % ncol == 0:
            ax.set_ylabel('ligand RMSD (A)\nprotein-fitted')
    for k in range(len(names), nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    fig.suptitle('Pose drift over 50 ns. A slope still rising at 50 ns is not '
                 'a converged pose.', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_occupancy(data, path):
    """Per-replicate occupancy, with the reference band drawn as the noise floor."""
    names = [n for n in ORDER if n in data]
    fig, ax = plt.subplots(figsize=(max(4.6, 1.15 * len(names) + 2.4), 2.9))

    ref_vals = [r['dyad_occupancy_percent'][OCC_KEY]
                for n in names if ARM_OF.get(n) == 'reference'
                for r in data[n].values()]
    if len(ref_vals) >= 2:
        ax.axhspan(min(ref_vals), max(ref_vals), color='#444444', alpha=0.10,
                   zorder=0)
        ax.text(len(names) - 0.4, min(ref_vals),
                f' clinical-drug range\n {min(ref_vals):.0f}-{max(ref_vals):.0f}%',
                fontsize=5.5, va='top', ha='right', color='#444444')

    for i, name in enumerate(names):
        colour = colour_of(name)
        reps = sorted(data[name])
        vals = [data[name][r]['dyad_occupancy_percent'][OCC_KEY] for r in reps]
        # Replicates frequently land within a fraction of a percent of each
        # other near 100%, so spread them horizontally or they overprint and
        # three points read as one.
        offs = np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else [0.0]
        xs = [i + o for o in offs]
        ax.scatter(xs, vals, s=30, color=colour, zorder=3,
                   edgecolor='white', linewidth=0.6)
        if len(vals) > 1:
            ax.plot([i - 0.26, i + 0.26], [st.median(vals)] * 2, color=colour,
                    lw=1.6, zorder=2)
        for r, v, x in zip(reps, vals, xs):
            ax.annotate(f'{r}', (x, v), fontsize=5, color='white',
                        ha='center', va='center', zorder=4)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f'{n}\n(n={len(data[n])})' for n in names], fontsize=6.5)
    ax.set_ylabel(f'dyad contact occupancy (% frames <= {OCC_THRESHOLD} A)')
    ax.set_ylim(-3, 103)
    ax.set_title('Dyad occupancy per replicate. Bars are medians; digits are '
                 'replicate numbers.', loc='left')
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=a)
               for a, c in ARM_COLOUR.items()
               if any(ARM_OF.get(n) == a for n in names)]
    ax.legend(handles=handles, frameon=False, loc='lower left')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_rmsf(data, path):
    names = [n for n in ORDER if n in data]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for name in names:
        colour = colour_of(name)
        stack = []
        for rep in sorted(data[name]):
            f = data[name][rep]['_dir'] / 'analysis' / 'rmsf_residue.xvg'
            if f.exists():
                x, y = read_xvg(f)
                stack.append((x, y))
        if not stack:
            continue
        n = min(len(y) for _, y in stack)
        xs = stack[0][0][:n]
        m = np.mean([y[:n] for _, y in stack], axis=0)
        ax.plot(xs, m, lw=0.8, color=colour, alpha=0.85,
                label=f'{name} (mean of {len(stack)})')
    top = ax.get_ylim()[1]
    ax.axvspan(*FLAP_RANGE, color='#3E7CB1', alpha=0.12, zorder=0)
    ax.text(np.mean(FLAP_RANGE), top, 'flap', fontsize=6,
            ha='center', va='top', color='#3E7CB1')
    for d in DYAD:
        ax.axvline(d, color='#B03A2E', lw=0.7, ls='--', alpha=0.8)
    ax.text(DYAD[1], top, ' catalytic dyad', fontsize=6,
            va='top', color='#B03A2E')
    # The tallest peak is the NME/ACE-capped break where residues 158-167 are
    # unmodelled in 2OHM. Labelling it prevents it being read as a real
    # flexible element of the protein.
    ax.axvline(CAP_RESIDUE, color='#7D6608', lw=0.7, ls='-.', alpha=0.8)
    ax.text(CAP_RESIDUE, top, ' capped chain break\n (158-167 unmodelled)',
            fontsize=5.5, va='top', color='#7D6608')
    ax.set_xlabel('residue (tleap numbering)')
    ax.set_ylabel('backbone RMSF (A)')
    ax.set_title('Flexibility. The dyad is rigid (~0.45 A); the largest peak is '
                 'the capped chain break, not a real protein motion.', loc='left')
    # Below the axes: the upper area carries the region annotations.
    ax.legend(frameon=False, ncol=4, loc='upper center',
              bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_backbone(data, path):
    names = [n for n in ORDER if n in data]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    for name in names:
        colour = colour_of(name)
        for rep in sorted(data[name]):
            f = data[name][rep]['_dir'] / 'analysis' / 'rmsd_backbone.xvg'
            if not f.exists():
                continue
            x, y = read_xvg(f)
            ax.plot(x, y, REP_STYLE.get(rep, '-'), lw=0.6, color=colour,
                    alpha=0.75,
                    label=name if rep == min(data[name]) else None)
    ax.set_xlabel('time (ns)')
    ax.set_ylabel('backbone RMSD (A)')
    ax.set_title('Fold stability control: every system stays near 1.2-1.5 A',
                 loc='left')
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', nargs='*', default=None)
    args = ap.parse_args()

    data = collect(args.systems)
    if not data:
        raise SystemExit('no finished, analysed replicates found')
    OUT.mkdir(exist_ok=True)

    rows = []
    for name in [n for n in ORDER if n in data]:
        for rep in sorted(data[name]):
            d = data[name][rep]
            lg, dy = d['ligand_rmsd_A'], d['dyad_min_distance_A']
            th = d.get('thermodynamics', {})
            row = {
                'system': name, 'arm': ARM_OF.get(name, '?'), 'replicate': rep,
                # recomputed on 10-50 ns
                'backbone_rmsd_mean': d['backbone_rmsd']['mean'],
                'backbone_rmsd_sd': d['backbone_rmsd']['sd'],
                'ligand_rmsd_mean': d['ligand_rmsd']['mean'],
                'ligand_rmsd_sd': d['ligand_rmsd']['sd'],
                'flap_rmsf': d.get('flap_rmsf'),
                'ligand_rmsd_tail_slope_A_per_ns': lg.get('tail_slope_A_per_ns'),
                'dyad_dist_mean': dy['mean'], 'dyad_dist_sd': dy['sd'],
                'dyad_dist_max': dy['max'],
            }
            for c in CUTOFFS:
                row[f'occ_{c:.2f}'] = d['dyad_occupancy_percent'][f'<= {c} A']
            row.update({
                'occ_primary': d['occupancy_primary'],
                'occ_full_traj_3.5': d['occupancy_full_trajectory_3.5A'],
                'block_se': d['block_se'],
                'stationary': d['stationary'],
                'pose_loss': d['pose_loss'],
                'temperature_K': th.get('temperature', {}).get('average'),
                'density_kg_m3': th.get('density', {}).get('average'),
                'seed': d.get('seed'),
            })
            rows.append(row)
    with open(OUT / 'per_replicate.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_system = {}
    for name in [n for n in ORDER if n in data]:
        reps = sorted(data[name])
        occ = [data[name][r]['occupancy_primary'] for r in reps]
        lig = [data[name][r]['ligand_rmsd']['mean'] for r in reps]
        per_system[name] = {
            'arm': ARM_OF.get(name, '?'), 'n_replicates': len(occ),
            'occupancy_per_replicate': occ,
            'occupancy_mean': round(st.fmean(occ), 2),
            'occupancy_median': round(st.median(occ), 2),
            'occupancy_min': round(min(occ), 2), 'occupancy_max': round(max(occ), 2),
            'occupancy_range': round(max(occ) - min(occ), 2),
            'occupancy_sweep_mean': {
                f'<= {c} A': round(st.fmean([data[name][r]['dyad_occupancy_percent'][f'<= {c} A']
                                             for r in reps]), 2)
                for c in CUTOFFS},
            'ligand_rmsd_per_replicate': [round(v, 2) for v in lig],
            'ligand_rmsd_mean': round(st.fmean(lig), 3),
            'flap_rmsf_mean': round(st.fmean([data[name][r]['flap_rmsf']
                                              for r in reps]), 3),
            'pose_loss_replicates': sum(1 for r in reps if data[name][r]['pose_loss']),
            'non_stationary_replicates': sum(1 for r in reps
                                             if not data[name][r]['stationary']),
        }

    # Arm level. Reported as the mean over LIGANDS, never over trajectories:
    # three replicates of one ligand say nothing about a different ligand.
    per_arm = {}
    for arm in ('pretrained', 'lora', 'reference'):
        mem = [s for s in per_system.values() if s['arm'] == arm]
        if not mem:
            continue
        lig_means = [s['occupancy_mean'] for s in mem]
        per_arm[arm] = {
            'n_ligands': len(mem),
            'n_replicates': sum(s['n_replicates'] for s in mem),
            'per_ligand_occupancy': [round(v, 2) for v in lig_means],
            'arm_mean_of_ligand_means': round(st.fmean(lig_means), 2),
            'arm_min_ligand': round(min(lig_means), 2),
            'arm_max_ligand': round(max(lig_means), 2),
            'worst_single_replicate': round(
                min(v for s in mem for v in s['occupancy_per_replicate']), 2),
            'pose_loss_replicates': f"{sum(s['pose_loss_replicates'] for s in mem)}"
                                    f"/{sum(s['n_replicates'] for s in mem)}",
            'per_ligand_mean_ligand_rmsd': [s['ligand_rmsd_mean'] for s in mem],
        }

    ref_occ = [v for n, s in per_system.items() if s['arm'] == 'reference'
               for v in s['occupancy_per_replicate']]
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'dyad_model': 'HDD (Asp32 protonated, Asp228 deprotonated)',
        'production': '50 ns, 4 fs with hydrogen mass repartitioning, 3 replicates',
        'conventions': {
            'equilibration_discarded_ns': EQUIL_NS,
            'primary_cutoff_A': PRIMARY,
            'cutoff_sweep_A': CUTOFFS,
            'pose_loss': f'occupancy <= {POSE_LOSS_AT} A below '
                         f'{POSE_LOSS_BELOW}% (a dissociation event). Judged at '
                         f'{POSE_LOSS_AT} A and not at {PRIMARY} A, which would '
                         f'mislabel a ligand sitting just outside the tighter '
                         f'cutoff without ever leaving the site.',
            'stationary': f'standard error of occupancy across four 10 ns '
                          f'blocks of the retained window <= {BLOCK_SE_MAX} points',
            'why_recomputed': 'Occupancy here is recomputed from '
                              'mindist_dyad.xvg on the retained window. The '
                              'dyad_occupancy_percent block inside each '
                              "replicate's summary.json covers the full 50 ns "
                              'with no discard and is retained only as '
                              'occ_full_traj_3.5 for comparison.',
            'matches': 'figures/scripts/prep_data.py (identical choices)',
        },
        'occupancy_definition': f'% of retained frames ({EQUIL_NS}-50 ns) with '
                                f'any ligand atom within {PRIMARY} A of an '
                                f'Asp32/Asp228 carboxyl O',
        'per_arm': per_arm,
        'per_system': per_system,
        'reference_noise_floor': {
            'occupancy_values': ref_occ,
            'min': round(min(ref_occ), 2) if ref_occ else None,
            'max': round(max(ref_occ), 2) if ref_occ else None,
            'interpretation': ('Clinical drugs under identical treatment. A '
                               'generated ligand inside this band is '
                               'indistinguishable from a real inhibitor on this '
                               'observable; one far below it is interpretably '
                               'worse. Finer ranking is not supported.'),
        },
        'statistics_note': ('No between-arm p-value is reported. The unit of '
                            'replication is the ligand (n=3 per arm); pooling '
                            'the nine trajectories per arm would be '
                            'pseudo-replication. With 3 v 3 the exact '
                            'two-sided Mann-Whitney floor is p = 0.100, so a '
                            'p-value cannot distinguish complete separation '
                            'from a weak effect and quoting one would be '
                            'theatre. The separation is reported '
                            'descriptively.'),
    }
    (OUT / 'md_report.json').write_text(json.dumps(report, indent=2))

    print('figures:')
    for fn, f in (('fig_dyad_timeseries.png', fig_dyad_timeseries),
                  ('fig_ligand_rmsd.png', fig_ligand_rmsd),
                  ('fig_dyad_occupancy.png', fig_occupancy),
                  ('fig_rmsf.png', fig_rmsf),
                  ('fig_backbone_rmsd.png', fig_backbone)):
        f(data, OUT / fn)
        print(f'  {OUT / fn}')

    print('\ntables:')
    print(f'  {OUT / "per_replicate.csv"}')
    print(f'  {OUT / "md_report.json"}')
    print(f'\nsystems analysed: {len(per_system)}  '
          f'replicates: {sum(s["n_replicates"] for s in per_system.values())}  '
          f'window: {EQUIL_NS:.0f}-50 ns  primary cutoff: {PRIMARY} A')
    print(f'  {"system":<14} {"arm":<11} {"occ min-max":>13} {"mean":>6} '
          f'{"ligRMSD":>8} {"poseloss":>9} {"nonstat":>8}')
    for n, s in per_system.items():
        print(f'  {n:<14} {s["arm"]:<11} '
              f'{s["occupancy_min"]:>5.1f}-{s["occupancy_max"]:<7.1f} '
              f'{s["occupancy_mean"]:>6.1f} {s["ligand_rmsd_mean"]:>8.2f} '
              f'{s["pose_loss_replicates"]:>6}/{s["n_replicates"]} '
              f'{s["non_stationary_replicates"]:>6}/{s["n_replicates"]}')
    print('\narm means (mean over ligand means, never over trajectories):')
    for a, s in per_arm.items():
        print(f'  {a:<11} n={s["n_ligands"]} ligands  '
              f'occ {s["arm_mean_of_ligand_means"]:>5.1f}%  '
              f'ligands {s["per_ligand_occupancy"]}  '
              f'worst replicate {s["worst_single_replicate"]:.1f}%  '
              f'pose loss {s["pose_loss_replicates"]}')


if __name__ == '__main__':
    main()
