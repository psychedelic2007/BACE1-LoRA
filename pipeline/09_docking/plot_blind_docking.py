#!/usr/bin/env python3
"""Figure: site selectivity from whole-protein (blind) docking.

For each ligand, every pose returned by a blind dock over the entire receptor is
plotted by its Vina score against its distance to the catalytic dyad. If a
ligand prefers the catalytic site, its best-scoring poses sit in the shaded
region on the left. The margin between the best catalytic pose and the best pose
anywhere else is the quantity the reviewer asked for.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = BACE1_ROOT
SRC = f'{ROOT}/bace1_blind_docking'
OUTDIR = f'{ROOT}/bace1_chemistry_analysis'
CUTOFF = 5.0

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.titlesize': 8.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'pdf.fonttype': 42,
})

poses = pd.read_csv(f'{SRC}/blind_docking_poses.csv')
summ = pd.read_csv(f'{SRC}/blind_docking_summary.csv')


def group(name):
    if '8AP' in name:
        return 'control'
    if name.startswith(('lora', 'pre')):
        return 'generated'
    return 'clinical'


poses['group'] = poses.ligand.map(group)
summ['group'] = summ.ligand.map(group)
COL = {'generated': BLUE, 'clinical': ORANGE, 'control': AQUA}

fig = plt.figure(figsize=(7.4, 4.4), dpi=200)
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.085, right=0.975,
                      top=0.80, bottom=0.135, wspace=0.30)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

# ---- A: every blind pose, score vs distance to the dyad ----------------------
axA.axvspan(0, CUTOFF, color=BLUE, alpha=0.08, zorder=0)
for g, sub in poses.groupby('group'):
    axA.scatter(sub.min_dist_to_dyad_O_A, sub.vina_kcal_per_mol, s=16,
                facecolor=COL[g], alpha=0.5, edgecolor='white', linewidth=0.5,
                zorder=3, label=f'{g} (n={sub.ligand.nunique()})')
axA.axvline(CUTOFF, color=INK, lw=1.2, ls=(0, (4, 2)), zorder=4)
axA.set_xscale('symlog', linthresh=5, linscale=0.6)
axA.set_xlim(0, 60)
axA.set_xticks([0, 5, 10, 20, 40])
axA.set_xticklabels(['0', '5', '10', '20', '40'])
axA.set_xlabel('distance from pose to a catalytic-dyad oxygen (Å)', color=INK)
axA.set_ylabel('Vina score (kcal mol⁻¹)', color=INK)
axA.invert_yaxis()
axA.set_title('A  Every pose from a whole-protein search', loc='left')
axA.grid(True, color=GRID, lw=0.6, zorder=1)
axA.set_axisbelow(True)
axA.legend(frameon=False, fontsize=6.8, loc='lower right', handletextpad=0.3)
axA.text(CUTOFF * 0.85, axA.get_ylim()[0], ' catalytic site ', fontsize=6.6,
         color=INK, ha='right', va='bottom')

# ---- B: margin between best catalytic pose and best pose elsewhere ------------
# ligands with no non-catalytic pose at all have no margin to plot; they are the
# strongest case and are drawn at the axis maximum with a hatch
s = summ.copy()
s['no_alternative'] = s.margin_kcal_per_mol.isna()
cap = float(np.nanmax(s.margin_kcal_per_mol)) * 1.12
s['plot_margin'] = s.margin_kcal_per_mol.fillna(cap)
s = s.sort_values(['no_alternative', 'plot_margin'])
y = np.arange(len(s))
bars = axB.barh(y, s.plot_margin, height=0.6,
                color=[COL[g] for g in s.group], edgecolor='white', linewidth=0.6, zorder=3)
for b, n in zip(bars, s.no_alternative):
    if n:
        b.set_alpha(0.32)
axB.axvline(0, color=INK, lw=1.0, zorder=4)
axB.set_yticks(y)
axB.set_yticklabels(s.ligand.str.replace(r' \(.*', '', regex=True), fontsize=7)
axB.set_xlabel('best pose elsewhere − best catalytic pose\n(kcal mol⁻¹; positive = prefers the active site)',
               color=INK, fontsize=7.2)
axB.set_title('B  Site preference margin', loc='left')
axB.grid(True, axis='x', color=GRID, lw=0.6, zorder=0)
axB.set_axisbelow(True)
for yi, (_, r) in zip(y, s.iterrows()):
    if r.no_alternative:
        axB.text(r.plot_margin * 0.5, yi, 'all 20 poses in the site',
                 va='center', ha='center', fontsize=6.4, color=INK, zorder=5)
        continue
    # negative labels go just right of the zero line, clear of the y tick labels
    xt = r.plot_margin + 0.04 if r.plot_margin >= 0 else 0.04
    axB.text(xt, yi, f'{r.margin_kcal_per_mol:+.2f}', va='center', ha='left',
             fontsize=6.6, color=INK, zorder=5)

n_top = int((summ.top_pose_site == 'catalytic').sum())
fig.text(0.012, 0.985, 'Blind docking puts every drug-sized ligand on the catalytic dyad',
         fontsize=11, fontweight='bold', color=INK, va='top')
fig.text(0.012, 0.935,
         f'Each ligand was re-docked into a box enclosing the whole receptor (402 nm³, versus 13.8 nm³ for the '
         f'site-directed run), exhaustiveness 64,\n20 poses. {n_top} of {len(summ)} ligands place their top-ranked '
         f'pose on the catalytic dyad. 8AP, the small co-crystal fragment, is the control that fails:\n'
         f'too little buried surface to be located in a search volume 30× larger.',
         fontsize=6.9, color=INK2, va='top', linespacing=1.55)

os.makedirs(OUTDIR, exist_ok=True)
png, pdf = f'{OUTDIR}/figure_blind_docking.png', f'{OUTDIR}/figure_blind_docking.pdf'
fig.savefig(png, dpi=400)
fig.savefig(pdf)
print(summ[['ligand', 'top_pose_site', 'top_pose_score', 'top_pose_dyad_dist_A',
            'n_poses_catalytic', 'best_catalytic', 'best_other_site',
            'margin_kcal_per_mol']].to_string(index=False))
print('\nwrote', png, pdf, sep='\n  ')
