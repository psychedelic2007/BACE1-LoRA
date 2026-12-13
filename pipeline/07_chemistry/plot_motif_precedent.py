#!/usr/bin/env python3
"""Figure: ring-system precedent of the generated BACE1 cohorts in PubChem.

Answers the reviewer charge that a generated molecule's condensed ring system is
"unknown in PubChem, or Zinc database".  For every distinct ring-system assembly
(rings merged across fused AND spiro junctions, substituents stripped) present in
the 500 LoRA-adapted and 496 unadapted molecules, we count

  * how many of the 500 adapted molecules contain it,
  * how many of the 5,884 curated ChEMBL BACE1 ligands contain it,
  * how many PubChem compounds contain it (PUG-REST fastsubstructure, cap 10,000).

Only substituent-stripped ring skeletons were transmitted to PubChem; no
candidate molecule was sent in full, and no user or project identifier was sent.

Panels
  A  PubChem precedent of the 20 most common ring systems in the adapted cohort.
  B  Per-molecule worst case: precedent of each molecule's RAREST ring system -
     the number that decides whether a molecule is "unprecedented".
  C  PubChem precedent vs BACE1-specific precedent, so motifs well known to
     chemistry but new to this target are visible as such.

Outputs PNG + PDF + the underlying table (the table view is also the contrast
relief required for the warm series colour).
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import csv, io, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

sys.path.insert(0, BACE1_ROOT)
from audit_reviewer_chemistry import ring_systems, neutralize, ROOT
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog('rdApp.*')

SCRATCH = os.environ.get(
    "MOTIF_SCRATCH", os.path.join(tempfile.gettempdir(), "bace1_motifs"))
OUTDIR = os.path.join(ROOT, 'bace1_chemistry_analysis')
CAP = 10000
LEADS = {'BACE1_LORA_0040', 'BACE1_LORA_0117', 'BACE1_LORA_0342', 'BACE1_LORA_0145'}

# ---------------------------------------------------------------- design tokens
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'   # validated slots 1-3
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.titlesize': 9,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'pdf.fonttype': 42,
})

# ---------------------------------------------------------------- data
counts = {}
for line in open(f'{SCRATCH}/counts.tsv'):
    p = line.rstrip('\n').split('\t')
    if len(p) == 2 and p[1].isdigit():
        counts[p[0]] = int(p[1])

meta = json.load(open(f'{SCRATCH}/motifs_dedup.json'))
motifs = [dict(m, pubchem=counts[m['query']]) for m in meta['motifs'] if m['query'] in counts]
missing = [m['query'] for m in meta['motifs'] if m['query'] not in counts]
if missing:
    print(f'WARNING: {len(missing)} motifs have no PubChem count: {missing}', file=sys.stderr)


def queryable(smi):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetNumExplicitHs(0); a.SetNoImplicit(False); a.SetNumRadicalElectrons(0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def load(path, smicol, idcol):
    out = []
    with open(path) as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            m = Chem.MolFromSmiles(row[smicol])
            if m is None:
                continue
            out.append((row.get(idcol) or f'row{i}', neutralize(m) or m))
    return out


lora = load(f'{ROOT}/bace1_docking_selection/lora/selected_500.csv', 'canonical_smiles', 'candidate_id')
pre = load(f'{ROOT}/bace1_docking_selection/pretrained/selected_500.csv', 'canonical_smiles', 'candidate_id')


def per_molecule_min(mols, fused_only=False):
    """Precedent of each molecule's least-precedented ring system.

    fused_only=False  -> the whole spiro+fused ring ASSEMBLY (hardest test)
    fused_only=True   -> each CONDENSED ring system on its own, which is the
                         object the reviewer's charge was actually about
    """
    vals, ids, zero, incomplete = [], [], [], []
    for mid, m in mols:
        qs = [queryable(s) for s in ring_systems(m, fused_only=fused_only)]
        if any(q is None or q not in counts for q in qs):
            incomplete.append(mid)
            continue
        cs = [counts[q] for q in qs]
        if not cs:
            continue
        vals.append(min(cs)); ids.append(mid)
        if min(cs) == 0:
            zero.append(mid)
    return np.array(vals), ids, zero, incomplete


min_lora, id_lora, zero_lora, inc_lora = per_molecule_min(lora)
min_pre, id_pre, zero_pre, inc_pre = per_molecule_min(pre)
fus_lora, fid_lora, fzero_lora, finc_lora = per_molecule_min(lora, fused_only=True)
fus_pre, fid_pre, fzero_pre, finc_pre = per_molecule_min(pre, fused_only=True)

n_all = len(motifs)
n_found = sum(1 for m in motifs if m['pubchem'] > 0)
n_absent = n_all - n_found

# ---------------------------------------------------------------- thumbnails
def thumb(smi, w=460, h=300):
    mol = Chem.MolFromSmiles(smi)
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 1.4
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return np.array(Image.open(io.BytesIO(d.GetDrawingText())).convert('RGBA'))


def n_rings(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetRingInfo().NumRings() if m else 0


topA = sorted([m for m in motifs if m['n_lora'] > 0 and n_rings(m['query']) >= 2],
              key=lambda m: -m['n_lora'])[:14]

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(7.5, 9.0), dpi=200)
gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.00], height_ratios=[1, 1],
                      left=0.275, right=0.975, top=0.828, bottom=0.058,
                      wspace=0.46, hspace=0.30)
axA = fig.add_subplot(gs[:, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 1])

# ---- Panel A ----------------------------------------------------------------
y = np.arange(len(topA))[::-1]
axA.barh(y, [m['pubchem'] for m in topA], height=0.56, color=BLUE, zorder=3,
         edgecolor='white', linewidth=0.6)
axA.set_xscale('symlog', linthresh=1, linscale=0.35)
axA.set_xlim(0, 10 ** 5.0)
axA.set_ylim(-0.95, len(topA) - 0.05)
axA.set_yticks([])
axA.set_xticks([0, 1, 10, 100, 1000, 10000])
axA.set_xticklabels(['0', '1', '10', '100', '1,000', '10,000'])
axA.set_xlabel('PubChem compounds containing the ring system', color=INK)
axA.set_title('A  The condensed and spiro ring systems\n'
              '     the adapted model builds with', loc='left')
axA.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
axA.set_axisbelow(True)
axA.spines['left'].set_visible(False)

for yi, m in zip(y, topA):
    n = m['pubchem']
    lbl = f'≥{CAP:,}' if n >= CAP else (f'{n:,}' if n else 'not in PubChem')
    axA.text(max(n, 0.9) * (1.6 if n else 1.0), yi, lbl, va='center', ha='left',
             fontsize=7.2, color=ORANGE if n == 0 else INK, zorder=4,
             fontweight='bold' if n == 0 else 'normal')
    ab = AnnotationBbox(OffsetImage(thumb(m['query']), zoom=0.098), (0, yi),
                        xybox=(-64, 0), xycoords=('axes fraction', 'data'),
                        boxcoords='offset points', box_alignment=(0.5, 0.5),
                        frameon=False, annotation_clip=False)
    axA.add_artist(ab)
    axA.annotate(f"{m['n_lora']}/500", (0, yi), xytext=(-128, 4),
                 xycoords=('axes fraction', 'data'), textcoords='offset points',
                 va='center', ha='left', fontsize=7, color=INK2, annotation_clip=False)
    if m['in_leads']:
        axA.annotate('in an MD lead', (0, yi), xytext=(-128, -8),
                     xycoords=('axes fraction', 'data'), textcoords='offset points',
                     va='center', ha='left', fontsize=6.2, color=BLUE, annotation_clip=False)
for xo, txt in ((-128, 'adapted\nmolecules'), (-85, 'ring system')):
    axA.annotate(txt, (0, y[0]), xytext=(xo, 20), xycoords=('axes fraction', 'data'),
                 textcoords='offset points', va='bottom', ha='left', fontsize=6.8,
                 color=INK2, style='italic', annotation_clip=False)

# ---- Panel B: survival curve of the per-molecule worst case ------------------
def survival(v, grid):
    return np.array([(v >= g).sum() / len(v) * 100 for g in grid])


grid = np.unique(np.concatenate([np.logspace(0, np.log10(CAP), 200), [CAP]]))
series = [(fus_lora, BLUE, (0, (4, 2)), 'adapted, condensed rings'),
          (min_lora, BLUE, 'solid', 'adapted, whole assemblies'),
          (min_pre, ORANGE, 'solid', 'unadapted, whole assemblies')]
for v, color, ls, name in series:
    axB.plot(grid, survival(v, grid), lw=2, color=color, zorder=3, linestyle=ls,
             solid_capstyle='round', label=f'{name} (n={len(v)})')
axB.set_xscale('log')
axB.set_xlim(1, CAP * 1.05)
axB.set_ylim(0, 103)
axB.set_xlabel("PubChem compounds with a molecule's\nRAREST ring system", color=INK, fontsize=7.4)
axB.set_ylabel('% of cohort at or above', color=INK, fontsize=7.4)
axB.set_title('B  Worst case per molecule', loc='left', fontsize=8.5)
axB.grid(True, color=GRID, lw=0.6, zorder=0)
axB.set_axisbelow(True)
axB.legend(frameon=False, fontsize=6.0, loc='lower left', handlelength=2.0,
           labelspacing=0.3, borderpad=0.1)
frac0_l = 100 * len(zero_lora) / max(len(min_lora), 1)
frac0_p = 100 * len(zero_pre) / max(len(min_pre), 1)
fz_l = 100 * (1 - len(fzero_lora) / max(len(fus_lora), 1))
fz_p = 100 * (1 - len(fzero_pre) / max(len(fus_pre), 1))

# ---- Panel C ----------------------------------------------------------------
sel = [m for m in motifs if m['n_lora'] > 0]
xs = np.array([m['pubchem'] for m in sel], float)
ys = np.array([m['n_chembl_bace1'] for m in sel], float)
ns = np.array([m['n_lora'] for m in sel], float)
axC.scatter(xs, ys, s=8 + 2.2 * ns, facecolor=BLUE, alpha=0.45,
            edgecolor='white', linewidth=0.7, zorder=3)
axC.set_xscale('symlog', linthresh=1, linscale=0.35)
axC.set_yscale('symlog', linthresh=1, linscale=0.35)
axC.set_xlim(0, 10 ** 4.9)
axC.set_ylim(0, 10 ** 4.5)
axC.set_xticks([0, 1, 100, 10000]); axC.set_xticklabels(['0', '1', '100', '10,000'])
axC.set_yticks([0, 1, 10, 100, 1000]); axC.set_yticklabels(['0', '1', '10', '100', '1,000'])
axC.axhline(0, color=ORANGE, lw=1.6, zorder=2)
axC.set_xlabel('PubChem compounds with the ring system', color=INK, fontsize=7.4)
axC.set_ylabel('ChEMBL BACE1 ligands with it (of 5,884)', color=INK, fontsize=7.4)
axC.set_title('C  Chemistry vs BACE1', loc='left', fontsize=8.5)
axC.grid(True, color=GRID, lw=0.6, zorder=0)
axC.set_axisbelow(True)
axC.text(0.025, 0.055, 'no precedent in the BACE1 reference set',
         transform=axC.transAxes, ha='left', va='bottom', fontsize=6.4, color=ORANGE)
axC.text(0.035, 0.975, 'area ∝ molecules in the\nadapted cohort',
         transform=axC.transAxes, ha='left', va='top', fontsize=6.4, color=INK2, style='italic')

LABELS = {
    'C1=NC1': ('2H-azirine\nof lora_0040', (-10, 26), 'right'),
    'C1=NC2(CO1)c1ccccc1OCC21COC1': ('dispiro core of\nlora_0040/0117/0145', (-6, 13), 'right'),
    'C1CCC2(CC2)OC1': ('spiro-oxane\nof lora_0117', (-14, 62), 'right'),
    'C1=NC2(ON1)c1ccccc1CC21CCCCC1': ('lora_0342 core', (8, 10), 'left'),
}
for m in sel:
    if m['query'] in LABELS:
        txt, off, ha = LABELS[m['query']]
        axC.annotate(txt, (m['pubchem'], m['n_chembl_bace1']), textcoords='offset points',
                     xytext=off, ha=ha, va='center', fontsize=6.6, color=INK,
                     arrowprops=dict(arrowstyle='-', lw=0.7, color=INK2, shrinkA=0, shrinkB=3))

# ---- headline ---------------------------------------------------------------
fig.text(0.012, 0.988, 'The generated ring systems are chemically precedented',
         fontsize=11.5, fontweight='bold', color=INK, va='top')
sub = (f'{n_found} of {n_all} distinct ring systems in the two generated cohorts (500 LoRA-adapted, 496 unadapted) are\n'
       f'present in PubChem. Taken one condensed ring system at a time, {fz_l:.1f}% of adapted and {fz_p:.1f}% of unadapted\n'
       f'molecules are fully precedented; demanding each whole fused+spiro assembly as one query, {100-frac0_l:.1f}% and {100-frac0_p:.1f}%.\n'
       f'Substituents are stripped, so every query is the bare skeleton. Counts capped at {CAP:,} records\n'
       f'(PubChem PUG-REST fastsubstructure, retrieved 2026-12-12).')
fig.text(0.012, 0.958, sub, fontsize=6.8, color=INK2, va='top', linespacing=1.5)

os.makedirs(OUTDIR, exist_ok=True)
png = os.path.join(OUTDIR, 'figure_motif_precedent.png')
pdf = os.path.join(OUTDIR, 'figure_motif_precedent.pdf')
fig.savefig(png, dpi=400)
fig.savefig(pdf)

# ---- table view -------------------------------------------------------------
tbl = os.path.join(OUTDIR, 'motif_precedent_table.csv')
with open(tbl, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['ring_system_skeleton', 'pubchem_compounds', 'pubchem_count_capped',
                'n_adapted_of_500', 'n_unadapted_of_496', 'n_chembl_bace1_of_5884',
                'present_in_md_leads', 'source_skeletons'])
    for m in sorted(motifs, key=lambda m: (-m['n_lora'], -m['pubchem'])):
        w.writerow([m['query'], m['pubchem'], int(m['pubchem'] >= CAP), m['n_lora'],
                    m['n_pre'], m['n_chembl_bace1'], ';'.join(m['in_leads']),
                    ';'.join(m['skeletons'])])

mol = os.path.join(OUTDIR, 'motif_precedent_per_molecule.csv')
with open(mol, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['candidate_id', 'arm', 'min_pubchem_precedent_of_its_ring_systems'])
    for ids, vals, arm in ((id_lora, min_lora, 'adapted'), (id_pre, min_pre, 'unadapted')):
        for i, v in zip(ids, vals):
            w.writerow([i, arm, int(v)])

# ---- machine-readable summary ----------------------------------------------
summary = {
    'retrieved': '2026-12-12',
    'cap': CAP,
    'n_motifs': n_all,
    'n_motifs_in_pubchem': n_found,
    'n_motifs_absent': n_absent,
    'assembly': {
        'adapted': {'n': int(len(min_lora)), 'zero': int(len(zero_lora)),
                    'pct_fully_precedented': round(100 - frac0_l, 1),
                    'median': int(np.median(min_lora))},
        'unadapted': {'n': int(len(min_pre)), 'zero': int(len(zero_pre)),
                      'pct_fully_precedented': round(100 - frac0_p, 1),
                      'median': int(np.median(min_pre))},
    },
    'condensed': {
        'adapted': {'n': int(len(fus_lora)), 'zero': int(len(fzero_lora)),
                    'pct_fully_precedented': round(fz_l, 1),
                    'median': int(np.median(fus_lora))},
        'unadapted': {'n': int(len(fus_pre)), 'zero': int(len(fzero_pre)),
                      'pct_fully_precedented': round(fz_p, 1),
                      'median': int(np.median(fus_pre))},
    },
    'zero_precedent_motifs': [
        {'query': m['query'], 'n_lora': m['n_lora'], 'n_pre': m['n_pre']}
        for m in sorted([m for m in motifs if m['pubchem'] == 0],
                        key=lambda m: -(m['n_lora'] + m['n_pre']))],
    'lead_motifs': [
        {'query': m['query'], 'pubchem': m['pubchem'], 'n_chembl_bace1': m['n_chembl_bace1'],
         'n_lora': m['n_lora'], 'in_leads': m['in_leads']}
        for m in motifs if m['in_leads']],
}
json.dump(summary, open(os.path.join(OUTDIR, 'motif_precedent_summary.json'), 'w'), indent=1)

# ---- console summary --------------------------------------------------------
print(f'distinct motifs with a count : {n_all}  (absent from PubChem: {n_absent})')
for v, z, inc, arm in ((min_lora, zero_lora, inc_lora, 'adapted'),
                       (min_pre, zero_pre, inc_pre, 'unadapted')):
    print(f'{arm:9s} n={len(v)} worst-case precedent: min={int(v.min()):,} '
          f'p5={int(np.percentile(v,5)):,} median={int(np.median(v)):,} | '
          f'molecules with a zero-precedent ring system: {len(z)} | uncounted: {len(inc)}')
for v, z, arm in ((fus_lora, fzero_lora, 'adapted'), (fus_pre, fzero_pre, 'unadapted')):
    print(f'{arm:9s} CONDENSED-ring worst case: min={int(v.min()):,} '
          f'median={int(np.median(v)):,} | molecules with a zero-precedent condensed ring: {len(z)}')
print('zero-precedent motifs:')
for m in sorted([m for m in motifs if m['pubchem'] == 0], key=lambda m: -(m['n_lora'] + m['n_pre'])):
    print(f"   lora={m['n_lora']:3d} pre={m['n_pre']:3d} bace1={m['n_chembl_bace1']:3d}  {m['query']}")
fused_q = set()
for _, m in lora + pre:
    for sk in ring_systems(m, fused_only=True):
        q = queryable(sk)
        if q:
            fused_q.add(q)
print('condensed ring systems absent from PubChem:',
      [q for q in sorted(fused_q) if counts.get(q, 1) == 0])
print('leads among zero-precedent molecules:', sorted(set(zero_lora) & LEADS) or 'none')
print('wrote', png, pdf, tbl, mol, sep='\n  ')
