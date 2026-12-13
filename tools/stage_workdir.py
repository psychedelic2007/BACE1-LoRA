#!/usr/bin/env python3
"""Copy this repository's shipped data into $BACE1_ROOT, in the layout the
pipeline scripts expect.

The scripts resolve their inputs as siblings under $BACE1_ROOT
(bace1_milestone2/, bace1_dataset/, bace1_docking/, ...), which is not how the
files are arranged for browsing under data/. This stages one into the other,
so a fresh clone can redraw the figures without running the pipeline.

Usage:  BACE1_ROOT=/path/to/workdir python tools/stage_workdir.py
"""
import os
import shutil
import sys

ROOT = os.environ.get("BACE1_ROOT")
if not ROOT:
    sys.exit("Set BACE1_ROOT first:  export BACE1_ROOT=$PWD/workdir")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (path in this repository, directory it belongs to under $BACE1_ROOT)
FILES = [
    ('data/analysis/admetlab_panel_per_molecule.csv', 'bace1_admetlab_panel'),
    ('data/analysis/admetlab_panel_tests.csv', 'bace1_admetlab_panel'),
    ('data/analysis/all_parents.csv', 'bace1_docking'),
    ('data/analysis/blind_docking_poses.csv', 'bace1_blind_docking'),
    ('data/analysis/blind_docking_summary.csv', 'bace1_blind_docking'),
    ('data/analysis/bond_geometry_outliers.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/chemistry_behaviour_link.csv', '.'),
    ('data/analysis/chemistry_behaviour_link.json', '.'),
    ('data/analysis/cohort_chemistry_per_molecule.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/cohort_chemistry_per_run.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/motif_precedent_per_molecule.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/motif_precedent_table.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/per_molecule_tanimoto.csv', 'bace1_tanimoto_chembl'),
    ('data/analysis/posebusters_check_failures_by_arm.csv', 'bace1_posebusters'),
    ('data/analysis/posebusters_check_summary.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/posebusters_per_candidate.csv', 'bace1_posebusters'),
    ('data/analysis/posebusters_per_parent.csv', 'bace1_posebusters'),
    ('data/analysis/pubchem_skeleton_counts.tsv', 'bace1_chemistry_analysis'),
    ('data/analysis/reference.csv', '.'),
    ('data/analysis/reviewer_chemistry_audit.csv', 'bace1_chemistry_analysis'),
    ('data/analysis/reviewer_chemistry_summary.json', 'bace1_chemistry_analysis'),
    ('data/analysis/tier1_all_replicates.json', 'bace1_md/analysis_tier1_100ns'),
    ('data/curated/bace1_generation_actives.csv', 'bace1_milestone2'),
    ('data/curated/bace1_test.csv', 'bace1_milestone2'),
    ('data/curated/bace1_test.smi', 'bace1_milestone2'),
    ('data/curated/bace1_train.csv', 'bace1_milestone2'),
    ('data/curated/bace1_train.smi', 'bace1_milestone2'),
    ('data/curated/bace1_train_smiles.txt', 'bace1_milestone2'),
    ('data/curated/bace1_val.csv', 'bace1_milestone2'),
    ('data/curated/bace1_val.smi', 'bace1_milestone2'),
    ('data/curated/milestone2_filter_diagnostics.json', 'bace1_milestone2'),
    ('data/curated/milestone2_report.json', 'bace1_milestone2'),
    ('data/dataset/bace1_actives_pAct7.csv', 'bace1_dataset'),
    ('data/dataset/bace1_actives_with_scaffolds.csv', 'bace1_dataset'),
    ('data/dataset/bace1_clean_all.csv', 'bace1_dataset'),
    ('data/dataset/bace1_scaffold_distribution.csv', 'bace1_dataset'),
    ('data/dataset/dataset_summary.csv', 'bace1_dataset'),
    ('data/dataset/inconsistent_compounds.csv', 'bace1_dataset'),
    ('data/dataset/mlc10_nearest_neighbours.csv', 'bace1_dataset'),
    ('data/structures/2ohm_protein.pdb', 'bace1_receptor'),
    ('data/structures/8AP_crystal.pdb', 'bace1_receptor'),
]

copied = missing = 0
for rel, sub in FILES:
    src = os.path.join(REPO, rel)
    if not os.path.exists(src):
        print("  missing from repo: " + rel)
        missing += 1
        continue
    dst_dir = ROOT if sub == "." else os.path.join(ROOT, sub)
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy2(src, os.path.join(dst_dir, os.path.basename(rel)))
    copied += 1

print("staged %d files into %s%s"
      % (copied, ROOT, " (%d missing)" % missing if missing else ""))
print("figures can now be redrawn:  python figures/panels/make_all.py")
