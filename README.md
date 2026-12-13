# LoRA fine-tuning of a target-conditioned generative model — BACE1

Code for the study *"Evaluation of LoRA fine-tuning of a target-conditioned
generative model: chemical, docking and molecular dynamics outcomes for
BACE1."*

DrugGPT was adapted to beta-secretase 1 by low-rank adaptation of 0.64% of its
parameters on 2,421 experimentally tested ChEMBL actives. The two models'
output is then compared at three levels: generated chemistry, AutoDock Vina
docking, and 2.4 µs of unbiased molecular dynamics (24 × 100 ns). The headline
result is that adaptation changes the dynamics — adapted ligands hold the
catalytic aspartyl dyad for 97.5% of frames against 64.1% for unadapted — while
leaving the static docking endpoint indistinguishable between arms.

> **Status.** Manuscript in preparation; authorship, license and citation are
> not yet filled in. See *Before you publish this repository* at the bottom.

---

## Repository layout

```
pipeline/            the study, in the order it was run (stages 00–12)
tools/               stage_workdir.py — put the shipped data where scripts expect it
figures/             figure code, with the frozen per-figure values beside it
  scripts/           composite figure scripts + prep_data.py
  panels/            one panel per file, plus panelstyle.py
  data/, panels/data/  frozen JSON/CSV the panels read
data/                curated corpus and result tables
docs/                runbook, curation policy, figure descriptions, shell history
exploratory/         early one-off scripts and superseded versions, kept for provenance
```

Scripts keep the filenames and the internal `figures/` layout they had when the
study was run, so the recorded commands and the scripts' own relative paths
still work.

---

## Quick start

```bash
git clone <this-repo> && cd bace1-github
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Stage the shipped data into a working directory, then redraw every figure —
no pipeline run needed:

```bash
export BACE1_ROOT="$PWD/workdir"
python tools/stage_workdir.py

python figures/panels/make_all.py        # 49 panels -> figures/final/
python figures/make_composites.py        # lettered composites -> figures/composites/
```

Three panels (fig6b, fig8, fig9) are pose renderings and need VMD with its
bundled Tachyon raytracer on the machine. Render the tiles first, then redraw:

```bash
for set in ext md cpx; do python figures/panels/render_poses.py --set $set; done
python figures/panels/make_all.py
```

The cheapest single check that the environment is right:

```bash
python figures/panels/prep_amidine_audit.py
```

It should report `amidine_any 2058 (85.01%)` — the corpus value quoted in the
manuscript's Table 2.

### Where the data lives

Pipeline stages read and write under the **`BACE1_ROOT`** environment
variable, which should point at a working directory for their outputs. The
pipeline creates its intermediates as siblings there (`bace1_milestone2/`,
`bace1_docking/`, `bace1_md/`, …), which is the layout later stages expect.

Seventeen scripts originally held the author's absolute path; in this copy that
literal is replaced by `BACE1_ROOT`, and nothing else in them was changed. A
script that needs it and does not find it exits with a message rather than
writing to the wrong place.

`tools/stage_workdir.py` copies the data shipped in `data/` into `$BACE1_ROOT`
under the directory names the scripts expect, which is why the figures redraw
from a clone with no pipeline run.

The **frozen figure values** are the exception: they live beside the figure
code, in `figures/data/` and `figures/panels/data/`, because that is where the
panel scripts look for them.

---

## The pipeline

| Stage | Scripts | What it does |
|---|---|---|
| `00_acquire` | `download_chembl_data.py`, `revised_extraction.py` | Pull BACE1 (CHEMBL4822) IC50/Ki activity records from the ChEMBL web service. |
| `01_curate_assays` | `classify_bace1_assays.py`, `audit_bace1_assay.py`, `validate_bace1_assays.py`, `final_bace1_bounded_review.py` | Assay-level curation: classify each record by assay context (direct biochemical BACE1 / cellular / dual BACE1–BACE2), then a conservative bounded manual review. Policy in `docs/POLICY.md`. |
| `02_build_dataset` | `prepare_bace1_milestone2_v102.py` | Standardise structures, aggregate to one activity per compound, apply the pIC50 ≥ 6 active cut, and make the scaffold-disjoint train/val/test split (2,421 / 303 / 303; 0 molecule and 0 scaffold overlap). |
| `03_baseline` | `run_bace1_druggpt_baseline.py` | Generate from unadapted DrugGPT, conditioned on the UniProt P56817 sequence. |
| `04_lora_train` | `train_bace1_druggpt_lora.py` | Train the LoRA adapter (rank 8, alpha 16, dropout 0.05; 811,008 trainable parameters). |
| `05_generate_compare` | `compare_bace1_milestone5.py`, `export_generated_smiles.py` | Generate from the adapted model and run the controlled post-hoc comparison, across three seeds (42/43/44). |
| `06_select_novel` | `select_bace1_novel_500.py`, `analyze_nn_similarity.py`, `analyze_chembl_tanimoto.py` | Drug-likeness screen and novelty selection; nearest-neighbour and Tanimoto distance of each cohort to the training corpus. |
| `07_chemistry` | `analyze_cohort_chemistry.py`, `analyze_admetlab_panel.py`, `audit_reviewer_chemistry.py`, `plot_motif_precedent.py`, `chemistry_behaviour_link.py` | Pharmacophore, stereochemistry and physicochemical comparison; ring-system precedent in PubChem; chemical-plausibility audit. |
| `08_structure_prep` | `prepare_bace1_ligands_3d_v3.py`, `prepare_docking_ready_ligands.py`, `audit_bond_geometry.py`, `graft_loop.py`, `prep_receptor_md.py` | 3D embedding with a bond-geometry gate; receptor preparation from PDB 2OHM, including grafting the unmodelled 158–167 loop from 2G94 chain A. |
| `09_docking` | `dock_cohorts.py`, `validate_redock_8ap.py`, `blind_dock_sites.py`, `analyze_docking.py`, `extract_pose.py`, `refix_lora_0040.py`, `plot_blind_docking.py` | AutoDock Vina 1.2.7, exhaustiveness 32, 9 poses; co-crystal redocking control (8AP) and whole-protein blind docking for site selectivity. |
| `10_pose_validation` | `run_posebusters.py`, `plot_posebusters_validation.py` | PoseBusters checks on the top pose of every docked candidate. |
| `11_md` | `build_md_system.py`, `analyse_trajectory.py`, `aggregate_md_analysis.py`, `tier1_*`, `regen_*`, `md_geom_audit.py`, `bond_traj.py`, `traj_planarity.py` | GROMACS 2023, TIP3P, truncated octahedral box with 10 Å padding, triplicate 100 ns per system; dyad occupancy, hydrogen bonding, RMSD/RMSF, MM-PBSA decomposition. |
| `12_manuscript` | `assemble.py`, `make_supplementary.py`, `md_to_docx.py` | Assemble the manuscript and supplementary information from the section Markdown files. |

Most stages take `--help`. Stage 00, and several analysis and plotting scripts,
take no arguments and resolve fixed paths under `$BACE1_ROOT`.

`docs/RUNBOOK.md` gives the exact commands. Stages 00–05 are transcribed
verbatim from the recorded shell history; the later stages were not captured
there, so use `--help` and each script's docstring, which states what it reads
and writes.

---

## Figures

Figures are built in two steps, and the split is deliberate:

1. **Freeze the numbers.** `figures/scripts/prep_data.py`,
   `prep_screen_survival.py`, `prep_seed_replication.py` and the
   `figures/panels/prep_*.py` scripts compute every value a figure needs and
   write it to `figures/data/` and `figures/panels/data/`.
2. **Draw.** Each panel script reads only those frozen files, so a figure
   cannot silently disagree with the number quoted in the text.

```bash
python tools/stage_workdir.py          # put the shipped data where scripts look
python figures/panels/make_all.py      # draw all 49 panels into figures/final/
python figures/make_composites.py      # assemble the lettered composites
python figures/scripts/prep_data.py    # recompute frozen values (needs a full pipeline run)
```

Step 2 runs from a clone; step 1 needs a full pipeline run, including the MD
trajectories, and writes into `$BACE1_ROOT/figures/data`, from which you copy
over `figures/data/` to make new values take effect. Panels carry no panel
letter — the letter is drawn by `make_composites.py`. Shared style is
in `figures/panels/panelstyle.py` and `figures/scripts/figstyle.py`; the
palette there was checked for lightness band, chroma floor,
colour-vision-deficiency separation and contrast, and the docstring asks you
not to substitute hues without re-running that check.

`docs/FIGURES.md` and `docs/FIGURE_DESCRIPTIONS.txt` describe what each panel
shows and which replicates it rests on.

---

## What is and is not in this repository

**Included** — all analysis, generation, docking, MD-analysis and figure code,
plus the small derived data the figures and chemistry analyses read:

| Path | Contents |
|---|---|
| `data/curated` | the scaffold-disjoint train/val/test split and its integrity report |
| `data/dataset` | the curated actives, scaffold distribution and dataset summary |
| `data/analysis` | chemistry, PoseBusters, blind-docking, docking-parent and ADMET result tables |
| `data/structures` | the 2OHM receptor and the 8AP crystal ligand, for pose rendering |
| `figures/poses` | the 22 docked-pose PDBs the pose panels are rendered from |
| `figures/data`, `figures/panels/data` | the frozen per-figure values |

All 49 panels and all 7 composites were verified to rebuild from a fresh copy
of this repository, with VMD present for the three pose panels.

**Excluded** for size, and regenerable by the stage named:

| Not included | Size | Regenerate with |
|---|---|---|
| `raw_chembl_bace1.csv` | 35 MB | stage `00_acquire` |
| MD trajectories | ~43 GB | stage `11_md` |
| Docking poses and PDBQT sets | ~87 MB | stage `09_docking` |
| Prepared 3D ligand sets | ~24 MB | stage `08_structure_prep` |
| Model weights and the LoRA adapter | — | stage `04_lora_train` |
| Reference PDFs | ~19 MB | not ours to redistribute |

`.gitignore` already covers these patterns, so running the pipeline inside a
clone will not stage gigabytes by accident.

---

## Environment

Versions as the study was run, from the manuscript's Methods and the frozen
training config:

| | |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.15.0+cu132 |
| transformers | 4.57.6 |
| PEFT | 0.21.2 |
| RDKit | 2026.09.2 |
| NumPy | 1.26.4 |
| AutoDock Vina | 1.2.7 (Python bindings) |
| GROMACS | 2023 |

`requirements.txt` pins the Python packages. AutoDock Vina and GROMACS are
external binaries and are not installed by pip. MD analysis additionally uses
MDAnalysis, and the energy decomposition uses `gmx_MMPBSA`; both were run in
their own virtual environment.

LoRA training used a CUDA GPU in bf16. The script warns and continues on CPU,
where it is very slow.

---

## Reproducibility notes

- **Seeds.** Generation was run at seeds 42, 43 and 44, and every cross-arm
  claim in the manuscript reports how many of the three reproduce it. Dataset
  splitting used seed 42.
- **Split integrity.** The split is scaffold-disjoint, verified at 0 molecule
  overlap and 0 Bemis–Murcko scaffold overlap, so the comparison measures
  generalisation across chemotypes rather than interpolation within them. The
  check is recorded in the stage-02 output `milestone2_report.json`, a copy of
  which is in `data/curated/`.
- **Hyperparameters.** `docs/RUNBOOK.md` reproduces the recorded command lines,
  which show `--epochs 3`; the published run used 10 epochs. The
  `training_config.json` written by stage 04 is the authority for what was
  actually run.
- **`exploratory/`** holds early curation one-offs (`clean_chembl.py`,
  `step1c_1d_1e.py`, `diagnostic.py`, `additional_after_step1e_check.py`) and
  superseded script versions (`prepare_bace1_milestone2.py`,
  `prepare_bace1_ligands_3d.py` and its `_v2`). They are not part of the
  pipeline and are kept only so the record is complete. The `_v3` ligand-prep
  script is the one used; an earlier version recorded prepared SMILES before
  protonation, which the Methods notes.

---

## Before you publish this repository

Four things are deliberately left blank rather than guessed:

1. **`LICENSE`** — there is none. Without one, nobody may legally reuse the
   code. MIT or BSD-3-Clause is usual for analysis code of this kind.
2. **Authorship and corresponding author** — still *"(To be completed.)"* in
   the manuscript.
3. **Citation** — add `CITATION.cff` and the preprint DOI once there is one.
4. **Data availability statement** — ChEMBL and PDB accessions are named in the
   Methods; point this README at the archived preprint when it exists.
