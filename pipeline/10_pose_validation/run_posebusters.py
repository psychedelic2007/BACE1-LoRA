#!/usr/bin/env python3
"""
PoseBusters validation of the top Vina pose for every docked candidate
(pretrained arm, LoRA arm, and the 5 reference ligands) against 2OHM.

Pose reconstruction: Vina PDBQT loses bond orders, so each pose is rebuilt with
Meeko from the SMILES stored in the PDBQT header (preserves stereo + charges),
keeping the docked coordinates of MODEL 1 (top-ranked pose).

PoseBusters "dock" config: no reference ligand needed. Checks chemical validity,
geometry, intramolecular clashes/strain, protein-ligand clashes, volume overlap.

Aggregation follows POLICY A3: the unit is the PARENT, never best-of-isomers.
  - primary:     mean fraction of a parent's isomers passing (per-parent)
  - sensitivity: first isomer only (immune to isomer multiplicity)
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from scipy import stats
from meeko import PDBQTMolecule, RDKitMolCreate
from posebusters import PoseBusters

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DOCK = ROOT / "bace1_docking"
PROT = ROOT / "bace1_receptor" / "2ohm_receptor_prepared.pdb"
OUT = ROOT / "bace1_posebusters"
OUT.mkdir(exist_ok=True)

cand = pd.read_csv(DOCK / "all_candidates.csv")
cand = cand[cand.docked].copy()

mols, ids, failed = [], [], []
for r in cand.itertuples():
    f = DOCK / r.arm / "poses" / f"{r.candidate_id}.pdbqt"
    try:
        pm = PDBQTMolecule.from_file(str(f), skip_typing=True)
        m = RDKitMolCreate.from_pdbqt_mol(pm)[0]  # pose index 0 = top-ranked
        m.SetProp("_Name", r.candidate_id)
        mols.append(m); ids.append(r.candidate_id)
    except Exception as e:
        failed.append((r.candidate_id, repr(e)))
print(f"rebuilt {len(mols)} poses, {len(failed)} failed to rebuild", file=sys.stderr)

sdf = OUT / "top_poses.sdf"
w = Chem.SDWriter(str(sdf))
for m in mols: w.write(m)
w.close()

buster = PoseBusters(config="dock")
full = buster.bust(mols, None, str(PROT), full_report=True)
full.index = ids; full.index.name = "candidate_id"
full.to_csv(OUT / "posebusters_per_candidate_full.csv")
# Official pass/fail = PoseBusters' own boolean checks (full_report=False).
# The full report also carries diagnostic columns (e.g. most_extreme_clash_*,
# mol_true_loaded) that are NOT checks and must not be ANDed in.
res = buster.bust(mols, None, str(PROT), full_report=False)
res.index = ids; res.index.name = "candidate_id"
bool_cols = [c for c in res.columns if res[c].dtype == bool]
PL = ["protein-ligand_maximum_distance", "minimum_distance_to_protein",
      "minimum_distance_to_organic_cofactors", "minimum_distance_to_inorganic_cofactors",
      "minimum_distance_to_waters", "volume_overlap_with_protein",
      "volume_overlap_with_organic_cofactors", "volume_overlap_with_inorganic_cofactors",
      "volume_overlap_with_waters"]
LIG = [c for c in bool_cols if c not in PL]
res["pb_pass_ligand"] = res[LIG].all(axis=1)       # chemistry / geometry / strain
res["pb_pass_contact"] = res[PL].all(axis=1)       # protein-ligand sterics
res["pb_pass_all"] = res[bool_cols].all(axis=1)

df = cand.merge(res[bool_cols + ["pb_pass_ligand","pb_pass_contact","pb_pass_all"]].reset_index(), on="candidate_id", how="left")
df["pb_pass_all"] = df["pb_pass_all"].fillna(False)
df.to_csv(OUT / "posebusters_per_candidate.csv", index=False)

# per-check failure rates per arm
rows = []
for arm, g in df.groupby("arm"):
    for c in bool_cols + ["pb_pass_ligand","pb_pass_contact","pb_pass_all"]:
        rows.append(dict(arm=arm, check=c, n=len(g), n_fail=int((~g[c].astype(bool)).sum()),
                         fail_rate=float((~g[c].astype(bool)).mean())))
pd.DataFrame(rows).to_csv(OUT / "posebusters_check_failures_by_arm.csv", index=False)

# parent-level aggregation
par = (df.groupby(["arm", "parent_candidate_id"])
         .agg(n_iso=("pb_pass_all", "size"), frac_pass=("pb_pass_all", "mean"),
              vina_median=("vina_score_kcal_per_mol", "median"),
              le_median=("ligand_efficiency", "median"))
         .reset_index())
first = (df.sort_values("candidate_id").groupby(["arm", "parent_candidate_id"]).first()
           .reset_index()[["arm", "parent_candidate_id", "pb_pass_all"]]
           .rename(columns={"pb_pass_all": "first_iso_pass"}))
par = par.merge(first, on=["arm", "parent_candidate_id"])
par.to_csv(OUT / "posebusters_per_parent.csv", index=False)

rep = {"n_poses_rebuilt": len(mols), "rebuild_failures": failed,
       "posebusters_config": "dock", "protein": str(PROT.name), "pose": "Vina top-ranked (MODEL 1)"}
for arm, g in par.groupby("arm"):
    d = df[df.arm == arm]
    rep[arm] = dict(n_parents=len(g), n_candidates=len(d),
                    candidate_pass_rate=float(d.pb_pass_all.mean()),
                    candidate_pass_ligand=float(d.pb_pass_ligand.mean()),
                    candidate_pass_contact=float(d.pb_pass_contact.mean()),
                    parent_mean_pass_fraction=float(g.frac_pass.mean()),
                    first_isomer_pass_rate=float(g.first_iso_pass.mean()))
a, b = par[par.arm == "pretrained"], par[par.arm == "lora"]
rep["tests_pretrained_vs_lora"] = dict(
    mannwhitney_parent_frac_pass_p=float(stats.mannwhitneyu(a.frac_pass, b.frac_pass).pvalue),
    fisher_first_isomer_p=float(stats.fisher_exact(
        [[a.first_iso_pass.sum(), (~a.first_iso_pass).sum()],
         [b.first_iso_pass.sum(), (~b.first_iso_pass).sum()]])[1]))
# do passing poses retain dyad engagement?
p = df[df.pb_pass_all]
rep["dyad_both_among_pass"] = {arm: float(g.contacts_both_dyad.mean()) for arm, g in p.groupby("arm")}
json.dump(rep, open(OUT / "posebusters_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2))
