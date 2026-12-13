#!/usr/bin/env python3
"""Freeze every number the figures need into figures/data/.

Run this once; the figure scripts then read only from the frozen JSON/CSV, so a
figure can never silently disagree with the number quoted in the text. Re-run it
whenever new MD replicates land.

Usage:  python prep_data.py
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import fisher_exact, mannwhitneyu, pearsonr, spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = BACE1_ROOT
MD = f"{ROOT}/bace1_md"
OUT = f"{ROOT}/figures/data"
os.makedirs(OUT, exist_ok=True)

EQUIL_NS = 10.0          # discard: pose relaxation lives in the first 10 ns
CUTOFFS = np.arange(3.0, 6.01, 0.25)   # nm -> /10 below
PRIMARY = 3.0            # the discriminating cutoff; 3.5 saturates

# --- BACE1 warhead family ----------------------------------------------------
SMARTS = {
    "amidine_any":    "[NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "cyclic_amidine": "[R][NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "guanidine":      "[NX3][CX3](=[NX2,NX3+])[NX3]",
}
PATTS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
assert all(p is not None for p in PATTS.values())


# ============================================================ 1. cohort chemistry
def describe(smiles, label):
    rows = []
    for smi in smiles:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        centres = Chem.FindMolChiralCenters(
            m, includeUnassigned=True, useLegacyImplementation=False)
        r = {
            "n_stereocentres": len(centres),
            "n_unassigned": sum(1 for _, t in centres if t == "?"),
            "has_unassigned": any(t == "?" for _, t in centres),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
            "spiro": rdMolDescriptors.CalcNumSpiroAtoms(m),
            "heavy_atoms": m.GetNumHeavyAtoms(),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
            "rings": rdMolDescriptors.CalcNumRings(m),
            "tpsa": Descriptors.TPSA(m),
            "logp": Descriptors.MolLogP(m),
        }
        for k, p in PATTS.items():
            r[k] = m.HasSubstructMatch(p)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["arm"] = label
    return df


print("[1/4] cohort chemistry")
sets = {
    "pretrained": pd.read_csv(f"{ROOT}/bace1_docking_selection/pretrained/selected_500.csv",
                              low_memory=False).canonical_smiles.tolist(),
    "lora": pd.read_csv(f"{ROOT}/bace1_docking_selection/lora/selected_500.csv",
                        low_memory=False).canonical_smiles.tolist(),
    "chembl_train": pd.read_csv(f"{ROOT}/bace1_milestone2/bace1_train.csv",
                                low_memory=False).canonical_smiles.tolist(),
}
_ref = pd.read_csv(f"{ROOT}/reference.csv")
sets["reference"] = _ref[_ref.candidate_id != "8AP_2OHM"].canonical_smiles.tolist()

chem = pd.concat([describe(v, k) for k, v in sets.items()], ignore_index=True)
chem.to_csv(f"{OUT}/cohort_chemistry.csv", index=False)

# pretrained vs LoRA tests, as reported in the text
p, l = chem[chem.arm == "pretrained"], chem[chem.arm == "lora"]
tests = {}
for m in SMARTS:
    tab = [[int(p[m].sum()), int((~p[m]).sum())],
           [int(l[m].sum()), int((~l[m]).sum())]]
    orr, pv = fisher_exact(tab)
    tests[m] = {"test": "Fisher exact (two-sided)", "odds_ratio": round(orr, 3),
                "p": float(pv), "pct_pretrained": round(100 * p[m].mean(), 2),
                "pct_lora": round(100 * l[m].mean(), 2)}
for col in ("n_stereocentres", "n_unassigned", "fsp3", "arom_rings", "spiro"):
    u, pv = mannwhitneyu(p[col], l[col], alternative="two-sided")
    tests[col] = {"test": "Mann-Whitney U (two-sided)", "p": float(pv),
                  "mean_pretrained": round(float(p[col].mean()), 4),
                  "mean_lora": round(float(l[col].mean()), 4)}
json.dump(tests, open(f"{OUT}/chemistry_tests.json", "w"), indent=2)


# ================================================================== 2. docking
print("[2/4] docking")
dock = json.load(open(f"{ROOT}/bace1_docking/comparison/comparison_report.json"))
json.dump(dock, open(f"{OUT}/docking_report.json", "w"), indent=2)


# ======================================================================= 3. MD
print("[3/4] MD trajectories")
man = json.load(open(f"{MD}/md_manifest.json"))


def arm_of(n):
    if n in ("lanabecestat", "atabecestat"):
        return "reference"
    return "pretrained" if n.startswith("pre") else "lora"


rep_rows, series, occ_sweep = [], {}, []
for e in man:
    name = e["name"]
    mol = Chem.MolFromSmiles(e["smiles"])
    for r in (1, 2, 3):
        A = f"{MD}/systems/{name}/run{r}/analysis"
        f = f"{A}/mindist_dyad.xvg"
        if not os.path.exists(f):
            continue
        d = np.loadtxt(f, comments=("#", "@"))
        t, v = d[:, 0], d[:, 1] * 10.0            # nm -> Angstrom
        keep = t >= EQUIL_NS
        series[f"{name}|{r}"] = {"t": t.tolist(), "d": np.round(v, 3).tolist()}

        # 10 ns blocks on the retained window -> stationarity flag
        blocks = [100 * (v[(t >= b) & (t < b + 10)] <= PRIMARY).mean()
                  for b in (10, 20, 30, 40)]
        blk_se = float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))

        row = {"system": name, "arm": arm_of(name), "replicate": r,
               "occ_full": 100 * (v <= 3.5).mean()}
        for c in CUTOFFS:
            row[f"occ_{c:.2f}"] = 100 * (v[keep] <= c).mean()
        row["occ_primary"] = row[f"occ_{PRIMARY:.2f}"]
        row["occ_3.50"] = row["occ_3.50"]
        row["block_se"] = blk_se
        row["stationary"] = blk_se <= 5.0

        # trajectory metrics on the same retained window
        for key, fn, col in (("lig_rmsd", "rmsd_ligand.xvg", 1),
                             ("bb_rmsd", "rmsd_backbone.xvg", 1)):
            try:
                dd = np.loadtxt(f"{A}/{fn}", comments=("#", "@"))
                mk = dd[:, 0] >= EQUIL_NS
                row[key] = float(dd[mk, col].mean() * 10)
                row[key + "_sd"] = float(dd[mk, col].std() * 10)
            except Exception:
                row[key] = np.nan
        try:
            dd = np.loadtxt(f"{A}/rmsf_residue.xvg", comments=("#", "@"))
            sel = (dd[:, 0] >= 67) & (dd[:, 0] <= 77)       # flap 67-77
            row["flap_rmsf"] = float(dd[sel, 1].mean() * 10)
        except Exception:
            row["flap_rmsf"] = np.nan

        row.update({"vina": e["vina"], "heavy_atoms": e["heavy_atoms"],
                    "charge": e["charge"],
                    "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
                    "spiro": rdMolDescriptors.CalcNumSpiroAtoms(mol),
                    "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
                    "cyclic_amidine": mol.HasSubstructMatch(PATTS["cyclic_amidine"])})
        rep_rows.append(row)

rep = pd.DataFrame(rep_rows)
rep.to_csv(f"{OUT}/md_per_replicate.csv", index=False)
json.dump(series, open(f"{OUT}/md_timeseries.json", "w"))

occ_cols = [f"occ_{c:.2f}" for c in CUTOFFS]
lig = (rep.groupby(["system", "arm"], as_index=False)
          .agg(n=("replicate", "size"),
               **{c: (c, "mean") for c in occ_cols},
               occ_primary=("occ_primary", "mean"),
               occ_primary_min=("occ_primary", "min"),
               occ_primary_max=("occ_primary", "max"),
               occ_35=("occ_3.50", "mean"),
               occ_35_min=("occ_3.50", "min"),
               occ_35_max=("occ_3.50", "max"),
               lig_rmsd=("lig_rmsd", "mean"),
               lig_rmsd_sd=("lig_rmsd_sd", "mean"),
               bb_rmsd=("bb_rmsd", "mean"),
               flap_rmsf=("flap_rmsf", "mean"),
               fsp3=("fsp3", "first"), spiro=("spiro", "first"),
               rot_bonds=("rot_bonds", "first"), vina=("vina", "first"),
               heavy_atoms=("heavy_atoms", "first"),
               cyclic_amidine=("cyclic_amidine", "first"),
               pose_loss=("occ_3.50", lambda s: int((s < 90).sum()))))
lig.to_csv(f"{OUT}/md_per_ligand.csv", index=False)


# ============================================================== 4. mechanism
print("[4/4] mechanism statistics")
mech = {"n_ligands": int(len(lig)), "equil_discard_ns": EQUIL_NS,
        "primary_cutoff_A": PRIMARY, "predictors": {}, "arm_contrast": {}}
for lab, col in (("ligand RMSD", "lig_rmsd"), ("ligand RMSD s.d.", "lig_rmsd_sd"),
                 ("backbone RMSD", "bb_rmsd"), ("flap RMSF", "flap_rmsf"),
                 ("fsp3", "fsp3"), ("spiro atoms", "spiro"),
                 ("rotatable bonds", "rot_bonds"), ("heavy atoms", "heavy_atoms"),
                 ("Vina score", "vina")):
    x, y = lig[col].values, lig["occ_primary"].values
    rs, ps = spearmanr(x, y)
    rp, pp = pearsonr(x, y)
    mech["predictors"][lab] = {"column": col,
                               "spearman_r": round(float(rs), 3), "spearman_p": float(ps),
                               "pearson_r": round(float(rp), 3), "pearson_p": float(pp)}

for lab, col in (("occ_primary", "occ_primary"), ("occ_3.5", "occ_35"),
                 ("lig_rmsd", "lig_rmsd"), ("fsp3", "fsp3"), ("spiro", "spiro")):
    a = lig[lig.arm == "lora"][col].values
    b = lig[lig.arm == "pretrained"][col].values
    u, pv = mannwhitneyu(a, b, alternative="two-sided")
    mech["arm_contrast"][lab] = {
        "lora_mean": round(float(np.mean(a)), 3),
        "pretrained_mean": round(float(np.mean(b)), 3),
        "mann_whitney_p": float(pv),
        "complete_separation": bool(min(a) > max(b) or max(a) < min(b)),
        "n_per_arm": [len(a), len(b)]}
mech["note_on_p"] = ("With 3 ligands per arm the exact two-sided rank-sum floor "
                     "is p=0.100, so a p-value cannot distinguish complete "
                     "separation from a weaker effect. POLICY.md declares MD "
                     "exploratory: report separation descriptively, not as a test.")
json.dump(mech, open(f"{OUT}/mechanism_stats.json", "w"), indent=2)

print(f"\nfrozen to {OUT}")
print(f"  replicates : {len(rep)}")
print(f"  ligands    : {len(lig)}")
print(f"  arms       : {dict(lig.arm.value_counts())}")
