#!/usr/bin/env python3
"""Freeze the ADMETlab 3.0 predictions for the figure panels.

WHAT THIS ANSWERS. A reviewer of the earlier preprint asked whether molecules a
generative model proposes are even synthesisable. The question extends to CNS
exposure, because BACE1 is an intracranial target: three molecules picked on
docking score are not a result if nobody can make them or if none of them
would reach the brain. The whole generated output of both models - every unique
valid molecule, 3,471 unadapted and 2,973 adapted - was therefore submitted to
ADMETlab 3.0 and the full 122-endpoint panel returned. This script freezes the
columns the panels use.

TWO SYNTHESISABILITY ENDPOINTS, DELIBERATELY BOTH. ADMETlab returns the
classical fragment-contribution score (`Synth`, the Ertl-Schuffenhauer SAscore,
1 easy to 10 hard, 6 the conventional cut) and GASA (`gasa`, a graph-attention
classifier trained to separate molecules in synthesis databases from decoys:
0 easy, 1 hard). They disagree here, and the disagreement is the point, so the
panels show both rather than the more flattering one.

Sources, as pasted from the web service, in submission order:
  bace1_docking/pretrained_{1000,2000,3000,3471}_admetlab.csv
  bace1_docking/lora_{1000,2000,2973}_admetlab.csv
Their raw_smiles columns are checked line-for-line against
bace1_generated_smiles/{pretrained,lora}_smiles.txt, so the frozen table is
provably the same molecule set the chemistry analysis describes.

The four clinical comparators are read from
bace1_docking/control_pre_lora_admetlab.csv. They are the control the figure
needs: they are late-stage BACE1 inhibitors that were manufactured and dosed in
humans, so whatever label the predictors give them is the label a molecule of
this chemotype gets regardless of where it came from.

PROTONATION, AND WHY ONLY THE CLINICAL ROWS ARE TAKEN FROM THAT FILE. The
control file also holds the six simulated generated ligands, but submitted in
the amidine-protonated form the docking stage prepared, while its clinical rows
and the whole pool are neutral. Protonation moves the predictions - lora_0342
returns BBB 0.403 neutral against 0.177 protonated - so mixing the two would
compare molecules at different charge states. Every value used here is the
neutral form: the clinical rows come from this file, the six generated ligands
from the pool.

Writes data/admet_pool.csv (one row per generated molecule) and
data/admet_ligands.csv (one row per simulated ligand, with its percentile in
its own arm's pool).
"""
from __future__ import annotations

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")


from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_UNCHARGER = rdMolStandardize.Uncharger()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
DOCK = WORK / "bace1_docking"
SMI = WORK / "bace1_generated_smiles"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

SOURCES = {
    "unadapted": ["pretrained_1000_admetlab.csv", "pretrained_2000_admetlab.csv",
                  "pretrained_3000_admetlab.csv", "pretrained_3471_admetlab.csv"],
    "adapted": ["lora_1000_admetlab.csv", "lora_2000_admetlab.csv",
                "lora_2973_admetlab.csv"],
}
POOL_FILE = {"unadapted": "pretrained_smiles.txt", "adapted": "lora_smiles.txt"}
KEEP = ["Synth", "gasa", "BBB", "QED", "logP", "TPSA", "MW", "logS", "Fsp3",
        "hERG", "DILI", "Ames", "f20", "nRot", "nRing", "nHet", "MCE-18"]

# The ten simulated ligands, as the docking stage prepared them (protonated).
# Matching is on the uncharged, stereo-stripped canonical SMILES, because the
# pool holds the neutral molecule and the docked form is one enumerated isomer.
SIMULATED = {
    "lora_0040": ("adapted", "CC1(C)Oc2ccc(-c3cccc([C@]4(C)[NH+]=C4N)c3)cc2[C@]2(COC(N)=[NH+]2)C12COC2"),
    "lora_0117": ("adapted", "CC1(C)Oc2ccc(-c3cnc(F)c([C@]4(CF)C[C@H](CF)OC5(CC5)C4)n3)cc2[C@]2(COC(N)=[NH+]2)C12COC2"),
    "lora_0342": ("adapted", "CO[C@H]1CC[C@@]2(CC1)Cc1ccc(-c3cc(F)cc(C(F)(F)F)c3)cc1[C@@]21[NH+]=C(N)N(C)O1"),
    "pre_0080": ("unadapted", "COc1cccc(-c2cccc([C@]3(c4cccc(-c5cncnc5)c4)[NH+]=C(N)N4CC(F)(F)C[NH+]=C43)c2)c1"),
    "pre_0385": ("unadapted", "C[C@@]1(c2cc(Nc3ncnc4cc(C#N)cnc34)cc(F)c2F)C[C@@H](C(F)(F)F)OC(N)=[NH+]1"),
    "pre_0452": ("unadapted", "CC1(C)C(N)=[NH+][C@](C)(c2cc(Nc3ncc(F)c4cc(C#N)cnc34)ccc2F)CS1(=O)=O"),
    "atabecestat": ("clinical", "C[C@@]1(c2cc(NC(=O)c3ccc(C#N)cn3)ccc2F)C=CSC(N)=[NH+]1"),
    "elenbecestat": ("clinical", "C[C@H]1OC[C@]2(c3cc(NC(=O)c4cnc(C(F)F)cn4)ccc3F)[NH+]=C(N)SC[C@H]12"),
    "lanabecestat": ("clinical", "CC#Cc1cncc(-c2ccc3c(c2)[C@@]2(N=C(C)C(N)=[NH+]2)[C@]2(CC[C@H](OC)CC2)C3)c1"),
    "verubecestat": ("clinical", "CN1C(N)=[NH+][C@](C)(c2cc(NC(=O)c3ccc(F)cn3)ccc2F)CS1(=O)=O"),
}


def flat(smiles: str) -> str | None:
    """Uncharged, stereo-stripped canonical SMILES: the matching key."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    mol = _UNCHARGER.uncharge(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


# ---- the two generated pools ------------------------------------------------
frames = []
for arm, files in SOURCES.items():
    parts = []
    for name in files:
        d = pd.read_csv(DOCK / name)
        part = d[["raw_smiles"] + KEEP].copy()
        part["source_file"] = name
        parts.append(part)
    d = pd.concat(parts, ignore_index=True)

    pool = [ln.strip() for ln in open(SMI / POOL_FILE[arm]) if ln.strip()]
    assert list(d.raw_smiles) == pool, (
        f"{arm}: the ADMETlab rows are not the exported pool, in order "
        f"({len(d)} rows against {len(pool)} molecules)")
    assert not d.raw_smiles.duplicated().any(), f"{arm}: duplicate molecule"

    keep = d[["raw_smiles", "source_file"] + KEEP].copy()
    keep.insert(0, "arm", arm)
    keep["flat"] = keep.raw_smiles.map(flat)
    frames.append(keep)
    print(f"  {arm:10s} {len(keep):5d} molecules from {len(files)} files")

pool_df = pd.concat(frames, ignore_index=True)

# ---- the simulated ligands -------------------------------------------------
clin_path = DOCK / "control_pre_lora_admetlab.csv"
clin = None
if clin_path.exists():
    clin = pd.read_csv(clin_path)
    clin["flat"] = clin.raw_smiles.map(flat)
    print(f"  clinical   {len(clin):5d} rows from {clin_path.name}")
else:
    print(f"  clinical   absent ({clin_path.name} not found); "
          "the clinical row will be omitted from the panels")

rows, missing = [], []
for name, (arm, smiles) in SIMULATED.items():
    key = flat(smiles)
    if arm == "clinical":
        hit = None if clin is None else clin[clin.flat == key]
    else:
        sub = pool_df[pool_df.arm == arm]
        hit = sub[sub.flat == key]
    if hit is None or len(hit) == 0:
        missing.append(name)
        continue
    assert len(hit) == 1, f"{name}: {len(hit)} matches, expected 1"
    r = hit.iloc[0]
    rec = {"name": name, "arm": arm}
    for c in KEEP:
        rec[c] = r[c] if c in hit.columns else None
    if arm != "clinical":
        ref = pool_df[pool_df.arm == arm]
        rec["synth_pct"] = round(100 * float((ref.Synth < r.Synth).mean()), 1)
        rec["bbb_pct"] = round(100 * float((ref.BBB < r.BBB).mean()), 1)
    rows.append(rec)

lig = pd.DataFrame(rows)
if missing:
    print(f"  not matched: {', '.join(missing)}")

pool_df.drop(columns=["flat"]).to_csv(OUT / "admet_pool.csv", index=False)
lig.to_csv(OUT / "admet_ligands.csv", index=False)

# ---- what the panels will say ----------------------------------------------
print()
for arm in ("adapted", "unadapted"):
    d = pool_df[pool_df.arm == arm]
    print(f"  {arm:10s} n = {len(d)}   SAscore median {d.Synth.median():.2f} "
          f"(max {d.Synth.max():.2f}, {100 * (d.Synth < 6).mean():.1f}% below 6)"
          f"   GASA easy {100 * (d.gasa == 0).mean():.1f}%"
          f"   BBB > 0.5 {100 * (d.BBB > 0.5).mean():.1f}%")
print()
print(lig[["name", "arm", "Synth", "gasa", "BBB"]].to_string(index=False))
print(f"\n  wrote {OUT / 'admet_pool.csv'} and {OUT / 'admet_ligands.csv'}")
