#!/usr/bin/env python3
"""Export the SMILES of every molecule the two models produced, one per line.

Two arms, as defined in analyze_cohort_chemistry.py and used throughout the
manuscript:

  pretrained  unadapted DrugGPT, seeds 42/43/44
  lora        LoRA-adapted DrugGPT (10 epochs), seeds 42/43/44

Validity and canonicalisation follow the chemistry analysis exactly: the
canonical_smiles column is re-parsed with RDKit, anything that fails to parse
is dropped, and the surviving molecule is written as RDKit's canonical SMILES.
Duplicates are removed within a run, which is the unit the per-run counts in
bace1_chemistry_analysis/cohort_chemistry_per_run.csv are reported over; the
pooled file additionally removes molecules that two seeds both produced.

Writes to bace1_generated_smiles/:
  pretrained_smiles.txt / lora_smiles.txt        pooled over the three seeds
  <arm>_seed<nn>_smiles.txt                      one file per run
  MANIFEST.txt                                   counts, inputs, sha256
"""
import hashlib
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ARMS = {
    "pretrained": [
        ("42", "bace1_milestone3/baseline_generated.csv"),
        ("43", "bace1_milestone3_seed43/baseline_generated.csv"),
        ("44", "bace1_milestone3_seed44/baseline_generated.csv"),
    ],
    "lora": [
        ("42", "bace1_milestone4_generation_e10/adapted_generated.csv"),
        ("43", "bace1_milestone4_e10_seed43/adapted_generated.csv"),
        ("44", "bace1_milestone4_e10_seed44/adapted_generated.csv"),
    ],
}
OUT = Path("bace1_generated_smiles")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


OUT.mkdir(exist_ok=True)
manifest = ["Generated SMILES, one molecule per line.", ""]

for arm, runs in ARMS.items():
    pooled, pooled_seen = [], set()
    for seed, rel in runs:
        path = Path(rel)
        df = pd.read_csv(path, keep_default_na=False)
        col = "canonical_smiles" if "canonical_smiles" in df else "extracted_smiles"
        run, run_seen = [], set()
        parsed = 0
        for smi in df[col].astype(str):
            if not smi.strip():
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            parsed += 1
            can = Chem.MolToSmiles(mol)
            if can in run_seen:
                continue
            run_seen.add(can)
            run.append(can)
        (OUT / f"{arm}_seed{seed}_smiles.txt").write_text("\n".join(run) + "\n")
        added = 0
        for can in run:
            if can not in pooled_seen:
                pooled_seen.add(can)
                pooled.append(can)
                added += 1
        manifest.append(
            f"{arm:10s} seed {seed}  attempts {len(df):5d}  parsed {parsed:5d}  "
            f"unique {len(run):5d}  new to pool {added:5d}  "
            f"-> {arm}_seed{seed}_smiles.txt")
        manifest.append(f"{'':23s}from {rel}")
        manifest.append(f"{'':23s}sha256 {sha256(path)}")
    (OUT / f"{arm}_smiles.txt").write_text("\n".join(pooled) + "\n")
    manifest.append(f"{arm:10s} POOLED over three seeds: {len(pooled)} unique "
                    f"molecules -> {arm}_smiles.txt")
    manifest.append("")
    print(f"{arm}: {len(pooled)} unique molecules pooled")

(OUT / "MANIFEST.txt").write_text("\n".join(manifest))
print(f"wrote {OUT.resolve()}")
