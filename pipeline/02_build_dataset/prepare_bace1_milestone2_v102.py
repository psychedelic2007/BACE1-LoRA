#!/usr/bin/env python3
"""Milestone 2, v1: assay-clean BACE1 IC50 dataset for DrugGPT adaptation.

Run only after finishing Milestone 1 assay curation. This script is NOT
DrugGPT's protein-sequence-conditioned tokenizer/trainer.

Python >=3.10; recommended: conda install -c conda-forge numpy=1.26 pandas rdkit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

VERSION = "1.0.2"


def find_col(df, *aliases, required=False):
    def norm(s):
        return re.sub(r"[^a-z0-9]+", "", str(s).lower())
    index = {norm(c): c for c in df.columns}
    for name in aliases:
        if norm(name) in index:
            return index[norm(name)]
    if required:
        raise ValueError(f"Missing required column: {aliases}; available: {list(df.columns)}")
    return None


def load_csv(path):
    with path.open("r", encoding="utf-8-sig") as fh:
        sample = fh.read(8192)
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        delim = ";" if sample.splitlines()[0].count(";") > sample.splitlines()[0].count(",") else ","
    return pd.read_csv(path, sep=delim, dtype=str, keep_default_na=False, low_memory=False, encoding="utf-8-sig")


def txt(value):
    return str(value).strip() if value is not None else ""


MISSING_TOKENS = {"", "nan", "none", "null", "<na>", "n/a", "na", "nat"}


def is_missing(value):
    # CSVs created from pandas sometimes contain the literal text "nan".
    # That text denotes missing metadata, not an assay validity warning.
    return txt(value).lower() in MISSING_TOKENS


def flagged(value):
    return txt(value).lower() in {"true", "yes", "1", "y", "t"}


def normalize_relation(value):
    """Normalize CSV/Excel-escaped relations without changing their meaning.

    ChEMBL exports can store equality as '=' or as the literal three
    characters single-quote, equals, single-quote. '>' and '<' remain
    censoring relations and are excluded from the strict IC50 dataset.
    """
    return txt(value).strip().strip("\"'").strip()


def diagnostic_counts(df, endpoint, relation, units, value, m1, target, validcomment, validflag,
                      nm, args, rejection_reasons):
    checks = {
        "m1_include": df[m1].str.strip().str.lower().eq("include") if m1 else pd.Series(True, index=df.index),
        "bace1_target": (df[target].str.strip().str.upper().eq("CHEMBL4822") |
                         df[target].str.strip().eq("")) if target else pd.Series(True, index=df.index),
        "IC50": df[endpoint].str.strip().str.upper().eq("IC50"),
        "exact_relation": df[relation].map(normalize_relation).eq("="),
        "nM_units": df[units].str.strip().str.lower().eq("nm"),
        "positive_numeric_potency": nm.notna() & np.isfinite(nm) & (nm > 0),
        "within_nm_guardrail": nm.ge(args.min_nm) & nm.le(args.max_nm),
        "validity_not_flagged": pd.Series(True, index=df.index),
    }
    v = pd.Series(False, index=df.index)
    if validcomment:
        v |= ~df[validcomment].map(is_missing)
    if validflag:
        v |= df[validflag].map(flagged)
    checks["validity_not_flagged"] = ~v
    progressive = pd.Series(True, index=df.index)
    steps=[]
    for label, mask in checks.items():
        progressive &= mask
        steps.append({"filter": label, "passed_individually": int(mask.sum()),
                      "remaining_after_filter": int(progressive.sum())})
    columns = {
        "endpoint_values": df[endpoint].value_counts(dropna=False).head(10).to_dict(),
        "relation_values": df[relation].value_counts(dropna=False).head(10).to_dict(),
        "normalized_relation_values": df[relation].map(normalize_relation).value_counts(dropna=False).head(10).to_dict(),
        "unit_values": df[units].value_counts(dropna=False).head(10).to_dict(),
        "m1_decision_values": df[m1].value_counts(dropna=False).head(10).to_dict() if m1 else None,
        "validity_comment_values": df[validcomment].value_counts(dropna=False).head(10).to_dict() if validcomment else None,
        "has_validity_comment_values": df[validflag].value_counts(dropna=False).head(10).to_dict() if validflag else None,
    }
    return {"input_records": int(len(df)), "steps": steps,
            "raw_values": columns,
            "rejection_reasons_multiple_possible": dict(Counter(x for seq in rejection_reasons for x in seq))}


def add_reason(reasons, mask, label):
    for idx in np.flatnonzero(mask):
        reasons[idx].append(label)


def normalize_smiles(smiles):
    """RDKit cleanup + parent fragment + uncharge, preserving isomers.

    Reject multi-organic mixtures: removing a large non-parent organic fragment
    could silently change the meaning of an experimentally tested structure.
    """
    s = txt(smiles)
    if not s or s.lower() in {"nan", "none", "null"}:
        return "", "missing_smiles", 0, 0
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return "", "unparseable_smiles", 0, 0
        if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            return "", "nonorganic_structure", 0, 0
        fragments = Chem.GetMolFrags(mol, asMols=True)
        substantial_organic = sum(
            any(a.GetAtomicNum() == 6 for a in frag.GetAtoms())
            and frag.GetNumHeavyAtoms() >= 5 for frag in fragments
        )
        if substantial_organic > 1:
            return "", "multiple_large_organic_fragments", len(fragments), 0
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        Chem.SanitizeMol(mol)
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if not canonical:
            return "", "empty_after_standardisation", len(fragments), 0
        return canonical, "", len(fragments), mol.GetNumHeavyAtoms()
    except Exception:
        return "", "standardisation_error", 0, 0


def scaffold_of(smiles):
    mol = Chem.MolFromSmiles(smiles)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if core.GetNumHeavyAtoms() == 0:
        # Empty-scaffold acyclic molecules are distinct scaffold groups;
        # grouping them all together would create one enormous artificial cluster.
        return "ACYCLIC:" + smiles
    return Chem.MolToSmiles(core, canonical=True, isomericSmiles=True)


def deterministic_scaffold_split(df, seed, ratios=(0.8, 0.1, 0.1)):
    grouped = {k: list(v) for k, v in df.groupby("scaffold", sort=False).groups.items()}
    if len(grouped) < 3:
        raise ValueError("Fewer than 3 distinct scaffold groups; cannot make 3 scaffold-disjoint splits.")
    def key(k):
        return (-len(grouped[k]), hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())
    keys = sorted(grouped, key=key)
    targets = np.array(ratios) * len(df)
    current = np.zeros(3, dtype=int)
    assignments = {}
    names = ["train", "val", "test"]
    for k in keys:
        deficits = (targets - current) / np.maximum(targets, 1)
        j = int(np.argmax(deficits))
        assignments[k] = names[j]
        current[j] += len(grouped[k])
    # If largest groups exhaust one target, ensure every split contains at least one group.
    for split in names:
        if split not in assignments.values():
            donor = max(names, key=lambda x: sum(len(grouped[g]) for g in assignments if assignments[g] == x))
            donor_groups = [g for g in assignments if assignments[g] == donor]
            if len(donor_groups) <= 1:
                raise ValueError("Cannot create nonempty scaffold-disjoint partitions.")
            move = min(donor_groups, key=lambda g: len(grouped[g]))
            assignments[move] = split
    result = df.copy()
    result["split"] = result["scaffold"].map(assignments)
    assert result["split"].notna().all()
    assert result.groupby("scaffold")["split"].nunique().max() == 1
    assert set(result["split"]) == set(names)
    assert result["canonical_smiles"].nunique() == len(result)
    return result


def save_csv(frame, path):
    frame.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="Milestone 1 biochemical_bace1_records.csv")
    ap.add_argument("--outdir", default=Path("bace1_milestone2"), type=Path)
    ap.add_argument("--active-pic50", type=float, default=6.0, help="Initial training-active threshold, default 6")
    ap.add_argument("--max-cross-assay-span", type=float, default=1.0, help="Max pIC50 range across assays")
    ap.add_argument("--max-within-assay-span", type=float, default=1.0, help="Max within-assay pIC50 range")
    ap.add_argument("--min-nm", type=float, default=0.01, help="Exclude implausible/extreme below this bound")
    ap.add_argument("--max-nm", type=float, default=1e7, help="Exclude implausible/extreme above this bound")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"Input does not exist: {args.input}")
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    df = load_csv(args.input)
    if df.empty:
        ap.error("Input CSV contains no records")

    endpoint = find_col(df, "Standard Type", "standard_type", required=True)
    relation = find_col(df, "Standard Relation", "standard_relation", required=True)
    units = find_col(df, "Standard Units", "standard_units", required=True)
    value = find_col(df, "Standard Value", "standard_value", required=True)
    smile_col = find_col(df, "Smiles", "Canonical Smiles", "Molecule SMILES", "Molecule Canonical SMILES", "SMILES", required=True)
    aid = find_col(df, "Assay ChEMBL ID", "assay_chembl_id", required=True)
    mid = find_col(df, "Molecule ChEMBL ID", "molecule_chembl_id")
    activity_id = find_col(df, "Activity ChEMBL ID", "activity_chembl_id")
    target = find_col(df, "Target ChEMBL ID", "target_chembl_id")
    validcomment = find_col(df, "Data Validity Comment", "Data Validity", "data_validity_comment")
    validflag = find_col(df, "has_validity_comment")
    m1 = find_col(df, "m1_decision")

    if validcomment is None and validflag is None:
        raise ValueError("Cannot find Data Validity Comment or has_validity_comment. Quality filtering would be unsafe.")

    # Use index positions for reproducible diagnostic files without modifying the raw input.
    df = df.reset_index(drop=True)
    df.insert(0, "m2_source_row", np.arange(1, len(df) + 1))
    reasons = [[] for _ in range(len(df))]
    if m1:
        add_reason(reasons, ~df[m1].str.lower().eq("include").to_numpy(), "not_m1_included")
    if target:
        add_reason(reasons, (df[target].str.upper().str.strip().ne("CHEMBL4822") & df[target].str.strip().ne("")).to_numpy(), "non_bace1_target")
    ep = df[endpoint].str.upper().str.strip()
    save_csv(df.loc[ep.eq("KI")].copy(), out / "bace1_ki_unprocessed.csv")
    add_reason(reasons, ~ep.eq("IC50").to_numpy(), "not_ic50")
    add_reason(reasons, ~df[relation].map(normalize_relation).eq("=").to_numpy(), "non_exact_relation")
    add_reason(reasons, ~df[units].str.strip().str.lower().eq("nm").to_numpy(), "not_nm")

    nm = pd.to_numeric(df[value].str.replace(",", "", regex=False), errors="coerce")
    invalid_nm = nm.isna() | ~np.isfinite(nm) | (nm <= 0)
    add_reason(reasons, invalid_nm.to_numpy(), "missing_or_nonpositive_potency")
    out_of_bounds = (~invalid_nm) & ((nm < args.min_nm) | (nm > args.max_nm))
    add_reason(reasons, out_of_bounds.to_numpy(), "outside_predefined_nm_guardrail")
    flag = np.zeros(len(df), dtype=bool)
    if validcomment:
        flag |= (~df[validcomment].map(is_missing)).to_numpy()
    if validflag:
        flag |= df[validflag].map(flagged).to_numpy()
    add_reason(reasons, flag, "data_validity_flag")

    df["m2_rejection_reason"] = [";".join(x) for x in reasons]
    rejected = df[df["m2_rejection_reason"].ne("")].copy()
    kept = df[df["m2_rejection_reason"].eq("")].copy()
    diag = diagnostic_counts(df, endpoint, relation, units, value, m1, target, validcomment,
                             validflag, nm, args, reasons)
    (out / "milestone2_filter_diagnostics.json").write_text(json.dumps(diag, indent=2, default=str), encoding="utf-8")
    print("=== Endpoint and validity filter counts ===")
    for row in diag["steps"]:
        print(f"{row['filter']:>25}: {row['remaining_after_filter']:>6} remaining")
    if kept.empty:
        save_csv(rejected, out / "bace1_rejected_measurements.csv")
        raise ValueError("All records removed by initial filters. Check milestone2_filter_diagnostics.json "
                         "and bace1_rejected_measurements.csv in the output directory.")
    kept["ic50_nM"] = pd.to_numeric(kept[value].str.replace(",", "", regex=False), errors="coerce")
    kept["pIC50"] = 9 - np.log10(kept["ic50_nM"].astype(float))

    # Standardise unique input SMILES just once.
    unique_smi = kept[smile_col].astype(str).unique()
    normalized = {s: normalize_smiles(s) for s in unique_smi}
    kept["canonical_smiles"] = kept[smile_col].map(lambda s: normalized[str(s)][0])
    kept["m2_structure_issue"] = kept[smile_col].map(lambda s: normalized[str(s)][1])
    kept["input_fragment_count"] = kept[smile_col].map(lambda s: normalized[str(s)][2])
    kept["heavy_atoms"] = kept[smile_col].map(lambda s: normalized[str(s)][3])
    bad_structure = kept["m2_structure_issue"].ne("")
    if bad_structure.any():
        failed = kept.loc[bad_structure].copy()
        failed["m2_rejection_reason"] = "structure:" + failed["m2_structure_issue"]
        rejected = pd.concat([rejected, failed], ignore_index=True, sort=False)
    kept = kept.loc[~bad_structure].copy()
    if kept.empty:
        raise ValueError("No valid compounds after molecular standardisation")

    # Guard against repeated identical activity IDs from accidental joins/imports.
    if activity_id:
        duplicates = kept[activity_id].str.strip().ne("") & kept[activity_id].duplicated(keep="first")
        if duplicates.any():
            dupe = kept.loc[duplicates].copy()
            dupe["m2_rejection_reason"] = "duplicate_activity_id"
            rejected = pd.concat([rejected, dupe], ignore_index=True, sort=False)
            kept = kept.loc[~duplicates].copy()

    # One median per compound per assay prevents studies with many replicates dominating.
    grouped = kept.groupby(["canonical_smiles", aid], dropna=False, sort=True)
    per_assay = grouped.agg(
        assay_pIC50=("pIC50", "median"),
        assay_pIC50_min=("pIC50", "min"),
        assay_pIC50_max=("pIC50", "max"),
        assay_measurements=("pIC50", "size"),
        n_molecule_ids=(mid, "nunique") if mid else ("canonical_smiles", "size"),
    ).reset_index().rename(columns={aid: "assay_chembl_id"})
    per_assay["within_assay_span"] = per_assay["assay_pIC50_max"] - per_assay["assay_pIC50_min"]
    bad_assay_pairs = per_assay.loc[per_assay["within_assay_span"] > args.max_within_assay_span].copy()
    bad_assay_pairs["exclusion_reason"] = "within_assay_disagreement"
    good_assay_pairs = per_assay.loc[per_assay["within_assay_span"] <= args.max_within_assay_span].copy()
    if good_assay_pairs.empty:
        raise ValueError("All compound-assay pairs failed replicate-consistency checks")

    agg = good_assay_pairs.groupby("canonical_smiles", sort=True).agg(
        pIC50=("assay_pIC50", "median"),
        min_assay_pIC50=("assay_pIC50", "min"),
        max_assay_pIC50=("assay_pIC50", "max"),
        n_assays=("assay_chembl_id", "nunique"),
        n_measurements=("assay_measurements", "sum"),
    ).reset_index()
    agg["cross_assay_span"] = agg["max_assay_pIC50"] - agg["min_assay_pIC50"]
    agg["ic50_nM_median_of_assays"] = np.power(10.0, 9.0 - agg["pIC50"])
    agg["active"] = agg["pIC50"] >= args.active_pic50
    agg["scaffold"] = agg["canonical_smiles"].map(scaffold_of)
    agg["molecular_weight"] = agg["canonical_smiles"].map(lambda s: round(Descriptors.MolWt(Chem.MolFromSmiles(s)), 2))
    agg["logp"] = agg["canonical_smiles"].map(lambda s: round(Descriptors.MolLogP(Chem.MolFromSmiles(s)), 2))
    agg["hbd"] = agg["canonical_smiles"].map(lambda s: rdMolDescriptors.CalcNumHBD(Chem.MolFromSmiles(s)))
    agg["hba"] = agg["canonical_smiles"].map(lambda s: rdMolDescriptors.CalcNumHBA(Chem.MolFromSmiles(s)))
    agg["tpsa"] = agg["canonical_smiles"].map(lambda s: round(rdMolDescriptors.CalcTPSA(Chem.MolFromSmiles(s)), 2))
    agg["assay_ids"] = agg["canonical_smiles"].map(
        good_assay_pairs.groupby("canonical_smiles")["assay_chembl_id"].agg(lambda s: "|".join(sorted(set(s))))
    )
    if mid:
        agg["molecule_ids"] = agg["canonical_smiles"].map(
            kept.groupby("canonical_smiles")[mid].agg(lambda s: "|".join(sorted({v for v in s if v})))
        )

    conflict = agg.loc[agg["cross_assay_span"] > args.max_cross_assay_span].copy()
    conflict["exclusion_reason"] = "cross_assay_disagreement"
    stable = agg.loc[agg["cross_assay_span"] <= args.max_cross_assay_span].copy()
    actives = stable.loc[stable["active"]].copy()
    if len(actives) < 3:
        raise ValueError(f"Only {len(actives)} active molecules after filtering; no valid train/val/test split")
    actives = deterministic_scaffold_split(actives, args.seed)

    save_csv(rejected.sort_values("m2_source_row"), out / "bace1_rejected_measurements.csv")
    save_csv(kept, out / "bace1_ic50_standardized_records.csv")
    save_csv(per_assay, out / "bace1_compound_assay_aggregates.csv")
    save_csv(bad_assay_pairs, out / "bace1_inconsistent_assay_pairs.csv")
    save_csv(conflict, out / "bace1_inconsistent_compounds.csv")
    save_csv(stable.sort_values("pIC50", ascending=False), out / "bace1_ic50_clean_all.csv")
    save_csv(actives.sort_values("pIC50", ascending=False), out / "bace1_generation_actives.csv")
    for part in ("train", "val", "test"):
        sub = actives.loc[actives["split"].eq(part)].sort_values("canonical_smiles")
        save_csv(sub, out / f"bace1_{part}.csv")
        (out / f"bace1_{part}.smi").write_text("\n".join(sub["canonical_smiles"]) + "\n", encoding="utf-8")
    (out / "bace1_train_smiles.txt").write_text("\n".join(actives.loc[actives["split"].eq("train"), "canonical_smiles"]) + "\n", encoding="utf-8")

    reasons_count = Counter(reason for seq in reasons for reason in seq)
    summary = {
        "script_version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "rdkit_version": rdBase.rdkitVersion,
        "criteria": {
            "endpoint": "IC50", "relation": "=", "units": "nM", "validity_flag": "exclude",
            "min_nM": args.min_nm, "max_nM": args.max_nm, "active_pIC50": args.active_pic50,
            "max_cross_assay_span_pIC50": args.max_cross_assay_span,
            "max_within_assay_span_pIC50": args.max_within_assay_span,
            "split_seed": args.seed, "scaffold_split_targets": [0.8, 0.1, 0.1],
        },
        "input_records": len(df),
        "rejection_reasons_multiple_per_record_possible": dict(reasons_count),
        "rejected_record_rows": len(rejected),
        "standardised_ic50_record_rows": len(kept),
        "compound_assay_pairs": len(per_assay),
        "inconsistent_assay_pairs": len(bad_assay_pairs),
        "cross_assay_conflicting_compounds": len(conflict),
        "clean_unique_compounds": len(stable),
        "clean_active_unique_compounds": len(actives),
        "active_scaffold_groups": actives["scaffold"].nunique(),
        "split_compounds": {k: int((actives["split"] == k).sum()) for k in ("train", "val", "test")},
        "split_scaffolds": {k: int(actives.loc[actives["split"] == k, "scaffold"].nunique()) for k in ("train", "val", "test")},
        "scaffold_leakage": False,
        "notes": [
            "Training outputs are ligand SMILES only; use the native DrugGPT protein-conditioned input format in Milestone 3.",
            "Ki records saved separately, without mixing potency endpoints.",
            "Excluded conflicting assay results and extreme values remain available for audit.",
            "Some valid measurements may be lost through strict quality cutoffs; inspect the QC output before freezing.",
            "A Murcko-scaffold split is not a full analogue-series or external-prospective validation.",
        ],
    }
    (out / "milestone2_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== BACE1 Milestone 2 completed ===")
    print("Input records:", len(df), "Standardised IC50 records:", len(kept))
    print("Unique clean compounds:", len(stable), "Active compounds:", len(actives))
    print("Train/val/test:", summary["split_compounds"])
    print("Outputs:", out.resolve())

if __name__ == "__main__":
    main()
