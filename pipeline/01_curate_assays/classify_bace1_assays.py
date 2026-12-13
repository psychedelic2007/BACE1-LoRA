#!/usr/bin/env python3
"""Classify ChEMBL BACE1 IC50/Ki activity records by assay context.

Input:  raw_chembl_bace1.csv (ChEMBL export; semicolon-delimited by default)
Output: bace1_assay_classification/

The script is deliberately conservative. It does NOT infer that every
"single protein format" assay is biochemical. It uses assay descriptions and
metadata, records the evidence for each decision, and sends uncertain/conflicting
records to manual review.

Usage:
    python classify_bace1_assays.py raw_chembl_bace1.csv
    python classify_bace1_assays.py raw_chembl_bace1.csv --sep ';'
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


# ---------- Text utilities ----------
def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def has_any(text: str, patterns: list[str]) -> list[str]:
    """Return the patterns that match (case-insensitive)."""
    found = []
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(pattern)
    return found


def combine_assay_text(row: pd.Series) -> str:
    cols = [
        "Assay Description", "BAO Label", "BAO Format ID",
        "Assay Cell Type", "Assay Tissue Name", "Assay Subcellular Fraction",
        "Assay Organism", "Assay Parameters", "Assay Variant Mutation",
        "Comment", "Target Name", "Target Organism", "Target Type",
    ]
    return " | ".join(clean_text(row.get(c, "")) for c in cols if clean_text(row.get(c, "")))


# Specific evidence is preferable to generic words such as "cell" or "protein".
BACE2_PATTERNS = [
    r"\bbace\s*[- ]?2\b", r"\bbeta[- ]secretase\s*2\b",
    r"\bmemapsin\s*2\b", r"\bmemapsin\s*ii\b",
]
BACE1_PATTERNS = [
    r"\bbace\s*[- ]?1\b", r"\bbeta[- ]secretase\s*1\b",
    r"\bmemapsin\s*1\b", r"\bmemapsin\s*i\b",
]

# Cellular context: cell-based BAO, named cell lines, or explicit cellular readouts.
CELL_PATTERNS = [
    # Evidence of a cellular assay/readout, not merely a cell line used to
    # express recombinant protein.
    r"\bcell[- ]based\b", r"\bcellular\b", r"\bin cells?\b",
    r"\bcell line\b", r"\bcell lines\b",
    r"\ba\s*beta\s*40\b.*\bcell", r"\bsapp\s*beta\b",
    r"\bsecreted app\b", r"\bcell viability\b",
    r"\ba\s*beta[- ]lowering\b", r"\bapp processing\b",
]

CELL_FREE_PATTERNS = [
    r"\bcell[- ]free\b", r"\bpurified (?:human )?bace1\b",
    r"\brecombinant human bace1\b", r"\bsoluble human bace1\b",
]

IN_VIVO_PATTERNS = [
    r"\bin vivo\b", r"\banimal model\b", r"\bmice\b", r"\bmouse\b",
    r"\brat\b", r"\bmonkey\b", r"\bplasma\b", r"\bcerebrospinal fluid\b",
    r"\bcsf\b", r"\bbrain tissue\b",
]

# Strong evidence for a direct cell-free enzyme/protein assay.
BIOCHEM_PATTERNS = [
    r"\brecombinant\b", r"\bpurified\b", r"\bcatalytic domain\b",
    r"\bsoluble human bace1\b", r"\bexpressed in\b.*\b(e\.?\s*coli|baculovirus|insect cells?)\b",
    r"\b(enzyme|enzymatic) assay\b", r"\benzyme inhibition\b",
    r"\bsubstrate cleavage\b", r"\bfluorogenic substrate\b",
    r"\bfret\b", r"\bhtrf\b", r"\bfluorescence resonance energy transfer\b",
    r"\bkinetic assay\b", r"\bprotease activity\b",
]


def classify_row(row: pd.Series) -> pd.Series:
    text = combine_assay_text(row)
    lower_bao = clean_text(row.get("BAO Label", "")).lower()
    cell_type = clean_text(row.get("Assay Cell Type", ""))
    tissue = clean_text(row.get("Assay Tissue Name", ""))
    subcell = clean_text(row.get("Assay Subcellular Fraction", ""))

    bace1_hits = has_any(text, BACE1_PATTERNS)
    bace2_hits = has_any(text, BACE2_PATTERNS)
    cell_hits = has_any(text, CELL_PATTERNS)
    cell_free_hits = has_any(text, CELL_FREE_PATTERNS)
    vivo_hits = has_any(text, IN_VIVO_PATTERNS)
    biochem_hits = has_any(text, BIOCHEM_PATTERNS)

    # BAO metadata can independently indicate a cellular/organism assay.
    bao_cell = "cell-based" in lower_bao or bool(cell_type)
    bao_organism = "organism-based" in lower_bao
    bao_membrane = "cell membrane" in lower_bao or bool(subcell)
    bao_tissue = "tissue-based" in lower_bao or bool(tissue)

    evidence = []
    if bace1_hits:
        evidence.append("BACE1 terminology in assay metadata")
    if bace2_hits:
        evidence.append("BACE2 terminology in assay metadata")
    if cell_hits:
        evidence.append("cellular readout evidence: " + ", ".join(cell_hits))
    if bao_cell:
        evidence.append("BAO/cell-type metadata indicates cell-based assay")
    if cell_free_hits:
        evidence.append("explicit cell-free/direct-protein evidence: " + ", ".join(cell_free_hits))
    if biochem_hits:
        evidence.append("direct biochemical evidence: " + ", ".join(biochem_hits))
    if bao_membrane:
        evidence.append("cell membrane/subcellular fraction metadata")
    if bao_tissue:
        evidence.append("tissue metadata")
    if bao_organism or vivo_hits:
        evidence.append("organism/in-vivo evidence")

    # BACE2-only and dual-target assay records must not silently enter BACE1 primary set.
    if bace1_hits and bace2_hits:
        category = "dual_BACE1_BACE2"
        confidence = "high"
        reason = "Both BACE1 and BACE2 are explicitly mentioned."
    elif bace2_hits and not bace1_hits:
        category = "BACE2_only_or_BACE2_context"
        confidence = "high"
        reason = "BACE2 is mentioned but BACE1 is not explicitly mentioned in assay metadata."
    elif bao_organism or vivo_hits:
        category = "in_vivo_or_organism_based"
        confidence = "medium" if not (bao_organism and vivo_hits) else "high"
        reason = "Organism-based or in-vivo context; not a direct biochemical training label."
    elif cell_free_hits and biochem_hits:
        # Explicit cell-free/protein assay wording takes precedence over a
        # potentially misleading BAO/cell-expression annotation. Keep the
        # metadata disagreement visible as a conflict for review.
        category = "direct_biochemical_BACE1"
        confidence = "high" if bace1_hits else "medium"
        reason = "Explicit cell-free/direct-protein assay wording plus biochemical evidence."
    elif cell_hits:
        category = "cellular_BACE1"
        confidence = "high" if bao_cell else "medium"
        reason = "Explicit cellular readout detected."
    elif biochem_hits:
        category = "direct_biochemical_BACE1"
        confidence = "high" if bace1_hits else "medium"
        reason = "Direct enzyme/protein assay evidence detected; no explicit cellular readout."
    elif bao_membrane or bao_tissue:
        category = "membrane_or_tissue_assay"
        confidence = "medium"
        reason = "Membrane or tissue context; requires review before biochemical training use."
    else:
        category = "ambiguous_manual_review"
        confidence = "low"
        reason = "Insufficient explicit evidence to assign assay context safely."

    # A cell-free biochemical description can coexist with cell metadata, or vice versa.
    # Flag these for review rather than hiding the conflict.
    conflict = bool(biochem_hits and (bao_cell or cell_hits))
    if conflict:
        evidence.append("CONFLICT: biochemical and cellular signals both detected")
        if category == "cellular_BACE1":
            confidence = "medium"
            reason += " Biochemical keywords also occur; inspect the full description."

    # The target export says BACE1, but check that the assay description supports it.
    if not bace1_hits and category not in {"BACE2_only_or_BACE2_context", "dual_BACE1_BACE2"}:
        evidence.append("BACE1 not explicit in assay text; target annotation comes from ChEMBL target selection")
        if category == "direct_biochemical_BACE1":
            confidence = "medium"

    return pd.Series({
        "assay_category": category,
        "classification_confidence": confidence,
        "classification_reason": reason,
        "classification_evidence": "; ".join(evidence) if evidence else "No decisive metadata signals",
        "bace1_mentioned_in_assay": bool(bace1_hits),
        "bace2_mentioned_in_assay": bool(bace2_hits),
        "cellular_signal": bool(bao_cell or cell_hits),
        "biochemical_signal": bool(biochem_hits),
        "classification_conflict": conflict,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", help="Path to the raw ChEMBL CSV export")
    parser.add_argument("--sep", default=";", help="CSV delimiter (default: ';')")
    parser.add_argument("--outdir", default="bace1_assay_classification", help="Output directory")
    parser.add_argument("--include-non-B-assays", action="store_true",
                        help="Include assay types other than B; default keeps assay_type B")
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, sep=args.sep, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["Standard Type", "Assay Type", "Assay Description", "BAO Label", "Target ChEMBL ID"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {df.columns.tolist()}")

    # Retain IC50 and Ki only, and biochemical assay type B by default.
    # Deliberately do NOT filter Standard Relation or Standard Units here:
    # these are retained as QC fields and can be filtered transparently later.
    mask = df["Standard Type"].astype(str).str.strip().str.upper().isin(["IC50", "KI"])
    if not args.include_non_B_assays:
        mask &= df["Assay Type"].astype(str).str.strip().str.upper().eq("B")
    selected = df.loc[mask].copy()

    # Keep a record of source row number for traceability.
    selected.insert(0, "source_row_number", selected.index + 2)  # +2 for header and 1-based numbering

    classified = selected.apply(classify_row, axis=1)
    result = pd.concat([selected.reset_index(drop=True), classified.reset_index(drop=True)], axis=1)

    # Add non-destructive QC flags. Do not remove records based on these flags.
    result["unit_is_nM"] = result["Standard Units"].astype(str).str.strip().str.lower().eq("nm")
    result["relation_is_equal"] = result["Standard Relation"].astype(str).str.strip().str.replace("'", "", regex=False).eq("=")
    result["has_pchembl_value"] = result["pChEMBL Value"].notna() if "pChEMBL Value" in result else False
    result["has_smiles"] = result["Smiles"].notna() & result["Smiles"].astype(str).str.strip().ne("") if "Smiles" in result else False
    result["has_validity_comment"] = (
        result["Data Validity Comment"].notna()
        & result["Data Validity Comment"].astype(str).str.strip().ne("")
        if "Data Validity Comment" in result else False
    )
    if "Potential Duplicate" in result:
        # ChEMBL exports this field as 0/1. Do not treat 0 as a positive flag.
        result["potential_duplicate_flag"] = (
            pd.to_numeric(result["Potential Duplicate"], errors="coerce").fillna(0).eq(1)
        )
    else:
        result["potential_duplicate_flag"] = False

    # Output full classification, plus focused subsets for inspection.
    result.to_csv(outdir / "bace1_ic50_ki_classified.csv", index=False)

    primary = result[result["assay_category"].eq("direct_biochemical_BACE1")].copy()
    cellular = result[result["assay_category"].eq("cellular_BACE1")].copy()
    dual = result[result["assay_category"].eq("dual_BACE1_BACE2")].copy()
    bace2 = result[result["assay_category"].eq("BACE2_only_or_BACE2_context")].copy()
    review = result[
        result["assay_category"].isin([
            "ambiguous_manual_review", "membrane_or_tissue_assay",
            "in_vivo_or_organism_based", "dual_BACE1_BACE2",
            "BACE2_only_or_BACE2_context",
        ]) | result["classification_conflict"]
    ].copy()

    primary.to_csv(outdir / "direct_biochemical_BACE1.csv", index=False)
    cellular.to_csv(outdir / "cellular_BACE1.csv", index=False)
    dual.to_csv(outdir / "dual_BACE1_BACE2.csv", index=False)
    bace2.to_csv(outdir / "BACE2_context_exclude_or_review.csv", index=False)
    review.to_csv(outdir / "manual_review.csv", index=False)

    # Summary by category and endpoint; include unit/relation breakdowns.
    summary = (
        result.groupby(["assay_category", "Standard Type"], dropna=False)
        .agg(
            records=("Molecule ChEMBL ID", "size"),
            unique_compounds=("Molecule ChEMBL ID", "nunique"),
            unique_assays=("Assay ChEMBL ID", "nunique"),
            missing_pchembl=("has_pchembl_value", lambda s: int((~s).sum())),
            missing_smiles=("has_smiles", lambda s: int((~s).sum())),
            validity_flagged=("has_validity_comment", "sum"),
            potential_duplicate_flagged=("potential_duplicate_flag", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(outdir / "classification_summary.csv", index=False)

    unit_relation = (
        result.groupby(["assay_category", "Standard Type", "Standard Units", "Standard Relation"], dropna=False)
        .size().reset_index(name="records")
    )
    unit_relation.to_csv(outdir / "units_relations_summary.csv", index=False)

    print("\n=== BACE1 assay classification complete ===")
    print(f"Input rows: {len(df):,}")
    print(f"Selected IC50/Ki records (assay type B unless overridden): {len(result):,}")
    print("\nRecords by assay category:")
    print(result["assay_category"].value_counts(dropna=False).to_string())
    print("\nRecords by category and endpoint:")
    print(summary.to_string(index=False))
    print("\nQC flags:")
    for col in ["unit_is_nM", "relation_is_equal", "has_pchembl_value", "has_smiles",
                "has_validity_comment", "potential_duplicate_flag", "classification_conflict"]:
        print(f"  {col}: {int(result[col].sum()):,} / {len(result):,}")
    print(f"\nOutputs written to: {outdir.resolve()}")
    print("\nIMPORTANT: Treat direct_biochemical_BACE1.csv as a candidate set, not a final validated dataset.")
    print("Review manual_review.csv and inspect assay-level classifications before training.")


if __name__ == "__main__":
    main()
