
import pandas as pd
from pathlib import Path

INPUT = "bace1_assay_classification/bace1_ic50_ki_classified.csv"
OUTDIR = Path("bace1_assay_classification/assay_audit")
OUTDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, low_memory=False)

# Make sure assay IDs are treated consistently.
df["Assay ChEMBL ID"] = df["Assay ChEMBL ID"].fillna("MISSING_ASSAY_ID")

def unique_values(series):
    values = series.dropna().astype(str).str.strip()
    values = sorted(set(v for v in values if v and v.lower() != "nan"))
    return " | ".join(values)

def first_nonempty(series):
    values = series.dropna().astype(str).str.strip()
    values = values[values.ne("") & values.str.lower().ne("nan")]
    return values.iloc[0] if len(values) else ""

# Columns to preserve as assay-level metadata.
metadata_columns = [
    "Assay Description",
    "Assay Type",
    "BAO Format ID",
    "BAO Label",
    "Assay Organism",
    "Assay Cell Type",
    "Assay Tissue Name",
    "Assay Subcellular Fraction",
    "Assay Parameters",
    "Assay Variant Mutation",
    "Assay Variant Accession",
    "Target Name",
    "Target Organism",
    "Target Type",
]

aggregation = {
    "records": ("Assay ChEMBL ID", "size"),
    "unique_compounds": ("Molecule ChEMBL ID", "nunique"),
    "endpoints": ("Standard Type", unique_values),
    "categories": ("assay_category", unique_values),
    "confidence": ("classification_confidence", unique_values),
    "conflict_records": ("classification_conflict", "sum"),
    "biochemical_records": ("biochemical_signal", "sum"),
    "cellular_records": ("cellular_signal", "sum"),
    "missing_pchembl": ("has_pchembl_value", lambda x: (~x).sum()),
    "validity_flagged": ("has_validity_comment", "sum"),
    "potential_duplicate_flagged": ("potential_duplicate_flag", "sum"),
}

for col in metadata_columns:
    if col in df.columns:
        aggregation[col] = (col, first_nonempty)

audit = (
    df.groupby("Assay ChEMBL ID", dropna=False)
      .agg(**aggregation)
      .reset_index()
)

audit["multiple_categories"] = (
    audit["categories"].str.contains(r"\|", regex=True)
)

audit["requires_review"] = (
    audit["conflict_records"].gt(0)
    | audit["multiple_categories"]
    | audit["categories"].str.contains(
        "ambiguous_manual_review|dual_BACE1_BACE2",
        regex=True,
        na=False
    )
)

# All assays, ordered by number of records.
audit.sort_values(
    ["requires_review", "records"],
    ascending=[False, False]
).to_csv(OUTDIR / "all_assays_audit.csv", index=False)

# Candidate biochemical assays.
primary = audit[
    audit["categories"].str.contains(
        "direct_biochemical_BACE1", na=False
    )
].copy()

primary.sort_values(
    ["conflict_records", "records"],
    ascending=[False, False]
).to_csv(OUTDIR / "biochemical_assays_to_review.csv", index=False)

# Assays with biochemical/cellular conflicts.
conflicts = audit[audit["conflict_records"].gt(0)].copy()

conflicts.sort_values(
    "conflict_records", ascending=False
).to_csv(OUTDIR / "conflicting_assays.csv", index=False)

# Ambiguous assays.
ambiguous = audit[
    audit["categories"].str.contains(
        "ambiguous_manual_review", na=False
    )
].copy()

ambiguous.to_csv(OUTDIR / "ambiguous_assays.csv", index=False)

print("\n=== ASSAY-LEVEL AUDIT ===")
print("Activity records:", len(df))
print("Unique assays:", len(audit))
print("Candidate biochemical assays:", len(primary))
print("Conflicting assays:", len(conflicts))
print("Ambiguous assays:", len(ambiguous))

print("\nRecords by assay category:")
print(df["assay_category"].value_counts())

print("\nUnique assays by category:")
print(
    audit["categories"].value_counts()
)

print("\nOutputs:", OUTDIR.resolve())
