
import pandas as pd
import numpy as np

df = pd.read_csv("raw_chembl_bace1.csv")

print("Missing pChEMBL values:")
print(df["pchembl_value"].isna().sum())

print("\nAvailable measurement types:")
print(df["standard_type"].value_counts())

print("\nOriginal pChEMBL distribution:")
print(df.groupby("standard_type")["pchembl_value"].describe())

# Compare calculated pActivity with ChEMBL pChEMBL
df["calculated_pActivity"] = (
    9 - np.log10(
        pd.to_numeric(df["standard_value"], errors="coerce")
    )
)

df["pchembl_value"] = pd.to_numeric(
    df["pchembl_value"], errors="coerce"
)

comparison = df.dropna(
    subset=["calculated_pActivity", "pchembl_value"]
).copy()

comparison["difference"] = (
    comparison["calculated_pActivity"] -
    comparison["pchembl_value"]
)

print("\nComparison between calculated pActivity and pChEMBL:")
print(comparison["difference"].describe())

print("\nRecords with discrepancy > 0.1:")
print(
    (comparison["difference"].abs() > 0.1).sum()
)

# Inspect exceptionally potent measurements
print("\nTop 20 original potency measurements:")

print(
    df.sort_values(
        "pchembl_value",
        ascending=False
    )[
        [
            "molecule_chembl_id",
            "standard_type",
            "standard_value",
            "pchembl_value",
            "assay_description"
        ]
    ].head(20).to_string(index=False)
)

# Check why highly potent measurements disappeared
clean = pd.read_csv(
    "bace1_dataset/bace1_clean_all.csv"
)

print("\nCleaned IC50 potency distribution:")
print(clean["pActivity"].describe())
