from chembl_webresource_client.new_client import new_client
import pandas as pd

activity = new_client.activity

results = activity.filter(
    target_chembl_id="CHEMBL4822",
    standard_type__in=["IC50", "Ki"],
    assay_type="B"
).only([
    "activity_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "target_chembl_id",
    "assay_chembl_id",
    "assay_description",
    "assay_type",
    "bao_format",
    "document_chembl_id",
    "standard_type",
    "standard_value",
    "standard_units",
    "standard_relation",
    "pchembl_value",
    "data_validity_comment",
    "potential_duplicate",
    "standard_flag"
])

df = pd.DataFrame(list(results))

print("Total extracted records:", len(df))
print("\nMeasurement types:")
print(df["standard_type"].value_counts(dropna=False))

print("\nUnits:")
print(df["standard_units"].value_counts(dropna=False))

print("\nRelations:")
print(df["standard_relation"].value_counts(dropna=False))

print("\nMissing values:")
print(df[[
    "standard_value",
    "standard_units",
    "standard_relation",
    "pchembl_value"
]].isna().sum())

df.to_csv("raw_chembl_bace1_verified.csv", index=False)

print("\nSaved: raw_chembl_bace1_verified.csv")
