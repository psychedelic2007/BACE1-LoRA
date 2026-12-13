import pandas as pd
from chembl_webresource_client.new_client import new_client

act = new_client.activity

res = act.filter(
    target_chembl_id="CHEMBL4822",
    standard_type__in=["IC50", "Ki"],
    standard_relation="=",
    standard_units="nM",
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
    "pchembl_value"
])

df = pd.DataFrame(list(res))

print("Records:", len(df))
print(df[["standard_type", "standard_units", "standard_relation"]].value_counts(dropna=False))

df.to_csv("raw_chembl_bace1_verified.csv", index=False)
