
import pandas as pd
import numpy as np

raw = pd.read_csv("raw_chembl_bace1.csv")

clean = pd.read_csv(
    "bace1_dataset/bace1_clean_activity_records.csv"
)

# High-potency IC50 records in original data
raw["standard_value"] = pd.to_numeric(
    raw["standard_value"], errors="coerce"
)

raw["pActivity"] = 9 - np.log10(raw["standard_value"])

high = raw[
    (raw["standard_type"] == "IC50") &
    (raw["pActivity"] >= 9)
].copy()

# Identify compounds retained in cleaned records
retained_ids = set(clean["molecule_chembl_id"].dropna())

high["retained"] = high["molecule_chembl_id"].isin(retained_ids)

print("IC50 records with pActivity >= 9:", len(high))
print("Retained:", high["retained"].sum())
print("Removed:", (~high["retained"]).sum())

print("\nHigh-potency records:")
print(
    high[
        [
            "molecule_chembl_id",
            "standard_value",
            "pActivity",
            "assay_description",
            "retained"
        ]
    ].sort_values("pActivity", ascending=False).to_string(index=False)
)

high.to_csv(
    "bace1_dataset/high_potency_record_audit.csv",
    index=False
)
