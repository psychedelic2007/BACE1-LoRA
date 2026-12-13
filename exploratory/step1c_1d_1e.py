
import os
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "raw_chembl_bace1.csv"
OUTPUT_DIR = "bace1_dataset"

# Molecular weight range
MIN_MW = 200
MAX_MW = 700

# Active threshold: pIC50/pKi >= 7
ACTIVE_THRESHOLD = 7.0

# Maximum allowed standard deviation of potency measurements
MAX_POTENCY_STD = 1.0

# Keep assay types separate for the main analysis.
# IC50 is the primary endpoint; Ki is retained separately.
PRIMARY_ENDPOINT = "IC50"

# Paste the canonical SMILES of MLC10 here.
MLC10_SMILES = "FC(=C(C)N=C1N(C[C@H]2C(=O)N3C)C[C@@]2(NC3=N)C(=CC(=C2)C(=CN=C3)C=C3)C=C2)C(=C1)C"

# Morgan fingerprint settings
FP_RADIUS = 2
FP_BITS = 2048

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD RAW DATA
# ============================================================

print("\n" + "=" * 65)
print("STEP 1C: DATA CLEANING AND STANDARDISATION")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

print("\nRaw dataset:")
print("Number of activity records:", len(df))
print("Columns:", df.columns.tolist())

required_columns = [
    "canonical_smiles",
    "standard_value",
    "standard_type"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")


# ============================================================
# 3. BASIC DATA CLEANING
# ============================================================

initial_count = len(df)

df = df.dropna(
    subset=["canonical_smiles", "standard_value", "standard_type"]
).copy()

df["standard_value"] = pd.to_numeric(
    df["standard_value"], errors="coerce"
)

df = df.dropna(subset=["standard_value"])

df = df[df["standard_value"] > 0].copy()

print("\nAfter removing missing/invalid measurements:")
print(len(df))


# ============================================================
# 4. FILTER ACTIVITY MEASUREMENTS
# ============================================================

# Only IC50 and Ki measurements
df["standard_type"] = df["standard_type"].astype(str).str.upper()

df = df[
    df["standard_type"].isin(["IC50", "KI"])
].copy()

# Only measurements in nM
if "standard_units" in df.columns:
    df = df[
        df["standard_units"].astype(str).str.lower().eq("nm")
    ].copy()

# Only exact measurements
if "standard_relation" in df.columns:
    df = df[
        df["standard_relation"].astype(str).str.strip().eq("=")
    ].copy()

print("\nAfter activity measurement filtering:")
print("Records:", len(df))
print(df["standard_type"].value_counts())


# ============================================================
# 5. CONVERT TO pACTIVITY
# ============================================================

# pActivity = 9 - log10(concentration in nM)

df["pActivity"] = 9 - np.log10(df["standard_value"])

print("\nPotency distribution:")
print(df["pActivity"].describe())


# ============================================================
# 6. ASSAY DESCRIPTION FILTERING
# ============================================================

# These descriptions are flagged for manual inspection.
# Avoid automatically removing every record containing
# a broad term such as "cell".

bad_keywords = [
    "cell-based",
    "cellular assay",
    "hek293",
    "sh-sy5y",
    "in vivo",
    "plasma concentration",
    "brain concentration",
    "csf concentration",
    "abeta40 reduction",
    "amyloid beta production"
]

if "assay_description" in df.columns:

    descriptions = (
        df["assay_description"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    df["assay_flagged"] = descriptions.apply(
        lambda description: any(
            keyword in description for keyword in bad_keywords
        )
    )

    flagged = df[df["assay_flagged"]].copy()

    flagged.to_csv(
        f"{OUTPUT_DIR}/flagged_assays_manual_review.csv",
        index=False
    )

    print("\nAssay description screening:")
    print("Flagged records:", len(flagged))

    df = df[~df["assay_flagged"]].copy()

else:
    print("\nWARNING: assay_description unavailable.")
    print("Skipping assay description filtering.")


# ============================================================
# 7. SMILES STANDARDISATION
# ============================================================

print("\nStandardising molecular structures...")

largest_fragment = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()
normalizer = rdMolStandardize.Normalizer()
reionizer = rdMolStandardize.Reionizer()


def standardise_smiles(smiles):

    try:

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is None:
            return None

        # Standardise functional groups and structures
        mol = normalizer.normalize(mol)

        # Select the largest molecular fragment
        mol = largest_fragment.choose(mol)

        # Standardise charge state
        mol = uncharger.uncharge(mol)
        mol = reionizer.reionize(mol)

        # Sanitise molecular structure
        Chem.SanitizeMol(mol)

        # Molecular weight filtering
        mw = Descriptors.MolWt(mol)

        if not (MIN_MW <= mw <= MAX_MW):
            return None

        # Restrict elements to common medicinal chemistry atoms
        allowed_atoms = {
            "C", "N", "O", "S", "F",
            "Cl", "Br", "I", "P"
        }

        for atom in mol.GetAtoms():

            if atom.GetSymbol() not in allowed_atoms:
                return None

        # Preserve stereochemistry
        canonical_smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True
        )

        return canonical_smiles

    except Exception:
        return None


tqdm.pandas()

df["smiles"] = df["canonical_smiles"].progress_apply(
    standardise_smiles
)

before_smiles = len(df)

df = df.dropna(subset=["smiles"]).copy()

print("\nAfter molecular standardisation:")
print("Valid records:", len(df))
print("Removed records:", before_smiles - len(df))


# ============================================================
# 8. ADD MOLECULAR DESCRIPTORS
# ============================================================

print("\nCalculating molecular descriptors...")

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    return pd.Series({
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotatableBonds": Descriptors.NumRotatableBonds(mol),
        "RingCount": Descriptors.RingCount(mol)
    })


descriptors = df["smiles"].apply(calculate_descriptors)

df = pd.concat(
    [df.reset_index(drop=True),
     descriptors.reset_index(drop=True)],
    axis=1
)


# ============================================================
# 9. SAVE CLEANED ACTIVITY RECORDS
# ============================================================

clean_file = f"{OUTPUT_DIR}/bace1_clean_activity_records.csv"

df.to_csv(clean_file, index=False)

print("\nCleaned activity records saved:")
print(clean_file)


# ============================================================
# 10. STEP 1D: COLLAPSE DUPLICATE COMPOUNDS
# ============================================================

print("\n" + "=" * 65)
print("STEP 1D: DUPLICATE COLLAPSING AND POTENCY AGGREGATION")
print("=" * 65)

# Important:
# Aggregate IC50 and Ki independently.
# They are related but not interchangeable measurements.

group_columns = ["smiles", "standard_type"]

aggregated = (
    df.groupby(group_columns)
    .agg(
        pActivity=("pActivity", "median"),
        potency_std=("pActivity", "std"),
        measurement_count=("pActivity", "count"),
        MW=("MW", "first"),
        LogP=("LogP", "first"),
        TPSA=("TPSA", "first"),
        HBD=("HBD", "first"),
        HBA=("HBA", "first"),
        RotatableBonds=("RotatableBonds", "first"),
        RingCount=("RingCount", "first")
    )
    .reset_index()
)

aggregated["potency_std"] = (
    aggregated["potency_std"].fillna(0)
)

print("\nAggregated measurements:")
print("Unique compound-endpoint pairs:", len(aggregated))


# ============================================================
# 11. REMOVE INCONSISTENT MEASUREMENTS
# ============================================================

# Only apply the consistency threshold when there are
# multiple measurements for the same compound and endpoint.

inconsistent = aggregated[
    (aggregated["measurement_count"] > 1) &
    (aggregated["potency_std"] > MAX_POTENCY_STD)
].copy()

inconsistent.to_csv(
    f"{OUTPUT_DIR}/inconsistent_compounds.csv",
    index=False
)

consistent = aggregated[
    aggregated["potency_std"] <= MAX_POTENCY_STD
].copy()

print("\nConsistency filtering:")
print("Inconsistent compound-endpoint pairs:", len(inconsistent))
print("Retained compound-endpoint pairs:", len(consistent))


# ============================================================
# 12. SAVE ALL CLEAN COMPOUNDS
# ============================================================

consistent.to_csv(
    f"{OUTPUT_DIR}/bace1_clean_all_by_endpoint.csv",
    index=False
)

# Extract the primary endpoint (IC50 by default)
primary = consistent[
    consistent["standard_type"] == PRIMARY_ENDPOINT
].copy()

primary = primary.rename(
    columns={"pActivity": "pActivity"}
)

primary.to_csv(
    f"{OUTPUT_DIR}/bace1_clean_all.csv",
    index=False
)


# ============================================================
# 13. GENERATE ACTIVE COMPOUND DATASET
# ============================================================

actives = primary[
    primary["pActivity"] >= ACTIVE_THRESHOLD
].copy()

actives = actives.sort_values(
    "pActivity", ascending=False
)

actives.to_csv(
    f"{OUTPUT_DIR}/bace1_actives_pAct7.csv",
    index=False
)

print("\n" + "=" * 65)
print("ACTIVE COMPOUND DATASET")
print("=" * 65)

print("Primary endpoint:", PRIMARY_ENDPOINT)
print("Unique compounds:", len(primary))
print("Active compounds:", len(actives))
print("Activity threshold:", ACTIVE_THRESHOLD)

print("\nPotency distribution of actives:")
print(actives["pActivity"].describe())


# ============================================================
# 14. STEP 1E: SCAFFOLD DIVERSITY
# ============================================================

print("\n" + "=" * 65)
print("STEP 1E: SCAFFOLD DIVERSITY ANALYSIS")
print("=" * 65)


def get_scaffold(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    return Chem.MolToSmiles(
        scaffold,
        canonical=True
    )


actives["scaffold"] = actives["smiles"].apply(
    get_scaffold
)

scaffold_counts = (
    actives["scaffold"]
    .value_counts()
    .reset_index()
)

scaffold_counts.columns = [
    "scaffold",
    "compound_count"
]

scaffold_counts["percentage"] = (
    scaffold_counts["compound_count"] /
    len(actives) * 100
)

n_scaffolds = actives["scaffold"].nunique()

largest_scaffold_count = (
    scaffold_counts["compound_count"].max()
    if len(scaffold_counts) else 0
)

largest_scaffold_percentage = (
    largest_scaffold_count / len(actives) * 100
    if len(actives) else 0
)

print("\nScaffold statistics:")
print("Unique compounds:", len(actives))
print("Unique Murcko scaffolds:", n_scaffolds)
print(
    "Largest scaffold:",
    largest_scaffold_count,
    "compounds"
)
print(
    "Largest scaffold representation:",
    round(largest_scaffold_percentage, 2),
    "%"
)

print("\nTop 10 scaffolds:")
print(scaffold_counts.head(10).to_string(index=False))

scaffold_counts.to_csv(
    f"{OUTPUT_DIR}/bace1_scaffold_distribution.csv",
    index=False
)

actives.to_csv(
    f"{OUTPUT_DIR}/bace1_actives_with_scaffolds.csv",
    index=False
)


# ============================================================
# 15. MLC10 SIMILARITY ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("MLC10 NEAREST-NEIGHBOUR SIMILARITY")
print("=" * 65)


def get_fingerprint(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return AllChem.GetMorganFingerprintAsBitVect(
        mol,
        FP_RADIUS,
        nBits=FP_BITS
    )


if MLC10_SMILES is not None:

    mlc10_fp = get_fingerprint(MLC10_SMILES)

    if mlc10_fp is None:

        print("ERROR: MLC10 SMILES is invalid.")

    elif len(actives) == 0:

        print("No active compounds available for comparison.")

    else:

        similarities = []

        for smiles in actives["smiles"]:

            fp = get_fingerprint(smiles)

            if fp is not None:

                similarity = DataStructs.TanimotoSimilarity(
                    mlc10_fp,
                    fp
                )

                similarities.append({
                    "smiles": smiles,
                    "tanimoto": similarity
                })

        similarity_df = pd.DataFrame(similarities)

        similarity_df = similarity_df.sort_values(
            "tanimoto",
            ascending=False
        )

        print(
            "\nMaximum Tanimoto similarity:",
            round(similarity_df.iloc[0]["tanimoto"], 4)
        )

        print("\nTop 10 nearest neighbours:")

        print(
            similarity_df.head(10).to_string(index=False)
        )

        similarity_df.to_csv(
            f"{OUTPUT_DIR}/mlc10_nearest_neighbours.csv",
            index=False
        )

else:

    print(
        "MLC10_SMILES not supplied. "
        "Skipping similarity calculation."
    )


# ============================================================
# 16. FINAL SUMMARY REPORT
# ============================================================

summary = {
    "Raw_records": initial_count,
    "Clean_activity_records": len(df),
    "Aggregated_compound_endpoint_pairs": len(aggregated),
    "Consistent_compound_endpoint_pairs": len(consistent),
    "Unique_primary_endpoint_compounds": len(primary),
    "Active_compounds": len(actives),
    "Unique_Murcko_scaffolds": n_scaffolds,
    "Largest_scaffold_count": largest_scaffold_count,
    "Largest_scaffold_percentage": round(
        largest_scaffold_percentage, 2
    ),
    "Primary_endpoint": PRIMARY_ENDPOINT,
    "Active_threshold": ACTIVE_THRESHOLD
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    f"{OUTPUT_DIR}/dataset_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL DATASET SUMMARY")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nAll outputs saved in:", OUTPUT_DIR)

print("\nSTEP 1C, 1D AND 1E COMPLETED.")
