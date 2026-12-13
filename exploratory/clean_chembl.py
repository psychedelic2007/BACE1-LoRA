import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import pandas as pd

df = pd.read_csv("raw_chembl_bace1.csv")
df = df.dropna(subset=["canonical_smiles", "standard_value"])
df["standard_value"] = df["standard_value"].astype(float)
df = df[df.standard_value > 0]
df["pActivity"] = 9 - np.log10(df.standard_value)   # nM -> pIC50/pKi

# drop obvious cell-based / non-enzymatic assays by description
bad = ["cell", "hek", "cho", "sh-sy5y", "cns", "brain", "plasma", "in vivo", "csf", "abeta40 reduction"]
mask = df.assay_description.fillna("").str.lower().apply(lambda s: any(b in s for b in bad))
df = df[~mask]

lfc = rdMolStandardize.LargestFragmentChooser()
unc = rdMolStandardize.Uncharger()
def standardise(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    m = unc.uncharge(lfc.choose(m))
    # keep organic drug-like molecules only
    if not (200 <= Descriptors.MolWt(m) <= 700): return None
    if any(a.GetSymbol() not in {"C","H","N","O","S","F","Cl","Br","I","P"} for a in m.GetAtoms()): return None
    Chem.RemoveStereochemistry(m) if False else None   # keep stereo; BACE1 is stereo-sensitive
    return Chem.MolToSmiles(m)

df["smiles"] = df.canonical_smiles.apply(standardise)
df = df.dropna(subset=["smiles"])

g = df.groupby("smiles").pActivity.agg(["median", "std", "count"]).reset_index()
g["std"] = g["std"].fillna(0)
g = g[g["std"] <= 1.0]               # discard if replicates span > ~1 log unit
g = g.rename(columns={"median": "pActivity"})
g.to_csv("bace1_clean_all.csv", index=False)

actives = g[g.pActivity >= 7.0]      # IC50/Ki <= 100 nM
print(len(g), "unique compounds;", len(actives), "actives (pActivity >= 7)")
actives.to_csv("bace1_actives_pAct7.csv", index=False)
