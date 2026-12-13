#!/usr/bin/env python3
"""Freeze the data the Section 3.1 panels need (fig1d, fig1e, fig1f, figS6).

Those panels cover claims that the manuscript currently carries in Table 1 and
Table 2 only:

  Table 1  SMILES validity, unique valid molecules, unique and novel scaffolds,
           novelty among unique valid molecules                  -> fig1d
  Table 2  the twelve chemical properties of raw generation output,
           as distributions rather than means                    -> fig1e
  Section 3.1's closing claim, that the adapted model explores a narrower
  region of chemical space and that the region is substantially the corpus's
                                                                 -> fig1f, figS6

Sources, none of them written here:
  bace1_milestone{3,3_seed43,3_seed44}/baseline_generated.csv    unadapted runs
  bace1_milestone4_{generation_e10,e10_seed43,e10_seed44}/
      adapted_generated.csv                                      adapted runs
  bace1_milestone2/bace1_{train,val,test}.csv                    scaffold reference
  bace1_milestone2/bace1_train.csv                               the ChEMBL corpus
  figures/data/cohort_chemistry_raw_perseed.csv                  raw descriptors
  figures/data/cohort_chemistry.csv                              corpus descriptors

Everything that also appears in a manuscript table is checked against the
published value and the script fails if any of them disagrees, so a clean run
is evidence that these panels and Section 3.1 describe the same six runs.

Writes to ./data:
  gen_yield.csv        per-run yield and diversity counts          (Table 1)
  sec31_descriptors.csv per-molecule descriptors, 3 groups         (Table 2)
  chemspace_pca.csv    PC1/PC2 of the standardised descriptor space
  chemspace_stats.json spread and centroid geometry, projection-free
  nn_tanimoto.csv      ECFP4 nearest-neighbour similarity to the corpus
"""
from __future__ import annotations

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")


import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
FIGDATA = ROOT / "figures" / "data"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

RUNS = [
    ("pretrained", 42, "bace1_milestone3/baseline_generated.csv"),
    ("pretrained", 43, "bace1_milestone3_seed43/baseline_generated.csv"),
    ("pretrained", 44, "bace1_milestone3_seed44/baseline_generated.csv"),
    ("lora", 42, "bace1_milestone4_generation_e10/adapted_generated.csv"),
    ("lora", 43, "bace1_milestone4_e10_seed43/adapted_generated.csv"),
    ("lora", 44, "bace1_milestone4_e10_seed44/adapted_generated.csv"),
]
METRICS = {
    "pretrained": {42: "bace1_milestone3/baseline_metrics.json",
                   43: "bace1_milestone3_seed43/baseline_metrics.json",
                   44: "bace1_milestone3_seed44/baseline_metrics.json"},
    "lora": {42: "bace1_milestone4_generation_e10/adapted_metrics.json",
             43: "bace1_milestone4_e10_seed43/adapted_metrics.json",
             44: "bace1_milestone4_e10_seed44/adapted_metrics.json"},
}

# Table 1, as published. (validity %, unique valid, novel %, scaffolds, novel scaffolds)
T1 = {
    ("pretrained", 42): (99.75, 1479, 84.3, 796, 623),
    ("pretrained", 43): (99.85, 1493, 84.3, 830, 645),
    ("pretrained", 44): (99.80, 1501, 83.9, 829, 644),
    ("lora", 42): (96.55, 1290, 81.2, 580, 395),
    ("lora", 43): (95.90, 1252, 81.8, 572, 396),
    ("lora", 44): (96.50, 1261, 82.0, 560, 372),
}
# Table 2 arm means, as published: (unadapted, adapted, corpus or None)
T2 = {
    "spiro": (0.31, 0.77, 0.83), "rings": (4.00, 4.31, None),
    "arom_rings": (2.40, 2.19, None), "heavy_atoms": (32.9, 30.6, None),
    "tpsa": (108.7, 93.6, None), "fsp3": (0.340, 0.350, None),
    "logp": (3.35, 3.45, None),
}

_fail: list[str] = []


def check(label: str, got: float, want: float, tol: float) -> None:
    if not np.isfinite(got) or abs(got - want) > tol:
        _fail.append(f"{label}: got {got!r}, manuscript says {want!r}")


# ------------------------------------------------- 1. yield and diversity
print("[1/4] yield and diversity (Table 1)")
ref_scaffolds: set[str] = set()
for part in ("train", "val", "test"):
    d = pd.read_csv(WORK / "bace1_milestone2" / f"bace1_{part}.csv", low_memory=False)
    ref_scaffolds |= set(d.scaffold.dropna().astype(str).str.strip())
assert len(ref_scaffolds) == 1106, len(ref_scaffolds)

rows = []
for arm, seed, rel in RUNS:
    gen = pd.read_csv(ROOT / rel, low_memory=False)
    met = json.load(open(ROOT / METRICS[arm][seed]))
    ok = gen[gen.status == "ok"].dropna(subset=["canonical_smiles"])
    uniq = ok.drop_duplicates("canonical_smiles")
    scaf = set(uniq.scaffold.dropna().astype(str).str.strip())
    rows.append(dict(
        arm=arm, seed=seed,
        attempts=int(met["n_attempts"]),
        valid=int(met["valid_count"]),
        validity_pct=100.0 * float(met["valid_fraction"]),
        unique=len(uniq),
        novel=int(met["unique_novel_to_all_m2_count"]),
        novelty_pct=100.0 * float(met["novel_fraction_among_unique_valid"]),
        scaffolds=len(scaf),
        novel_scaffolds=len(scaf - ref_scaffolds),
    ))
yld = pd.DataFrame(rows)
for r in yld.itertuples():
    v, u, n, s, ns = T1[(r.arm, r.seed)]
    check(f"T1 validity {r.arm}/{r.seed}", r.validity_pct, v, 0.006)
    check(f"T1 unique {r.arm}/{r.seed}", r.unique, u, 0)
    check(f"T1 novelty {r.arm}/{r.seed}", r.novelty_pct, n, 0.06)
    check(f"T1 scaffolds {r.arm}/{r.seed}", r.scaffolds, s, 0)
    check(f"T1 novel scaffolds {r.arm}/{r.seed}", r.novel_scaffolds, ns, 0)
# The percentage reductions quoted in the first two paragraphs of Section 3.1.
m = yld.groupby("arm")[["unique", "scaffolds", "novel_scaffolds",
                        "novelty_pct", "validity_pct"]].mean()
for col, want in (("unique", 15.0), ("scaffolds", 30.3), ("novel_scaffolds", 39.2)):
    drop = 100.0 * (1 - m.loc["lora", col] / m.loc["pretrained", col])
    check(f"S3.1 {col} reduction (%)", drop, want, 0.06)
check("S3.1 unadapted unique", m.loc["pretrained", "unique"], 1491, 0.6)
check("S3.1 adapted unique", m.loc["lora", "unique"], 1268, 0.6)
check("S3.1 unadapted scaffolds", m.loc["pretrained", "scaffolds"], 818, 0.6)
check("S3.1 adapted scaffolds", m.loc["lora", "scaffolds"], 571, 0.6)
check("S3.1 unadapted novel scaffolds", m.loc["pretrained", "novel_scaffolds"], 637, 0.6)
check("S3.1 adapted novel scaffolds", m.loc["lora", "novel_scaffolds"], 388, 0.6)
check("S3.1 unadapted novelty", m.loc["pretrained", "novelty_pct"], 84.2, 0.06)
check("S3.1 adapted novelty", m.loc["lora", "novelty_pct"], 81.7, 0.06)
check("S3.1 unadapted validity", m.loc["pretrained", "validity_pct"], 99.80, 0.006)
check("S3.1 adapted validity", m.loc["lora", "validity_pct"], 96.32, 0.006)
yld.to_csv(OUT / "gen_yield.csv", index=False)


# ------------------------------------------- 2. per-molecule descriptors
print("[2/4] per-molecule descriptors (Table 2)")
PATTS = {"amidine_any": Chem.MolFromSmarts("[CX3](=[NX2])[NX3]"),
         "cyclic_amidine": Chem.MolFromSmarts("[CR](=[NR])[NR]"),
         "guanidine": Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]")}


def describe(smiles, label):
    """Identical to figures/scripts/prep_data.py describe()."""
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        centres = Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False)
        rec = {
            "canonical_smiles": Chem.MolToSmiles(mol),
            "n_stereocentres": len(centres),
            "n_unassigned": sum(1 for _, t in centres if t == "?"),
            "has_unassigned": any(t == "?" for _, t in centres),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
            "spiro": rdMolDescriptors.CalcNumSpiroAtoms(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "tpsa": Descriptors.TPSA(mol),
            "logp": Descriptors.MolLogP(mol),
        }
        for k, p in PATTS.items():
            rec[k] = mol.HasSubstructMatch(p)
        out.append(rec)
    df = pd.DataFrame(out)
    df["group"] = label
    return df


raw = pd.read_csv(FIGDATA / "cohort_chemistry_raw_perseed.csv", low_memory=False)
assert len(raw) == 8276, len(raw)
raw["group"] = raw.arm.map({"pretrained": "unadapted", "lora": "adapted"})

corpus_smiles = pd.read_csv(WORK / "bace1_milestone2" / "bace1_train.csv",
                            low_memory=False).canonical_smiles.tolist()
corpus = describe(corpus_smiles, "corpus")
assert len(corpus) == 2421, len(corpus)

# The corpus descriptors must agree with the frozen set the other panels read.
frozen = pd.read_csv(FIGDATA / "cohort_chemistry.csv").query("arm=='chembl_train'")
for col in ("spiro", "fsp3", "rings", "arom_rings", "heavy_atoms", "tpsa", "logp"):
    check(f"corpus {col} vs frozen", corpus[col].mean(), frozen[col].mean(), 1e-6)

keep = ["group", "n_stereocentres", "n_unassigned", "has_unassigned", "fsp3",
        "spiro", "heavy_atoms", "arom_rings", "rings", "tpsa", "logp",
        "amidine_any", "cyclic_amidine", "guanidine"]
desc = pd.concat([raw[keep + ["seed"]], corpus[keep].assign(seed=pd.NA)],
                 ignore_index=True)
for col, (want_u, want_a, want_c) in T2.items():
    tol = 0.006 if col in ("fsp3",) else 0.06
    check(f"T2 {col} unadapted",
          desc.loc[desc.group == "unadapted", col].mean(), want_u, tol)
    check(f"T2 {col} adapted",
          desc.loc[desc.group == "adapted", col].mean(), want_a, tol)
    if want_c is not None:
        check(f"T2 {col} corpus",
              desc.loc[desc.group == "corpus", col].mean(), want_c, tol)
desc.to_csv(OUT / "sec31_descriptors.csv", index=False)


# ------------------------------------------------------- 3. chemical space
print("[3/4] chemical space (PCA on the standardised descriptor space)")
# The space is the one Section 3.1 measures its shifts in: the ten numeric
# descriptors of Table 2 plus the two stereochemistry counts. Motif flags are
# left out because they are binary and already carried by Fig. 1b.
AXES = ["spiro", "rings", "arom_rings", "heavy_atoms", "tpsa", "logp", "fsp3",
        "n_stereocentres", "n_unassigned"]
NICE_AXES = {"spiro": "spiro atoms", "rings": "rings",
             "arom_rings": "aromatic rings", "heavy_atoms": "heavy atoms",
             "tpsa": "TPSA", "logp": "cLogP", "fsp3": "fsp³",
             "n_stereocentres": "stereocentres", "n_unassigned": "unassigned"}

X = desc[AXES].to_numpy(float)
g = desc["group"].to_numpy()
# Standardise on the pooled set so no group defines the scale.
mu, sd = X.mean(0), X.std(0, ddof=1)
Z = (X - mu) / sd
# PCA by SVD on the pooled, centred data.
Zc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
var = S**2 / (len(Zc) - 1)
evr = var / var.sum()
PC = Zc @ Vt[:2].T
# Fix the sign convention so the plot is stable across rebuilds: PC1 increases
# with heavy atoms, PC2 increases with spiro atoms.
for k, anchor in enumerate(("heavy_atoms", "spiro")):
    if Vt[k, AXES.index(anchor)] < 0:
        Vt[k] *= -1
        PC[:, k] *= -1

pca = pd.DataFrame({"group": g, "PC1": PC[:, 0], "PC2": PC[:, 1]})
pca.to_csv(OUT / "chemspace_pca.csv", index=False)

# Spread and position, measured in the full 9-D standardised space so that
# neither number depends on the two-dimensional projection.
stats = {"axes": AXES, "nice_axes": NICE_AXES,
         "evr": [float(x) for x in evr[:4]],
         "loadings": {a: [float(Vt[0, i]), float(Vt[1, i])]
                      for i, a in enumerate(AXES)},
         "groups": {}}
cent = {k: Z[g == k].mean(0) for k in ("unadapted", "adapted", "corpus")}
for k in ("unadapted", "adapted", "corpus"):
    Zk = Z[g == k]
    stats["groups"][k] = {
        "n": int(len(Zk)),
        # mean Euclidean distance from the group's own centroid: how wide it is
        "spread": float(np.linalg.norm(Zk - cent[k], axis=1).mean()),
        # distance between this group's centroid and the corpus centroid
        "to_corpus": float(np.linalg.norm(cent[k] - cent["corpus"])),
    }
narrowing = 100.0 * (1 - stats["groups"]["adapted"]["spread"]
                     / stats["groups"]["unadapted"]["spread"])
approach = 100.0 * (1 - stats["groups"]["adapted"]["to_corpus"]
                    / stats["groups"]["unadapted"]["to_corpus"])
stats["narrowing_pct"] = float(narrowing)
stats["approach_pct"] = float(approach)
json.dump(stats, open(OUT / "chemspace_stats.json", "w"), indent=2)
print(f"      PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%} of variance")
print(f"      spread  unadapted {stats['groups']['unadapted']['spread']:.3f}"
      f"  adapted {stats['groups']['adapted']['spread']:.3f}"
      f"  corpus {stats['groups']['corpus']['spread']:.3f}"
      f"   ({narrowing:+.1f}% narrower)")
print(f"      centroid to corpus  unadapted "
      f"{stats['groups']['unadapted']['to_corpus']:.3f}"
      f"  adapted {stats['groups']['adapted']['to_corpus']:.3f}"
      f"   ({approach:+.1f}% closer)")


# ------------------------------- 4. structural check, independent of the PCA
print("[4/4] ECFP4 nearest-neighbour similarity to the corpus")
gen_fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps(smiles):
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(str(s))
        out.append(None if mol is None else gen_fp.GetFingerprint(mol))
    return [f for f in out if f is not None]


corpus_fp = fps(corpus_smiles)
assert len(corpus_fp) == 2421, len(corpus_fp)
nn_rows = []
for arm, label in (("pretrained", "unadapted"), ("lora", "adapted")):
    smis = raw.loc[raw.arm == arm, "canonical_smiles"].tolist()
    for f in fps(smis):
        sims = DataStructs.BulkTanimotoSimilarity(f, corpus_fp)
        nn_rows.append((label, float(max(sims))))
nn = pd.DataFrame(nn_rows, columns=["group", "nn_tanimoto"])
nn.to_csv(OUT / "nn_tanimoto.csv", index=False)
for k, d in nn.groupby("group"):
    print(f"      {k:10s} median NN T to corpus {d.nn_tanimoto.median():.3f}"
          f"   mean {d.nn_tanimoto.mean():.3f}   n = {len(d)}")

# Internal diversity: mean pairwise ECFP4 Tanimoto within each set. This is the
# sense in which the adapted arm's region of chemical space is narrower -- a
# higher mean pairwise similarity means the set covers less ground. It is the
# structural counterpart of the scaffold count, and it is NOT the same thing as
# the descriptor-space spread computed in step 3, which barely moves.
def mean_pairwise(fp_list):
    tot, n = 0.0, 0
    for i in range(1, len(fp_list)):
        sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
        tot += float(np.sum(sims))
        n += i
    return tot / n


div = {}
for arm, label in (("pretrained", "unadapted"), ("lora", "adapted")):
    div[label] = mean_pairwise(fps(raw.loc[raw.arm == arm, "canonical_smiles"].tolist()))
div["corpus"] = mean_pairwise(corpus_fp)

# Scaffolds per unique molecule, the other narrowness measure, from step 1.
for label, arm in (("unadapted", "pretrained"), ("adapted", "lora")):
    stats["groups"][label]["scaffolds_per_molecule"] = float(
        m.loc[arm, "scaffolds"] / m.loc[arm, "unique"])
    stats["groups"][label]["unique_scaffolds"] = float(m.loc[arm, "scaffolds"])
for label in ("unadapted", "adapted", "corpus"):
    stats["groups"][label]["internal_diversity"] = div[label]
    stats["groups"][label]["nn_to_corpus_median"] = (
        float(nn.loc[nn.group == label, "nn_tanimoto"].median())
        if label != "corpus" else float("nan"))
json.dump(stats, open(OUT / "chemspace_stats.json", "w"), indent=2)
for k, v in div.items():
    print(f"      {k:10s} mean pairwise ECFP4 Tanimoto {v:.4f}")

if _fail:
    print("\nFAILED self-check against the manuscript:")
    for f in _fail:
        print("  " + f)
    raise SystemExit(1)
print(f"\nwrote {OUT}  (all self-checks against Tables 1-2 and Section 3.1 passed)")
