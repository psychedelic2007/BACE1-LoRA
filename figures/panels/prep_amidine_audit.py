#!/usr/bin/env python3
"""Freeze the amidine-prevalence audit of the 2,421-compound ChEMBL corpus.

Written to answer one question: is "amidine-bearing chemotypes dominate the
BACE1 actives" true? It is two claims, and they do not both hold.

  (1) Motif prevalence. 85.0% of the corpus matches the project's amidine
      pattern, and that reproduces the manuscript's Table 2 corpus value. But
      [NX3;!$(N=*)][CX3]=[NX2,NX3+] is a *family* pattern: it catches the
      guanidine, cyclic isourea (aminooxazine) and isothiourea (aminothiazine)
      analogues as well as a true C-amidine. Panel (a) partitions the 85% by
      the third substituent on the sp2 carbon, so the loose usage is documented
      rather than asserted.

  (2) Chemotype dominance. This one fails. The corpus carries 804 distinct
      Murcko scaffolds and the largest is 5.7% of compounds, so no chemotype
      dominates. Panel (b) is the cumulative top-N coverage curve. It is in the
      figure precisely because it is the check that refutes the wording.

Corpus is bace1_milestone2/bace1_train.csv - the same file prep_data.py reads
as `chembl_train`, so the 85.0% here and the 85.0 in Table 2 are one number.

Usage:  python prep_amidine_audit.py
"""
from __future__ import annotations

import collections
import json
import os

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
# BACE1_ROOT when set (the released repo sets it); otherwise the working
# project two levels up, which is where this was developed.
ROOT = os.environ.get("BACE1_ROOT") or os.path.abspath(
    os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

CORPUS = os.path.join(ROOT, "bace1_milestone2", "bace1_train.csv")

# The project's family pattern, copied verbatim from figures/scripts/prep_data.py.
AMIDINE_ANY = "[NX3;!$(N=*)][CX3]=[NX2,NX3+]"

# Partition of that family by the third substituent on the amidine carbon.
# Order is fixed and is the order the panel draws: the strict reading first,
# then the three heteroatom analogues by prevalence.
FAMILIES = [
    ("true_C_amidine",  "[NX3;!$(N=*)][CX3](=[NX2,NX3+])[#6]",  "Amidine\nN–C(=N)–C",      True),
    ("guanidine_NCN",   "[NX3;!$(N=*)][CX3](=[NX2,NX3+])[NX3]", "Guanidine\nN–C(=N)–N",    False),
    ("isourea_NCO",     "[NX3;!$(N=*)][CX3](=[NX2,NX3+])[OX2]", "Cyclic isourea\nN–C(=N)–O", False),
    ("isothiourea_NCS", "[NX3;!$(N=*)][CX3](=[NX2,NX3+])[SX2]", "Isothiourea\nN–C(=N)–S",  False),
]
TOP_N = [1, 3, 5, 10, 20, 50, 100]

df = pd.read_csv(CORPUS)
smiles = [str(s) for s in df.canonical_smiles]

patt_any = Chem.MolFromSmarts(AMIDINE_ANY)
patts = {k: Chem.MolFromSmarts(s) for k, s, _, _ in FAMILIES}
assert patt_any is not None and all(p is not None for p in patts.values())

mols, scaffolds, unparseable = [], [], 0
for smi in smiles:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        unparseable += 1
        continue
    mols.append(m)
    scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
n = len(mols)

hit_any = {i for i, m in enumerate(mols) if m.HasSubstructMatch(patt_any)}
hits = {k: {i for i, m in enumerate(mols) if m.HasSubstructMatch(p)}
        for k, p in patts.items()}

# A molecule can carry two warheads, so these overlap and must not be stacked
# to 85%. The panel draws them as independent bars and says so.
fam_rows = [{"key": k, "label": lab, "strict": strict, "smarts": sm,
             "n": len(hits[k]),
             "pct_corpus": round(100 * len(hits[k]) / n, 2),
             "pct_of_amidine_hits": round(100 * len(hits[k]) / len(hit_any), 2)}
            for k, sm, lab, strict in FAMILIES]

hetero = hits["guanidine_NCN"] | hits["isourea_NCO"] | hits["isothiourea_NCS"]
c_only = hits["true_C_amidine"] - hetero

# --- scaffold concentration -------------------------------------------------
counts = collections.Counter(scaffolds)
by_scaffold = {}
for i, s in enumerate(scaffolds):
    by_scaffold.setdefault(s, []).append(i)

ranked = counts.most_common()
cum, run = [], 0
for rank, (scaf, k) in enumerate(ranked, 1):
    run += k
    cum.append({"rank": rank, "n": k,
                "pct": round(100 * k / n, 4),
                "cum_pct": round(100 * run / n, 4)})

top10 = [{"rank": r, "scaffold": s, "n": k,
          "pct": round(100 * k / n, 2),
          "n_amidine": len(by_scaffold[s] and
                           [i for i in by_scaffold[s] if i in hit_any])}
         for r, (s, k) in enumerate(ranked[:10], 1)]

payload = {
    "corpus_file": os.path.relpath(CORPUS, ROOT),
    "n_rows": int(len(df)),
    "n_unique_smiles": int(df.canonical_smiles.nunique()),
    "n_parsed": n,
    "n_unparseable": unparseable,
    "amidine_any": {
        "smarts": AMIDINE_ANY,
        "n": len(hit_any),
        "pct_corpus": round(100 * len(hit_any) / n, 2),
    },
    "families": fam_rows,
    "strict_vs_loose": {
        "c_amidine_no_analogue_n": len(c_only),
        "c_amidine_no_analogue_pct": round(100 * len(c_only) / n, 2),
        "any_heteroatom_analogue_n": len(hetero),
        "any_heteroatom_analogue_pct": round(100 * len(hetero) / n, 2),
        "unclassified_n": len(hit_any - hits["true_C_amidine"] - hetero),
    },
    "scaffolds": {
        "n_distinct": len(counts),
        "n_singletons": sum(1 for k in counts.values() if k == 1),
        "largest_pct": round(100 * ranked[0][1] / n, 2),
        "top_n_coverage": {str(N): round(100 * sum(k for _, k in ranked[:N]) / n, 2)
                           for N in TOP_N},
        "dedup_amidine_pct": round(
            100 * sum(1 for v in by_scaffold.values() if v[0] in hit_any)
            / len(by_scaffold), 2),
        "all_amidine_scaffolds": sum(
            1 for v in by_scaffold.values()
            if all(i in hit_any for i in v)),
        "no_amidine_scaffolds": sum(
            1 for v in by_scaffold.values()
            if not any(i in hit_any for i in v)),
        "top10": top10,
    },
    "cumulative_curve": cum,
    "top_n_marks": TOP_N,
}

with open(os.path.join(OUT, "amidine_audit.json"), "w") as fh:
    json.dump(payload, fh, indent=1)

print(f"corpus              {payload['n_rows']} rows, {n} parsed, "
      f"{unparseable} unparseable")
print(f"amidine_any         {payload['amidine_any']['n']} "
      f"({payload['amidine_any']['pct_corpus']}%)   <- Table 2 says 85.0")
for r in fam_rows:
    print(f"  {r['key']:16s}  {r['n']:5d}  {r['pct_corpus']:6.2f}% of corpus")
print(f"strict C-amidine    {payload['strict_vs_loose']['c_amidine_no_analogue_pct']}%")
print(f"scaffolds           {payload['scaffolds']['n_distinct']} distinct, "
      f"largest {payload['scaffolds']['largest_pct']}%, "
      f"top5 {payload['scaffolds']['top_n_coverage']['5']}%")
print(f"  wrote {os.path.join(OUT, 'amidine_audit.json')}")
