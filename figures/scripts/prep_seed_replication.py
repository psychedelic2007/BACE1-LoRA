#!/usr/bin/env python3
"""Fold the seed 43 / 44 generation replicates into the chemistry result.

Why this script exists
----------------------
Two separate problems with reading the chemistry story off the seed-42
``selected_500`` cohorts, which is what ``prep_data.py`` currently does:

1. **Stage.** ``selected_500`` is post-screen. The selection step pushes both
   arms through identical MW / logP / TPSA / HBD-HBA / flexibility windows, so
   a descriptor comparison on that set partly measures our own filter rather
   than the two models. The project's own design note in
   ``bace1_chemistry_analysis/cohort_chemistry_report.json`` says exactly this.
   The raw pre-screen output is where the model distribution is visible.

2. **Replication.** One seed is one draw. Three seeds per arm already exist on
   disk at no further GPU cost, so every rate here can be reported as
   replicating across independent samples rather than as a single observation.

So this works on the RAW generation output of all six runs, deduplicated
within run, and reports every metric per seed. A rate that does not hold in
the same direction in all three seeds is not treated as a finding.

Statistics
----------
Each metric is tested within each seed (Fisher exact for a proportion,
Mann-Whitney U for a distribution), never on the pooled 3-seed set: the three
runs share a model and a prompt, so pooling them would inflate n without
adding independent information. Benjamini-Hochberg runs across every test in
this file. The headline is the consistency of sign and magnitude across seeds,
with the per-seed p-values beside it.

Outputs (into figures/data/)
    cohort_chemistry_raw_perseed.csv   one row per molecule, arm + seed tagged
    seed_replication.json              per-run metrics, per-seed tests, verdicts
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import fisher_exact, mannwhitneyu

RDLogger.DisableLog("rdApp.*")

ROOT = BACE1_ROOT
OUT = f"{ROOT}/figures/data"
os.makedirs(OUT, exist_ok=True)

# the six generation runs: (arm, seed, path)
RUNS = [
    ("pretrained", "42", "bace1_milestone3/baseline_generated.csv"),
    ("pretrained", "43", "bace1_milestone3_seed43/baseline_generated.csv"),
    ("pretrained", "44", "bace1_milestone3_seed44/baseline_generated.csv"),
    ("lora", "42", "bace1_milestone4_generation_e10/adapted_generated.csv"),
    ("lora", "43", "bace1_milestone4_e10_seed43/adapted_generated.csv"),
    ("lora", "44", "bace1_milestone4_e10_seed44/adapted_generated.csv"),
]

SMARTS = {
    "amidine_any":    "[NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "cyclic_amidine": "[R][NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "guanidine":      "[NX3][CX3](=[NX2,NX3+])[NX3]",
}
PATTS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
assert all(p is not None for p in PATTS.values())

# metrics carried through to the figure, split by test type
RATE_METRICS = ["amidine_any", "cyclic_amidine", "guanidine", "has_unassigned"]
CONT_METRICS = ["n_stereocentres", "n_unassigned", "fsp3", "spiro",
                "arom_rings", "rings", "heavy_atoms", "tpsa", "logp"]


# --------------------------------------------------------------- descriptors
def describe_run(path, arm, seed):
    """Raw output -> one row per unique valid molecule."""
    df = pd.read_csv(f"{ROOT}/{path}", low_memory=False)
    attempts = len(df)
    parsed = df[df.status == "ok"].copy()
    uniq = parsed.drop_duplicates(subset="canonical_smiles")

    rows = []
    for smi in uniq.canonical_smiles:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        centres = Chem.FindMolChiralCenters(
            m, includeUnassigned=True, useLegacyImplementation=False)
        r = {
            "arm": arm, "seed": seed, "canonical_smiles": smi,
            "n_stereocentres": len(centres),
            "n_unassigned": sum(1 for _, t in centres if t == "?"),
            "has_unassigned": any(t == "?" for _, t in centres),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
            "spiro": rdMolDescriptors.CalcNumSpiroAtoms(m),
            "heavy_atoms": m.GetNumHeavyAtoms(),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
            "rings": rdMolDescriptors.CalcNumRings(m),
            "tpsa": Descriptors.TPSA(m),
            "logp": Descriptors.MolLogP(m),
        }
        for k, p in PATTS.items():
            r[k] = m.HasSubstructMatch(p)
        rows.append(r)

    out = pd.DataFrame(rows)
    meta = {"arm": arm, "seed": seed, "source": path, "attempts": attempts,
            "parsed": int(len(parsed)), "unique": int(len(uniq)),
            "described": int(len(out)),
            "validity_rate": round(len(parsed) / max(attempts, 1), 4),
            "uniqueness_rate_of_parsed": round(len(uniq) / max(len(parsed), 1), 4)}
    return out, meta


print("[1/3] describing six raw generation runs")
frames, metas = [], []
for arm, seed, path in RUNS:
    d, meta = describe_run(path, arm, seed)
    frames.append(d)
    metas.append(meta)
    print(f"  {arm:<11} seed {seed}:  {meta['parsed']:>5} parsed  "
          f"{meta['unique']:>5} unique  "
          f"validity {meta['validity_rate']:.3f}")

mol = pd.concat(frames, ignore_index=True)
mol.to_csv(f"{OUT}/cohort_chemistry_raw_perseed.csv", index=False)


# ------------------------------------------------------------- per-run values
print("[2/3] per-run metrics")
per_run = []
for meta in metas:
    sub = mol[(mol.arm == meta["arm"]) & (mol.seed == meta["seed"])]
    rec = dict(meta)
    rec["n"] = int(len(sub))
    for m in RATE_METRICS:
        rec[f"pct_{m}"] = round(100.0 * float(sub[m].mean()), 2)
    for m in CONT_METRICS:
        rec[f"mean_{m}"] = round(float(sub[m].mean()), 4)
        rec[f"median_{m}"] = round(float(sub[m].median()), 4)
    per_run.append(rec)


# ------------------------------------------------------------ per-seed tests
print("[3/3] per-seed tests + BH")
tests = []
for seed in ("42", "43", "44"):
    p = mol[(mol.arm == "pretrained") & (mol.seed == seed)]
    l = mol[(mol.arm == "lora") & (mol.seed == seed)]

    for m in RATE_METRICS:
        a, b = int(p[m].sum()), int((~p[m]).sum())
        c, d = int(l[m].sum()), int((~l[m]).sum())
        orr, pv = fisher_exact([[a, b], [c, d]])
        tests.append({
            "metric": m, "seed": seed, "test": "Fisher exact (two-sided)",
            "n_pretrained": int(len(p)), "n_lora": int(len(l)),
            "pct_pretrained": round(100.0 * a / max(len(p), 1), 2),
            "pct_lora": round(100.0 * c / max(len(l), 1), 2),
            "odds_ratio": None if not np.isfinite(orr) else round(float(orr), 3),
            "direction": "lora higher" if c / max(len(l), 1) > a / max(len(p), 1)
                         else "pretrained higher",
            "p_value": float(pv),
        })

    for m in CONT_METRICS:
        u, pv = mannwhitneyu(p[m], l[m], alternative="two-sided")
        # Cliff's delta from U, so effect size is reported not just the p-value
        n1, n2 = len(p), len(l)
        delta = 2.0 * float(u) / (n1 * n2) - 1.0
        tests.append({
            "metric": m, "seed": seed, "test": "Mann-Whitney U (two-sided)",
            "n_pretrained": int(n1), "n_lora": int(n2),
            "mean_pretrained": round(float(p[m].mean()), 4),
            "mean_lora": round(float(l[m].mean()), 4),
            "cliffs_delta_pretrained_minus_lora": round(delta, 3),
            "direction": "lora higher" if l[m].mean() > p[m].mean()
                         else "pretrained higher",
            "p_value": float(pv),
        })

# Benjamini-Hochberg across every test in this file
pv = np.array([t["p_value"] for t in tests])
order = np.argsort(pv)
n = len(pv)
q = np.empty(n)
prev = 1.0
for rank, idx in enumerate(order[::-1]):
    k = n - rank
    prev = min(prev, pv[idx] * n / k)
    q[idx] = prev
for t, qq in zip(tests, q):
    t["bh_q_value"] = float(qq)
    t["significant_bh_0.05"] = bool(qq < 0.05)


# ------------------------------------------------------------------- verdicts
tdf = pd.DataFrame(tests)
verdicts = {}
for m in RATE_METRICS + CONT_METRICS:
    sub = tdf[tdf.metric == m]
    dirs = set(sub.direction)
    n_sig = int(sub["significant_bh_0.05"].sum())
    if m in RATE_METRICS:
        vals = [(r.seed, r.pct_pretrained, r.pct_lora) for r in sub.itertuples()]
        spread_pre = round(max(v[1] for v in vals) - min(v[1] for v in vals), 2)
        spread_lora = round(max(v[2] for v in vals) - min(v[2] for v in vals), 2)
        eff = None
    else:
        vals = [(r.seed, r.mean_pretrained, r.mean_lora) for r in sub.itertuples()]
        spread_pre = round(max(v[1] for v in vals) - min(v[1] for v in vals), 4)
        spread_lora = round(max(v[2] for v in vals) - min(v[2] for v in vals), 4)
        eff = [round(float(x), 3)
               for x in sub.cliffs_delta_pretrained_minus_lora]
    verdicts[m] = {
        "direction_consistent_across_seeds": len(dirs) == 1,
        "direction": sorted(dirs)[0] if len(dirs) == 1 else "INCONSISTENT",
        "seeds_significant_after_bh": f"{n_sig}/3",
        "per_seed": [{"seed": s, "pretrained": a, "lora": b} for s, a, b in vals],
        "between_seed_spread_pretrained": spread_pre,
        "between_seed_spread_lora": spread_lora,
        "cliffs_delta_per_seed": eff,
        "replicates": bool(len(dirs) == 1 and n_sig == 3),
    }

report = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "design": {
        "stage": "RAW pre-screen generation output, deduplicated within run",
        "why_raw": "selected_500 is post-screen; the selection windows are "
                   "defined on MW / logP / TPSA / HBD-HBA / flexibility, so a "
                   "descriptor comparison there partly measures the filter "
                   "rather than the models.",
        "unit": "one unique valid molecule; n is per run, not pooled",
        "seeds": "42, 43, 44 per arm, independent sampling runs of the same "
                 "model and prompt",
        "why_not_pooled": "The three runs share a model and a prompt. Pooling "
                          "them would raise n without adding independent "
                          "information, so each seed is tested separately and "
                          "the finding is the consistency across them.",
        "multiplicity": "Benjamini-Hochberg across all "
                        f"{len(tests)} tests in this file",
        "replicates_definition": "same direction in all three seeds AND "
                                 "BH-significant in all three",
    },
    "per_run": per_run,
    "verdicts": verdicts,
    "tests": tests,
}
json.dump(report, open(f"{OUT}/seed_replication.json", "w"), indent=2)

print(f"\nwrote {OUT}/cohort_chemistry_raw_perseed.csv  ({len(mol)} molecules)")
print(f"wrote {OUT}/seed_replication.json  ({len(tests)} tests)")
print("\nreplication verdicts:")
for m, v in verdicts.items():
    mark = "REPLICATES" if v["replicates"] else (
        "inconsistent" if not v["direction_consistent_across_seeds"] else "partial")
    print(f"  {m:<18} {mark:<13} {v['direction']:<18} "
          f"BH sig {v['seeds_significant_after_bh']}")
