#!/usr/bin/env python3
"""Where the warhead difference actually comes from: survival, not generation.

The seed-replication analysis (prep_seed_replication.py) shows that on RAW
generation output the cyclic-amidine rate is about 30% in BOTH arms and the
direction flips between seeds, while in the screened and docked cohorts it is
15.7% pretrained vs 26.4% LoRA. Both cannot be a statement about what the
models generate. One of them is a statement about the screen.

This script resolves it by following the same molecules through the pipeline:

    raw unique valid  ->  passed the 2D drug-likeness screen  ->  selected

and asking, within each arm and each seed, whether carrying a cyclic amidine
makes a molecule more or less likely to survive. If LoRA's amidines survive and
the pretrained model's do not, the enrichment in the docked cohort is a
survival effect, and the honest claim is not "LoRA makes more amidines" but
"LoRA makes amidines on molecules that pass a drug-likeness screen".

The 2D screen is the same one used for the real cohorts
(select_bace1_novel_500.py, default windows), re-run here on seeds 43 and 44
so the effect can be reported as replicating rather than as one draw.

Outputs (into figures/data/)
    screen_survival.json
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
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")

ROOT = BACE1_ROOT
OUT = f"{ROOT}/figures/data"

# seed 42 screens live in the original location; 43/44 were re-run alongside
AUDITS = {
    ("pretrained", "42"): "bace1_docking_selection/pretrained/screening_audit_all.csv",
    ("pretrained", "43"): "bace1_selection_seeds/pretrained_seed43/screening_audit_all.csv",
    ("pretrained", "44"): "bace1_selection_seeds/pretrained_seed44/screening_audit_all.csv",
    ("lora", "42"): "bace1_docking_selection/lora/screening_audit_all.csv",
    ("lora", "43"): "bace1_selection_seeds/lora_seed43/screening_audit_all.csv",
    ("lora", "44"): "bace1_selection_seeds/lora_seed44/screening_audit_all.csv",
}

MOTIFS = {
    "amidine_any":    "[NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "cyclic_amidine": "[R][NX3;!$(N=*)][CX3]=[NX2,NX3+]",
    "guanidine":      "[NX3][CX3](=[NX2,NX3+])[NX3]",
}
PATTS = {k: Chem.MolFromSmarts(v) for k, v in MOTIFS.items()}
assert all(p is not None for p in PATTS.values())


def load(arm, seed):
    """One row per unique valid raw molecule, with motif flags and survival."""
    df = pd.read_csv(f"{ROOT}/{AUDITS[(arm, seed)]}", low_memory=False)
    df = df[df.canonical_smiles.notna()].copy()
    df = df.drop_duplicates(subset="canonical_smiles")

    # a molecule survives the 2D screen iff nothing was held against it
    df["passed"] = df.rejection_reasons.isna() | (
        df.rejection_reasons.astype(str).str.strip() == "")

    flags = {k: [] for k in PATTS}
    keep = []
    for smi in df.canonical_smiles:
        m = Chem.MolFromSmiles(str(smi))
        keep.append(m is not None)
        for k, p in PATTS.items():
            flags[k].append(bool(m is not None and m.HasSubstructMatch(p)))
    for k, v in flags.items():
        df[k] = v
    df = df[pd.Series(keep, index=df.index)]
    df["arm"], df["seed"] = arm, seed
    return df


print("[1/2] loading six screening audits")
parts = []
for (arm, seed) in AUDITS:
    d = load(arm, seed)
    parts.append(d)
    print(f"  {arm:<11} seed {seed}:  {len(d):>5} unique valid  "
          f"{int(d.passed.sum()):>4} passed 2D screen "
          f"({100 * d.passed.mean():.1f}%)")
mol = pd.concat(parts, ignore_index=True)


print("[2/2] survival of each motif, by arm and seed")
rows, pass_rates = [], []
for seed in ("42", "43", "44"):
    for arm in ("pretrained", "lora"):
        sub = mol[(mol.arm == arm) & (mol.seed == seed)]
        pass_rates.append({"arm": arm, "seed": seed, "n_raw": int(len(sub)),
                           "n_passed": int(sub.passed.sum()),
                           "pass_rate_pct": round(100 * float(sub.passed.mean()), 2)})
        for m in MOTIFS:
            has, hasnt = sub[sub[m]], sub[~sub[m]]
            a, b = int(has.passed.sum()), int((~has.passed).sum())
            c, d = int(hasnt.passed.sum()), int((~hasnt.passed).sum())
            orr, pv = fisher_exact([[a, b], [c, d]])
            rows.append({
                "motif": m, "arm": arm, "seed": seed,
                "raw_rate_pct": round(100 * float(sub[m].mean()), 2),
                "passed_rate_pct": round(100 * float(has.passed.mean()), 2)
                                   if len(has) else None,
                "survival_with_motif_pct": round(100 * float(has.passed.mean()), 2)
                                           if len(has) else None,
                "survival_without_motif_pct": round(100 * float(hasnt.passed.mean()), 2)
                                              if len(hasnt) else None,
                "motif_rate_after_screen_pct": round(
                    100 * float(sub[sub.passed][m].mean()), 2)
                    if int(sub.passed.sum()) else None,
                "odds_ratio_survival": None if not np.isfinite(orr) else round(float(orr), 3),
                "p_value": float(pv),
            })

sdf = pd.DataFrame(rows)

# BH across every survival test here
pv = sdf.p_value.values
order = np.argsort(pv)
n = len(pv)
q = np.empty(n)
prev = 1.0
for rank, idx in enumerate(order[::-1]):
    k = n - rank
    prev = min(prev, pv[idx] * n / k)
    q[idx] = prev
sdf["bh_q_value"] = q
sdf["significant_bh_0.05"] = sdf.bh_q_value < 0.05

# ----------------------------------------------------------------- verdicts
verdicts = {}
for m in MOTIFS:
    v = {}
    for seed in ("42", "43", "44"):
        p = sdf[(sdf.motif == m) & (sdf.seed == seed) & (sdf.arm == "pretrained")].iloc[0]
        l = sdf[(sdf.motif == m) & (sdf.seed == seed) & (sdf.arm == "lora")].iloc[0]
        v[seed] = {
            "raw_rate_pretrained": p.raw_rate_pct,
            "raw_rate_lora": l.raw_rate_pct,
            "after_screen_pretrained": p.motif_rate_after_screen_pct,
            "after_screen_lora": l.motif_rate_after_screen_pct,
            "survival_pretrained": p.survival_with_motif_pct,
            "survival_lora": l.survival_with_motif_pct,
            "survival_ratio_lora_over_pretrained": round(
                l.survival_with_motif_pct / p.survival_with_motif_pct, 3)
                if p.survival_with_motif_pct else None,
        }
    ratios = [v[s]["survival_ratio_lora_over_pretrained"] for s in v]
    raw_gap = [round(v[s]["raw_rate_lora"] - v[s]["raw_rate_pretrained"], 2) for s in v]
    scr_gap = [round(v[s]["after_screen_lora"] - v[s]["after_screen_pretrained"], 2)
               for s in v]
    verdicts[m] = {
        "per_seed": v,
        "raw_gap_lora_minus_pretrained": raw_gap,
        "post_screen_gap_lora_minus_pretrained": scr_gap,
        "raw_gap_direction_consistent": len(set(np.sign(raw_gap))) == 1,
        "post_screen_gap_direction_consistent": len(set(np.sign(scr_gap))) == 1,
        "survival_ratio_per_seed": ratios,
        "interpretation": (
            "post-screen gap is consistent and larger than the raw gap: the "
            "difference is created by the screen, not by generation"
            if len(set(np.sign(scr_gap))) == 1
            and abs(float(np.mean(scr_gap))) > abs(float(np.mean(raw_gap)))
            else "raw and post-screen gaps agree: the difference is in what the "
                 "models generate"),
    }

report = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "question": "Is the warhead enrichment in the docked cohort a property of "
                "what LoRA generates, or of which of its molecules survive the "
                "drug-likeness screen?",
    "design": {
        "stages": "raw unique valid -> passed 2D screen -> selected",
        "screen": "select_bace1_novel_500.py, default windows (MW 250-600, "
                  "logP -1 to 5, TPSA <= 160, HBD <= 5, HBA <= 11, rot <= 12, "
                  "rings <= 7, heavy atoms <= 55, BRENK and PAINS excluded, "
                  "novelty against frozen milestone-2 reference)",
        "seeds": "42 from the original run; 43 and 44 screened here with the "
                 "identical script and windows",
        "unit": "one unique valid raw molecule per run; arms and seeds never pooled",
        "multiplicity": f"Benjamini-Hochberg across all {len(sdf)} survival tests",
    },
    "screen_pass_rates": pass_rates,
    "verdicts": verdicts,
    "tests": sdf.to_dict(orient="records"),
}
os.makedirs(OUT, exist_ok=True)
json.dump(report, open(f"{OUT}/screen_survival.json", "w"), indent=2)
print(f"\nwrote {OUT}/screen_survival.json")

print("\nscreen pass rate (unique valid raw -> passed 2D screen):")
for r in pass_rates:
    print(f"  {r['arm']:<11} seed {r['seed']}:  {r['pass_rate_pct']:>5.1f}%  "
          f"({r['n_passed']}/{r['n_raw']})")

for m, v in verdicts.items():
    print(f"\n== {m}")
    print(f"   raw gap (lora - pretrained), by seed:         {v['raw_gap_lora_minus_pretrained']}")
    print(f"   post-screen gap (lora - pretrained), by seed: {v['post_screen_gap_lora_minus_pretrained']}")
    print(f"   survival ratio lora/pretrained, by seed:      {v['survival_ratio_per_seed']}")
    print(f"   -> {v['interpretation']}")
