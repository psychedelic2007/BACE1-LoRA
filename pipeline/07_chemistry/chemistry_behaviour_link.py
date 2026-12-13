#!/usr/bin/env python3
"""Does the chemistry LoRA changed predict the dynamics we observed?

The project's thesis is that adapting DrugGPT against experimentally tested
ChEMBL BACE1 molecules makes its output biophysically relevant, not merely
novel. The manuscript establishes the two halves separately - sec 3.2 shows the
chemistry shifted toward the corpus, Tier 1 shows the adapted ligands are rigid
and engage the dyad - but never connects them. This script tests the link on
the eight simulated ligands.

Descriptor definitions are IMPORTED from analyze_cohort_chemistry.py rather
than reimplemented, so they are identical by construction to the sec 3.2 values
a reader will compare against.

n = 8 ligands, so this is deliberately NOT a significance exercise: with eight
points a single ligand can manufacture or destroy any correlation. The reported
quantities are Spearman rho (rank-based, so robust to the scale of any one
descriptor), an exact permutation p over all 8! label assignments, and a
leave-one-out range showing how far rho moves when any single ligand is
dropped. A correlation whose LOO range crosses zero is not evidence of
anything, however large the point estimate.

Outputs chemistry_behaviour_link.csv and .json next to this script.

Usage: chemistry_behaviour_link.py
"""
from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from analyze_cohort_chemistry import profile  # noqa: E402  (same definitions as 3.2)

MD = ROOT / "bace1_md"
MANIFEST = MD / "md_manifest.json"
TIER1 = MD / "analysis_tier1_100ns"
REPS = (1, 2, 3)

# Arm labels in the manifest use "pretrained"; the manuscript says "unadapted".
ARM = {"lora": "adapted", "pretrained": "unadapted", "reference": "reference"}

# Descriptors LoRA moved reproducibly in all three seeds (sec 3.2), plus
# rotatable bonds as the direct a-priori correlate of conformational rigidity.
DESCRIPTORS = [
    ("rotatable_bonds", "rotatable bonds"),
    ("rings", "ring count"),
    ("aromatic_rings", "aromatic rings"),
    ("spiro_atoms", "spiro atoms"),
    ("fraction_csp3", "fraction sp3 C"),
    ("n_stereocenters", "specified stereocentres"),
    ("n_tetrahedral_sites", "tetrahedral sites"),
    ("heavy_atoms", "heavy atoms"),
    ("tpsa", "TPSA"),
    ("clogp", "cLogP"),
]

BEHAVIOURS = [
    ("internal_rmsd", "internal RMSD (A)", "lower = more rigid"),
    ("dyad_occupancy", "dyad occupancy (%)", "higher = better held"),
    ("dyad_hbond", "dyad H-bond occupancy", "higher = engages dyad"),
]


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (no scipy in this env)."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(1, len(a) + 1)
    # average tied ranks
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, rho_obs: float) -> float:
    """Exact two-sided permutation p over all 8! = 40320 label assignments."""
    if not np.isfinite(rho_obs):
        return float("nan")
    rx = rankdata(x)
    ry = np.asarray(rankdata(y))
    hit = tot = 0
    for pz in permutations(range(len(ry))):
        rr = np.corrcoef(rx, ry[list(pz)])[0, 1]
        tot += 1
        if abs(rr) >= abs(rho_obs) - 1e-12:
            hit += 1
    return hit / tot


def loo_range(x, y) -> tuple[float, float]:
    vals = []
    for i in range(len(x)):
        k = [j for j in range(len(x)) if j != i]
        vals.append(spearman([x[j] for j in k], [y[j] for j in k]))
    vals = [v for v in vals if np.isfinite(v)]
    return (min(vals), max(vals)) if vals else (float("nan"),) * 2


def tier1(system: str, key: str) -> float:
    vals = []
    for r in REPS:
        d = json.loads((TIER1 / "per_replicate" / f"{system}_run{r}.json").read_text())
        if key == "internal_rmsd":
            vals.append(d["ligand_internal_rmsd"]["internal_rmsd_A_mean"])
        elif key == "dyad_occupancy":
            vals.append(d["dyad_survival"]["occupancy_primary_pct"])
        elif key == "dyad_hbond":
            vals.append(d["hbonds"]["dyad_occupancy"])
        else:
            raise KeyError(key)
    return float(np.mean(vals))


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    ligands = []
    for m in manifest:
        prof = profile(m["smiles"], cap=16)
        if prof is None:
            raise SystemExit(f"RDKit could not parse {m['name']}")
        row = {"name": m["name"], "arm": ARM[m["arm"]], "smiles": m["smiles"]}
        row.update({k: prof[k] for k, _ in DESCRIPTORS})
        row.update({k: tier1(m["name"], k) for k, _, _ in BEHAVIOURS})
        ligands.append(row)

    order = {"adapted": 0, "unadapted": 1, "reference": 2}
    ligands.sort(key=lambda r: (order[r["arm"]], r["name"]))

    # ---- per-ligand table
    hdr = f"{'LIGAND':<14}{'ARM':<11}" + "".join(
        f"{lbl[:9]:>10}" for _, lbl in DESCRIPTORS)
    print(hdr)
    for r in ligands:
        print(f"{r['name']:<14}{r['arm']:<11}" + "".join(
            f"{r[k]:>10.2f}" if isinstance(r[k], float) else f"{r[k]:>10}"
            for k, _ in DESCRIPTORS))
    print()
    print(f"{'LIGAND':<14}{'ARM':<11}" + "".join(f"{l[:16]:>20}" for _, l, _ in BEHAVIOURS))
    for r in ligands:
        print(f"{r['name']:<14}{r['arm']:<11}" + "".join(
            f"{r[k]:>20.3f}" for k, _, _ in BEHAVIOURS))

    # ---- correlations
    results = []
    for bkey, blab, bnote in BEHAVIOURS:
        y = [r[bkey] for r in ligands]
        print(f"\n===== {blab}   ({bnote})   n = {len(y)} ligands")
        print(f"{'DESCRIPTOR':<26}{'rho':>8}{'perm p':>9}"
              f"{'LOO range':>18}{'robust':>9}")
        rows = []
        for dkey, dlab in DESCRIPTORS:
            x = [r[dkey] for r in ligands]
            rho = spearman(x, y)
            lo, hi = loo_range(x, y)
            robust = bool(np.isfinite(lo) and (lo > 0) == (hi > 0)
                          and abs(rho) >= 0.6)
            p = perm_p(x, y, rho)
            rows.append(dict(descriptor=dkey, label=dlab, rho=rho, perm_p=p,
                             loo_min=lo, loo_max=hi, sign_stable=robust))
            print(f"{dlab:<26}{rho:>8.3f}{p:>9.4f}"
                  f"{f'{lo:+.2f} .. {hi:+.2f}':>18}{'yes' if robust else 'no':>9}")
        rows.sort(key=lambda d: -abs(d["rho"]))
        results.append(dict(behaviour=bkey, label=blab, correlations=rows))

    out_csv = ROOT / "chemistry_behaviour_link.csv"
    cols = (["name", "arm"] + [k for k, _ in DESCRIPTORS]
            + [k for k, _, _ in BEHAVIOURS] + ["smiles"])
    out_csv.write_text("\n".join(
        [",".join(cols)] + [",".join(f'"{r[c]}"' if c == "smiles" else str(r[c])
                                     for c in cols) for r in ligands]) + "\n")
    (ROOT / "chemistry_behaviour_link.json").write_text(json.dumps(
        dict(n_ligands=len(ligands), ligands=ligands, results=results), indent=2))
    print(f"\nwrote {out_csv.name} and chemistry_behaviour_link.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
