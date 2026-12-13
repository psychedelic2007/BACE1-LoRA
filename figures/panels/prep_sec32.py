#!/usr/bin/env python3
"""Freeze the data the Section 3.2 panels need (fig2c, figS7, figS8).

Section 3.2 makes three claims that no panel in the current set carries:

  "Redocking the co-crystal ligand 8AP reproduced the crystallographic pose
   to 1.149 A, with all 20 returned poses below 2.0 A"          -> figS7
  the size-matched linear model, arm coefficient -0.043 +- 0.058,
   heavy-atom term -0.055 +- 0.010                              -> fig2c
  "the fraction of stereoisomers engaging both catalytic aspartates
   (1.00 versus 1.00, P = 0.837)"                               -> figS8

The old PNGs in bace1_docking/comparison/figures cover some of this, but they
are a separate figure set in a different palette and nomenclature ("LoRA
fine-tuned", on-panel titles) and cannot be mixed with Figures 1-5. These
panels rebuild what Section 3.2 needs inside the panelstyle system.

Sources, none of them written here:
  bace1_receptor/redock_validation/redock_validation_report.json   the gate
  bace1_docking/all_parents.csv                 parent-level docking endpoints
  bace1_docking/all_candidates.csv              per-stereoisomer endpoints
  figures/data/docking_report.json              the fitted size-matched models

Writes to ./data:
  redock_poses.csv      the 20 returned 8AP poses
  dock_parents.csv      parent-level endpoints, both arms + comparators
  dyad_cutoff.csv       dyad engagement swept over 3.0-6.0 A
  sec32_effects.csv     difference + 95% CI for the Table 4 null endpoints
  sec32_stats.json      model terms and the numbers quoted in Section 3.2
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = (ROOT.__class__(_os.environ["BACE1_ROOT"])
        if _os.environ.get("BACE1_ROOT") else ROOT)
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

_fail: list[str] = []


def check(label: str, got: float, want: float, tol: float) -> None:
    if not np.isfinite(got) or abs(got - want) > tol:
        _fail.append(f"{label}: got {got!r}, manuscript says {want!r}")


# ------------------------------------------------- 1. the 8AP redocking gate
print("[1/4] 8AP redocking validation")
rv = json.load(open(WORK / "bace1_receptor" / "redock_validation" /
                    "redock_validation_report.json"))
poses = pd.DataFrame(rv["poses"])
assert len(poses) == 20, len(poses)
poses.to_csv(OUT / "redock_poses.csv", index=False)

gate = rv["gate"]
check("8AP top-pose RMSD", gate["top_pose_rmsd_A"], 1.149, 0.0006)
check("8AP worst-pose RMSD", poses.rmsd_to_crystal_A.max(), 1.843, 0.0006)
check("8AP best-pose RMSD", gate["best_rmsd_over_all_poses_A"], 0.797, 0.0006)
assert bool(gate["PASSED"]) is True
assert (poses.rmsd_to_crystal_A < 2.0).all(), "a returned pose is above 2.0 A"
assert int(gate["rank_of_best_rmsd_pose"]) == 17


# ------------------------------------------- 2. parent-level docking endpoints
print("[2/4] parent-level endpoints and the size-matched model")
par = pd.read_csv(WORK / "bace1_docking" / "all_parents.csv", low_memory=False)
par = par[par.arm.isin(["pretrained", "lora", "reference"])].copy()
assert (par.arm == "pretrained").sum() == 200
assert (par.arm == "lora").sum() == 200
par.to_csv(OUT / "dock_parents.csv", index=False)

for arm, want in (("pretrained", -8.195), ("lora", -8.174)):
    check(f"T4 parent-median Vina {arm}",
          par.loc[par.arm == arm, "vina_median"].median(), want, 0.0006)
for arm, want in (("pretrained", 0.274), ("lora", 0.277)):
    check(f"T4 ligand efficiency {arm}",
          par.loc[par.arm == arm, "le_median"].median(), want, 0.0006)
for arm, want in (("pretrained", 30.0), ("lora", 30.0)):
    check(f"T4 heavy atoms {arm}",
          par.loc[par.arm == arm, "heavy_atoms"].median(), want, 0.0006)
for arm, want in (("pretrained", 1.00), ("lora", 1.00)):
    check(f"T4 dyad fraction (median) {arm}",
          par.loc[par.arm == arm, "dyad_both_frac"].median(), want, 0.0006)

rep = json.load(open(ROOT / "figures" / "data" / "docking_report.json"))
mod = rep["size_matched_models"]["vina_median"]
t = mod["terms"]
check("S3.2 arm coefficient", t["arm_lora"]["estimate"], -0.043, 0.0006)
check("S3.2 arm std error", t["arm_lora"]["std_error"], 0.058, 0.0006)
check("S3.2 arm t", t["arm_lora"]["t"], -0.75, 0.006)
check("S3.2 heavy-atom term", t["heavy_atoms_centred"]["estimate"], -0.055, 0.0006)
check("S3.2 heavy-atom std error", t["heavy_atoms_centred"]["std_error"], 0.010, 0.0006)
check("S3.2 mean heavy atoms", mod["_mean_heavy_atoms"], 30.0, 0.0006)


# ------------------------------------- 3. dyad engagement, swept over cutoffs
print("[3/4] dyad engagement across contact cutoffs")
cand = pd.read_csv(WORK / "bace1_docking" / "all_candidates.csv", low_memory=False)
cand = cand[cand.docked & cand.arm.isin(["pretrained", "lora"])].copy()
CUTOFFS = np.round(np.arange(3.0, 6.01, 0.25), 2)
rows = []
for c in CUTOFFS:
    both = (cand.Asp32_min_dist_A <= c) & (cand.Asp228_min_dist_A <= c)
    for arm, d in both.groupby(cand.arm):
        rows.append(dict(cutoff_A=float(c), arm=arm, frac_both=float(d.mean()),
                         n=int(len(d))))
sweep = pd.DataFrame(rows)
sweep.to_csv(OUT / "dyad_cutoff.csv", index=False)

# The published 4.0 A candidate-level fractions, as a check on the sweep.
at4 = sweep[sweep.cutoff_A == 4.0].set_index("arm").frac_both
check("dyad frac @4A pretrained", at4["pretrained"],
      rep["dyad_engagement"]["pretrained"]["candidate_level_fraction_both"], 0.0006)
check("dyad frac @4A lora", at4["lora"],
      rep["dyad_engagement"]["lora"]["candidate_level_fraction_both"], 0.0006)

# -------------------------- 4. effect sizes for the Table 4 null endpoints
print("[4/4] effect sizes for the endpoints Section 3.2 calls indistinguishable")

# Section 3.2 states three of these as bare "A versus B, P = x" pairs, which no
# panel renders. An estimation plot needs the difference and its interval, both
# of which the frozen report already carries, so nothing is re-derived here.
WANT = {                        # metric -> (median pretrained, median lora, P)
    "le_median":      (0.274, 0.277, 0.219),
    "heavy_atoms":    (30.0, 30.0, 0.235),
    "dyad_both_frac": (1.00, 1.00, 0.837),
    "vina_median":    (-8.195, -8.174, 0.868),
}
AXLABEL = {
    "le_median": "Ligand efficiency",
    "heavy_atoms": "Heavy atoms",
    "dyad_both_frac": "Isomers engaging\nboth aspartates",
    "vina_median": "Vina score (kcal mol$^{-1}$)",
}
_rows = []
for tt in rep["tests"]:
    m = tt["metric"]
    if m not in WANT:
        continue
    w_pre, w_lora, w_p = WANT[m]
    check(f"S3.2 {m} median pretrained", tt["median_pretrained"], w_pre, 0.0006)
    check(f"S3.2 {m} median lora", tt["median_lora"], w_lora, 0.0006)
    check(f"S3.2 {m} Mann-Whitney P", tt["mann_whitney_p"], w_p, 0.0006)
    lo, hi = tt["median_difference_ci95"]
    _rows.append(dict(
        metric=m, label=AXLABEL[m],
        median_pretrained=tt["median_pretrained"],
        median_lora=tt["median_lora"],
        diff=tt["median_difference_lora_minus_pretrained"],
        ci_lo=lo, ci_hi=hi,
        cliffs_delta=tt["cliffs_delta"], smd=tt["smd"],
        mw_p=tt["mann_whitney_p"], ks_p=tt["ks_p"],
        n_pretrained=tt["n_pretrained"], n_lora=tt["n_lora"]))

eff = pd.DataFrame(_rows).set_index("metric").loc[list(WANT)].reset_index()
eff.to_csv(OUT / "sec32_effects.csv", index=False)
for _, r in eff.iterrows():
    print(f"      {r.metric:16s} {r['diff']:+8.4f}  95% CI "
          f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
          f"  delta = {r.cliffs_delta:+.4f}  P = {r.mw_p:.4f}")


stats = {
    "redock": {k: gate[k] for k in
               ("top_pose_rmsd_A", "best_rmsd_over_all_poses_A",
                "rank_of_best_rmsd_pose", "PASSED")},
    "redock_worst_rmsd_A": float(poses.rmsd_to_crystal_A.max()),
    "model": {k: t[k] for k in t},
    "model_r2": mod["_r_squared"], "model_n": mod["_n"],
    "mean_heavy_atoms": mod["_mean_heavy_atoms"],
    "dyad": {},
}
for arm in ("pretrained", "lora"):
    d = par.loc[par.arm == arm, "dyad_both_frac"]
    stats["dyad"][arm] = {"median": float(d.median()), "mean": float(d.mean()),
                          "pct_all_isomers": float((d == 1).mean()),
                          "pct_no_isomer": float((d == 0).mean())}
json.dump(stats, open(OUT / "sec32_stats.json", "w"), indent=2)

print(f"      8AP: top pose {gate['top_pose_rmsd_A']} A, worst of 20 "
      f"{poses.rmsd_to_crystal_A.max()} A, best {gate['best_rmsd_over_all_poses_A']} A "
      f"at rank {gate['rank_of_best_rmsd_pose']}")
print(f"      model: arm {t['arm_lora']['estimate']:+.4f} "
      f"(p = {t['arm_lora']['p']:.3f}), "
      f"heavy {t['heavy_atoms_centred']['estimate']:+.4f} "
      f"(p = {t['heavy_atoms_centred']['p']:.2e}), "
      f"interaction {t['heavy_x_arm_interaction']['estimate']:+.4f} "
      f"(p = {t['heavy_x_arm_interaction']['p']:.3f})")
for arm in ("pretrained", "lora"):
    s = stats["dyad"][arm]
    print(f"      dyad {arm:10s} median {s['median']:.2f}  mean {s['mean']:.3f}"
          f"  all-isomers {100*s['pct_all_isomers']:.1f}%"
          f"  no-isomer {100*s['pct_no_isomer']:.1f}%")

if _fail:
    print("\nFAILED self-check against the manuscript:")
    for f in _fail:
        print("  " + f)
    raise SystemExit(1)
print(f"\nwrote {OUT}  (all self-checks against Table 4 and Section 3.2 passed)")
