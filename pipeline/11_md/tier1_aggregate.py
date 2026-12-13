#!/usr/bin/env python
"""
Aggregate the Tier 1 ligand-dynamics records into manuscript-ready tables.

The unit of replication is the LIGAND (n = 3 per arm), following the convention
already used for dyad occupancy. Per-ligand values are medians over the three
replicates; arm-level values are reported as median (range) over ligands. The
exact two-sided Mann-Whitney floor for a 3 vs 3 comparison is p = 0.100, so no
arm comparison here can reach conventional significance and all are reported
descriptively alongside Cliff's delta.

Outputs (analysis_tier1/):
  tier1_per_replicate.csv   24 rows, one per replicate
  tier1_per_ligand.csv       8 rows, medians over replicates
  tier1_arm_summary.csv      arm-level median (range) per metric
  contact_fingerprint.csv    residues x ligands, median contact persistence
  hbond_inventory.csv        every ligand-protein H-bond pair observed
  tier1_summary.json         everything above plus the rigid-body decomposition
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MD_ROOT = Path(__file__).resolve().parent
OUTDIR = MD_ROOT / os.environ.get("TIER1_OUTDIR", "analysis_tier1")
SYSTEMS = MD_ROOT / "systems"

ARM_ORDER = ["adapted", "unadapted", "reference"]
CONTACT_REPORT_MIN = 0.20   # tabulate residues reaching this in at least one ligand


def read_xvg(path: Path) -> np.ndarray:
    rows = []
    with path.open() as fh:
        for ln in fh:
            if not ln.startswith(("#", "@")):
                p = ln.split()
                if p:
                    rows.append([float(v) for v in p])
    return np.asarray(rows, dtype=float)


def total_ligand_rmsd(system: str, rep: int, equil_ns: float) -> dict:
    """Existing ligand RMSD: fit on protein Backbone, measured on the ligand.

    Contains rigid-body displacement of the ligand within the site PLUS internal
    conformational change, both relative to the docked pose.
    """
    d = read_xvg(SYSTEMS / system / f"run{rep}" / "analysis" / "rmsd_ligand.xvg")
    t, v = d[:, 0], d[:, 1] * 10.0  # nm -> A
    v = v[t >= equil_ns]
    return {"total_rmsd_A_mean": float(v.mean()), "total_rmsd_A_max": float(v.max())}


# ------------------------------------------------------------------ statistics

def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def exact_mwu_p(a, b) -> float:
    """Exact two-sided Mann-Whitney p by full enumeration (tiny n)."""
    a, b = list(a), list(b)
    n, m = len(a), len(b)
    pooled = a + b
    idx = range(n + m)

    def u_stat(group_a_idx):
        ga = [pooled[i] for i in group_a_idx]
        gb = [pooled[i] for i in idx if i not in set(group_a_idx)]
        return sum((x > y) + 0.5 * (x == y) for x in ga for y in gb)

    obs = u_stat(tuple(range(n)))
    centre = n * m / 2.0
    stats = [u_stat(c) for c in combinations(idx, n)]
    extreme = sum(1 for s in stats if abs(s - centre) >= abs(obs - centre) - 1e-9)
    return extreme / len(stats)


# ------------------------------------------------------------------------ main

def main() -> int:
    records = json.loads((OUTDIR / "tier1_all_replicates.json").read_text())

    # ---------------------------------------------------------- per replicate
    rep_rows, hb_rows, contact_long = [], [], []
    for r in records:
        sysname, arm, rep = r["system"], r["arm"], r["replicate"]
        equil = r["equil_ns"]
        hb, sasa, internal, surv = (
            r["hbonds"], r["buried_sasa"], r["ligand_internal_rmsd"], r["dyad_survival"]
        )
        tot = total_ligand_rmsd(sysname, rep, equil)
        rep_rows.append({
            "system": sysname, "arm": arm, "replicate": rep,
            # headline occupancy at the 3.0 A primary cutoff; this pipeline
            # reproduces aggregate_md_analysis.py exactly (97.88/68.60/84.07)
            "dyad_occupancy_pct": surv["occupancy_primary_pct"],
            "dyad_occupancy_35_pct": surv["occupancy_post_equil"],
            "hb_dyad_occupancy": hb["dyad_occupancy"],
            "hb_any_occupancy": hb["any_hbond_occupancy"],
            "hb_mean_per_frame": hb["mean_hbonds_per_frame"],
            "hb_n_pairs": hb["n_distinct_pairs"],
            "buried_fraction": sasa["buried_fraction_mean"],
            "internal_rmsd_A": internal["internal_rmsd_A_mean"],
            "total_rmsd_A": round(tot["total_rmsd_A_mean"], 4),
            "internal_over_total": round(
                internal["internal_rmsd_A_mean"] / tot["total_rmsd_A_mean"], 4),
            "n_loss_events": surv["n_loss_events"],
            "time_to_first_loss_ns": surv["time_to_first_loss_ns"],
            "lost_at_end": surv["lost_at_end"],
            "occ_10_30": surv["window_10_30_occ"],
            "occ_30_50": surv["window_30_50_occ"],
            "occ_drift": round(surv["window_30_50_occ"] - surv["window_10_30_occ"], 3),
        })
        for p in hb["pairs"]:
            hb_rows.append({"system": sysname, "arm": arm, "replicate": rep, **p})
        for resid, info in r["contacts"]["residues"].items():
            contact_long.append({
                "system": sysname, "arm": arm, "replicate": rep,
                "resid": int(resid), "label": info["label"],
                "persistence": info["persistence"],
            })

    rep_df = pd.DataFrame(rep_rows).sort_values(["arm", "system", "replicate"])
    rep_df.to_csv(OUTDIR / "tier1_per_replicate.csv", index=False)

    pd.DataFrame(hb_rows).to_csv(OUTDIR / "hbond_inventory.csv", index=False)

    # ------------------------------------------------------------ per ligand
    metrics = [
        "dyad_occupancy_pct", "hb_dyad_occupancy", "hb_any_occupancy",
        "hb_mean_per_frame", "buried_fraction", "internal_rmsd_A",
        "total_rmsd_A", "internal_over_total", "occ_drift",
    ]
    lig = rep_df.groupby(["arm", "system"], as_index=False)[metrics].median()
    # loss events are counts: sum and worst case are more informative than a median
    extra = rep_df.groupby(["arm", "system"], as_index=False).agg(
        n_replicates=("replicate", "count"),
        total_loss_events=("n_loss_events", "sum"),
        replicates_with_loss=("n_loss_events", lambda s: int((s > 0).sum())),
        earliest_loss_ns=("time_to_first_loss_ns",
                          lambda s: float(np.nanmin(s.astype(float))) if s.notna().any() else np.nan),
    )
    lig = lig.merge(extra, on=["arm", "system"])
    lig["arm"] = pd.Categorical(lig["arm"], ARM_ORDER, ordered=True)
    lig = lig.sort_values(["arm", "system"])
    lig.to_csv(OUTDIR / "tier1_per_ligand.csv", index=False)

    # ------------------------------------------------------------ arm summary
    arm_rows = []
    for m in metrics:
        row = {"metric": m}
        for arm in ARM_ORDER:
            v = lig.loc[lig.arm == arm, m].astype(float).values
            row[f"{arm}_median"] = round(float(np.median(v)), 4)
            row[f"{arm}_min"] = round(float(v.min()), 4)
            row[f"{arm}_max"] = round(float(v.max()), 4)
        a = lig.loc[lig.arm == "adapted", m].astype(float).values
        u = lig.loc[lig.arm == "unadapted", m].astype(float).values
        row["adapted_vs_unadapted_p_exact"] = round(exact_mwu_p(a, u), 4)
        row["cliffs_delta"] = round(cliffs_delta(a, u), 4)
        row["complete_separation"] = bool(a.min() > u.max() or u.min() > a.max())
        arm_rows.append(row)
    arm_df = pd.DataFrame(arm_rows)
    arm_df.to_csv(OUTDIR / "tier1_arm_summary.csv", index=False)

    # ------------------------------------------------- contact fingerprint
    cl = pd.DataFrame(contact_long)
    fp = (cl.groupby(["resid", "label", "system"], as_index=False)["persistence"]
            .median()
            .pivot(index=["resid", "label"], columns="system", values="persistence")
            .fillna(0.0))
    keep = fp.max(axis=1) >= CONTACT_REPORT_MIN
    fp = fp.loc[keep].sort_index(level="resid")
    sys_by_arm = [s for arm in ARM_ORDER
                  for s in lig.loc[lig.arm == arm, "system"].tolist()]
    fp = fp[[c for c in sys_by_arm if c in fp.columns]]
    fp.round(4).to_csv(OUTDIR / "contact_fingerprint.csv")

    # ------------------------------------- rigid-body decomposition / circularity
    # The published r = -0.91 used the MEAN over replicates, so the decomposition
    # uses the same aggregation to stay directly comparable with it.
    gmean = rep_df.groupby("system").agg(
        occ=("dyad_occupancy_pct", "mean"),
        tot=("total_rmsd_A", "mean"),
        intr=("internal_rmsd_A", "mean"),
    )
    occ, tot_r, int_r = gmean["occ"], gmean["tot"], gmean["intr"]
    common = occ.index

    def pearson(x, y):
        from scipy import stats as _st
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.std() == 0 or y.std() == 0:
            return float("nan"), float("nan")
        r, p = _st.pearsonr(x, y)
        return float(r), float(p)

    # displacement component, removing the internal part in quadrature
    disp = np.sqrt(np.clip(tot_r[common].values ** 2 - int_r[common].values ** 2, 0, None))
    decomposition = {
        "n_ligands": int(len(common)),
        "mean_total_rmsd_A": round(float(tot_r.mean()), 4),
        "mean_internal_rmsd_A": round(float(int_r.mean()), 4),
        "mean_internal_fraction_of_total": round(float((int_r / tot_r).mean()), 4),
        "mean_rigid_body_displacement_A": round(float(disp.mean()), 4),
        "aggregation": "mean over replicates (matches the published r = -0.91)",
        "r_total_rmsd_vs_occupancy": [round(v, 4) for v in pearson(tot_r[common], occ[common])],
        "r_internal_rmsd_vs_occupancy": [round(v, 4) for v in pearson(int_r[common], occ[common])],
        "r_displacement_vs_occupancy": [round(v, 4) for v in pearson(disp, occ[common])],
        "interpretation": (
            "If internal RMSD is a small fraction of total ligand RMSD, then RMSD from "
            "the docked pose is dominated by rigid-body displacement within the site. "
            "Its correlation with dyad distance is then largely definitional rather "
            "than mechanistic, because a ligand that moves away from its docked "
            "position necessarily moves away from the dyad it was docked against."
        ),
    }

    summary = {
        "conventions": {
            "unit_of_replication": "ligand (n=3 per arm)",
            "exact_mwu_floor_3v3": 0.100,
            "contact_cutoff_A": 4.0,
            "contact_report_min": CONTACT_REPORT_MIN,
            "hbond_criteria": "d(D-A) <= 3.5 A, angle(D-H...A) >= 150 deg",
            "hbond_lifetime_caveat": (
                "Frames are 20 ps apart, so individual H-bond lifetimes are "
                "sampling-limited and occupancy is the primary measure."
            ),
        },
        "arm_summary": arm_df.to_dict(orient="records"),
        "per_ligand": lig.assign(arm=lig.arm.astype(str)).to_dict(orient="records"),
        "rigid_body_decomposition": decomposition,
    }
    (OUTDIR / "tier1_summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------------ report
    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("=== per ligand (medians over 3 replicates) ===")
    show = ["arm", "system", "dyad_occupancy_pct", "hb_dyad_occupancy",
            "hb_any_occupancy", "hb_mean_per_frame", "buried_fraction",
            "internal_rmsd_A", "total_rmsd_A", "replicates_with_loss",
            "earliest_loss_ns"]
    print(lig[show].to_string(index=False))

    print("\n=== arm comparison (adapted vs unadapted) ===")
    print(arm_df[["metric", "adapted_median", "adapted_min", "adapted_max",
                  "unadapted_median", "unadapted_min", "unadapted_max",
                  "reference_median", "cliffs_delta", "complete_separation"]]
          .to_string(index=False))

    print("\n=== rigid-body decomposition ===")
    for k, v in decomposition.items():
        if k != "interpretation":
            print(f"  {k}: {v}")

    print("\n=== contact fingerprint (median persistence) ===")
    print(fp.round(3).to_string())

    print(f"\nwrote tables -> {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
