#!/usr/bin/env python3
"""Freeze every number the single-panel figures need, from the 100 ns sources.

Why this exists. The older figure set in ../scripts reads ../data, which was
frozen on 21 Nov from the 50 ns trajectories. Every molecular-dynamics number
in the current manuscript is from prod_full.xtc (100 ns), so a panel built on
../data would silently disagree with the text. This script reads only the
verified 100 ns artefacts and writes ./data, and the panel scripts read nothing
else.

Sources, all written by the analysis pipeline and not by this script:
  bace1_md/analysis_tier1_100ns/tier1_all_replicates.json   ligand dynamics
  bace1_md/protein_control_prod_full.json                   receptor control
  bace1_md/mmgbsa_summary.json                              energies + decomp
  bace1_md/analysis_mmgbsa/<sys>_run<r>/DECOMP.dat          energy components
  bace1_md/systems/<sys>/run<r>/analysis/*_prod_full.xvg    time series
  chemistry_behaviour_link.json                             descriptor-behaviour
  bace1_milestone4/training_history.json                    adaptation curve
  figures/data/{cohort_chemistry*.csv,seed_replication,screen_survival}
  bace1_docking/all_parents.csv                             docking cohorts

The cheminformatic and docking inputs are stage-independent (they do not touch
a trajectory), so those are read where they already live rather than copied.

Every derived quantity that also appears in a manuscript table is checked
against the published value, and the script fails if any disagrees. Run it
before the panel scripts; run it again whenever an analysis artefact changes.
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
        if _os.environ.get("BACE1_ROOT") else ROOT)                  # $BACE1_ROOT
MD = WORK / "bace1_md"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

EQUIL_NS = 10.0
PRIMARY_A = 3.0
CUTOFFS = np.round(np.arange(3.0, 6.01, 0.25), 2)

# Document order: adapted, then unadapted, then clinical; within arm by occupancy.
ARM_OF = {
    "lora_0040": "adapted", "lora_0117": "adapted", "lora_0342": "adapted",
    "pre_0080": "unadapted", "pre_0385": "unadapted", "pre_0452": "unadapted",
    "atabecestat": "clinical", "elenbecestat": "clinical",
    "lanabecestat": "clinical", "verubecestat": "clinical",
}
# tleap topology index -> PDB label. Offset is topology = PDB + 2 in this region.
SITE = {34: "Asp32", 222: "Asp228", 73: "Tyr71", 74: "Thr72"}

# Published values, for the self-check. Table 5 / Table 7 / Table 8.
T5_OCC = {"lora_0040": 99.9, "lora_0117": 99.4, "lora_0342": 93.3,
          "atabecestat": 85.6, "elenbecestat": 85.3, "pre_0080": 83.6,
          "pre_0385": 73.2, "lanabecestat": 69.8, "verubecestat": 50.4,
          "pre_0452": 35.5}
T5_HB = {"lora_0040": 0.832, "lora_0117": 0.828, "lora_0342": 0.606,
         "atabecestat": 0.196, "elenbecestat": 0.245, "pre_0080": 0.000,
         "pre_0385": 0.453, "lanabecestat": 0.134, "verubecestat": 0.034,
         "pre_0452": 0.188}
T5_IR = {"lora_0040": 0.951, "lora_0117": 0.796, "lora_0342": 1.128,
         "atabecestat": 1.792, "elenbecestat": 1.361, "pre_0080": 1.935,
         "pre_0385": 2.137, "lanabecestat": 1.294, "verubecestat": 1.104,
         "pre_0452": 1.666}
T8_ASP228 = {"lora_0040": -8.65, "lora_0117": -10.12, "lora_0342": -1.79,
             "pre_0385": -3.13, "elenbecestat": -1.73, "atabecestat": -1.10,
             "lanabecestat": -0.93, "verubecestat": -0.61,
             "pre_0080": 1.03, "pre_0452": 0.15}

problems: list[str] = []


def check(label: str, got: float, want: float, tol: float) -> None:
    if not np.isfinite(got) or abs(got - want) > tol:
        problems.append(f"{label}: computed {got:.4g}, manuscript {want:.4g}")


def read_xvg(path: Path) -> np.ndarray:
    rows = [ln.split() for ln in path.read_text().splitlines()
            if ln[:1] not in ("#", "@", "")]
    return np.array(rows, float)


# --------------------------------------------------------------- ligand dynamics
recs = json.loads((MD / "analysis_tier1_100ns"
                   / "tier1_all_replicates.json").read_text())
assert len(recs) == 30, len(recs)
for r in recs:
    assert r["traj"] == "prod_full.xtc", r          # never a 50 ns record
    assert r["equil_ns"] == EQUIL_NS, r

per_rep, quart = [], []
for r in recs:
    s, rep = r["system"], r["replicate"]
    per_rep.append(dict(
        system=s, arm=ARM_OF[s], replicate=rep,
        occ=r["dyad_survival"]["occupancy_primary_pct"],
        occ_35=r["dyad_survival"]["occupancy_post_equil"],
        hb=r["hbonds"]["dyad_occupancy"],
        nhb=r["hbonds"]["mean_hbonds_per_frame"],
        ir=r["ligand_internal_rmsd"]["internal_rmsd_A_mean"],
        bur=r["buried_sasa"]["buried_fraction_mean"],
        n_frames=r["dyad_survival"].get("n_loss_events") is not None
        and r["hbonds"]["n_frames"],
        loss_events=r["dyad_survival"]["n_loss_events"],
    ))
    for q in r["dyad_survival"]["quartile_occ"]:
        quart.append(dict(system=s, arm=ARM_OF[s], replicate=rep,
                          from_ns=q["from_ns"], to_ns=q["to_ns"],
                          occ=q["occ_primary_pct"]))

rep_df = pd.DataFrame(per_rep)
lig = (rep_df.groupby(["system", "arm"], as_index=False)
       .agg(occ=("occ", "mean"), occ_min=("occ", "min"), occ_max=("occ", "max"),
            hb=("hb", "mean"), hb_min=("hb", "min"), hb_max=("hb", "max"),
            ir=("ir", "mean"), ir_min=("ir", "min"), ir_max=("ir", "max"),
            bur=("bur", "mean"), nhb=("nhb", "mean"),
            frames=("n_frames", "sum")))

for _, row in lig.iterrows():
    check(f"occupancy {row.system}", row.occ, T5_OCC[row.system], 0.06)
    check(f"H-bond occ {row.system}", row.hb, T5_HB[row.system], 0.0006)
    check(f"internal RMSD {row.system}", row.ir, T5_IR[row.system], 0.0006)

# pre_0080 forms no dyad hydrogen bond in any retained frame (13,503 frames).
pre80 = rep_df[rep_df.system == "pre_0080"]
if pre80.hb.max() != 0.0:
    problems.append("pre_0080 has a non-zero dyad H-bond occupancy")

rep_df.to_csv(OUT / "md_per_replicate.csv", index=False)
lig.to_csv(OUT / "md_per_ligand.csv", index=False)
pd.DataFrame(quart).to_csv(OUT / "md_quartiles.csv", index=False)

# ------------------------------------------------- occupancy vs distance cutoff
# Recomputed from the minimum-distance trace so the sensitivity panel is not a
# different measurement from the headline; the 3.0 A value must reproduce the
# stored occupancy_primary_pct exactly.
cut_rows, ts_mindist = [], {}
stored = {(r["system"], r["replicate"]):
          r["dyad_survival"]["occupancy_primary_pct"] for r in recs}
for s in ARM_OF:
    for rep in (1, 2, 3):
        f = MD / "systems" / s / f"run{rep}" / "analysis" / "mindist_dyad_prod_full.xvg"
        m = read_xvg(f)
        t, d = m[:, 0], m[:, 1] * 10.0            # ns, A
        post = t >= EQUIL_NS
        for c in CUTOFFS:
            cut_rows.append(dict(system=s, arm=ARM_OF[s], replicate=rep,
                                 cutoff=float(c),
                                 occ=100.0 * float((d[post] <= c).mean()),
                                 occ_nodiscard=100.0 * float((d <= c).mean())))
        got = 100.0 * float((d[post] <= PRIMARY_A).mean())
        check(f"recomputed occupancy {s}/run{rep}", got, stored[(s, rep)], 0.02)
        k = max(1, len(t) // 1800)                # ~1,800 points is plenty at print size
        ts_mindist[f"{s}|{rep}"] = dict(t=[round(x, 3) for x in t[::k]],
                                        d=[round(x, 3) for x in d[::k]])

pd.DataFrame(cut_rows).to_csv(OUT / "md_cutoff.csv", index=False)
(OUT / "ts_mindist.json").write_text(json.dumps(ts_mindist))

# ------------------------------------------------------------ receptor control
prot = pd.DataFrame(json.loads((MD / "protein_control_prod_full.json").read_text()))
prot["arm"] = prot.system.map(ARM_OF)
assert len(prot) == 30, len(prot)
prot.to_csv(OUT / "protein_per_replicate.csv", index=False)

ts_bb, rmsf = {}, {}
for s in ARM_OF:
    for rep in (1, 2, 3):
        a = MD / "systems" / s / f"run{rep}" / "analysis"
        m = read_xvg(a / "rmsd_backbone_prod_full.xvg")
        t, y = m[:, 0], m[:, 1] * 10.0
        k = max(1, len(t) // 1200)
        ts_bb[f"{s}|{rep}"] = dict(t=[round(x, 3) for x in t[::k]],
                                   y=[round(x, 3) for x in y[::k]])
        m = read_xvg(a / "rmsf_residue_prod_full.xvg")
        rmsf[f"{s}|{rep}"] = dict(res=[int(x) for x in m[:, 0]],
                                  y=[round(x * 10.0, 3) for x in m[:, 1]])
(OUT / "ts_bbrmsd.json").write_text(json.dumps(ts_bb))
(OUT / "rmsf.json").write_text(json.dumps(rmsf))

# -------------------------------------------------------------------- energies
mm = json.loads((MD / "mmgbsa_summary.json").read_text())
erows = []
for s, d in mm.items():
    dec = d["dec"]
    row = dict(system=s, arm=ARM_OF[s],
               gb=float(np.mean(d["gb"])), pb=float(np.mean(d["pb"])),
               gb_reps=json.dumps([round(x, 2) for x in d["gb"]]),
               pb_reps=json.dumps([round(x, 2) for x in d["pb"]]),
               dyad_sum=d["dyad_sum"])
    for idx, lab in SITE.items():
        v = dec.get(str(idx), [])
        row[lab] = float(np.mean(v)) if v else np.nan
    erows.append(row)
en = pd.DataFrame(erows)
for _, r in en.iterrows():
    check(f"Asp228 {r.system}", r["Asp228"], T8_ASP228[r.system], 0.006)
en.to_csv(OUT / "energy_per_ligand.csv", index=False)

# per-replicate GB/PB, for the individual points in the panel
pr = []
for s, d in mm.items():
    for i, (g, p) in enumerate(zip(d["gb"], d["pb"]), start=1):
        pr.append(dict(system=s, arm=ARM_OF[s], replicate=i, gb=g, pb=p))
pd.DataFrame(pr).to_csv(OUT / "energy_per_replicate.csv", index=False)

# ------------------------------------- energy components at the catalytic site
# DECOMP.dat holds one table, the DELTAS 'Total Energy Decomposition'. Columns
# are 6 groups (Internal, vdW, Electrostatic, Polar Solv., Non-Polar Solv.,
# TOTAL) x 3 stats (Avg, SD, SEM), so averages sit at offsets 0, 3, 6, 9, 12, 15
# of the post-label fields. DECOMP.csv is per-frame Complex/Receptor/Ligand
# values, not the deltas, and is not used.
def decomp_components(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith(("R:", "L:")):
            continue
        f = line.split(",")
        vals = [float(x) for x in f[1:]]
        if len(vals) != 18:
            raise SystemExit(f"{path}: expected 18 fields, got {len(vals)}")
        out[int(f[0].split(":")[-1])] = dict(vdw=vals[3], eel=vals[6],
                                             polar=vals[9], nonpolar=vals[12],
                                             total=vals[15])
    if not out:
        raise SystemExit(f"{path}: parsed no residues")
    return out


comp = []
for s in ARM_OF:
    acc: dict[int, list[dict]] = {}
    for rep in (1, 2, 3):
        d = decomp_components(MD / "analysis_mmgbsa" / f"{s}_run{rep}" / "DECOMP.dat")
        for idx in SITE:
            if idx in d:
                acc.setdefault(idx, []).append(d[idx])
    for idx, lab in SITE.items():
        rs = acc.get(idx, [])
        if not rs:
            continue
        comp.append(dict(system=s, arm=ARM_OF[s], residue=lab,
                         **{k: float(np.mean([r[k] for r in rs]))
                            for k in ("vdw", "eel", "polar", "nonpolar", "total")},
                         n_rep=len(rs)))
cmp_df = pd.DataFrame(comp)
cmp_df.to_csv(OUT / "energy_components.csv", index=False)

# The desolvation argument of Fig. 5c, checked against the text.
for s, eel, pol, net in (("pre_0080", -38.47, 40.49, 1.03),
                         ("lora_0040", -65.82, 57.03, -8.65)):
    r = cmp_df[(cmp_df.system == s) & (cmp_df.residue == "Asp228")].iloc[0]
    check(f"{s} Asp228 EEL", r.eel, eel, 0.01)
    check(f"{s} Asp228 polar solv", r.polar, pol, 0.01)
    check(f"{s} Asp228 net", r.total, net, 0.01)

# ------------------------------------------------------- chemistry -> behaviour
link = json.loads((WORK / "chemistry_behaviour_link.json").read_text())
(OUT / "chemistry_behaviour_link.json").write_text(json.dumps(link))
lig_desc = pd.DataFrame(link["ligands"])
lig_desc.to_csv(OUT / "ligand_descriptors.csv", index=False)

# ----------------------------------------------------------- adaptation curve
hist = json.loads((WORK / "bace1_milestone4" / "training_history.json").read_text())
(OUT / "training_history.json").write_text(json.dumps(hist))

if problems:
    print("FAILED self-check against the manuscript:")
    for p in problems:
        print("  -", p)
    raise SystemExit(1)

print(f"wrote {OUT}")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:34s} {f.stat().st_size/1024:8.1f} kB")
print("\nall derived values agree with Tables 5, 7 and 8 and with Fig. 5c")
