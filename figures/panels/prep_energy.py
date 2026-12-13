#!/usr/bin/env python3
"""Freeze the MM-GBSA / MM-PBSA energy decomposition for fig5d.

The frozen set already carries the end-point numbers (energy_per_ligand.csv,
energy_per_replicate.csv) but only the totals. The terms those totals are built
from - van der Waals, electrostatics, polar solvation, non-polar solvation -
live only in the 60 gmx_MMPBSA FINAL.dat files, so nothing could plot them.
This reads all 60 and writes them as a table.

The grouping follows gmx_MMPBSA's own aggregates, which are printed in the same
files, so none of it is re-derived arithmetic:

  GGAS  = VDWAALS + EEL                     gas-phase interaction
  GSOLV = EGB + ESURF   (GB)                solvation penalty
        = EPB + ENPOLAR + EDISPER  (PB)
  TOTAL = GGAS + GSOLV

Every parsed TOTAL is checked against the published per-replicate value in
data/energy_per_replicate.csv, and the run fails on any disagreement.

Writes data/energy_terms.csv.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MD = HERE.parent.parent / "bace1_md"
OUT = HERE / "data"

METHODS = {"gb": MD / "analysis_mmgbsa", "pb": MD / "analysis_mmpbsa"}
TERMS = ["VDWAALS", "EEL", "EGB", "ESURF", "EPB", "ENPOLAR", "EDISPER",
         "GGAS", "GSOLV", "TOTAL"]


def parse_final(path: Path) -> dict[str, float]:
    """Pull the Delta section's term averages out of a gmx_MMPBSA FINAL.dat."""
    text = path.read_text(encoding="utf-8", errors="replace")
    i = text.find("Delta (Complex - Receptor - Ligand)")
    if i < 0:
        raise ValueError(f"no Delta section in {path}")
    out: dict[str, float] = {}
    for line in text[i:].splitlines():
        m = re.match(r"^\s*Δ([A-Z0-9 \-]+?)\s+(-?\d+\.\d+)\s", line)
        if not m:
            continue
        name = m.group(1).strip()
        if name in TERMS:
            out.setdefault(name, float(m.group(2)))
    missing = {"VDWAALS", "EEL", "GGAS", "GSOLV", "TOTAL"} - set(out)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return out


def main() -> int:
    rows = []
    for method, base in METHODS.items():
        for d in sorted(base.iterdir()):
            f = d / "FINAL.dat"
            if not f.is_dir() and f.exists():
                system, _, rep = d.name.rpartition("_run")
                t = parse_final(f)
                rows.append(dict(
                    system=system, replicate=int(rep), method=method,
                    vdw=t["VDWAALS"], eel=t["EEL"],
                    polar=t.get("EGB", t.get("EPB")),
                    nonpolar=t.get("ESURF",
                                   (t.get("ENPOLAR", 0.0) + t.get("EDISPER", 0.0))),
                    gas=t["GGAS"], solv=t["GSOLV"], total=t["TOTAL"]))

    df = pd.DataFrame(rows)
    assert len(df) == 60, len(df)

    # ---- check every TOTAL against the published per-replicate value --------
    pub = pd.read_csv(OUT / "energy_per_replicate.csv")
    fails = []
    for _, r in df.iterrows():
        row = pub[(pub.system == r.system) & (pub.replicate == r.replicate)]
        if row.empty:
            fails.append(f"{r.system} run{r.replicate}: not in energy_per_replicate.csv")
            continue
        want = float(row.iloc[0][r.method])
        if abs(r.total - want) > 0.011:
            fails.append(f"{r.system} run{r.replicate} {r.method}: "
                         f"parsed {r.total}, published {want}")
    if fails:
        print("FAILED self-check against energy_per_replicate.csv:")
        for f in fails:
            print("  " + f)
        return 1

    # ---- arithmetic the files assert about themselves ----------------------
    bad = df[((df.gas - (df.vdw + df.eel)).abs() > 0.02)
             | ((df.total - (df.gas + df.solv)).abs() > 0.02)]
    if len(bad):
        print("FAILED internal consistency (GGAS/GSOLV/TOTAL):")
        print(bad.to_string())
        return 1

    arm = pd.read_csv(OUT / "energy_per_replicate.csv")[
        ["system", "arm"]].drop_duplicates()
    df = df.merge(arm, on="system", how="left")
    df = df[["system", "arm", "replicate", "method", "vdw", "eel", "polar",
             "nonpolar", "gas", "solv", "total"]].sort_values(
        ["method", "system", "replicate"])
    df.to_csv(OUT / "energy_terms.csv", index=False)

    print(f"wrote {OUT / 'energy_terms.csv'}  ({len(df)} rows, "
          "all TOTALs match energy_per_replicate.csv)")
    for method in ("gb", "pb"):
        m = df[df.method == method]
        print(f"  {method.upper()}  gas {m.gas.mean():+8.2f}   "
              f"solv {m.solv.mean():+8.2f}   net {m.total.mean():+8.2f}"
              f"   (mean over {len(m)} replicates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
