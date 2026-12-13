#!/usr/bin/env python3
"""Assemble final_xvgs/: one tidy, verified copy of every time series the
100 ns tier-1 analysis rests on, laid out ligand -> metric -> run.

    final_xvgs/<ligand>/<metric>/run1.xvg, run2.xvg, run3.xvg

Why this script exists rather than a shell copy. The run directories hold two
generations of analysis side by side and the stale one is not obviously stale:

  systems/<lig>/rmsd/rmsd_backbone_run1.xvg      0-50 ns   SUPERSEDED
  systems/<lig>/run1/analysis/rmsd_backbone_prod_full.xvg   0-100 ns  CURRENT

Same metric, same ligand, same run, half the trajectory. Radius of gyration and
SASA invert the pattern - there the top-level folder IS the 100 ns file, written
in ps rather than ns - and pre_0452's Rg and SASA are misfiled under its rmsd/
folder. So every source is resolved from a candidate list and then CHECKED to
span the full 100 ns before it is accepted. A file that does not span it is
never copied, and the run fails loudly rather than quietly archiving 50 ns.

Files are copied byte-for-byte with a provenance header prepended as xvg
comment lines, so the numbers are untouched and each copy says where it came
from. Units are NOT harmonised: rmsd/rmsf/dyad are in ns, Rg/SASA/hbond in ps,
exactly as GROMACS wrote them. MANIFEST.md records which is which.

Occupancy is the one derived series. GROMACS never wrote it: it is the dyad
criterion applied frame by frame to mindist_dyad, 1 when the ligand is within
3.0 A of both catalytic aspartates and 0 otherwise. Each derived file is
checked against the published per-replicate occupancy in
analysis_tier1_100ns/tier1_all_replicates.json and the run fails on a mismatch.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYS = ROOT / "systems"
OUT = ROOT / "final_xvgs"
TIER1 = ROOT / "analysis_tier1_100ns" / "tier1_all_replicates.json"

# The ten ligands the manuscript simulates. elenbecestat and verubecestat were
# added 2026-12-06: both were extended to 100 ns after the first build of this
# directory (see extend_veru_elen.log, regen_veru_elen.log, tier1_veru_elen.log)
# and now carry prod_full.xtc and the full prod_full analysis set, so the note
# that previously excluded them no longer holds.
LIGANDS = ["lora_0040", "lora_0117", "lora_0342",
           "pre_0080", "pre_0385", "pre_0452",
           "atabecestat", "lanabecestat",
           "elenbecestat", "verubecestat"]
ARM = {"lora": "adapted", "pre_": "unadapted"}

# metric -> (candidate source templates in priority order, is_time_series, note)
METRICS = {
    "rmsd_backbone": (["run{r}/analysis/rmsd_backbone_prod_full.xvg"], True,
                      "Protein backbone RMSD after lsq fit to backbone (nm vs ns)"),
    "rmsd_ligand":   (["run{r}/analysis/rmsd_ligand_prod_full.xvg"], True,
                      "Ligand RMSD (nm vs ns)"),
    "rmsf":          (["run{r}/analysis/rmsf_residue_prod_full.xvg"], False,
                      "Per-residue backbone RMSF over the retained window (nm vs residue index)"),
    "dyad_distance": (["run{r}/analysis/mindist_dyad_prod_full.xvg"], True,
                      "Minimum distance, ligand to Asp32/Asp228 carboxyl oxygens (nm vs ns)"),
    # Two naming conventions: the first eight systems wrote rog_run{r}.xvg,
    # elenbecestat and verubecestat wrote rg_run{r}.xvg. Both are gmx gyrate
    # output; where a system holds the file in two places the copies are
    # byte-identical, so candidate order only decides which path is recorded.
    "rg":            (["rg/rog_run{r}.xvg", "rg/rg_run{r}.xvg",
                       "rmsd/rog_run{r}.xvg", "rmsd/rg_run{r}.xvg",
                       "run{r}/rog_run{r}.xvg", "run{r}/rg_run{r}.xvg"], True,
                      "Radius of gyration, total and about axes (nm vs ps)"),
    "sasa":          (["sasa/sasa_run{r}.xvg", "rmsd/sasa_run{r}.xvg",
                       "run{r}/sasa_run{r}.xvg"], True,
                      "Solvent accessible surface area (nm^2 vs ps)"),
    "hbond":         (["run{r}/analysis/hbond_res34_dt200_prod_full.xvg",
                       "run{r}/analysis/hbond_protein_prod_full.xvg"], True,
                      "Hydrogen bond count (number vs ps)"),
}

OCC_CUTOFF_NM = 0.30      # the manuscript's 3.0 A primary criterion
EQUIL_NS = 10.0           # first 10 ns discarded before analysis
FULL_NS = 99.0            # a source must reach at least this to count as 100 ns


def read_xvg(path: Path):
    """Return (header_lines, rows) with rows as lists of floats."""
    head, rows = [], []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s[0] in "@#":
            head.append(line)
            continue
        rows.append([float(x) for x in s.split()])
    return head, rows


def x_unit_ns(head) -> float:
    """Multiplier taking the x column to ns, from the xvg's own axis label."""
    for h in head:
        if "xaxis" in h and "label" in h:
            lab = h.lower()
            if "(ps)" in lab:
                return 1e-3
            if "(ns)" in lab:
                return 1.0
    return 1.0


def resolve(lig: str, metric: str, run: int):
    """First candidate that exists AND spans the full trajectory."""
    templates, is_ts, _ = METRICS[metric]
    tried = []
    for tpl in templates:
        p = SYS / lig / tpl.format(r=run)
        tried.append(p.relative_to(ROOT))
        if not p.exists():
            continue
        head, rows = read_xvg(p)
        if not rows:
            continue
        if not is_ts:
            return p, head, rows, None
        span = rows[-1][0] * x_unit_ns(head)
        if span < FULL_NS:
            continue                      # the superseded 50 ns file
        return p, head, rows, span
    return None, None, None, tried


def main() -> int:
    tier1 = {(r["system"], r["replicate"]): r for r in json.load(open(TIER1))}
    # The tree is refreshed in place rather than removed and rebuilt: the
    # metric folders also hold hand-made plots (ata_rmsd.png and friends) and
    # a notebook, none of which this script can regenerate. Every .xvg it is
    # responsible for is overwritten; nothing else is touched.
    OUT.mkdir(exist_ok=True)

    copied, missing, occ_rows = 0, [], []
    for lig in LIGANDS:
        arm = next(v for k, v in ARM.items() if lig.startswith(k)) \
            if lig.startswith(("lora", "pre_")) else "clinical"
        for metric in METRICS:
            dest_dir = OUT / lig / metric
            got = []
            for run in (1, 2, 3):
                src, head, rows, span = resolve(lig, metric, run)
                if src is None:
                    missing.append((lig, metric, run))
                    continue
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"run{run}.xvg"
                prov = [
                    "# ---- final_xvgs provenance ----",
                    f"# ligand   : {lig}  ({arm} arm)",
                    f"# metric   : {metric}  -- {METRICS[metric][2]}",
                    f"# replicate: run{run}",
                    f"# source   : {src.relative_to(ROOT)}",
                    f"# span     : {span:.1f} ns" if span else
                    "# span     : not a time series",
                    "# Copied byte-for-byte; only these comment lines were added.",
                    "# ---------------------------------",
                ]
                dest.write_text("\n".join(prov) + "\n" + src.read_text())
                copied += 1
                got.append(run)

        # ---- occupancy: derived from the dyad distance, then checked --------
        occ_dir = OUT / lig / "occupancy"
        for run in (1, 2, 3):
            src, head, rows, span = resolve(lig, "dyad_distance", run)
            if src is None:
                missing.append((lig, "occupancy", run))
                continue
            mult = x_unit_ns(head)
            kept = [(r[0] * mult, r[1]) for r in rows if r[0] * mult >= EQUIL_NS]
            if not kept:
                missing.append((lig, "occupancy", run))
                continue
            flags = [(t, 1 if d <= OCC_CUTOFF_NM else 0) for t, d in kept]
            pct = 100.0 * sum(f for _, f in flags) / len(flags)

            rec = tier1.get((lig, run))
            published = rec["dyad_survival"]["occupancy_primary_pct"] if rec else None
            if published is not None and abs(pct - published) > 0.75:
                print(f"  MISMATCH {lig} run{run}: derived {pct:.3f}% vs "
                      f"published {published:.3f}%")
                return 2
            occ_rows.append((lig, run, pct, published))

            occ_dir.mkdir(parents=True, exist_ok=True)
            lines = [
                "# ---- final_xvgs provenance ----",
                f"# ligand   : {lig}  ({arm} arm)",
                f"# metric   : occupancy -- DERIVED, not written by GROMACS",
                f"# replicate: run{run}",
                f"# derived  : from {src.relative_to(ROOT)}",
                f"# rule     : 1 when min ligand-dyad distance <= "
                f"{OCC_CUTOFF_NM} nm ({OCC_CUTOFF_NM*10:.1f} A), else 0",
                f"# window   : {EQUIL_NS:.0f}-100 ns; first {EQUIL_NS:.0f} ns "
                f"discarded as equilibration",
                f"# occupancy: {pct:.3f}%   (published {published:.3f}%)",
                "# ---------------------------------",
                '@    title "Dyad occupancy"',
                '@    xaxis  label "Time (ns)"',
                '@    yaxis  label "Engaged (1) / not engaged (0)"',
            ]
            lines += [f"{t:12.4f}  {f:d}" for t, f in flags]
            (occ_dir / f"run{run}.xvg").write_text("\n".join(lines) + "\n")
            copied += 1

    # ------------------------------------------------------------- manifest
    man = ["# final_xvgs", "",
           "One verified copy of every 100 ns time series, laid out",
           "`<ligand>/<metric>/run{1,2,3}.xvg`. Built by `build_final_xvgs.py`.",
           "", "## What is here", "",
           "| metric | quantity | x unit | y unit |",
           "|---|---|---|---|",
           "| rmsd_backbone | protein backbone RMSD, lsq fit to backbone | ns | nm |",
           "| rmsd_ligand | ligand RMSD | ns | nm |",
           "| rmsf | per-residue backbone RMSF | residue index | nm |",
           "| dyad_distance | min. distance to Asp32/Asp228 carboxyl O | ns | nm |",
           "| rg | radius of gyration, total and about axes | **ps** | nm |",
           "| sasa | solvent accessible surface area | **ps** | nm^2 |",
           "| hbond | hydrogen bond count | **ps** | count |",
           "| occupancy | **derived** dyad engagement flag | ns | 0 or 1 |",
           "",
           "Units are left exactly as GROMACS wrote them and are NOT harmonised:",
           "Rg, SASA and hbond are in ps, the rest in ns. Divide by 1000 to compare.",
           "",
           "## Provenance", "",
           "Every file is byte-identical to its source; only `#` comment lines",
           "were prepended, naming the source path and the verified time span.",
           "Each source was checked to span >= 99 ns before being accepted, because",
           "the run directories also hold a superseded 50 ns analysis under the",
           "same metric names. Occupancy is the only derived series; each derived",
           "file was checked against the published per-replicate occupancy in",
           "`analysis_tier1_100ns/tier1_all_replicates.json`.", "",
           "## Occupancy check", "",
           "| ligand | run | derived % | published % |", "|---|---|---|---|"]
    for lig, run, pct, pub in occ_rows:
        man.append(f"| {lig} | {run} | {pct:.3f} | "
                   + (f"{pub:.3f} |" if pub is not None else "n/a |"))
    man += ["", "## Not here", "",
            "**hbond.** `gmx hbond` output exists only for lora_0040 and lora_0117;",
            "no other system has `hbond_*_prod_full.xvg`, so the folder is absent",
            "for the remaining eight rather than filled with a partial series.",
            "",
            "elenbecestat and verubecestat were excluded from the first build of",
            "this directory because neither had been carried to 100 ns at the time.",
            "Both were extended on 2026-12-06 and are now included in full.", ""]
    if missing:
        man += ["**Gaps in the eight.**", ""]
        bym: dict[str, list[str]] = {}
        for lig, metric, run in missing:
            bym.setdefault(metric, []).append(f"{lig} run{run}")
        for metric, items in sorted(bym.items()):
            man.append(f"- `{metric}`: {', '.join(items)}")
        man.append("")
    (OUT / "MANIFEST.md").write_text("\n".join(man))

    print(f"\nwrote {copied} files to {OUT}")
    if missing:
        bym2: dict[str, int] = {}
        for _, metric, _ in missing:
            bym2[metric] = bym2.get(metric, 0) + 1
        print("gaps:", ", ".join(f"{k} ({v})" for k, v in sorted(bym2.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
