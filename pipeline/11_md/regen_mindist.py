#!/usr/bin/env python3
"""Regenerate the dyad-ligand minimum-distance series for a given trajectory.

tier1_ligand_dynamics.py's dyad_survival() reads a precomputed mindist xvg
rather than the trajectory itself. The 50 ns files (analysis/mindist_dyad.xvg)
were written by analyse_trajectory.py; analysing the 100 ns trajectories needs
their own series, written as analysis/mindist_dyad_<tag>.xvg.

The repair + mindist path here was validated against the published 50 ns file:
regenerating lora_0040/run1 from prod.xtc reproduced analysis/mindist_dyad.xvg
with a maximum absolute difference of 0.0 A and identical occupancies.

The PBC-repaired trajectory is written into the same scratch location
tier1_ligand_dynamics.py uses, so the subsequent Tier 1 run reuses it instead
of repeating the trjconv.

Usage: regen_mindist.py [--traj prod_full.xtc] [system ...]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

MD_ROOT = Path(__file__).resolve().parent
SYSTEMS = MD_ROOT / "systems"
GMX = "/usr/local/gromacs/bin/gmx"

ALL_SYSTEMS = ["lora_0040", "lora_0117", "lora_0342", "pre_0080",
               "pre_0385", "pre_0452", "atabecestat", "lanabecestat",
               "verubecestat", "elenbecestat"]
REPS = (1, 2, 3)

DYAD_GROUP_SUFFIX = "OD1_OD2_OD"   # r_34_222_&_OD1_OD2_OD
LIGAND_GROUP = "MOL"


def run_gmx(args: list[str], stdin: str = "") -> None:
    env = dict(os.environ, GMX_MAXBACKUP="-1")
    p = subprocess.run([GMX, *args], input=stdin, capture_output=True,
                       text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit(f"gmx {args[0]} failed (exit {p.returncode})")


def ndx_groups(ndx: Path) -> list[str]:
    """Group names in file order; a group's number is its position from zero."""
    names = []
    for line in ndx.read_text().splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            names.append(s[1:-1].strip())
    return names


def resolve_groups(ndx: Path) -> tuple[int, int]:
    """Locate the dyad and ligand groups BY NAME, taking the last match.

    Numbers are not assumed: make_ndx positions shift between systems, and
    'MOL' appears twice (the residue group and the one make_ndx appended).
    analyse_trajectory.py also took the last match, so this agrees with it.
    """
    names = ndx_groups(ndx)
    dyad = [i for i, n in enumerate(names) if n.endswith(DYAD_GROUP_SUFFIX)]
    lig = [i for i, n in enumerate(names) if n == LIGAND_GROUP]
    if not dyad or not lig:
        raise SystemExit(f"{ndx}: dyad/ligand group not found; groups={names}")
    return dyad[-1], lig[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="prod_full.xtc")
    ap.add_argument("--scratch", default=os.environ.get(
        "TIER1_SCRATCH",
        "/tmp/claude-1000/-home-satyam-Downloads-IP-bace1/"
        "fe790c7e-10a9-4e9c-a4a6-f65ab44f9598/scratchpad/tier1"))
    ap.add_argument("systems", nargs="*", default=None)
    a = ap.parse_args()

    tag = Path(a.traj).stem
    repaired_dir = Path(a.scratch) / tag / "repaired"
    repaired_dir.mkdir(parents=True, exist_ok=True)
    targets = a.systems or ALL_SYSTEMS

    print(f"{'REPLICATE':<22}{'FRAMES':>8}{'LAST_NS':>9}"
          f"{'OCC@3.0':>9}{'OCC@3.5':>9}{'MEAN_A':>8}")
    for s in targets:
        for r in REPS:
            rundir = SYSTEMS / s / f"run{r}"
            adir = rundir / "analysis"
            traj = rundir / a.traj
            if not traj.exists():
                print(f"{s}/run{r:<16} MISSING {a.traj}")
                continue

            rep_xtc = repaired_dir / f"{s}_run{r}.xtc"
            if not (rep_xtc.exists() and rep_xtc.stat().st_size > 0):
                run_gmx(["trjconv", "-f", str(traj), "-s", str(rundir / "prod.tpr"),
                         "-n", str(adir / "base.ndx"), "-pbc", "mol",
                         "-ur", "compact", "-center", "-o", str(rep_xtc)],
                        stdin="Protein\nnon-Water\n")

            g_dyad, g_lig = resolve_groups(adir / "analysis.ndx")
            out = adir / f"mindist_dyad_{tag}.xvg"
            run_gmx(["mindist", "-s", str(adir / "nonwater.tpr"),
                     "-f", str(rep_xtc), "-n", str(adir / "analysis.ndx"),
                     "-od", str(out), "-tu", "ns"],
                    stdin=f"{g_dyad}\n{g_lig}\n")

            m = np.array([ln.split() for ln in out.read_text().splitlines()
                          if ln[:1] not in ("#", "@")], float)
            t, dA = m[:, 0], m[:, 1] * 10.0
            post = t >= 10.0
            print(f"{s}/run{r:<16}{len(t):>8}{t[-1]:>9.1f}"
                  f"{np.mean(dA[post] <= 3.0) * 100:>9.3f}"
                  f"{np.mean(dA[post] <= 3.5) * 100:>9.3f}"
                  f"{dA[post].mean():>8.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
