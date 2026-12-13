#!/usr/bin/env python3
"""Regenerate the ligand RMSD series (backbone-fitted) for a given trajectory.

This is the series the published r = -0.91 occupancy correlation was built on:
gmx rms with the protein Backbone as the FIT group and the ligand as the
measured group. Because the fit removes protein motion but not the ligand's own
translation/rotation within the site, it mixes rigid-body displacement with
internal conformational change - which is what the decomposition separates:

    displacement = sqrt(total^2 - internal^2)

tier1_ligand_dynamics.py measures the internal term independently (per-frame
ligand-only superposition), so the two series together decompose the total.

Like regen_mindist.py, the output is tagged by trajectory so the 50 ns files
are never overwritten or silently reused.

Usage: regen_rmsd_ligand.py [--traj prod_full.xtc] [--validate] [system ...]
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
LIGAND_GROUP = "MOL"


def run_gmx(args: list[str], stdin: str = "") -> None:
    env = dict(os.environ, GMX_MAXBACKUP="-1")
    p = subprocess.run([GMX, *args], input=stdin, capture_output=True,
                       text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit(f"gmx {args[0]} failed (exit {p.returncode})")


def resolve_ligand(ndx: Path) -> int:
    """Ligand group number, located BY NAME, last match.

    'MOL' appears twice in analysis.ndx and group numbers shift between
    systems; analyse_trajectory.py also took the last match.
    """
    names = [s.strip()[1:-1].strip() for s in ndx.read_text().splitlines()
             if s.strip().startswith("[") and s.strip().endswith("]")]
    hits = [i for i, n in enumerate(names) if n == LIGAND_GROUP]
    if not hits:
        raise SystemExit(f"{ndx}: no '{LIGAND_GROUP}' group; groups={names}")
    return hits[-1]


def read_xvg(p: Path) -> np.ndarray:
    return np.array([ln.split() for ln in p.read_text().splitlines()
                     if ln[:1] not in ("#", "@")], float)


def series(system: str, rep: int, traj: str, scratch: Path,
           out_name: str | None = None) -> Path:
    rundir = SYSTEMS / system / f"run{rep}"
    adir = rundir / "analysis"
    tag = Path(traj).stem
    rep_xtc = scratch / tag / "repaired" / f"{system}_run{rep}.xtc"
    if not (rep_xtc.exists() and rep_xtc.stat().st_size > 0):
        rep_xtc.parent.mkdir(parents=True, exist_ok=True)
        run_gmx(["trjconv", "-f", str(rundir / traj),
                 "-s", str(rundir / "prod.tpr"),
                 "-n", str(adir / "base.ndx"), "-pbc", "mol",
                 "-ur", "compact", "-center", "-o", str(rep_xtc)],
                stdin="Protein\nnon-Water\n")
    out = adir / (out_name or f"rmsd_ligand_{tag}.xvg")
    g_lig = resolve_ligand(adir / "analysis.ndx")
    run_gmx(["rms", "-s", str(adir / "nonwater.tpr"), "-f", str(rep_xtc),
             "-n", str(adir / "analysis.ndx"), "-o", str(out), "-tu", "ns"],
            stdin=f"Backbone\n{g_lig}\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="prod_full.xtc")
    ap.add_argument("--validate", action="store_true",
                    help="regenerate from prod.xtc and diff against the "
                         "published rmsd_ligand.xvg, then exit")
    ap.add_argument("--scratch", default=os.environ.get(
        "TIER1_SCRATCH",
        "/tmp/claude-1000/-home-satyam-Downloads-IP-bace1/"
        "fe790c7e-10a9-4e9c-a4a6-f65ab44f9598/scratchpad/tier1"))
    ap.add_argument("systems", nargs="*", default=None)
    a = ap.parse_args()
    scratch = Path(a.scratch)

    if a.validate:
        s, r = "lora_0040", 1
        tmp = f"rmsd_ligand_validate.xvg"
        got = series(s, r, "prod.xtc", scratch, out_name=tmp)
        pub = SYSTEMS / s / f"run{r}" / "analysis" / "rmsd_ligand.xvg"
        g, p = read_xvg(got), read_xvg(pub)
        n = min(len(g), len(p))
        dmax = float(np.abs(g[:n, 1] - p[:n, 1]).max()) * 10.0
        print(f"validate {s}/run{r}: published n={len(p)} mean="
              f"{p[:,1].mean()*10:.4f} A | regenerated n={len(g)} mean="
              f"{g[:,1].mean()*10:.4f} A | max abs diff={dmax:.6f} A")
        got.unlink(missing_ok=True)
        return 0 if dmax < 1e-6 else 1

    tag = Path(a.traj).stem
    print(f"{'REPLICATE':<22}{'FRAMES':>8}{'LAST_NS':>9}{'TOTAL_A':>9}")
    for s in (a.systems or ALL_SYSTEMS):
        for r in REPS:
            if not (SYSTEMS / s / f"run{r}" / a.traj).exists():
                print(f"{s}/run{r:<16} MISSING {a.traj}")
                continue
            out = series(s, r, a.traj, scratch)
            m = read_xvg(out)
            t, d = m[:, 0], m[:, 1] * 10.0
            post = t >= 10.0
            print(f"{s}/run{r:<16}{len(t):>8}{t[-1]:>9.1f}"
                  f"{d[post].mean():>9.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
