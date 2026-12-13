#!/usr/bin/env python3
"""Regenerate the protein-stability control (backbone RMSD, flap RMSF).

This is the specificity control for the dyad-occupancy result: if the adapted
ligands simply sat in a more rigid protein, the occupancy difference would be a
property of the receptor rather than of the ligand. The control shows the
receptor behaves the same in all eight systems.

Outputs are tagged by trajectory (rmsd_backbone_<tag>.xvg,
rmsf_residue_<tag>.xvg) so the published 50 ns files are never overwritten or
silently reused - the same convention as regen_mindist.py and
regen_rmsd_ligand.py.

TIME WINDOW. RMSF here is computed over the retained 10-100 ns window (-b
10000), consistent with every other metric in this study. The published 50 ns
rmsf_residue.xvg was computed over the whole 0-50 ns including equilibration,
so regenerating it reproduces backbone RMSD exactly (1.280 A for lora_0117/run1)
but gives a slightly different flap RMSF (0.957 vs 0.934 A). The
post-equilibration window is the correct one; the discrepancy is recorded here
rather than silently absorbed.

FLAP DEFINITION. aggregate_md_analysis.py selects xvg residue numbers 67-77
(FLAP_RANGE = (69, 77), widened by -2). gmx rmsf -res numbers residues by the
TPR, i.e. the tleap sequential index, and this system's offset is topology =
PDB + 2 (verified: topology 34 = ASH = Asp32; 222 = ASP = Asp228; 73 = Tyr71).
So the published selection corresponds to PDB 65-75, not the canonical flap
PDB 67-77. Both are reported here: 'flap_rmsf_pub' reproduces the published
selection for comparability with the 50 ns numbers, and 'flap_rmsf_pdb67_77'
uses the canonical range. They are expected to be close; the point is that the
choice is visible rather than buried.

Usage: regen_protein.py [--traj prod_full.xtc] [--validate] [system ...]
"""
from __future__ import annotations

import argparse
import json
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
EQUIL_NS = 10.0

FLAP_PUB = (67, 77)        # published selection, in xvg (topology) numbering
FLAP_PDB = (69, 79)        # canonical flap PDB 67-77, shifted to topology


def run_gmx(args: list[str], stdin: str = "") -> None:
    env = dict(os.environ, GMX_MAXBACKUP="-1")
    p = subprocess.run([GMX, *args], input=stdin, capture_output=True,
                       text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit(f"gmx {args[0]} failed (exit {p.returncode})")


def read_xvg(p: Path, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    m = np.array([ln.split() for ln in p.read_text().splitlines()
                  if ln[:1] not in ("#", "@")], float)
    return m[:, 0], m[:, 1] * scale


def repaired(system: str, rep: int, traj: str, scratch: Path) -> Path:
    """The PBC-repaired trajectory, shared with tier1 and regen_rmsd_ligand."""
    rundir = SYSTEMS / system / f"run{rep}"
    tag = Path(traj).stem
    xtc = scratch / tag / "repaired" / f"{system}_run{rep}.xtc"
    if not (xtc.exists() and xtc.stat().st_size > 0):
        xtc.parent.mkdir(parents=True, exist_ok=True)
        run_gmx(["trjconv", "-f", str(rundir / traj),
                 "-s", str(rundir / "prod.tpr"),
                 "-n", str(rundir / "analysis" / "base.ndx"),
                 "-pbc", "mol", "-ur", "compact", "-center", "-o", str(xtc)],
                stdin="Protein\nnon-Water\n")
    return xtc


def metrics(system: str, rep: int, traj: str, scratch: Path,
            suffix: str | None = None) -> dict:
    adir = SYSTEMS / system / f"run{rep}" / "analysis"
    tag = suffix or Path(traj).stem
    xtc = repaired(system, rep, traj, scratch)
    tpr = adir / "nonwater.tpr"

    rmsd_out = adir / f"rmsd_backbone_{tag}.xvg"
    run_gmx(["rms", "-s", str(tpr), "-f", str(xtc), "-n", str(adir / "analysis.ndx"),
             "-o", str(rmsd_out), "-tu", "ns"], stdin="Backbone\nBackbone\n")

    rmsf_out = adir / f"rmsf_residue_{tag}.xvg"
    run_gmx(["rmsf", "-s", str(tpr), "-f", str(xtc), "-n", str(adir / "analysis.ndx"),
             "-o", str(rmsf_out), "-res", "-b", str(EQUIL_NS * 1000.0)],
            stdin="Backbone\n")

    t, y = read_xvg(rmsd_out, scale=10.0)
    post = t >= EQUIL_NS
    res, rmsf = read_xvg(rmsf_out, scale=10.0)

    def flap(lo: int, hi: int) -> float:
        sel = (res >= lo) & (res <= hi)
        return round(float(rmsf[sel].mean()), 3)

    return {
        "system": system, "replicate": rep, "traj": traj,
        "n_frames": int(len(t)), "last_ns": round(float(t[-1]), 1),
        "backbone_rmsd_A_mean": round(float(y[post].mean()), 3),
        "backbone_rmsd_A_sd": round(float(y[post].std()), 3),
        "flap_rmsf_pub": flap(*FLAP_PUB),
        "flap_rmsf_pdb67_77": flap(*FLAP_PDB),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="prod_full.xtc")
    ap.add_argument("--validate", action="store_true",
                    help="regenerate from prod.xtc and diff against the "
                         "published rmsd_backbone.xvg / rmsf_residue.xvg")
    ap.add_argument("--scratch", default=os.environ.get(
        "TIER1_SCRATCH",
        "/tmp/claude-1000/-home-satyam-Downloads-IP-bace1/"
        "fe790c7e-10a9-4e9c-a4a6-f65ab44f9598/scratchpad/tier1"))
    ap.add_argument("systems", nargs="*", default=None)
    a = ap.parse_args()
    scratch = Path(a.scratch)

    if a.validate:
        s, r = "lora_0117", 1
        got = metrics(s, r, "prod.xtc", scratch, suffix="validate")
        adir = SYSTEMS / s / f"run{r}" / "analysis"
        t, y = read_xvg(adir / "rmsd_backbone.xvg", scale=10.0)
        res, rmsf = read_xvg(adir / "rmsf_residue.xvg", scale=10.0)
        sel = (res >= FLAP_PUB[0]) & (res <= FLAP_PUB[1])
        print(f"validate {s}/run{r}")
        print(f"  backbone RMSD  published {y[t>=EQUIL_NS].mean():.3f} A | "
              f"regenerated {got['backbone_rmsd_A_mean']:.3f} A")
        print(f"  flap RMSF      published {rmsf[sel].mean():.3f} A | "
              f"regenerated {got['flap_rmsf_pub']:.3f} A")
        for f in adir.glob("*_validate.xvg"):
            f.unlink()
        return 0

    rows = []
    print(f"{'REPLICATE':<22}{'FRAMES':>8}{'LAST_NS':>9}"
          f"{'BB_RMSD':>9}{'FLAP_pub':>10}{'FLAP_pdb':>10}")
    for s in (a.systems or ALL_SYSTEMS):
        for r in REPS:
            if not (SYSTEMS / s / f"run{r}" / a.traj).exists():
                print(f"{s}/run{r:<16} MISSING {a.traj}")
                continue
            m = metrics(s, r, a.traj, scratch)
            rows.append(m)
            print(f"{s}/run{r:<16}{m['n_frames']:>8}{m['last_ns']:>9.1f}"
                  f"{m['backbone_rmsd_A_mean']:>9.3f}"
                  f"{m['flap_rmsf_pub']:>10.3f}"
                  f"{m['flap_rmsf_pdb67_77']:>10.3f}", flush=True)

    tag = Path(a.traj).stem
    out = MD_ROOT / f"protein_control_{tag}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
