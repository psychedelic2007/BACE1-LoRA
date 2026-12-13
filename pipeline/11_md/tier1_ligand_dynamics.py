#!/usr/bin/env python
"""
Tier 1 ligand-dynamics analysis for the BACE1 generative-chemistry study.

Runs on the existing 50 ns production trajectories (8 ligands x 3 replicates).
No new simulation. Produces, per replicate:

  1. Per-residue contact persistence   fraction of post-equilibration frames in
                                       which a protein residue has a heavy atom
                                       within CONTACT_CUTOFF of a ligand heavy atom
  2. Ligand-protein hydrogen bonds     per-pair occupancy, mean lifetime, event count,
                                       with the catalytic dyad reported separately
  3. Dyad survival                     time to first sustained loss of dyad contact,
                                       derived from the existing mindist_dyad.xvg
  4. Buried ligand SASA                1 - SASA(ligand in complex) / SASA(ligand alone)
  5. Ligand internal RMSD              RMSD of the ligand to its docked conformer after
                                       superposition onto itself, i.e. conformational
                                       change with rigid-body motion removed

Item 5 is the discriminating measurement for the mechanism claim: if the ligand is
internally rigid while its position drifts, then RMSD-from-docked-pose is rigid-body
displacement and its correlation with dyad distance is close to definitional.

Conventions follow aggregate_md_analysis.py: first EQUIL_NS discarded, pose loss
assessed at POSE_LOSS_AT.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- config

MD_ROOT = Path(__file__).resolve().parent
SYSTEMS = MD_ROOT / "systems"
RECEPTOR_PDB = MD_ROOT / "prep" / "receptor_hdd.pdb"
OUTDIR = MD_ROOT / os.environ.get("TIER1_OUTDIR", "analysis_tier1")

# Which per-replicate trajectory to analyse. The 50 ns runs are prod.xtc; the
# 100 ns runs are prod_full.xtc (prod.xtc + prod.part*.xtc joined by
# assemble_100ns.sh). OUTDIR and the repaired-trajectory scratch are keyed off
# this so a 100 ns run can never silently reuse the 50 ns cache.
TRAJ_NAME = os.environ.get("TIER1_TRAJ", "prod.xtc")
_TAG = Path(TRAJ_NAME).stem

SCRATCH = Path(
    os.environ.get(
        "TIER1_SCRATCH",
        "/tmp/claude-1000/-home-satyam-Downloads-IP-bace1/"
        "fe790c7e-10a9-4e9c-a4a6-f65ab44f9598/scratchpad/tier1",
    )
) / _TAG

GMX = "/usr/local/gromacs/bin/gmx"
GMXRC = "/usr/local/gromacs/bin/GMXRC"

ARMS = {
    "lora_0040": "adapted",
    "lora_0117": "adapted",
    "lora_0342": "adapted",
    "pre_0080": "unadapted",
    "pre_0385": "unadapted",
    "pre_0452": "unadapted",
    "atabecestat": "reference",
    "lanabecestat": "reference",
    "verubecestat": "reference",
    "elenbecestat": "reference",
}
REPLICATES = (1, 2, 3)

# shared MD conventions
EQUIL_NS = 10.0            # discarded from the start of each trajectory
PRIMARY_CUTOFF = 3.0       # A, primary dyad-contact cutoff (headline occupancy)
POSE_LOSS_AT = 3.5         # A, dyad distance defining pose loss
SUSTAINED_NS = 1.0         # a loss must persist this long to count as an event

# tier 1 specific
CONTACT_CUTOFF = 4.0       # A, heavy-atom contact
CONTACT_REPORT_MIN = 0.10  # only tabulate residues reaching this persistence somewhere
HB_DA_CUTOFF = 3.5         # A, donor-acceptor heavy atom distance
HB_DHA_ANGLE = 150.0       # degrees
DYAD_RESIDS = (34, 222)    # tleap numbering -> Asp32 (ASH) / Asp228 (ASP)

# Hydrogen mass repartitioning was applied when these systems were built, so every
# hydrogen carries 3.024 amu and the heavy atom it is bonded to is correspondingly
# lighter (backbone N = 11.99, CA = 9.99). Element identity therefore CANNOT be
# recovered from mass. Hydrogens are identified by the uniform HMR mass and all other
# elements from the force-field atom type, which was validated against PDB atom
# naming for the protein (H 2894, N 494, O 562 by both routes).
HMR_H_MASS = 3.024


def is_hydrogen(mass: float) -> bool:
    return abs(mass - HMR_H_MASS) < 0.05 or mass < 2.0


def element_of(atom) -> str:
    if is_hydrogen(float(atom.mass)):
        return "H"
    t = str(atom.type).lstrip("0123456789")
    tl = t.lower()
    if tl in ("cl", "br"):
        return tl.capitalize()
    return t[0].upper() if t else "X"


# ----------------------------------------------------------------- residue numbering

def build_resid_map() -> dict[int, dict[str, str]]:
    """tleap sequential resid (1-based) -> {pdb number, residue name}.

    tleap renumbers the receptor sequentially, so the Nth residue in the
    structure handed to tleap is tleap residue N. Verified by the dyad:
    tleap 34 -> PDB 32 (ASH) and tleap 222 -> PDB 228 (ASP).
    """
    seen: list[tuple[tuple[str, str], str]] = []
    with RECEPTOR_PDB.open() as fh:
        for ln in fh:
            if ln.startswith(("ATOM", "HETATM")):
                key = (ln[21], ln[22:27].strip())
                if not seen or seen[-1][0] != key:
                    seen.append((key, ln[17:20].strip()))
    out = {}
    for i, (key, resname) in enumerate(seen, start=1):
        out[i] = {"pdb_resnum": key[1], "chain": key[0] or "A", "resname": resname}
    # fail loudly if the mapping assumption ever breaks
    assert out[34]["pdb_resnum"] == "32", out[34]
    assert out[222]["pdb_resnum"] == "228", out[222]
    return out


def label(resid: int, rmap) -> str:
    info = rmap.get(resid)
    if not info:
        return f"res{resid}"
    three = info["resname"]
    one = {
        "ALA": "Ala", "ARG": "Arg", "ASN": "Asn", "ASP": "Asp", "ASH": "Asp",
        "CYS": "Cys", "CYX": "Cys", "GLN": "Gln", "GLU": "Glu", "GLH": "Glu",
        "GLY": "Gly", "HIS": "His", "HID": "His", "HIE": "His", "HIP": "His",
        "ILE": "Ile", "LEU": "Leu", "LYS": "Lys", "MET": "Met", "PHE": "Phe",
        "PRO": "Pro", "SER": "Ser", "THR": "Thr", "TRP": "Trp", "TYR": "Tyr",
        "VAL": "Val",
    }.get(three, three.capitalize())
    return f"{one}{info['pdb_resnum']}"


# ------------------------------------------------------------------------ gmx helpers

def run_gmx(args: list[str], stdin: str = "", cwd: Path | None = None) -> None:
    cmd = f'source {GMXRC} >/dev/null 2>&1 && {GMX} ' + " ".join(
        f"'{a}'" if (" " in a or '"' in a) else a for a in args
    )
    proc = subprocess.run(
        ["bash", "-c", cmd],
        input=stdin,
        text=True,
        capture_output=True,
        cwd=str(cwd) if cwd else None,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"gmx {args[0]} failed (exit {proc.returncode})\n{proc.stderr[-2500:]}"
        )


def read_xvg(path: Path) -> np.ndarray:
    rows = []
    with path.open() as fh:
        for ln in fh:
            if ln.startswith(("#", "@")):
                continue
            parts = ln.split()
            if parts:
                rows.append([float(p) for p in parts])
    return np.asarray(rows, dtype=float)


# -------------------------------------------------------------------------- per run

def repaired_traj(system: str, rep: int, force: bool = False) -> Path:
    """PBC-repaired, water-stripped trajectory (protein + ligand + ions)."""
    rundir = SYSTEMS / system / f"run{rep}"
    out = SCRATCH / "repaired" / f"{system}_run{rep}.xtc"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force and out.stat().st_size > 0:
        return out
    run_gmx(
        [
            "trjconv",
            "-f", str(rundir / TRAJ_NAME),
            "-s", str(rundir / "prod.tpr"),
            "-n", str(rundir / "analysis" / "base.ndx"),
            "-pbc", "mol", "-ur", "compact", "-center",
            "-o", str(out),
        ],
        stdin="Protein\nnon-Water\n",
    )
    return out


def contact_persistence(universe, start_frame: int, rmap) -> dict:
    """Fraction of frames each protein residue contacts the ligand."""
    from MDAnalysis.lib.distances import capped_distance

    lig = universe.select_atoms("resname MOL")
    prot = universe.select_atoms("protein")
    lig_heavy = lig[[element_of(a) != "H" for a in lig]]
    prot_heavy = prot[[element_of(a) != "H" for a in prot]]
    # atom -> residue index lookup for the heavy-atom subset
    resids = prot_heavy.resids
    uniq = np.unique(resids)
    counts = np.zeros(uniq.size, dtype=np.int64)
    slot = {r: i for i, r in enumerate(uniq)}
    slot_of_atom = np.array([slot[r] for r in resids])

    n = 0
    for ts in universe.trajectory[start_frame:]:
        pairs = capped_distance(
            lig_heavy.positions,
            prot_heavy.positions,
            max_cutoff=CONTACT_CUTOFF,
            box=ts.dimensions,
            return_distances=False,
        )
        if len(pairs):
            touched = np.unique(slot_of_atom[pairs[:, 1]])
            counts[touched] += 1
        n += 1

    occ = counts / float(n)
    return {
        "n_frames": n,
        "cutoff_A": CONTACT_CUTOFF,
        "residues": {
            int(r): {"label": label(int(r), rmap), "persistence": round(float(o), 4)}
            for r, o in zip(uniq, occ)
            if o > 0.0
        },
    }


def _polar_selections(universe) -> tuple[str, str, str]:
    """Explicit donor / hydrogen / acceptor index selections.

    Built from masses and the bond graph in the TPR rather than from name
    heuristics, so the GAFF2 ligand is handled on the same footing as the
    protein.
    """
    # restrict to the two molecules of interest so that Na+ / Cl- (whose names would
    # otherwise look like nitrogen and chlorine) can never enter the selections
    ag = universe.select_atoms("protein or resname MOL")
    elems = {int(a.index): element_of(a) for a in ag}

    acc_idx = [i for i, e in elems.items() if e in ("N", "O")]
    acceptor_set = set(acc_idx)

    # polar hydrogens: H bonded to N or O
    polar_h, donors = [], set()
    for bond in ag.bonds:
        a, b = bond.atoms[0], bond.atoms[1]
        for h_atom, other in ((a, b), (b, a)):
            if elems.get(int(h_atom.index)) == "H" and int(other.index) in acceptor_set:
                polar_h.append(int(h_atom.index))
                donors.add(int(other.index))

    def as_sel(indices) -> str:
        idx = sorted(set(int(i) for i in indices))
        return "index " + " ".join(str(i) for i in idx) if idx else "index -1"

    return as_sel(donors), as_sel(polar_h), as_sel(acc_idx)


def hydrogen_bonds(universe, start_frame: int, rmap) -> dict:
    """Intermolecular ligand-protein H-bonds with occupancy and lifetimes."""
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis

    donors_sel, hyd_sel, acc_sel = _polar_selections(universe)
    hba = HydrogenBondAnalysis(
        universe,
        donors_sel=donors_sel,
        hydrogens_sel=hyd_sel,
        acceptors_sel=acc_sel,
        d_a_cutoff=HB_DA_CUTOFF,
        d_h_a_angle_cutoff=HB_DHA_ANGLE,
        between=["resname MOL", "protein"],
        update_selections=False,
    )
    hba.run(start=start_frame)

    res = hba.results.hbonds
    frames_used = int(universe.trajectory.n_frames - start_frame)
    dt_ns = float(universe.trajectory.dt) / 1000.0

    if res is None or len(res) == 0:
        return {
            "n_frames": frames_used, "dt_ns": dt_ns,
            "d_a_cutoff_A": HB_DA_CUTOFF, "dha_angle_cutoff_deg": HB_DHA_ANGLE,
            "pairs": [], "mean_hbonds_per_frame": 0.0,
            "dyad_occupancy": 0.0, "any_hbond_occupancy": 0.0,
            "n_distinct_pairs": 0,
        }

    frame_ids = res[:, 0].astype(int)
    donor_ix = res[:, 1].astype(int)
    acc_ix = res[:, 3].astype(int)
    # group by (donor atom, acceptor atom)
    pairs: dict[tuple[int, int], list[int]] = {}
    for f, d, a in zip(frame_ids, donor_ix, acc_ix):
        pairs.setdefault((int(d), int(a)), []).append(int(f))

    atoms = universe.atoms
    out_pairs = []
    dyad_frames: set[int] = set()
    for (d, a), fl in pairs.items():
        da, aa = atoms[d], atoms[a]
        # which side is the ligand
        lig_side = "donor" if da.resname == "MOL" else "acceptor"
        prot_atom = aa if lig_side == "donor" else da
        lig_atom = da if lig_side == "donor" else aa
        prot_resid = int(prot_atom.resid)

        present = np.zeros(frames_used, dtype=bool)
        for f in fl:
            k = f - start_frame
            if 0 <= k < frames_used:
                present[k] = True
        # contiguous runs -> lifetimes
        padded = np.concatenate(([False], present, [False]))
        edges = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        lengths = (ends - starts) * dt_ns

        if prot_resid in DYAD_RESIDS:
            dyad_frames.update(np.flatnonzero(present).tolist())

        out_pairs.append({
            "ligand_atom": str(lig_atom.name),
            "protein_atom": str(prot_atom.name),
            "protein_resid": prot_resid,
            "protein_label": label(prot_resid, rmap),
            "ligand_role": lig_side,
            "is_dyad": prot_resid in DYAD_RESIDS,
            "occupancy": round(float(present.sum()) / frames_used, 4),
            "n_events": int(len(lengths)),
            "mean_lifetime_ns": round(float(lengths.mean()), 4) if lengths.size else 0.0,
            "max_lifetime_ns": round(float(lengths.max()), 4) if lengths.size else 0.0,
        })

    out_pairs.sort(key=lambda p: -p["occupancy"])

    # per-frame totals
    per_frame = np.zeros(frames_used, dtype=np.int64)
    for f in frame_ids:
        k = f - start_frame
        if 0 <= k < frames_used:
            per_frame[k] += 1
    any_frames = np.flatnonzero(per_frame > 0)

    return {
        "n_frames": frames_used, "dt_ns": dt_ns,
        "d_a_cutoff_A": HB_DA_CUTOFF, "dha_angle_cutoff_deg": HB_DHA_ANGLE,
        "mean_hbonds_per_frame": round(float(per_frame.mean()), 4),
        "any_hbond_occupancy": round(len(any_frames) / frames_used, 4),
        "dyad_occupancy": round(len(dyad_frames) / frames_used, 4),
        "n_distinct_pairs": len(out_pairs),
        "pairs": out_pairs[:40],
    }


def buried_sasa(system: str, rep: int, rep_xtc: Path, tpr: Path, start_ps: float) -> dict:
    """1 - SASA(ligand in complex) / SASA(ligand alone, same conformer)."""
    work = SCRATCH / "sasa" / f"{system}_run{rep}"
    work.mkdir(parents=True, exist_ok=True)
    cplx, free = work / "cplx.xvg", work / "free.xvg"
    if not cplx.exists():
        run_gmx([
            "sasa", "-f", str(rep_xtc), "-s", str(tpr),
            "-surface", 'group "Protein" or group "MOL"',
            "-output", 'group "MOL"',
            "-b", str(start_ps), "-o", str(cplx),
        ])
    if not free.exists():
        run_gmx([
            "sasa", "-f", str(rep_xtc), "-s", str(tpr),
            "-surface", 'group "MOL"', "-output", 'group "MOL"',
            "-b", str(start_ps), "-o", str(free),
        ])
    c, f = read_xvg(cplx), read_xvg(free)
    n = min(len(c), len(f))
    frac = 1.0 - (c[:n, 2] / f[:n, 2])
    return {
        "n_frames": int(n),
        "buried_fraction_mean": round(float(frac.mean()), 4),
        "buried_fraction_sd": round(float(frac.std(ddof=1)), 4),
        "buried_fraction_min": round(float(frac.min()), 4),
        "sasa_complex_nm2_mean": round(float(c[:n, 2].mean()), 4),
        "sasa_free_nm2_mean": round(float(f[:n, 2].mean()), 4),
    }


def ligand_internal_rmsd(system: str, rep: int, rep_xtc: Path, tpr: Path,
                         start_ps: float) -> dict:
    """Ligand RMSD to the docked conformer after superposition onto itself."""
    work = SCRATCH / "ligrms" / f"{system}_run{rep}"
    work.mkdir(parents=True, exist_ok=True)
    out = work / "internal.xvg"
    if not out.exists():
        run_gmx([
            "rms", "-f", str(rep_xtc), "-s", str(tpr),
            "-fit", "rot+trans", "-b", str(start_ps), "-o", str(out),
        ], stdin="MOL\nMOL\n")
    d = read_xvg(out)
    vals = d[:, 1] * 10.0  # nm -> A
    return {
        "n_frames": int(len(vals)),
        "internal_rmsd_A_mean": round(float(vals.mean()), 4),
        "internal_rmsd_A_sd": round(float(vals.std(ddof=1)), 4),
        "internal_rmsd_A_max": round(float(vals.max()), 4),
    }


def dyad_survival(system: str, rep: int) -> dict:
    """Time to first sustained loss of dyad contact, from the mindist series.

    This reads a PRECOMPUTED xvg rather than the trajectory, so the filename
    must be keyed to TRAJ_NAME. The 50 ns file (mindist_dyad.xvg, written by
    analyse_trajectory.py) would otherwise be reused verbatim for a 100 ns
    analysis and silently report 50 ns occupancies. regen_mindist.py writes the
    tagged files; the untagged name is kept for TRAJ_NAME=prod.xtc so the
    published 50 ns numbers stay reproducible.
    """
    adir = SYSTEMS / system / f"run{rep}" / "analysis"
    path = adir / ("mindist_dyad.xvg" if _TAG == "prod"
                   else f"mindist_dyad_{_TAG}.xvg")
    if not path.exists():
        raise SystemExit(
            f"{path} is missing - run regen_mindist.py for TRAJ_NAME={TRAJ_NAME} "
            f"before analysing {system}/run{rep}")
    d = read_xvg(path)
    t_ns, dist_A = d[:, 0], d[:, 1] * 10.0
    dt_ns = float(np.median(np.diff(t_ns)))
    need = max(1, int(round(SUSTAINED_NS / dt_ns)))

    lost = dist_A > POSE_LOSS_AT
    padded = np.concatenate(([False], lost, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    runs = [(s, e) for s, e in zip(starts, ends) if (e - s) >= need]

    post = t_ns >= EQUIL_NS
    return {
        "dt_ns": dt_ns,
        "sustained_ns": SUSTAINED_NS,
        "threshold_A": POSE_LOSS_AT,
        # headline occupancy uses the 3.0 A primary cutoff, matching
        # aggregate_md_analysis.py; the 3.5 A figure is the pose-loss criterion
        "occupancy_primary_pct": round(
            float((dist_A[post] <= PRIMARY_CUTOFF).mean() * 100), 3),
        "primary_cutoff_A": PRIMARY_CUTOFF,
        "occupancy_post_equil": round(float((dist_A[post] <= POSE_LOSS_AT).mean() * 100), 3),
        "n_loss_events": len(runs),
        "time_to_first_loss_ns": round(float(t_ns[runs[0][0]]), 3) if runs else None,
        "longest_loss_ns": round(float(max((e - s) * dt_ns for s, e in runs)), 3) if runs else 0.0,
        "lost_at_end": bool(lost[-need:].all()),
        "window_10_30_occ": round(
            float((dist_A[(t_ns >= 10) & (t_ns < 30)] <= POSE_LOSS_AT).mean() * 100), 3),
        "window_30_50_occ": round(
            float((dist_A[(t_ns >= 30) & (t_ns <= 50)] <= POSE_LOSS_AT).mean() * 100), 3),
        # Stationarity over the whole post-equilibration span, whatever its
        # length: four equal quarters. At 50 ns these are 10-32.5-55... etc.,
        # at 100 ns 10-32.5-55-77.5-100. The two fixed windows above are kept
        # unchanged so the published 50 ns values remain reproducible.
        "quartile_occ": _quartile_occupancy(dist_A, t_ns, post),
    }


def _quartile_occupancy(dist_A, t_ns, post) -> list:
    """Occupancy (POSE_LOSS_AT cutoff) in each quarter of the post-equil span."""
    tp = t_ns[post]
    if tp.size == 0:
        return []
    lo, hi = float(tp[0]), float(tp[-1])
    edges = [lo + (hi - lo) * i / 4.0 for i in range(5)]
    out = []
    for i in range(4):
        a, b = edges[i], edges[i + 1]
        sel = (t_ns >= a) & (t_ns <= b) if i == 3 else (t_ns >= a) & (t_ns < b)
        if not sel.any():
            out.append(None)
            continue
        out.append({
            "from_ns": round(a, 2), "to_ns": round(b, 2),
            "occ_pct": round(float((dist_A[sel] <= POSE_LOSS_AT).mean() * 100), 3),
            "occ_primary_pct": round(float((dist_A[sel] <= PRIMARY_CUTOFF).mean() * 100), 3),
        })
    return out


def analyse_run(system: str, rep: int, rmap) -> dict:
    import MDAnalysis as mda

    rundir = SYSTEMS / system / f"run{rep}"
    tpr = rundir / "analysis" / "nonwater.tpr"
    rep_xtc = repaired_traj(system, rep)

    u = mda.Universe(str(tpr), str(rep_xtc))
    dt_ps = float(u.trajectory.dt)
    start_frame = int(round(EQUIL_NS * 1000.0 / dt_ps))
    start_ps = EQUIL_NS * 1000.0

    print(f"    contacts ({u.trajectory.n_frames - start_frame} frames)", flush=True)
    contacts = contact_persistence(u, start_frame, rmap)
    print("    hydrogen bonds", flush=True)
    hb = hydrogen_bonds(u, start_frame, rmap)
    print("    buried SASA", flush=True)
    sasa = buried_sasa(system, rep, rep_xtc, tpr, start_ps)
    print("    ligand internal RMSD", flush=True)
    internal = ligand_internal_rmsd(system, rep, rep_xtc, tpr, start_ps)
    print("    dyad survival", flush=True)
    surv = dyad_survival(system, rep)

    return {
        "system": system, "arm": ARMS[system], "replicate": rep,
        # Stamped so the cache can tell a 50 ns record from a 100 ns one. Without
        # this, a per-replicate json written from prod.xtc is indistinguishable
        # from one written from prod_full.xtc and is silently reused.
        "traj": TRAJ_NAME,
        "equil_ns": EQUIL_NS, "dt_ps": dt_ps,
        "contacts": contacts, "hbonds": hb, "buried_sasa": sasa,
        "ligand_internal_rmsd": internal, "dyad_survival": surv,
    }


# ------------------------------------------------------------------------------ main

def main() -> int:
    only = sys.argv[1:] or None
    OUTDIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    rmap = build_resid_map()

    targets = [s for s in ARMS if not only or s in only]
    results = []
    for system in targets:
        for rep in REPLICATES:
            tag = f"{system}/run{rep}"
            cache = OUTDIR / "per_replicate" / f"{system}_run{rep}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                cached = json.loads(cache.read_text())
                # A record with no "traj" key predates the stamp, so it cannot be
                # trusted to match TRAJ_NAME; recompute rather than assume.
                if cached.get("traj") == TRAJ_NAME:
                    print(f"[cached] {tag}", flush=True)
                    results.append(cached)
                    continue
                print(f"[stale] {tag}: cached traj={cached.get('traj')!r} "
                      f"!= {TRAJ_NAME!r}, recomputing", flush=True)
            print(f"[run] {tag}", flush=True)
            rec = analyse_run(system, rep, rmap)
            cache.write_text(json.dumps(rec, indent=2))
            results.append(rec)

    (OUTDIR / "tier1_all_replicates.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {len(results)} replicate records -> {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
