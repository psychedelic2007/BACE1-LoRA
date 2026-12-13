#!/usr/bin/env python3
"""Plot any 100 ns trajectory metric for a chosen ligand, and save PNG + SVG.

    python plot_ligand.py -l lora_0040
    python plot_ligand.py -l lora_0040 -m rmsd_ligand rg sasa hbond
    python plot_ligand.py -l lora_0040 --heatmap
    python plot_ligand.py -l all -m cavity_rmsd cavity_rg
    python plot_ligand.py --compare -m rg          # all eight ligands, one axes

WHAT IT DOES
  - reads the .xvg files that already exist for the 100 ns trajectories
  - runs GROMACS to make the ones that do not (radius of gyration, SASA,
    hydrogen-bond counts, binding-cavity RMSD and Rg) and caches them, so the
    second run of the same plot is instant
  - draws one figure per metric, all three replicates on the same axes
  - writes <ligand>_<metric>.png and .svg into ./plots

Generated files are written next to the published ones with a _prod_full tag,
so the 50 ns analysis files are never touched or silently reused.

TO CHANGE HOW THE PLOTS LOOK, edit STYLE and the small plot_* functions near
the bottom. Nothing else in the file needs to be understood to restyle a
figure: the data loading and the GROMACS calls are kept separate from the
drawing on purpose.

METRICS
  rmsd_protein  backbone RMSD of the receptor            (existing xvg)
  rmsd_ligand   ligand RMSD after fitting on protein     (existing xvg)
  rmsf          per-residue backbone RMSF, 10-100 ns     (existing xvg)
  mindist       minimum ligand-to-dyad distance          (existing xvg)
  rg            ligand radius of gyration                (generated)
  sasa          solvent-accessible surface of the ligand (generated)
  hbond         ligand-protein hydrogen bonds per frame  (generated)
  cavity_rmsd   RMSD of the binding cavity               (generated)
  cavity_rg     radius of gyration of the binding cavity (generated)

  --heatmap     per-residue hydrogen bonding to Asp32, Asp228, Tyr71 and Thr72
                over the trajectory, as a residue x time heat map

THE CAVITY is defined once per system from the simulation's own starting
structure: every protein residue with an atom within CAVITY_CUT_NM of the
ligand. It is written to analysis/cavity.ndx so the definition can be
inspected, and it is per-system because the ligands differ in size.

RESIDUE NUMBERING is the tleap topology index, which in this region is
PDB + 2 (34 = Asp32, 222 = Asp228, 73 = Tyr71, 74 = Thr72). Both labels are
shown wherever a residue is named.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- settings
MD_ROOT = Path(__file__).resolve().parent
SYSTEMS = MD_ROOT / "systems"
GMX = "/usr/local/gromacs/bin/gmx"
OUTDIR = MD_ROOT / "plots"
SCRATCH = Path(os.environ.get(
    "TIER1_SCRATCH",
    "/tmp/claude-1000/-home-satyam-Downloads-IP-bace1/"
    "fe790c7e-10a9-4e9c-a4a6-f65ab44f9598/scratchpad/tier1"))

TRAJ = "prod_full.xtc"          # the 100 ns trajectory
REPS = (1, 2, 3)
EQUIL_NS = 10.0                 # shaded, and excluded from printed averages
CAVITY_CUT_NM = 0.6             # binding-cavity shell around the ligand

LIGANDS = ["lora_0040", "lora_0117", "lora_0342",
           "pre_0080", "pre_0385", "pre_0452",
           "atabecestat", "lanabecestat", "verubecestat", "elenbecestat"]
ARM = {**{l: "adapted" for l in LIGANDS[:3]},
       **{l: "unadapted" for l in LIGANDS[3:6]},
       **{l: "clinical" for l in LIGANDS[6:]}}

# topology index -> PDB label, for the hydrogen-bond heat map
SITE = {34: "Asp32", 222: "Asp228", 73: "Tyr71", 74: "Thr72"}

# ------------------------------------------------------------------ STYLE
# Everything cosmetic lives here. Change it and re-run; no other edits needed.
STYLE = dict(
    figsize=(5.2, 3.0),          # one metric, three replicates
    figsize_heat=(6.0, 2.6),
    dpi_png=400,
    font_size=9,
    font_family="DejaVu Sans",
    rep_colours=["#1B6CA8", "#D55E00", "#009E73"],   # replicate 1, 2, 3
    arm_colours={"adapted": "#D55E00", "unadapted": "#1B6CA8",
                 "clinical": "#009E73"},
    line_width=0.9,
    mean_line_width=1.6,
    mean_alpha=0.55,
    show_mean=True,              # bold replicate-mean line on top
    equil_shade="#E4E4E7",
    grid=True,
    heat_cmap="magma",           # try "viridis", "Blues", "rocket_r"
    ink="#1A1A1A",
    ink_soft="#52525B",
)


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": STYLE["font_size"],
        "font.family": "sans-serif",
        "font.sans-serif": [STYLE["font_family"]],
        "axes.labelsize": STYLE["font_size"] + 0.5,
        "axes.titlesize": STYLE["font_size"] + 1,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": "#8A8A93",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": STYLE["grid"],
        "grid.color": "#E4E4E7",
        "grid.linewidth": 0.6,
        "xtick.labelsize": STYLE["font_size"] - 1,
        "ytick.labelsize": STYLE["font_size"] - 1,
        "legend.frameon": False,
        "legend.fontsize": STYLE["font_size"] - 1,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": STYLE["dpi_png"],
        "svg.fonttype": "none",       # keep SVG text editable
        "pdf.fonttype": 42,
    })


# ------------------------------------------------------------- gmx helpers
def run_gmx(args: list[str], stdin: str = "") -> None:
    env = dict(os.environ, GMX_MAXBACKUP="-1")
    p = subprocess.run([GMX, *args], input=stdin, capture_output=True,
                       text=True, env=env)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-1500:])
        raise SystemExit(f"gmx {args[0]} failed (exit {p.returncode})")


def read_xvg(path: Path) -> np.ndarray:
    rows = [ln.split() for ln in path.read_text().splitlines()
            if ln[:1] not in ("#", "@", "")]
    return np.array(rows, float)


def groups(ndx: Path) -> dict[str, int]:
    """Group name -> index. The first of a duplicated name wins (analysis.ndx
    carries MOL twice; both are the same atoms)."""
    out: dict[str, int] = {}
    for i, name in enumerate(re.findall(r"\[\s*(.+?)\s*\]", ndx.read_text())):
        out.setdefault(name, i)
    return out


def n_groups(ndx: Path) -> int:
    """Total number of groups, duplicates included - so the index of a group
    appended to the end of a file is n_groups - 1. groups() cannot be used for
    this because it de-duplicates names."""
    return len(re.findall(r"\[\s*.+?\s*\]", ndx.read_text()))


def rundir(lig: str, rep: int) -> Path:
    return SYSTEMS / lig / f"run{rep}"


def repaired(lig: str, rep: int) -> Path:
    """PBC-repaired trajectory, shared with the other analysis scripts."""
    xtc = SCRATCH / Path(TRAJ).stem / "repaired" / f"{lig}_run{rep}.xtc"
    if not (xtc.exists() and xtc.stat().st_size > 0):
        rd = rundir(lig, rep)
        xtc.parent.mkdir(parents=True, exist_ok=True)
        print(f"    repairing PBC for {lig}/run{rep} (one-off, ~1 min)")
        run_gmx(["trjconv", "-f", str(rd / TRAJ), "-s", str(rd / "prod.tpr"),
                 "-n", str(rd / "analysis" / "base.ndx"), "-pbc", "mol",
                 "-ur", "compact", "-center", "-o", str(xtc)],
                stdin="Protein\nnon-Water\n")
    return xtc


def cavity_ndx(lig: str, rep: int) -> Path:
    """Index file holding the standard groups plus a Cavity group."""
    adir = rundir(lig, rep) / "analysis"
    out = adir / "cavity.ndx"
    if out.exists():
        return out
    sel = adir / "_cavity_only.ndx"
    run_gmx(["select", "-s", str(adir / "nonwater.tpr"),
             "-select", f'same residue as (group "Protein" and '
                        f'within {CAVITY_CUT_NM} of resname MOL)',
             "-on", str(sel)])
    text = sel.read_text()
    # give the group a usable name instead of the selection expression
    text = re.sub(r"\[.*?\]", "[ Cavity ]", text, count=1)
    out.write_text((adir / "analysis.ndx").read_text() + text)
    sel.unlink()
    n = len(text.split()) - 2
    print(f"    cavity group for {lig}/run{rep}: {n} atoms within "
          f"{CAVITY_CUT_NM * 10:.0f} A of the ligand  ->  {out.name}")
    return out


# --------------------------------------------------------------- metrics
# name -> (filename stem, how to make it, axis label, column, unit scale)
def make_rg(lig, rep, out):
    adir = rundir(lig, rep) / "analysis"
    g = groups(adir / "analysis.ndx")
    run_gmx(["gyrate", "-s", str(adir / "nonwater.tpr"),
             "-f", str(repaired(lig, rep)), "-n", str(adir / "analysis.ndx"),
             "-o", str(out)], stdin=f"{g['MOL']}\n")


def make_sasa(lig, rep, out):
    adir = rundir(lig, rep) / "analysis"
    g = groups(adir / "analysis.ndx")
    run_gmx(["sasa", "-s", str(adir / "nonwater.tpr"),
             "-f", str(repaired(lig, rep)), "-n", str(adir / "analysis.ndx"),
             "-surface", f"group {g['MOL']}", "-o", str(out)])


def make_hbond(lig, rep, out):
    adir = rundir(lig, rep) / "analysis"
    g = groups(adir / "analysis.ndx")
    run_gmx(["hbond", "-s", str(adir / "nonwater.tpr"),
             "-f", str(repaired(lig, rep)), "-n", str(adir / "analysis.ndx"),
             "-num", str(out)], stdin=f"{g['MOL']}\n{g['Protein']}\n")


def make_cavity_rmsd(lig, rep, out):
    adir = rundir(lig, rep) / "analysis"
    ndx = cavity_ndx(lig, rep)
    g = groups(ndx)
    run_gmx(["rms", "-s", str(adir / "nonwater.tpr"),
             "-f", str(repaired(lig, rep)), "-n", str(ndx),
             "-o", str(out), "-tu", "ns"],
            stdin=f"{g['Backbone']}\n{g['Cavity']}\n")


def make_cavity_rg(lig, rep, out):
    adir = rundir(lig, rep) / "analysis"
    ndx = cavity_ndx(lig, rep)
    g = groups(ndx)
    run_gmx(["gyrate", "-s", str(adir / "nonwater.tpr"),
             "-f", str(repaired(lig, rep)), "-n", str(ndx), "-o", str(out)],
            stdin=f"{g['Cavity']}\n")


# key: (xvg stem, builder or None if it already exists, y label, column,
#       multiply y by, x is time?)
METRICS = {
    "rmsd_protein": ("rmsd_backbone_prod_full", None,
                     "Backbone RMSD (Å)", 1, 10.0, True),
    "rmsd_ligand":  ("rmsd_ligand_prod_full", None,
                     "Ligand RMSD (Å)", 1, 10.0, True),
    "rmsf":         ("rmsf_residue_prod_full", None,
                     "Backbone RMSF (Å)", 1, 10.0, False),
    "mindist":      ("mindist_dyad_prod_full", None,
                     "Minimum ligand–dyad distance (Å)", 1, 10.0, True),
    "rg":           ("rg_ligand_prod_full", make_rg,
                     "Ligand radius of gyration (Å)", 1, 10.0, True),
    "sasa":         ("sasa_ligand_prod_full", make_sasa,
                     "Ligand SASA (nm²)", 1, 1.0, True),
    "hbond":        ("hbond_protein_prod_full", make_hbond,
                     "Ligand–protein hydrogen bonds", 1, 1.0, True),
    "cavity_rmsd":  ("rmsd_cavity_prod_full", make_cavity_rmsd,
                     "Binding-cavity RMSD (Å)", 1, 10.0, True),
    "cavity_rg":    ("rg_cavity_prod_full", make_cavity_rg,
                     "Binding-cavity R$_g$ (Å)", 1, 10.0, True),
}
TIME_IN_PS = {"rg", "sasa", "hbond", "cavity_rg", "mindist"}   # x axis needs /1000


def series(lig: str, rep: int, metric: str, force=False) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) for one replicate, generating the xvg if it is not there yet."""
    stem, builder, _, col, scale, _ = METRICS[metric]
    path = rundir(lig, rep) / "analysis" / f"{stem}.xvg"
    # --force only regenerates what this script can make; the published xvg
    # files are inputs, not outputs, and are never rewritten here
    if (force and builder is not None) or not path.exists():
        if builder is None:
            raise SystemExit(f"{path} is missing and cannot be generated here")
        print(f"    generating {metric} for {lig}/run{rep}")
        builder(lig, rep, path)
    m = read_xvg(path)
    x, y = m[:, 0], m[:, col] * scale
    if metric in TIME_IN_PS:
        x = x / 1000.0
    return x, y


# ------------------------------------------------------------- hbond heat
def hbond_residue_series(lig: str, rep: int, resid: int, dt_ps: int,
                         sidechain=True,
                         force=False) -> tuple[np.ndarray, np.ndarray]:
    """Hydrogen bonds between the ligand and one residue, against time.

    By default only the residue's side chain is considered, which is the part
    that forms the pharmacophore contact (the Asp carboxylates, the Tyr and Thr
    hydroxyls). Pass sidechain=False to count backbone hydrogen bonds too.

    NOTE ON COMPARING WITH THE PAPER. These counts come from `gmx hbond`
    (0.35 nm donor-acceptor, 30 deg hydrogen-donor-acceptor). The dyad
    hydrogen-bond occupancies reported in the manuscript were computed with
    MDAnalysis against the carboxyl oxygens only, and the two implementations
    do not return the same number - for lora_0040 replicate 1, this route gives
    0.96 at Asp228 where the published dyad figure is 0.77. Read this heat map
    for where and when hydrogen bonding happens, not as the reported statistic.
    """
    adir = rundir(lig, rep) / "analysis"
    tag = "sc" if sidechain else "all"
    out = adir / f"hbond_res{resid}_{tag}_dt{dt_ps}_prod_full.xvg"
    if force or not out.exists():
        sel = adir / f"_res{resid}.ndx"
        expr = (f"resnr {resid} and not name N CA C O H HA" if sidechain
                else f"resnr {resid}")
        run_gmx(["select", "-s", str(adir / "nonwater.tpr"),
                 "-select", expr, "-on", str(sel)])
        comb = adir / f"_comb{resid}.ndx"
        comb.write_text((adir / "analysis.ndx").read_text() + sel.read_text())
        g = groups(comb)
        print(f"    hydrogen bonds {lig}/run{rep} ↔ residue {resid}")
        run_gmx(["hbond", "-s", str(adir / "nonwater.tpr"),
                 "-f", str(repaired(lig, rep)), "-n", str(comb),
                 "-num", str(out), "-dt", str(dt_ps)],
                stdin=f"{g['MOL']}\n{n_groups(comb) - 1}\n")
        sel.unlink(missing_ok=True)
        comb.unlink(missing_ok=True)
    m = read_xvg(out)
    return m[:, 0] / 1000.0, m[:, 1]


# ------------------------------------------------------------------ plots
def save(fig, stem: str, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {stem}.png / {stem}.svg")


def plot_metric(lig: str, metric: str, reps, outdir: Path, force=False) -> None:
    """One metric, one ligand, all replicates. Edit freely."""
    _, _, ylabel, _, _, is_time = METRICS[metric]
    fig, ax = plt.subplots(figsize=STYLE["figsize"])

    if is_time:
        ax.axvspan(0, EQUIL_NS, color=STYLE["equil_shade"], lw=0, zorder=0)

    stack, post = [], []
    for k, rep in enumerate(reps):
        x, y = series(lig, rep, metric, force=force)
        ax.plot(x, y, lw=STYLE["line_width"],
                color=STYLE["rep_colours"][k % len(STYLE["rep_colours"])],
                alpha=0.85, label=f"replicate {rep}", zorder=3)
        stack.append((x, y))
        post.append(y[x >= EQUIL_NS] if is_time else y)

    if STYLE["show_mean"] and len({len(y) for _, y in stack}) == 1:
        xm = stack[0][0]
        ym = np.mean([y for _, y in stack], axis=0)
        ax.plot(xm, ym, lw=STYLE["mean_line_width"], color=STYLE["ink"],
                alpha=STYLE["mean_alpha"], label="mean", zorder=5)

    ax.set_xlabel("Time (ns)" if is_time else "Residue (topology index)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{lig}  —  {metric.replace('_', ' ')}", color=
                 STYLE["arm_colours"][ARM[lig]])
    if is_time:
        ax.set_xlim(0, max(x.max() for x, _ in stack))
    ax.legend(ncol=2, loc="best")

    flat = np.concatenate(post)
    ax.text(0.995, 0.03, f"{EQUIL_NS:.0f}–100 ns mean "
            f"{flat.mean():.2f} ± {flat.std():.2f}" if is_time else "",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=STYLE["font_size"] - 2, color=STYLE["ink_soft"])
    save(fig, f"{lig}_{metric}", outdir)


def plot_compare(metric: str, ligands, reps, outdir: Path, force=False) -> None:
    """One metric, every ligand, replicate means, coloured by arm."""
    _, _, ylabel, _, _, is_time = METRICS[metric]
    fig, ax = plt.subplots(figsize=(STYLE["figsize"][0] + 1.0,
                                    STYLE["figsize"][1]))
    if is_time:
        ax.axvspan(0, EQUIL_NS, color=STYLE["equil_shade"], lw=0, zorder=0)

    ends = []
    for lig in ligands:
        ys, x = [], None
        for rep in reps:
            x, y = series(lig, rep, metric, force=force)
            ys.append(y)
        n = min(len(y) for y in ys)
        ym = np.mean([y[:n] for y in ys], axis=0)
        ax.plot(x[:n], ym, lw=1.5, color=STYLE["arm_colours"][ARM[lig]],
                alpha=0.9, zorder=3)
        ends.append((float(ym[-1]), lig, STYLE["arm_colours"][ARM[lig]],
                     float(x[n - 1])))

    # right-hand labels, nudged apart so ligands that finish at the same value
    # do not print on top of each other
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    ends.sort()
    ypos = [e[0] for e in ends]
    for i in range(1, len(ypos)):
        ypos[i] = max(ypos[i], ypos[i - 1] + gap)
    for (y_true, lig, col, xend), y in zip(ends, ypos):
        ax.annotate(lig, (xend, y), textcoords="offset points",
                    xytext=(5, 0), va="center", fontsize=6.8, color=col)
        if abs(y - y_true) > 0.2 * gap:
            ax.plot([xend, xend + 0.004 * xend], [y_true, y], color=col,
                    lw=0.6, alpha=0.8, clip_on=False, zorder=3)

    ax.set_xlabel("Time (ns)" if is_time else "Residue (topology index)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"all ligands — {metric.replace('_', ' ')} "
                 f"(mean of {len(reps)} replicates)", color=STYLE["ink"])
    save(fig, f"compare_{metric}", outdir)


def plot_hbond_heatmap(lig: str, reps, outdir: Path, bins: int, dt_ps: int,
                       per_replicate=False, sidechain=True, force=False) -> None:
    """Hydrogen bonding to the four catalytic-site residues over time.

    Each cell is the fraction of frames in that time bin carrying at least one
    hydrogen bond between the ligand and that residue.
    """
    resids = list(SITE)
    rows, labels = [], []
    tmax = 100.0

    for resid in resids:
        per_rep = []
        for rep in reps:
            t, n = hbond_residue_series(lig, rep, resid, dt_ps,
                                        sidechain=sidechain, force=force)
            tmax = max(tmax, float(t.max()))
            edges = np.linspace(0, t.max(), bins + 1)
            idx = np.clip(np.digitize(t, edges) - 1, 0, bins - 1)
            occ = np.array([(n[idx == b] > 0).mean() if (idx == b).any()
                            else np.nan for b in range(bins)])
            per_rep.append(occ)
        if per_replicate:
            for rep, occ in zip(reps, per_rep):
                rows.append(occ)
                labels.append(f"{SITE[resid]}  r{rep}")
        else:
            rows.append(np.nanmean(per_rep, axis=0))
            labels.append(f"{SITE[resid]}  ({resid})")

    M = np.vstack(rows)
    h = STYLE["figsize_heat"][1] * (1 + 0.45 * (len(rows) / 4 - 1))
    fig, ax = plt.subplots(figsize=(STYLE["figsize_heat"][0], h))
    im = ax.imshow(M, aspect="auto", cmap=STYLE["heat_cmap"], vmin=0, vmax=1,
                   extent=(0, tmax, len(rows) - 0.5, -0.5),
                   interpolation="nearest")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Time (ns)")
    ax.set_title(f"{lig}  —  hydrogen bonding at the catalytic site",
                 color=STYLE["arm_colours"][ARM[lig]])
    ax.grid(False)
    ax.axvline(EQUIL_NS, color="white", lw=1.0, ls=(0, (3, 2)))
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("fraction of frames H-bonded", fontsize=STYLE["font_size"] - 1)
    cb.outline.set_visible(False)
    save(fig, f"{lig}_hbond_heatmap", outdir)

    print(f"    occupancy over {EQUIL_NS:.0f}-100 ns:")
    for lab, row in zip(labels, M):
        keep = row[int(bins * EQUIL_NS / tmax):]
        print(f"      {lab:18s} {np.nanmean(keep):.3f}")


# -------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-l", "--ligand", default="lora_0040",
                    help="ligand name, or 'all'")
    ap.add_argument("-m", "--metrics", nargs="+", default=["rmsd_ligand"],
                    choices=list(METRICS) + ["all"],
                    help="which metrics to plot")
    ap.add_argument("--heatmap", action="store_true",
                    help="also draw the catalytic-site hydrogen-bond heat map")
    ap.add_argument("--compare", action="store_true",
                    help="one axes per metric with every ligand on it")
    ap.add_argument("--reps", nargs="+", type=int, default=list(REPS))
    ap.add_argument("--bins", type=int, default=50,
                    help="time bins in the heat map (50 = 2 ns per bin)")
    ap.add_argument("--dt", type=int, default=200,
                    help="ps between frames used for the heat map "
                         "(200 is fast and smooth; 20 uses every frame)")
    ap.add_argument("--whole-residue", action="store_true",
                    help="count backbone hydrogen bonds too (default: side "
                         "chain only, which is what forms the pharmacophore)")
    ap.add_argument("--per-replicate", action="store_true",
                    help="heat map row per residue AND replicate")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--force", action="store_true",
                    help="regenerate cached .xvg files")
    a = ap.parse_args()

    apply_style()
    outdir = Path(a.outdir)
    ligands = LIGANDS if a.ligand == "all" else [a.ligand]
    for lig in ligands:
        if lig not in ARM:
            raise SystemExit(f"unknown ligand {lig!r}; choose from {LIGANDS}")
    metrics = list(METRICS) if "all" in a.metrics else a.metrics

    if a.compare:
        for metric in metrics:
            print(f"compare: {metric}")
            plot_compare(metric, LIGANDS, a.reps, outdir, force=a.force)
        return 0

    for lig in ligands:
        print(f"{lig} ({ARM[lig]})")
        for metric in metrics:
            plot_metric(lig, metric, a.reps, outdir, force=a.force)
        if a.heatmap:
            plot_hbond_heatmap(lig, a.reps, outdir, a.bins, a.dt,
                               per_replicate=a.per_replicate,
                               sidechain=not a.whole_residue, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
