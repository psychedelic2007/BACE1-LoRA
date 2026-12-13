#!/usr/bin/env python3
"""Joint principal component analysis of the receptor across all 30 runs.

Run with the MDAnalysis environment:
    $BACE1_ROOT/bace1_md/.venv_mdanalysis/bin/python prep_pca.py

Why one JOINT analysis rather than a PCA per ligand. Every system is the same
protein - BACE1, 377 C-alpha atoms, identical numbering - differing only in the
bound ligand. A separate PCA per system would give each its own axes, and
projections on different axes cannot be compared, so no statement about whether
the arms sample different receptor conformations would follow. Fitting one
covariance over all 30 trajectories puts every frame in the same subspace, and
the arms can then be read against each other.

What this can and cannot show. Extended Data Fig. 3 already reports that the
receptor is indistinguishable across arms (backbone RMSD 1.38/1.38/1.44 A,
P = 1.000; flap RMSF P = 0.400). If that holds, the landscapes here should
OVERLAP, and the panel is a control that places the effect in the ligands
rather than the receptor. It is not evidence of a difference and should not be
read as a result in its own right.

Protocol: C-alpha only; the first 10 ns of every replicate discarded, matching
the analysis window used everywhere else; every 5th retained frame; each frame
superposed (Kabsch, translation + rotation) on a single common reference, the
first retained frame of lora_0040 run 1, so all 30 runs share one frame of
reference; covariance over the pooled set; eigendecomposition.

Free energies are computed in the panel script, not here.

Writes data/pca_projection.csv and data/pca_variance.csv.
"""
from __future__ import annotations

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")


import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import MDAnalysis as mda  # noqa: E402

HERE = Path(__file__).resolve().parent
MD = HERE.parent.parent / "bace1_md"
OUT = HERE / "data"

SYSTEMS = {
    "lora_0040": "adapted", "lora_0117": "adapted", "lora_0342": "adapted",
    "pre_0080": "unadapted", "pre_0385": "unadapted", "pre_0452": "unadapted",
    "atabecestat": "clinical", "lanabecestat": "clinical",
    "verubecestat": "clinical", "elenbecestat": "clinical",
}
REPS = (1, 2, 3)
EQUIL_FRAMES = 500          # 10 ns at 20 ps/frame
STRIDE = 5
SEL = "protein and name CA"
N_PC = 10


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rotate P onto Q (both already centred); returns the rotated P."""
    V, S, Wt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    return P @ (V @ D @ Wt)


def load(system: str, rep: int, ref: np.ndarray | None):
    top = MD / "systems" / system / f"run{rep}" / "prod.gro"
    trj = MD / "systems" / system / f"run{rep}" / "prod_full.xtc"
    u = mda.Universe(str(top), str(trj))
    ca = u.select_atoms(SEL)
    frames, times = [], []
    for ts in u.trajectory[EQUIL_FRAMES::STRIDE]:
        x = ca.positions.astype(np.float64)
        x -= x.mean(0)
        frames.append(x)
        times.append(ts.time / 1000.0)        # ps -> ns
    arr = np.asarray(frames)
    if ref is None:
        ref = arr[0]
    arr = np.asarray([kabsch(f, ref) for f in arr])
    return arr.reshape(len(arr), -1), np.asarray(times), ref


def main() -> int:
    ref = None
    blocks, meta = [], []
    for system, arm in SYSTEMS.items():
        for rep in REPS:
            X, t, ref = load(system, rep, ref)
            blocks.append(X)
            meta += [(system, arm, rep, tt) for tt in t]
            print(f"  {system:14s} run{rep}  {X.shape[0]:5d} frames",
                  flush=True)

    X = np.vstack(blocks)
    n_atoms = X.shape[1] // 3
    print(f"\npooled {X.shape[0]} frames x {n_atoms} C-alpha", flush=True)

    mean = X.mean(0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / (len(Xc) - 1)
    w, V = np.linalg.eigh(cov)
    idx = np.argsort(w)[::-1]
    w, V = w[idx], V[:, idx]
    var = w / w.sum()
    print("variance explained:",
          "  ".join(f"PC{i+1} {100*var[i]:.1f}%" for i in range(5)), flush=True)

    proj = Xc @ V[:, :N_PC]
    df = pd.DataFrame(meta, columns=["system", "arm", "replicate", "time_ns"])
    for i in range(N_PC):
        df[f"pc{i+1}"] = proj[:, i]
    df.to_csv(OUT / "pca_projection.csv", index=False)

    pd.DataFrame({
        "pc": np.arange(1, len(w) + 1),
        "eigenvalue_A2": w,
        "variance_fraction": var,
        "cumulative": np.cumsum(var),
    }).head(50).to_csv(OUT / "pca_variance.csv", index=False)

    print(f"\nwrote {OUT/'pca_projection.csv'} ({len(df)} frames) and "
          f"{OUT/'pca_variance.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
