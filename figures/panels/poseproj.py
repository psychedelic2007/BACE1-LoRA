#!/usr/bin/env python3
"""Where a 3D atom lands in a rendered pose tile.

The tiles are raytraced by VMD + Tachyon with an orthographic camera set
explicitly from matrices (render_poses.camera), so the mapping from world
coordinates to pixels is an affine one:

    V  = scale . R . (xyz - centre)          the matrices we set
    px = cx + a*Vx ,  py = cy - a*Vy         orthographic, square image

a, cx and cy depend on VMD's own view volume, which we do not set, so rather
than assume a value this calibrates them: render one sphere at a known world
point, find it in the image, repeat for three points, solve. The result is
cached in data/pose_projection.json and keyed by camera and resolution, so a
changed camera forces a new calibration instead of silently reusing a stale one.

Used by fig8/fig9 to draw residue labels on the structure itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import render_poses as RP

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "pose_projection.json"


def transform(centre, rot, scale):
    centre = np.asarray(centre, float)

    def T(xyz):
        v = (np.asarray(xyz, float) - centre) @ np.asarray(rot, float).T
        return v * scale
    return T


def _blob_centre(png: Path) -> tuple[float, float] | None:
    from PIL import Image
    a = np.asarray(Image.open(png).convert("RGB"), float)
    ink = a.sum(2) < 720.0          # anything not white paper
    if ink.sum() < 20:
        return None
    ys, xs = np.nonzero(ink)
    return float(xs.mean()), float(ys.mean())


def calibrate(centre, rot, scale, res=(1400, 1400), force=False) -> dict:
    key = (f"c{np.round(centre, 3).tolist()}_r{np.round(rot, 4).tolist()}"
           f"_s{scale}_{res[0]}x{res[1]}")
    if CACHE.exists() and not force:
        got = json.loads(CACHE.read_text())
        if got.get("key") == key:
            return got

    T = transform(centre, rot, scale)
    probes = [np.asarray(centre, float),
              np.asarray(centre, float) + (12.0, 0, 0),
              np.asarray(centre, float) + (0, 12.0, 0)]
    pix = []
    for i, p in enumerate(probes):
        pdb = RP.SCRATCH / f"probe{i}.pdb"
        RP.SCRATCH.mkdir(parents=True, exist_ok=True)
        pdb.write_text(
            f"HETATM    1  C   PRB X   1    "
            f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00           C\nEND\n")
        tcl = RP.HEADER + [
            f"mol new {pdb} type pdb waitfor all", "mol delrep 0 top",
            "mol representation VDW 1.2 24", "mol color ColorID 0",
            "mol selection {all}", "mol material AOChalky", "mol addrep top",
        ] + RP.camera(centre, rot, scale)
        out = RP.render(tcl, f"probe{i}", res=res)
        c = _blob_centre(out)
        if c is None:
            raise SystemExit(f"calibration probe {i} rendered nothing")
        pix.append(c)

    cx, cy = pix[0]
    A, b = [], []
    for p, (px, py) in zip(probes[1:], pix[1:]):
        v = T(p)
        A += [[v[0]], [-v[1]]]
        b += [px - cx, py - cy]
    a = float(np.linalg.lstsq(np.asarray(A), np.asarray(b), rcond=None)[0][0])

    resid = []
    for p, (px, py) in zip(probes, pix):
        v = T(p)
        resid.append(float(np.hypot(cx + a * v[0] - px, cy - a * v[1] - py)))
    got = dict(key=key, a=a, cx=cx, cy=cy, res=list(res),
               max_residual_px=max(resid))
    CACHE.write_text(json.dumps(got, indent=2))
    return got


def project(xyz, cal, centre, rot, scale) -> np.ndarray:
    v = transform(centre, rot, scale)(xyz)
    v = np.atleast_2d(v)
    return np.column_stack([cal["cx"] + cal["a"] * v[:, 0],
                            cal["cy"] - cal["a"] * v[:, 1]])


if __name__ == "__main__":
    import sys
    cents = np.array([RP.centroid(RP.POSES / f"{n}.pdb") for n in RP.LIGANDS_EXT])
    centre = 0.5 * (cents.mean(0) + RP.dyad_centroid())
    rot = RP.rot_matrix(-20.0, 35.0, 0.0)
    cal = calibrate(centre, rot, 0.085, force="--force" in sys.argv)
    print(json.dumps(cal, indent=2))
