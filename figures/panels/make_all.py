#!/usr/bin/env python3
"""Rebuild every panel, in order, from the frozen data.

    python prep_panels.py     # refresh data/ from the verified 100 ns sources
    python prep_sec31.py      # refresh data/ for the Section 3.1 panels
    python prep_sec32.py      # refresh data/ for the Section 3.2 panels
    python make_all.py        # render every panel to ../final as PNG + SVG

Both prep scripts fail loudly if any derived number disagrees with the
manuscript, so a clean run of the four is a check that the figures and the
text still describe the same study.

Two more preps and one renderer sit outside that loop:

    python prep_energy.py     # MM-GBSA/PBSA component terms, for fig5d
    python prep_poses.py      # docked-pose geometry and contacts, for fig6*
    python render_poses.py (--set md and --set ext) --rot-x -20 --rot-y 35 --scale 0.085

render_poses.py needs VMD and is NOT run by make_all.py, because it raytraces
nine images and takes minutes. fig6a and the fig6b_* tiles it writes are raster
only - they are rendered images, not vector plots. fig6b composes those tiles
and fails with instructions if they are absent.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["fig1a", "fig1b", "fig1c", "fig1d", "fig1e", "fig1f",
         "fig2a", "fig2b", "fig2c", "fig2d",
         "fig3a", "fig3b", "fig3c", "fig3d",
         "fig4a", "fig4b", "fig4c", "fig4d", "fig4e",
         "fig5a", "fig5b", "fig5c", "fig5d",
         "fig6b", "fig6c", "fig8", "fig9",
         "fig7a", "fig7b",
         "figS1a", "figS1b", "figS1c", "figS1d",
         "figS2a", "figS2b", "figS2c",
         "figS3a", "figS3b", "figS3c",
         "figS4", "figS5", "figS6", "figS7", "figS8",
         "figS9a", "figS9b", "figS9c", "figS10a", "figS10b"]

failed = []
for stem in ORDER:
    script = HERE / f"{stem}.py"
    if not script.exists():
        failed.append((stem, "script missing"))
        continue
    p = subprocess.run([sys.executable, str(script)], cwd=HERE,
                       capture_output=True, text=True)
    if p.returncode != 0:
        failed.append((stem, p.stderr.strip().splitlines()[-1]))
        print(f"  FAILED {stem}")
    else:
        print(p.stdout.rstrip())

print(f"\n{len(ORDER) - len(failed)}/{len(ORDER)} panels rendered to "
      f"{(HERE.parent / 'final')}")
for stem, why in failed:
    print(f"  {stem}: {why}")
raise SystemExit(1 if failed else 0)
