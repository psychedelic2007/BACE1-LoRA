#!/usr/bin/env python3
"""Assemble the multi-panel figure files the manuscript legends refer to.

Panel letters are deliberately not drawn on the individual panels - each file
is one panel - so the letter belongs to this step, as the manifest says. This
script stacks the panels of each composite on a common width, draws the letter,
and writes figures/composites/<name>.png at the panels' own resolution.

Only the figures whose legend uses (a)/(b) are built here. fig5d and figS8 are
single files whose legends describe them without panel letters, so they are
used as-is.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FINAL = HERE / "final"
OUT = HERE / "composites"

# composite name -> panels in order, each becoming (a), (b), ...
COMPOSITES = {
    "Figure6": ["fig6b", "fig6c"],
    "ExtendedDataFig2": ["figS2a", "figS2b", "figS2c"],
    "ExtendedDataFig3": ["figS3a", "figS3b", "figS3c"],
    "ExtendedDataFig5": ["figS7", "fig6a"],
    # fig2d and fig2c were promoted into main Fig. 3 (b, c), which vacated the
    # old Extended Data Fig. 6 and shifted everything below it down by one.
    "ExtendedDataFig8": ["fig7a", "fig7b"],
    "ExtendedDataFig9": ["figS9a", "figS9b", "figS9c"],
    # Corpus amidine audit. Deliberately not given an Extended Data number
    # yet - where it lands in the supplement is a manuscript decision.
    "AmidineAudit": ["figS10a", "figS10b"],
}
MARGIN = 70          # px around and between panels, at panel resolution
LETTER_PX = 108


def font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> int:
    OUT.mkdir(exist_ok=True)
    f = font(LETTER_PX)
    made = []
    for name, panels in COMPOSITES.items():
        imgs = []
        for stem in panels:
            p = FINAL / f"{stem}.png"
            if not p.exists():
                print(f"MISSING panel {p}")
                return 1
            imgs.append(Image.open(p).convert("RGB"))

        width = max(im.width for im in imgs)
        # Scale every panel to the common width, keeping aspect.
        scaled = [im if im.width == width else
                  im.resize((width, round(im.height * width / im.width)),
                            Image.LANCZOS)
                  for im in imgs]

        gutter = MARGIN + LETTER_PX        # room for the letter at the left
        W = width + gutter + MARGIN
        H = sum(im.height for im in scaled) + MARGIN * (len(scaled) + 1)
        sheet = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(sheet)

        y = MARGIN
        for i, im in enumerate(scaled):
            sheet.paste(im, (gutter, y))
            draw.text((MARGIN // 2, y), "abcdefgh"[i], fill="black", font=f)
            y += im.height + MARGIN

        dest = OUT / f"{name}.png"
        sheet.save(dest, dpi=(400, 400))
        made.append((dest, sheet.size, panels))

    for dest, size, panels in made:
        print(f"  {dest.relative_to(HERE.parent)}  {size[0]}x{size[1]}  "
              f"<- {', '.join(panels)}")
    print(f"\n{len(made)} composites in {OUT}")
    print("single-panel figures used as-is: figS8 (Extended Data Fig. 6), "
          "fig5d (Extended Data Fig. 7)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
