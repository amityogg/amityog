"""Generate a placeholder grid of simple flower shapes so the pipeline runs
end-to-end without your own photo. Swap in the real thing per the README.
"""
from __future__ import annotations

import argparse
import colorsys
import math
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw

CELL = 100
ROWS = 7
COLS = 9
PETALS = 6


def _flower(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: float, rgb: Tuple[int, int, int]) -> None:
    for i in range(PETALS):
        angle = 2 * math.pi * i / PETALS
        px, py = cx + r * 0.55 * math.cos(angle), cy + r * 0.55 * math.sin(angle)
        draw.ellipse([px - r * 0.5, py - r * 0.5, px + r * 0.5, py + r * 0.5], fill=rgb)
    center_rgb = tuple(min(255, int(c * 1.3) + 40) for c in rgb)
    draw.ellipse([cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35], fill=center_rgb)


def generate(out_path: Path) -> None:
    img = Image.new("RGB", (COLS * CELL, ROWS * CELL), "white")
    draw = ImageDraw.Draw(img)
    for row in range(ROWS):
        hue = row / ROWS
        for col in range(COLS):
            light = 0.35 + 0.5 * (col / (COLS - 1))
            r, g, b = colorsys.hls_to_rgb(hue, light, 0.65)
            cx, cy = col * CELL + CELL // 2, row * CELL + CELL // 2
            _flower(draw, cx, cy, CELL * 0.4, (int(r * 255), int(g * 255), int(b * 255)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Wrote demo flower sheet -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("assets/demo_flower_sheet.png"))
    args = parser.parse_args()
    generate(args.out)


if __name__ == "__main__":
    main()
