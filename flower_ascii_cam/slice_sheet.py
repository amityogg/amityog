"""Slice a grid photo of individual flowers into RGBA tiles and build a palette.

Usage:
    python -m flower_ascii_cam.slice_sheet assets/flower_sheet.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from .palette import build_palette, save_palette

DEFAULT_TILE_SIZE = 96
DEFAULT_MIN_AREA = 400
DEFAULT_PADDING = 6
DEFAULT_BG_THRESHOLD = 235


def _foreground_mask(bgr: np.ndarray, bg_threshold: int) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Background = bright AND desaturated, so pale petals (bright but tinted) survive.
    background = (gray > bg_threshold) & (hsv[:, :, 1] < 24)
    foreground = (~background).astype(np.uint8) * 255
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return foreground


def slice_sheet(
    image_path: Path,
    out_dir: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    min_area: int = DEFAULT_MIN_AREA,
    padding: int = DEFAULT_PADDING,
    bg_threshold: int = DEFAULT_BG_THRESHOLD,
) -> List[Path]:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    mask = _foreground_mask(bgr, bg_threshold)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = bgr.shape[:2]

    boxes = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, bw, bh = stats[label, cv2.CC_STAT_LEFT:cv2.CC_STAT_HEIGHT + 1]
        boxes.append((label, x, y, bw, bh))

    if not boxes:
        return []

    # Bucket into rows before sorting left-to-right, so tile order follows the grid layout.
    row_bucket = max(20, int(np.median([b[4] for b in boxes]) * 0.6))
    boxes.sort(key=lambda b: (round(b[2] / row_bucket), b[1]))

    tile_paths: List[Path] = []
    for idx, (label, x, y, bw, bh) in enumerate(boxes):
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(w, x + bw + padding), min(h, y + bh + padding)
        crop_bgr = bgr[y0:y1, x0:x1]
        crop_mask = (labels[y0:y1, x0:x1] == label).astype(np.uint8) * 255
        crop_mask = cv2.GaussianBlur(crop_mask, (5, 5), 0)

        rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = crop_mask
        rgba = cv2.resize(rgba, (tile_size, tile_size), interpolation=cv2.INTER_AREA)

        out_path = out_dir / f"flower_{idx:03d}.png"
        cv2.imwrite(str(out_path), rgba)
        tile_paths.append(out_path)

    return tile_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to the flower grid photo")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/flowers"))
    parser.add_argument("--palette", type=Path, default=Path("assets/palette.json"))
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA)
    parser.add_argument("--bg-threshold", type=int, default=DEFAULT_BG_THRESHOLD)
    args = parser.parse_args()

    tile_paths = slice_sheet(
        args.image, args.out_dir, tile_size=args.tile_size,
        min_area=args.min_area, bg_threshold=args.bg_threshold,
    )
    if not tile_paths:
        raise SystemExit(
            "No flowers detected. Try lowering --min-area, or --bg-threshold if "
            "the backdrop isn't near-white."
        )

    palette = build_palette(tile_paths)
    save_palette(palette, args.palette)
    print(f"Sliced {len(tile_paths)} flower tiles -> {args.out_dir}")
    print(f"Saved palette ({len(palette)} entries) -> {args.palette}")


if __name__ == "__main__":
    main()
