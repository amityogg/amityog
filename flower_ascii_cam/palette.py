"""Build and load the flower color/brightness palette used by the mosaic filter."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np


@dataclass
class FlowerTile:
    path: str
    mean_bgr: tuple
    hue: float
    saturation: float
    value: float
    luminance: float


def _tile_stats(path: Path) -> FlowerTile | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        bgr, alpha = img[:, :, :3], img[:, :, 3]
        mask = alpha > 10
    else:
        bgr = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        mask = np.ones(bgr.shape[:2], dtype=bool)
    if not mask.any():
        return None

    mean_bgr = bgr[mask].astype(np.float32).mean(axis=0)
    mean_bgr_px = np.clip(mean_bgr, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    hue, sat, val = cv2.cvtColor(mean_bgr_px, cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    luminance = (0.114 * mean_bgr[0] + 0.587 * mean_bgr[1] + 0.299 * mean_bgr[2]) / 255.0

    return FlowerTile(
        path=str(path),
        mean_bgr=tuple(float(c) for c in mean_bgr),
        hue=float(hue),
        saturation=float(sat),
        value=float(val),
        luminance=float(luminance),
    )


def build_palette(tile_paths: List[Path]) -> List[FlowerTile]:
    tiles = [_tile_stats(p) for p in tile_paths]
    return [t for t in tiles if t is not None]


def save_palette(tiles: List[FlowerTile], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(t) for t in tiles], indent=2))


def load_palette(path: Path) -> List[FlowerTile]:
    data = json.loads(Path(path).read_text())
    return [FlowerTile(**d) for d in data]
