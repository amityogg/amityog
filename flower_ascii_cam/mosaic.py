"""ASCII-art-style compositing: each cell of the face is replaced by the flower tile
that best matches its local brightness and skin-tone-relative hue."""
from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np

from .palette import FlowerTile, load_palette


class FlowerMosaic:
    def __init__(self, palette_path: Path, tile_size: int = 18):
        self.tiles: List[FlowerTile] = load_palette(palette_path)
        if not self.tiles:
            raise ValueError(f"Palette at {palette_path} is empty")
        self.tile_size = tile_size
        self._tile_images = [cv2.imread(t.path, cv2.IMREAD_UNCHANGED) for t in self.tiles]
        self._luminance = np.array([t.luminance for t in self.tiles], dtype=np.float32)
        self._hue = np.array([t.hue for t in self.tiles], dtype=np.float32)
        self._resized_cache: dict[int, List[np.ndarray]] = {}

    def _resized_tiles(self, ts: int) -> List[np.ndarray]:
        cached = self._resized_cache.get(ts)
        if cached is None:
            cached = [cv2.resize(img, (ts, ts), interpolation=cv2.INTER_AREA) for img in self._tile_images]
            self._resized_cache[ts] = cached
        return cached

    def _pick_tiles(self, cell_lum: np.ndarray, cell_hue: np.ndarray, skin_hue: float) -> np.ndarray:
        rows, cols = cell_lum.shape
        flat_lum = cell_lum.reshape(-1, 1)

        lum_dist = np.abs(self._luminance[None, :] - flat_lum)
        hue_diff = np.abs(self._hue[None, :] - skin_hue)
        hue_dist = np.minimum(hue_diff, 180 - hue_diff) / 90.0

        # Shadows/highlights match brightness only (like ASCII shading); midtones lean on hue
        # so the result reads as a coherent flower "portrait" instead of rainbow noise.
        extremity = np.clip(np.abs(flat_lum - 0.5) * 2.5, 0.0, 1.0)
        hue_weight = (1.0 - extremity) * 0.55
        lum_weight = 1.0 - hue_weight

        score = lum_weight * lum_dist + hue_weight * hue_dist
        return np.argmin(score, axis=1).reshape(rows, cols)

    def render(self, frame_bgr: np.ndarray, mask: np.ndarray, skin_hue: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        ts = self.tile_size
        cols, rows = max(1, w // ts), max(1, h // ts)

        small_bgr = cv2.resize(frame_bgr, (cols, rows), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        cell_hue = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.float32)

        choices = self._pick_tiles(gray, cell_hue, skin_hue)
        resized_tiles = self._resized_tiles(ts)

        mosaic = np.zeros((rows * ts, cols * ts, 3), dtype=np.uint8)
        alpha = np.zeros((rows * ts, cols * ts), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                idx = choices[r, c]
                tile = resized_tiles[idx]
                gain = np.clip(gray[r, c] / (self._luminance[idx] + 1e-6), 0.6, 1.5)
                tile_bgr = np.clip(tile[:, :, :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)
                tile_alpha = tile[:, :, 3].astype(np.float32) / 255.0 if tile.shape[2] == 4 else np.ones((ts, ts), np.float32)

                mosaic[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts] = tile_bgr
                alpha[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts] = tile_alpha

        mosaic = cv2.resize(mosaic, (w, h), interpolation=cv2.INTER_NEAREST)
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_NEAREST)

        combined_alpha = (alpha * mask)[:, :, None]
        out = frame_bgr.astype(np.float32) * (1 - combined_alpha) + mosaic.astype(np.float32) * combined_alpha
        return out.astype(np.uint8)


def estimate_skin_hue(frame_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Median hue under the mask, restricted to skin-like saturation to dodge eyes/lips outliers."""
    m = mask > 0.5
    if not m.any():
        return 15.0
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[:, :, 0][m], hsv[:, :, 1][m]
    skin_like = (sat > 20) & (sat < 200)
    hue = hue[skin_like] if skin_like.any() else hue
    return float(np.median(hue)) if hue.size else 15.0
