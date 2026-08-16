import cv2
import numpy as np
import pytest

from flower_ascii_cam.palette import build_palette


def test_build_palette_mean_color(tmp_path):
    tile = np.zeros((20, 20, 4), dtype=np.uint8)
    tile[:, :, 0] = 200  # B
    tile[:, :, 1] = 50   # G
    tile[:, :, 2] = 50   # R
    tile[:, :, 3] = 255
    path = tmp_path / "flower_000.png"
    cv2.imwrite(str(path), tile)

    palette = build_palette([path])

    assert len(palette) == 1
    b, g, r = palette[0].mean_bgr
    assert b == pytest.approx(200, abs=1)
    assert g == pytest.approx(50, abs=1)
    assert r == pytest.approx(50, abs=1)
    assert palette[0].luminance == pytest.approx((0.114 * 200 + 0.587 * 50 + 0.299 * 50) / 255, abs=1e-3)


def test_build_palette_skips_fully_transparent_tile(tmp_path):
    tile = np.zeros((20, 20, 4), dtype=np.uint8)  # alpha channel all zero
    path = tmp_path / "flower_000.png"
    cv2.imwrite(str(path), tile)

    assert build_palette([path]) == []
