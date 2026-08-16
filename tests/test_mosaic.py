import numpy as np

from flower_ascii_cam.mosaic import FlowerMosaic


def _bare_mosaic(luminance, hue):
    m = object.__new__(FlowerMosaic)
    m._luminance = np.array(luminance, dtype=np.float32)
    m._hue = np.array(hue, dtype=np.float32)
    return m


def test_dark_cell_prefers_darkest_tile_regardless_of_hue():
    m = _bare_mosaic(luminance=[0.05, 0.5, 0.95], hue=[120, 10, 10])
    choice = m._pick_tiles(np.array([[0.0]]), np.array([[170.0]]), skin_hue=10.0)
    assert choice[0, 0] == 0


def test_bright_cell_prefers_brightest_tile_regardless_of_hue():
    m = _bare_mosaic(luminance=[0.05, 0.5, 0.95], hue=[120, 10, 10])
    choice = m._pick_tiles(np.array([[1.0]]), np.array([[170.0]]), skin_hue=10.0)
    assert choice[0, 0] == 2


def test_midtone_cell_prefers_skin_hue_match():
    m = _bare_mosaic(luminance=[0.5, 0.5], hue=[10, 100])
    choice = m._pick_tiles(np.array([[0.5]]), np.array([[10.0]]), skin_hue=10.0)
    assert choice[0, 0] == 0
