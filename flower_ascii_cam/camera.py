"""Streams the webcam to a virtual camera with the face replaced by the flower mosaic.

Select the resulting virtual camera as your camera source inside Zoom.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pyvirtualcam

from .face_mask import FaceMasker
from .mosaic import FlowerMosaic, estimate_skin_hue

# Extra margin around the detected face, as a fraction of its size, so the
# mosaic edge blends into hair/jaw instead of cutting off abruptly.
FACE_PADDING = 0.35


def _face_bbox(mask: np.ndarray, padding: float) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0.05)
    if ys.size == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pw, ph = int((x1 - x0) * padding), int((y1 - y0) * padding)
    h, w = mask.shape
    return max(0, x0 - pw), max(0, y0 - ph), min(w, x1 + pw), min(h, y1 + ph)


def run(camera_index: int, palette_path: Path, tile_size: int, preview: bool) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {camera_index}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    masker = FaceMasker(max_faces=1)
    mosaic = FlowerMosaic(palette_path, tile_size=tile_size)

    print(f"Streaming {width}x{height} @ {fps:.0f}fps to a virtual camera.")
    print("In Zoom: Settings > Video > Camera, then pick the virtual camera "
          "(e.g. 'OBS Virtual Camera' on macOS/Windows).")

    with pyvirtualcam.Camera(width=width, height=height, fps=int(fps)) as vcam:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                mask = masker.get_mask(frame)
                bbox = _face_bbox(mask, FACE_PADDING)
                out = frame
                if bbox is not None:
                    x0, y0, x1, y1 = bbox
                    skin_hue = estimate_skin_hue(frame[y0:y1, x0:x1], mask[y0:y1, x0:x1])
                    rendered = mosaic.render(frame[y0:y1, x0:x1], mask[y0:y1, x0:x1], skin_hue)
                    out = frame.copy()
                    out[y0:y1, x0:x1] = rendered

                vcam.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
                vcam.sleep_until_next_frame()

                if preview:
                    cv2.imshow("Flower ASCII Cam preview - press q to quit", out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            masker.close()
            if preview:
                cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--palette", type=Path, default=Path("assets/palette.json"))
    parser.add_argument("--tile-size", type=int, default=18,
                         help="Flower cell size in px; smaller = more detail, slower")
    parser.add_argument("--preview", action="store_true", help="Show a local preview window")
    args = parser.parse_args()
    run(args.camera, args.palette, args.tile_size, args.preview)


if __name__ == "__main__":
    main()
