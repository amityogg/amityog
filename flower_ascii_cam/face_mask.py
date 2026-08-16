"""Face-only mask extraction, so the mosaic never touches hair, body, or background."""
from __future__ import annotations

import cv2
import numpy as np

try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except ImportError:
    _HAS_MEDIAPIPE = False

# Outer face-oval landmark indices in MediaPipe's 468-point face mesh.
_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]


class FaceMasker:
    """get_mask() returns a soft-edged float32 mask (0..1) covering only detected faces."""

    def __init__(self, max_faces: int = 1, feather: int = 15):
        self.feather = feather if feather % 2 == 1 else feather + 1
        self._mesh = None
        self._cascade = None
        if _HAS_MEDIAPIPE:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=max_faces,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._cascade = cv2.CascadeClassifier(cascade_path)

    def get_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        if self._mesh is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = self._mesh.process(rgb)
            if result.multi_face_landmarks:
                for landmarks in result.multi_face_landmarks:
                    points = np.array(
                        [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h))
                         for i in _FACE_OVAL],
                        dtype=np.int32,
                    )
                    cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            for (x, y, fw, fh) in faces:
                center = (x + fw // 2, y + fh // 2)
                axes = (int(fw * 0.42), int(fh * 0.55))
                cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

        if mask.any():
            mask = cv2.GaussianBlur(mask, (self.feather, self.feather), 0)
        return mask.astype(np.float32) / 255.0

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
